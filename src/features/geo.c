#ifdef _WIN32
#define _USE_MATH_DEFINES
#endif
#include <math.h>
#include "core/memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "features/geo.h"
#include "core/utils.h"

#define GV_GEO_EARTH_RADIUS_KM  6371.0
#define GV_GEO_DEG_TO_RAD       (M_PI / 180.0)
#define GV_GEO_HASH_BUCKETS     65536
#define GV_GEO_GRID_SCALE       100   /* ~1 km granularity at equator */

typedef struct GV_GeoEntry {
    size_t              point_index;
    double              lat;
    double              lng;
    struct GV_GeoEntry *next;
    struct GV_GeoEntry *next_by_id;
} GV_GeoEntry;

typedef struct GV_GeoBucket {
    GV_GeoEntry *head;
} GV_GeoBucket;

struct GV_GeoIndex {
    GV_GeoBucket     buckets[GV_GEO_HASH_BUCKETS];
    GV_GeoEntry    **id_table;
    size_t           id_cap;
    size_t           count;
    pthread_rwlock_t rwlock;
};

/**
 * @brief Compute a bucket index from a (lat, lng) pair.
 *
 * The world is divided into a grid of cells where each cell is roughly
 * 1 km at the equator (scale factor 100 means 0.01-degree steps which
 * is ~1.11 km in latitude).  The two grid coordinates are combined with
 * a simple hash to map into the fixed bucket array.
 */
static uint32_t geo_hash(double lat, double lng)
{
    int64_t ilat = (int64_t)(lat * GV_GEO_GRID_SCALE);
    int64_t ilng = (int64_t)(lng * GV_GEO_GRID_SCALE);

    uint32_t h = (uint32_t)((ilat * 73856093LL) ^ (ilng * 19349663LL));
    return h % GV_GEO_HASH_BUCKETS;
}

/**
 * @brief Convert grid coordinate back to the integer pair for cell
 *        enumeration during range scans.
 */
static void geo_cell(double lat, double lng, int *out_ilat, int *out_ilng)
{
    *out_ilat = (int)(lat * GV_GEO_GRID_SCALE);
    *out_ilng = (int)(lng * GV_GEO_GRID_SCALE);
}

double geo_distance_km(double lat1, double lng1, double lat2, double lng2)
{
    double dlat = (lat2 - lat1) * GV_GEO_DEG_TO_RAD;
    double dlng = (lng2 - lng1) * GV_GEO_DEG_TO_RAD;

    double rlat1 = lat1 * GV_GEO_DEG_TO_RAD;
    double rlat2 = lat2 * GV_GEO_DEG_TO_RAD;

    double a = sin(dlat / 2.0) * sin(dlat / 2.0) +
               cos(rlat1) * cos(rlat2) *
               sin(dlng / 2.0) * sin(dlng / 2.0);
    double c = 2.0 * asin(sqrt(a));

    return GV_GEO_EARTH_RADIUS_KM * c;
}

GV_GeoIndex *geo_create(void)
{
    GV_GeoIndex *index = (GV_GeoIndex *)gv_calloc(1, sizeof(GV_GeoIndex));
    if (index == NULL) {
        return NULL;
    }

    index->id_cap = 1024;
    index->id_table = (GV_GeoEntry **)gv_calloc(index->id_cap, sizeof(GV_GeoEntry *));
    if (index->id_table == NULL || pthread_rwlock_init(&index->rwlock, NULL) != 0) {
        gv_free(index->id_table);
        gv_free(index);
        return NULL;
    }

    return index;
}

void geo_destroy(GV_GeoIndex *index)
{
    if (index == NULL) {
        return;
    }

    for (size_t i = 0; i < GV_GEO_HASH_BUCKETS; i++) {
        GV_GeoEntry *entry = index->buckets[i].head;
        while (entry != NULL) {
            GV_GeoEntry *next = entry->next;
            gv_free(entry);
            entry = next;
        }
    }

    gv_free(index->id_table);
    pthread_rwlock_destroy(&index->rwlock);
    gv_free(index);
}

/** @brief Link a new entry into its spatial bucket and the point-index table, doubling the latter past load factor one. Caller holds the write lock. */
static int geo_link_locked(GV_GeoIndex *index, size_t point_index, double lat, double lng)
{
    GV_GeoEntry *entry = (GV_GeoEntry *)gv_alloc(sizeof(GV_GeoEntry));
    if (entry == NULL) {
        return -1;
    }
    entry->point_index = point_index;
    entry->lat = lat;
    entry->lng = lng;

    uint32_t bucket = geo_hash(lat, lng);
    entry->next = index->buckets[bucket].head;
    index->buckets[bucket].head = entry;
    index->count++;

    if (index->count > index->id_cap) {
        size_t nc = index->id_cap * 2;
        GV_GeoEntry **nt = (GV_GeoEntry **)gv_calloc(nc, sizeof(GV_GeoEntry *));
        if (nt != NULL) {
            for (size_t i = 0; i < index->id_cap; i++) {
                GV_GeoEntry *e = index->id_table[i];
                while (e != NULL) {
                    GV_GeoEntry *next = e->next_by_id;
                    size_t idx = hash_u64(e->point_index, nc);
                    e->next_by_id = nt[idx];
                    nt[idx] = e;
                    e = next;
                }
            }
            gv_free(index->id_table);
            index->id_table = nt;
            index->id_cap = nc;
        }
    }
    size_t idx = hash_u64(point_index, index->id_cap);
    entry->next_by_id = index->id_table[idx];
    index->id_table[idx] = entry;
    return 0;
}

/** @brief Unlink and free one entry for @p point_index; returns 0, or -1 when absent. Caller holds the write lock. */
static int geo_unlink_locked(GV_GeoIndex *index, size_t point_index)
{
    GV_GeoEntry **ip = &index->id_table[hash_u64(point_index, index->id_cap)];
    while (*ip != NULL && (*ip)->point_index != point_index) ip = &(*ip)->next_by_id;
    GV_GeoEntry *victim = *ip;
    if (victim == NULL) {
        return -1;
    }
    *ip = victim->next_by_id;
    GV_GeoEntry **pp = &index->buckets[geo_hash(victim->lat, victim->lng)].head;
    while (*pp != NULL && *pp != victim) pp = &(*pp)->next;
    if (*pp == victim) *pp = victim->next;
    gv_free(victim);
    index->count--;
    return 0;
}

int geo_insert(GV_GeoIndex *index, size_t point_index, double lat, double lng)
{
    if (index == NULL) {
        return -1;
    }
    if (lat < -90.0 || lat > 90.0 || lng < -180.0 || lng > 180.0) {
        return -1;
    }

    pthread_rwlock_wrlock(&index->rwlock);
    int rc = geo_link_locked(index, point_index, lat, lng);
    pthread_rwlock_unlock(&index->rwlock);
    return rc;
}

int geo_update(GV_GeoIndex *index, size_t point_index, double lat, double lng)
{
    if (index == NULL) {
        return -1;
    }
    if (lat < -90.0 || lat > 90.0 || lng < -180.0 || lng > 180.0) {
        return -1;
    }

    pthread_rwlock_wrlock(&index->rwlock);
    int found = geo_unlink_locked(index, point_index) == 0;
    int rc = geo_link_locked(index, point_index, lat, lng);
    pthread_rwlock_unlock(&index->rwlock);

    if (rc != 0) {
        return -1;
    }
    return found ? 0 : 1; /* 1 = was a fresh insert, not an update */
}

int geo_remove(GV_GeoIndex *index, size_t point_index)
{
    if (index == NULL) {
        return -1;
    }

    pthread_rwlock_wrlock(&index->rwlock);
    int rc = geo_unlink_locked(index, point_index);
    pthread_rwlock_unlock(&index->rwlock);
    return rc;
}

/**
 * @brief Compute the approximate lat/lng bounding box for a circle
 *        centred at (lat, lng) with the given radius in km.
 *
 * Used to determine which grid cells to scan.
 */
static void radius_to_bbox(double lat, double lng, double radius_km,
                            double *min_lat, double *max_lat,
                            double *min_lng, double *max_lng)
{
    /* Approximate degrees of latitude per km. */
    double dlat = radius_km / (GV_GEO_EARTH_RADIUS_KM * GV_GEO_DEG_TO_RAD);

    /* Approximate degrees of longitude per km at the given latitude. */
    double cos_lat = cos(lat * GV_GEO_DEG_TO_RAD);
    double dlng;
    if (cos_lat < 1e-12) {
        dlng = 360.0; /* near a pole */
    } else {
        dlng = dlat / cos_lat;
    }

    *min_lat = lat - dlat;
    *max_lat = lat + dlat;
    *min_lng = lng - dlng;
    *max_lng = lng + dlng;

    /* Clamp latitude AND longitude to the valid range. A large radius makes
     * dlng huge; leaving longitude unclamped let the cell enumeration below run
     * for ~1e11 iterations (query-reachable hang) and overflowed the int cell
     * cast. Clamping bounds both; a span wider than the grid is handled by the
     * scan-all-buckets fallback in geo_scan_radius. */
    if (*min_lat < -90.0)  *min_lat = -90.0;
    if (*max_lat >  90.0)  *max_lat =  90.0;
    if (*min_lng < -180.0) *min_lng = -180.0;
    if (*max_lng >  180.0) *max_lng =  180.0;
}

typedef struct {
    int    is_bbox;
    double lat, lng, radius_km;
    double min_lat, max_lat, min_lng, max_lng;
} GV_GeoQuery;

/** @brief Distance from the query anchor to @p e when it matches the query, else -1. */
static double geo_match(const GV_GeoQuery *q, const GV_GeoEntry *e)
{
    if (q->is_bbox) {
        if (e->lat < q->min_lat || e->lat > q->max_lat ||
            e->lng < q->min_lng || e->lng > q->max_lng) {
            return -1.0;
        }
        return geo_distance_km(q->lat, q->lng, e->lat, e->lng);
    }
    double d = geo_distance_km(q->lat, q->lng, e->lat, e->lng);
    return d <= q->radius_km ? d : -1.0;
}

/** @brief Emit every entry of bucket chain @p entry matching @p q; returns 1 once @p max_count results are written. */
static int geo_scan_chain(const GV_GeoEntry *entry, const GV_GeoQuery *q,
                          GV_GeoResult *results, size_t *out_indices,
                          size_t max_count, size_t *found)
{
    for (; entry != NULL; entry = entry->next) {
        double d = geo_match(q, entry);
        if (d < 0.0) {
            continue;
        }
        if (results != NULL) {
            results[*found].point_index = entry->point_index;
            results[*found].lat = entry->lat;
            results[*found].lng = entry->lng;
            results[*found].distance_km = d;
        }
        if (out_indices != NULL) {
            out_indices[*found] = entry->point_index;
        }
        if (++*found >= max_count) {
            return 1;
        }
    }
    return 0;
}

/** @brief Collect entries matching @p q from the grid cells overlapping its bounds (caller holds the read lock). */
static int geo_scan(const GV_GeoIndex *index, const GV_GeoQuery *q,
                    GV_GeoResult *results, size_t *out_indices, size_t max_count)
{
    int cell_min_lat, cell_max_lat, cell_min_lng, cell_max_lng;
    geo_cell(q->min_lat, q->min_lng, &cell_min_lat, &cell_min_lng);
    geo_cell(q->max_lat, q->max_lng, &cell_max_lat, &cell_max_lng);

    size_t found = 0;
    int64_t lat_cells = (int64_t)cell_max_lat - cell_min_lat + 1;
    int64_t lng_cells = (int64_t)cell_max_lng - cell_min_lng + 1;
    if (lat_cells < 0) lat_cells = 0;
    if (lng_cells < 0) lng_cells = 0;
    if (lat_cells * lng_cells > (int64_t)GV_GEO_HASH_BUCKETS) {
        for (size_t b = 0; b < GV_GEO_HASH_BUCKETS; b++) {
            if (geo_scan_chain(index->buckets[b].head, q, results, out_indices, max_count, &found)) {
                break;
            }
        }
        return (int)found;
    }

    unsigned char *seen = (unsigned char *)gv_calloc(GV_GEO_HASH_BUCKETS / 8, 1);
    for (int ilat = cell_min_lat; ilat <= cell_max_lat; ilat++) {
        for (int ilng = cell_min_lng; ilng <= cell_max_lng; ilng++) {
            uint32_t h = (uint32_t)(((int64_t)ilat * 73856093LL) ^ ((int64_t)ilng * 19349663LL));
            uint32_t bucket = h % GV_GEO_HASH_BUCKETS;
            if (seen) {
                if (seen[bucket >> 3] & (unsigned char)(1u << (bucket & 7))) continue;
                seen[bucket >> 3] |= (unsigned char)(1u << (bucket & 7));
            }
            if (geo_scan_chain(index->buckets[bucket].head, q, results, out_indices, max_count, &found)) {
                gv_free(seen);
                return (int)found;
            }
        }
    }

    gv_free(seen);
    return (int)found;
}

/** @brief Radius query over the read-locked index into @p results and/or @p out_indices. */
static int geo_scan_radius(const GV_GeoIndex *index,
                            double lat, double lng, double radius_km,
                            GV_GeoResult *results, size_t *out_indices,
                            size_t max_count)
{
    if (index == NULL || max_count == 0 || (results == NULL && out_indices == NULL)) {
        return 0;
    }
    GV_GeoQuery q = { 0, lat, lng, radius_km, 0, 0, 0, 0 };
    radius_to_bbox(lat, lng, radius_km, &q.min_lat, &q.max_lat, &q.min_lng, &q.max_lng);
    return geo_scan(index, &q, results, out_indices, max_count);
}

int geo_radius_search(const GV_GeoIndex *index, double lat, double lng,
                          double radius_km, GV_GeoResult *results, size_t max_results)
{
    if (index == NULL || results == NULL || max_results == 0 || radius_km < 0.0) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int n = geo_scan_radius(index, lat, lng, radius_km, results, NULL, max_results);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);

    return n;
}

int geo_bbox_search(const GV_GeoIndex *index, const GV_GeoBBox *bbox,
                        GV_GeoResult *results, size_t max_results)
{
    if (index == NULL || bbox == NULL || results == NULL || max_results == 0) {
        return -1;
    }

    GV_GeoQuery q = { 1, (bbox->min.lat + bbox->max.lat) / 2.0, (bbox->min.lng + bbox->max.lng) / 2.0, 0,
                      bbox->min.lat, bbox->max.lat, bbox->min.lng, bbox->max.lng };
    if (q.min_lat > q.max_lat || q.min_lng > q.max_lng) {
        return -1;
    }
    if (q.min_lat < -90.0)  q.min_lat = -90.0;
    if (q.max_lat >  90.0)  q.max_lat =  90.0;
    if (q.min_lng < -180.0) q.min_lng = -180.0;
    if (q.max_lng >  180.0) q.max_lng =  180.0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int n = geo_scan(index, &q, results, NULL, max_results);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return n;
}

int geo_get_candidates(const GV_GeoIndex *index, double lat, double lng,
                           double radius_km, size_t *out_indices, size_t max_count)
{
    if (index == NULL || out_indices == NULL || max_count == 0 || radius_km < 0.0) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int n = geo_scan_radius(index, lat, lng, radius_km, NULL, out_indices, max_count);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);

    return n;
}

size_t geo_count(const GV_GeoIndex *index)
{
    if (index == NULL) {
        return 0;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    size_t c = index->count;
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);

    return c;
}

/**
 * @brief Persist the geo index to a binary file.
 *
 * File format (all values little-endian, native struct packing):
 *   uint64_t  count
 *   For each entry:
 *     uint64_t  point_index
 *     double    lat
 *     double    lng
 */
int geo_save(const GV_GeoIndex *index, const char *filepath)
{
    if (index == NULL || filepath == NULL) {
        return -1;
    }

    FILE *fp = fopen(filepath, "wb");
    if (fp == NULL) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);

    if (write_u64(fp, (uint64_t)index->count) != 0) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
        fclose(fp);
        return -1;
    }

    for (size_t i = 0; i < GV_GEO_HASH_BUCKETS; i++) {
        const GV_GeoEntry *entry = index->buckets[i].head;
        while (entry != NULL) {
            if (write_u64(fp, (uint64_t)entry->point_index) != 0 ||
                write_f64(fp, entry->lat) != 0 ||
                write_f64(fp, entry->lng) != 0) {
                pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
                fclose(fp);
                return -1;
            }
            entry = entry->next;
        }
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    fclose(fp);
    return 0;
}

GV_GeoIndex *geo_load(const char *filepath)
{
    if (filepath == NULL) {
        return NULL;
    }

    FILE *fp = fopen(filepath, "rb");
    if (fp == NULL) {
        return NULL;
    }

    uint64_t count;
    if (read_u64(fp, &count) != 0) {
        fclose(fp);
        return NULL;
    }

    GV_GeoIndex *index = geo_create();
    if (index == NULL) {
        fclose(fp);
        return NULL;
    }

    for (uint64_t i = 0; i < count; i++) {
        uint64_t pi;
        double lat, lng;
        if (read_u64(fp, &pi) != 0 ||
            read_f64(fp, &lat) != 0 ||
            read_f64(fp, &lng) != 0) {
            geo_destroy(index);
            fclose(fp);
            return NULL;
        }
        if (geo_insert(index, (size_t)pi, lat, lng) != 0) {
            geo_destroy(index);
            fclose(fp);
            return NULL;
        }
    }

    fclose(fp);
    return index;
}
