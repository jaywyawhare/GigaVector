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
#include "core/atomic_file.h"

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
    if (!(lat >= -90.0 && lat <= 90.0 && lng >= -180.0 && lng <= 180.0)) {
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
    if (!(lat >= -90.0 && lat <= 90.0 && lng >= -180.0 && lng <= 180.0)) {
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

/** @brief A query region: a latitude band crossed with up to two longitude intervals (two when it wraps the antimeridian). */
typedef struct {
    int    is_bbox;
    double lat, lng, radius_km;
    double min_lat, max_lat;
    double min_lng[2], max_lng[2];
    int    nlng;
} GV_GeoQuery;

/** @brief Split longitude span [lo, hi] (may extend past +-180) into at most two in-range intervals on @p q. */
static void geo_query_set_lng(GV_GeoQuery *q, double lo, double hi)
{
    if (hi - lo >= 360.0) {
        q->min_lng[0] = -180.0; q->max_lng[0] = 180.0; q->nlng = 1;
        return;
    }
    double span = hi - lo;
    lo = fmod(lo + 180.0, 360.0);
    if (lo < 0.0) lo += 360.0;
    lo -= 180.0;
    hi = lo + span;
    if (hi <= 180.0) {
        q->min_lng[0] = lo; q->max_lng[0] = hi; q->nlng = 1;
        return;
    }
    q->min_lng[0] = lo;     q->max_lng[0] = 180.0;
    q->min_lng[1] = -180.0; q->max_lng[1] = hi - 360.0;
    q->nlng = 2;
}

/**
 * @brief Bounding region of the circle of @p radius_km around (lat, lng).
 *
 * A circle that reaches a pole covers every longitude; otherwise the longitude
 * span wraps across the antimeridian into two intervals when needed.
 */
static void radius_to_query(GV_GeoQuery *q, double lat, double lng, double radius_km)
{
    double dlat = radius_km / (GV_GEO_EARTH_RADIUS_KM * GV_GEO_DEG_TO_RAD);
    q->min_lat = lat - dlat;
    q->max_lat = lat + dlat;

    if (q->max_lat >= 90.0 || q->min_lat <= -90.0 || dlat >= 90.0) {
        geo_query_set_lng(q, -180.0, 180.0);
    } else {
        double s = sin(dlat * GV_GEO_DEG_TO_RAD) / cos(lat * GV_GEO_DEG_TO_RAD);
        double dlng = s >= 1.0 ? 180.0 : asin(s) / GV_GEO_DEG_TO_RAD;
        geo_query_set_lng(q, lng - dlng, lng + dlng);
    }
    if (q->min_lat < -90.0) q->min_lat = -90.0;
    if (q->max_lat >  90.0) q->max_lat =  90.0;
}

/** @brief Distance from the query anchor to @p e when it matches the query, else -1. */
static double geo_match(const GV_GeoQuery *q, const GV_GeoEntry *e)
{
    if (q->is_bbox) {
        if (e->lat < q->min_lat || e->lat > q->max_lat) return -1.0;
        int in = 0;
        for (int i = 0; i < q->nlng && !in; i++) {
            in = e->lng >= q->min_lng[i] && e->lng <= q->max_lng[i];
        }
        return in ? geo_distance_km(q->lat, q->lng, e->lat, e->lng) : -1.0;
    }
    double d = geo_distance_km(q->lat, q->lng, e->lat, e->lng);
    return d <= q->radius_km ? d : -1.0;
}

/** @brief Bounded max-heap on distance keeping the @c max nearest matches. */
typedef struct {
    GV_GeoResult *a;
    size_t n, cap, max;
    int owned;
} GV_GeoHeap;

/** @brief Restore the max-heap property downward from slot @p i. */
static void geo_heap_down(GV_GeoHeap *h, size_t i)
{
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < h->n && h->a[l].distance_km > h->a[m].distance_km) m = l;
        if (r < h->n && h->a[r].distance_km > h->a[m].distance_km) m = r;
        if (m == i) return;
        GV_GeoResult t = h->a[i]; h->a[i] = h->a[m]; h->a[m] = t;
        i = m;
    }
}

/** @brief Offer one match; keeps it only while it is among the @c max nearest. Returns -1 on OOM. */
static int geo_heap_offer(GV_GeoHeap *h, const GV_GeoEntry *e, double d)
{
    if (h->n == h->max) {
        if (d >= h->a[0].distance_km) return 0;
        h->a[0] = (GV_GeoResult){ e->point_index, e->lat, e->lng, d };
        geo_heap_down(h, 0);
        return 0;
    }
    if (h->n == h->cap) {
        size_t nc = h->cap ? h->cap * 2 : 64;
        if (nc > h->max) nc = h->max;
        GV_GeoResult *na = (GV_GeoResult *)gv_realloc(h->a, nc * sizeof(GV_GeoResult));
        if (na == NULL) return -1;
        h->a = na;
        h->cap = nc;
    }
    size_t i = h->n++;
    h->a[i] = (GV_GeoResult){ e->point_index, e->lat, e->lng, d };
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h->a[p].distance_km >= h->a[i].distance_km) break;
        GV_GeoResult t = h->a[i]; h->a[i] = h->a[p]; h->a[p] = t;
        i = p;
    }
    return 0;
}

/** @brief Offer every matching entry of one bucket chain to the heap. */
static int geo_scan_chain(const GV_GeoEntry *entry, const GV_GeoQuery *q, GV_GeoHeap *h)
{
    for (; entry != NULL; entry = entry->next) {
        double d = geo_match(q, entry);
        if (d >= 0.0 && geo_heap_offer(h, entry, d) != 0) return -1;
    }
    return 0;
}

/** @brief Offer the matches in the grid cells covering one longitude interval; @p seen dedups buckets across intervals. */
static int geo_scan_cells(const GV_GeoIndex *index, const GV_GeoQuery *q, double min_lng, double max_lng,
                          unsigned char *seen, GV_GeoHeap *h)
{
    int cell_min_lat, cell_max_lat, cell_min_lng, cell_max_lng;
    geo_cell(q->min_lat, min_lng, &cell_min_lat, &cell_min_lng);
    geo_cell(q->max_lat, max_lng, &cell_max_lat, &cell_max_lng);
    for (int ilat = cell_min_lat; ilat <= cell_max_lat; ilat++) {
        for (int ilng = cell_min_lng; ilng <= cell_max_lng; ilng++) {
            uint32_t hv = (uint32_t)(((int64_t)ilat * 73856093LL) ^ ((int64_t)ilng * 19349663LL));
            uint32_t bucket = hv % GV_GEO_HASH_BUCKETS;
            if (seen[bucket >> 3] & (unsigned char)(1u << (bucket & 7))) continue;
            seen[bucket >> 3] |= (unsigned char)(1u << (bucket & 7));
            if (geo_scan_chain(index->buckets[bucket].head, q, h) != 0) return -1;
        }
    }
    return 0;
}

/** @brief Number of grid cells covering latitude band x one longitude interval of @p q. */
static int64_t geo_cell_span(const GV_GeoQuery *q, int i)
{
    int a0, a1, o0, o1;
    geo_cell(q->min_lat, q->min_lng[i], &a0, &o0);
    geo_cell(q->max_lat, q->max_lng[i], &a1, &o1);
    int64_t la = (int64_t)a1 - a0 + 1, lo = (int64_t)o1 - o0 + 1;
    return (la < 0 || lo < 0) ? 0 : la * lo;
}

/**
 * @brief Collect the @p max_count matches of @p q nearest its anchor, sorted ascending by distance
 *        (caller holds the read lock). Fills @p results and/or @p out_indices.
 */
static int geo_scan(const GV_GeoIndex *index, const GV_GeoQuery *q,
                    GV_GeoResult *results, size_t *out_indices, size_t max_count)
{
    if (max_count == 0 || (results == NULL && out_indices == NULL)) return 0;
    if (max_count > (size_t)INT32_MAX) max_count = (size_t)INT32_MAX;

    GV_GeoHeap h = { results, 0, results ? max_count : 0, max_count, results == NULL };
    int64_t cells = 0;
    for (int i = 0; i < q->nlng; i++) cells += geo_cell_span(q, i);

    unsigned char *seen = NULL;
    if (cells <= (int64_t)GV_GEO_HASH_BUCKETS) seen = (unsigned char *)gv_calloc(GV_GEO_HASH_BUCKETS / 8, 1);

    int rc = 0;
    if (seen == NULL) {
        for (size_t b = 0; b < GV_GEO_HASH_BUCKETS && rc == 0; b++) {
            rc = geo_scan_chain(index->buckets[b].head, q, &h);
        }
    } else {
        for (int i = 0; i < q->nlng && rc == 0; i++) {
            rc = geo_scan_cells(index, q, q->min_lng[i], q->max_lng[i], seen, &h);
        }
        gv_free(seen);
    }
    if (rc != 0) {
        if (h.owned) gv_free(h.a);
        return -1;
    }

    size_t n = h.n;
    while (h.n > 1) {
        GV_GeoResult t = h.a[0]; h.a[0] = h.a[h.n - 1]; h.a[h.n - 1] = t;
        h.n--;
        geo_heap_down(&h, 0);
    }
    if (out_indices != NULL) {
        for (size_t i = 0; i < n; i++) out_indices[i] = h.a[i].point_index;
    }
    if (h.owned) gv_free(h.a);
    return (int)n;
}

int geo_radius_search(const GV_GeoIndex *index, double lat, double lng,
                          double radius_km, GV_GeoResult *results, size_t max_results)
{
    if (index == NULL || results == NULL || max_results == 0 || !(radius_km >= 0.0) ||
        !isfinite(lat) || !isfinite(lng)) {
        return -1;
    }
    GV_GeoQuery q = { 0 };
    q.lat = lat; q.lng = lng; q.radius_km = radius_km;
    radius_to_query(&q, lat, lng, radius_km);

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int n = geo_scan(index, &q, results, NULL, max_results);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return n;
}

int geo_bbox_search(const GV_GeoIndex *index, const GV_GeoBBox *bbox,
                        GV_GeoResult *results, size_t max_results)
{
    if (index == NULL || bbox == NULL || results == NULL || max_results == 0) {
        return -1;
    }
    if (!(bbox->min.lat <= bbox->max.lat) || !isfinite(bbox->min.lng) || !isfinite(bbox->max.lng)) {
        return -1;
    }

    GV_GeoQuery q = { 0 };
    q.is_bbox = 1;
    q.min_lat = bbox->min.lat < -90.0 ? -90.0 : bbox->min.lat;
    q.max_lat = bbox->max.lat >  90.0 ?  90.0 : bbox->max.lat;
    double lo = bbox->min.lng, hi = bbox->max.lng;
    if (hi < lo) hi += 360.0;
    geo_query_set_lng(&q, lo, hi);
    q.lat = (q.min_lat + q.max_lat) / 2.0;
    q.lng = (lo + hi) / 2.0;
    if (q.lng > 180.0) q.lng -= 360.0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int n = geo_scan(index, &q, results, NULL, max_results);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return n;
}

int geo_get_candidates(const GV_GeoIndex *index, double lat, double lng,
                           double radius_km, size_t *out_indices, size_t max_count)
{
    if (index == NULL || out_indices == NULL || max_count == 0 || !(radius_km >= 0.0) ||
        !isfinite(lat) || !isfinite(lng)) {
        return -1;
    }
    GV_GeoQuery q = { 0 };
    q.lat = lat; q.lng = lng; q.radius_km = radius_km;
    radius_to_query(&q, lat, lng, radius_km);

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int n = geo_scan(index, &q, NULL, out_indices, max_count);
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
 * File format (all values little-endian), written atomically:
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

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, filepath);
    if (fp == NULL) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int ok = write_u64(fp, (uint64_t)index->count) == 0;
    for (size_t i = 0; ok && i < GV_GEO_HASH_BUCKETS; i++) {
        for (const GV_GeoEntry *entry = index->buckets[i].head; ok && entry != NULL; entry = entry->next) {
            ok = write_u64(fp, (uint64_t)entry->point_index) == 0 &&
                 write_f64(fp, entry->lat) == 0 &&
                 write_f64(fp, entry->lng) == 0;
        }
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return gv_atomic_commit(&af, ok);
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
    long end = -1;
    if (fseek(fp, 0, SEEK_END) == 0) end = ftell(fp);
    if (end < 8 || fseek(fp, 0, SEEK_SET) != 0 || read_u64(fp, &count) != 0 ||
        count > ((uint64_t)end - 8) / 24) {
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
