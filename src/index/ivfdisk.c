/**
 * @file ivfdisk.c
 * @brief IVF head in RAM + on-disk posting lists per centroid (SPANN-style hybrid).
 */

#include "index/ivfdisk.h"
#include "core/scope.h"
#include "core/memory.h"
#include "core/compat.h"
#include "core/atomic_file.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#endif

#include "core/heap.h"
#include "core/sim_time.h"
#include "core/utils.h"
#include "index/hnsw.h"
#include "index/index_maintenance.h"
#include "index/ivf_base.h"
#include "schema/vector.h"
#include "search/distance.h"
#include "storage/disk_layout.h"
#include "storage/disk_page_cache.h"
#include "storage/posting_list.h"

typedef struct {
    float dist;
    size_t id;
} IVFDiskHeapItem;

typedef struct {
    size_t head_id;
    float dist;
} IVFDiskHeadDist;

typedef struct {
    uint64_t head_id;
    uint64_t secondary_head_id;
    uint32_t version;
    uint8_t deleted;
} IVFDiskVectorLoc;

#define GV_IVFDISK_NO_SECONDARY_HEAD UINT64_MAX

#define GV_HEAD_WAL_MAGIC     0x47564857u /* "GVHW" */
#define GV_HEAD_CKPT_MAGIC    0x47564843u /* "GVHC" */
#define GV_HEAD_WAL_ADD       1u
#define GV_HEAD_WAL_UPDATE    2u
#define GV_HEAD_WAL_SPLIT     3u
#define GV_HEAD_WAL_HDR_BYTES 17u

#define GV_IVFDISK_HEAD_WAL_CKPT_BYTES_DEFAULT (10u * 1024u * 1024u)
#define GV_IVFDISK_HEAD_CKPT_INTERVAL_SEC_DEFAULT 300u

GV_HEAP_DEFINE(ivfdisk_heap, IVFDiskHeapItem)

struct GV_IVFDiskIndex {
    size_t dimension;
    GV_IVFDiskConfig config;
    char *data_dir;
    float *centroids;
    int trained;
    size_t total_count;
    GV_PostingCatalog *catalog;
    GV_DiskPageCache *page_cache;
    int owns_cache;
    IVFDiskVectorLoc *vector_locs;
    size_t vector_loc_cap;
    void *head_hnsw;
    size_t maint_splits;
    size_t maint_merges;
    size_t maint_defrags;
    size_t maint_reassigns;
    uint64_t head_last_checkpoint_sec;
};

static int ivfdisk_head_wal_file_size(GV_IVFDiskIndex *index, size_t *out_bytes);
int ivfdisk_head_checkpoint_if_needed(GV_IVFDiskIndex *index);

/** @brief Flush @p f and force its contents to stable storage. */
static int ivfdisk_fsync_stream(FILE *f)
{
    if (fflush(f) != 0) return -1;
#ifdef _WIN32
    return _commit(_fileno(f)) == 0 ? 0 : -1;
#else
    return fsync(fileno(f)) == 0 ? 0 : -1;
#endif
}

/** @brief Truncate the open stream @p f to @p len bytes and make the new size durable. */
static int ivfdisk_truncate_stream(FILE *f, long len)
{
    if (fflush(f) != 0) return -1;
#ifdef _WIN32
    if (_chsize(_fileno(f), len) != 0) return -1;
#else
    if (ftruncate(fileno(f), (off_t)len) != 0) return -1;
#endif
    return ivfdisk_fsync_stream(f);
}

/** @brief Build "<data_dir>/<name>" into @p out; -1 when it does not fit. */
static int ivfdisk_path(const GV_IVFDiskIndex *index, const char *name, char *out, size_t cap)
{
    int n = snprintf(out, cap, "%s/%s", index->data_dir, name);
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

static int ivfdisk_head_over_cap(const GV_IVFDiskIndex *idx, uint64_t head_id)
{
    if (!idx || !idx->catalog || idx->config.max_list_bytes == 0) return 0;
    return posting_catalog_head_byte_total(idx->catalog, head_id) >= idx->config.max_list_bytes;
}

static size_t ivfdisk_pick_insert_heads(GV_IVFDiskIndex *idx, const float *vec,
                                        uint64_t *heads, size_t max_heads)
{
    if (!idx || !vec || !heads || max_heads == 0) return 0;

    size_t nlist = idx->config.nlist;
    size_t *ranked = (size_t *)gv_alloc(nlist * sizeof(size_t));
    if (!ranked) return 0;
    if (ivf_select_probes(vec, idx->centroids, nlist, idx->dimension, nlist, ranked) != nlist) {
        gv_free(ranked);
        return 0;
    }

    size_t count = 0;
    for (size_t i = 0; i < nlist; ++i) {
        if (ivfdisk_head_over_cap(idx, ranked[i])) continue;
        heads[count++] = ranked[i];
        break;
    }
    if (count == 0) {
        heads[0] = ranked[0];
        count = 1;
    }

    if (count < max_heads && nlist >= 2 && idx->config.border_ratio > 0.f) {
        float d1 = ivfdisk_centroid_dist_sq(idx, vec, heads[0]);
        for (size_t i = 1; i < nlist; ++i) {
            if (ranked[i] == heads[0]) continue;
            if (ivfdisk_head_over_cap(idx, ranked[i])) continue;
            if (d1 <= 0.f || ivfdisk_centroid_dist_sq(idx, vec, ranked[i]) <= d1 * idx->config.border_ratio) {
                heads[count++] = ranked[i];
                break;
            }
        }
    }

    if (count < max_heads && ivfdisk_head_over_cap(idx, heads[0])) {
        for (size_t i = 0; i < nlist && count < max_heads; ++i) {
            uint64_t alt = ranked[i];
            if (alt == heads[0]) continue;
            if (!ivfdisk_head_over_cap(idx, alt)) {
                heads[count++] = alt;
                break;
            }
        }
    }

    gv_free(ranked);
    return count;
}

static size_t ivfdisk_nearest_centroid(const GV_IVFDiskIndex *idx, const float *vec)
{
    size_t best = 0;
    if (ivf_select_probes(vec, idx->centroids, idx->config.nlist, idx->dimension, 1, &best) != 1) return 0;
    return best;
}

static int ivfdisk_ensure_loc(GV_IVFDiskIndex *idx, size_t vector_id)
{
    if (vector_id < idx->vector_loc_cap) return 0;
    size_t new_cap = idx->vector_loc_cap ? idx->vector_loc_cap * 2 : 256;
    while (new_cap <= vector_id) new_cap *= 2;
    IVFDiskVectorLoc *tmp =
        (IVFDiskVectorLoc *)gv_realloc(idx->vector_locs, new_cap * sizeof(IVFDiskVectorLoc));
    if (!tmp) return -1;
    for (size_t i = idx->vector_loc_cap; i < new_cap; ++i) {
        tmp[i].head_id = 0;
        tmp[i].secondary_head_id = GV_IVFDISK_NO_SECONDARY_HEAD;
        tmp[i].version = 0;
        tmp[i].deleted = 0;
    }
    idx->vector_locs = tmp;
    idx->vector_loc_cap = new_cap;
    return 0;
}

static int ivfdisk_record_loc(GV_IVFDiskIndex *idx, size_t vector_id,
                              uint64_t head_id, uint64_t secondary_head_id,
                              uint32_t version, int deleted)
{
    if (ivfdisk_ensure_loc(idx, vector_id) != 0) return -1;
    idx->vector_locs[vector_id].head_id = head_id;
    idx->vector_locs[vector_id].secondary_head_id = secondary_head_id;
    idx->vector_locs[vector_id].version = version;
    idx->vector_locs[vector_id].deleted = (uint8_t)(deleted ? 1 : 0);
    return 0;
}

/** @brief Location of a live vector, or NULL when @p vector_id is unknown or deleted. */
static IVFDiskVectorLoc *ivfdisk_live_loc(const GV_IVFDiskIndex *idx, size_t vector_id)
{
    if (vector_id >= idx->vector_loc_cap) return NULL;
    IVFDiskVectorLoc *loc = &idx->vector_locs[vector_id];
    if (loc->version == 0 || loc->deleted) return NULL;
    return loc;
}

/** @brief Drop the centroid graph so probing falls back to an exact centroid scan until it is rebuilt. */
static void ivfdisk_drop_head_hnsw(GV_IVFDiskIndex *idx)
{
    if (idx->head_hnsw) {
        gv_hnsw_destroy(idx->head_hnsw);
        idx->head_hnsw = NULL;
    }
}

/** @brief Build the centroid HNSW into a fresh graph and swap it in only once it is complete. */
static int ivfdisk_build_head_hnsw(GV_IVFDiskIndex *idx)
{
    if (!idx || !idx->trained) return -1;
    if (!idx->config.use_hnsw_head) return 0;

    GV_HNSWConfig hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.M = 16;
    hcfg.efConstruction = 200;
    hcfg.efSearch = ivf_resolve_nprobe(idx->config.nprobe, idx->config.nlist) * 8;
    if (hcfg.efSearch < 64) hcfg.efSearch = 64;
    hcfg.distance_type = GV_DISTANCE_EUCLIDEAN;

    void *graph = gv_hnsw_create(idx->dimension, &hcfg, NULL);
    if (!graph) return -1;

    for (size_t c = 0; c < idx->config.nlist; ++c) {
        if (gv_hnsw_insert_raw(graph, idx->centroids + c * idx->dimension,
                               idx->dimension) != 0) {
            gv_hnsw_destroy(graph);
            return -1;
        }
    }
    ivfdisk_drop_head_hnsw(idx);
    idx->head_hnsw = graph;
    return 0;
}

/** @brief Probe count for one search: thread-local override first, then the configured nprobe. */
static size_t ivfdisk_probe_count(const GV_IVFDiskIndex *idx)
{
    size_t o = gv_search_override_nprobe();
    return ivf_resolve_nprobe(o ? o : idx->config.nprobe, idx->config.nlist);
}

static int ivfdisk_select_probe_heads(const GV_IVFDiskIndex *idx, const float *query,
                                      GV_DistanceType metric, IVFDiskHeadDist *heads,
                                      size_t *out_probe)
{
    size_t probe = ivfdisk_probe_count(idx);

    if (idx->head_hnsw && metric != GV_DISTANCE_COSINE) {
        GV_Vector qv;
        qv.data = (float *)query;
        qv.dimension = idx->dimension;
        qv.metadata = NULL;

        GV_SearchResult *hres =
            (GV_SearchResult *)gv_calloc(probe, sizeof(GV_SearchResult));
        if (!hres) return -1;

        int found = gv_hnsw_search(idx->head_hnsw, &qv, probe, hres,
                                   GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        if (found > 0) {
            for (int i = 0; i < found; ++i) {
                heads[i].head_id = hres[i].id;
                heads[i].dist = hres[i].distance;
                vector_destroy((GV_Vector *)hres[i].vector);
            }
            gv_free(hres);
            *out_probe = (size_t)found;
            return 0;
        }
        gv_free(hres);
    }

    size_t np = 0;
    size_t *ids = ivf_probe_lists(query, idx->centroids, idx->config.nlist, idx->dimension,
                                  idx->config.nprobe, 0, metric, &np);
    if (!ids) return -1;
    for (size_t i = 0; i < np; ++i) {
        heads[i].head_id = ids[i];
        heads[i].dist = 0.f;
    }
    gv_free(ids);
    *out_probe = np;
    return 0;
}

typedef struct {
    GV_IVFDiskIndex *index;
    uint64_t head_id;
} IVFDiskRebuildCtx;

/**
 * @brief Fold one on-disk entry into the location map.
 *
 * The highest version wins; a live copy of that same version in a second head is
 * a border replica and becomes the secondary location.
 */
static int ivfdisk_rebuild_visit(void *ctx, const GV_PostingEntry *entry)
{
    IVFDiskRebuildCtx *rc = (IVFDiskRebuildCtx *)ctx;
    if (!entry) return 0;
    size_t vid = (size_t)entry->vector_id;
    if (ivfdisk_ensure_loc(rc->index, vid) != 0) return -1;

    IVFDiskVectorLoc *loc = &rc->index->vector_locs[vid];
    int deleted = (entry->flags & GV_POSTING_FLAG_DELETED) ? 1 : 0;
    if (entry->version > loc->version) {
        loc->version = entry->version;
        loc->head_id = rc->head_id;
        loc->secondary_head_id = GV_IVFDISK_NO_SECONDARY_HEAD;
        loc->deleted = (uint8_t)deleted;
    } else if (entry->version == loc->version) {
        if (deleted) {
            loc->deleted = 1;
        } else if (!loc->deleted && rc->head_id != loc->head_id &&
                   loc->secondary_head_id == GV_IVFDISK_NO_SECONDARY_HEAD) {
            loc->secondary_head_id = rc->head_id;
        }
    }
    return 0;
}

typedef struct {
    const GV_IVFDiskIndex *index;
    IVFDiskHeapItem *heap;
    size_t *heap_size;
    size_t heap_cap;
    const float *query;
    size_t dimension;
    GV_DistanceType metric;
} IVFDiskSearchCtx;

static int ivfdisk_collect_visit(void *ctx, const GV_PostingEntry *entry)
{
    IVFDiskSearchCtx *sc = (IVFDiskSearchCtx *)ctx;
    if (!entry || !entry->data || (entry->flags & GV_POSTING_FLAG_DELETED)) return 0;
    if (entry->dimension != sc->dimension) return 0;

    size_t vid = (size_t)entry->vector_id;
    if (sc->index && vid < sc->index->vector_loc_cap) {
        const IVFDiskVectorLoc *loc = &sc->index->vector_locs[vid];
        if (loc->deleted || entry->version != loc->version) return 0;
    }
    float dist = gv_distance_raw(sc->query, entry->data, sc->dimension, sc->metric);
    if (isnan(dist)) return 0;
    if (*sc->heap_size == sc->heap_cap && dist >= sc->heap[0].dist) return 0;
    for (size_t i = 0; i < *sc->heap_size; ++i) {
        if (sc->heap[i].id == vid) return 0;
    }

    ivfdisk_heap_push(sc->heap, sc->heap_size, sc->heap_cap,
                      (IVFDiskHeapItem){ .dist = dist, .id = vid });
    return 0;
}

/** @brief Segment parameters for new entries: SQ8 for live payloads when configured, float otherwise. */
static GV_PostingSegmentParams ivfdisk_segment_params(const GV_IVFDiskIndex *index, uint8_t flags)
{
    GV_PostingSegmentParams params = { .payload_type = GV_POSTING_PAYLOAD_FLOAT };
    if (index->config.use_sq8 && !(flags & GV_POSTING_FLAG_DELETED)) {
        params.payload_type = GV_POSTING_PAYLOAD_SQ8;
    }
    return params;
}

/** @brief Append @p n entries to @p head_id as one segment. */
static int ivfdisk_append_entries(GV_IVFDiskIndex *index, uint64_t head_id,
                                  const GV_PostingWriteEntry *entries, size_t n, uint8_t flags)
{
    GV_PostingSegmentParams params = ivfdisk_segment_params(index, flags);
    if (params.payload_type == GV_POSTING_PAYLOAD_FLOAT) {
        return posting_catalog_append_segment(index->catalog, head_id, entries, n,
                                              index->dimension) == 0 ? 0 : -1;
    }
    return posting_catalog_append_segment_ex(index->catalog, head_id, entries, n,
                                             index->dimension, &params) == 0 ? 0 : -1;
}

static int ivfdisk_append_entry(GV_IVFDiskIndex *index, uint64_t head_id,
                                const float *data, size_t vector_id,
                                uint32_t version, uint8_t flags)
{
    GV_PostingWriteEntry entry = {
        .vector_id = (uint64_t)vector_id,
        .version = version,
        .flags = flags,
        .data = data,
        .codes = NULL
    };
    return ivfdisk_append_entries(index, head_id, &entry, 1, flags);
}

/** @brief Append a delete marker for @p vector_id to @p head_id (zero payload). */
static int ivfdisk_tombstone_head(GV_IVFDiskIndex *index, uint64_t head_id, size_t vector_id,
                                  uint32_t version)
{
    float *zbuf = (float *)gv_calloc(index->dimension, sizeof(float));
    if (!zbuf) return -1;
    int rc = ivfdisk_append_entry(index, head_id, zbuf, vector_id, version,
                                  GV_POSTING_FLAG_DELETED);
    gv_free(zbuf);
    return rc;
}

/** @brief Tombstone every head holding the copy described by @p old at @p version. */
static int ivfdisk_tombstone_copies(GV_IVFDiskIndex *index, size_t vector_id,
                                    const IVFDiskVectorLoc *old, uint32_t version)
{
    int rc = ivfdisk_tombstone_head(index, old->head_id, vector_id, version);
    if (old->secondary_head_id != GV_IVFDISK_NO_SECONDARY_HEAD &&
        old->secondary_head_id != old->head_id &&
        ivfdisk_tombstone_head(index, old->secondary_head_id, vector_id, version) != 0) {
        rc = -1;
    }
    return rc;
}

/**
 * @brief Write @p data for @p vector_id to @p heads, superseding any live copy.
 *
 * New copies are appended first at a version above the tombstones that then retire
 * the previous copy, so a reader or a crash at any point sees either the old copy or
 * the new one and the map rebuild picks the new copy regardless of visit order.
 */
static int ivfdisk_write_copies(GV_IVFDiskIndex *index, size_t vector_id, const float *data,
                                const uint64_t *heads, size_t nh)
{
    IVFDiskVectorLoc old = { 0, GV_IVFDISK_NO_SECONDARY_HEAD, 0, 0 };
    int had_live = 0;
    uint32_t base = 0;
    if (vector_id < index->vector_loc_cap) {
        old = index->vector_locs[vector_id];
        base = old.version;
        had_live = old.version > 0 && !old.deleted;
    }
    if (base > UINT32_MAX - 2) return -1;
    uint32_t live_ver = had_live ? base + 2 : base + 1;

    if (ivfdisk_ensure_loc(index, vector_id) != 0) return -1;
    if (ivfdisk_append_entry(index, heads[0], data, vector_id, live_ver, 0) != 0) return -1;
    uint64_t secondary = GV_IVFDISK_NO_SECONDARY_HEAD;
    if (nh > 1 && heads[1] != heads[0] &&
        ivfdisk_append_entry(index, heads[1], data, vector_id, live_ver, 0) == 0) {
        secondary = heads[1];
    }
    (void)ivfdisk_record_loc(index, vector_id, heads[0], secondary, live_ver, 0);

    if (had_live && ivfdisk_tombstone_copies(index, vector_id, &old, base + 1) != 0) return -1;
    return (nh > 1 && heads[1] != heads[0] && secondary == GV_IVFDISK_NO_SECONDARY_HEAD) ? -1 : 0;
}

void ivfdisk_config_init(GV_IVFDiskConfig *config)
{
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->nlist = 64;
    config->nprobe = GV_IVF_DEFAULT_NPROBE;
    config->train_iters = 15;
    config->cache_size_mb = 64;
    config->sector_size = GV_DISK_SECTOR_SIZE_DEFAULT;
    config->max_list_bytes = 64u * 1024u * 1024u;
    config->head_wal_checkpoint_bytes = GV_IVFDISK_HEAD_WAL_CKPT_BYTES_DEFAULT;
    config->head_checkpoint_interval_sec = GV_IVFDISK_HEAD_CKPT_INTERVAL_SEC_DEFAULT;
    config->head_ratio = 0.2f;
    config->border_ratio = 1.15f;
    config->use_hnsw_head = 0;
    config->use_sq8 = 0;
}

GV_IVFDiskIndex *ivfdisk_create(size_t dimension, const GV_IVFDiskConfig *config)
{
    if (dimension == 0) return NULL;

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    if (config) cfg = *config;
    if (!cfg.data_dir || !*cfg.data_dir) return NULL;
    if (cfg.nlist == 0) return NULL;
    cfg.nprobe = ivf_resolve_nprobe(cfg.nprobe, cfg.nlist);
    if (cfg.head_wal_checkpoint_bytes == 0) {
        cfg.head_wal_checkpoint_bytes = GV_IVFDISK_HEAD_WAL_CKPT_BYTES_DEFAULT;
    }
    if (cfg.head_checkpoint_interval_sec == 0) {
        cfg.head_checkpoint_interval_sec = GV_IVFDISK_HEAD_CKPT_INTERVAL_SEC_DEFAULT;
    }

    GV_IVFDiskIndex *idx = (GV_IVFDiskIndex *)gv_calloc(1, sizeof(*idx));
    if (!idx) return NULL;

    idx->dimension = dimension;
    idx->config = cfg;
    idx->head_last_checkpoint_sec = gv_time_now_sec();
    idx->data_dir = gv_dup_cstr(cfg.data_dir);
    size_t centroid_bytes = 0;
    if (ivf_mul3_size(cfg.nlist, dimension, sizeof(float), &centroid_bytes) == 0) {
        idx->centroids = (float *)gv_alloc(centroid_bytes);
    }
    if (!idx->data_dir || !idx->centroids) {
        gv_free(idx->data_dir);
        gv_free(idx->centroids);
        gv_free(idx);
        return NULL;
    }
    idx->config.data_dir = idx->data_dir;

    idx->page_cache = gv_disk_page_cache_create(cfg.cache_size_mb * 1024u * 1024u);
    if (!idx->page_cache) {
        gv_free(idx->data_dir);
        gv_free(idx->centroids);
        gv_free(idx);
        return NULL;
    }
    idx->owns_cache = 1;

    idx->catalog = posting_catalog_open(cfg.data_dir, cfg.sector_size);
    if (!idx->catalog) {
        gv_disk_page_cache_destroy(idx->page_cache);
        gv_free(idx->data_dir);
        gv_free(idx->centroids);
        gv_free(idx);
        return NULL;
    }
    posting_catalog_attach_page_cache(idx->catalog, idx->page_cache);

    return idx;
}

void ivfdisk_destroy(GV_IVFDiskIndex *index)
{
    if (!index) return;
    ivfdisk_drop_head_hnsw(index);
    posting_catalog_close(index->catalog);
    if (index->owns_cache) {
        gv_disk_page_cache_destroy(index->page_cache);
    }
    gv_free(index->vector_locs);
    gv_free(index->data_dir);
    gv_free(index->centroids);
    gv_free(index);
}

static int ivfdisk_check_head_ratio(const GV_IVFDiskIndex *index)
{
    if (!index || index->config.head_ratio <= 0.f) return 0;
    size_t centroid_bytes = index->config.nlist * index->dimension * sizeof(float);
    size_t budget = (size_t)(index->config.head_ratio *
                             (double)(index->config.cache_size_mb * 1024u * 1024u));
    if (budget > 0 && centroid_bytes > budget) return -1;
    return 0;
}

/**
 * @brief Train the coarse centroids of an empty index.
 *
 * Postings already on disk are routed to the current heads, so retraining a
 * non-empty index would strand them; it is rejected. The new centroids are
 * checkpointed so a reopen never replays a stale head log over them.
 */
int ivfdisk_train(GV_IVFDiskIndex *index, const float *data, size_t count)
{
    if (!index || !data || count < index->config.nlist) return -1;
    if (index->total_count > 0 || posting_catalog_segment_count(index->catalog) > 0) return -1;
    if (ivfdisk_check_head_ratio(index) != 0) return -1;

    size_t bytes = index->config.nlist * index->dimension * sizeof(float);
    float *fresh = (float *)gv_alloc(bytes);
    if (!fresh) return -1;
    if (ivf_train_centroids(data, count, index->dimension, index->config.nlist,
                            index->config.train_iters, fresh) != 0) {
        gv_free(fresh);
        return -1;
    }
    float *old = index->centroids;
    int was_trained = index->trained;
    index->centroids = fresh;
    index->trained = 1;
    if (ivfdisk_build_head_hnsw(index) != 0 || ivfdisk_head_checkpoint(index) != 0) {
        index->centroids = old;
        index->trained = was_trained;
        gv_free(fresh);
        if (was_trained) (void)ivfdisk_build_head_hnsw(index);
        else ivfdisk_drop_head_hnsw(index);
        return -1;
    }
    gv_free(old);
    return 0;
}

int ivfdisk_is_trained(const GV_IVFDiskIndex *index)
{
    return index && index->trained;
}

int ivfdisk_insert_routed(GV_IVFDiskIndex *index, const float *data, size_t dimension,
                          size_t vector_id, uint64_t *out_heads, size_t *out_head_count,
                          size_t out_head_cap)
{
    if (!index || !data || dimension != index->dimension || !index->trained) return -1;

    uint64_t heads[2];
    size_t nh = ivfdisk_pick_insert_heads(index, data, heads, 2);
    if (nh == 0) return -1;

    if (ivfdisk_write_copies(index, vector_id, data, heads, nh) != 0) return -1;
    index->total_count++;

    if (out_heads && out_head_cap > 0) {
        size_t ncopy = nh < out_head_cap ? nh : out_head_cap;
        memcpy(out_heads, heads, ncopy * sizeof(uint64_t));
        if (out_head_count) *out_head_count = ncopy;
    } else if (out_head_count) {
        *out_head_count = nh;
    }
    return 0;
}

int ivfdisk_insert(GV_IVFDiskIndex *index, const float *data, size_t dimension, size_t vector_id)
{
    return ivfdisk_insert_routed(index, data, dimension, vector_id, NULL, NULL, 0);
}

typedef struct {
    uint64_t head;
    size_t item;
} IVFDiskBatchRef;

static int ivfdisk_batch_ref_cmp(const void *a, const void *b)
{
    const IVFDiskBatchRef *x = (const IVFDiskBatchRef *)a;
    const IVFDiskBatchRef *y = (const IVFDiskBatchRef *)b;
    if (x->head != y->head) return x->head < y->head ? -1 : 1;
    if (x->item != y->item) return x->item < y->item ? -1 : 1;
    return 0;
}

static int ivfdisk_size_cmp(const void *a, const void *b)
{
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

/**
 * @brief Insert @p count new vectors writing one posting segment per touched head.
 *
 * Ids that are already live or repeat within the batch take the single-vector path
 * so their previous copies are retired in order.
 */
int ivfdisk_insert_batch(GV_IVFDiskIndex *index, const float *data, size_t count,
                         size_t dimension, const size_t *vector_ids)
{
    return ivfdisk_insert_batch_routed(index, data, count, dimension, vector_ids, NULL, NULL);
}

int ivfdisk_insert_batch_routed(GV_IVFDiskIndex *index, const float *data, size_t count,
                                size_t dimension, const size_t *vector_ids, uint64_t *out_heads,
                                uint8_t *out_nheads)
{
    if (!index || (!data && count > 0) || !vector_ids || dimension != index->dimension ||
        !index->trained) {
        return -1;
    }
    if (count == 0) return 0;

    size_t *sorted = (size_t *)gv_alloc(count * sizeof(size_t));
    uint8_t *slow = (uint8_t *)gv_calloc(count, 1);
    uint64_t *heads = (uint64_t *)gv_alloc(count * 2 * sizeof(uint64_t));
    uint8_t *nheads = (uint8_t *)gv_calloc(count, 1);
    uint8_t *written = (uint8_t *)gv_calloc(count, 1);
    IVFDiskBatchRef *refs = (IVFDiskBatchRef *)gv_alloc(count * 2 * sizeof(IVFDiskBatchRef));
    GV_PostingWriteEntry *run = (GV_PostingWriteEntry *)gv_alloc(count * sizeof(GV_PostingWriteEntry));
    int rc = -1;
    if (!sorted || !slow || !heads || !nheads || !written || !refs || !run) goto out;

    memcpy(sorted, vector_ids, count * sizeof(size_t));
    qsort(sorted, count, sizeof(size_t), ivfdisk_size_cmp);
    for (size_t i = 0; i < count; ++i) {
        size_t id = vector_ids[i];
        size_t lo = 0, hi = count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (sorted[mid] < id) lo = mid + 1; else hi = mid;
        }
        int dup = lo + 1 < count && sorted[lo + 1] == id;
        if (dup || ivfdisk_live_loc(index, id) ||
            (id < index->vector_loc_cap && index->vector_locs[id].version == UINT32_MAX)) {
            slow[i] = 1;
        }
    }

    size_t nref = 0;
    for (size_t i = 0; i < count; ++i) {
        if (slow[i]) continue;
        size_t nh = ivfdisk_pick_insert_heads(index, data + i * dimension, heads + i * 2, 2);
        if (nh == 0) goto out;
        if (nh > 1 && heads[i * 2 + 1] == heads[i * 2]) nh = 1;
        nheads[i] = (uint8_t)nh;
        for (size_t h = 0; h < nh; ++h) refs[nref++] = (IVFDiskBatchRef){ heads[i * 2 + h], i };
        if (ivfdisk_ensure_loc(index, vector_ids[i]) != 0) goto out;
    }
    qsort(refs, nref, sizeof(IVFDiskBatchRef), ivfdisk_batch_ref_cmp);

    rc = 0;
    for (size_t r = 0; r < nref && rc == 0;) {
        size_t e = r;
        size_t n = 0;
        while (e < nref && refs[e].head == refs[r].head) {
            size_t i = refs[e].item;
            size_t id = vector_ids[i];
            run[n++] = (GV_PostingWriteEntry){
                .vector_id = (uint64_t)id,
                .version = index->vector_locs[id].version + 1,
                .flags = 0,
                .data = data + i * dimension,
                .codes = NULL
            };
            e++;
        }
        if (ivfdisk_append_entries(index, refs[r].head, run, n, 0) != 0) {
            rc = -1;
            break;
        }
        for (size_t j = r; j < e; ++j) {
            size_t i = refs[j].item;
            written[i] |= (uint8_t)(refs[j].head == heads[i * 2] ? 1 : 2);
        }
        r = e;
    }

    if (out_nheads) memset(out_nheads, 0, count);
    for (size_t i = 0; i < count; ++i) {
        if (slow[i] || !(written[i] & 1)) continue;
        size_t id = vector_ids[i];
        int two = nheads[i] > 1 && (written[i] & 2);
        uint64_t secondary = two ? heads[i * 2 + 1] : GV_IVFDISK_NO_SECONDARY_HEAD;
        (void)ivfdisk_record_loc(index, id, heads[i * 2], secondary,
                                 index->vector_locs[id].version + 1, 0);
        index->total_count++;
        if (out_heads && out_nheads) {
            out_heads[i * 2] = heads[i * 2];
            if (two) out_heads[i * 2 + 1] = heads[i * 2 + 1];
            out_nheads[i] = (uint8_t)(two ? 2 : 1);
        }
    }
    if (rc != 0) goto out;

    for (size_t i = 0; i < count; ++i) {
        if (!slow[i]) continue;
        size_t nh = 0;
        if (ivfdisk_insert_routed(index, data + i * dimension, dimension, vector_ids[i],
                                  out_heads ? out_heads + i * 2 : NULL, &nh, out_heads ? 2 : 0) != 0) {
            rc = -1;
            break;
        }
        if (out_nheads) out_nheads[i] = (uint8_t)nh;
    }

out:
    gv_free(sorted);
    gv_free(slow);
    gv_free(heads);
    gv_free(nheads);
    gv_free(written);
    gv_free(refs);
    gv_free(run);
    return rc;
}

int ivfdisk_insert_to_head(GV_IVFDiskIndex *index, uint64_t head_id, const float *data,
                           size_t dimension, size_t vector_id)
{
    if (!index || !data || dimension != index->dimension || !index->trained) return -1;
    if (head_id >= index->config.nlist) return -1;
    return ivfdisk_write_copies(index, vector_id, data, &head_id, 1);
}

int ivfdisk_delete(GV_IVFDiskIndex *index, size_t vector_id, const float *data)
{
    (void)data;
    if (!index || !index->trained) return -1;
    IVFDiskVectorLoc *loc = ivfdisk_live_loc(index, vector_id);
    if (!loc || loc->version == UINT32_MAX) return -1;

    uint32_t new_ver = loc->version + 1;
    if (ivfdisk_tombstone_head(index, loc->head_id, vector_id, new_ver) != 0) return -1;
    loc->version = new_ver;
    loc->deleted = 1;
    if (loc->secondary_head_id != GV_IVFDISK_NO_SECONDARY_HEAD &&
        loc->secondary_head_id != loc->head_id &&
        ivfdisk_tombstone_head(index, loc->secondary_head_id, vector_id, new_ver) != 0) {
        return -1;
    }
    return 0;
}

int ivfdisk_update(GV_IVFDiskIndex *index, size_t vector_id, const float *new_data,
                   size_t dimension)
{
    if (!index || !new_data || dimension != index->dimension || !index->trained) return -1;
    if (!ivfdisk_live_loc(index, vector_id)) return -1;

    uint64_t heads[2];
    size_t nh = ivfdisk_pick_insert_heads(index, new_data, heads, 2);
    if (nh == 0) return -1;
    return ivfdisk_write_copies(index, vector_id, new_data, heads, nh);
}

int ivfdisk_rebuild_vector_map(GV_IVFDiskIndex *index)
{
    if (!index || !index->catalog) return -1;
    IVFDiskVectorLoc *saved = index->vector_locs;
    size_t saved_cap = index->vector_loc_cap;
    index->vector_locs = NULL;
    index->vector_loc_cap = 0;

    IVFDiskRebuildCtx ctx = { .index = index, .head_id = 0 };
    for (size_t h = 0; h < index->config.nlist; ++h) {
        ctx.head_id = h;
        if (posting_catalog_visit_head(index->catalog, h, ivfdisk_rebuild_visit, &ctx) != 0) {
            gv_free(index->vector_locs);
            index->vector_locs = saved;
            index->vector_loc_cap = saved_cap;
            return -1;
        }
    }
    gv_free(saved);
    return 0;
}

uint64_t ivfdisk_nearest_head(const GV_IVFDiskIndex *index, const float *data)
{
    if (!index || !data || !index->trained) return 0;
    return (uint64_t)ivfdisk_nearest_centroid(index, data);
}

int ivfdisk_search(GV_IVFDiskIndex *index, const float *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type)
{
    if (!index || !query || !results || !index->trained) return -1;
    if (k == 0) return 0;

    IVFDiskHeadDist *heads = (IVFDiskHeadDist *)gv_alloc(index->config.nlist * sizeof(IVFDiskHeadDist));
    IVFDiskHeapItem *heap = (IVFDiskHeapItem *)gv_alloc(k * sizeof(IVFDiskHeapItem));
    size_t probe = 0;
    if (!heads || !heap ||
        ivfdisk_select_probe_heads(index, query, distance_type, heads, &probe) != 0) {
        gv_free(heads);
        gv_free(heap);
        return -1;
    }

    size_t heap_size = 0;
    IVFDiskSearchCtx ctx = {
        .index = index,
        .heap = heap,
        .heap_size = &heap_size,
        .heap_cap = k,
        .query = query,
        .dimension = index->dimension,
        .metric = distance_type
    };

    for (size_t i = 0; i < probe; ++i) {
        if (posting_catalog_visit_head(index->catalog, heads[i].head_id,
                                       ivfdisk_collect_visit, &ctx) != 0) {
            gv_free(heap);
            gv_free(heads);
            return -1;
        }
    }
    gv_free(heads);

    int n = (int)heap_size;
    for (int i = n - 1; i >= 0; --i) {
        results[i].distance = heap[0].dist;
        results[i].id = heap[0].id;
        results[i].is_sparse = 0;
        results[i].sparse_vector = NULL;
        results[i].vector = NULL;

        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            ivfdisk_heap_sift_down(heap, heap_size, 0);
        }
    }
    gv_free(heap);
    return n;
}

void ivfdisk_set_nprobe(GV_IVFDiskIndex *index, size_t nprobe)
{
    if (!index) return;
    index->config.nprobe = ivf_resolve_nprobe(nprobe, index->config.nlist);
}

size_t ivfdisk_get_nprobe(const GV_IVFDiskIndex *index)
{
    return index ? index->config.nprobe : 0;
}

size_t ivfdisk_count(const GV_IVFDiskIndex *index)
{
    return index ? index->total_count : 0;
}

size_t ivfdisk_head_live_count(const GV_IVFDiskIndex *index, uint64_t head_id)
{
    if (!index || !index->catalog) return 0;
    return posting_catalog_head_live_count(index->catalog, head_id);
}

void ivfdisk_get_stats(const GV_IVFDiskIndex *index, GV_IVFDiskStats *out)
{
    if (!index || !out) return;
    memset(out, 0, sizeof(*out));
    out->total_count = index->total_count;
    out->segment_count = posting_catalog_segment_count(index->catalog);
    out->splits = index->maint_splits;
    out->merges = index->maint_merges;
    out->defrags = index->maint_defrags;
    out->reassigns = index->maint_reassigns;
    if (index->page_cache) {
        GV_DiskPageCacheStats cs;
        gv_disk_page_cache_get_stats(index->page_cache, &cs);
        out->cache_hits = cs.cache_hits;
        out->cache_misses = cs.cache_misses;
        out->cached_bytes = cs.used_bytes;
        out->cache_capacity_bytes = cs.max_bytes;
    }
}

int ivfdisk_save(const GV_IVFDiskIndex *index, FILE *out, uint32_t version)
{
    if (!index || !out) return -1;
    (void)version;

    if (write_u32(out, GV_IVFDISK_SAVE_MAGIC) != 0) return -1;
    if (write_u32(out, (uint32_t)index->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.nlist) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.nprobe) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.cache_size_mb) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.sector_size) != 0) return -1;
    if (write_u64(out, (uint64_t)index->config.max_list_bytes) != 0) return -1;
    if (write_u32(out, (uint32_t)index->trained) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.use_hnsw_head) != 0) return -1;
    if (write_u32(out, (uint32_t)index->config.use_sq8) != 0) return -1;
    if (write_f32(out, index->config.head_ratio) != 0) return -1;
    if (write_f32(out, index->config.border_ratio) != 0) return -1;
    if (write_u64(out, (uint64_t)index->total_count) != 0) return -1;

    if (index->trained) {
        size_t nfloats = index->config.nlist * index->dimension;
        if (write_floats(out, index->centroids, nfloats) != 0) return -1;
    }
    return 0;
}

int ivfdisk_load(GV_IVFDiskIndex **index_ptr, FILE *in, size_t dimension,
                 const char *data_dir, uint32_t version)
{
    if (!index_ptr || !in || !data_dir || !*data_dir) return -1;
    (void)version;

    uint32_t magic = 0;
    if (read_u32(in, &magic) != 0 || magic != GV_IVFDISK_SAVE_MAGIC) return -1;

    uint32_t file_dim = 0, nlist = 0, nprobe = 0, train_iters = 0;
    uint32_t cache_mb = 0, sector_size = 0, trained = 0, use_hnsw = 0, use_sq8 = 0;
    uint64_t max_list_bytes = 0, total_count = 0;
    float head_ratio = 0.2f;
    float border_ratio = 1.15f;

    if (read_u32(in, &file_dim) != 0) return -1;
    if (read_u32(in, &nlist) != 0) return -1;
    if (read_u32(in, &nprobe) != 0) return -1;
    if (read_u32(in, &train_iters) != 0) return -1;
    if (read_u32(in, &cache_mb) != 0) return -1;
    if (read_u32(in, &sector_size) != 0) return -1;
    if (read_u64(in, &max_list_bytes) != 0) return -1;
    if (read_u32(in, &trained) != 0) return -1;
    if (read_u32(in, &use_hnsw) != 0) return -1;
    if (read_u32(in, &use_sq8) != 0) return -1;
    if (read_f32(in, &head_ratio) != 0) return -1;
    if (read_f32(in, &border_ratio) != 0) {
        border_ratio = 1.15f;
    }
    if (read_u64(in, &total_count) != 0) return -1;

    if (dimension != 0 && dimension != (size_t)file_dim) return -1;
    if (nlist == 0 || file_dim == 0 || trained > 1 || use_hnsw > 1 || use_sq8 > 1) return -1;
    size_t centroid_bytes;
    if (ivf_mul3_size(nlist, file_dim, sizeof(float), &centroid_bytes) != 0) return -1;
    if (!ivf_load_sizes_plausible(in, 0, centroid_bytes, (int)trained)) return -1;
    if (isnan(head_ratio) || isnan(border_ratio)) return -1;

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = nlist;
    cfg.nprobe = nprobe;
    cfg.train_iters = train_iters;
    cfg.cache_size_mb = cache_mb ? cache_mb : cfg.cache_size_mb;
    cfg.sector_size = sector_size ? sector_size : cfg.sector_size;
    cfg.max_list_bytes = (size_t)max_list_bytes;
    cfg.head_ratio = head_ratio;
    cfg.border_ratio = border_ratio;
    cfg.use_hnsw_head = (int)use_hnsw;
    cfg.use_sq8 = (int)use_sq8;
    cfg.data_dir = data_dir;

    GV_IVFDiskIndex *idx = ivfdisk_create((size_t)file_dim, &cfg);
    if (!idx) return -1;

    idx->trained = (int)trained;
    idx->total_count = (size_t)total_count;

    if (trained) {
        size_t nfloats = idx->config.nlist * idx->dimension;
        if (read_floats(in, idx->centroids, nfloats) != 0) {
            ivfdisk_destroy(idx);
            return -1;
        }
    }

    if (trained && ivfdisk_head_wal_replay(idx) != 0) {
        ivfdisk_destroy(idx);
        return -1;
    }
    if (trained && ivfdisk_rebuild_vector_map(idx) != 0) {
        ivfdisk_destroy(idx);
        return -1;
    }
    if (trained && ivfdisk_build_head_hnsw(idx) != 0) {
        ivfdisk_destroy(idx);
        return -1;
    }

    *index_ptr = idx;
    return 0;
}

size_t ivfdisk_nlist(const GV_IVFDiskIndex *index)
{
    return index ? index->config.nlist : 0;
}

struct GV_PostingCatalog *ivfdisk_catalog(GV_IVFDiskIndex *index)
{
    return index ? index->catalog : NULL;
}

const GV_IVFDiskConfig *ivfdisk_get_config(const GV_IVFDiskIndex *index)
{
    return index ? &index->config : NULL;
}

static int ivfdisk_grow_centroids(GV_IVFDiskIndex *index, size_t new_nlist)
{
    if (!index || new_nlist <= index->config.nlist) return 0;
    size_t bytes = 0;
    if (ivf_mul3_size(new_nlist, index->dimension, sizeof(float), &bytes) != 0) return -1;
    float *tmp = (float *)gv_realloc(index->centroids, bytes);
    if (!tmp) return -1;
    memset(tmp + index->config.nlist * index->dimension, 0,
           (new_nlist - index->config.nlist) * index->dimension * sizeof(float));
    index->centroids = tmp;
    index->config.nlist = new_nlist;
    return 0;
}

static int ivfdisk_head_wal_file_size(GV_IVFDiskIndex *index, size_t *out_bytes)
{
    if (!index || !index->data_dir || !out_bytes) return -1;
    char path[1024];
    if (ivfdisk_path(index, "head_wal.bin", path, sizeof(path)) != 0) return -1;

    FILE *f = fopen(path, "rb");
    if (!f) {
        *out_bytes = 0;
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long sz = ftell(f);
    fclose(f);
    if (sz < 0) return -1;
    *out_bytes = (size_t)sz;
    return 0;
}

/**
 * @brief Durably append one head-log record: [magic][ver][dim][type u8][len][payload][crc].
 *
 * A failed write is rolled back to the previous end so no torn record is left
 * ahead of later appends; a newly created log also has its directory entry synced.
 */
static int ivfdisk_head_wal_append(GV_IVFDiskIndex *index, uint8_t type,
                                   const void *payload, size_t payload_len)
{
    if (!index || !index->data_dir || payload_len > UINT32_MAX) return -1;
    char path[1024];
    if (ivfdisk_path(index, "head_wal.bin", path, sizeof(path)) != 0) return -1;

    FILE *f = fopen(path, "ab");
    if (!f) return -1;
    /* The append position is implementation-defined until the first write; seek so ftell is the tail. */
    /* cppcheck-suppress seekOnAppendedFile */
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long start = ftell(f);
    if (start < 0) {
        fclose(f);
        return -1;
    }

    int rc = 0;
    if (write_u32(f, GV_HEAD_WAL_MAGIC) != 0 ||
        write_u32(f, 1u) != 0 ||
        write_u32(f, (uint32_t)index->dimension) != 0 ||
        write_u8(f, type) != 0 ||
        write_u32(f, (uint32_t)payload_len) != 0 ||
        (payload_len > 0 && write_bytes(f, payload, payload_len) != 0) ||
        write_u32(f, gv_crc32(payload, payload_len)) != 0 ||
        ivfdisk_fsync_stream(f) != 0) {
        rc = -1;
        (void)ivfdisk_truncate_stream(f, start);
    }
    if (fclose(f) != 0) rc = -1;
    if (rc == 0 && start == 0 && gv_fsync_parent_dir(path) != 0) rc = -1;
    if (rc == 0) (void)ivfdisk_head_checkpoint_if_needed(index);
    return rc;
}

/** @brief Log a centroid record of @p type for @p head_id. */
static int ivfdisk_log_centroid(GV_IVFDiskIndex *index, uint8_t type, uint64_t head_id,
                                const float *centroid)
{
    size_t payload_len = 8 + index->dimension * sizeof(float);
    uint8_t *payload = (uint8_t *)gv_alloc(payload_len);
    if (!payload) return -1;
    memcpy(payload, &head_id, 8);
    memcpy(payload + 8, centroid, index->dimension * sizeof(float));
    int rc = ivfdisk_head_wal_append(index, type, payload, payload_len);
    gv_free(payload);
    return rc;
}

/**
 * @brief Add a head; the centroid graph is dropped and rebuilt by maintenance.
 *
 * Probing scans the centroids exactly while the graph is absent, so callers
 * adding several heads pay for one graph build instead of one per head.
 */
int ivfdisk_add_centroid(GV_IVFDiskIndex *index, const float *centroid, uint64_t *out_head_id)
{
    if (!index || !centroid || !index->trained) return -1;
    size_t new_id = index->config.nlist;
    if (ivfdisk_grow_centroids(index, new_id + 1) != 0) return -1;
    memcpy(index->centroids + new_id * index->dimension, centroid,
           index->dimension * sizeof(float));
    if (ivfdisk_log_centroid(index, GV_HEAD_WAL_ADD, (uint64_t)new_id, centroid) != 0) {
        index->config.nlist = new_id;
        return -1;
    }
    ivfdisk_drop_head_hnsw(index);
    if (out_head_id) *out_head_id = (uint64_t)new_id;
    return 0;
}

/** @brief Move a head's centroid; logged before it takes effect. */
int ivfdisk_set_centroid(GV_IVFDiskIndex *index, uint64_t head_id, const float *centroid)
{
    if (!index || !centroid || head_id >= index->config.nlist) return -1;
    if (ivfdisk_log_centroid(index, GV_HEAD_WAL_UPDATE, head_id, centroid) != 0) return -1;
    memcpy(index->centroids + head_id * index->dimension, centroid,
           index->dimension * sizeof(float));
    ivfdisk_drop_head_hnsw(index);
    return 0;
}

float ivfdisk_centroid_dist_sq(const GV_IVFDiskIndex *index, const float *vec, uint64_t head_id)
{
    if (!index || !vec || head_id >= index->config.nlist) return FLT_MAX;
    return gv_l2sq_raw(vec, index->centroids + head_id * index->dimension, index->dimension);
}

/** @brief Rebuild the centroid graph; on failure probing keeps using the exact centroid scan. */
int ivfdisk_rebuild_head_graph(GV_IVFDiskIndex *index)
{
    if (!index) return -1;
    if (ivfdisk_build_head_hnsw(index) == 0) return 0;
    ivfdisk_drop_head_hnsw(index);
    return -1;
}

/** @brief Atomically write all centroids to the checkpoint, then retire the head log. */
int ivfdisk_head_checkpoint(GV_IVFDiskIndex *index)
{
    if (!index || !index->trained || !index->data_dir) return -1;

    char ckpt_path[1024], wal_path[1024];
    if (ivfdisk_path(index, "head_checkpoint.bin", ckpt_path, sizeof(ckpt_path)) != 0 ||
        ivfdisk_path(index, "head_wal.bin", wal_path, sizeof(wal_path)) != 0) {
        return -1;
    }

    GV_AtomicFile af;
    FILE *f = gv_atomic_open(&af, ckpt_path);
    if (!f) return -1;

    size_t nfloats = index->config.nlist * index->dimension;
    int ok = write_u32(f, GV_HEAD_CKPT_MAGIC) == 0 &&
             write_u32(f, 1u) == 0 &&
             write_u32(f, (uint32_t)index->dimension) == 0 &&
             write_u64(f, (uint64_t)index->config.nlist) == 0 &&
             write_floats(f, index->centroids, nfloats) == 0 &&
             write_u32(f, gv_crc32(index->centroids, nfloats * sizeof(float))) == 0;
    if (gv_atomic_commit(&af, ok) != 0) return -1;

    if (remove(wal_path) == 0 && gv_fsync_parent_dir(wal_path) != 0) return -1;
    index->head_last_checkpoint_sec = gv_time_now_sec();
    return 0;
}

int ivfdisk_head_checkpoint_if_needed(GV_IVFDiskIndex *index)
{
    if (!index || !index->trained || !index->data_dir) return 0;

    size_t wal_bytes = 0;
    if (ivfdisk_head_wal_file_size(index, &wal_bytes) != 0) return -1;
    if (wal_bytes == 0) return 0;

    if (wal_bytes >= index->config.head_wal_checkpoint_bytes) {
        return ivfdisk_head_checkpoint(index);
    }

    uint64_t now = gv_time_now_sec();
    if (now >= index->head_last_checkpoint_sec &&
        now - index->head_last_checkpoint_sec >= index->config.head_checkpoint_interval_sec) {
        return ivfdisk_head_checkpoint(index);
    }
    return 0;
}

/** @brief Load the centroid checkpoint if present; it is written atomically, so any defect is corruption. */
static int ivfdisk_load_head_checkpoint(GV_IVFDiskIndex *index, const char *ckpt_path)
{
    FILE *ck = fopen(ckpt_path, "rb");
    if (!ck) return 0;

    uint32_t magic = 0, ver = 0, dim = 0, stored_crc = 0;
    uint64_t nlist = 0;
    int rc = -1;
    if (read_u32(ck, &magic) != 0 || magic != GV_HEAD_CKPT_MAGIC ||
        read_u32(ck, &ver) != 0 ||
        read_u32(ck, &dim) != 0 || dim != index->dimension ||
        read_u64(ck, &nlist) != 0 || nlist == 0 || nlist > SIZE_MAX) {
        goto done;
    }
    size_t bytes = 0;
    if (ivf_mul3_size((size_t)nlist, index->dimension, sizeof(float), &bytes) != 0 ||
        !ivf_load_sizes_plausible(ck, 0, bytes, 1)) {
        goto done;
    }
    float *buf = (float *)gv_alloc(bytes);
    if (!buf) goto done;
    if (read_floats(ck, buf, (size_t)nlist * index->dimension) != 0 ||
        read_u32(ck, &stored_crc) != 0 || stored_crc != gv_crc32(buf, bytes) ||
        ivfdisk_grow_centroids(index, (size_t)nlist) != 0) {
        gv_free(buf);
        goto done;
    }
    memcpy(index->centroids, buf, bytes);
    gv_free(buf);
    rc = 0;
done:
    fclose(ck);
    return rc;
}

/** @brief Apply one CRC-valid head-log record; -1 when its contents are inconsistent. */
static int ivfdisk_apply_head_record(GV_IVFDiskIndex *index, uint32_t type,
                                     const uint8_t *payload, size_t plen)
{
    size_t vbytes = index->dimension * sizeof(float);
    if (type == GV_HEAD_WAL_ADD || type == GV_HEAD_WAL_UPDATE) {
        if (plen < 8 + vbytes) return -1;
        uint64_t hid = 0;
        memcpy(&hid, payload, 8);
        if (hid >= SIZE_MAX / 2) return -1;
        if (hid >= index->config.nlist) {
            if (type != GV_HEAD_WAL_ADD) return -1;
            if (ivfdisk_grow_centroids(index, (size_t)hid + 1) != 0) return -1;
        }
        memcpy(index->centroids + hid * index->dimension, payload + 8, vbytes);
        return 0;
    }
    if (type == GV_HEAD_WAL_SPLIT) {
        if (plen < 16) return -1;
        uint64_t src = 0, neu = 0;
        memcpy(&src, payload, 8);
        memcpy(&neu, payload + 8, 8);
        uint64_t maxc = src > neu ? src : neu;
        if (maxc >= SIZE_MAX / 2) return -1;
        if (maxc >= index->config.nlist &&
            ivfdisk_grow_centroids(index, (size_t)maxc + 1) != 0) {
            return -1;
        }
        if (plen >= 16 + vbytes) {
            memcpy(index->centroids + neu * index->dimension, payload + 16, vbytes);
        }
        if (plen >= 16 + 2 * vbytes) {
            memcpy(index->centroids + src * index->dimension, payload + 16 + vbytes, vbytes);
        }
        return 0;
    }
    return -1;
}

static uint32_t ivfdisk_get_u32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/**
 * @brief Restore centroids from the checkpoint and replay the head log over them.
 *
 * Records are fsynced one at a time, so the first incomplete or CRC-failing record
 * marks a torn tail: replay stops there and the log is truncated to the last good
 * record. A CRC-valid record that does not fit this index is corruption.
 */
int ivfdisk_head_wal_replay(GV_IVFDiskIndex *index)
{
    if (!index || !index->data_dir) return 0;

    char ckpt_path[1024], wal_path[1024];
    if (ivfdisk_path(index, "head_checkpoint.bin", ckpt_path, sizeof(ckpt_path)) != 0 ||
        ivfdisk_path(index, "head_wal.bin", wal_path, sizeof(wal_path)) != 0) {
        return -1;
    }
    if (ivfdisk_load_head_checkpoint(index, ckpt_path) != 0) return -1;

    FILE *wal = fopen(wal_path, "r+b");
    if (!wal) return 0;
    if (fseek(wal, 0, SEEK_END) != 0) { fclose(wal); return -1; }
    long fsz = ftell(wal);
    if (fsz < 0 || fseek(wal, 0, SEEK_SET) != 0) { fclose(wal); return -1; }

    size_t size = (size_t)fsz;
    uint8_t *buf = size > 0 ? (uint8_t *)gv_alloc(size) : NULL;
    if (size > 0 && (!buf || fread(buf, 1, size, wal) != size)) {
        gv_free(buf);
        fclose(wal);
        return -1;
    }

    size_t max_payload = 16 + 2 * index->dimension * sizeof(float);
    size_t off = 0;
    int rc = 0;
    while (off < size) {
        if (size - off < GV_HEAD_WAL_HDR_BYTES + 4) break;
        const uint8_t *h = buf + off;
        uint32_t magic = ivfdisk_get_u32(h);
        uint32_t dim = ivfdisk_get_u32(h + 8);
        uint32_t type = h[12];
        uint32_t plen = ivfdisk_get_u32(h + 13);
        if (magic != GV_HEAD_WAL_MAGIC || plen > max_payload ||
            size - off - GV_HEAD_WAL_HDR_BYTES - 4 < plen) {
            break;
        }
        const uint8_t *payload = h + GV_HEAD_WAL_HDR_BYTES;
        if (ivfdisk_get_u32(payload + plen) != gv_crc32(payload, plen)) break;
        if (dim != index->dimension ||
            ivfdisk_apply_head_record(index, type, payload, plen) != 0) {
            rc = -1;
            break;
        }
        off += GV_HEAD_WAL_HDR_BYTES + plen + 4;
    }
    gv_free(buf);

    if (rc == 0 && off < size && ivfdisk_truncate_stream(wal, (long)off) != 0) rc = -1;
    if (fclose(wal) != 0) rc = -1;
    return rc;
}

size_t ivfdisk_dimension(const GV_IVFDiskIndex *index)
{
    return index ? index->dimension : 0;
}

const char *ivfdisk_data_dir_path(const GV_IVFDiskIndex *index)
{
    return index ? index->data_dir : NULL;
}

int ivfdisk_maint_is_current(const GV_IVFDiskIndex *index, size_t vector_id, uint32_t version)
{
    if (!index) return 0;
    const IVFDiskVectorLoc *loc = ivfdisk_live_loc(index, vector_id);
    return loc && loc->version == version;
}

void ivfdisk_maint_move_loc(GV_IVFDiskIndex *index, size_t vector_id, uint64_t from_head,
                            uint64_t to_head)
{
    if (!index) return;
    IVFDiskVectorLoc *loc = ivfdisk_live_loc(index, vector_id);
    if (!loc) return;
    if (loc->head_id == from_head) loc->head_id = to_head;
    else if (loc->secondary_head_id == from_head) loc->secondary_head_id = to_head;
    if (loc->secondary_head_id == loc->head_id) {
        loc->secondary_head_id = GV_IVFDISK_NO_SECONDARY_HEAD;
    }
}

int ivfdisk_maint_move(GV_IVFDiskIndex *index, size_t vector_id, uint32_t version,
                       uint64_t to_head, const float *data)
{
    if (!index || !data || to_head >= index->config.nlist) return -1;
    if (!ivfdisk_maint_is_current(index, vector_id, version)) return 0;
    if (ivfdisk_write_copies(index, vector_id, data, &to_head, 1) != 0) return -1;
    return 1;
}

void ivfdisk_maint_inc_split(GV_IVFDiskIndex *index) { if (index) index->maint_splits++; }
void ivfdisk_maint_inc_merge(GV_IVFDiskIndex *index) { if (index) index->maint_merges++; }
void ivfdisk_maint_inc_defrag(GV_IVFDiskIndex *index) { if (index) index->maint_defrags++; }
void ivfdisk_maint_add_reassign(GV_IVFDiskIndex *index, size_t count)
{
    if (index) index->maint_reassigns += count;
}
