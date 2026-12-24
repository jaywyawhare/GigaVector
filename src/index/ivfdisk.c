/**
 * @file ivfdisk.c
 * @brief IVF head in RAM + on-disk posting lists per centroid (SPANN-style hybrid).
 */

#include "index/ivfdisk.h"
#include "core/scope.h"
#include "core/memory.h"
#include "core/compat.h"
#include "core/atomic_file.h"

#include <errno.h>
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
#include "index/ivf_parallel.h"
#include "index/rabitq_code.h"
#include "schema/vector.h"
#include "search/distance.h"
#include "storage/db_index_ops.h"
#include "storage/disk_layout.h"
#include "storage/disk_page_cache.h"
#include "storage/posting_list.h"

typedef struct {
    float dist;
    size_t id;
} IVFDiskHeapItem;

/** Where a vector's current copies are, in 12 bytes because there is one per vector id. */
typedef struct {
    uint32_t head;
    uint32_t secondary;     /**< Second head holding a copy, or IVFDISK_NO_HEAD. */
    uint32_t version;       /**< Version of the newest entry; 0 when the id was never used. */
} IVFDiskVectorLoc;

/** Codes of the centroids themselves, relative to their mean. */
typedef struct {
    size_t count;
    float *mean;
    uint8_t *codes;
    GV_RbqFactor *factors;
} IVFDiskHeadCodes;

#define IVFDISK_NO_HEAD       UINT32_MAX
#define IVFDISK_DELETED       0x80000000u   /**< Set in IVFDiskVectorLoc.head when the newest entry is a delete. */
#define IVFDISK_CODE_SEED     0x47564956464b3144ull
#define IVFDISK_HEAD_CODE_MIN 256u
#define IVFDISK_MIN_NPROBE    16u
#define IVFDISK_PROBE_WINDOW  32u
#define IVFDISK_RERANK_BATCH  32u
#define IVFDISK_FEW_ALLOWED   8u
#define IVFDISK_LOAD_WINDOW   64u
#define IVFDISK_READ_BATCH    256u
#define IVFDISK_FOLD_BYTES    (8u * 1024u * 1024u)
#define IVFDISK_ROUTE_BLOCK   256u
#define IVFDISK_STATE_BYTES   64u

#define GV_HEAD_WAL_MAGIC     0x47564857u
#define GV_HEAD_CKPT_MAGIC    0x47564843u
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
    float *rot_centroids;
    size_t head_cap;
    uint32_t *head_live;
    uint32_t *head_crc;
    GV_RbqCodec *codec;
    IVFDiskHeadCodes head_codes;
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
    int head_wal_torn;      /**< The head log may end in part of a failed record; a checkpoint must replace it. */
};

/** @brief Flush @p f and force its contents to stable storage. */
static int ivfdisk_fsync_stream(FILE *f)
{
    if (fflush(f) != 0) return -1;
    return gv_fsync_file(f) == 0 ? 0 : -1;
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

static void ivfdisk_head_codes_drop(GV_IVFDiskIndex *idx)
{
    gv_free(idx->head_codes.mean);
    gv_free(idx->head_codes.codes);
    gv_free(idx->head_codes.factors);
    memset(&idx->head_codes, 0, sizeof(idx->head_codes));
}

/** @brief Rebuild the centroid codes; without them ranking scans every centroid exactly. */
static void ivfdisk_head_codes_build(GV_IVFDiskIndex *idx)
{
    size_t n = idx->config.nlist, bits = gv_rbq_bits(idx->codec);
    ivfdisk_head_codes_drop(idx);
    if (!idx->trained || n < IVFDISK_HEAD_CODE_MIN) return;
    IVFDiskHeadCodes hc = {
        .mean = (float *)gv_calloc(bits, sizeof(float)),
        .codes = (uint8_t *)gv_alloc(gv_rbq_codes_size(bits, n)),
        .factors = (GV_RbqFactor *)gv_alloc(n * sizeof(GV_RbqFactor))
    };
    uint8_t *plain = (uint8_t *)gv_alloc(n * (bits / 8));
    idx->head_codes = hc;
    if (!hc.mean || !hc.codes || !hc.factors || !plain) {
        gv_free(plain);
        ivfdisk_head_codes_drop(idx);
        return;
    }
    for (size_t h = 0; h < n; ++h) {
        const float *c = idx->rot_centroids + h * bits;
        for (size_t d = 0; d < bits; ++d) hc.mean[d] += c[d];
    }
    for (size_t d = 0; d < bits; ++d) hc.mean[d] /= (float)n;
    for (size_t h = 0; h < n; ++h) {
        gv_rbq_encode(idx->codec, idx->rot_centroids + h * bits, hc.mean, plain + h * (bits / 8), &hc.factors[h]);
    }
    gv_rbq_pack(bits, plain, n, hc.codes);
    gv_free(plain);
    idx->head_codes.count = n;
}

static int ivfdisk_cand_cmp(const void *a, const void *b)
{
    float x = ((const IVFDiskHeapItem *)a)->dist, y = ((const IVFDiskHeapItem *)b)->dist;
    return (x > y) - (x < y);
}

/** @brief The @p m heads nearest to a query (squared L2), nearest first; returns how many were written. */
static size_t ivfdisk_rank_heads(const GV_IVFDiskIndex *idx, const float *query, const float *rot_query, size_t m,
                                 IVFDiskHeapItem *out)
{
    size_t n = idx->config.nlist, bits = gv_rbq_bits(idx->codec), nout = 0;
    const IVFDiskHeadCodes *hc = &idx->head_codes;
    if (m > n) m = n;
    if (m == 0) return 0;
    GV_RbqQuery q = { 0 };
    float *est = NULL;
    if (hc->count == n && m * 4 < n) {
        est = (float *)gv_alloc(n * 2 * sizeof(float));
        if (est && gv_rbq_query_init(&q, idx->codec) != 0) {
            gv_free(est);
            est = NULL;
        }
    }
    if (est) {
        float *low = est + n;
        gv_rbq_query_center(&q, idx->codec, rot_query, hc->mean);
        gv_rbq_scan(&q, bits, hc->codes, hc->factors, n, est, low);
        for (size_t h = 0; h < n; ++h) {
            float high = 2.0f * est[h] - low[h];
            if (nout < m || high < out[0].dist) ivfdisk_heap_push(out, &nout, m, (IVFDiskHeapItem){ high, h });
        }
        float limit = out[0].dist;
        nout = 0;
        for (size_t h = 0; h < n; ++h) {
            if (low[h] > limit || (nout == m && low[h] >= out[0].dist)) continue;
            float d = gv_l2sq_raw(query, idx->centroids + h * idx->dimension, idx->dimension);
            ivfdisk_heap_push(out, &nout, m, (IVFDiskHeapItem){ d, h });
        }
    } else {
        float d[256];
        for (size_t h = 0; h < n; h += 256) {
            size_t c = n - h < 256 ? n - h : 256;
            gv_l2sq_rows(query, idx->centroids + h * idx->dimension, c, idx->dimension, d);
            for (size_t i = 0; i < c; ++i) {
                ivfdisk_heap_push(out, &nout, m, (IVFDiskHeapItem){ isnan(d[i]) ? INFINITY : d[i], h + i });
            }
        }
    }
    gv_rbq_query_free(&q);
    gv_free(est);
    qsort(out, nout, sizeof(*out), ivfdisk_cand_cmp);
    return nout;
}

/** @brief The nearest head, plus the second nearest when it is within border_ratio of it. */
static size_t ivfdisk_pick_insert_heads(const GV_IVFDiskIndex *idx, const float *vec, uint64_t heads[2])
{
    IVFDiskHeapItem nearby[2];
    float *rot = (float *)gv_alloc(gv_rbq_bits(idx->codec) * sizeof(float));
    if (!rot) return 0;
    gv_rbq_rotate(idx->codec, vec, rot);
    size_t n = ivfdisk_rank_heads(idx, vec, rot, idx->config.border_ratio > 0.f ? 2 : 1, nearby);
    gv_free(rot);
    for (size_t i = 0; i < n; ++i) heads[i] = nearby[i].id;
    if (n == 2 && nearby[0].dist > 0.f && nearby[1].dist > nearby[0].dist * idx->config.border_ratio) n = 1;
    return n;
}

static int ivfdisk_ensure_loc(GV_IVFDiskIndex *idx, size_t vector_id)
{
    if (vector_id < idx->vector_loc_cap) return 0;
    if (vector_id > SIZE_MAX / 4 / sizeof(IVFDiskVectorLoc)) return -1;
    size_t new_cap = idx->vector_loc_cap + idx->vector_loc_cap / 4 + 256;
    if (new_cap <= vector_id) new_cap = vector_id + 1;
    IVFDiskVectorLoc *tmp =
        (IVFDiskVectorLoc *)gv_realloc(idx->vector_locs, new_cap * sizeof(IVFDiskVectorLoc));
    if (!tmp) return -1;
    for (size_t i = idx->vector_loc_cap; i < new_cap; ++i) tmp[i] = (IVFDiskVectorLoc){ 0, IVFDISK_NO_HEAD, 0 };
    idx->vector_locs = tmp;
    idx->vector_loc_cap = new_cap;
    return 0;
}

/** @brief 1 when @p loc names a vector that exists. */
static int ivfdisk_loc_live(const IVFDiskVectorLoc *loc)
{
    return loc->version != 0 && !(loc->head & IVFDISK_DELETED);
}

/** @brief Add @p delta to the live counts of the heads holding @p loc, if it is live. */
static void ivfdisk_loc_count(GV_IVFDiskIndex *idx, const IVFDiskVectorLoc *loc, int delta)
{
    if (!ivfdisk_loc_live(loc)) return;
    if (loc->head < idx->head_cap) idx->head_live[loc->head] += (uint32_t)delta;
    if (loc->secondary < idx->head_cap) idx->head_live[loc->secondary] += (uint32_t)delta;
}

/** @brief Replace the location of @p vector_id (already within capacity), keeping the live counts right. */
static void ivfdisk_set_loc(GV_IVFDiskIndex *idx, size_t vector_id, IVFDiskVectorLoc loc)
{
    ivfdisk_loc_count(idx, &idx->vector_locs[vector_id], -1);
    idx->vector_locs[vector_id] = loc;
    ivfdisk_loc_count(idx, &loc, 1);
}

/** @brief Location of a live vector, or NULL when @p vector_id is unknown or deleted. */
static IVFDiskVectorLoc *ivfdisk_live_loc(const GV_IVFDiskIndex *idx, size_t vector_id)
{
    if (vector_id >= idx->vector_loc_cap) return NULL;
    IVFDiskVectorLoc *loc = &idx->vector_locs[vector_id];
    return ivfdisk_loc_live(loc) ? loc : NULL;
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
    hcfg.efSearch = ivfdisk_get_nprobe(idx) * 8;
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

/** @brief Heads to probe, nearest first, at most @p want of them. */
static size_t ivfdisk_select_probe_heads(const GV_IVFDiskIndex *idx, const float *query, const float *rot_query,
                                         GV_DistanceType metric, size_t want, IVFDiskHeapItem *out)
{
    if (idx->head_hnsw && metric != GV_DISTANCE_COSINE) {
        GV_Vector qv = { .data = (float *)query, .dimension = idx->dimension, .metadata = NULL };
        GV_SearchResult *hres = (GV_SearchResult *)gv_calloc(want, sizeof(GV_SearchResult));
        int found = hres ? gv_hnsw_search(idx->head_hnsw, &qv, want, hres, GV_DISTANCE_EUCLIDEAN, NULL, NULL) : 0;
        for (int i = 0; i < found; ++i) {
            out[i] = (IVFDiskHeapItem){ hres[i].distance, hres[i].id };
            vector_destroy((GV_Vector *)hres[i].vector);
        }
        gv_free(hres);
        if (found > 0) return (size_t)found;
    }
    if (metric != GV_DISTANCE_COSINE) return ivfdisk_rank_heads(idx, query, rot_query, want, out);
    size_t *ids = (size_t *)gv_alloc(want * sizeof(size_t));
    size_t n = ids ? ivf_select_probes_metric(query, idx->centroids, idx->config.nlist, idx->dimension, want, metric, ids) : 0;
    for (size_t i = 0; i < n; ++i) out[i] = (IVFDiskHeapItem){ 0.0f, ids[i] };
    gv_free(ids);
    return n;
}

/** @brief Fold one stored entry into the location map: the highest version wins, an equal one is a replica. */
static int ivfdisk_rebuild_entry(GV_IVFDiskIndex *idx, uint64_t head_id, uint64_t vector_id, uint32_t version, int deleted)
{
    if (vector_id >= SIZE_MAX || ivfdisk_ensure_loc(idx, (size_t)vector_id) != 0) return -1;
    IVFDiskVectorLoc *loc = &idx->vector_locs[vector_id];
    uint32_t head = (uint32_t)head_id;
    if (version > loc->version) {
        *loc = (IVFDiskVectorLoc){ head | (deleted ? IVFDISK_DELETED : 0), IVFDISK_NO_HEAD, version };
    } else if (version == loc->version) {
        if (deleted) loc->head |= IVFDISK_DELETED;
        else if (ivfdisk_loc_live(loc) && head != loc->head && loc->secondary == IVFDISK_NO_HEAD) loc->secondary = head;
    }
    return 0;
}

typedef struct {
    GV_IVFDiskIndex *index;
    uint64_t head_id;
} IVFDiskRebuildCtx;

static int ivfdisk_rebuild_visit(void *ctx, const GV_PostingEntry *entry)
{
    IVFDiskRebuildCtx *rc = (IVFDiskRebuildCtx *)ctx;
    return ivfdisk_rebuild_entry(rc->index, rc->head_id, entry->vector_id, entry->version,
                                 (entry->flags & GV_POSTING_FLAG_DELETED) != 0);
}

/** @brief A catalog write of @p n entries to @p head_id with that head's current centroid. */
static GV_PostingHeadWrite ivfdisk_head_write(const GV_IVFDiskIndex *index, uint64_t head_id,
                                              const GV_PostingWriteEntry *entries, size_t n, int replace)
{
    return (GV_PostingHeadWrite){
        .head_id = head_id,
        .entries = entries,
        .entry_count = n,
        .centroid = index->centroids + head_id * index->dimension,
        .rot_centroid = index->rot_centroids + head_id * gv_rbq_bits(index->codec),
        .replace = replace
    };
}

/** One head's share of a write being assembled. */
typedef struct {
    uint64_t head;
    GV_PostingWriteEntry entry;
} IVFDiskPut;

static int ivfdisk_put_cmp(const void *a, const void *b)
{
    const IVFDiskPut *x = (const IVFDiskPut *)a, *y = (const IVFDiskPut *)b;
    if (x->head != y->head) return x->head < y->head ? -1 : 1;
    if (x->entry.vector_id != y->entry.vector_id) return x->entry.vector_id < y->entry.vector_id ? -1 : 1;
    return (x->entry.version > y->entry.version) - (x->entry.version < y->entry.version);
}

/** @brief 1 when @p head_id holds the current copy of @p id, which has version @p version. */
static int ivfdisk_head_holds(const GV_IVFDiskIndex *index, uint64_t id, uint32_t version, uint64_t head_id)
{
    const IVFDiskVectorLoc *loc = id < index->vector_loc_cap ? ivfdisk_live_loc(index, (size_t)id) : NULL;
    return loc && loc->version == version && (loc->head == head_id || loc->secondary == head_id);
}

/** Merged contents of the heads whose small segments a commit folds. */
typedef struct {
    GV_PostingWriteEntry *entries;
    float *rows;
} IVFDiskFold;

/** @brief Order by id, newest version first, a delete marker before a row of the same version. */
static int ivfdisk_newest_cmp(const void *a, const void *b)
{
    const GV_PostingWriteEntry *x = (const GV_PostingWriteEntry *)a, *y = (const GV_PostingWriteEntry *)b;
    if (x->vector_id != y->vector_id) return x->vector_id < y->vector_id ? -1 : 1;
    if (x->version != y->version) return x->version > y->version ? -1 : 1;
    return (y->flags & GV_POSTING_FLAG_DELETED) - (x->flags & GV_POSTING_FLAG_DELETED);
}

/** @brief Read @p n vectors into @p rows a batch at a time. */
static int ivfdisk_read_rows(GV_IVFDiskIndex *index, const GV_PostingVectorLoc *at, size_t n, float *rows)
{
    int rc = 0;
    for (size_t i = 0; i < n && rc == 0; i += IVFDISK_READ_BATCH) {
        size_t m = n - i < IVFDISK_READ_BATCH ? n - i : IVFDISK_READ_BATCH;
        rc = posting_catalog_read_vectors(index->catalog, at + i, m, index->dimension, 0, rows + i * index->dimension);
    }
    return rc;
}

/**
 * @brief Turn writes to heads with many small segments into replacements of those segments.
 *
 * Without this every single-row write would leave one more segment for each search to read. The writes are
 * left as they were when the old segments cannot be read.
 */
static void ivfdisk_fold_tails(GV_IVFDiskIndex *index, GV_PostingHeadWrite *writes, size_t nw, IVFDiskFold *fold)
{
    size_t budget = IVFDISK_FOLD_BYTES, m = 0, cap = 0, old = 0, nrows = 0, nblocks = 0, n = 0, b = 0, dim = index->dimension;
    memset(fold, 0, sizeof(*fold));
    GV_PostingHeadWrite *next = (GV_PostingHeadWrite *)gv_alloc(nw * sizeof(*next));
    GV_PostingTail *tails = (GV_PostingTail *)gv_alloc(nw * sizeof(*tails));
    size_t *which = (size_t *)gv_alloc(nw * sizeof(*which));
    uint64_t *heads = (uint64_t *)gv_alloc(nw * sizeof(*heads));
    GV_PostingVectorLoc *at = NULL;
    GV_PostingBlock *blocks = NULL;
    int rc = next && tails && which && heads ? 0 : -1;
    for (size_t i = 0; i < nw && rc == 0; ++i) {
        posting_catalog_tail(index->catalog, writes[i].head_id, budget, &tails[m]);
        if (tails[m].records == 0) continue;
        budget -= tails[m].bytes;
        old += tails[m].records;
        cap += tails[m].records + writes[i].entry_count;
        heads[m] = writes[i].head_id;
        which[m++] = i;
    }
    if (rc != 0 || m == 0) goto done;
    fold->entries = (GV_PostingWriteEntry *)gv_alloc(cap * sizeof(*fold->entries));
    fold->rows = (float *)gv_alloc(old * dim * sizeof(float));
    at = (GV_PostingVectorLoc *)gv_alloc(old * sizeof(*at));
    if (!fold->entries || !fold->rows || !at ||
        posting_catalog_load_blocks(index->catalog, heads, m, dim, index->codec, &blocks, &nblocks) != 0) {
        goto done;
    }
    for (size_t j = 0; j < m; ++j) {
        GV_PostingWriteEntry *e = fold->entries + n;
        size_t ne = writes[which[j]].entry_count, kept = 0;
        memcpy(e, writes[which[j]].entries, ne * sizeof(*e));
        for (; b < nblocks && blocks[b].head_id == heads[j]; ++b) {
            const GV_PostingBlock *bl = &blocks[b];
            if (bl->legacy || bl->sequence < tails[j].from) continue;
            for (size_t i = 0; i < bl->count; ++i) {
                GV_PostingWriteEntry w = { .vector_id = bl->ids[i], .version = bl->versions[i] };
                if (i >= bl->vector_count) {
                    if (tails[j].whole) continue;
                    w.flags = GV_POSTING_FLAG_DELETED;
                } else {
                    if (!ivfdisk_head_holds(index, bl->ids[i], bl->versions[i], bl->head_id)) continue;
                    w.data = fold->rows + nrows * dim;
                    at[nrows++] = posting_block_vector(bl, i, dim);
                }
                e[ne++] = w;
            }
        }
        qsort(e, ne, sizeof(*e), ivfdisk_newest_cmp);
        for (size_t i = 0; i < ne; ++i) {
            if (kept == 0 || e[kept - 1].vector_id != e[i].vector_id) e[kept++] = e[i];
        }
        n += kept;
        next[j] = ivfdisk_head_write(index, heads[j], e, kept, 1);
        next[j].replace_from = tails[j].from;
    }
    if (ivfdisk_read_rows(index, at, nrows, fold->rows) != 0) goto done;
    for (size_t j = 0; j < m; ++j) writes[which[j]] = next[j];

done:
    posting_blocks_free(blocks, nblocks);
    gv_free(at);
    gv_free(next);
    gv_free(tails);
    gv_free(which);
    gv_free(heads);
}

/** @brief Commit @p n entries, in any order, as one atomic step; reorders @p puts. */
static int ivfdisk_commit_puts(GV_IVFDiskIndex *index, IVFDiskPut *puts, size_t n)
{
    if (n == 0) return 0;
    GV_PostingWriteEntry *entries = (GV_PostingWriteEntry *)gv_alloc(n * sizeof(*entries));
    GV_PostingHeadWrite *writes = (GV_PostingHeadWrite *)gv_alloc(n * sizeof(*writes));
    int rc = -1;
    if (entries && writes) {
        qsort(puts, n, sizeof(*puts), ivfdisk_put_cmp);
        size_t nw = 0;
        for (size_t i = 0; i < n; ++i) {
            entries[i] = puts[i].entry;
            if (i == 0 || puts[i].head != puts[i - 1].head) {
                writes[nw++] = ivfdisk_head_write(index, puts[i].head, &entries[i], 0, 0);
            }
            writes[nw - 1].entry_count++;
        }
        IVFDiskFold fold;
        ivfdisk_fold_tails(index, writes, nw, &fold);
        rc = posting_catalog_commit(index->catalog, writes, nw, index->dimension, index->codec, index->config.use_sq8);
        gv_free(fold.entries);
        gv_free(fold.rows);
    }
    gv_free(entries);
    gv_free(writes);
    return rc;
}

/** @brief Delete markers for every head holding the copies of @p loc; returns how many were written. */
static size_t ivfdisk_put_tombstones(IVFDiskPut *puts, size_t vector_id, const IVFDiskVectorLoc *loc, uint32_t version)
{
    IVFDiskPut p = { .head = loc->head & ~IVFDISK_DELETED,
                     .entry = { .vector_id = vector_id, .version = version, .flags = GV_POSTING_FLAG_DELETED } };
    puts[0] = p;
    if (loc->secondary == IVFDISK_NO_HEAD || loc->secondary == p.head) return 1;
    p.head = loc->secondary;
    puts[1] = p;
    return 2;
}

/**
 * @brief Queue new copies of a vector in @p heads, with delete markers for the copies they supersede.
 * @param loc - receives the location to record once the puts are committed
 * @return entries written (at most 4), or 0 when the version counter is exhausted
 */
static size_t ivfdisk_put_vector(const GV_IVFDiskIndex *index, IVFDiskPut *puts, size_t vector_id, const float *data,
                                 const uint64_t *heads, size_t nh, IVFDiskVectorLoc *loc)
{
    IVFDiskVectorLoc old = { 0, IVFDISK_NO_HEAD, 0 };
    if (vector_id < index->vector_loc_cap) old = index->vector_locs[vector_id];
    if (old.version > UINT32_MAX - 2) return 0;
    size_t n = 0;
    uint32_t version = old.version + 1;
    if (ivfdisk_loc_live(&old)) n = ivfdisk_put_tombstones(puts, vector_id, &old, version++);
    if (nh > 1 && heads[1] == heads[0]) nh = 1;
    for (size_t i = 0; i < nh; ++i) {
        puts[n++] = (IVFDiskPut){ .head = heads[i],
                                  .entry = { .vector_id = vector_id, .version = version, .data = data } };
    }
    *loc = (IVFDiskVectorLoc){ (uint32_t)heads[0], nh > 1 ? (uint32_t)heads[1] : IVFDISK_NO_HEAD, version };
    return n;
}

/** @brief Durably write @p data for @p vector_id to @p heads, superseding any live copy. */
static int ivfdisk_write_copies(GV_IVFDiskIndex *index, size_t vector_id, const float *data,
                                const uint64_t *heads, size_t nh)
{
    IVFDiskPut puts[4];
    IVFDiskVectorLoc loc;
    if (ivfdisk_ensure_loc(index, vector_id) != 0) return -1;
    size_t n = ivfdisk_put_vector(index, puts, vector_id, data, heads, nh, &loc);
    if (n == 0 || ivfdisk_commit_puts(index, puts, n) != 0) return -1;
    ivfdisk_set_loc(index, vector_id, loc);
    return 0;
}

void ivfdisk_config_init(GV_IVFDiskConfig *config)
{
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->train_iters = 10;
    config->cache_size_mb = 256;
    config->sector_size = GV_DISK_SECTOR_SIZE_DEFAULT;
    config->max_list_bytes = 2u * 1024u * 1024u;
    config->head_wal_checkpoint_bytes = GV_IVFDISK_HEAD_WAL_CKPT_BYTES_DEFAULT;
    config->head_checkpoint_interval_sec = GV_IVFDISK_HEAD_CKPT_INTERVAL_SEC_DEFAULT;
    config->head_ratio = 0.2f;
    config->border_ratio = 1.15f;
}

/** @brief Make room for @p nlist heads; existing ones keep their contents. */
static int ivfdisk_reserve_heads(GV_IVFDiskIndex *idx, size_t nlist)
{
    if (nlist <= idx->head_cap) return 0;
    size_t cap = idx->head_cap + idx->head_cap / 4, bits = gv_rbq_bits(idx->codec), cb = 0, rb = 0;
    if (cap < nlist) cap = nlist;
    if (cap >= IVFDISK_DELETED || ivf_mul3_size(cap, idx->dimension, sizeof(float), &cb) != 0 ||
        ivf_mul3_size(cap, bits, sizeof(float), &rb) != 0) {
        return -1;
    }
    float *c = (float *)gv_realloc(idx->centroids, cb);
    if (!c) return -1;
    idx->centroids = c;
    float *r = (float *)gv_realloc(idx->rot_centroids, rb);
    if (!r) return -1;
    idx->rot_centroids = r;
    uint32_t *live = (uint32_t *)gv_realloc(idx->head_live, cap * sizeof(uint32_t));
    if (!live) return -1;
    idx->head_live = live;
    uint32_t *crc = (uint32_t *)gv_realloc(idx->head_crc, cap * sizeof(uint32_t));
    if (!crc) return -1;
    idx->head_crc = crc;
    memset(c + idx->head_cap * idx->dimension, 0, (cap - idx->head_cap) * idx->dimension * sizeof(float));
    memset(r + idx->head_cap * bits, 0, (cap - idx->head_cap) * bits * sizeof(float));
    memset(live + idx->head_cap, 0, (cap - idx->head_cap) * sizeof(uint32_t));
    memset(crc + idx->head_cap, 0, (cap - idx->head_cap) * sizeof(uint32_t));
    idx->head_cap = cap;
    return 0;
}

/** @brief Recompute the rotated copy and checksum of one centroid. */
static void ivfdisk_head_derive(GV_IVFDiskIndex *idx, size_t h)
{
    const float *c = idx->centroids + h * idx->dimension;
    gv_rbq_rotate(idx->codec, c, idx->rot_centroids + h * gv_rbq_bits(idx->codec));
    idx->head_crc[h] = gv_crc32(c, idx->dimension * sizeof(float));
}

/** @brief Recompute everything derived from the centroids after all of them changed. */
static void ivfdisk_heads_changed(GV_IVFDiskIndex *idx)
{
    for (size_t h = 0; h < idx->config.nlist; ++h) ivfdisk_head_derive(idx, h);
    ivfdisk_head_codes_build(idx);
}

GV_IVFDiskIndex *ivfdisk_create(size_t dimension, const GV_IVFDiskConfig *config)
{
    if (dimension == 0) return NULL;

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    if (config) cfg = *config;
    if (!cfg.data_dir || !*cfg.data_dir) return NULL;
    if (dimension > UINT32_MAX || cfg.nlist >= IVFDISK_DELETED) return NULL;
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
    idx->config.data_dir = idx->data_dir;
    idx->codec = gv_rbq_codec_create(dimension, IVFDISK_CODE_SEED);
    idx->page_cache = gv_disk_page_cache_create(cfg.cache_size_mb * 1024u * 1024u);
    idx->owns_cache = 1;
    if (!idx->data_dir || !idx->codec || !idx->page_cache || ivfdisk_reserve_heads(idx, cfg.nlist) != 0) {
        ivfdisk_destroy(idx);
        return NULL;
    }
    idx->catalog = posting_catalog_open(cfg.data_dir, cfg.sector_size);
    if (!idx->catalog) {
        ivfdisk_destroy(idx);
        return NULL;
    }
    posting_catalog_attach_page_cache(idx->catalog, idx->page_cache);
    posting_catalog_set_cache_mb(idx->catalog, cfg.cache_size_mb);
    posting_catalog_set_auto_live_count(idx->catalog, 0);
    return idx;
}

void ivfdisk_destroy(GV_IVFDiskIndex *index)
{
    if (!index) return;
    ivfdisk_drop_head_hnsw(index);
    ivfdisk_head_codes_drop(index);
    posting_catalog_close(index->catalog);
    if (index->owns_cache) {
        gv_disk_page_cache_destroy(index->page_cache);
    }
    gv_rbq_codec_destroy(index->codec);
    gv_free(index->vector_locs);
    gv_free(index->head_live);
    gv_free(index->head_crc);
    gv_free(index->data_dir);
    gv_free(index->centroids);
    gv_free(index->rot_centroids);
    gv_free(index);
}

static int ivfdisk_check_head_ratio(const GV_IVFDiskIndex *index, size_t nlist)
{
    if (index->config.head_ratio <= 0.f) return 0;
    size_t centroid_bytes = nlist * index->dimension * sizeof(float);
    size_t budget = (size_t)(index->config.head_ratio *
                             (double)(index->config.cache_size_mb * 1024u * 1024u));
    if (budget > 0 && centroid_bytes > budget) return -1;
    return 0;
}

/** @brief Centroid count for a training set of @p count rows when the configuration leaves it open. */
static size_t ivfdisk_auto_nlist(size_t count)
{
    size_t n = (size_t)(4.0 * sqrt((double)count));
    if (n > count / 16) n = count / 16;
    return n ? n : 1;
}

/** @brief Train and checkpoint the coarse centroids of an empty index. */
int ivfdisk_train(GV_IVFDiskIndex *index, const float *data, size_t count)
{
    if (!index || !data || count == 0 || count < index->config.nlist) return -1;
    if (index->total_count > 0 || posting_catalog_segment_count(index->catalog) > 0) return -1;
    size_t nlist = index->config.nlist;
    if (nlist == 0) {
        nlist = ivfdisk_auto_nlist(count);
        while (nlist > 1 && ivfdisk_check_head_ratio(index, nlist) != 0) nlist /= 2;
    }
    if (ivfdisk_check_head_ratio(index, nlist) != 0) return -1;

    size_t bytes = 0;
    if (ivf_mul3_size(nlist, index->dimension, sizeof(float), &bytes) != 0) return -1;
    float *fresh = (float *)gv_alloc(bytes);
    if (!fresh) return -1;
    if (ivf_train_centroids_parallel(data, count, index->dimension, nlist, index->config.train_iters, fresh) != 0 ||
        ivfdisk_reserve_heads(index, nlist) != 0) {
        gv_free(fresh);
        return -1;
    }
    size_t old_nlist = index->config.nlist, old_bytes = old_nlist * index->dimension * sizeof(float);
    int was_trained = index->trained;
    float *old = was_trained ? (float *)gv_alloc(old_bytes) : NULL;
    if (was_trained && !old) {
        gv_free(fresh);
        return -1;
    }
    if (old) memcpy(old, index->centroids, old_bytes);
    memcpy(index->centroids, fresh, bytes);
    gv_free(fresh);
    index->config.nlist = nlist;
    index->trained = 1;
    ivfdisk_heads_changed(index);
    int rc = 0;
    if (ivfdisk_build_head_hnsw(index) != 0 || ivfdisk_head_checkpoint(index) != 0) {
        if (old) memcpy(index->centroids, old, old_bytes);
        index->config.nlist = old_nlist;
        index->trained = was_trained;
        ivfdisk_heads_changed(index);
        if (was_trained) (void)ivfdisk_build_head_hnsw(index);
        else ivfdisk_drop_head_hnsw(index);
        rc = -1;
    }
    gv_free(old);
    return rc;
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
    size_t nh = ivfdisk_pick_insert_heads(index, data, heads);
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

/** @brief Insert @p count vectors with one catalog commit. */
int ivfdisk_insert_batch(GV_IVFDiskIndex *index, const float *data, size_t count,
                         size_t dimension, const size_t *vector_ids)
{
    return ivfdisk_insert_batch_routed(index, data, count, dimension, vector_ids, NULL, NULL);
}

typedef struct {
    const GV_IVFDiskIndex *index;
    const float *data;
    size_t count;
    uint64_t *heads;
    uint8_t *nheads;
} IVFDiskRouteJob;

/** @brief Pick the heads of one block of a batch. */
static void ivfdisk_route_task(void *ctx, size_t t)
{
    IVFDiskRouteJob *job = (IVFDiskRouteJob *)ctx;
    size_t end = (t + 1) * IVFDISK_ROUTE_BLOCK < job->count ? (t + 1) * IVFDISK_ROUTE_BLOCK : job->count;
    for (size_t i = t * IVFDISK_ROUTE_BLOCK; i < end; ++i) {
        job->nheads[i] = (uint8_t)ivfdisk_pick_insert_heads(job->index, job->data + i * job->index->dimension,
                                                            job->heads + i * 2);
    }
}

/** @brief Pick the heads of @p count rows: up to two per row in @p heads, how many in @p nheads. */
static void ivfdisk_route(GV_IVFDiskIndex *index, const float *data, size_t count, uint64_t *heads, uint8_t *nheads)
{
    IVFDiskRouteJob job = { index, data, count, heads, nheads };
    gv_search_pool_run((count + IVFDISK_ROUTE_BLOCK - 1) / IVFDISK_ROUTE_BLOCK, ivfdisk_route_task, &job);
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
    if (out_nheads) memset(out_nheads, 0, count);

    uint64_t *heads = (uint64_t *)gv_alloc(count * 2 * sizeof(uint64_t));
    uint8_t *nheads = (uint8_t *)gv_alloc(count);
    IVFDiskPut *puts = (IVFDiskPut *)gv_alloc(count * 4 * sizeof(IVFDiskPut));
    IVFDiskVectorLoc *old = (IVFDiskVectorLoc *)gv_alloc(count * sizeof(IVFDiskVectorLoc));
    int rc = heads && nheads && puts && old ? 0 : -1;
    if (rc == 0) ivfdisk_route(index, data, count, heads, nheads);
    size_t n = 0, done = 0;
    for (; done < count && rc == 0; ++done) {
        IVFDiskVectorLoc loc;
        size_t id = vector_ids[done];
        size_t added = nheads[done] && ivfdisk_ensure_loc(index, id) == 0
                           ? ivfdisk_put_vector(index, puts + n, id, data + done * dimension, heads + done * 2,
                                                nheads[done], &loc) : 0;
        if (added == 0) {
            rc = -1;
            break;
        }
        n += added;
        old[done] = index->vector_locs[id];
        ivfdisk_set_loc(index, id, loc);
    }
    if (rc == 0) rc = ivfdisk_commit_puts(index, puts, n);
    if (rc != 0) {
        while (done-- > 0) ivfdisk_set_loc(index, vector_ids[done], old[done]);
    } else {
        for (size_t i = 0; i < count; ++i) index->total_count += old[i].version == 0;
        for (size_t i = 0; i < count && out_heads && out_nheads; ++i) {
            memcpy(out_heads + i * 2, heads + i * 2, nheads[i] * sizeof(uint64_t));
            out_nheads[i] = nheads[i];
        }
    }
    gv_free(heads);
    gv_free(nheads);
    gv_free(puts);
    gv_free(old);
    return rc;
}

int ivfdisk_insert_to_head(GV_IVFDiskIndex *index, uint64_t head_id, const float *data,
                           size_t dimension, size_t vector_id)
{
    if (!index || !data || dimension != index->dimension || !index->trained) return -1;
    if (head_id >= index->config.nlist) return -1;
    return ivfdisk_write_copies(index, vector_id, data, &head_id, 1);
}

int ivfdisk_delete_batch(GV_IVFDiskIndex *index, const size_t *vector_ids, size_t count)
{
    if (!index || !index->trained || (!vector_ids && count > 0)) return -1;
    if (count == 0) return 0;
    IVFDiskPut one[2];
    IVFDiskPut *puts = count == 1 ? one : (IVFDiskPut *)gv_alloc(count * 2 * sizeof(IVFDiskPut));
    int rc = puts ? 0 : -1;
    size_t n = 0;
    for (size_t i = 0; i < count && rc == 0; ++i) {
        const IVFDiskVectorLoc *loc = ivfdisk_live_loc(index, vector_ids[i]);
        if (!loc || loc->version == UINT32_MAX) rc = -1;
        else n += ivfdisk_put_tombstones(puts + n, vector_ids[i], loc, loc->version + 1);
    }
    if (rc == 0) rc = ivfdisk_commit_puts(index, puts, n);
    for (size_t i = 0; i < count && rc == 0; ++i) {
        IVFDiskVectorLoc gone = index->vector_locs[vector_ids[i]];
        gone.head |= IVFDISK_DELETED;
        gone.version++;
        ivfdisk_set_loc(index, vector_ids[i], gone);
    }
    if (puts != one) gv_free(puts);
    return rc;
}

int ivfdisk_delete(GV_IVFDiskIndex *index, size_t vector_id, const float *data)
{
    (void)data;
    return ivfdisk_delete_batch(index, &vector_id, 1);
}

int ivfdisk_update(GV_IVFDiskIndex *index, size_t vector_id, const float *new_data,
                   size_t dimension)
{
    if (!index || !new_data || dimension != index->dimension || !index->trained) return -1;
    if (!ivfdisk_live_loc(index, vector_id)) return -1;

    uint64_t heads[2];
    size_t nh = ivfdisk_pick_insert_heads(index, new_data, heads);
    if (nh == 0) return -1;
    return ivfdisk_write_copies(index, vector_id, new_data, heads, nh);
}

/** @brief Fold every entry of heads [lo, hi) into the location map. */
static int ivfdisk_rebuild_heads(GV_IVFDiskIndex *index, size_t lo, size_t hi)
{
    uint64_t heads[IVFDISK_LOAD_WINDOW];
    GV_PostingBlock *blocks = NULL;
    size_t nblocks = 0;
    for (size_t h = lo; h < hi; ++h) heads[h - lo] = h;
    /* cppcheck-suppress uninitvar */
    if (posting_catalog_load_blocks(index->catalog, heads, hi - lo, index->dimension, index->codec, &blocks, &nblocks) != 0) {
        return -1;
    }
    int rc = 0;
    for (size_t b = 0; b < nblocks && rc == 0; ++b) {
        const GV_PostingBlock *bl = &blocks[b];
        if (bl->legacy) {
            IVFDiskRebuildCtx ctx = { index, bl->head_id };
            rc = posting_catalog_visit_segment(index->catalog, bl->head_id, bl->sequence, ivfdisk_rebuild_visit, &ctx);
        }
        for (size_t i = 0; i < bl->count && rc == 0; ++i) {
            rc = ivfdisk_rebuild_entry(index, bl->head_id, bl->ids[i], bl->versions[i], i >= bl->vector_count);
        }
    }
    posting_blocks_free(blocks, nblocks);
    return rc;
}

int ivfdisk_rebuild_vector_map(GV_IVFDiskIndex *index)
{
    if (!index || !index->catalog) return -1;
    IVFDiskVectorLoc *saved = index->vector_locs;
    size_t saved_cap = index->vector_loc_cap, nlist = index->config.nlist;
    index->vector_locs = NULL;
    index->vector_loc_cap = 0;
    for (size_t h = 0; h < nlist; h += IVFDISK_LOAD_WINDOW) {
        size_t end = nlist - h < IVFDISK_LOAD_WINDOW ? nlist : h + IVFDISK_LOAD_WINDOW;
        if (ivfdisk_rebuild_heads(index, h, end) != 0) {
            gv_free(index->vector_locs);
            index->vector_locs = saved;
            index->vector_loc_cap = saved_cap;
            return -1;
        }
    }
    gv_free(saved);
    if (index->head_cap) memset(index->head_live, 0, index->head_cap * sizeof(uint32_t));
    for (size_t i = 0; i < index->vector_loc_cap; ++i) ivfdisk_loc_count(index, &index->vector_locs[i], 1);
    return 0;
}

uint64_t ivfdisk_nearest_head(const GV_IVFDiskIndex *index, const float *data)
{
    if (!index || !data || !index->trained) return 0;
    return ivf_nearest_centroid(data, index->centroids, index->config.nlist, index->dimension);
}

/** A stored vector that may belong to the result. */
typedef struct {
    float low;                 /**< Lower bound of its rank key. */
    size_t id;
    GV_PostingVectorLoc at;
} IVFDiskCand;

/** State of one search. Rank keys order like distances: squared L2, or the cosine / dot distance itself. */
typedef struct {
    GV_IVFDiskIndex *index;
    const float *query;
    const float *rot_query;
    GV_DistanceType metric;
    const GV_IdBitmap *allow;
    int exact;                 /**< Rank every live vector by its true distance. */
    float qq;                  /**< Squared norm of the query. */
    size_t k;
    GV_RbqQuery rq;
    uint32_t *window_of;       /**< Per head: 1 + the window that probed it, 0 when not probed. */
    uint32_t window;
    IVFDiskHeapItem *high;     /**< The k smallest upper bounds seen. */
    size_t nhigh;
    IVFDiskHeapItem *best;     /**< The k nearest by true distance. */
    size_t nbest;
    IVFDiskCand *cand;
    size_t ncand;
    size_t cand_cap;
    GV_IVFIdle idle;
    float radius;              /**< Largest distance a result may have, INFINITY for a k-NN search. */
    float *est;
    float *low;
} IVFDiskSearch;

/** @brief Rank key of a true distance. */
static float ivfdisk_key(const IVFDiskSearch *s, float dist)
{
    return s->metric == GV_DISTANCE_EUCLIDEAN ? dist * dist : dist;
}

/** @brief Turn a squared-L2 estimate for a vector of norm @p norm into a rank key. */
static float ivfdisk_l2_key(const IVFDiskSearch *s, float l2, float norm)
{
    if (s->metric == GV_DISTANCE_EUCLIDEAN) return l2;
    float neg_dot = 0.5f * (l2 - s->qq - norm * norm);
    return s->metric == GV_DISTANCE_DOT_PRODUCT ? neg_dot : 1.0f + neg_dot / (sqrtf(s->qq) * norm);
}

/** @brief Largest rank key that can still reach the result. */
static float ivfdisk_limit(const IVFDiskSearch *s)
{
    float a = s->nhigh == s->k ? s->high[0].dist : INFINITY;
    float b = s->nbest == s->k ? ivfdisk_key(s, s->best[0].dist) : INFINITY;
    if (b < a) a = b;
    b = isfinite(s->radius) ? ivfdisk_key(s, s->radius) : INFINITY;
    return a < b ? a : b;
}

/** @brief 1 when the entry is the current copy of an allowed vector and no other probed head supplies it. */
static int ivfdisk_entry_visible(const IVFDiskSearch *s, uint64_t id, uint32_t version, uint64_t head)
{
    const GV_IVFDiskIndex *idx = s->index;
    if (id >= idx->vector_loc_cap) return 0;
    const IVFDiskVectorLoc *loc = &idx->vector_locs[id];
    if (loc->version != version || !ivfdisk_loc_live(loc)) return 0;
    if (loc->secondary < idx->config.nlist) {
        uint32_t other = head == loc->head ? loc->secondary : loc->head;
        uint32_t w = s->window_of[other];
        if (w != 0 && (w < s->window || head != loc->head)) return 0;
    }
    return !s->allow || gv_id_bitmap_contains(s->allow, id);
}

/** @brief Offer a vector with a known distance. */
static void ivfdisk_offer(IVFDiskSearch *s, size_t id, float dist)
{
    if (isnan(dist) || dist > s->radius) return;
    if (s->nbest < s->k || dist < s->best[0].dist) {
        ivfdisk_heap_push(s->best, &s->nbest, s->k, (IVFDiskHeapItem){ dist, id });
    }
}

typedef struct {
    IVFDiskSearch *s;
    uint64_t head;
} IVFDiskLegacyCtx;

static int ivfdisk_legacy_visit(void *ctx, const GV_PostingEntry *e)
{
    IVFDiskLegacyCtx *c = (IVFDiskLegacyCtx *)ctx;
    IVFDiskSearch *s = c->s;
    if (!e->data || (e->flags & GV_POSTING_FLAG_DELETED) || e->dimension != s->index->dimension) return 0;
    if (!ivfdisk_entry_visible(s, e->vector_id, e->version, c->head)) return 0;
    s->idle.rows++;
    float dist = gv_distance_raw(s->query, e->data, e->dimension, s->metric);
    if (dist <= s->radius && (s->nbest < s->k || dist < s->best[0].dist)) s->idle.improved = 1;
    ivfdisk_offer(s, (size_t)e->vector_id, dist);
    return 0;
}

static int ivfdisk_add_cand(IVFDiskSearch *s, IVFDiskCand c)
{
    if (s->ncand == s->cand_cap) {
        size_t cap = s->cand_cap ? s->cand_cap * 2 : 1024;
        IVFDiskCand *t = (IVFDiskCand *)gv_realloc(s->cand, cap * sizeof(*t));
        if (!t) return -1;
        s->cand = t;
        s->cand_cap = cap;
    }
    s->cand[s->ncand++] = c;
    return 0;
}

/** @brief Point the query at the centroid the codes of @p b were made against. */
static int ivfdisk_center_block(IVFDiskSearch *s, const GV_PostingBlock *b)
{
    const GV_IVFDiskIndex *idx = s->index;
    size_t bits = gv_rbq_bits(idx->codec);
    if (b->head_id < idx->config.nlist && idx->head_crc[b->head_id] == b->centroid_crc) {
        gv_rbq_query_center(&s->rq, idx->codec, s->rot_query, idx->rot_centroids + b->head_id * bits);
        return 0;
    }
    float *c = (float *)gv_alloc((idx->dimension + bits) * sizeof(float));
    int rc = c ? posting_catalog_block_centroid(idx->catalog, b, idx->dimension, c) : -1;
    if (rc == 0) {
        gv_rbq_rotate(idx->codec, c, c + idx->dimension);
        gv_rbq_query_center(&s->rq, idx->codec, s->rot_query, c + idx->dimension);
    }
    gv_free(c);
    return rc;
}

/** @brief Collect the entries of one block whose lower bound is within the current limit. */
static int ivfdisk_scan_block(IVFDiskSearch *s, const GV_PostingBlock *b, uint64_t *centered, uint32_t *centered_crc)
{
    const GV_IVFDiskIndex *idx = s->index;
    size_t n = b->vector_count;
    if (n == 0) return 0;
    if (!s->exact) {
        if (*centered != b->head_id || *centered_crc != b->centroid_crc) {
            if (ivfdisk_center_block(s, b) != 0) return -1;
            *centered = b->head_id;
            *centered_crc = b->centroid_crc;
        }
        gv_rbq_scan(&s->rq, gv_rbq_bits(idx->codec), b->codes, b->factors, n, s->est, s->low);
        gv_search_work_add(0, n);
    }
    float limit = ivfdisk_limit(s);
    for (size_t i = 0; i < n; ++i) {
        float low = -INFINITY, high = INFINITY;
        if (!s->exact) {
            low = ivfdisk_l2_key(s, s->low[i], b->factors[i].norm);
            high = ivfdisk_l2_key(s, 2.0f * s->est[i] - s->low[i], b->factors[i].norm);
            if (low > limit && !s->allow) continue;
        }
        if (!ivfdisk_entry_visible(s, b->ids[i], b->versions[i], b->head_id)) continue;
        s->idle.rows++;
        if (low > limit) continue;
        if (isnan(low)) low = -INFINITY;
        if (ivfdisk_add_cand(s, (IVFDiskCand){ low, (size_t)b->ids[i], posting_block_vector(b, i, idx->dimension) }) != 0) {
            return -1;
        }
        if (0.5f * (low + high) <= limit) s->idle.improved = 1;
        if (isfinite(high) && (s->nhigh < s->k || high < s->high[0].dist)) {
            ivfdisk_heap_push(s->high, &s->nhigh, s->k, (IVFDiskHeapItem){ high, (size_t)b->ids[i] });
            limit = ivfdisk_limit(s);
        }
    }
    return 0;
}

/** @brief Load and scan one window of heads. */
static int ivfdisk_scan_heads(IVFDiskSearch *s, const IVFDiskHeapItem *heads, size_t n)
{
    GV_IVFDiskIndex *idx = s->index;
    uint64_t ids[IVFDISK_PROBE_WINDOW];
    GV_PostingBlock *blocks = NULL;
    size_t nblocks = 0;
    s->window++;
    for (size_t i = 0; i < n; ++i) {
        ids[i] = heads[i].id;
        s->window_of[ids[i]] = s->window;
    }
    /* cppcheck-suppress uninitvar */
    int rc = posting_catalog_load_blocks(idx->catalog, ids, n, idx->dimension, idx->codec, &blocks, &nblocks);
    uint64_t centered = UINT64_MAX;
    uint32_t centered_crc = 0;
    for (size_t b = 0; b < nblocks && rc == 0; ++b) {
        if (blocks[b].legacy) {
            IVFDiskLegacyCtx ctx = { s, blocks[b].head_id };
            rc = posting_catalog_visit_segment(idx->catalog, blocks[b].head_id, blocks[b].sequence, ivfdisk_legacy_visit, &ctx);
        } else {
            rc = ivfdisk_scan_block(s, &blocks[b], &centered, &centered_crc);
        }
    }
    posting_blocks_free(blocks, nblocks);
    return rc;
}

static int ivfdisk_cand_low_cmp(const void *a, const void *b)
{
    const IVFDiskCand *x = (const IVFDiskCand *)a, *y = (const IVFDiskCand *)b;
    if (x->low != y->low) return x->low < y->low ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

/** @brief Read full vectors in order of their lower bound until no remaining one can improve the result. */
static int ivfdisk_rerank(IVFDiskSearch *s)
{
    GV_IVFDiskIndex *idx = s->index;
    float limit = ivfdisk_limit(s);
    size_t n = 0;
    for (size_t i = 0; i < s->ncand; ++i) {
        if (!(s->cand[i].low > limit)) s->cand[n++] = s->cand[i];
    }
    if (n == 0) return 0;
    if (!s->exact) qsort(s->cand, n, sizeof(*s->cand), ivfdisk_cand_low_cmp);
    float *rows = (float *)gv_alloc(IVFDISK_RERANK_BATCH * idx->dimension * sizeof(float));
    int rc = rows ? 0 : -1;
    for (size_t at = 0; at < n && rc == 0;) {
        GV_PostingVectorLoc locs[IVFDISK_RERANK_BATCH];
        size_t m = 0;
        limit = ivfdisk_limit(s);
        while (m < IVFDISK_RERANK_BATCH && at + m < n && !(s->cand[at + m].low > limit)) {
            locs[m] = s->cand[at + m].at;
            m++;
        }
        if (m == 0) break;
        rc = posting_catalog_read_vectors(idx->catalog, locs, m, idx->dimension, 1, rows);
        gv_search_work_add(m, 0);
        for (size_t i = 0; i < m && rc == 0; ++i) {
            ivfdisk_offer(s, s->cand[at + i].id,
                          gv_distance_raw(s->query, rows + i * idx->dimension, idx->dimension, s->metric));
        }
        at += m;
    }
    gv_free(rows);
    return rc;
}

typedef struct {
    const GV_IVFDiskIndex *index;
    uint8_t *has;
} IVFDiskAllowHeads;

static int ivfdisk_mark_allowed_head(uint64_t id, void *ctx)
{
    IVFDiskAllowHeads *a = (IVFDiskAllowHeads *)ctx;
    const IVFDiskVectorLoc *loc = id < a->index->vector_loc_cap ? ivfdisk_live_loc(a->index, (size_t)id) : NULL;
    if (loc && loc->head < a->index->config.nlist) a->has[loc->head] = 1;
    return 0;
}

/** @brief Drop the heads that hold no allowed vector when the allow-list is short enough to look each one up. */
static size_t ivfdisk_keep_allowed_heads(const IVFDiskSearch *s, IVFDiskHeapItem *heads, size_t n)
{
    if (gv_id_bitmap_cardinality(s->allow) > (uint64_t)s->index->config.nlist * 16) return n;
    IVFDiskAllowHeads a = { s->index, (uint8_t *)gv_calloc(s->index->config.nlist, 1) };
    if (!a.has) return n;
    size_t kept = 0;
    (void)gv_id_bitmap_iterate(s->allow, ivfdisk_mark_allowed_head, &a);
    for (size_t i = 0; i < n; ++i) {
        if (a.has[heads[i].id]) heads[kept++] = heads[i];
    }
    gv_free(a.has);
    return kept;
}

int ivfdisk_search(GV_IVFDiskIndex *index, const float *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type)
{
    return ivfdisk_search_filtered(index, query, k, results, distance_type, NULL);
}

/** @brief Body of the k-NN and range searches: the @p k nearest rows no farther than @p radius. */
static int ivfdisk_query(GV_IVFDiskIndex *index, const float *query, size_t k, float radius,
                         GV_SearchResult *results, GV_DistanceType distance_type, const GV_IdBitmap *allow)
{
    if (!index || !query || !results || !index->trained) return -1;
    if (k == 0) return 0;
    if (k > index->vector_loc_cap) k = index->vector_loc_cap;
    if (k == 0) return 0;

    size_t nlist = index->config.nlist, bits = gv_rbq_bits(index->codec), asked = gv_search_override_nprobe();
    size_t nprobe = asked ? asked : ivfdisk_get_nprobe(index);
    if (nprobe > nlist) nprobe = nlist;
    int few = allow && gv_id_bitmap_cardinality(allow) <= (uint64_t)k * IVFDISK_FEW_ALLOWED;
    if (few) nprobe = nlist;
    int more = allow || isfinite(radius);
    size_t want = more ? nlist : nprobe;
    IVFDiskSearch s = { .index = index, .query = query, .metric = distance_type, .allow = allow, .k = k, .radius = radius };
    float na = 0.0f, dot = 0.0f;
    gv_dot_norms(query, query, index->dimension, &dot, &na, &s.qq);
    s.exact = asked == GV_PROBE_ALL || few || !isfinite(s.qq) || (distance_type == GV_DISTANCE_COSINE && s.qq == 0.0f) ||
              (distance_type != GV_DISTANCE_EUCLIDEAN && distance_type != GV_DISTANCE_COSINE &&
               distance_type != GV_DISTANCE_DOT_PRODUCT);

    float *floats = (float *)gv_alloc((bits + 2 * GV_POSTING_BLOCK_MAX) * sizeof(float));
    IVFDiskHeapItem *heads = (IVFDiskHeapItem *)gv_alloc(want * sizeof(*heads));
    s.window_of = (uint32_t *)gv_calloc(nlist, sizeof(uint32_t));
    s.high = (IVFDiskHeapItem *)gv_alloc(k * sizeof(*s.high));
    s.best = (IVFDiskHeapItem *)gv_alloc(k * sizeof(*s.best));
    int rc = floats && heads && s.window_of && s.high && s.best && gv_rbq_query_init(&s.rq, index->codec) == 0 ? 0 : -1;
    if (rc == 0) {
        gv_rbq_rotate(index->codec, query, floats);
        s.rot_query = floats;
        s.est = floats + bits;
        s.low = s.est + GV_POSTING_BLOCK_MAX;
        size_t n = ivfdisk_select_probe_heads(index, query, floats, distance_type, want, heads);
        if (n == 0) rc = -1;
        if (allow) n = ivfdisk_keep_allowed_heads(&s, heads, n);
        for (size_t at = 0; at < n && rc == 0; at += IVFDISK_PROBE_WINDOW) {
            int idle = ivf_idle(&s.idle, 1);
            if (at >= nprobe && idle && (isfinite(radius) || s.nhigh + s.nbest >= k)) break;
            rc = ivfdisk_scan_heads(&s, heads + at, n - at < IVFDISK_PROBE_WINDOW ? n - at : IVFDISK_PROBE_WINDOW);
        }
    }
    if (rc == 0) rc = ivfdisk_rerank(&s);
    if (rc == 0) {
        qsort(s.best, s.nbest, sizeof(*s.best), ivfdisk_cand_cmp);
        for (size_t i = 0; i < s.nbest; ++i) {
            memset(&results[i], 0, sizeof(results[i]));
            results[i].distance = s.best[i].dist;
            results[i].id = s.best[i].id;
        }
        rc = (int)s.nbest;
    }
    gv_rbq_query_free(&s.rq);
    gv_free(floats);
    gv_free(heads);
    gv_free(s.window_of);
    gv_free(s.high);
    gv_free(s.best);
    gv_free(s.cand);
    return rc;
}

int ivfdisk_search_filtered(GV_IVFDiskIndex *index, const float *query, size_t k, GV_SearchResult *results,
                            GV_DistanceType distance_type, const GV_IdBitmap *allow)
{
    return ivfdisk_query(index, query, k, INFINITY, results, distance_type, allow);
}

int ivfdisk_range_search(GV_IVFDiskIndex *index, const float *query, float radius, GV_SearchResult *results,
                         size_t max_results, GV_DistanceType distance_type, const GV_IdBitmap *allow)
{
    if (isnan(radius) || (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) return -1;
    return ivfdisk_query(index, query, max_results, radius, results, distance_type, allow);
}

void ivfdisk_set_nprobe(GV_IVFDiskIndex *index, size_t nprobe)
{
    if (index) index->config.nprobe = nprobe;
}

/** @brief Heads one search probes: the configured number, or one that grows with the list count. */
size_t ivfdisk_get_nprobe(const GV_IVFDiskIndex *index)
{
    if (!index) return 0;
    size_t n = index->config.nprobe, nlist = index->config.nlist;
    if (n == 0) {
        n = (size_t)(2.0 * sqrt((double)nlist));
        if (n < IVFDISK_MIN_NPROBE) n = IVFDISK_MIN_NPROBE;
    }
    return n < nlist ? n : nlist;
}

size_t ivfdisk_count(const GV_IVFDiskIndex *index)
{
    return index ? index->total_count : 0;
}

size_t ivfdisk_head_live_count(const GV_IVFDiskIndex *index, uint64_t head_id)
{
    return index && head_id < index->config.nlist ? index->head_live[head_id] : 0;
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

/** @brief Encode the fixed part of the saved head state. */
static void ivfdisk_encode_head(const GV_IVFDiskIndex *index, uint8_t out[IVFDISK_STATE_BYTES])
{
    const GV_IVFDiskConfig *c = &index->config;
    const uint32_t words[7] = {
        GV_IVFDISK_SAVE_MAGIC, (uint32_t)index->dimension, (uint32_t)c->nlist, (uint32_t)c->nprobe,
        (uint32_t)c->train_iters, (uint32_t)c->cache_size_mb, (uint32_t)c->sector_size
    };
    for (size_t i = 0; i < 7; ++i) gv_put_u32(out + 4 * i, words[i]);
    gv_put_u64(out + 28, (uint64_t)c->max_list_bytes);
    gv_put_u32(out + 36, (uint32_t)index->trained);
    gv_put_u32(out + 40, (uint32_t)c->use_hnsw_head);
    gv_put_u32(out + 44, (uint32_t)c->use_sq8);
    uint32_t ratio[2];
    memcpy(&ratio[0], &c->head_ratio, 4);
    memcpy(&ratio[1], &c->border_ratio, 4);
    gv_put_u32(out + 48, ratio[0]);
    gv_put_u32(out + 52, ratio[1]);
    gv_put_u64(out + 56, (uint64_t)index->total_count);
}

int ivfdisk_save(const GV_IVFDiskIndex *index, FILE *out, uint32_t version)
{
    if (!index || !out) return -1;
    (void)version;
    uint8_t head[IVFDISK_STATE_BYTES];
    ivfdisk_encode_head(index, head);
    if (write_bytes(out, head, sizeof(head)) != 0) return -1;
    return index->trained ? write_floats(out, index->centroids, index->config.nlist * index->dimension) : 0;
}

int ivfdisk_save_section(const GV_IVFDiskIndex *index, GV_PfWriter *w, uint32_t id)
{
    if (!index || !w) return -1;
    uint8_t head[IVFDISK_STATE_BYTES];
    ivfdisk_encode_head(index, head);
    gv_pfw_begin(w, id, 64);
    gv_pfw_write(w, head, sizeof(head));
    if (index->trained) gv_pfw_write(w, index->centroids, index->config.nlist * index->dimension * sizeof(float));
    return w->err ? -1 : 0;
}

/** @brief Bring the in-memory state of a trained index in line with its head log and postings; 0 or -1. */
static int ivfdisk_attach_postings(GV_IVFDiskIndex *index)
{
    if (ivfdisk_head_wal_replay(index) != 0) return -1;
    ivfdisk_heads_changed(index);
    if (ivfdisk_rebuild_vector_map(index) != 0) return -1;
    size_t known = 0;
    for (size_t i = 0; i < index->vector_loc_cap; ++i) known += index->vector_locs[i].version != 0;
    if (index->total_count < known) index->total_count = known;
    return ivfdisk_build_head_hnsw(index);
}

int ivfdisk_recover_training(GV_IVFDiskIndex *index)
{
    char path[1024];
    if (!index || index->trained || ivfdisk_path(index, "head_checkpoint.bin", path, sizeof(path)) != 0) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fclose(f);
    index->config.nlist = 0;
    index->trained = 1;
    if (ivfdisk_attach_postings(index) == 0 && index->config.nlist > 0) return 0;
    index->trained = 0;
    return -1;
}

int ivfdisk_contains(const GV_IVFDiskIndex *index, size_t vector_id)
{
    return index && ivfdisk_live_loc(index, vector_id) != NULL;
}

size_t ivfdisk_id_limit(const GV_IVFDiskIndex *index)
{
    return index ? index->vector_loc_cap : 0;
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
    if ((nlist == 0 && trained) || nlist >= IVFDISK_DELETED || file_dim == 0 || trained > 1 || use_hnsw > 1 || use_sq8 > 1) return -1;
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

    if (trained && ivfdisk_attach_postings(idx) != 0) {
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
    if (ivfdisk_reserve_heads(index, new_nlist) != 0) return -1;
    memset(index->centroids + index->config.nlist * index->dimension, 0,
           (new_nlist - index->config.nlist) * index->dimension * sizeof(float));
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

/** @brief Cut the head log at @p path back to @p len bytes; in a new stream, a failed one may still hold unwritten bytes. */
static int ivfdisk_head_wal_cut(const char *path, long len)
{
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
    int rc = ivfdisk_truncate_stream(f, len);
    if (fclose(f) != 0) rc = -1;
    return rc;
}

/** @brief Durably append one head-log record: [magic][ver][dim][type u8][len][payload][crc]. */
static int ivfdisk_head_wal_append(GV_IVFDiskIndex *index, uint8_t type,
                                   const void *payload, size_t payload_len)
{
    if (!index || !index->data_dir || payload_len > UINT32_MAX) return -1;
    char path[1024];
    if (ivfdisk_path(index, "head_wal.bin", path, sizeof(path)) != 0) return -1;
    if (index->head_wal_torn && ivfdisk_head_checkpoint(index) != 0) return -1;

    FILE *f = fopen(path, "ab");
    if (!f) return -1;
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
        ivfdisk_fsync_stream(f) != 0 ||
        (start == 0 && gv_fsync_parent_dir(path) != 0)) {
        rc = -1;
    }
    (void)fclose(f);
    if (rc != 0 && ivfdisk_head_wal_cut(path, start) != 0) index->head_wal_torn = 1;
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

/** @brief Store a logged centroid, then checkpoint if due; ranking scans exactly until the next maintenance rebuild. */
static void ivfdisk_put_centroid(GV_IVFDiskIndex *index, uint64_t head_id, const float *centroid)
{
    memcpy(index->centroids + head_id * index->dimension, centroid, index->dimension * sizeof(float));
    ivfdisk_head_derive(index, (size_t)head_id);
    ivfdisk_head_codes_drop(index);
    ivfdisk_drop_head_hnsw(index);
    (void)ivfdisk_head_checkpoint_if_needed(index);
}

/** @brief Add a head; the centroid graph is dropped and rebuilt by maintenance. */
int ivfdisk_add_centroid(GV_IVFDiskIndex *index, const float *centroid, uint64_t *out_head_id)
{
    if (!index || !centroid || !index->trained) return -1;
    size_t new_id = index->config.nlist;
    if (ivfdisk_reserve_heads(index, new_id + 1) != 0 ||
        ivfdisk_log_centroid(index, GV_HEAD_WAL_ADD, (uint64_t)new_id, centroid) != 0) {
        return -1;
    }
    index->config.nlist = new_id + 1;
    ivfdisk_put_centroid(index, new_id, centroid);
    if (out_head_id) *out_head_id = (uint64_t)new_id;
    return 0;
}

/** @brief Move a head's centroid; logged before it takes effect. */
int ivfdisk_set_centroid(GV_IVFDiskIndex *index, uint64_t head_id, const float *centroid)
{
    if (!index || !centroid || head_id >= index->config.nlist) return -1;
    if (ivfdisk_log_centroid(index, GV_HEAD_WAL_UPDATE, head_id, centroid) != 0) return -1;
    ivfdisk_put_centroid(index, head_id, centroid);
    return 0;
}

const float *ivfdisk_centroid(const GV_IVFDiskIndex *index, uint64_t head_id)
{
    return index && head_id < index->config.nlist ? index->centroids + head_id * index->dimension : NULL;
}

float ivfdisk_centroid_dist_sq(const GV_IVFDiskIndex *index, const float *vec, uint64_t head_id)
{
    if (!index || !vec || head_id >= index->config.nlist) return FLT_MAX;
    return gv_l2sq_raw(vec, index->centroids + head_id * index->dimension, index->dimension);
}

/** @brief Rebuild the centroid codes and graph; on failure probing keeps using the exact centroid scan. */
int ivfdisk_rebuild_head_graph(GV_IVFDiskIndex *index)
{
    if (!index) return -1;
    ivfdisk_head_codes_build(index);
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

    if (remove(wal_path) != 0 ? errno != ENOENT : gv_fsync_parent_dir(wal_path) != 0) return -1;
    index->head_wal_torn = 0;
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

/** @brief Restore centroids from the checkpoint and replay the head log, truncating a torn tail. */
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
        uint32_t magic = gv_get_u32(h);
        uint32_t dim = gv_get_u32(h + 8);
        uint32_t type = h[12];
        uint32_t plen = gv_get_u32(h + 13);
        if (magic != GV_HEAD_WAL_MAGIC || plen > max_payload ||
            size - off - GV_HEAD_WAL_HDR_BYTES - 4 < plen) {
            break;
        }
        const uint8_t *payload = h + GV_HEAD_WAL_HDR_BYTES;
        if (gv_get_u32(payload + plen) != gv_crc32(payload, plen)) break;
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

const GV_RbqCodec *ivfdisk_codec(const GV_IVFDiskIndex *index)
{
    return index ? index->codec : NULL;
}

typedef struct {
    const GV_IVFDiskIndex *index;
    GV_IVFDiskRows *out;
    GV_PostingVectorLoc *at;
    size_t cap;
    uint64_t head;
} IVFDiskRowsCtx;

/** @brief Append a row; @p data is copied when given, otherwise @p at says where to read it later. */
static int ivfdisk_rows_add(IVFDiskRowsCtx *c, uint64_t id, uint32_t version, const float *data, GV_PostingVectorLoc at)
{
    GV_IVFDiskRows *o = c->out;
    size_t dim = c->index->dimension;
    if (o->count == c->cap) return -1;
    o->ids[o->count] = id;
    o->versions[o->count] = version;
    c->at[o->count] = at;
    if (data) memcpy(o->rows + o->count * dim, data, dim * sizeof(float));
    o->count++;
    return 0;
}

static int ivfdisk_rows_visit(void *ctx, const GV_PostingEntry *e)
{
    IVFDiskRowsCtx *c = (IVFDiskRowsCtx *)ctx;
    if (!e->data || (e->flags & GV_POSTING_FLAG_DELETED) || e->dimension != c->index->dimension ||
        !ivfdisk_head_holds(c->index, e->vector_id, e->version, c->head)) {
        return 0;
    }
    return ivfdisk_rows_add(c, e->vector_id, e->version, e->data, (GV_PostingVectorLoc){ 0 });
}

void ivfdisk_maint_rows_free(GV_IVFDiskRows *rows)
{
    if (!rows) return;
    gv_free(rows->rows);
    gv_free(rows->ids);
    gv_free(rows->versions);
    gv_free(rows->start);
    memset(rows, 0, sizeof(*rows));
}

int ivfdisk_maint_load(GV_IVFDiskIndex *index, const uint64_t *heads, size_t n, GV_IVFDiskRows *out)
{
    memset(out, 0, sizeof(*out));
    size_t dim = index->dimension, bytes = 0, nblocks = 0;
    GV_PostingBlock *blocks = NULL;
    IVFDiskRowsCtx c = { .index = index, .out = out };
    for (size_t i = 0; i < n; ++i) c.cap += ivfdisk_head_live_count(index, heads[i]);
    if (ivf_mul3_size(c.cap ? c.cap : 1, dim, sizeof(float), &bytes) != 0) return -1;
    out->rows = (float *)gv_alloc(bytes);
    out->ids = (uint64_t *)gv_alloc((c.cap ? c.cap : 1) * sizeof(uint64_t));
    out->versions = (uint32_t *)gv_alloc((c.cap ? c.cap : 1) * sizeof(uint32_t));
    out->start = (size_t *)gv_calloc(n + 1, sizeof(size_t));
    c.at = (GV_PostingVectorLoc *)gv_alloc((c.cap ? c.cap : 1) * sizeof(*c.at));
    int rc = out->rows && out->ids && out->versions && out->start && c.at ? 0 : -1;
    if (rc == 0) rc = posting_catalog_load_blocks(index->catalog, heads, n, dim, index->codec, &blocks, &nblocks);
    size_t h = 0;
    for (size_t b = 0; b < nblocks && rc == 0; ++b) {
        const GV_PostingBlock *bl = &blocks[b];
        while (heads[h] != bl->head_id) out->start[++h] = out->count;
        c.head = bl->head_id;
        if (bl->legacy) {
            rc = posting_catalog_visit_segment(index->catalog, bl->head_id, bl->sequence, ivfdisk_rows_visit, &c);
        }
        for (size_t i = 0; i < bl->vector_count && rc == 0; ++i) {
            if (!ivfdisk_head_holds(index, bl->ids[i], bl->versions[i], bl->head_id)) continue;
            rc = ivfdisk_rows_add(&c, bl->ids[i], bl->versions[i], NULL, posting_block_vector(bl, i, dim));
        }
    }
    while (rc == 0 && h < n) out->start[++h] = out->count;
    posting_blocks_free(blocks, nblocks);
    for (size_t i = 0; i < out->count && rc == 0;) {
        size_t m = 0;
        while (i + m < out->count && m < IVFDISK_READ_BATCH && c.at[i + m].extent != 0) m++;
        rc = posting_catalog_read_vectors(index->catalog, c.at + i, m, dim, 0, out->rows + i * dim);
        i += m ? m : 1;
    }
    gv_free(c.at);
    if (rc != 0) ivfdisk_maint_rows_free(out);
    return rc;
}

void ivfdisk_maint_move_loc(GV_IVFDiskIndex *index, size_t vector_id, uint64_t from_head,
                            uint64_t to_head)
{
    const IVFDiskVectorLoc *old = index ? ivfdisk_live_loc(index, vector_id) : NULL;
    if (!old || to_head >= index->config.nlist) return;
    IVFDiskVectorLoc loc = *old;
    if (loc.head == from_head) loc.head = (uint32_t)to_head;
    else if (loc.secondary == from_head) loc.secondary = (uint32_t)to_head;
    if (loc.secondary == loc.head) loc.secondary = IVFDISK_NO_HEAD;
    ivfdisk_set_loc(index, vector_id, loc);
}

int ivfdisk_maint_reassign(GV_IVFDiskIndex *index, const GV_IVFDiskRows *rows, size_t *out_moved)
{
    size_t n = rows->count, dim = index->dimension, moved = 0, np = 0;
    *out_moved = 0;
    if (n == 0) return 0;
    uint64_t *heads = (uint64_t *)gv_alloc(n * 2 * sizeof(uint64_t));
    uint8_t *nheads = (uint8_t *)gv_alloc(n);
    IVFDiskPut *puts = (IVFDiskPut *)gv_alloc(n * 4 * sizeof(IVFDiskPut));
    struct { size_t id; IVFDiskVectorLoc loc; } *undo = gv_alloc(n * sizeof(*undo));
    int rc = heads && nheads && puts && undo ? 0 : -1;
    if (rc == 0) ivfdisk_route(index, rows->rows, n, heads, nheads);
    for (size_t i = 0; i < n && rc == 0; ++i) {
        size_t id = (size_t)rows->ids[i];
        const IVFDiskVectorLoc *old = ivfdisk_live_loc(index, id);
        if (!old || old->version != rows->versions[i] || nheads[i] == 0) continue;
        uint64_t best = heads[i * 2];
        if (best == old->head || best == old->secondary) continue;
        IVFDiskVectorLoc loc;
        size_t added = ivfdisk_put_vector(index, puts + np, id, rows->rows + i * dim, heads + i * 2, nheads[i], &loc);
        if (added == 0) continue;
        np += added;
        undo[moved].id = id;
        undo[moved++].loc = *old;
        ivfdisk_set_loc(index, id, loc);
    }
    if (rc == 0) rc = ivfdisk_commit_puts(index, puts, np);
    if (rc != 0) {
        while (moved > 0) {
            moved--;
            ivfdisk_set_loc(index, undo[moved].id, undo[moved].loc);
        }
    }
    gv_free(heads);
    gv_free(nheads);
    gv_free(puts);
    gv_free(undo);
    index->maint_reassigns += moved;
    *out_moved = moved;
    return rc;
}

void ivfdisk_maint_inc_split(GV_IVFDiskIndex *index) { if (index) index->maint_splits++; }
void ivfdisk_maint_inc_merge(GV_IVFDiskIndex *index) { if (index) index->maint_merges++; }
void ivfdisk_maint_inc_defrag(GV_IVFDiskIndex *index) { if (index) index->maint_defrags++; }
