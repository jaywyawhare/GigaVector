#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "storage/db_index_ops.h"
#include "storage/db_internal.h"
#include "core/compat.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/scope.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "search/distance.h"
#include "index/hnsw_filtered.h"
#include "multimodal/metadata_index.h"

#define GV_EXACT_SCAN_POSTING_MIN 4096u
/** Allow-lists at or under 1/DIV of the rows scan exactly: filtered graph walks degrade below ~2%. */
#define GV_EXACT_SCAN_SELECTIVITY_DIV 50u
/** Floats an exact scan reads in the 0.2 ms an index probe takes. */
#define GV_EXACT_SCAN_QUICK_FLOATS 1500000u
#define GV_SCAN_BLOCK 64u
#define GV_SCAN_BLOCK_FLOATS 12288u
#define GV_SCAN_AHEAD 512
#define GV_SCAN_TASK_ROWS 1024u
#define GV_SCAN_HEAP_BYTES ((size_t)64 << 20)  /**< Most memory the heaps of one batch scan take. */
#define GV_SCAN_GROUP 256u

static GV_Vector db_query_view(const GV_Database *db, const float *q) {
    GV_Vector v;
    v.dimension = db->dimension;
    v.data = (float *)q;
    v.metadata = NULL;
    return v;
}

static int ready_kdtree(const GV_Database *db) { return db->root != NULL && db->soa_storage != NULL; }
static int ready_index(const GV_Database *db) { return db->hnsw_index != NULL; }

static int knn_kdtree(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    if (q->filter_key)
        return kdtree_knn_search_filtered(db->root, db->soa_storage, q->query, k, out, q->metric,
                                          q->filter_key, q->filter_value);
    return kdtree_knn_search(db->root, db->soa_storage, q->query, k, out, q->metric);
}
static int range_kdtree(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    if (q->filter_key)
        return kdtree_range_search_filtered(db->root, db->soa_storage, q->query, r, out, m, q->metric,
                                            q->filter_key, q->filter_value);
    return kdtree_range_search(db->root, db->soa_storage, q->query, r, out, m, q->metric);
}

static GV_HNSWFilteredConfig hnsw_filtered_cfg(const GV_Database *db, const GV_IndexQuery *q, size_t k) {
    GV_HNSWFilteredConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.k = k;
    cfg.distance_type = q->metric;
    cfg.ef_search = q->ef ? q->ef : gv_hnsw_get_ef_search(db->hnsw_index);
    if (cfg.ef_search < k) cfg.ef_search = k;
    return cfg;
}
static int knn_hnsw(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    if (q->ids_only) {
        return gv_hnsw_search_ids(db->hnsw_index, q->query->data, q->query->dimension, k, q->ef,
                                  q->metric, q->allow, out);
    }
    if (q->allow) {
        GV_HNSWFilteredConfig cfg = hnsw_filtered_cfg(db, q, k);
        return gv_hnsw_search_filtered(db->hnsw_index, q->query->data, q->query->dimension, k,
                                       q->allow, out, &cfg);
    }
    return gv_hnsw_search(db->hnsw_index, q->query, k, out, q->metric, q->filter_key, q->filter_value);
}
static int range_hnsw(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    if (q->allow) {
        GV_HNSWFilteredConfig cfg = hnsw_filtered_cfg(db, q, m);
        return gv_hnsw_range_search_filtered(db->hnsw_index, q->query->data, q->query->dimension, r,
                                             q->allow, out, m, &cfg);
    }
    return gv_hnsw_range_search(db->hnsw_index, q->query, r, out, m, q->metric, q->filter_key,
                                q->filter_value);
}

static int knn_ivfpq(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    size_t nprobe = q->exhaustive ? GV_PROBE_ALL : q->nprobe;
    size_t rerank = q->exhaustive ? (db->count > k ? db->count : k) : q->rerank;
    return gv_ivfpq_search(db->hnsw_index, q->query, k, out, q->metric, nprobe, rerank);
}
static int range_ivfpq(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    return gv_ivfpq_range_search(db->hnsw_index, q->query, r, out, m, q->metric);
}

static int knn_flat(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    if (q->ids_only)
        return flat_search_scored(db->hnsw_index, q->query, k, out, q->metric, q->filter_key, q->filter_value);
    return flat_search(db->hnsw_index, q->query, k, out, q->metric, q->filter_key, q->filter_value);
}
static int range_flat(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    return flat_range_search(db->hnsw_index, q->query, r, out, m, q->metric, q->filter_key, q->filter_value);
}

#define GV_KV_ADAPTER(name, knnfn, rangefn)                                                         \
    static int knn_##name(const GV_Database *db, const GV_IndexQuery *q, size_t k,                  \
                          GV_SearchResult *out) {                                                   \
        return knnfn(db->hnsw_index, q->query, k, out, q->metric, q->filter_key, q->filter_value); \
    }                                                                                               \
    static int range_##name(const GV_Database *db, const GV_IndexQuery *q, float r,                \
                            GV_SearchResult *out, size_t m) {                                       \
        return rangefn(db->hnsw_index, q->query, r, out, m, q->metric, q->filter_key,               \
                       q->filter_value);                                                            \
    }

GV_KV_ADAPTER(ivfflat, ivfflat_search, ivfflat_range_search)
GV_KV_ADAPTER(ivfsq8, ivfsq8_search, ivfsq8_range_search)
GV_KV_ADAPTER(ivfturbo, ivfturboquant_search, ivfturboquant_range_search)
static int knn_pq(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    return (q->exhaustive ? pq_search_exact : pq_search)(db->hnsw_index, q->query, k, out, q->metric,
                                                         q->filter_key, q->filter_value);
}
static int range_pq(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    return (q->exhaustive ? pq_range_search_exact : pq_range_search)(db->hnsw_index, q->query, r, out, m,
                                                                     q->metric, q->filter_key,
                                                                     q->filter_value);
}
GV_KV_ADAPTER(lsh, lsh_search, lsh_range_search)

static int knn_rabitq(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    if (q->allow) return rabitq_search_allowed(db->hnsw_index, q->query, k, out, q->metric, q->allow);
    return rabitq_search(db->hnsw_index, q->query, k, out, q->metric, q->filter_key, q->filter_value);
}
static int range_rabitq(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    if (q->allow) return rabitq_range_search_allowed(db->hnsw_index, q->query, r, out, m, q->metric, q->allow);
    return rabitq_range_search(db->hnsw_index, q->query, r, out, m, q->metric, q->filter_key, q->filter_value);
}

static int knn_ivfdisk(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    return ivfdisk_search_filtered((GV_IVFDiskIndex *)db->hnsw_index, q->query->data, k, out, q->metric, q->allow);
}
static int range_ivfdisk(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    return ivfdisk_range_search((GV_IVFDiskIndex *)db->hnsw_index, q->query->data, r, out, m, q->metric, q->allow);
}

static int knn_diskann(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out) {
    return db_diskann_search((GV_Database *)db, q->query->data, k, out, q->metric, q->allow);
}
static int range_diskann(const GV_Database *db, const GV_IndexQuery *q, float r, GV_SearchResult *out, size_t m) {
    return db_diskann_range_search((GV_Database *)db, q->query->data, r, out, m, q->metric);
}

#define GV_IVF_CAPS (GV_IXCAP_KV | GV_IXCAP_EXPR)
static const GV_IndexOps g_index_ops[] = {
    { GV_INDEX_TYPE_KDTREE, "kdtree", GV_IXCAP_SOA | GV_IXCAP_KV, ready_kdtree, knn_kdtree, range_kdtree },
    { GV_INDEX_TYPE_HNSW, "hnsw",
      GV_IXCAP_SOA | GV_IXCAP_KV | GV_IXCAP_ALLOW | GV_IXCAP_RANGE_ALLOW | GV_IXCAP_IDS_ONLY,
      ready_index, knn_hnsw, range_hnsw },
    { GV_INDEX_TYPE_IVFPQ, "ivfpq", GV_IVF_CAPS, ready_index, knn_ivfpq, range_ivfpq },
    { GV_INDEX_TYPE_FLAT, "flat", GV_IXCAP_SOA | GV_IXCAP_KV | GV_IXCAP_IDS_ONLY, ready_index, knn_flat, range_flat },
    { GV_INDEX_TYPE_IVFFLAT, "ivfflat", GV_IVF_CAPS, ready_index, knn_ivfflat, range_ivfflat },
    { GV_INDEX_TYPE_PQ, "pq", GV_IVF_CAPS, ready_index, knn_pq, range_pq },
    { GV_INDEX_TYPE_LSH, "lsh", GV_IXCAP_SOA | GV_IXCAP_KV, ready_index, knn_lsh, range_lsh },
    { GV_INDEX_TYPE_IVFSQ8, "ivfsq8", GV_IVF_CAPS, ready_index, knn_ivfsq8, range_ivfsq8 },
    { GV_INDEX_TYPE_IVFTURBOQUANT, "ivfturboquant", GV_IVF_CAPS, ready_index, knn_ivfturbo, range_ivfturbo },
    { GV_INDEX_TYPE_DISKANN, "diskann", GV_IXCAP_SOA | GV_IXCAP_ALLOW, ready_index, knn_diskann, range_diskann },
    { GV_INDEX_TYPE_IVFDISK, "ivfdisk", GV_IXCAP_SOA | GV_IXCAP_ALLOW | GV_IXCAP_RANGE_ALLOW, ready_index, knn_ivfdisk, range_ivfdisk },
    { GV_INDEX_TYPE_RABITQ, "rabitq", GV_IXCAP_SOA | GV_IXCAP_KV | GV_IXCAP_ALLOW | GV_IXCAP_RANGE_ALLOW, ready_index, knn_rabitq, range_rabitq },
};

const GV_IndexOps *db_index_ops(const GV_Database *db) {
    if (db == NULL) return NULL;
    for (size_t i = 0; i < sizeof(g_index_ops) / sizeof(g_index_ops[0]); i++) {
        if (g_index_ops[i].type == db->index_type) return &g_index_ops[i];
    }
    return NULL;
}

void db_search_spec_init(GV_DbSearchSpec *spec, const GV_Database *db, GV_DistanceType metric) {
    if (spec == NULL) return;
    memset(spec, 0, sizeof(*spec));
    spec->metric = metric;
    spec->materialize = GV_RESULT_ROWS;
    spec->snapshot = db ? __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST) : 0;
}

GV_DistanceType db_default_metric(const GV_Database *db) {
    if (db == NULL) return GV_DISTANCE_EUCLIDEAN;
    return db->cosine_normalized ? GV_DISTANCE_COSINE : db->metric;
}

/** @brief Log the first search by @p metric that the HNSW index of @p db can only answer on full vectors. */
static void db_check_metric(const GV_Database *db, GV_DistanceType metric) {
    if (db->index_type != GV_INDEX_TYPE_HNSW || gv_hnsw_fits_metric(db->hnsw_index, metric)) return;
    int *warned = &((GV_Database *)db)->metric_warned;
    if (__atomic_load_n(warned, __ATOMIC_RELAXED) || __atomic_exchange_n(warned, 1, __ATOMIC_RELAXED)) return;
    GV_LOG_WARN("searches by distance metric %d are slow and may miss neighbours: the index was built for metric %d and "
                "the vectors differ in length; build the database for the metric it is searched with", (int)metric,
                (int)gv_hnsw_metric(db->hnsw_index));
}

typedef struct {
    const GV_Database *db;
    const GV_IndexOps *ops;
    const GV_DbSearchSpec *spec;
    const GV_SoAStorage *soa;
    int mvcc;            /**< Some row of the store is hidden from the snapshot. */
    int past;            /**< The snapshot is older than the last commit. */
    const GV_IdBitmap *allow;
    GV_IdBitmap *allow_owned;
    uint64_t allow_card;
    const GV_Filter *residual;
    int kv_post;
    int exhaustive;
    size_t total;
} DbPlan;

/** @brief 1 when row @p id is MVCC-visible at snapshot @p snap. */
static inline int db_row_visible(const GV_SoAStorage *s, size_t id, uint64_t snap) {
    if (id >= s->count) return 1;
    size_t off;
    const GV_SoASegment *g = soa_storage_seg(s, id, &off);
    uint64_t cv = g->create_version[off];
    uint64_t dv = g->delete_version[off];
    if (cv > snap) return 0;
    return !(dv != 0 && dv <= snap);
}

int db_row_live_locked(const GV_Database *db, const GV_SoAStorage *rows, size_t id) {
    if (rows == NULL || id >= rows->count || soa_storage_is_deleted(rows, id) != 0) return 0;
    uint64_t snap = __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST);
    return snap == 0 || db_row_visible(rows, id, snap);
}

static int db_meta_has(const GV_Metadata *m, const char *key, const char *value) {
    const char *v = metadata_find(m, key);
    return v != NULL && strcmp(v, value) == 0;
}

/**
 * @brief Resolve filters, visibility and exactness for one call.
 * @return 0 on success, 1 when nothing can match, -1 on error.
 */
static int db_plan_init(DbPlan *p, const GV_Database *db, const GV_DbSearchSpec *spec) {
    memset(p, 0, sizeof(*p));
    p->db = db;
    p->spec = spec;
    p->ops = db_index_ops(db);
    if (p->ops == NULL) return -1;
    if (!p->ops->ready(db)) return 1;

    GV_SoAStorage *rows = db_row_store(db);
    if ((p->ops->caps & GV_IXCAP_SOA) && rows != NULL && rows->count >= db->count) {
        p->soa = rows;
    }
    p->total = p->soa ? p->soa->count : db->count;
    uint64_t version = __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST);
    p->past = spec->snapshot < version;
    p->mvcc = p->soa != NULL && version != 0 && (p->past || p->soa->version_deleted > 0);
    p->exhaustive = spec->exhaustive || db->force_exact_search ||
                    (db->exact_search_threshold > 0 && db->count <= db->exact_search_threshold);
    p->residual = spec->filter;

    if (spec->allow != NULL) {
        p->residual = NULL;
        p->allow = spec->allow;
        p->allow_card = gv_id_bitmap_cardinality(p->allow);
        return p->allow_card == 0;
    }
    int have_kv = spec->filter_key != NULL && spec->filter_value != NULL;
    if ((p->ops->caps & GV_IXCAP_SOA) && db->metadata_index) {
        if (have_kv) {
            p->allow = metadata_index_query_bitmap(db->metadata_index, spec->filter_key, spec->filter_value);
            if (p->allow == NULL) return 1;
        } else if (spec->filter) {
            int exact = 0;
            p->allow_owned = (p->exhaustive ? gv_filter_build_bitmap_rows : gv_filter_build_bitmap_search)(
                spec->filter, db->metadata_index, p->soa, &exact);
            p->allow = p->allow_owned;
            if (p->allow && exact) p->residual = NULL;
        }
        if (p->allow) {
            p->allow_card = gv_id_bitmap_cardinality(p->allow);
            if (p->allow_card == 0) return 1;
        }
    } else if (have_kv && !(p->ops->caps & GV_IXCAP_KV)) {
        p->kv_post = 1;
    }
    return 0;
}

static void db_plan_free(DbPlan *p) {
    gv_id_bitmap_free(p->allow_owned);
    p->allow_owned = NULL;
}

static int db_plan_brute(const DbPlan *p, size_t k) {
    if (p->soa == NULL) return 0;
    if (p->exhaustive) return 1;
    if (p->allow == NULL) return 0;
    if (p->ops->type == GV_INDEX_TYPE_FLAT || p->ops->type == GV_INDEX_TYPE_KDTREE) return 1;
    if (p->ops->type == GV_INDEX_TYPE_HNSW) return gv_hnsw_scan_wins(p->db->hnsw_index, k, p->allow_card);
    uint64_t limit = GV_EXACT_SCAN_POSTING_MIN;
    if ((uint64_t)k * 16u > limit) limit = (uint64_t)k * 16u;
    uint64_t quick = GV_EXACT_SCAN_QUICK_FLOATS / p->db->dimension, share = p->total / GV_EXACT_SCAN_SELECTIVITY_DIV;
    if (quick > limit) limit = quick;
    if (share > limit) limit = share < 4 * quick ? share : 4 * quick > limit ? 4 * quick : limit;
    return p->allow_card <= limit;
}

/** @brief Per-row acceptance used by both the exact scan and ANN post-filtering. */
static int db_plan_accept(const DbPlan *p, const GV_SearchResult *r, int allow_checked) {
    if (p->soa) {
        if (r->id >= p->soa->count) return 0;
        if (p->mvcc && !db_row_visible(p->soa, r->id, p->spec->snapshot)) return 0;
    }
    if (p->allow && !allow_checked && !gv_id_bitmap_contains(p->allow, r->id)) return 0;
    if (!p->kv_post && !p->residual) return 1;
    const GV_Metadata *meta = p->soa ? soa_storage_get_metadata(p->soa, r->id) : r->vector ? r->vector->metadata : NULL;
    if (p->kv_post && !db_meta_has(meta, p->spec->filter_key, p->spec->filter_value)) return 0;
    return p->residual == NULL || filter_eval_metadata(p->residual, meta) == 1;
}

static void db_free_result_vectors(GV_SearchResult *r, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (r[i].vector) {
            vector_destroy((GV_Vector *)r[i].vector);
            r[i].vector = NULL;
        }
    }
}

/** @brief Give each result the copies the spec asks for. */
static int db_materialize(const DbPlan *p, GV_SearchResult *r, int n) {
    if (!p->spec->materialize) {
        db_free_result_vectors(r, (size_t)n);
        return n;
    }
    if (p->soa == NULL) return n;
    for (int i = 0; i < n; i++) {
        GV_Vector view;
        if (soa_storage_get_vector_view(p->soa, r[i].id, &view) != 0 || view.data == NULL) continue;
        GV_Vector *v = (GV_Vector *)r[i].vector;
        if (v == NULL) {
            v = p->spec->materialize == GV_RESULT_METADATA ? (GV_Vector *)gv_calloc(1, sizeof(*v))
                                                           : vector_create_from_data(view.dimension, view.data);
            if (v == NULL) return -1;
            v->dimension = view.dimension;
            r[i].vector = v;
        }
        if (v->metadata == NULL && view.metadata != NULL) vector_copy_metadata(v, &view);
    }
    return n;
}

/**
 * @brief Unit-normalise @p q into @p buf when the db stores cosine-normalised rows and the metric is COSINE.
 * @return 1 when @p buf holds the unit query (COSINE can then run as DOT + 1), 0 otherwise.
 */
static int db_unit_query(const DbPlan *p, const float *q, size_t dim, float *buf) {
    if (!p->db->cosine_normalized || p->spec->metric != GV_DISTANCE_COSINE || buf == NULL) return 0;
    double norm = 0.0;
    for (size_t i = 0; i < dim; i++) norm += (double)q[i] * (double)q[i];
    if (!(norm > 0.0) || !isfinite(norm)) return 0;
    float inv = (float)(1.0 / sqrt(norm));
    for (size_t i = 0; i < dim; i++) buf[i] = q[i] * inv;
    return 1;
}

typedef struct { float dist; size_t id; } DbScanItem;
GV_HEAP_DEFINE(db_scan_heap, DbScanItem)

typedef struct {
    size_t *ids;
    size_t n;
} DbIdList;

static int db_collect_ids(uint64_t id, void *ctx) {
    DbIdList *l = (DbIdList *)ctx;
    l->ids[l->n++] = (size_t)id;
    return 0;
}

/** @brief Order scan items ascending by distance, ties by id. */
static int db_scan_item_cmp(const void *a, const void *b) {
    const DbScanItem *x = (const DbScanItem *)a, *y = (const DbScanItem *)b;
    if (x->dist < y->dist) return -1;
    if (x->dist > y->dist) return 1;
    return (x->id > y->id) - (x->id < y->id);
}

/** One exact scan: every candidate row against @p nq queries, split into tasks of @p step rows. */
typedef struct {
    const DbPlan *p;
    const float **queries;
    const uint8_t *unit;   /**< Per query: 1 when it is unit-normalised and COSINE runs as DOT + 1. */
    size_t nq;
    size_t cap;
    int use_radius;
    float radius;
    const size_t *ids;     /**< Candidate rows, NULL for all. */
    size_t ncand;
    size_t step;
    DbScanItem *heaps;     /**< One heap of cap items per task and query. */
    size_t *sizes;
} DbScan;

/** @brief Score a block of @p nb rows against every query and push the hits to the heaps of task @p t. */
static void db_scan_block(const DbScan *sc, size_t t, const float *const *rows, const size_t *row_ids, size_t nb) {
    float dists[GV_SCAN_BLOCK];
    for (size_t i = 0; i < sc->nq; i++) {
        DbScanItem *heap = sc->heaps + (t * sc->nq + i) * sc->cap;
        size_t *hn = &sc->sizes[t * sc->nq + i];
        float bias = sc->unit[i] ? 1.0f : 0.0f;
        gv_distance_gather(sc->queries[i], rows, nb, sc->p->soa->dimension,
                           sc->unit[i] ? GV_DISTANCE_DOT_PRODUCT : sc->p->spec->metric, dists);
        for (size_t j = 0; j < nb; j++) {
            float d = dists[j] + bias;
            if (isnan(d) || (sc->use_radius && d > sc->radius)) continue;
            db_scan_heap_push(heap, hn, sc->cap, (DbScanItem){ d, row_ids[j] });
        }
    }
    gv_search_work_add(nb * sc->nq, 0);
}

/** @brief Pool task: scan candidates [@p t * step, (@p t + 1) * step). */
static void db_scan_task(void *ctx, size_t t) {
    const DbScan *sc = (const DbScan *)ctx;
    const GV_SoAStorage *s = sc->p->soa;
    const float *rows[GV_SCAN_BLOCK];
    size_t row_ids[GV_SCAN_BLOCK];
    size_t fit = GV_SCAN_BLOCK_FLOATS / s->dimension & ~(size_t)3, block = fit < 4 ? 4 : fit < GV_SCAN_BLOCK ? fit : GV_SCAN_BLOCK;
    size_t nb = 0, ahead = t * sc->step, end = ahead + sc->step < sc->ncand ? ahead + sc->step : sc->ncand;
    GV_SoACursor cur = {0};
    for (size_t c = ahead; c < end; c++) {
        if (sc->ids && gv_pf_pending(s->pf) && c + GV_SCAN_AHEAD / 2 >= ahead)
            for (size_t stop = c + GV_SCAN_AHEAD; ahead < stop && ahead < end; ahead++)
                soa_storage_readahead(s, sc->ids[ahead]);
        GV_SearchResult r;
        memset(&r, 0, sizeof(r));
        r.id = sc->ids ? sc->ids[c] : c;
        if (r.id >= s->count) continue;
        size_t off;
        const GV_SoASegment *g = soa_storage_cursor(s, &cur, r.id, &off);
        if (g->deleted[off]) continue;
        if (!db_plan_accept(sc->p, &r, 1)) continue;
        rows[nb] = soa_storage_row(s, r.id);
        row_ids[nb] = r.id;
        if (++nb < block) continue;
        db_scan_block(sc, t, rows, row_ids, nb);
        nb = 0;
    }
    if (nb > 0) db_scan_block(sc, t, rows, row_ids, nb);
}

/** @brief Merge the task heaps of query @p i and write its hits to @p out, nearest first; returns their count. */
static int db_scan_emit(const DbScan *sc, size_t ntasks, size_t i, GV_SearchResult *out) {
    DbScanItem *heap = sc->heaps + i * sc->cap;
    size_t hn = sc->sizes[i];
    for (size_t t = 1; t < ntasks; t++) {
        const DbScanItem *part = sc->heaps + (t * sc->nq + i) * sc->cap;
        for (size_t j = 0; j < sc->sizes[t * sc->nq + i]; j++) db_scan_heap_push(heap, &hn, sc->cap, part[j]);
    }
    qsort(heap, hn, sizeof(DbScanItem), db_scan_item_cmp);
    for (size_t j = 0; j < hn; j++) {
        memset(&out[j], 0, sizeof(out[j]));
        out[j].id = heap[j].id;
        out[j].distance = heap[j].dist;
    }
    return (int)hn;
}

/**
 * @brief Exact top-@p cap (optionally within @p radius) of the plan's candidate rows for @p nq queries, on up to
 *        @p lanes pool tasks; row i * @p cap of @p out and counts[i] receive query i.
 * @return 0 or -1.
 */
static int db_exact_scan(const DbPlan *p, const float *queries, size_t nq, size_t cap, int use_radius, float radius,
                         size_t lanes, GV_SearchResult *out, int *counts) {
    const GV_SoAStorage *s = p->soa;
    size_t dim = s->dimension;
    DbIdList list = { NULL, 0 };
    size_t ncand = s->count;
    if (p->allow) {
        list.ids = (size_t *)gv_alloc((size_t)(p->allow_card ? p->allow_card : 1) * sizeof(size_t));
        if (list.ids == NULL) return -1;
        gv_id_bitmap_iterate(p->allow, db_collect_ids, &list);
        ncand = list.n;
    }
    size_t hcap = cap < ncand ? cap : ncand > 0 ? ncand : 1;
    size_t ntasks = ncand / GV_SCAN_TASK_ROWS < lanes ? ncand / GV_SCAN_TASK_ROWS : lanes;
    if (ntasks == 0) ntasks = 1;
    DbScan sc = { .p = p, .nq = nq, .cap = hcap, .use_radius = use_radius, .radius = radius, .ids = list.ids,
                  .ncand = ncand, .step = (ncand + ntasks - 1) / ntasks };
    float *units = (float *)gv_alloc(nq * dim * sizeof(float));
    const float **qs = (const float **)gv_alloc(nq * (sizeof(float *) + 1));
    sc.heaps = (DbScanItem *)gv_alloc(ntasks * nq * hcap * sizeof(DbScanItem));
    sc.sizes = (size_t *)gv_calloc(ntasks * nq, sizeof(size_t));
    int rc = units && qs && sc.heaps && sc.sizes ? 0 : -1;
    if (rc == 0) {
        uint8_t *unit = (uint8_t *)(qs + nq);
        for (size_t i = 0; i < nq; i++) {
            unit[i] = (uint8_t)db_unit_query(p, queries + i * dim, dim, units + i * dim);
            qs[i] = unit[i] ? units + i * dim : queries + i * dim;
        }
        sc.queries = qs;
        sc.unit = unit;
        gv_search_pool_run(ntasks, db_scan_task, &sc);
        for (size_t i = 0; i < nq; i++) counts[i] = db_scan_emit(&sc, ntasks, i, out + i * cap);
    }
    gv_free(sc.heaps);
    gv_free(sc.sizes);
    gv_free(qs);
    gv_free(units);
    gv_free(list.ids);
    return rc;
}

/** @brief Build the adapter query for this plan; @p native_allow reports index-side allow-list support. */
static void db_plan_query(const DbPlan *p, const GV_Vector *qv, int range, GV_IndexQuery *iq,
                          int *native_allow, int *needs_post) {
    memset(iq, 0, sizeof(*iq));
    iq->query = qv;
    iq->metric = p->spec->metric;
    iq->nprobe = p->spec->nprobe;
    iq->rerank = p->spec->rerank;
    iq->exhaustive = p->exhaustive;
    unsigned caps = p->ops->caps;
    int kv = p->spec->filter_key != NULL && p->spec->filter_value != NULL;
    *native_allow = 0;
    if (p->allow && (caps & (range ? GV_IXCAP_RANGE_ALLOW : GV_IXCAP_ALLOW))) {
        iq->allow = p->allow;
        *native_allow = 1;
    } else if (kv && (caps & GV_IXCAP_KV)) {
        iq->filter_key = p->spec->filter_key;
        iq->filter_value = p->spec->filter_value;
        *native_allow = p->allow != NULL;
    }
    int from_index = p->soa == NULL && (p->spec->materialize || p->kv_post || p->residual);
    iq->ids_only = !from_index && (caps & GV_IXCAP_IDS_ONLY) && !iq->filter_key;
    iq->filter = p->residual && !p->soa && (caps & GV_IXCAP_EXPR) ? p->residual : NULL;
    *needs_post = p->mvcc || (p->residual && !iq->filter) || p->kv_post || (p->allow && !*native_allow);
}

/** @brief Rows to ask the index for when it leaves the allow-list (@p allow_post) or a residual test to the caller. */
static size_t db_initial_fetch(const DbPlan *p, size_t want, int needs_post, int allow_post, int residual_post) {
    if (!needs_post) return want;
    size_t fetch = want * 2 + 16;
    if (p->mvcc && !p->past && !allow_post && !residual_post && p->soa->version_deleted < fetch - want) {
        return want + p->soa->version_deleted;
    }
    if (allow_post && p->allow_card > 0 && p->total > 0) {
        double sel = (double)p->allow_card / (double)p->total;
        double est = (double)want / (sel > 1e-6 ? sel : 1e-6) * 1.25 + 16.0;
        if (est > (double)fetch) fetch = est > (double)p->total ? p->total : (size_t)est;
    }
    if (fetch > p->total && p->total >= want) fetch = p->total;
    return fetch < want ? want : fetch;
}

/** @brief Run the adapter, widening the fetch until @p want accepted rows or exhaustion. */
static int db_ann_collect_query(const DbPlan *p, const float *query, size_t want, int range,
                                float radius, GV_SearchResult *out) {
    GV_Vector qv = db_query_view(p->db, query);
    GV_IndexQuery iq;
    int native_allow = 0, needs_post = 0;
    db_plan_query(p, &qv, range, &iq, &native_allow, &needs_post);
    if (range && p->ops->range == NULL) return -1;

    size_t fetch = db_initial_fetch(p, want, needs_post, p->allow && !native_allow,
                                    p->kv_post || (p->residual && !iq.filter));
    for (;;) {
        GV_SearchResult *tmp = (GV_SearchResult *)gv_calloc(fetch, sizeof(GV_SearchResult));
        if (tmp == NULL) return -1;
        size_t ef = gv_search_override_ef();
        if (fetch > want && fetch > ef) ef = fetch;
        iq.ef = ef;
        GV_SearchOverride prev = gv_search_override_set(
            (GV_SearchOverride){ .ef_search = ef,
                                 .nprobe = iq.exhaustive ? GV_PROBE_ALL : gv_search_override_nprobe(),
                                 .filter = iq.filter, .filter_key = iq.filter_key,
                                 .filter_value = iq.filter_value });
        int n = range ? p->ops->range(p->db, &iq, radius, tmp, fetch)
                      : p->ops->knn(p->db, &iq, fetch, tmp);
        gv_search_override_restore(prev);
        if (n < 0) {
            gv_free(tmp);
            return -1;
        }
        size_t kept = 0;
        for (int i = 0; i < n; i++) {
            if (kept < want && (!needs_post || db_plan_accept(p, &tmp[i], native_allow))) {
                out[kept++] = tmp[i];
            } else if (tmp[i].vector) {
                vector_destroy((GV_Vector *)tmp[i].vector);
            }
        }
        gv_free(tmp);
        int exhausted = (size_t)n < fetch || fetch >= p->total;
        if (kept >= want || exhausted || !needs_post) return (int)kept;
        db_free_result_vectors(out, kept);
        fetch = fetch > p->total / 2 ? p->total : fetch * 2;
    }
}

/** @brief db_ann_collect_query with @p query normalised for the db. */
static int db_ann_collect(const DbPlan *p, const float *query, size_t want, int range, float radius,
                          GV_SearchResult *out) {
    db_check_metric(p->db, p->spec->metric);
    float *unit = (float *)gv_alloc(p->db->dimension * sizeof(float));
    if (db_unit_query(p, query, p->db->dimension, unit)) query = unit;
    int rc = db_ann_collect_query(p, query, want, range, radius, out);
    gv_free(unit);
    return rc;
}

/** @brief Plan and run one search: the @p cap nearest rows, with @p range only those within @p radius. */
static int db_exec_locked(const GV_Database *db, const float *query, size_t cap, int range, float radius,
                          GV_SearchResult *out, const GV_DbSearchSpec *spec) {
    if (db == NULL || query == NULL || out == NULL || cap == 0 || spec == NULL) return -1;
    memset(out, 0, cap * sizeof(GV_SearchResult));
    DbPlan p;
    int rc = db_plan_init(&p, db, spec);
    if (rc != 0) {
        db_plan_free(&p);
        return rc > 0 && !gv_pf_damaged(db->snapshot) ? 0 : -1;
    }
    int n = 0;
    if (!db_plan_brute(&p, cap)) n = db_ann_collect(&p, query, cap, range, radius, out);
    else if (db_exact_scan(&p, query, 1, cap, range, radius, 1, out, &n) != 0) n = -1;
    if (n > 0) n = db_materialize(&p, out, n);
    db_plan_free(&p);
    if (n >= 0 && gv_pf_damaged(db->snapshot)) {
        db_free_result_vectors(out, (size_t)n);
        return -1;
    }
    return n;
}

int db_search_exec_locked(const GV_Database *db, const float *query, size_t k,
                          GV_SearchResult *out, const GV_DbSearchSpec *spec) {
    return db_exec_locked(db, query, k, 0, 0.0f, out, spec);
}

int db_search_scan_locked(const GV_Database *db, const float *queries, size_t nq, size_t k,
                          GV_SearchResult *out, const GV_DbSearchSpec *spec, int *counts) {
    if ((unsigned)spec->metric > GV_DISTANCE_JACCARD) return 1;
    DbPlan p;
    int rc = db_plan_init(&p, db, spec);
    if (rc != 0 || p.soa == NULL || !(db_plan_brute(&p, k) || p.ops->type == GV_INDEX_TYPE_FLAT)) {
        db_plan_free(&p);
        return 1;
    }
    size_t depth = k < p.soa->count ? k : p.soa->count + 1;
    size_t heaps = GV_SCAN_HEAP_BYTES / sizeof(DbScanItem) / depth, lanes = (size_t)gv_get_cpu_count() * 4;
    if (heaps == 0) heaps = 1;
    if (lanes > heaps) lanes = heaps;
    size_t group = heaps / lanes < GV_SCAN_GROUP ? heaps / lanes : GV_SCAN_GROUP;
    for (size_t at = 0, n; at < nq && rc == 0; at += n) {
        n = nq - at < group ? nq - at : group;
        rc = db_exact_scan(&p, queries + at * db->dimension, n, k, 0, 0.0f, lanes, out + at * k, counts + at);
        for (size_t i = at; i < at + n && rc == 0; i++) {
            if (db_materialize(&p, out + i * k, counts[i]) < 0) rc = -1;
        }
    }
    db_plan_free(&p);
    return rc != 0 || gv_pf_damaged(db->snapshot) ? -1 : 0;
}

int db_range_exec_locked(const GV_Database *db, const float *query, float radius,
                         GV_SearchResult *out, size_t max_results, const GV_DbSearchSpec *spec) {
    return isnan(radius) ? -1 : db_exec_locked(db, query, max_results, 1, radius, out, spec);
}

int db_search_spec(const GV_Database *db, const float *query, size_t k,
                   GV_SearchResult *out, const GV_DbSearchSpec *spec) {
    if (db == NULL || query == NULL || out == NULL || k == 0 || spec == NULL) return -1;
    size_t mark = gv_tls_arena_mark();
    uint64_t start_us = db_get_time_us();
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    __atomic_add_fetch(&((GV_Database *)db)->total_queries, 1, __ATOMIC_RELAXED);
    int n = db_search_exec_locked(db, query, k, out, spec);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    gv_tls_arena_rewind(mark);
    db_record_latency((GV_Database *)db, db_get_time_us() - start_us, 0);
    db_note_accesses(db, out, n);
    return n;
}

int db_search_ids(const GV_Database *db, const float *query, size_t k,
                  GV_SearchResult *out, GV_DistanceType metric) {
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, metric);
    spec.materialize = 0;
    return db_search_spec(db, query, k, out, &spec);
}

size_t db_count(const GV_Database *db) {
    if (db == NULL) return 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    size_t n = db->count;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return n;
}

int db_copy_vectors(const GV_Database *db, const size_t *ids, size_t n, float *out,
                    unsigned char *ok) {
    if (db == NULL || (n > 0 && (ids == NULL || out == NULL || ok == NULL))) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *s = db_row_store(db);
    for (size_t i = 0; i < n; i++) {
        ok[i] = 0;
        if (s && ids[i] < s->count && soa_storage_is_deleted(s, ids[i]) == 0) {
            memcpy(out + i * db->dimension, soa_storage_row(s, ids[i]), db->dimension * sizeof(float));
            ok[i] = 1;
        }
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return s && !gv_pf_damaged(db->snapshot) ? 0 : -1;
}

int db_get_insert_timestamps(const GV_Database *db, const size_t *ids, size_t n, uint64_t *out) {
    if (db == NULL || (n > 0 && (ids == NULL || out == NULL))) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *s = db_row_store(db);
    for (size_t i = 0; i < n; i++) {
        size_t off;
        out[i] = (s && ids[i] < s->count) ? soa_storage_seg(s, ids[i], &off)->insert_timestamps[off] : 0;
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return s && !gv_pf_damaged(db->snapshot) ? 0 : -1;
}

int db_filter_match_ids(const GV_Database *db, const GV_Filter *filter, const size_t *ids,
                        size_t n, int *match) {
    if (db == NULL || filter == NULL || (n > 0 && (ids == NULL || match == NULL))) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *s = db_row_store(db);
    for (size_t i = 0; i < n; i++) {
        const GV_Metadata *m = soa_storage_get_metadata(s, ids[i]);
        match[i] = filter_eval_metadata(filter, m);
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return s && !gv_pf_damaged(db->snapshot) ? 0 : -1;
}

int db_metadata_values_copy(const GV_Database *db, const size_t *ids, size_t n,
                            const char *key, char **out) {
    if (db == NULL || key == NULL || (n > 0 && (ids == NULL || out == NULL))) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *s = db_row_store(db);
    int rc = s ? 0 : -1;
    for (size_t i = 0; i < n; i++) {
        out[i] = NULL;
        if (!s || ids[i] >= s->count) continue;
        for (const GV_Metadata *m = soa_storage_get_metadata(s, ids[i]); m; m = m->next) {
            if (m->key && m->value && strcmp(m->key, key) == 0) {
                out[i] = gv_dup_cstr(m->value);
                if (out[i] == NULL) rc = -1;
                break;
            }
        }
    }
    if (gv_pf_damaged(db->snapshot)) rc = -1;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}

#define GV_SEARCH_POOL_MAX_THREADS 63

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t work;
    pthread_cond_t done;
    pthread_t threads[GV_SEARCH_POOL_MAX_THREADS];
    size_t nthreads;
    int shutdown;
    uint64_t gen;
    GV_SearchPoolTask fn;
    void *ctx;
    size_t ntasks;
    size_t next;
    size_t finished;
    size_t active;
} GV_SearchPool;

static GV_SearchPool g_pool = { .mu = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER,
             .done = PTHREAD_COND_INITIALIZER };

static pthread_mutex_t g_pool_run_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;
static size_t g_pool_refused;

/** @brief Claim and run tasks of the current job; called and returns with g_pool.mu held. */
static void pool_drain_locked(void) {
    while (g_pool.fn != NULL && g_pool.next < g_pool.ntasks) {
        size_t t = g_pool.next++;
        GV_SearchPoolTask fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        pthread_mutex_unlock(&g_pool.mu);
        fn(ctx, t);
        pthread_mutex_lock(&g_pool.mu);
        g_pool.finished++;
    }
}

static void *pool_worker(void *arg) {
    (void)arg;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (!g_pool.shutdown && g_pool.gen == seen) pthread_cond_wait(&g_pool.work, &g_pool.mu);
        if (g_pool.shutdown) break;
        seen = g_pool.gen;
        g_pool.active++;
        pool_drain_locked();
        g_pool.active--;
        if (g_pool.active == 0 && g_pool.finished >= g_pool.ntasks) pthread_cond_broadcast(&g_pool.done);
    }
    pthread_mutex_unlock(&g_pool.mu);
    return NULL;
}

static void pool_after_fork_child(void) {
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.work, NULL);
    pthread_cond_init(&g_pool.done, NULL);
    pthread_mutex_init(&g_pool_run_mu, NULL);
    g_pool.nthreads = 0;
    g_pool.fn = NULL;
    g_pool.active = 0;
}

static void pool_shutdown(void) {
    pthread_mutex_lock(&g_pool.mu);
    g_pool.shutdown = 1;
    size_t n = g_pool.nthreads;
    g_pool.nthreads = 0;
    pthread_cond_broadcast(&g_pool.work);
    pthread_mutex_unlock(&g_pool.mu);
    for (size_t i = 0; i < n; i++) pthread_join(g_pool.threads[i], NULL);
}

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
__attribute__((destructor)) static void pool_destructor(void) { pool_shutdown(); }
#endif

static void pool_start(void) {
    long ncpu = gv_get_cpu_count();
    size_t want = ncpu > 1 ? (size_t)(ncpu - 1) : 0;
    if (want > GV_SEARCH_POOL_MAX_THREADS) want = GV_SEARCH_POOL_MAX_THREADS;
    size_t started = 0;
    for (size_t i = 0; i < want; i++) {
        if (pthread_create(&g_pool.threads[started], NULL, pool_worker, NULL) != 0) break;
        started++;
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.nthreads = started;
    pthread_mutex_unlock(&g_pool.mu);
#ifndef _WIN32
    pthread_atfork(NULL, NULL, pool_after_fork_child);
#endif
#if !defined(__GNUC__) && !defined(__clang__) && !defined(_WIN32)
    atexit(pool_shutdown);
#endif
}

size_t gv_search_pool_refused(void) { return __atomic_load_n(&g_pool_refused, __ATOMIC_RELAXED); }

void gv_search_pool_run(size_t ntasks, GV_SearchPoolTask fn, void *ctx) {
    if (ntasks == 0 || fn == NULL) return;
    if (ntasks > 1) pthread_once(&g_pool_once, pool_start);
    size_t at = 0;
    while (at + 1 < ntasks && pthread_mutex_trylock(&g_pool_run_mu) != 0) {
        if (at == 0) __atomic_fetch_add(&g_pool_refused, 1, __ATOMIC_RELAXED);
        fn(ctx, at++);
    }
    if (at + 1 == ntasks) {
        fn(ctx, at);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    if (g_pool.nthreads == 0 || g_pool.shutdown) {
        pthread_mutex_unlock(&g_pool.mu);
        pthread_mutex_unlock(&g_pool_run_mu);
        for (; at < ntasks; at++) fn(ctx, at);
        return;
    }
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.ntasks = ntasks;
    g_pool.next = at;
    g_pool.finished = at;
    g_pool.gen++;
    pthread_cond_broadcast(&g_pool.work);
    pool_drain_locked();
    while (g_pool.finished < ntasks || g_pool.active > 0) pthread_cond_wait(&g_pool.done, &g_pool.mu);
    g_pool.fn = NULL;
    g_pool.ctx = NULL;
    pthread_mutex_unlock(&g_pool.mu);
    pthread_mutex_unlock(&g_pool_run_mu);
}
