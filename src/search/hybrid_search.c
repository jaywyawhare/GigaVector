/**
 * @file hybrid_search.c
 * @brief Hybrid search implementation.
 */

#include "search/hybrid_search.h"
#include "core/scope.h"
#include "core/heap.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "search/fusion.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <pthread.h>
#ifndef _WIN32
#include <sys/time.h>
#endif
#include "core/compat.h"

struct GV_HybridSearcher {
    GV_Database *db;
    GV_BM25Index *bm25;
    GV_HybridConfig config;
    uint64_t epoch;
    pthread_mutex_t mutex;
};

static double get_time_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

static const GV_HybridConfig DEFAULT_CONFIG = {
    .fusion_type = GV_FUSION_LINEAR,
    .vector_weight = 0.5,
    .text_weight = 0.5,
    .rrf_k = 60.0,
    .distance_type = GV_DISTANCE_COSINE,
    .prefetch_k = 0
};

void hybrid_config_init(GV_HybridConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_HybridSearcher *hybrid_create(GV_Database *db, GV_BM25Index *bm25,
                                     const GV_HybridConfig *config) {
    if (!db || (!bm25 && db_text_field(db, NULL, 0) < 0)) return NULL;

    GV_HybridSearcher *searcher =
        (GV_HybridSearcher *)gv_db_calloc(db, 1, sizeof(GV_HybridSearcher));
    if (!searcher) return NULL;

    searcher->db = db;
    searcher->bm25 = bm25;
    searcher->config = config ? *config : DEFAULT_CONFIG;
    searcher->epoch = db_compaction_epoch(db);

    if (pthread_mutex_init(&searcher->mutex, NULL) != 0) {
        gv_db_free(db, searcher);
        return NULL;
    }

    return searcher;
}

void hybrid_destroy(GV_HybridSearcher *searcher) {
    if (!searcher) return;
    GV_Database *db = searcher->db;
    pthread_mutex_destroy(&searcher->mutex);
    if (db != NULL) {
        gv_db_free(db, searcher);
    } else {
        gv_free(searcher);
    }
}

double hybrid_linear_fusion(double vector_score, double text_score,
                                double vector_weight, double text_weight) {
    return vector_weight * vector_score + text_weight * text_score;
}

double hybrid_rrf_fusion(size_t vector_rank, size_t text_rank, double k) {
    double score = 0.0;
    if (vector_rank > 0) score += gv_fuse_rrf_term((double)vector_rank, k, 1.0);
    if (text_rank > 0) score += gv_fuse_rrf_term((double)text_rank, k, 1.0);
    return score;
}

double hybrid_normalize_score(double score, double min_score, double max_score) {
    return gv_fuse_minmax(score, min_score, max_score);
}

/** @brief Map the public fusion selector onto the shared fusion module. */
static GV_FuseMethod hybrid_fuse_method(GV_FusionType t) {
    switch (t) {
    case GV_FUSION_RRF:          return GV_FUSE_RRF;
    case GV_FUSION_WEIGHTED_RRF: return GV_FUSE_WEIGHTED_RRF;
    case GV_FUSION_DBSF:         return GV_FUSE_DBSF;
    case GV_FUSION_LINEAR:
    default:                     return GV_FUSE_LINEAR;
    }
}

int hybrid_search(GV_HybridSearcher *searcher, const float *query_vector,
                     const char *query_text, size_t k, GV_HybridResult *results) {
    return hybrid_search_opts(searcher, query_vector, query_text, k, NULL, NULL, results, NULL);
}

int hybrid_search_with_stats(GV_HybridSearcher *searcher, const float *query_vector,
                                 const char *query_text, size_t k,
                                 GV_HybridResult *results, GV_HybridStats *stats) {
    return hybrid_search_opts(searcher, query_vector, query_text, k, NULL, NULL, results, stats);
}

/** One hybrid query: what both sides search with and what they found. */
typedef struct {
    const GV_Database *db;
    GV_BM25Index *bm25;             /**< NULL for the text index of the database. */
    const GV_HybridConfig *cfg;
    const float *vector;
    const char *text;
    size_t k;
    size_t prefetch;
    GV_FuseItem *vec;
    GV_FuseItem *txt;
    size_t vec_n;
    size_t txt_n;
    double vector_ms;
    double text_ms;
} HybridQuery;

/** @brief Vector side over the rows of @p allow; searches exactly when the index finds fewer than k. */
static int hybrid_vectors_locked(HybridQuery *q, const GV_IdBitmap *allow) {
    double start = get_time_ms();
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, q->db, q->cfg->distance_type);
    spec.materialize = 0;
    spec.allow = allow;
    size_t mark = gv_tls_arena_mark();
    GV_SearchResult *r = (GV_SearchResult *)gv_calloc(q->prefetch, sizeof(*r));
    int n = r ? db_search_exec_locked(q->db, q->vector, q->prefetch, r, &spec) : -1;
    size_t rows = allow ? (size_t)gv_id_bitmap_cardinality(allow) : q->db->count;
    if (n >= 0 && (size_t)n < q->k && (size_t)n < rows) {
        spec.exhaustive = 1;
        n = db_search_exec_locked(q->db, q->vector, q->prefetch, r, &spec);
    }
    gv_tls_arena_rewind(mark);
    if (n > 0) {
        q->vec_n = (size_t)n;
        gv_fuse_items_from_results(r, q->vec_n, 1, q->cfg->distance_type, q->vec);
    }
    gv_free(r);
    q->vector_ms = get_time_ms() - start;
    return n < 0 ? -1 : 0;
}

/** @brief Text side over the rows of @p opts->allow; *@p stale as for gv_db_text_search_locked(). */
static int hybrid_text_locked(HybridQuery *q, const GV_TextSearchOptions *opts, int *stale) {
    double start = get_time_ms();
    int n = -1;
    if (q->bm25) {
        const GV_SoAStorage *rows = db_row_store(q->db);
        GV_BM25Result *r = (GV_BM25Result *)gv_calloc(q->prefetch, sizeof(*r));
        n = r ? bm25_search_opts(q->bm25, q->text, q->prefetch, opts, r) : -1;
        for (int i = 0; i < n; i++)
            if (!rows || db_row_live_locked(q->db, rows, r[i].doc_id))
                q->txt[q->txt_n++] = (GV_FuseItem){.id = r[i].doc_id, .score = (float)r[i].score};
        gv_free(r);
    } else {
        GV_FTResult *r = (GV_FTResult *)gv_calloc(q->prefetch, sizeof(*r));
        n = r ? gv_db_text_search_locked(q->db, q->text, q->prefetch, opts, 0, r, stale) : -1;
        for (int i = 0; i < n; i++)
            q->txt[q->txt_n++] = (GV_FuseItem){.id = r[i].doc_id, .score = r[i].score};
        if (n > 0) ft_free_results(r, (size_t)n);
        gv_free(r);
    }
    q->text_ms = get_time_ms() - start;
    return n < 0 ? -1 : 0;
}

/** @brief Run both sides under one read lock, so they see the same rows and the same filter. */
static int hybrid_collect(HybridQuery *q, uint64_t epoch, const GV_Filter *filter, const GV_TextSearchOptions *opts) {
    GV_Database *db = (GV_Database *)(uintptr_t)q->db;
    for (int tries = 0; tries < 3; tries++) {
        GV_TextSearchOptions o = *opts;
        GV_IdBitmap *own = NULL;
        int stale = 0;
        q->vec_n = q->txt_n = 0;
        uint64_t start = db_get_time_us();
        pthread_rwlock_rdlock(&db->rwlock);
        int rc = q->text && q->bm25 && __atomic_load_n(&db->compaction_epoch, __ATOMIC_SEQ_CST) != epoch ? -1 : 0;
        if (rc == 0) rc = gv_db_filter_rows_locked(db, filter, opts->allow, &own, &o.allow);
        if (rc == 0 && q->text) rc = hybrid_text_locked(q, &o, &stale);
        if (rc == 0 && q->vector) rc = hybrid_vectors_locked(q, o.allow);
        pthread_rwlock_unlock(&db->rwlock);
        gv_id_bitmap_free(own);
        if (rc == 0 && q->vector) {
            __atomic_add_fetch(&db->total_queries, 1, __ATOMIC_RELAXED);
            db_record_latency(db, db_get_time_us() - start, 0);
            for (size_t i = 0; db->tiering_enabled && db->tiered_storage && i < q->vec_n; i++)
                gv_db_record_vector_access(db, q->vec[i].id);
        }
        if (rc == 0) return 0;
        if (!stale || gv_db_text_heal(db) != 0) return -1;
    }
    return -1;
}

/** @brief Candidates found by either side, counted once. */
static size_t hybrid_unique(const HybridQuery *q) {
    size_t unique = q->vec_n + q->txt_n;
    GV_IdMap seen = {0};
    if (gv_id_map_reserve(&seen, q->vec_n + 1) == 0) {
        for (size_t i = 0; i < q->vec_n; i++) (void)gv_id_map_put(&seen, (uint64_t)q->vec[i].id, i);
        for (size_t j = 0; j < q->txt_n; j++)
            if (gv_id_map_get(&seen, (uint64_t)q->txt[j].id) != GV_ID_MAP_NONE) unique--;
    }
    gv_id_map_free(&seen);
    return unique;
}

/** @brief Fuse the candidates of @p q into @p results; the number of results. */
static int hybrid_fuse(const HybridQuery *q, GV_FusedHit *fused, GV_HybridResult *results) {
    GV_FuseList lists[2] = {
        { q->vec, q->vec_n, q->cfg->vector_weight },
        { q->txt, q->txt_n, q->cfg->text_weight },
    };
    int n = gv_fuse(lists, 2, hybrid_fuse_method(q->cfg->fusion_type), q->cfg->rrf_k, fused, q->k);
    for (int i = 0; i < n; i++) {
        results[i].vector_index = fused[i].id;
        results[i].combined_score = fused[i].fused;
        results[i].vector_score = fused[i].raw[0];
        results[i].text_score = fused[i].raw[1];
        results[i].vector_rank = fused[i].rank[0];
        results[i].text_rank = fused[i].rank[1];
    }
    return n;
}

int hybrid_search_opts(GV_HybridSearcher *searcher, const float *query_vector, const char *query_text, size_t k,
                       const GV_TextSearchOptions *opts, const char *filter_expr, GV_HybridResult *results,
                       GV_HybridStats *stats) {
    if (!searcher || k == 0 || !results) return -1;
    if (!query_vector && !query_text) return -1;

    double start_time = get_time_ms();
    GV_TextSearchOptions defaults;
    text_search_options_init(&defaults);
    GV_Filter *filter = filter_expr ? filter_parse(filter_expr) : NULL;
    if (filter_expr && !filter) return -1;

    pthread_mutex_lock(&searcher->mutex);
    GV_HybridConfig config = searcher->config;
    HybridQuery q = {.db = searcher->db, .bm25 = searcher->bm25, .cfg = &config,
                     .vector = query_vector, .text = query_text, .k = k};
    uint64_t epoch = searcher->epoch;
    pthread_mutex_unlock(&searcher->mutex);

    q.prefetch = config.prefetch_k > 0 ? config.prefetch_k : k * 3;
    if (q.prefetch < k) q.prefetch = k;
    q.vec = (GV_FuseItem *)gv_calloc(q.prefetch, sizeof(GV_FuseItem));
    q.txt = (GV_FuseItem *)gv_calloc(q.prefetch, sizeof(GV_FuseItem));
    GV_FusedHit *fused = (GV_FusedHit *)gv_calloc(k, sizeof(GV_FusedHit));
    int n = q.vec && q.txt && fused ? hybrid_collect(&q, epoch, filter, opts ? opts : &defaults) : -1;
    if (n == 0) {
        double fusion_start = get_time_ms();
        n = hybrid_fuse(&q, fused, results);
        if (stats) {
            stats->vector_candidates = q.vec_n;
            stats->text_candidates = q.txt_n;
            stats->unique_candidates = hybrid_unique(&q);
            stats->vector_search_time_ms = q.vector_ms;
            stats->text_search_time_ms = q.text_ms;
            stats->fusion_time_ms = get_time_ms() - fusion_start;
            stats->total_time_ms = get_time_ms() - start_time;
        }
    }
    filter_destroy(filter);
    gv_free(q.vec);
    gv_free(q.txt);
    gv_free(fused);
    return n;
}

/** @brief Point @p searcher at a (re)built BM25 index and accept the database's current slot numbering. */
int hybrid_set_bm25(GV_HybridSearcher *searcher, GV_BM25Index *bm25) {
    if (!searcher || !bm25) return -1;
    pthread_mutex_lock(&searcher->mutex);
    searcher->bm25 = bm25;
    searcher->epoch = db_compaction_epoch(searcher->db);
    pthread_mutex_unlock(&searcher->mutex);
    return 0;
}

int hybrid_search_vector_only(GV_HybridSearcher *searcher, const float *query_vector,
                                  size_t k, GV_HybridResult *results) {
    return hybrid_search(searcher, query_vector, NULL, k, results);
}

int hybrid_search_text_only(GV_HybridSearcher *searcher, const char *query_text,
                                size_t k, GV_HybridResult *results) {
    return hybrid_search(searcher, NULL, query_text, k, results);
}

int hybrid_set_config(GV_HybridSearcher *searcher, const GV_HybridConfig *config) {
    if (!searcher || !config) return -1;

    pthread_mutex_lock(&searcher->mutex);
    searcher->config = *config;
    pthread_mutex_unlock(&searcher->mutex);

    return 0;
}

int hybrid_get_config(const GV_HybridSearcher *searcher, GV_HybridConfig *config) {
    if (!searcher || !config) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&searcher->mutex);
    *config = searcher->config;
    pthread_mutex_unlock((pthread_mutex_t *)&searcher->mutex);

    return 0;
}

int hybrid_set_weights(GV_HybridSearcher *searcher, double vector_weight,
                           double text_weight) {
    if (!searcher) return -1;
    if (vector_weight < 0.0 || text_weight < 0.0) return -1;

    double sum = vector_weight + text_weight;
    if (sum <= 0.0) return -1;

    pthread_mutex_lock(&searcher->mutex);
    searcher->config.vector_weight = vector_weight / sum;
    searcher->config.text_weight = text_weight / sum;
    pthread_mutex_unlock(&searcher->mutex);

    return 0;
}
