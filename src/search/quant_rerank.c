/**
 * @file quant_rerank.c
 * @brief Quantization-aware two-stage reranking pipeline implementation.
 *
 * Stage 1: id-only ANN retrieval of oversample_factor*k candidates.
 * Stage 2: asymmetric quantized distance under the same metric as stage 1
 *          (quant_prepare_query_metric); sort by rerank_score ascending.
 *
 * gv_db_search_with_rerank() reranks with exact float32 distances under the
 * database's default metric, without requiring a codebook.
 */

#include "search/quant_rerank.h"
#include "core/heap.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "schema/vector.h"
#include "search/distance.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

/** Default oversample factor when caller passes 0. */
#define GV_QUANT_RERANK_DEFAULT_OVERSAMPLE 4

/** Order by rerank score ascending, then by vector index. */
static int compare_rerank_asc(const void *a, const void *b) {
    const GV_QuantRerankResult *ra = (const GV_QuantRerankResult *)a;
    const GV_QuantRerankResult *rb = (const GV_QuantRerankResult *)b;
    if (ra->rerank_score < rb->rerank_score) return -1;
    if (ra->rerank_score > rb->rerank_score) return  1;
    return (ra->index > rb->index) - (ra->index < rb->index);
}

void quant_rerank_config_init(GV_QuantRerankConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->oversample_factor = GV_QUANT_RERANK_DEFAULT_OVERSAMPLE;
    cfg->distance_type     = GV_DISTANCE_EUCLIDEAN; /* 0 */
}

/** @brief Stage-1 candidate count: oversample * k with an overflow guard. */
static size_t rerank_fetch_k(size_t k, size_t oversample) {
    if (oversample == 0) oversample = GV_QUANT_RERANK_DEFAULT_OVERSAMPLE;
    return (k > SIZE_MAX / oversample) ? k : oversample * k;
}

int quant_rerank_search(GV_Database *db, const float *query, size_t k,
                        const GV_QuantRerankConfig *cfg,
                        GV_QuantRerankResult *out) {
    if (!db || !query || k == 0 || !cfg || !out) return -1;
    if (!cfg->codebook || !cfg->codes || cfg->code_stride == 0) return -1;

    size_t fetch_k = rerank_fetch_k(k, cfg->oversample_factor);
    size_t dim = database_dimension(db);
    if (dim == 0) return -1;
    GV_DistanceType metric = (GV_DistanceType)cfg->distance_type;

    GV_SearchResult *search_res = gv_calloc(fetch_k, sizeof(GV_SearchResult));
    if (!search_res) return -1;

    int found = db_search_ids(db, query, fetch_k, search_res, metric);
    if (found <= 0) {
        gv_free(search_res);
        return (found == 0) ? 0 : -1;
    }

    GV_QuantQuery prepared;
    if (quant_prepare_query_metric(cfg->codebook, query, dim, metric, &prepared) != 0) {
        gv_free(search_res);
        return -1;
    }
    GV_QuantRerankResult *candidates = gv_alloc((size_t)found * sizeof(GV_QuantRerankResult));
    if (!candidates) {
        quant_query_destroy(&prepared);
        gv_free(search_res);
        return -1;
    }

    size_t valid = 0;
    for (int i = 0; i < found; i++) {
        size_t vid = search_res[i].id;
        if (vid >= cfg->codes_count) continue;
        float refined = quant_distance_prepared(&prepared, cfg->codes + vid * cfg->code_stride);
        if (isnan(refined)) continue;
        candidates[valid].index        = vid;
        candidates[valid].approx_score = search_res[i].distance;
        candidates[valid].rerank_score = refined;
        valid++;
    }
    quant_query_destroy(&prepared);
    gv_free(search_res);

    size_t result_count = gv_topk_select(candidates, valid, sizeof(GV_QuantRerankResult), k,
                                         compare_rerank_asc);
    memcpy(out, candidates, result_count * sizeof(GV_QuantRerankResult));
    gv_free(candidates);
    return (int)result_count;
}

typedef struct {
    size_t index;
    size_t row;
    float  exact;
} ExactRerankCandidate;

/** Order by exact distance ascending, then by vector index. */
static int compare_exact_asc(const void *a, const void *b) {
    const ExactRerankCandidate *x = (const ExactRerankCandidate *)a;
    const ExactRerankCandidate *y = (const ExactRerankCandidate *)b;
    if (x->exact < y->exact) return -1;
    if (x->exact > y->exact) return  1;
    return (x->index > y->index) - (x->index < y->index);
}

int gv_db_search_with_rerank(GV_Database *db, const float *query, size_t k,
                              size_t oversample, GV_SearchResult *out) {
    if (!db || !query || k == 0 || !out) return -1;

    size_t fetch_k = rerank_fetch_k(k, oversample);
    size_t dim = database_dimension(db);
    if (dim == 0) return -1;
    GV_DistanceType metric = db_default_metric(db);

    GV_SearchResult *search_res = gv_calloc(fetch_k, sizeof(GV_SearchResult));
    size_t *ids = gv_alloc(fetch_k * sizeof(size_t));
    float *vecs = gv_alloc(fetch_k * dim * sizeof(float));
    unsigned char *ok = gv_alloc(fetch_k);
    float *exact = gv_alloc(fetch_k * sizeof(float));
    ExactRerankCandidate *cands = gv_alloc(fetch_k * sizeof(ExactRerankCandidate));
    int rc = -1;
    if (!search_res || !ids || !vecs || !ok || !exact || !cands) goto out;

    int found = db_search_ids(db, query, fetch_k, search_res, metric);
    if (found <= 0) {
        rc = found;
        goto out;
    }
    for (int i = 0; i < found; i++) ids[i] = search_res[i].id;
    if (db_copy_vectors(db, ids, (size_t)found, vecs, ok) != 0) goto out;
    gv_distance_rows(query, vecs, (size_t)found, dim, metric, exact);

    size_t valid = 0;
    for (int i = 0; i < found; i++) {
        if (!ok[i] || isnan(exact[i])) continue;
        cands[valid].index = ids[i];
        cands[valid].row = (size_t)i;
        cands[valid].exact = exact[i];
        valid++;
    }
    size_t result_count = gv_topk_select(cands, valid, sizeof(ExactRerankCandidate), k,
                                         compare_exact_asc);
    for (size_t i = 0; i < result_count; i++) {
        memset(&out[i], 0, sizeof(GV_SearchResult));
        out[i].id = cands[i].index;
        out[i].distance = cands[i].exact;
        out[i].vector = vector_create_from_data(dim, vecs + cands[i].row * dim);
    }
    rc = (int)result_count;
out:
    gv_free(search_res);
    gv_free(ids);
    gv_free(vecs);
    gv_free(ok);
    gv_free(exact);
    gv_free(cands);
    return rc;
}
