/**
 * @file sparse_dense_fusion.c
 * @brief Learned sparse + dense fusion implementation.
 *
 * Implements four fusion strategies for combining learned-sparse (SPLADE-style)
 * retrieval results with dense vector search results:
 *   - RRF (Reciprocal Rank Fusion)
 *   - Weighted RRF
 *   - Linear (normalised score combination)
 *   - Convex (alpha-weighted combination)
 *
 * Deduplication is performed by vector_id; when a document appears in both
 * result lists the entry with the higher individual source score is kept and
 * receives the fused score.
 */

#include "search/sparse_dense_fusion.h"
#include "search/fusion.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "multimodal/learned_sparse.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static const GV_SparseDenseFusionConfig DEFAULT_CONFIG = {
    .type          = GV_SPARSE_DENSE_FUSION_RRF,
    .sparse_weight = 0.5f,
    .dense_weight  = 0.5f,
    .rrf_k         = 60,
    .inputs_are_distances = 0,
    .dense_metric  = GV_DISTANCE_EUCLIDEAN,
    .sparse_epoch  = GV_SPARSE_EPOCH_UNCHECKED
};

void sparse_dense_fusion_config_init(GV_SparseDenseFusionConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

int sparse_dense_fuse(const GV_SearchResult *sparse_results, size_t sparse_count,
                      const GV_SearchResult *dense_results, size_t dense_count,
                      GV_SearchResult *fused, size_t max_fused,
                      const GV_SparseDenseFusionConfig *config) {
    if (!fused || max_fused == 0) return -1;
    if ((sparse_count > 0 && !sparse_results) || (dense_count > 0 && !dense_results)) return -1;
    if (sparse_count == 0 && dense_count == 0) return 0;

    GV_SparseDenseFusionConfig cfg = config ? *config : DEFAULT_CONFIG;
    GV_FuseItem *sp = (GV_FuseItem *)gv_alloc((sparse_count ? sparse_count : 1) * sizeof(GV_FuseItem));
    GV_FuseItem *dn = (GV_FuseItem *)gv_alloc((dense_count ? dense_count : 1) * sizeof(GV_FuseItem));
    GV_FusedHit *hits = (GV_FusedHit *)gv_alloc(max_fused * sizeof(GV_FusedHit));
    if (!sp || !dn || !hits) {
        gv_free(sp);
        gv_free(dn);
        gv_free(hits);
        return -1;
    }
    for (size_t i = 0; i < sparse_count; i++) {
        sp[i].id = sparse_results[i].id;
        sp[i].score = cfg.inputs_are_distances ? -sparse_results[i].distance : sparse_results[i].distance;
    }
    gv_fuse_items_from_results(dense_results, dense_count, cfg.inputs_are_distances,
                               cfg.dense_metric, dn);

    double sw = cfg.sparse_weight, dw = cfg.dense_weight;
    GV_FuseMethod method = GV_FUSE_RRF;
    switch (cfg.type) {
    case GV_SPARSE_DENSE_FUSION_RRF:
        method = GV_FUSE_RRF;
        break;
    case GV_SPARSE_DENSE_FUSION_WEIGHTED_RRF:
        method = GV_FUSE_WEIGHTED_RRF;
        break;
    case GV_SPARSE_DENSE_FUSION_LINEAR: {
        double sum = sw + dw;
        if (sum <= 0.0) sum = 1.0;
        sw /= sum;
        dw /= sum;
        method = GV_FUSE_LINEAR;
        break;
    }
    case GV_SPARSE_DENSE_FUSION_CONVEX:
        dw = cfg.dense_weight;
        sw = 1.0 - dw;
        method = GV_FUSE_LINEAR;
        break;
    }
    GV_FuseList lists[2] = { { sp, sparse_count, sw }, { dn, dense_count, dw } };
    int n = gv_fuse(lists, 2, method, (double)cfg.rrf_k, hits, max_fused);
    for (int i = 0; i < n; i++) {
        memset(&fused[i], 0, sizeof(GV_SearchResult));
        fused[i].id = hits[i].id;
        fused[i].distance = (float)hits[i].fused;
    }
    gv_free(sp);
    gv_free(dn);
    gv_free(hits);
    return n;
}

/** @brief Parse decimal token ids into learned-sparse query entries; -1 on a malformed term. */
static int sdf_parse_terms(const char **terms, const float *weights, size_t n, GV_LSSparseEntry *out) {
    for (size_t i = 0; i < n; i++) {
        if (!terms[i] || !terms[i][0]) return -1;
        char *end = NULL;
        errno = 0;
        unsigned long v = strtoul(terms[i], &end, 10);
        if (errno != 0 || *end != '\0' || v > UINT32_MAX) return -1;
        out[i].token_id = (uint32_t)v;
        out[i].weight = weights[i];
    }
    return 0;
}

int sparse_dense_search(void *sparse_index, void *dense_index,
                        const char **sparse_terms, const float *sparse_weights,
                        size_t sparse_term_count,
                        const float *dense_query, size_t dimension,
                        size_t k, GV_SearchResult *fused,
                        const GV_SparseDenseFusionConfig *config) {
    if (!fused || k == 0 || (!sparse_index && !dense_index)) return -1;
    GV_SparseDenseFusionConfig cfg = config ? *config : DEFAULT_CONFIG;
    cfg.inputs_are_distances = 1;
    size_t fetch = k > SIZE_MAX / 4 ? k : k * 4;

    GV_SearchResult *sp = (GV_SearchResult *)gv_calloc(fetch, sizeof(GV_SearchResult));
    GV_SearchResult *dn = (GV_SearchResult *)gv_calloc(fetch, sizeof(GV_SearchResult));
    GV_LearnedSparseResult *lsr = (GV_LearnedSparseResult *)gv_calloc(fetch, sizeof(GV_LearnedSparseResult));
    GV_LSSparseEntry *q = (GV_LSSparseEntry *)gv_calloc(sparse_term_count ? sparse_term_count : 1,
                                                        sizeof(GV_LSSparseEntry));
    int rc = -1;
    size_t sn = 0, dnn = 0;
    if (!sp || !dn || !lsr || !q) goto out;

    const GV_Database *db = (const GV_Database *)dense_index;
    int check_epoch = db && sparse_index && cfg.sparse_epoch != GV_SPARSE_EPOCH_UNCHECKED;
    if (check_epoch && db_compaction_epoch(db) != cfg.sparse_epoch) goto out;

    if (sparse_index && sparse_term_count > 0) {
        if (!sparse_terms || !sparse_weights ||
            sdf_parse_terms(sparse_terms, sparse_weights, sparse_term_count, q) != 0) goto out;
        int n = ls_search((const GV_LearnedSparseIndex *)sparse_index, q, sparse_term_count, fetch, lsr);
        if (n < 0) goto out;
        for (int i = 0; i < n; i++) {
            sp[i].id = lsr[i].doc_index;
            sp[i].distance = -lsr[i].score;
        }
        sn = (size_t)n;
    }
    if (db && dense_query) {
        if (dimension != database_dimension(db)) goto out;
        int n = db_search_ids(db, dense_query, fetch, dn, cfg.dense_metric);
        if (n < 0) goto out;
        dnn = (size_t)n;
    }
    if (check_epoch && db_compaction_epoch(db) != cfg.sparse_epoch) goto out;

    rc = sparse_dense_fuse(sp, sn, dn, dnn, fused, k, &cfg);
    for (int i = 0; i < rc; i++) fused[i].distance = -fused[i].distance;
out:
    gv_free(sp);
    gv_free(dn);
    gv_free(lsr);
    gv_free(q);
    return rc;
}
