/**
 * @file recommend.c
 * @brief Recommendation API: find similar vectors based on positive/negative examples.
 */

#include "features/recommend.h"
#include "core/memory.h"
#include "storage/database.h"
#include "core/types.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

static const GV_RecommendConfig DEFAULT_CONFIG = {
    .positive_weight = 1.0f,
    .negative_weight = 0.5f,
    .distance_type   = 1,      /* GV_DISTANCE_COSINE */
    .oversample      = 2,
    .exclude_input   = 1
};

void recommend_config_init(GV_RecommendConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

/**
 * @brief L2-normalize a vector in place.
 *
 * If the norm is zero (or very close), the vector is left unchanged.
 */
static void l2_normalize(float *vec, size_t dim) {
    double norm_sq = 0.0;
    for (size_t i = 0; i < dim; i++) {
        norm_sq += (double)vec[i] * (double)vec[i];
    }
    if (norm_sq < 1e-30) return;
    double inv_norm = 1.0 / sqrt(norm_sq);
    for (size_t i = 0; i < dim; i++) {
        vec[i] = (float)((double)vec[i] * inv_norm);
    }
}

/** @brief Ascending size_t comparator for qsort/bsearch. */
static int cmp_size(const void *a, const void *b) {
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

/**
 * @brief Search with @p query and write up to @p k results, skipping ids in the sorted @p exclude set.
 * @return Number of results written, or -1 on error.
 */
static int recommend_search(const GV_Database *db, const float *query, size_t k,
                            const GV_RecommendConfig *cfg,
                            const size_t *exclude, size_t exclude_count,
                            GV_RecommendResult *out) {
    size_t over = cfg->oversample ? cfg->oversample : 1;
    size_t want = k + exclude_count;
    if (want < k) return -1;
    size_t search_k = want > SIZE_MAX / over ? want : want * over;
    if (search_k > SIZE_MAX / sizeof(GV_SearchResult)) return -1;

    GV_SearchResult *res = (GV_SearchResult *)gv_calloc(search_k, sizeof(GV_SearchResult));
    if (!res) return -1;
    int found = db_search_scored(db, query, search_k, res, (GV_DistanceType)cfg->distance_type);
    if (found < 0) {
        gv_free(res);
        return -1;
    }

    size_t written = 0;
    for (int i = 0; i < found && written < k; i++) {
        size_t idx = res[i].id;
        if (exclude_count && bsearch(&idx, exclude, exclude_count, sizeof(size_t), cmp_size)) continue;
        out[written].index = idx;
        out[written].score = res[i].distance;
        written++;
    }
    gv_free(res);
    return (int)written;
}

/**
 * @brief Build the normalized query: weighted positive centroid minus weighted negative centroid.
 * @return Newly allocated vector of @p dim floats, or NULL on OOM.
 */
static float *recommend_centroid_query(const float *pos, size_t pos_count,
                                       const float *neg, size_t neg_count,
                                       size_t dim, const GV_RecommendConfig *cfg) {
    float *query = (float *)gv_calloc(dim, sizeof(float));
    if (!query) return NULL;
    float ps = cfg->positive_weight / (float)pos_count;
    for (size_t p = 0; p < pos_count; p++) {
        const float *v = pos + p * dim;
        for (size_t d = 0; d < dim; d++) query[d] += v[d] * ps;
    }
    if (neg && neg_count > 0) {
        float ns = cfg->negative_weight / (float)neg_count;
        for (size_t n = 0; n < neg_count; n++) {
            const float *v = neg + n * dim;
            for (size_t d = 0; d < dim; d++) query[d] -= v[d] * ns;
        }
    }
    l2_normalize(query, dim);
    return query;
}

int recommend_by_vector(const GV_Database *db,
                            const float *positive_vectors, size_t positive_count,
                            const float *negative_vectors, size_t negative_count,
                            size_t dimension, size_t k, const GV_RecommendConfig *config,
                            GV_RecommendResult *results) {
    if (!db || !results || k == 0) return -1;
    if (!positive_vectors || positive_count == 0) return -1;
    if (dimension == 0 || dimension != database_dimension(db)) return -1;

    GV_RecommendConfig cfg = config ? *config : DEFAULT_CONFIG;
    float *query = recommend_centroid_query(positive_vectors, positive_count,
                                            negative_vectors, negative_count, dimension, &cfg);
    if (!query) return -1;
    int n = recommend_search(db, query, k, &cfg, NULL, 0, results);
    gv_free(query);
    return n;
}

/** @brief Copy live rows @p ids into a new buffer of count*dim floats; NULL if any row is missing or deleted. */
static float *recommend_copy_rows(const GV_Database *db, const size_t *ids, size_t count, size_t dim) {
    if (count > SIZE_MAX / dim / sizeof(float)) return NULL;
    float *buf = (float *)gv_alloc(count * dim * sizeof(float));
    if (!buf) return NULL;
    for (size_t i = 0; i < count; i++) {
        if (db_get_vector_copy(db, ids[i], buf + i * dim, dim, NULL) != 0) {
            gv_free(buf);
            return NULL;
        }
    }
    return buf;
}

int recommend_by_id(const GV_Database *db,
                        const size_t *positive_ids, size_t positive_count,
                        const size_t *negative_ids, size_t negative_count,
                        size_t k, const GV_RecommendConfig *config,
                        GV_RecommendResult *results) {
    if (!db || !results || k == 0) return -1;
    if (!positive_ids || positive_count == 0) return -1;
    if (!negative_ids) negative_count = 0;

    GV_RecommendConfig cfg = config ? *config : DEFAULT_CONFIG;
    size_t dim = database_dimension(db);
    if (dim == 0 || positive_count > SIZE_MAX - negative_count) return -1;

    float *pos_buf = recommend_copy_rows(db, positive_ids, positive_count, dim);
    float *neg_buf = negative_count ? recommend_copy_rows(db, negative_ids, negative_count, dim) : NULL;
    size_t exclude_count = cfg.exclude_input ? positive_count + negative_count : 0;
    size_t *exclude = exclude_count ? (size_t *)gv_alloc(exclude_count * sizeof(size_t)) : NULL;
    float *query = NULL;
    int n = -1;

    if (!pos_buf || (negative_count && !neg_buf) || (exclude_count && !exclude)) goto out;
    if (exclude_count) {
        memcpy(exclude, positive_ids, positive_count * sizeof(size_t));
        if (negative_count) memcpy(exclude + positive_count, negative_ids, negative_count * sizeof(size_t));
        qsort(exclude, exclude_count, sizeof(size_t), cmp_size);
    }
    query = recommend_centroid_query(pos_buf, positive_count, neg_buf, negative_count, dim, &cfg);
    if (query) n = recommend_search(db, query, k, &cfg, exclude, exclude_count, results);

out:
    gv_free(query);
    gv_free(exclude);
    gv_free(neg_buf);
    gv_free(pos_buf);
    return n;
}

int recommend_discover(const GV_Database *db,
                           const float *target, const float *context,
                           size_t dimension, size_t k, const GV_RecommendConfig *config,
                           GV_RecommendResult *results) {
    if (!db || !results || k == 0) return -1;
    if (!target || !context) return -1;
    if (dimension == 0 || dimension != database_dimension(db)) return -1;

    GV_RecommendConfig cfg = config ? *config : DEFAULT_CONFIG;
    float *direction = (float *)gv_alloc(dimension * sizeof(float));
    if (!direction) return -1;
    for (size_t d = 0; d < dimension; d++) direction[d] = target[d] - context[d];
    l2_normalize(direction, dimension);

    int n = recommend_search(db, direction, k, &cfg, NULL, 0, results);
    gv_free(direction);
    return n;
}
