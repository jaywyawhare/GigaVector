#include <math.h>
#include <float.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "index/hnsw_filtered.h"
#include "core/scope.h"
#include "index/hnsw.h"
#include "hnsw_internal.h"
#include "core/memory.h"
#include "core/utils.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "storage/soa_storage.h"

/** Metric a filtered query ranks with: the requested one, else the index's. */
static GV_DistanceType filtered_metric(const GV_HNSWIndex *index, const GV_HNSWFilteredConfig *config) {
    if (!config || config->distance_type == GV_HNSW_FILTER_INDEX_METRIC) return index->distance_type;
    return config->distance_type;
}

int gv_hnsw_search_filtered(void *index_ptr, const float *query, size_t dimension,
                            size_t k, const GV_IdBitmap *allowed_set,
                            GV_SearchResult *results,
                            const GV_HNSWFilteredConfig *config) {
    if (!index_ptr || !query || !results) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (dimension != index->dimension) return -1;
    size_t ef = config ? config->ef_search : 0;
    return gv_hnsw_knn_internal(index, query, k, ef, filtered_metric(index, config),
                                allowed_set, NULL, NULL, GV_HNSW_OUT_VECTOR, results);
}

int gv_hnsw_range_search_filtered(void *index_ptr, const float *query, size_t dimension,
                                  float radius, const GV_IdBitmap *allowed_set,
                                  GV_SearchResult *results, size_t max_results,
                                  const GV_HNSWFilteredConfig *config) {
    if (!index_ptr || !query || !results) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (dimension != index->dimension) return -1;
    GV_DistanceType dtype = filtered_metric(index, config);
    if (isnan(radius) || (radius < 0.0f && dtype != GV_DISTANCE_DOT_PRODUCT)) return -1;
    if (max_results == 0) return 0;

    size_t ef_default = __atomic_load_n(&index->efSearch, __ATOMIC_RELAXED);
    size_t ef = (config && config->ef_search > 0) ? config->ef_search
              : (ef_default > 200 ? ef_default : 200);
    int n = gv_hnsw_knn_internal(index, query, max_results, ef, dtype, allowed_set,
                                 NULL, NULL, GV_HNSW_OUT_VECTOR, results);
    if (n <= 0) return n;
    size_t out = 0;
    while (out < (size_t)n && results[out].distance <= radius) out++;
    for (size_t i = out; i < (size_t)n; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
        results[i].vector = NULL;
    }
    return (int)out;
}

int gv_hnsw_search_ids(void *index_ptr, const float *query, size_t dimension, size_t k,
                       size_t ef, GV_DistanceType distance_type, const GV_IdBitmap *allowed,
                       GV_SearchResult *results) {
    if (!index_ptr || !query || !results) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (dimension != index->dimension) return -1;
    return gv_hnsw_knn_internal(index, query, k, ef, distance_type, allowed, NULL, NULL,
                                GV_HNSW_OUT_IDS, results);
}
