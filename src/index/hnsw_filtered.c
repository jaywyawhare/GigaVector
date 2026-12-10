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
#include "multimodal/payload_index.h"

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
                                allowed_set, NULL, NULL, 0, results);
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
                                 NULL, NULL, 0, results);
    if (n <= 0) return n;
    size_t out = 0;
    while (out < (size_t)n && results[out].distance <= radius) out++;
    for (size_t i = out; i < (size_t)n; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
        results[i].vector = NULL;
    }
    return (int)out;
}

/* ---- Filter bitmap builder ---- */

GV_IdBitmap *gv_build_filter_bitmap(void *payload_index_ptr,
                                    const char *filter_key, int filter_op,
                                    const char *filter_value) {
    if (!payload_index_ptr || !filter_key || !filter_value) return NULL;
    GV_PayloadIndex *pi = (GV_PayloadIndex *)payload_index_ptr;

    GV_IdBitmap *bitmap = gv_id_bitmap_create();
    if (!bitmap) return NULL;

    /* Determine field type from the payload index by doing an EQ query with each type
     * and see which yields results. We iterate over possible field types. */
    GV_PayloadQuery q;
    memset(&q, 0, sizeof(q));
    q.field_name = filter_key;

    /* Try string first (most common for filter expressions) */
    q.field_type = GV_FIELD_STRING;

    switch (filter_op) {
    case 0: /* EQ */
        q.op = GV_PAYLOAD_OP_EQ;
        q.value.string_val = filter_value;
        break;
    case 1: /* NE */
        q.op = GV_PAYLOAD_OP_NE;
        q.value.string_val = filter_value;
        break;
    case 2: /* GT */
        q.op = GV_PAYLOAD_OP_GT;
        q.value.string_val = filter_value;
        break;
    case 3: /* GE */
        q.op = GV_PAYLOAD_OP_GE;
        q.value.string_val = filter_value;
        break;
    case 4: /* LT */
        q.op = GV_PAYLOAD_OP_LT;
        q.value.string_val = filter_value;
        break;
    case 5: /* LE */
        q.op = GV_PAYLOAD_OP_LE;
        q.value.string_val = filter_value;
        break;
    case 6: /* CONTAINS */
        q.op = GV_PAYLOAD_OP_CONTAINS;
        q.value.string_val = filter_value;
        break;
    case 7: /* PREFIX */
        q.op = GV_PAYLOAD_OP_PREFIX;
        q.value.string_val = filter_value;
        break;
    default:
        gv_id_bitmap_free(bitmap);
        return NULL;
    }

    /* Query into a temporary array, then copy IDs into bitmap */
    size_t total = payload_index_total_entries(pi);
    if (total == 0) return bitmap;

    size_t *ids = (size_t *)gv_alloc(total * sizeof(size_t));
    if (!ids) { gv_id_bitmap_free(bitmap); return NULL; }

    int count = payload_index_query(pi, &q, ids, total);
    if (count > 0) {
        for (int i = 0; i < count; ++i) {
            gv_id_bitmap_add(bitmap, (uint64_t)ids[i]);
        }
    }

    gv_free(ids);
    return bitmap;
}
