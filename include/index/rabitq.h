#ifndef GIGAVECTOR_RABITQ_H
#define GIGAVECTOR_RABITQ_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "core/id_bitmap.h"
#include "core/types.h"
#include "search/distance.h"
#include "storage/soa_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

/** IVF-RaBitQ index: k-means coarse lists plus 1-bit RaBitQ residual codes, with exact rerank. */
typedef struct {
    uint64_t seed;          /**< RNG seed for the random rotation (default: 42). */
    size_t   rerank_factor; /**< Rerank at most rerank_factor * k candidates; 0 = as many as the error bound asks for. */
    size_t   nlist;         /**< Coarse lists; 0 = sqrt(n), retrained as the index grows. */
    size_t   nprobe;        /**< Lists probed per query; 0 = max(8, nlist / 8). */
} GV_RaBitQConfig;

void  *rabitq_create(size_t dimension, const GV_RaBitQConfig *config,
                     GV_SoAStorage *soa_storage);

int    rabitq_insert(void *index, GV_Vector *vector);

int    rabitq_search(void *index, const GV_Vector *query, size_t k,
                     GV_SearchResult *results, GV_DistanceType distance_type,
                     const char *filter_key, const char *filter_value);

int    rabitq_range_search(void *index, const GV_Vector *query, float radius,
                           GV_SearchResult *results, size_t max_results,
                           GV_DistanceType distance_type,
                           const char *filter_key, const char *filter_value);

/** @brief rabitq_search over the ids of @p allow (NULL = every row). */
int    rabitq_search_allowed(void *index, const GV_Vector *query, size_t k, GV_SearchResult *results,
                             GV_DistanceType distance_type, const GV_IdBitmap *allow);

/** @brief rabitq_range_search over the ids of @p allow (NULL = every row). */
int    rabitq_range_search_allowed(void *index, const GV_Vector *query, float radius, GV_SearchResult *results,
                                   size_t max_results, GV_DistanceType distance_type, const GV_IdBitmap *allow);

int    rabitq_delete(void *index, size_t vector_index);
int    rabitq_update(void *index, size_t vector_index,
                     const float *new_data, size_t dimension);

int    rabitq_save(const void *index, FILE *out, uint32_t version);
/** @brief Load an index saved by rabitq_save (current or legacy format) into @p storage, or into a self-owned storage when NULL. */
int    rabitq_load(void **index_ptr, FILE *in, size_t dimension,
                   uint32_t version, GV_SoAStorage *storage);

size_t rabitq_count(const void *index);
void   rabitq_destroy(void *index);

/** @brief SoA storage holding this index's rows. */
GV_SoAStorage *rabitq_get_storage(const void *index);

/** @brief Copy the effective index configuration into @p out; 0 on success. */
int rabitq_get_config(const void *index, GV_RaBitQConfig *out);

/** @brief Encode every row already in the index's storage into this empty index. */
int rabitq_index_storage_rows(void *index);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_RABITQ_H */
