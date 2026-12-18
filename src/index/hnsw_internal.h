#ifndef GIGAVECTOR_GV_HNSW_INTERNAL_H
#define GIGAVECTOR_GV_HNSW_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#include "index/hnsw.h"
#include "core/id_bitmap.h"
#include "search/distance.h"
#include "specialized/binary_quant.h"
#include "storage/soa_storage.h"

typedef struct {
    size_t vector_index;
    const float *vec;
    GV_BinaryVector *binary_vector;
    size_t level;
    int deleted;
    uint8_t link_state;
} GV_HNSWNode;

enum {
    GV_HNSW_LINKED = 0,
    GV_HNSW_PENDING = 1,
    GV_HNSW_LINKING = 2,
    GV_HNSW_LINK_FAILED = 3
};

#define GV_HNSW_LOCK_STRIPES 4096u

/** A link stripe mutex alone on its cache line, so neighbouring stripes never bounce together. */
typedef union {
    pthread_mutex_t mu;
    char pad[64 * ((sizeof(pthread_mutex_t) + 63) / 64)];
} GV_HNSWStripe;

typedef struct {
    float d;
    size_t id;
} GV_HNSWPair;

typedef struct {
    uint16_t *visited;
    size_t vcap;
    uint16_t epoch;
    GV_HNSWPair *cand;
    size_t cand_cap;
    GV_HNSWPair *res;
    size_t res_cap;
    GV_HNSWPair *aux;
    size_t aux_cap;
    float *sqq;
    size_t sqq_cap;
} GV_HNSWScratch;

typedef struct {
    size_t dimension;
    size_t M;
    size_t efConstruction;
    size_t efSearch;
    size_t maxLevel;
    int use_binary_quant;
    size_t quant_rerank;
    int use_acorn;
    size_t acorn_hops;
    GV_DistanceType distance_type;
    uint32_t rand_seed;
    size_t entry_point;
    size_t count;
    size_t nodes_capacity;
    GV_HNSWNode *nodes;

    int32_t *neighbors;
    size_t *offsets;
    size_t neighbors_size;
    size_t neighbors_capacity;
    size_t *cum_nb_per_level;
    size_t max_level_alloc;

    GV_SoAStorage *soa_storage;
    int soa_storage_owned;

    size_t *node_of_vec;
    size_t node_of_vec_cap;

    GV_HNSWStripe *link_mu;
    pthread_mutex_t ep_mu;
    size_t n_unlinked;
    size_t n_link_failed;
    size_t link_floor;
    GV_L2sqKernel l2sq;
    int sq_mode;           /**< Config sq8 value: 0 auto, 1 on, -1 off. */
    int sq_ready;          /**< 1 once every node has a code; read with acquire. */
    uint8_t *sq;           /**< nodes_capacity x dimension 8-bit codes, indexed by node id. */
    float *sq_lo;          /**< Per-dimension code origin. */
    float *sq_inv;         /**< Per-dimension codes per unit (0 for a constant dimension). */
    float *sq_w;           /**< Per-dimension squared code step. */
    GV_SQ8Kernel sq_kernel;
} GV_HNSWIndex;

static inline int32_t *gv_hnsw_nb_begin(const GV_HNSWIndex *index, size_t node_idx, size_t level) {
    return index->neighbors + index->offsets[node_idx] + index->cum_nb_per_level[level];
}

/** @brief Atomically read a neighbour slot. */
static inline int32_t gv_hnsw_nb_load(const int32_t *slot) {
    return __atomic_load_n(slot, __ATOMIC_RELAXED);
}

/** @brief Atomically write a neighbour slot. */
static inline void gv_hnsw_nb_store(int32_t *slot, int32_t v) {
    __atomic_store_n(slot, v, __ATOMIC_RELAXED);
}

static inline size_t gv_hnsw_ep_load(const GV_HNSWIndex *index) {
    return __atomic_load_n(&index->entry_point, __ATOMIC_ACQUIRE);
}

static inline void gv_hnsw_ep_store(GV_HNSWIndex *index, size_t ep) {
    __atomic_store_n(&index->entry_point, ep, __ATOMIC_RELEASE);
}

static inline size_t gv_hnsw_max_nb(const GV_HNSWIndex *index, size_t level) {
    return (level == 0) ? 2 * index->M : index->M;
}

/** What gv_hnsw_knn_internal writes per result besides id and distance. */
enum {
    GV_HNSW_OUT_IDS = 0,
    GV_HNSW_OUT_VECTOR = 1,
    GV_HNSW_OUT_VECTOR_META = 2
};

/**
 * @brief k-NN over the graph returning only live, allowed, metadata-matching nodes.
 * @param ef candidate list size (0 = index efSearch)
 * @param out_mode GV_HNSW_OUT_IDS leaves result vectors NULL; the others attach a copy.
 * @return number of results written, or -1 on error.
 */
int gv_hnsw_knn_internal(GV_HNSWIndex *index, const float *query, size_t k, size_t ef,
                         GV_DistanceType distance_type, const GV_IdBitmap *allowed,
                         const char *filter_key, const char *filter_value,
                         int out_mode, GV_SearchResult *results);

#endif
