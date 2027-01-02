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
#include "hnsw_sketch.h"

typedef struct {
    size_t vector_index;
    const float *vec;
    GV_BinaryVector *binary_vector;
    size_t level;
    int deleted;
    uint8_t link_state;
    uint8_t moved;         /**< 1 when the vector changed while pending, after a bulk job may have read it; GV_HNSW_LEFT_OUT when a job cannot link it. */
} GV_HNSWNode;

#define GV_HNSW_LEFT_OUT 2u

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
    uint64_t *pass;      /**< Bit per storage row a filtered query allows. */
    size_t pass_cap;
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
    size_t in_order;       /**< Leading nodes seen to hold the storage row of their own number. */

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
    float sq_step2;        /**< Squared code step shared by every dimension; 0 when steps differ. */
    float sq_noise;        /**< Squared distances below this are too short for codes to order. */
    GV_SQ8IntKernel sq_int; /**< Code-to-code kernel used when sq_step2 is set. */
    GV_HNSWSketch *tail;   /**< One-bit sketches of the unlinked tail; NULL while the tail is short. */
    int tail_busy;         /**< Set while a thread extends the sketches of @c tail. */
    int bulk;              /**< Set between gv_hnsw_bulk_begin and _end: codes and sketches are left for the end. */
    size_t bulk_from;      /**< Node count when the bulk began. */
    GV_PageFile *pf;       /**< Snapshot backing nb_region, sq_region and the vectors, or NULL. */
    GV_PfRegion nb_region; /**< Mapping neighbors points at, or empty. */
    GV_PfRegion sq_region; /**< Mapping sq points at, or empty. */
    size_t pf_sq_nodes;    /**< Nodes whose codes came from pf and are verified on first use. */
    uint64_t pf_sq_off;    /**< File offset of node 0's code in pf. */
    struct GV_HNSWCells *cells; /**< Clusters that batches scan, or NULL; read with acquire. */
    int cells_busy;        /**< Set while a thread builds the clusters. */
    struct GV_HNSWSeen *cells_seen; /**< Sample of the queries of batches, or NULL. */
    size_t cells_credit;   /**< Distances that batches have spent walking, until a cluster build has paid off. */
} GV_HNSWIndex;

/** @brief 8-bit code of @p node, its snapshot page verified. */
const uint8_t *gv_hnsw_node_code(const GV_HNSWIndex *ix, size_t node);

/** @brief Round @p q to a code of @p ix, which must have codes with one shared step. */
void gv_hnsw_query_code(const GV_HNSWIndex *ix, const float *q, uint8_t *code);

/** @brief Give the @p n pairs of @p p exact distances from @p q and sort them, nearest first. */
void gv_hnsw_rescore(const GV_HNSWIndex *ix, const float *q, GV_HNSWPair *p, size_t n);

/** @brief Reported distance for a distance from ::gv_hnsw_rescore. */
float gv_hnsw_reported(const GV_HNSWIndex *ix, float d);

/** @brief Note that @p node got a new vector; exclusive access. */
void gv_hnsw_cells_moved(GV_HNSWIndex *ix, size_t node);

/** @brief Free clusters that were replaced; exclusive access, so no search still reads them. */
void gv_hnsw_cells_trim(GV_HNSWIndex *ix);

/** @brief Free the clusters of @p ix; exclusive access. */
void gv_hnsw_cells_free(GV_HNSWIndex *ix);

/** @brief Make @p nb, holding @p slots links, the link array of @p ix and release the old one, mapped or not. */
void gv_hnsw_replace_neighbors(GV_HNSWIndex *ix, int32_t *nb, size_t slots);

/** @brief Re-select @p from's links at @p level out of its current ones and the @p n distinct nodes of @p cand; shared access. */
void gv_hnsw_offer_links(GV_HNSWIndex *ix, size_t from, size_t level, const size_t *cand, size_t n);

/** @brief Add from->to when present or more than @p keep slots are free; shared access. */
void gv_hnsw_fill_link(GV_HNSWIndex *ix, size_t from, size_t to, size_t level, size_t keep);

/** @brief Add from->to at @p level, in place of the last link when the list is full; shared access. */
void gv_hnsw_force_link(GV_HNSWIndex *ix, size_t from, size_t to, size_t level);

/** @brief Replace @p old (-1 for a free slot) in slot @p slot of @p from's level-0 list by @p to; 1 when it was still there. Shared access. */
int gv_hnsw_swap_link(GV_HNSWIndex *ix, size_t from, size_t slot, int32_t old, size_t to);

/** @brief Make live @p node the entry point if it is on a higher level than the current one; shared access. */
void gv_hnsw_raise_entry(GV_HNSWIndex *ix, size_t node);

/** @brief Mark pending @p node linked if it has links and its vector was not changed meanwhile; shared access. */
void gv_hnsw_publish(GV_HNSWIndex *ix, size_t node);

/** @brief Raise the link watermark past every linked node. */
void gv_hnsw_floor_settle(GV_HNSWIndex *ix);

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

/** @brief 1 once @p node is linked, with its links visible to this thread. */
static inline int gv_hnsw_linked(const GV_HNSWIndex *index, size_t node) {
    return __atomic_load_n(&index->nodes[node].link_state, __ATOMIC_ACQUIRE) == GV_HNSW_LINKED;
}

/** @brief Node holding storage row @p row, or SIZE_MAX. */
static inline size_t gv_hnsw_node_of(const GV_HNSWIndex *index, uint64_t row) {
    if (row >= index->node_of_vec_cap) return SIZE_MAX;
    size_t node = index->node_of_vec[row];
    return node < index->count && index->nodes[node].vector_index == row ? node : SIZE_MAX;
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

/** @brief Keep the results within @p radius of @p n ascending ones and free the rest; the number kept, or @p n when negative. */
int gv_hnsw_cut_radius(GV_SearchResult *results, int n, float radius);

#endif
