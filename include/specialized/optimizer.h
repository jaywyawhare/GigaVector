#ifndef GIGAVECTOR_GV_OPTIMIZER_H
#define GIGAVECTOR_GV_OPTIMIZER_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_PLAN_EXACT_SCAN = 0,
    GV_PLAN_INDEX_SEARCH = 1,
    GV_PLAN_OVERSAMPLE_FILTER = 2
} GV_PlanStrategy;

typedef struct {
    GV_PlanStrategy strategy;
    size_t ef_search;
    size_t nprobe;
    size_t rerank_top;
    double estimated_cost;
    double estimated_recall;
    int use_metadata_index;
    size_t oversample_k;
    char explanation[256];
} GV_QueryPlan;

typedef struct {
    size_t total_vectors;
    size_t dimension;
    int index_type;
    double deleted_ratio;
    double avg_vectors_per_filter_match;
    size_t last_search_latency_us;
} GV_CollectionStats;

typedef struct GV_QueryOptimizer GV_QueryOptimizer;

GV_QueryOptimizer *optimizer_create(void);
/**
 * @brief Destroy an instance and free associated resources.
 *
 */
void optimizer_destroy(GV_QueryOptimizer *opt);

/**
 * @brief Perform the operation.
 *
 * @param stats Output statistics structure.
 */
void optimizer_update_stats(GV_QueryOptimizer *opt, const GV_CollectionStats *stats);

int optimizer_plan(const GV_QueryOptimizer *opt, size_t k,
                      int has_filter, double filter_selectivity,
                      GV_QueryPlan *plan);

void optimizer_record_result(GV_QueryOptimizer *opt, const GV_QueryPlan *plan,
                                 uint64_t actual_latency_us, double actual_recall);

/**
 * @brief Perform the operation.
 *
 * @return Count value.
 */
size_t optimizer_recommend_ef_search(const GV_QueryOptimizer *opt, size_t k);
/**
 * @brief Perform the operation.
 *
 * @return Count value.
 */
size_t optimizer_recommend_nprobe(const GV_QueryOptimizer *opt, size_t k);

#ifdef __cplusplus
}
#endif
#endif
