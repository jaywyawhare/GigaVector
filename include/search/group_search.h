#ifndef GIGAVECTOR_GV_GROUP_SEARCH_H
#define GIGAVECTOR_GV_GROUP_SEARCH_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Database GV_Database;

typedef struct {
    size_t index;
    float distance;
} GV_GroupHit;

typedef struct {
    char *group_value;
    GV_GroupHit *hits;
    size_t hit_count;
} GV_SearchGroup;

typedef struct {
    GV_SearchGroup *groups;
    size_t group_count;
    size_t total_hits;
} GV_GroupedResult;

typedef struct {
    const char *group_by;
    size_t group_limit;
    size_t hits_per_group;
    int distance_type;
    size_t oversample;
} GV_GroupSearchConfig;

/**
 * @brief Initialize a configuration structure with default values.
 *
 * @param config Configuration to apply/output.
 */
void group_search_config_init(GV_GroupSearchConfig *config);

int group_search(const GV_Database *db, const float *query, size_t dimension,
                     const GV_GroupSearchConfig *config, GV_GroupedResult *result);

/** @brief Free the memory owned by a result of group_search. */
void group_search_free_result(GV_GroupedResult *result);

#ifdef __cplusplus
}
#endif
#endif
