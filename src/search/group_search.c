/**
 * @file group_search.c
 * @brief Search result grouping by metadata field.
 *
 * Oversamples candidates (id + distance only), buckets them into groups
 * keyed by a caller-specified metadata field, and returns the top groups
 * with the top hits per group, both sorted by ascending distance.
 */

#include "search/group_search.h"
#include "core/heap.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "core/types.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <float.h>

typedef struct {
    size_t index;
    float  distance;
} GroupHitEntry;

typedef struct {
    const char    *key;
    GroupHitEntry *hits;
    size_t         hit_count;
    float          best_distance;
    size_t         order;
} GroupBucket;

typedef struct {
    GroupBucket *buckets;
    size_t       bucket_count;
    size_t      *slots;
    size_t       mask;
} GroupMap;

/** @brief Oversampled candidates plus an owned copy of each one's @p key value; returns the count or -1. */
static int group_fetch(const GV_Database *db, const float *query, size_t fetch, GV_DistanceType metric,
                       const char *key, GV_SearchResult *cand, char **values) {
    if (db->soa_storage != NULL) {
        int n = db_search_ids(db, query, fetch, cand, metric);
        if (n <= 0) return n;
        size_t *ids = (size_t *)gv_alloc((size_t)n * sizeof(size_t));
        if (!ids) return -1;
        for (int i = 0; i < n; i++) ids[i] = cand[i].id;
        int rc = db_metadata_values_copy(db, ids, (size_t)n, key, values);
        gv_free(ids);
        return rc == 0 ? n : -1;
    }
    int n = db_search(db, query, fetch, cand, metric);
    for (int i = 0; i < n; i++) {
        values[i] = NULL;
        for (const GV_Metadata *m = cand[i].vector ? cand[i].vector->metadata : NULL; m; m = m->next) {
            if (m->key && m->value && strcmp(m->key, key) == 0) {
                values[i] = gv_dup_cstr(m->value);
                break;
            }
        }
    }
    if (n > 0) gv_search_results_free(cand, (size_t)n);
    return n;
}

/** Find the bucket index for @p key via a hashed slot table, creating it on first sight. */
static size_t group_map_get_or_create(GroupMap *map, const char *key) {
    size_t i = (size_t)gv_mix64(gv_fnv1a(key, strlen(key))) & map->mask;
    while (map->slots[i] != 0) {
        size_t pos = map->slots[i] - 1;
        if (strcmp(map->buckets[pos].key, key) == 0) return pos;
        i = (i + 1) & map->mask;
    }
    size_t pos = map->bucket_count++;
    GroupBucket *b = &map->buckets[pos];
    b->key = key;
    b->best_distance = FLT_MAX;
    b->order = pos;
    map->slots[i] = pos + 1;
    return pos;
}

/** Order hits by distance ascending, then by vector index. */
static int compare_hits_by_distance(const void *a, const void *b) {
    const GroupHitEntry *ha = (const GroupHitEntry *)a;
    const GroupHitEntry *hb = (const GroupHitEntry *)b;
    if (ha->distance < hb->distance) return -1;
    if (ha->distance > hb->distance) return  1;
    return (ha->index > hb->index) - (ha->index < hb->index);
}

/** Order buckets by best distance ascending, then by first appearance. */
static int compare_buckets_by_best_distance(const void *a, const void *b) {
    const GroupBucket *ba = (const GroupBucket *)a;
    const GroupBucket *bb = (const GroupBucket *)b;
    if (ba->best_distance < bb->best_distance) return -1;
    if (ba->best_distance > bb->best_distance) return  1;
    return (ba->order > bb->order) - (ba->order < bb->order);
}

/** Copy the top groups and their top hits from @p map into @p result; returns 0 or -1. */
static int group_emit(GroupMap *map, size_t group_limit, size_t hits_per_group,
                      GV_GroupedResult *result) {
    size_t out_groups = gv_topk_select(map->buckets, map->bucket_count, sizeof(GroupBucket),
                                       group_limit, compare_buckets_by_best_distance);
    result->groups = (GV_SearchGroup *)gv_calloc(out_groups, sizeof(GV_SearchGroup));
    if (!result->groups) return -1;
    result->group_count = out_groups;

    for (size_t g = 0; g < out_groups; g++) {
        GroupBucket *b = &map->buckets[g];
        size_t n_hits = gv_topk_select(b->hits, b->hit_count, sizeof(GroupHitEntry),
                                       hits_per_group, compare_hits_by_distance);
        result->groups[g].group_value = gv_dup_cstr(b->key);
        result->groups[g].hits = (GV_GroupHit *)gv_alloc(n_hits * sizeof(GV_GroupHit));
        if (!result->groups[g].group_value || !result->groups[g].hits) {
            group_search_free_result(result);
            return -1;
        }
        result->groups[g].hit_count = n_hits;
        for (size_t h = 0; h < n_hits; h++) {
            result->groups[g].hits[h].index    = b->hits[h].index;
            result->groups[g].hits[h].distance = b->hits[h].distance;
        }
    }
    return 0;
}

void group_search_config_init(GV_GroupSearchConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->group_by      = NULL;
    config->group_limit   = 10;
    config->hits_per_group = 3;
    config->distance_type = 0;
    config->oversample    = 0;
}

int group_search(const GV_Database *db, const float *query, size_t dimension,
                     const GV_GroupSearchConfig *config, GV_GroupedResult *result) {
    if (!db || !query || !config || !result || !config->group_by) {
        return -1;
    }
    if (dimension == 0) {
        return -1;
    }

    memset(result, 0, sizeof(*result));

    size_t group_limit    = config->group_limit   > 0 ? config->group_limit   : 10;
    size_t hits_per_group = config->hits_per_group > 0 ? config->hits_per_group : 3;
    size_t oversample     = config->oversample;
    if (oversample == 0) {
        oversample = group_limit * hits_per_group * 4;
    }
    if (oversample == 0) {
        oversample = 40;
    }

    GV_SearchResult *candidates =
        (GV_SearchResult *)gv_calloc(oversample, sizeof(GV_SearchResult));
    char **values = (char **)gv_calloc(oversample, sizeof(char *));
    if (!candidates || !values) {
        gv_free(candidates);
        gv_free(values);
        return -1;
    }

    int found = group_fetch(db, query, oversample, (GV_DistanceType)config->distance_type,
                            config->group_by, candidates, values);
    if (found < 0) {
        for (size_t i = 0; i < oversample; i++) gv_free(values[i]);
        gv_free(values);
        gv_free(candidates);
        return -1;
    }

    size_t n = (size_t)found;
    result->total_hits = n;

    size_t cap = 16;
    while (cap < n * 2) cap <<= 1;
    GroupMap map = { .bucket_count = 0, .mask = cap - 1 };
    map.buckets = (GroupBucket *)gv_calloc(n ? n : 1, sizeof(GroupBucket));
    map.slots = (size_t *)gv_calloc(cap, sizeof(size_t));
    size_t *bucket_of = (size_t *)gv_alloc((n ? n : 1) * sizeof(size_t));
    GroupHitEntry *hits = (GroupHitEntry *)gv_alloc((n ? n : 1) * sizeof(GroupHitEntry));
    int rc = -1;
    if (!map.buckets || !map.slots || !bucket_of || !hits) goto out;

    for (size_t i = 0; i < n; i++) {
        const char *val = values[i];
        bucket_of[i] = SIZE_MAX;
        if (!val) continue;
        size_t pos = group_map_get_or_create(&map, val);
        bucket_of[i] = pos;
        GroupBucket *b = &map.buckets[pos];
        b->hit_count++;
        if (candidates[i].distance < b->best_distance) b->best_distance = candidates[i].distance;
    }

    size_t offset = 0;
    for (size_t g = 0; g < map.bucket_count; g++) {
        map.buckets[g].hits = hits + offset;
        offset += map.buckets[g].hit_count;
        map.buckets[g].hit_count = 0;
    }
    for (size_t i = 0; i < n; i++) {
        if (bucket_of[i] == SIZE_MAX) continue;
        GroupBucket *b = &map.buckets[bucket_of[i]];
        b->hits[b->hit_count].index = candidates[i].id;
        b->hits[b->hit_count].distance = candidates[i].distance;
        b->hit_count++;
    }

    rc = map.bucket_count > 0 ? group_emit(&map, group_limit, hits_per_group, result) : 0;

out:
    gv_free(hits);
    gv_free(bucket_of);
    gv_free(map.slots);
    gv_free(map.buckets);
    for (size_t i = 0; i < n; i++) gv_free(values[i]);
    gv_free(values);
    gv_free(candidates);
    return rc;
}

void group_search_free_result(GV_GroupedResult *result) {
    if (!result) return;
    if (result->groups) {
        for (size_t i = 0; i < result->group_count; i++) {
            gv_free(result->groups[i].group_value);
            gv_free(result->groups[i].hits);
        }
        gv_free(result->groups);
    }
    memset(result, 0, sizeof(*result));
}
