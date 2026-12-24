#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "core/utils.h"

#include "storage/memory_consolidation.h"
#include "storage/memory_layer.h"
#include "storage/database.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "storage/db_internal.h"

static void l2_normalize(float *vector, size_t dimension) {
    double sum = 0.0;
    for (size_t i = 0; i < dimension; i++) {
        sum += (double)vector[i] * (double)vector[i];
    }
    if (sum <= 0.0) {
        return;
    }
    float norm = (float)sqrt(sum);
    for (size_t i = 0; i < dimension; i++) {
        vector[i] /= norm;
    }
}

static char *merge_provenance_source(const char *source_a, const char *source_b) {
    const char *a = source_a ? source_a : "";
    const char *b = source_b ? source_b : "";
    int a_swap = strncmp(a, "swap:", 5) == 0;
    int b_swap = strncmp(b, "swap:", 5) == 0;

    if (a_swap && b_swap) {
        size_t len = strlen(a) + strlen(b) + 2;
        char *combined = (char *)gv_alloc(len);
        if (combined == NULL) {
            return NULL;
        }
        snprintf(combined, len, "%s;%s", a, b);
        return combined;
    }
    return gv_dup_cstr(a_swap ? a : b_swap ? b : *a ? a : *b ? b : "merged");
}

static void copy_parent_links(GV_MemoryLayer *layer,
                              const char *new_id,
                              const GV_MemoryMetadata *meta,
                              const char *skip_id) {
    for (size_t i = 0; meta != NULL && i < meta->link_count; i++) {
        const char *target = meta->links[i].target_memory_id;
        if (target == NULL || strcmp(target, skip_id) == 0) {
            continue;
        }
        memory_link_create(layer, new_id, target, meta->links[i].link_type,
                           meta->links[i].strength, meta->links[i].reason);
    }
}

int memory_find_similar(GV_MemoryLayer *layer, double threshold,
                           GV_MemoryPair *pairs, size_t max_pairs,
                           size_t *actual_count) {
    if (layer == NULL || pairs == NULL || actual_count == NULL) {
        return -1;
    }
    
    *actual_count = 0;
    
    size_t row_count = db_slot_count_shared(layer->db);
    if (row_count < 2) {
        return 0;
    }
    
    size_t dimension = layer->db->dimension;
    float *vec_data = (float *)gv_alloc(dimension * sizeof(float));
    GV_SearchResult *search_results = (GV_SearchResult *)gv_alloc(100 * sizeof(GV_SearchResult));
    if (vec_data == NULL || search_results == NULL) {
        gv_free(vec_data);
        gv_free(search_results);
        return -1;
    }
    
    size_t pair_idx = 0;
    
    for (size_t i = 0; i < row_count && pair_idx < max_pairs; i++) {
        GV_Metadata *metadata = NULL;
        int copied = db_get_vector_copy(layer->db, i, vec_data, dimension, &metadata) == 0;
        const char *mem_id_1 = copied ? metadata_find(metadata, "memory_id") : NULL;
        int count = mem_id_1 == NULL ? -1 : db_search(layer->db, vec_data, 10, search_results, GV_DISTANCE_COSINE);
        if (count < 0) {
            metadata_free(metadata);
            continue;
        }
        
        for (int j = 0; j < count && pair_idx < max_pairs; j++) {
            if (search_results[j].vector == NULL) {
                continue;
            }
            
            const char *mem_id_2 = vector_get_metadata(search_results[j].vector, "memory_id");
            if (mem_id_2 == NULL || strcmp(mem_id_1, mem_id_2) == 0) {
                continue;
            }
            
            float similarity = 1.0f - search_results[j].distance;
            
            if (similarity >= (float)threshold) {
                int duplicate = 0;
                for (size_t k = 0; k < pair_idx; k++) {
                    if ((strcmp(pairs[k].memory_id_1, mem_id_1) == 0 &&
                         strcmp(pairs[k].memory_id_2, mem_id_2) == 0) ||
                        (strcmp(pairs[k].memory_id_1, mem_id_2) == 0 &&
                         strcmp(pairs[k].memory_id_2, mem_id_1) == 0)) {
                        duplicate = 1;
                        break;
                    }
                }
                
                if (!duplicate) {
                    pairs[pair_idx].memory_id_1 = gv_dup_cstr(mem_id_1);
                    pairs[pair_idx].memory_id_2 = gv_dup_cstr(mem_id_2);
                    pairs[pair_idx].similarity = similarity;
                    pair_idx++;
                }
            }
        }

        gv_search_results_free(search_results, (size_t)count);
        metadata_free(metadata);
    }

    gv_free(vec_data);
    gv_free(search_results);
    *actual_count = pair_idx;
    return 0;
}

char *memory_consolidate_pair(GV_MemoryLayer *layer,
                                  const char *memory_id_1,
                                  const char *memory_id_2,
                                  GV_ConsolidationStrategy strategy) {
    if (layer == NULL || memory_id_1 == NULL || memory_id_2 == NULL) {
        return NULL;
    }
    
    switch (strategy) {
        case GV_CONSOLIDATION_MERGE:
            return memory_merge(layer, memory_id_1, memory_id_2);
        case GV_CONSOLIDATION_UPDATE:
            return memory_update_from_new(layer, memory_id_1, memory_id_2) == 0 ?
                gv_dup_cstr(memory_id_1) : NULL;
        case GV_CONSOLIDATION_LINK:
            return memory_link(layer, memory_id_1, memory_id_2) == 0 ?
                gv_dup_cstr(memory_id_1) : NULL;
        case GV_CONSOLIDATION_ARCHIVE:
            return memory_archive(layer, memory_id_2) == 0 ?
                gv_dup_cstr(memory_id_1) : NULL;
        default:
            return NULL;
    }
}

char *memory_merge(GV_MemoryLayer *layer, const char *memory_id_1,
                      const char *memory_id_2) {
    if (layer == NULL || memory_id_1 == NULL || memory_id_2 == NULL) {
        return NULL;
    }
    
    GV_MemoryResult mem1, mem2;
    if (memory_get(layer, memory_id_1, &mem1) != 0) {
        return NULL;
    }
    if (memory_get(layer, memory_id_2, &mem2) != 0) {
        memory_result_free(&mem1);
        return NULL;
    }
    
    char *new_id = NULL;
    size_t dimension = layer->db->dimension;
    const char *text1 = mem1.content ? mem1.content : "", *text2 = mem2.content ? mem2.content : "";
    size_t cap = strlen(text1) + strlen(text2) + 3;
    char *content = (char *)gv_alloc(cap);
    float *embedding = (float *)gv_alloc(dimension * sizeof(float));
    float *other = (float *)gv_alloc(dimension * sizeof(float));
    if (content != NULL && embedding != NULL && other != NULL &&
        memory_get_embedding(layer, memory_id_1, embedding, dimension) == 0 &&
        memory_get_embedding(layer, memory_id_2, other, dimension) == 0) {
        snprintf(content, cap, "%s%s%s", text1, mem1.content && mem2.content ? ". " : "", text2);
        for (size_t i = 0; i < dimension; i++) {
            embedding[i] = 0.5f * (embedding[i] + other[i]);
        }
        l2_normalize(embedding, dimension);

        GV_MemoryMetadata meta;
        memset(&meta, 0, sizeof(meta));
        meta.memory_type = mem1.metadata ? mem1.metadata->memory_type : GV_MEMORY_TYPE_FACT;
        meta.importance_score = mem1.metadata && mem2.metadata ?
            (mem1.metadata->importance_score + mem2.metadata->importance_score) / 2.0 : 0.5;
        meta.timestamp = time(NULL);
        meta.consolidated = 1;
        meta.source = merge_provenance_source(mem1.metadata ? mem1.metadata->source : NULL,
                                              mem2.metadata ? mem2.metadata->source : NULL);
        new_id = memory_add(layer, content, embedding, &meta, NULL);
        gv_free(meta.source);
    }
    gv_free(content);
    gv_free(embedding);
    gv_free(other);

    if (new_id != NULL) {
        copy_parent_links(layer, new_id, mem1.metadata, memory_id_2);
        copy_parent_links(layer, new_id, mem2.metadata, memory_id_1);
        memory_delete(layer, memory_id_1);
        memory_delete(layer, memory_id_2);
    }

    memory_result_free(&mem1);
    memory_result_free(&mem2);
    return new_id;
}

/** @brief Move the links only @p from has behind those of @p into and drop links to @p id_1 or @p id_2; 0 or -1. */
static int unite_links(GV_MemoryMetadata *into, GV_MemoryMetadata *from, const char *id_1, const char *id_2) {
    size_t own = into->link_count, total = own + from->link_count, n = 0;
    if (total == 0) return 0;
    GV_MemoryLink *links = (GV_MemoryLink *)gv_calloc(total, sizeof(GV_MemoryLink));
    if (links == NULL) return -1;
    for (size_t i = 0; i < total; i++) {
        GV_MemoryLink *link = i < own ? &into->links[i] : &from->links[i - own];
        const char *target = link->target_memory_id;
        int keep = target != NULL && strcmp(target, id_1) != 0 && strcmp(target, id_2) != 0;
        for (size_t j = 0; keep && j < n; j++) {
            keep = links[j].link_type != link->link_type || strcmp(links[j].target_memory_id, target) != 0;
        }
        if (!keep) continue;
        links[n++] = *link;
        memset(link, 0, sizeof(*link));
    }
    for (size_t i = 0; i < own; i++) memory_link_free(&into->links[i]);
    gv_free(into->links);
    into->links = links;
    into->link_count = n;
    return 0;
}

int memory_update_from_new(GV_MemoryLayer *layer,
                               const char *existing_memory_id,
                               const char *new_memory_id) {
    if (layer == NULL || existing_memory_id == NULL || new_memory_id == NULL) {
        return -1;
    }
    
    GV_MemoryResult existing, new_mem;
    pthread_mutex_lock(&layer->mutex);
    if (memory_get(layer, existing_memory_id, &existing) != 0) {
        pthread_mutex_unlock(&layer->mutex);
        return -1;
    }
    if (memory_get(layer, new_memory_id, &new_mem) != 0) {
        pthread_mutex_unlock(&layer->mutex);
        memory_result_free(&existing);
        return -1;
    }
    
    int rc = -1;
    size_t dimension = layer->db->dimension;
    float *embedding = (float *)gv_alloc(dimension * sizeof(float));
    if (embedding != NULL && existing.metadata != NULL && new_mem.metadata != NULL && new_mem.content != NULL &&
        memory_get_embedding(layer, new_memory_id, embedding, dimension) == 0 &&
        unite_links(new_mem.metadata, existing.metadata, existing_memory_id, new_memory_id) == 0) {
        new_mem.metadata->timestamp = time(NULL);
        gv_free(new_mem.metadata->memory_id);
        new_mem.metadata->memory_id = NULL;
        rc = memory_update_content(layer, existing_memory_id, new_mem.content, embedding, new_mem.metadata);
    }
    pthread_mutex_unlock(&layer->mutex);
    gv_free(embedding);
    if (rc == 0) {
        memory_delete(layer, new_memory_id);
    }
    
    memory_result_free(&existing);
    memory_result_free(&new_mem);
    
    return rc;
}

int memory_link(GV_MemoryLayer *layer, const char *memory_id_1,
                    const char *memory_id_2) {
    if (layer == NULL || memory_id_1 == NULL || memory_id_2 == NULL) {
        return -1;
    }

    return memory_link_create(layer, memory_id_1, memory_id_2, GV_LINK_SIMILAR,
                              0.9f, "consolidated related");
}

int memory_archive(GV_MemoryLayer *layer, const char *memory_id) {
    if (layer == NULL || memory_id == NULL) {
        return -1;
    }
    
    GV_MemoryResult mem;
    if (memory_get(layer, memory_id, &mem) != 0) {
        return -1;
    }
    
    int rc = mem.metadata != NULL ? 0 : -1;
    memory_result_free(&mem);
    return rc;
}

void memory_pair_free(GV_MemoryPair *pair) {
    if (pair == NULL) {
        return;
    }
    
    gv_free(pair->memory_id_1);
    gv_free(pair->memory_id_2);
    memset(pair, 0, sizeof(GV_MemoryPair));
}

void memory_pairs_free(GV_MemoryPair *pairs, size_t count) {
    if (pairs == NULL) {
        return;
    }
    
    for (size_t i = 0; i < count; i++) {
        memory_pair_free(&pairs[i]);
    }
}

