#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <time.h>
#include <stdio.h>
#include <pthread.h>
#include <stdint.h>
#include <math.h>
#include "core/utils.h"
#include "core/numfmt.h"

#include "storage/memory_layer.h"
#include "storage/memory_extraction.h"
#include "storage/memory_consolidation.h"
#include "search/importance.h"
#include "schema/metadata.h"
#include "storage/database.h"
#include "schema/vector.h"
#include "storage/soa_storage.h"
#include "multimodal/llm.h"
#include "features/context_graph.h"
#include "search/filter_ops.h"
#include "multimodal/metadata_index.h"

#include "storage/db_internal.h"

#define MEMORY_ID_PREFIX "mem_"
#define MEMORY_ID_BUFFER_SIZE 64

/** @brief Resolve a memory id to its live row; caller holds db->rwlock (read or write). */
static int memory_find_vector_index_locked(GV_Database *db, const char *memory_id,
                                           size_t *out_index) {
    GV_SoAStorage *rows = db_row_store(db);
    if (memory_id == NULL || out_index == NULL || rows == NULL) {
        return -1;
    }
    size_t count = rows->count;
    if (db->metadata_index != NULL) {
        size_t scratch[4];
        int n = metadata_index_query(db->metadata_index, "memory_id", memory_id, scratch, 4);
        for (int i = 0; i < n && i < 4; i++) {
            if (scratch[i] < count && soa_storage_is_deleted(rows, scratch[i]) == 0) {
                *out_index = scratch[i];
                return 0;
            }
        }
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (soa_storage_is_deleted(rows, i) != 0) continue;
        for (const GV_Metadata *m = soa_storage_get_metadata(rows, i); m; m = m->next) {
            if (m->key && m->value && strcmp(m->key, "memory_id") == 0 &&
                strcmp(m->value, memory_id) == 0) {
                *out_index = i;
                return 0;
            }
        }
    }
    return -1;
}

/** @brief GV_DbSlotResolver adapter over memory_find_vector_index_locked. */
static int memory_resolve_slot(GV_Database *db, void *ctx, size_t *slot) {
    return memory_find_vector_index_locked(db, (const char *)ctx, slot);
}

/** @brief View of the live row for @p memory_id; caller holds db->rwlock and copies before unlocking. */
static int memory_get_vector_locked(GV_Database *db, const char *memory_id, GV_Vector *out_vec) {
    size_t idx;
    if (memory_find_vector_index_locked(db, memory_id, &idx) != 0) {
        return -1;
    }
    return soa_storage_get_vector_view(db_row_store(db), idx, out_vec) == 0 ? 0 : -1;
}

static void memory_layer_free_extracted_entities(GV_GraphEntity *entities, size_t entity_count,
                                                 GV_GraphRelationship *relationships,
                                                 size_t relationship_count) {
    if (entities != NULL) {
        for (size_t i = 0; i < entity_count; i++) {
            graph_entity_free(&entities[i]);
        }
        gv_free(entities);
    }
    if (relationships != NULL) {
        for (size_t i = 0; i < relationship_count; i++) {
            graph_relationship_free(&relationships[i]);
        }
        gv_free(relationships);
    }
}

void memory_layer_free_context_entity_names(char **names, size_t count) {
    if (names == NULL) {
        return;
    }
    for (size_t i = 0; i < count; i++) {
        gv_free(names[i]);
    }
    gv_free(names);
}

int memory_layer_extract_context_entities(GV_MemoryLayer *layer, const char *text,
                                          char ***out_names, size_t *out_count) {
    if (layer == NULL || text == NULL || out_names == NULL || out_count == NULL) {
        return -1;
    }

    *out_names = NULL;
    *out_count = 0;

    if (!layer->config.enable_context_graph || layer->context_graph == NULL) {
        return 0;
    }

    GV_GraphEntity *entities = NULL;
    size_t entity_count = 0;
    GV_GraphRelationship *relationships = NULL;
    size_t relationship_count = 0;

    if (context_graph_extract((GV_ContextGraph *)layer->context_graph, text,
                              NULL, NULL, NULL,
                              &entities, &entity_count,
                              &relationships, &relationship_count) != 0) {
        return 0;
    }

    if (entity_count > 0) {
        context_graph_add_entities((GV_ContextGraph *)layer->context_graph,
                                   entities, entity_count);
    }
    if (relationship_count > 0) {
        context_graph_add_relationships((GV_ContextGraph *)layer->context_graph,
                                        relationships, relationship_count);
    }

    if (entity_count == 0) {
        memory_layer_free_extracted_entities(entities, entity_count,
                                             relationships, relationship_count);
        return 0;
    }

    char **names = (char **)gv_calloc(entity_count, sizeof(char *));
    if (names == NULL) {
        memory_layer_free_extracted_entities(entities, entity_count,
                                             relationships, relationship_count);
        return -1;
    }

    size_t name_count = 0;
    for (size_t i = 0; i < entity_count; i++) {
        if (entities[i].name != NULL && entities[i].name[0] != '\0') {
            names[name_count] = gv_dup_cstr(entities[i].name);
            if (names[name_count] == NULL) {
                memory_layer_free_context_entity_names(names, name_count);
                memory_layer_free_extracted_entities(entities, entity_count,
                                                     relationships, relationship_count);
                return -1;
            }
            name_count++;
        }
    }

    memory_layer_free_extracted_entities(entities, entity_count,
                                         relationships, relationship_count);

    if (name_count == 0) {
        gv_free(names);
        return 0;
    }

    *out_names = names;
    *out_count = name_count;
    return 0;
}

static GV_Metadata *memory_prepend_metadata(GV_Metadata *head, const char *key,
                                            const char *value) {
    GV_Metadata *m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
    if (m == NULL) {
        return head;
    }
    m->key = gv_dup_cstr(key);
    m->value = gv_dup_cstr(value);
    if (m->key == NULL || m->value == NULL) {
        gv_free(m->key);
        gv_free(m->value);
        gv_free(m);
        return head;
    }
    m->next = head;
    return m;
}

static int memory_metadata_list_to_arrays(GV_Metadata *list, const char ***out_keys,
                                          const char ***out_values, size_t *out_count) {
    size_t n = 0;
    for (GV_Metadata *m = list; m != NULL; m = m->next) {
        n++;
    }
    if (n == 0) {
        return -1;
    }
    const char **keys = (const char **)gv_alloc(n * sizeof(char *));
    const char **values = (const char **)gv_alloc(n * sizeof(char *));
    if (keys == NULL || values == NULL) {
        gv_free(keys);
        gv_free(values);
        return -1;
    }
    size_t i = 0;
    for (GV_Metadata *m = list; m != NULL; m = m->next) {
        keys[i] = m->key;
        values[i] = m->value;
        i++;
    }
    *out_keys = keys;
    *out_values = values;
    *out_count = n;
    return 0;
}

static int memory_vector_index_allowed(size_t vector_index,
                                       const GV_MemorySearchOptions *opts) {
    if (opts == NULL || opts->candidate_count == 0 ||
        opts->candidate_vector_indices == NULL) {
        return 1;
    }
    for (size_t i = 0; i < opts->candidate_count; i++) {
        if (opts->candidate_vector_indices[i] == vector_index) {
            return 1;
        }
    }
    return 0;
}

static char *generate_memory_id(uint64_t counter) {
    char *id = (char *)gv_alloc(MEMORY_ID_BUFFER_SIZE);
    if (id == NULL) {
        return NULL;
    }
    snprintf(id, MEMORY_ID_BUFFER_SIZE, "%s%lu", MEMORY_ID_PREFIX, (unsigned long)counter);
    return id;
}

static int serialize_related_ids(char **ids, size_t count, char **out) {
    if (count == 0) {
        *out = NULL;
        return 0;
    }
    
    size_t total_len = 0;
    for (size_t i = 0; i < count; i++) {
        total_len += strlen(ids[i]) + 1;
    }
    
    char *result = (char *)gv_alloc(total_len);
    if (result == NULL) {
        return -1;
    }
    
    size_t pos = 0;
    for (size_t i = 0; i < count; i++) {
        size_t len = strlen(ids[i]);
        memcpy(result + pos, ids[i], len);
        pos += len;
        if (i < count - 1) {
            result[pos++] = ',';
        }
    }
    result[pos] = '\0';
    *out = result;
    return 0;
}

static int deserialize_related_ids(const char *serialized, char ***out, size_t *count) {
    if (serialized == NULL || strlen(serialized) == 0) {
        *out = NULL;
        *count = 0;
        return 0;
    }
    
    size_t len = strlen(serialized);
    size_t id_count = 1;
    for (size_t i = 0; i < len; i++) {
        if (serialized[i] == ',') {
            id_count++;
        }
    }
    
    char **ids = (char **)gv_alloc(id_count * sizeof(char *));
    if (ids == NULL) {
        return -1;
    }
    
    const char *start = serialized;
    size_t idx = 0;
    for (size_t i = 0; i <= len; i++) {
        if (serialized[i] == ',' || serialized[i] == '\0') {
            size_t id_len = &serialized[i] - start;
            ids[idx] = (char *)gv_alloc(id_len + 1);
            if (ids[idx] == NULL) {
                for (size_t j = 0; j < idx; j++) {
                    gv_free(ids[j]);
                }
                gv_free(ids);
                return -1;
            }
            memcpy(ids[idx], start, id_len);
            ids[idx][id_len] = '\0';
            idx++;
            start = &serialized[i + 1];
        }
    }
    
    *out = ids;
    *count = id_count;
    return 0;
}

/**
 * @brief Serialize memory links to JSON string.
 * Format: [{"target":"id","type":0,"strength":0.8,"created":123456,"reason":"text"},...]
 */
static int serialize_links(const GV_MemoryLink *links, size_t count, char **out) {
    if (count == 0 || links == NULL) {
        *out = NULL;
        return 0;
    }

    /* Estimate buffer size: ~200 bytes per link should be sufficient */
    size_t buffer_size = count * 200 + 3;
    char *result = (char *)gv_alloc(buffer_size);
    if (result == NULL) {
        return -1;
    }

    size_t pos = 0;
    result[pos++] = '[';

    for (size_t i = 0; i < count; i++) {
        if (i > 0) {
            result[pos++] = ',';
        }

        int written = gv_snprintf_c(result + pos, buffer_size - pos,
            "{\"target\":\"%s\",\"type\":%d,\"strength\":%.4f,\"created\":%ld",
            links[i].target_memory_id ? links[i].target_memory_id : "",
            (int)links[i].link_type,
            links[i].strength,
            (long)links[i].created_at);

        if (written < 0 || (size_t)written >= buffer_size - pos) {
            gv_free(result);
            return -1;
        }
        pos += written;

        /* Add reason if present */
        if (links[i].reason != NULL) {
            written = snprintf(result + pos, buffer_size - pos,
                ",\"reason\":\"%s\"", links[i].reason);
            if (written < 0 || (size_t)written >= buffer_size - pos) {
                gv_free(result);
                return -1;
            }
            pos += written;
        }

        result[pos++] = '}';
    }

    result[pos++] = ']';
    result[pos] = '\0';

    *out = result;
    return 0;
}

/**
 * @brief Deserialize memory links from JSON string.
 */
static int deserialize_links(const char *serialized, GV_MemoryLink **out, size_t *count) {
    if (serialized == NULL || strlen(serialized) == 0 || serialized[0] != '[') {
        *out = NULL;
        *count = 0;
        return 0;
    }

    /* Count links by counting '{' characters */
    size_t link_count = 0;
    for (const char *p = serialized; *p; p++) {
        if (*p == '{') link_count++;
    }

    if (link_count == 0) {
        *out = NULL;
        *count = 0;
        return 0;
    }

    GV_MemoryLink *links = (GV_MemoryLink *)gv_calloc(link_count, sizeof(GV_MemoryLink));
    if (links == NULL) {
        return -1;
    }

    /* Simple JSON parsing - find each object and extract fields */
    const char *p = serialized + 1;  /* Skip '[' */
    size_t idx = 0;

    while (*p && idx < link_count) {
        /* Find start of object */
        while (*p && *p != '{') p++;
        if (*p != '{') break;
        p++;

        /* Parse fields within object */
        char target[MEMORY_ID_BUFFER_SIZE] = {0};
        int type = 0;
        float strength = 0.5f;
        long created = 0;
        char reason[256] = {0};

        while (*p && *p != '}') {
            /* Skip whitespace and commas */
            while (*p && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\t')) p++;
            if (*p == '}') break;

            /* Parse key */
            if (*p == '"') {
                p++;
                const char *key_start = p;
                while (*p && *p != '"') p++;
                size_t key_len = p - key_start;
                p++;  /* Skip closing quote */

                /* Skip colon */
                while (*p && *p == ':') p++;
                while (*p && *p == ' ') p++;

                /* Parse value */
                if (strncmp(key_start, "target", key_len) == 0 && key_len == 6) {
                    if (*p == '"') {
                        p++;
                        const char *val_start = p;
                        while (*p && *p != '"') p++;
                        size_t val_len = p - val_start;
                        if (val_len < sizeof(target)) {
                            memcpy(target, val_start, val_len);
                            target[val_len] = '\0';
                        }
                        p++;
                    }
                } else if (strncmp(key_start, "type", key_len) == 0 && key_len == 4) {
                    type = (int)strtol(p, (char **)&p, 10);
                } else if (strncmp(key_start, "strength", key_len) == 0 && key_len == 8) {
                    strength = gv_strtof_c(p, (char **)&p);
                } else if (strncmp(key_start, "created", key_len) == 0 && key_len == 7) {
                    created = strtol(p, (char **)&p, 10);
                } else if (strncmp(key_start, "reason", key_len) == 0 && key_len == 6) {
                    if (*p == '"') {
                        p++;
                        const char *val_start = p;
                        while (*p && *p != '"') p++;
                        size_t val_len = p - val_start;
                        if (val_len < sizeof(reason)) {
                            memcpy(reason, val_start, val_len);
                            reason[val_len] = '\0';
                        }
                        p++;
                    }
                } else {
                    /* Skip unknown field value */
                    if (*p == '"') {
                        p++;
                        while (*p && *p != '"') p++;
                        if (*p == '"') p++;
                    } else {
                        while (*p && *p != ',' && *p != '}') p++;
                    }
                }
            }
        }

        /* Store parsed link */
        links[idx].target_memory_id = strlen(target) > 0 ? gv_dup_cstr(target) : NULL;
        links[idx].link_type = (GV_MemoryLinkType)type;
        links[idx].strength = strength;
        links[idx].created_at = (time_t)created;
        links[idx].reason = strlen(reason) > 0 ? gv_dup_cstr(reason) : NULL;
        idx++;

        if (*p == '}') p++;
    }

    *out = links;
    *count = idx;
    return 0;
}

static GV_Metadata *create_memory_metadata(const GV_MemoryMetadata *meta) {
    if (meta == NULL) {
        return NULL;
    }
    
    GV_Metadata *head = NULL;
    GV_Metadata *tail = NULL;
    
    if (meta->memory_id) {
        GV_Metadata *m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("memory_id");
        m->value = gv_dup_cstr(meta->memory_id);
        m->next = NULL;
        head = tail = m;
    }
    
    char type_str[32];
    snprintf(type_str, sizeof(type_str), "%d", (int)meta->memory_type);
    GV_Metadata *m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
    if (m == NULL) goto error;
    m->key = gv_dup_cstr("memory_type");
    m->value = gv_dup_cstr(type_str);
    m->next = NULL;
    if (head == NULL) {
        head = tail = m;
    } else {
        tail->next = m;
        tail = m;
    }
    
    if (meta->source) {
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("source");
        m->value = gv_dup_cstr(meta->source);
        m->next = NULL;
        tail->next = m;
        tail = m;
    }
    
    char timestamp_str[64];
    snprintf(timestamp_str, sizeof(timestamp_str), "%ld", (long)meta->timestamp);
    m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
    if (m == NULL) goto error;
    m->key = gv_dup_cstr("timestamp");
    m->value = gv_dup_cstr(timestamp_str);
    m->next = NULL;
    tail->next = m;
    tail = m;
    
    char importance_str[32];
    gv_snprintf_c(importance_str, sizeof(importance_str), "%.6f", meta->importance_score);
    m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
    if (m == NULL) goto error;
    m->key = gv_dup_cstr("importance_score");
    m->value = gv_dup_cstr(importance_str);
    m->next = NULL;
    tail->next = m;
    tail = m;
    
    if (meta->extraction_metadata) {
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("extraction_metadata");
        m->value = gv_dup_cstr(meta->extraction_metadata);
        m->next = NULL;
        tail->next = m;
        tail = m;
    }
    
    char consolidated_str[8];
    snprintf(consolidated_str, sizeof(consolidated_str), "%d", meta->consolidated);
    m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
    if (m == NULL) goto error;
    m->key = gv_dup_cstr("consolidated");
    m->value = gv_dup_cstr(consolidated_str);
    m->next = NULL;
    tail->next = m;
    tail = m;
    
    if (meta->related_count > 0) {
        char *related_str = NULL;
        if (serialize_related_ids(meta->related_memory_ids, meta->related_count, &related_str) == 0 && related_str) {
            m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
            if (m == NULL) {
                gv_free(related_str);
                goto error;
            }
            m->key = gv_dup_cstr("related_memories");
            m->value = related_str;
            m->next = NULL;
            tail->next = m;
            tail = m;
        }
    }

    /* Serialize memory links (always persist key so removals clear stored links) */
    {
        char *links_str = NULL;
        if (meta->link_count > 0 && meta->links != NULL) {
            serialize_links(meta->links, meta->link_count, &links_str);
        }
        if (links_str == NULL) {
            links_str = gv_dup_cstr("[]");
        }
        if (links_str != NULL) {
            m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
            if (m == NULL) {
                gv_free(links_str);
                goto error;
            }
            m->key = gv_dup_cstr("memory_links");
            m->value = links_str;
            m->next = NULL;
            tail->next = m;
            tail = m;
        }
    }

    if (meta->valid_from > 0) {
        char valid_from_str[64];
        snprintf(valid_from_str, sizeof(valid_from_str), "%ld", (long)meta->valid_from);
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("valid_from");
        m->value = gv_dup_cstr(valid_from_str);
        m->next = NULL;
        tail->next = m;
        tail = m;
    }

    if (meta->valid_to > 0) {
        char valid_to_str[64];
        snprintf(valid_to_str, sizeof(valid_to_str), "%ld", (long)meta->valid_to);
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("valid_to");
        m->value = gv_dup_cstr(valid_to_str);
        m->next = NULL;
        tail->next = m;
        tail = m;
    }

    if (meta->access_count > 0) {
        char access_count_str[32];
        snprintf(access_count_str, sizeof(access_count_str), "%u", meta->access_count);
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("access_count");
        m->value = gv_dup_cstr(access_count_str);
        m->next = NULL;
        tail->next = m;
        tail = m;
    }

    if (meta->last_accessed > 0) {
        char last_accessed_str[64];
        snprintf(last_accessed_str, sizeof(last_accessed_str), "%ld", (long)meta->last_accessed);
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (m == NULL) goto error;
        m->key = gv_dup_cstr("last_accessed");
        m->value = gv_dup_cstr(last_accessed_str);
        m->next = NULL;
        tail->next = m;
        tail = m;
    }

    return head;
    
error:
    metadata_free(head);
    return NULL;
}

static int parse_memory_metadata(const GV_Metadata *meta_list, GV_MemoryMetadata *out) {
    if (meta_list == NULL || out == NULL) {
        return -1;
    }
    
    memset(out, 0, sizeof(GV_MemoryMetadata));
    
    const GV_Metadata *current = meta_list;
    while (current != NULL) {
        if (strcmp(current->key, "memory_id") == 0) {
            out->memory_id = gv_dup_cstr(current->value);
        } else if (strcmp(current->key, "memory_type") == 0) {
            out->memory_type = (GV_MemoryType)(int)strtol(current->value, NULL, 10);
        } else if (strcmp(current->key, "source") == 0) {
            out->source = gv_dup_cstr(current->value);
        } else if (strcmp(current->key, "timestamp") == 0) {
            out->timestamp = (time_t)strtol(current->value, NULL, 10);
        } else if (strcmp(current->key, "importance_score") == 0) {
            out->importance_score = gv_strtod_c(current->value, NULL);
        } else if (strcmp(current->key, "extraction_metadata") == 0) {
            out->extraction_metadata = gv_dup_cstr(current->value);
        } else if (strcmp(current->key, "consolidated") == 0) {
            out->consolidated = (int)strtol(current->value, NULL, 10);
        } else if (strcmp(current->key, "related_memories") == 0) {
            deserialize_related_ids(current->value, &out->related_memory_ids, &out->related_count);
        } else if (strcmp(current->key, "memory_links") == 0) {
            deserialize_links(current->value, &out->links, &out->link_count);
        } else if (strcmp(current->key, "valid_from") == 0) {
            out->valid_from = (time_t)strtol(current->value, NULL, 10);
        } else if (strcmp(current->key, "valid_to") == 0) {
            out->valid_to = (time_t)strtol(current->value, NULL, 10);
        } else if (strcmp(current->key, "access_count") == 0) {
            out->access_count = (uint32_t)strtoul(current->value, NULL, 10);
        } else if (strcmp(current->key, "last_accessed") == 0) {
            out->last_accessed = (time_t)strtol(current->value, NULL, 10);
        }
        current = current->next;
    }

    return 0;
}

GV_MemoryLayerConfig memory_layer_config_default(void) {
    GV_MemoryLayerConfig config;
    config.extraction_threshold = 0.5;
    config.consolidation_threshold = 0.85;
    config.default_strategy = GV_CONSOLIDATION_MERGE;
    config.enable_temporal_weighting = 1;
    config.enable_relationship_retrieval = 1;
    config.max_related_memories = 5;
    config.llm_config = NULL;
    config.use_llm_extraction = 1;  // LLM extraction enabled by default
    config.use_llm_consolidation = 0;  // Consolidation via similarity by default
    config.context_graph_config = NULL;
    config.enable_context_graph = 0;  // Context graph disabled by default
    return config;
}

GV_MemoryLayer *memory_layer_create(GV_Database *db, const GV_MemoryLayerConfig *config) {
    if (db == NULL) {
        return NULL;
    }
    
    GV_MemoryLayer *layer = (GV_MemoryLayer *)gv_alloc(sizeof(GV_MemoryLayer));
    if (layer == NULL) {
        return NULL;
    }
    
    layer->db = db;
    if (config != NULL) {
        layer->config = *config;
    } else {
        layer->config = memory_layer_config_default();
    }
    layer->next_memory_id = 1;
    layer->llm = NULL;
    layer->context_graph = NULL;
    
    // Create LLM instance if config provided
    if (layer->config.llm_config != NULL) {
        layer->llm = llm_create((GV_LLMConfig *)layer->config.llm_config);
    }
    
    // Create context graph if enabled
    if (layer->config.enable_context_graph) {
        GV_ContextGraphConfig default_graph_config;
        GV_ContextGraphConfig *graph_config;
        if (layer->config.context_graph_config != NULL) {
            graph_config = (GV_ContextGraphConfig *)layer->config.context_graph_config;
        } else {
            default_graph_config = context_graph_config_default();
            graph_config = &default_graph_config;
        }
        graph_config->llm = layer->llm;
        layer->context_graph = context_graph_create(graph_config);
    }
    
    if (pthread_mutex_init(&layer->mutex, NULL) != 0) {
        if (layer->llm) {
            llm_destroy((GV_LLM *)layer->llm);
        }
        if (layer->context_graph) {
            context_graph_destroy((GV_ContextGraph *)layer->context_graph);
        }
        gv_free(layer);
        return NULL;
    }
    
    return layer;
}

void memory_layer_destroy(GV_MemoryLayer *layer) {
    if (layer == NULL) {
        return;
    }
    
    if (layer->llm) {
        llm_destroy((GV_LLM *)layer->llm);
    }
    
    if (layer->context_graph) {
        context_graph_destroy((GV_ContextGraph *)layer->context_graph);
    }
    
    pthread_mutex_destroy(&layer->mutex);
    gv_free(layer);
}

char *memory_add(GV_MemoryLayer *layer, const char *content,
                     const float *embedding, GV_MemoryMetadata *metadata,
                     size_t *out_vector_index) {
    return memory_add_opts(layer, content, embedding, metadata, out_vector_index, 1);
}

char *memory_add_opts(GV_MemoryLayer *layer, const char *content,
                            const float *embedding, GV_MemoryMetadata *metadata,
                            size_t *out_vector_index, int ingest_context) {
    if (layer == NULL || content == NULL || embedding == NULL) {
        return NULL;
    }
    
    pthread_mutex_lock(&layer->mutex);
    
    char *memory_id = generate_memory_id(layer->next_memory_id++);
    if (memory_id == NULL) {
        pthread_mutex_unlock(&layer->mutex);
        return NULL;
    }
    
    GV_MemoryMetadata meta;
    if (metadata != NULL) {
        meta = *metadata;
    } else {
        memset(&meta, 0, sizeof(meta));
        meta.memory_type = GV_MEMORY_TYPE_FACT;
        meta.timestamp = time(NULL);
        meta.importance_score = 0.5;
        meta.consolidated = 0;
    }
    
    /* If we synthesize the memory_id here, it's a transient dup owned by us;
     * create_memory_metadata() re-duplicates it, so free ours afterwards. */
    char *transient_memory_id = NULL;
    if (meta.memory_id == NULL) {
        meta.memory_id = gv_dup_cstr(memory_id);
        transient_memory_id = meta.memory_id;
    }
    if (meta.timestamp == 0) {
        meta.timestamp = time(NULL);
    }

    GV_Metadata *meta_list = create_memory_metadata(&meta);
    gv_free(transient_memory_id);
    if (meta_list == NULL) {
        gv_free(memory_id);
        pthread_mutex_unlock(&layer->mutex);
        return NULL;
    }

    meta_list = memory_prepend_metadata(meta_list, "content", content);
    if (meta_list == NULL || meta_list->key == NULL) {
        metadata_free(meta_list);
        gv_free(memory_id);
        pthread_mutex_unlock(&layer->mutex);
        return NULL;
    }

    const char **keys = NULL;
    const char **values = NULL;
    size_t meta_count = 0;
    if (memory_metadata_list_to_arrays(meta_list, &keys, &values, &meta_count) != 0) {
        metadata_free(meta_list);
        gv_free(memory_id);
        pthread_mutex_unlock(&layer->mutex);
        return NULL;
    }

    size_t before_count = database_count(layer->db);
    int result = db_add_vector_with_rich_metadata(
        layer->db, embedding, layer->db->dimension,
        keys, values, meta_count);
    gv_free(keys);
    gv_free(values);
    
    if (result != 0) {
        metadata_free(meta_list);
        gv_free(memory_id);
        pthread_mutex_unlock(&layer->mutex);
        return NULL;
    }

    if (out_vector_index != NULL) {
        size_t after_count = database_count(layer->db);
        if (after_count > before_count) {
            *out_vector_index = after_count - 1;
        } else {
            *out_vector_index = before_count;
        }
    }

    metadata_free(meta_list);

    /* Optional context graph extraction on single-fact ingest */
    if (ingest_context && layer->config.enable_context_graph && layer->context_graph != NULL) {
        char **entity_names = NULL;
        size_t entity_name_count = 0;
        if (memory_layer_extract_context_entities(layer, content,
                                                  &entity_names,
                                                  &entity_name_count) == 0) {
            memory_layer_free_context_entity_names(entity_names, entity_name_count);
        }
    }

    pthread_mutex_unlock(&layer->mutex);
    return memory_id;
}

/**
 * @brief Free the owned result vectors returned by db_search.
 *
 * db_search fills each GV_SearchResult with a freshly heap-allocated vector
 * copy (via vector_create_from_data) that the caller must destroy. This does
 * NOT free the results array itself.
 */
static void memory_free_result_vectors(GV_SearchResult *results, int count) {
    if (results == NULL || count <= 0) {
        return;
    }
    for (int i = 0; i < count; i++) {
        if (results[i].vector != NULL) {
            vector_destroy((GV_Vector *)results[i].vector);
        }
    }
}

int memory_search(GV_MemoryLayer *layer, const float *query_embedding,
                      size_t k, GV_MemoryResult *results,
                      GV_DistanceType distance_type) {
    if (layer == NULL || query_embedding == NULL || results == NULL) {
        return -1;
    }

    /* Fetch more results than needed for reranking */
    size_t fetch_k = k * 3;
    if (fetch_k < 10) fetch_k = 10;
    if (fetch_k > 100) fetch_k = 100;

    GV_SearchResult *search_results = (GV_SearchResult *)gv_alloc(fetch_k * sizeof(GV_SearchResult));
    if (search_results == NULL) {
        return -1;
    }

    int count = db_search(layer->db, query_embedding, fetch_k, search_results, distance_type);
    if (count < 0) {
        gv_free(search_results);
        return -1;
    }
    int fetched = count; /* db_search populated `fetched` owned vectors to free later */

    /* Build importance contexts for reranking */
    GV_ImportanceContext *contexts = (GV_ImportanceContext *)gv_calloc(count, sizeof(GV_ImportanceContext));
    GV_ImportanceResult *importance_results = (GV_ImportanceResult *)gv_calloc(count, sizeof(GV_ImportanceResult));
    GV_MemoryResult *temp_results = (GV_MemoryResult *)gv_calloc(count, sizeof(GV_MemoryResult));

    if (contexts == NULL || importance_results == NULL || temp_results == NULL) {
        memory_free_result_vectors(search_results, fetched);
        gv_free(search_results);
        gv_free(contexts);
        gv_free(importance_results);
        gv_free(temp_results);
        return -1;
    }

    time_t current_time = time(NULL);

    for (int i = 0; i < count; i++) {
        temp_results[i].distance = search_results[i].distance;
        float similarity = 1.0f - (search_results[i].distance / 2.0f);
        if (similarity < 0.0f) similarity = 0.0f;
        temp_results[i].relevance_score = similarity;

        const GV_Vector *vec = search_results[i].vector;
        if (vec != NULL && vec->metadata != NULL) {
            const char *content = vector_get_metadata(vec, "content");
            const char *mem_id = vector_get_metadata(vec, "memory_id");
            const char *timestamp_str = vector_get_metadata(vec, "timestamp");

            if (content) {
                temp_results[i].content = gv_dup_cstr(content);
                contexts[i].content = temp_results[i].content;
                contexts[i].content_length = strlen(content);
            }
            if (mem_id) {
                temp_results[i].memory_id = gv_dup_cstr(mem_id);
            }

            /* Set up importance context */
            contexts[i].current_time = current_time;
            if (timestamp_str) {
                contexts[i].creation_time = (time_t)strtol(timestamp_str, NULL, 10);
            }
            contexts[i].semantic_similarity = similarity;

            GV_MemoryMetadata *meta = (GV_MemoryMetadata *)gv_alloc(sizeof(GV_MemoryMetadata));
            if (meta != NULL) {
                parse_memory_metadata(vec->metadata, meta);
                temp_results[i].metadata = meta;
            }
        }

        temp_results[i].related = NULL;
        temp_results[i].related_count = 0;
    }

    /* Calculate importance and rerank */
    size_t *indices = (size_t *)gv_alloc(count * sizeof(size_t));
    if (indices != NULL) {
        GV_ImportanceConfig config = importance_config_default();

        /* Apply temporal weighting if enabled */
        if (!layer->config.enable_temporal_weighting) {
            config.weights.temporal_weight = 0.0;
        }

        /* Rerank: 60% similarity, 40% importance */
        importance_rerank(&config, contexts, importance_results, indices, count, 0.6);

        /* Copy reranked results to output */
        size_t out_count = (size_t)count < k ? (size_t)count : k;
        for (size_t i = 0; i < out_count; i++) {
            size_t src_idx = indices[i];
            results[i] = temp_results[src_idx];

            /* Blend relevance score with importance */
            results[i].relevance_score = 0.6f * temp_results[src_idx].relevance_score +
                                         0.4f * (float)importance_results[src_idx].final_score;

            /* Clear the source so we don't double-gv_free */
            memset(&temp_results[src_idx], 0, sizeof(GV_MemoryResult));
        }

        /* Free unused results */
        for (int i = 0; i < count; i++) {
            if (temp_results[i].content != NULL || temp_results[i].memory_id != NULL) {
                memory_result_free(&temp_results[i]);
            }
        }

        count = (int)out_count;
        gv_free(indices);
    } else {
        /* Fallback: just copy first k results without reranking */
        size_t out_count = (size_t)count < k ? (size_t)count : k;
        for (size_t i = 0; i < out_count; i++) {
            results[i] = temp_results[i];
        }
        for (size_t i = out_count; i < (size_t)count; i++) {
            memory_result_free(&temp_results[i]);
        }
        count = (int)out_count;
    }

    /* db_search returns owned result vectors; free them (only borrowed above). */
    memory_free_result_vectors(search_results, fetched);
    gv_free(search_results);
    gv_free(contexts);
    gv_free(importance_results);
    gv_free(temp_results);

    return count;
}

int memory_get(GV_MemoryLayer *layer, const char *memory_id,
                   GV_MemoryResult *result) {
    if (layer == NULL || memory_id == NULL || result == NULL) {
        return -1;
    }

    GV_Vector vec;
    GV_Database *db = layer->db;
    pthread_rwlock_rdlock(&db->rwlock);
    if (memory_get_vector_locked(db, memory_id, &vec) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }

    result->distance = 0.0f;
    result->relevance_score = 1.0f;

    const char *content = vector_get_metadata(&vec, "content");
    if (content) {
        result->content = gv_dup_cstr(content);
    }
    result->memory_id = gv_dup_cstr(memory_id);

    GV_MemoryMetadata *meta = (GV_MemoryMetadata *)gv_alloc(sizeof(GV_MemoryMetadata));
    if (meta != NULL) {
        parse_memory_metadata(vec.metadata, meta);
        result->metadata = meta;
    }
    pthread_rwlock_unlock(&db->rwlock);

    result->related = NULL;
    result->related_count = 0;

    return 0;
}

int memory_get_embedding(GV_MemoryLayer *layer, const char *memory_id,
                             float *out_embedding, size_t dimension) {
    if (layer == NULL || memory_id == NULL || out_embedding == NULL || dimension == 0) {
        return -2;
    }

    GV_Vector vec;
    GV_Database *db = layer->db;
    pthread_rwlock_rdlock(&db->rwlock);
    int rc = memory_get_vector_locked(db, memory_id, &vec) != 0 ? -1 : 0;
    if (rc == 0 && (vec.data == NULL || vec.dimension != dimension)) rc = -2;
    if (rc == 0) memcpy(out_embedding, vec.data, dimension * sizeof(float));
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

int memory_delete(GV_MemoryLayer *layer, const char *memory_id) {
    if (layer == NULL || memory_id == NULL) {
        return -1;
    }

    pthread_mutex_lock(&layer->mutex);
    int rc = db_delete_resolved(layer->db, memory_resolve_slot, (void *)memory_id);
    pthread_mutex_unlock(&layer->mutex);
    return rc;
}

int memory_delete_by_source(GV_MemoryLayer *layer, const char *source) {
    if (layer == NULL || layer->db == NULL || source == NULL) {
        return -1;
    }
    char filter[1100];
    size_t o = (size_t)snprintf(filter, sizeof(filter), "source == \"");
    for (const char *p = source; *p; p++) {
        if (o + 4 >= sizeof(filter)) return -1;
        if (*p == '"' || *p == '\\') filter[o++] = '\\';
        filter[o++] = *p;
    }
    filter[o++] = '"';
    filter[o] = '\0';
    return db_delete_by_filter(layer->db, filter);
}

void memory_result_free(GV_MemoryResult *result) {
    if (result == NULL) {
        return;
    }
    
    gv_free(result->memory_id);
    gv_free(result->content);
    if (result->metadata != NULL) {
        memory_metadata_free(result->metadata);
        gv_free(result->metadata);
    }

    if (result->related != NULL) {
        for (size_t i = 0; i < result->related_count; i++) {
            if (result->related[i] != NULL) {
                memory_metadata_free(result->related[i]);
                gv_free(result->related[i]);
            }
        }
        gv_free(result->related);
    }
}

void memory_metadata_free(GV_MemoryMetadata *metadata) {
    if (metadata == NULL) {
        return;
    }

    gv_free(metadata->memory_id);
    gv_free(metadata->source);
    gv_free(metadata->extraction_metadata);

    if (metadata->related_memory_ids != NULL) {
        for (size_t i = 0; i < metadata->related_count; i++) {
            gv_free(metadata->related_memory_ids[i]);
        }
        gv_free(metadata->related_memory_ids);
    }

    /* Free typed links */
    if (metadata->links != NULL) {
        for (size_t i = 0; i < metadata->link_count; i++) {
            memory_link_free(&metadata->links[i]);
        }
        gv_free(metadata->links);
    }
}

char **memory_extract_from_conversation(GV_MemoryLayer *layer,
                                             const char *conversation,
                                             const char *conversation_id,
                                             float **embeddings,
                                             size_t *memory_count) {
    if (layer == NULL || conversation == NULL || embeddings == NULL || memory_count == NULL) {
        return NULL;
    }
    
    GV_MemoryCandidate candidates[100];
    size_t actual_count = 0;
    int result = -1;
    
    // Try LLM extraction first if enabled and LLM is available
    if (layer->config.use_llm_extraction && layer->llm != NULL) {
        result = memory_extract_candidates_from_conversation_llm(
            (GV_LLM *)layer->llm, conversation, conversation_id, 0, NULL,
            candidates, 100, &actual_count
        );
    }
    
    // Fallback to heuristic extraction if LLM failed or not available
    if (result != 0 || actual_count == 0) {
        result = memory_extract_candidates_from_conversation(
            conversation, conversation_id, layer->config.extraction_threshold,
            candidates, 100, &actual_count
        );
    }
    
    if (result != 0 || actual_count == 0) {
        *memory_count = 0;
        return NULL;
    }
    
    char **memory_ids = (char **)gv_alloc(actual_count * sizeof(char *));
    if (memory_ids == NULL) {
        *memory_count = 0;
        return NULL;
    }
    
    *embeddings = (float *)gv_alloc(actual_count * layer->db->dimension * sizeof(float));
    if (*embeddings == NULL) {
        gv_free(memory_ids);
        *memory_count = 0;
        return NULL;
    }
    
    /* Extract entities and relationships if context graph is enabled */
    if (layer->config.enable_context_graph && layer->context_graph != NULL) {
        GV_GraphEntity *entities = NULL;
        size_t entity_count = 0;
        GV_GraphRelationship *relationships = NULL;
        size_t relationship_count = 0;
        
        if (context_graph_extract((GV_ContextGraph *)layer->context_graph, conversation,
                                     NULL, NULL, NULL,
                                     &entities, &entity_count,
                                     &relationships, &relationship_count) == 0) {
            if (entity_count > 0) {
                context_graph_add_entities((GV_ContextGraph *)layer->context_graph,
                                             entities, entity_count);
            }
            if (relationship_count > 0) {
                context_graph_add_relationships((GV_ContextGraph *)layer->context_graph,
                                                   relationships, relationship_count);
            }
            
            /* Free extracted entities and relationships */
            for (size_t j = 0; j < entity_count; j++) {
                graph_entity_free(&entities[j]);
            }
            gv_free(entities);
            for (size_t j = 0; j < relationship_count; j++) {
                graph_relationship_free(&relationships[j]);
            }
            gv_free(relationships);
        }
    }
    
    for (size_t i = 0; i < actual_count; i++) {
        GV_MemoryMetadata meta;
        memset(&meta, 0, sizeof(meta));
        meta.memory_type = candidates[i].memory_type;
        meta.importance_score = candidates[i].importance_score;
        meta.source = conversation_id ? gv_dup_cstr(conversation_id) : NULL;
        meta.timestamp = time(NULL);
        meta.consolidated = 0;
        
        char *mem_id = memory_add(layer, candidates[i].content,
                                      &(*embeddings)[i * layer->db->dimension], &meta, NULL);
        memory_ids[i] = mem_id;
        
        memory_metadata_free(&meta);
        memory_candidate_free(&candidates[i]);
    }
    
    *memory_count = actual_count;
    return memory_ids;
}

char **memory_extract_from_text(GV_MemoryLayer *layer,
                                    const char *text,
                                    const char *source,
                                    float **embeddings,
                                    size_t *memory_count) {
    if (layer == NULL || text == NULL || embeddings == NULL || memory_count == NULL) {
        return NULL;
    }
    
    GV_MemoryCandidate candidates[100];
    size_t actual_count = 0;
    
    int result = memory_extract_candidates_from_text(
        text, source, layer->config.extraction_threshold,
        candidates, 100, &actual_count
    );
    
    if (result != 0 || actual_count == 0) {
        *memory_count = 0;
        return NULL;
    }
    
    char **memory_ids = (char **)gv_alloc(actual_count * sizeof(char *));
    if (memory_ids == NULL) {
        *memory_count = 0;
        return NULL;
    }
    
    *embeddings = (float *)gv_alloc(actual_count * layer->db->dimension * sizeof(float));
    if (*embeddings == NULL) {
        gv_free(memory_ids);
        *memory_count = 0;
        return NULL;
    }
    
    for (size_t i = 0; i < actual_count; i++) {
        GV_MemoryMetadata meta;
        memset(&meta, 0, sizeof(meta));
        meta.memory_type = candidates[i].memory_type;
        meta.importance_score = candidates[i].importance_score;
        meta.source = source ? gv_dup_cstr(source) : NULL;
        meta.timestamp = time(NULL);
        meta.consolidated = 0;
        
        char *mem_id = memory_add(layer, candidates[i].content,
                                      &(*embeddings)[i * layer->db->dimension], &meta, NULL);
        memory_ids[i] = mem_id;
        
        memory_metadata_free(&meta);
        memory_candidate_free(&candidates[i]);
    }
    
    *memory_count = actual_count;
    return memory_ids;
}

int memory_consolidate(GV_MemoryLayer *layer, double threshold, int strategy) {
    if (layer == NULL) {
        return -1;
    }
    
    double actual_threshold = (threshold > 0.0) ? threshold : layer->config.consolidation_threshold;
    GV_ConsolidationStrategy actual_strategy = (strategy >= 0) ? 
        (GV_ConsolidationStrategy)strategy : layer->config.default_strategy;
    
    GV_MemoryPair pairs[1000];
    size_t pair_count = 0;
    
    int result = memory_find_similar(layer, actual_threshold, pairs, 1000, &pair_count);
    if (result != 0) {
        return -1;
    }
    
    int consolidated = 0;
    for (size_t i = 0; i < pair_count; i++) {
        char *new_id = memory_consolidate_pair(layer, pairs[i].memory_id_1,
                                                    pairs[i].memory_id_2, actual_strategy);
        if (new_id != NULL) {
            consolidated++;
            gv_free(new_id);
        }
    }
    
    memory_pairs_free(pairs, pair_count);
    return consolidated;
}

int memory_search_filtered(GV_MemoryLayer *layer, const float *query_embedding,
                               size_t k, GV_MemoryResult *results,
                               GV_DistanceType distance_type,
                               int memory_type, const char *source,
                               time_t min_timestamp, time_t max_timestamp) {
    if (layer == NULL || query_embedding == NULL || results == NULL) {
        return -1;
    }
    
    char filter_expr[512] = {0};
    int has_filter = 0;
    
    if (memory_type >= 0) {
        snprintf(filter_expr, sizeof(filter_expr), "memory_type == \"%d\"", memory_type);
        has_filter = 1;
    }
    
    if (source != NULL) {
        size_t used = strlen(filter_expr);
        if (has_filter) {
            strncat(filter_expr, " AND ", sizeof(filter_expr) - used - 1);
            used += 5;
        }
        char source_filter[256];
        snprintf(source_filter, sizeof(source_filter), "source == \"%s\"", source);
        strncat(filter_expr, source_filter, sizeof(filter_expr) - used - 1);
        has_filter = 1;
    }

    GV_SearchResult *search_results = (GV_SearchResult *)gv_alloc(k * sizeof(GV_SearchResult));
    if (search_results == NULL) {
        return -1;
    }
    
    int count;
    if (has_filter) {
        count = db_search_with_filter_expr(layer->db, query_embedding, k, search_results,
                                               distance_type, filter_expr);
    } else {
        count = db_search(layer->db, query_embedding, k, search_results, distance_type);
    }
    
    if (count < 0) {
        gv_free(search_results);
        return -1;
    }
    
    size_t valid_count = 0;
    for (int i = 0; i < count && valid_count < k; i++) {
        const GV_Vector *vec = search_results[i].vector;
        if (vec == NULL || vec->metadata == NULL) {
            continue;
        }
        
        if (min_timestamp > 0 || max_timestamp > 0) {
            const char *ts_str = vector_get_metadata(vec, "timestamp");
            if (ts_str != NULL) {
                time_t ts = (time_t)strtol(ts_str, NULL, 10);
                if (min_timestamp > 0 && ts < min_timestamp) continue;
                if (max_timestamp > 0 && ts > max_timestamp) continue;
            }
        }
        
        results[valid_count].distance = search_results[i].distance;
        results[valid_count].relevance_score = 1.0f - (search_results[i].distance / 2.0f);
        if (results[valid_count].relevance_score < 0.0f) {
            results[valid_count].relevance_score = 0.0f;
        }
        
        const char *content = vector_get_metadata(vec, "content");
        const char *mem_id = vector_get_metadata(vec, "memory_id");
        
        if (content) {
            results[valid_count].content = gv_dup_cstr(content);
        }
        if (mem_id) {
            results[valid_count].memory_id = gv_dup_cstr(mem_id);
        }
        
        GV_MemoryMetadata *meta = (GV_MemoryMetadata *)gv_alloc(sizeof(GV_MemoryMetadata));
        if (meta != NULL) {
            parse_memory_metadata(vec->metadata, meta);
            results[valid_count].metadata = meta;
        }
        
        results[valid_count].related = NULL;
        results[valid_count].related_count = 0;

        valid_count++;
    }

    memory_free_result_vectors(search_results, count);
    gv_free(search_results);
    return (int)valid_count;
}

int memory_get_related(GV_MemoryLayer *layer, const char *memory_id,
                          size_t k, GV_MemoryResult *results) {
    if (layer == NULL || memory_id == NULL || results == NULL) {
        return -1;
    }
    
    GV_MemoryResult mem_result = {0};
    int ret = memory_get(layer, memory_id, &mem_result);
    if (ret != 0) {
        return -1;
    }
    
    if (mem_result.metadata == NULL || mem_result.metadata->related_count == 0) {
        memory_result_free(&mem_result);
        return 0;
    }
    
    size_t found = 0;
    for (size_t i = 0; i < mem_result.metadata->related_count && found < k; i++) {
        GV_MemoryResult related = {0};
        if (memory_get(layer, mem_result.metadata->related_memory_ids[i], &related) == 0) {
            results[found++] = related;
        }
    }
    
    memory_result_free(&mem_result);
    return (int)found;
}

int memory_update(GV_MemoryLayer *layer, const char *memory_id,
                      const float *new_embedding, GV_MemoryMetadata *new_metadata) {
    if (layer == NULL || memory_id == NULL || new_metadata == NULL) {
        return -1;
    }

    if (new_embedding != NULL) {
        return -1;
    }

    GV_Metadata *meta_list = create_memory_metadata(new_metadata);
    if (meta_list == NULL) {
        return -1;
    }

    const char **keys = NULL;
    const char **values = NULL;
    size_t meta_count = 0;
    if (memory_metadata_list_to_arrays(meta_list, &keys, &values, &meta_count) != 0) {
        metadata_free(meta_list);
        return -1;
    }

    int result = db_update_metadata_resolved(layer->db, memory_resolve_slot, (void *)memory_id,
                                             keys, values, meta_count);
    gv_free(keys);
    gv_free(values);
    metadata_free(meta_list);
    return result;
}

GV_MemorySearchOptions memory_search_options_default(void) {
    GV_MemorySearchOptions options;
    options.temporal_weight = 0.0f;      /* Pure semantic by default */
    options.importance_weight = 0.4f;    /* 40% importance, 60% similarity */
    options.include_linked = 0;          /* Don't include linked by default */
    options.link_boost = 0.1f;           /* 10% boost for linked memories */
    options.min_timestamp = 0;
    options.max_timestamp = 0;
    options.memory_type = -1;            /* All types */
    options.source = NULL;
    options.candidate_vector_indices = NULL;
    options.candidate_count = 0;
    return options;
}

/**
 * @brief Apply exponential temporal weighting to scores.
 *
 * Formula: combined = semantic * (1 - temporal_weight) + recency * temporal_weight
 * Recency uses exponential decay: e^(-days/7) with ~5-day half-life
 */
static float apply_temporal_blend(float semantic_score, time_t creation_time,
                                   time_t current_time, float temporal_weight) {
    if (temporal_weight <= 0.0f || creation_time == 0) {
        return semantic_score;
    }

    double age_seconds = difftime(current_time, creation_time);
    double days_ago = age_seconds / (24.0 * 3600.0);

    /* Exponential decay with ~5-day half-life (7-day time constant) */
    double recency_score = exp(-days_ago / 7.0);
    if (recency_score < 0.0) recency_score = 0.0;
    if (recency_score > 1.0) recency_score = 1.0;

    /* Blend semantic and recency */
    float combined = semantic_score * (1.0f - temporal_weight) +
                     (float)recency_score * temporal_weight;

    return combined;
}

int memory_search_advanced(GV_MemoryLayer *layer, const float *query_embedding,
                               size_t k, GV_MemoryResult *results,
                               GV_DistanceType distance_type,
                               const GV_MemorySearchOptions *options) {
    if (layer == NULL || query_embedding == NULL || results == NULL) {
        return -1;
    }

    GV_MemorySearchOptions opts;
    if (options != NULL) {
        opts = *options;
    } else {
        opts = memory_search_options_default();
    }

    /* Fetch more results for reranking */
    size_t fetch_k = k * 3;
    if (fetch_k < 10) fetch_k = 10;
    if (fetch_k > 100) fetch_k = 100;

    GV_SearchResult *search_results = (GV_SearchResult *)gv_alloc(fetch_k * sizeof(GV_SearchResult));
    if (search_results == NULL) {
        return -1;
    }

    /* Build filter expression */
    char filter_expr[512] = {0};
    int has_filter = 0;

    if (opts.memory_type >= 0) {
        snprintf(filter_expr, sizeof(filter_expr), "memory_type == \"%d\"", opts.memory_type);
        has_filter = 1;
    }

    if (opts.source != NULL) {
        size_t used = strlen(filter_expr);
        if (has_filter) {
            strncat(filter_expr, " AND ", sizeof(filter_expr) - used - 1);
            used += 5;
        }
        char source_filter[256];
        snprintf(source_filter, sizeof(source_filter), "source == \"%s\"", opts.source);
        strncat(filter_expr, source_filter, sizeof(filter_expr) - used - 1);
        has_filter = 1;
    }

    int count;
    if (has_filter) {
        count = db_search_with_filter_expr(layer->db, query_embedding, fetch_k,
                                               search_results, distance_type, filter_expr);
    } else {
        count = db_search(layer->db, query_embedding, fetch_k, search_results, distance_type);
    }

    if (count < 0) {
        gv_free(search_results);
        return -1;
    }

    /* Build importance contexts for reranking */
    GV_ImportanceContext *contexts = (GV_ImportanceContext *)gv_calloc(count, sizeof(GV_ImportanceContext));
    GV_ImportanceResult *importance_results = (GV_ImportanceResult *)gv_calloc(count, sizeof(GV_ImportanceResult));
    GV_MemoryResult *temp_results = (GV_MemoryResult *)gv_calloc(count, sizeof(GV_MemoryResult));
    float *combined_scores = (float *)gv_calloc(count, sizeof(float));

    if (contexts == NULL || importance_results == NULL || temp_results == NULL || combined_scores == NULL) {
        memory_free_result_vectors(search_results, count);
        gv_free(search_results);
        gv_free(contexts);
        gv_free(importance_results);
        gv_free(temp_results);
        gv_free(combined_scores);
        return -1;
    }

    time_t current_time = time(NULL);

    /* First pass: collect results and compute base scores */
    int valid_count = 0;
    for (int i = 0; i < count; i++) {
        const GV_Vector *vec = search_results[i].vector;
        if (vec == NULL || vec->metadata == NULL) {
            continue;
        }
        if (!memory_vector_index_allowed(search_results[i].id, &opts)) {
            continue;
        }

        const char *timestamp_str = vector_get_metadata(vec, "timestamp");
        time_t creation_time = timestamp_str ? (time_t)strtol(timestamp_str, NULL, 10) : 0;

        const char *valid_from_str = vector_get_metadata(vec, "valid_from");
        const char *valid_to_str = vector_get_metadata(vec, "valid_to");
        if (valid_from_str) {
            time_t vf = (time_t)strtol(valid_from_str, NULL, 10);
            if (opts.max_timestamp > 0 && vf > opts.max_timestamp) continue;
            if (opts.min_timestamp > 0 && vf > 0 && opts.min_timestamp < vf &&
                creation_time < vf) {
                creation_time = vf;
            }
        }
        if (valid_to_str) {
            time_t vt = (time_t)strtol(valid_to_str, NULL, 10);
            if (opts.min_timestamp > 0 && vt > 0 && vt < opts.min_timestamp) continue;
            if (opts.max_timestamp > 0 && vt > 0 && vt < opts.max_timestamp) {
                /* still valid within query window */
            }
        }

        /* Apply timestamp filter */
        if (opts.min_timestamp > 0 && creation_time < opts.min_timestamp) continue;
        if (opts.max_timestamp > 0 && creation_time > opts.max_timestamp) continue;

        temp_results[valid_count].distance = search_results[i].distance;
        float semantic_score = 1.0f - (search_results[i].distance / 2.0f);
        if (semantic_score < 0.0f) semantic_score = 0.0f;

        /* Apply temporal blending of semantic and recency scores */
        float blended_score = apply_temporal_blend(semantic_score, creation_time,
                                                    current_time, opts.temporal_weight);
        temp_results[valid_count].relevance_score = blended_score;

        const char *content = vector_get_metadata(vec, "content");
        const char *mem_id = vector_get_metadata(vec, "memory_id");

        if (content) {
            temp_results[valid_count].content = gv_dup_cstr(content);
            contexts[valid_count].content = temp_results[valid_count].content;
            contexts[valid_count].content_length = strlen(content);
        }
        if (mem_id) {
            temp_results[valid_count].memory_id = gv_dup_cstr(mem_id);
        }

        /* Set up importance context */
        contexts[valid_count].current_time = current_time;
        contexts[valid_count].creation_time = creation_time;
        contexts[valid_count].semantic_similarity = semantic_score;

        GV_MemoryMetadata *meta = (GV_MemoryMetadata *)gv_alloc(sizeof(GV_MemoryMetadata));
        if (meta != NULL) {
            memset(meta, 0, sizeof(GV_MemoryMetadata));
            parse_memory_metadata(vec->metadata, meta);
            temp_results[valid_count].metadata = meta;

            /* Add structural context from links */
            contexts[valid_count].relationship_count = meta->link_count;
            contexts[valid_count].incoming_links = meta->link_count / 2;
            contexts[valid_count].outgoing_links = meta->link_count - contexts[valid_count].incoming_links;
        }

        temp_results[valid_count].related = NULL;
        temp_results[valid_count].related_count = 0;

        valid_count++;
    }

    memory_free_result_vectors(search_results, count);
    gv_free(search_results);

    if (valid_count == 0) {
        gv_free(contexts);
        gv_free(importance_results);
        gv_free(temp_results);
        gv_free(combined_scores);
        return 0;
    }

    /* Calculate importance scores */
    GV_ImportanceConfig importance_config = importance_config_default();
    if (!layer->config.enable_temporal_weighting) {
        importance_config.weights.temporal_weight = 0.0;
    }

    importance_calculate_batch(&importance_config, contexts, importance_results, valid_count);

    /* Compute final combined scores */
    float similarity_weight = 1.0f - opts.importance_weight;
    for (int i = 0; i < valid_count; i++) {
        combined_scores[i] = similarity_weight * temp_results[i].relevance_score +
                             opts.importance_weight * (float)importance_results[i].final_score;
    }

    /* Sort by combined score (simple selection sort for small k) */
    size_t *indices = (size_t *)gv_alloc(valid_count * sizeof(size_t));
    if (indices == NULL) {
        /* Fallback: return unsorted */
        size_t out_count = (size_t)valid_count < k ? (size_t)valid_count : k;
        for (size_t i = 0; i < out_count; i++) {
            results[i] = temp_results[i];
            results[i].relevance_score = combined_scores[i];
        }
        for (size_t i = out_count; i < (size_t)valid_count; i++) {
            memory_result_free(&temp_results[i]);
        }
        gv_free(contexts);
        gv_free(importance_results);
        gv_free(temp_results);
        gv_free(combined_scores);
        return (int)out_count;
    }

    for (int i = 0; i < valid_count; i++) {
        indices[i] = i;
    }

    /* Sort indices by combined_scores descending */
    for (int i = 0; i < valid_count - 1; i++) {
        for (int j = i + 1; j < valid_count; j++) {
            if (combined_scores[indices[j]] > combined_scores[indices[i]]) {
                size_t tmp = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp;
            }
        }
    }

    /* Copy sorted results to output */
    size_t out_count = (size_t)valid_count < k ? (size_t)valid_count : k;
    for (size_t i = 0; i < out_count; i++) {
        size_t src_idx = indices[i];
        results[i] = temp_results[src_idx];
        results[i].relevance_score = combined_scores[src_idx];
        memset(&temp_results[src_idx], 0, sizeof(GV_MemoryResult));
    }

    if (opts.include_linked && out_count < k) {
        for (size_t i = 0; i < out_count && out_count < k; i++) {
            if (results[i].memory_id == NULL) continue;
            GV_MemoryResult linked[8];
            /* Bound the request to the fixed 8-slot buffer: memory_get_related
             * writes up to `cap` entries, and k - out_count can exceed 8, which
             * would overflow the stack array. */
            size_t link_cap = (k - out_count) < 8 ? (k - out_count) : 8;
            int ln = memory_get_related(layer, results[i].memory_id,
                                        link_cap, linked);
            if (ln <= 0) continue;
            for (int j = 0; j < ln; j++) {
                int dup = 0;
                for (size_t m = 0; m < out_count; m++) {
                    if (results[m].memory_id && linked[j].memory_id &&
                        strcmp(results[m].memory_id, linked[j].memory_id) == 0) {
                        dup = 1;
                        break;
                    }
                }
                /* Free (never leak) any entry we can't transfer: a duplicate, or
                 * once the output is full. Always iterate all ln so the tail is
                 * released rather than dropped. */
                if (dup || out_count >= k) {
                    memory_result_free(&linked[j]);
                    continue;
                }
                linked[j].relevance_score = results[i].relevance_score + opts.link_boost;
                if (linked[j].relevance_score > 1.0f) {
                    linked[j].relevance_score = 1.0f;
                }
                results[out_count++] = linked[j];
            }
        }
    }

    /* Free unused results */
    for (int i = 0; i < valid_count; i++) {
        if (temp_results[i].content != NULL || temp_results[i].memory_id != NULL) {
            memory_result_free(&temp_results[i]);
        }
    }

    gv_free(indices);
    gv_free(contexts);
    gv_free(importance_results);
    gv_free(temp_results);
    gv_free(combined_scores);

    return (int)out_count;
}

/** Reciprocal strength multiplier for bidirectional links */
#define RECIPROCAL_STRENGTH_FACTOR 0.9f

/** Minimum link strength */
#define MIN_LINK_STRENGTH 0.1f

GV_MemoryLinkType memory_link_reciprocal(GV_MemoryLinkType link_type) {
    switch (link_type) {
        /* Directional pairs: the reverse edge carries the inverse relation so
         * cause/effect and prerequisite/dependent are not collapsed. */
        case GV_LINK_CAUSAL:
            return GV_LINK_CAUSES;       /* "is caused by" <-> "causes" */
        case GV_LINK_CAUSES:
            return GV_LINK_CAUSAL;
        case GV_LINK_PREREQUISITE:
            return GV_LINK_DEPENDENT;    /* "is prerequisite of" <-> "depends on" */
        case GV_LINK_DEPENDENT:
            return GV_LINK_PREREQUISITE;
        /* Symmetric relations: the reverse edge is the same type. */
        case GV_LINK_SUPPORTS:
            return GV_LINK_SUPPORTS;
        case GV_LINK_CONTRADICTS:
            return GV_LINK_CONTRADICTS;
        case GV_LINK_EXTENDS:
            return GV_LINK_EXTENDS;
        case GV_LINK_EXAMPLE:
            return GV_LINK_EXAMPLE;
        case GV_LINK_TEMPORAL:
            return GV_LINK_TEMPORAL;
        case GV_LINK_SIMILAR:
        default:
            return GV_LINK_SIMILAR;
    }
}

void memory_link_free(GV_MemoryLink *link) {
    if (link == NULL) {
        return;
    }
    gv_free(link->target_memory_id);
    gv_free(link->reason);
    memset(link, 0, sizeof(GV_MemoryLink));
}

/**
 * @brief Helper to add a link to a memory's metadata.
 */
static int add_link_to_memory(GV_MemoryLayer *layer, const char *memory_id,
                               const char *target_id, GV_MemoryLinkType link_type,
                               float strength, const char *reason) {
    /* Get current memory */
    GV_MemoryResult result = {0};
    int ret = memory_get(layer, memory_id, &result);
    if (ret != 0) {
        return -1;
    }

    if (result.metadata == NULL) {
        memory_result_free(&result);
        return -1;
    }

    /* Check if link already exists */
    for (size_t i = 0; i < result.metadata->link_count; i++) {
        if (result.metadata->links[i].target_memory_id &&
            strcmp(result.metadata->links[i].target_memory_id, target_id) == 0) {
            /* Link already exists - update it */
            result.metadata->links[i].link_type = link_type;
            result.metadata->links[i].strength = strength;
            if (result.metadata->links[i].reason) {
                gv_free(result.metadata->links[i].reason);
            }
            result.metadata->links[i].reason = reason ? gv_dup_cstr(reason) : NULL;

            ret = memory_update(layer, memory_id, NULL, result.metadata);
            memory_result_free(&result);
            return ret;
        }
    }

    /* Add new link */
    size_t new_count = result.metadata->link_count + 1;
    GV_MemoryLink *new_links = (GV_MemoryLink *)gv_realloc(
        result.metadata->links, new_count * sizeof(GV_MemoryLink));
    if (new_links == NULL) {
        memory_result_free(&result);
        return -1;
    }

    result.metadata->links = new_links;
    GV_MemoryLink *new_link = &result.metadata->links[result.metadata->link_count];
    new_link->target_memory_id = gv_dup_cstr(target_id);
    new_link->link_type = link_type;
    new_link->strength = strength;
    new_link->created_at = time(NULL);
    new_link->reason = reason ? gv_dup_cstr(reason) : NULL;
    result.metadata->link_count = new_count;

    ret = memory_update(layer, memory_id, NULL, result.metadata);
    memory_result_free(&result);
    return ret;
}

int memory_link_create(GV_MemoryLayer *layer,
                           const char *source_id,
                           const char *target_id,
                           GV_MemoryLinkType link_type,
                           float strength,
                           const char *reason) {
    if (layer == NULL || source_id == NULL || target_id == NULL) {
        return -1;
    }

    /* Clamp strength */
    if (strength < MIN_LINK_STRENGTH) strength = MIN_LINK_STRENGTH;
    if (strength > 1.0f) strength = 1.0f;

    pthread_mutex_lock(&layer->mutex);

    /* Add forward link (source -> target) */
    int ret = add_link_to_memory(layer, source_id, target_id, link_type, strength, reason);
    if (ret != 0) {
        pthread_mutex_unlock(&layer->mutex);
        return -1;
    }

    /* Add reciprocal link (target -> source) with reduced strength */
    GV_MemoryLinkType reciprocal_type = memory_link_reciprocal(link_type);
    float reciprocal_strength = strength * RECIPROCAL_STRENGTH_FACTOR;
    if (reciprocal_strength < MIN_LINK_STRENGTH) {
        reciprocal_strength = MIN_LINK_STRENGTH;
    }

    ret = add_link_to_memory(layer, target_id, source_id, reciprocal_type,
                             reciprocal_strength, reason);

    pthread_mutex_unlock(&layer->mutex);
    return ret;
}

/**
 * @brief Helper to remove a link from a memory's metadata.
 */
static int remove_link_from_memory(GV_MemoryLayer *layer, const char *memory_id,
                                    const char *target_id) {
    /* Get current memory */
    GV_MemoryResult result = {0};
    int ret = memory_get(layer, memory_id, &result);
    if (ret != 0) {
        return -1;
    }

    if (result.metadata == NULL || result.metadata->link_count == 0) {
        memory_result_free(&result);
        return 0;  /* No links to remove */
    }

    /* Find and remove the link */
    int found = 0;
    for (size_t i = 0; i < result.metadata->link_count; i++) {
        if (result.metadata->links[i].target_memory_id &&
            strcmp(result.metadata->links[i].target_memory_id, target_id) == 0) {
            /* Free the link data */
            gv_free(result.metadata->links[i].target_memory_id);
            gv_free(result.metadata->links[i].reason);

            /* Shift remaining links */
            for (size_t j = i; j < result.metadata->link_count - 1; j++) {
                result.metadata->links[j] = result.metadata->links[j + 1];
            }
            result.metadata->link_count--;
            found = 1;
            break;
        }
    }

    if (found) {
        ret = memory_update(layer, memory_id, NULL, result.metadata);
    }

    memory_result_free(&result);
    return ret;
}

int memory_link_remove(GV_MemoryLayer *layer,
                           const char *source_id,
                           const char *target_id) {
    if (layer == NULL || source_id == NULL || target_id == NULL) {
        return -1;
    }

    pthread_mutex_lock(&layer->mutex);

    /* Remove forward link (source -> target) */
    int ret = remove_link_from_memory(layer, source_id, target_id);
    if (ret != 0) {
        pthread_mutex_unlock(&layer->mutex);
        return -1;
    }

    /* Remove reciprocal link (target -> source) */
    ret = remove_link_from_memory(layer, target_id, source_id);

    pthread_mutex_unlock(&layer->mutex);
    return ret;
}

int memory_link_get(GV_MemoryLayer *layer,
                        const char *memory_id,
                        GV_MemoryLink *links,
                        size_t max_links) {
    if (layer == NULL || memory_id == NULL || links == NULL) {
        return -1;
    }

    GV_MemoryResult result = {0};
    int ret = memory_get(layer, memory_id, &result);
    if (ret != 0) {
        return -1;
    }

    size_t link_count = 0;
    if (result.metadata != NULL && result.metadata->links != NULL) {
        link_count = result.metadata->link_count;
        if (link_count > max_links) {
            link_count = max_links;
        }

        for (size_t i = 0; i < link_count; i++) {
            links[i].target_memory_id = result.metadata->links[i].target_memory_id ?
                gv_dup_cstr(result.metadata->links[i].target_memory_id) : NULL;
            links[i].link_type = result.metadata->links[i].link_type;
            links[i].strength = result.metadata->links[i].strength;
            links[i].created_at = result.metadata->links[i].created_at;
            links[i].reason = result.metadata->links[i].reason ?
                gv_dup_cstr(result.metadata->links[i].reason) : NULL;
        }
    }

    memory_result_free(&result);
    return (int)link_count;
}

int memory_record_access(GV_MemoryLayer *layer,
                             const char *memory_id,
                             float relevance) {
    if (layer == NULL || memory_id == NULL) {
        return -1;
    }

    /* relevance is stored for access pattern analysis but currently unused
     * in metadata update - will be used when access history is fully implemented */
    (void)relevance;

    /* Get current memory */
    GV_MemoryResult result = {0};
    int ret = memory_get(layer, memory_id, &result);
    if (ret != 0) {
        return -1;
    }

    if (result.metadata != NULL) {
        result.metadata->access_count++;
        result.metadata->last_accessed = time(NULL);

        /* Update metadata in storage */
        ret = memory_update(layer, memory_id, NULL, result.metadata);
    }

    memory_result_free(&result);
    return ret;
}

