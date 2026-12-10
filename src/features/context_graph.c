#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <time.h>
#include <stdio.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>

#include "features/context_graph.h"
#include "features/knowledge_graph_internal.h"
#include "multimodal/llm.h"
#include "core/utils.h"
#include "core/id_bitmap.h"
#include "search/distance.h"
#include "multimodal/embedding.h"

#define ENTITY_ID_PREFIX "ent_"
#define RELATIONSHIP_ID_PREFIX "rel_"
#define CG_DEFAULT_PREDICATE "related_to"
#define CG_PROP_USER "user_id"
#define CG_PROP_AGENT "agent_id"
#define CG_PROP_RUN "run_id"
#define CG_PROP_MENTIONS "mentions"
#define CG_PROP_UPDATED "updated"

struct GV_ContextGraph {
    GV_ContextGraphConfig config;
    GV_KnowledgeGraph *kg;
    atomic_size_t embedding_dim;
    pthread_rwlock_t lock;
};

static const char *const cg_type_labels[] = {
    "person", "organization", "location", "event", "object", "concept", "user"
};
#define CG_TYPE_COUNT (sizeof(cg_type_labels) / sizeof(cg_type_labels[0]))

/** @brief KG label for an entity type. */
static const char *cg_type_label(GV_EntityType type) {
    return (size_t)type < CG_TYPE_COUNT ? cg_type_labels[type] : "unknown";
}

/** @brief Entity type for a label; unknown labels map to PERSON. */
static GV_EntityType cg_type_from_label(const char *label) {
    for (size_t i = 0; i < CG_TYPE_COUNT; i++) {
        if (strcmp(label, cg_type_labels[i]) == 0) return (GV_EntityType)i;
    }
    return GV_ENTITY_TYPE_PERSON;
}

/** @brief Record the first embedding dimension seen. */
static void cg_note_dim(GV_ContextGraph *graph, size_t dim) {
    size_t expected = 0;
    if (dim > 0) atomic_compare_exchange_strong(&graph->embedding_dim, &expected, dim);
}

GV_ContextGraphConfig context_graph_config_default(void) {
    GV_ContextGraphConfig config;
    config.llm = NULL;
    config.embedding_service = NULL;
    config.similarity_threshold = 0.7;
    config.enable_entity_extraction = 1;
    config.enable_relationship_extraction = 1;
    config.max_traversal_depth = 3;
    config.max_results = 100;
    config.embedding_callback = NULL;
    config.embedding_user_data = NULL;
    config.embedding_dimension = 0;
    return config;
}

GV_ContextGraph *context_graph_create(const GV_ContextGraphConfig *config) {
    GV_ContextGraph *graph = (GV_ContextGraph *)gv_calloc(1, sizeof(GV_ContextGraph));
    if (graph == NULL) {
        return NULL;
    }
    graph->config = config != NULL ? *config : context_graph_config_default();
    atomic_init(&graph->embedding_dim, graph->config.embedding_dimension);
    GV_KGConfig kcfg;
    kg_config_init(&kcfg);
    if (graph->config.embedding_dimension > 0) kcfg.embedding_dimension = graph->config.embedding_dimension;
    kcfg.similarity_threshold = (float)graph->config.similarity_threshold;
    kcfg.max_entities = SIZE_MAX;
    graph->kg = kg_create(&kcfg);
    if (graph->kg == NULL) {
        gv_free(graph);
        return NULL;
    }
    if (pthread_rwlock_init(&graph->lock, NULL) != 0) {
        kg_destroy(graph->kg);
        gv_free(graph);
        return NULL;
    }
    return graph;
}

void context_graph_destroy(GV_ContextGraph *graph) {
    if (graph == NULL) {
        return;
    }
    kg_destroy(graph->kg);
    pthread_rwlock_destroy(&graph->lock);
    gv_free(graph);
}

const struct GV_KnowledgeGraph *context_graph_kg(const GV_ContextGraph *graph) {
    return graph != NULL ? graph->kg : NULL;
}

/** @brief Embedding for @p text from the embedding service, else the callback; NULL if neither yields one. */
static float *cg_embed(GV_ContextGraph *graph, const char *text, size_t *dim) {
    float *embedding = NULL;
    GV_EmbeddingService *service = (GV_EmbeddingService *)graph->config.embedding_service;
    if (service != NULL) {
        *dim = 0;
        if (embedding_generate(service, text, dim, &embedding) != 0) {
            embedding = NULL;
        }
    } else if (graph->config.embedding_callback != NULL) {
        *dim = atomic_load(&graph->embedding_dim);
        embedding = graph->config.embedding_callback(text, dim, graph->config.embedding_user_data);
    }
    if (embedding != NULL && *dim == 0) {
        gv_free(embedding);
        embedding = NULL;
    }
    if (embedding != NULL) {
        cg_note_dim(graph, *dim);
    }
    return embedding;
}

static int parse_entities_json(const char *json_response, GV_GraphEntity **entities, size_t *entity_count) {
    if (json_response == NULL || entities == NULL || entity_count == NULL) {
        return -1;
    }
    
    *entities = NULL;
    *entity_count = 0;
    
    const char *array_start = strstr(json_response, "\"entities\"");
    if (array_start == NULL) {
        array_start = strchr(json_response, '[');
    } else {
        array_start = strchr(array_start, '[');
    }
    
    if (array_start == NULL) {
        return -1;
    }
    
    size_t count = 0;
    const char *p = array_start;
    while ((p = strstr(p, "\"entity\"")) != NULL) {
        count++;
        p += 7;
    }
    
    if (count == 0) {
        return 0;  // No entities found, but valid JSON
    }
    
    GV_GraphEntity *ents = (GV_GraphEntity *)gv_calloc(count, sizeof(GV_GraphEntity));
    if (ents == NULL) {
        return -1;
    }
    
    p = array_start;
    size_t idx = 0;
    while (idx < count && (p = strstr(p, "\"entity\"")) != NULL) {
        p += 8;  // Skip past "entity"
        p = strchr(p, '"');
        if (p == NULL) break;
        p++;  // Skip opening quote
        
        const char *name_start = p;
        const char *name_end = strchr(p, '"');
        if (name_end == NULL) break;
        
        size_t name_len = name_end - name_start;
        ents[idx].name = (char *)gv_alloc(name_len + 1);
        if (ents[idx].name == NULL) {
            for (size_t i = 0; i < idx; i++) {
                gv_free(ents[i].name);
            }
            gv_free(ents);
            return -1;
        }
        memcpy(ents[idx].name, name_start, name_len);
        ents[idx].name[name_len] = '\0';
        
        const char *type_start = strstr(p, "\"entity_type\"");
        if (type_start != NULL) {
            type_start = strchr(type_start, '"');
            if (type_start != NULL) {
                type_start++;
                const char *type_end = strchr(type_start, '"');
                if (type_end != NULL) {
                    size_t type_len = type_end - type_start;
                    char type_str[64];
                    if (type_len < sizeof(type_str)) {
                        memcpy(type_str, type_start, type_len);
                        type_str[type_len] = '\0';
                        
                        ents[idx].entity_type = cg_type_from_label(type_str);
                    }
                }
            }
        }
        
        idx++;
        p = name_end;
    }
    
    *entities = ents;
    *entity_count = idx;
    return 0;
}

static int parse_relationships_json(const char *json_response, GV_GraphRelationship **relationships, size_t *relationship_count) {
    if (json_response == NULL || relationships == NULL || relationship_count == NULL) {
        return -1;
    }
    
    *relationships = NULL;
    *relationship_count = 0;
    
    const char *array_start = strstr(json_response, "\"entities\"");
    if (array_start == NULL) {
        array_start = strstr(json_response, "\"relationships\"");
        if (array_start == NULL) {
            array_start = strchr(json_response, '[');
        } else {
            array_start = strchr(array_start, '[');
        }
    } else {
        array_start = strchr(array_start, '[');
    }
    
    if (array_start == NULL) {
        return -1;
    }
    
    size_t count = 0;
    const char *p = array_start;
    while ((p = strstr(p, "\"source\"")) != NULL) {
        count++;
        p += 8;
    }
    
    if (count == 0) {
        return 0;  // No relationships found, but valid JSON
    }
    
    GV_GraphRelationship *rels = (GV_GraphRelationship *)gv_calloc(count, sizeof(GV_GraphRelationship));
    if (rels == NULL) {
        return -1;
    }
    
    p = array_start;
    size_t idx = 0;
    while (idx < count && (p = strstr(p, "\"source\"")) != NULL) {
        p += 8;  // Skip past "source"
        p = strchr(p, '"');
        if (p == NULL) break;
        p++;  // Skip opening quote
        
        const char *source_start = p;
        const char *source_end = strchr(p, '"');
        if (source_end == NULL) break;
        
        size_t source_len = source_end - source_start;
        char *source = (char *)gv_alloc(source_len + 1);
        if (source == NULL) {
            for (size_t i = 0; i < idx; i++) {
                gv_free(rels[i].source_entity_id);
                gv_free(rels[i].destination_entity_id);
                gv_free(rels[i].relationship_type);
            }
            gv_free(rels);
            return -1;
        }
        memcpy(source, source_start, source_len);
        source[source_len] = '\0';
        
        const char *rel_start = strstr(p, "\"relationship\"");
        if (rel_start == NULL) {
            rel_start = strstr(p, "\"relationship_type\"");
        }
        if (rel_start != NULL) {
            rel_start = strchr(rel_start, '"');
            if (rel_start != NULL) {
                rel_start++;
                const char *rel_end = strchr(rel_start, '"');
                if (rel_end != NULL) {
                    size_t rel_len = rel_end - rel_start;
                    rels[idx].relationship_type = (char *)gv_alloc(rel_len + 1);
                    if (rels[idx].relationship_type != NULL) {
                        memcpy(rels[idx].relationship_type, rel_start, rel_len);
                        rels[idx].relationship_type[rel_len] = '\0';
                    }
                }
            }
        }
        
        const char *dest_start = strstr(p, "\"destination\"");
        if (dest_start != NULL) {
            dest_start = strchr(dest_start, '"');
            if (dest_start != NULL) {
                dest_start++;
                const char *dest_end = strchr(dest_start, '"');
                if (dest_end != NULL) {
                    size_t dest_len = dest_end - dest_start;
                    char *dest = (char *)gv_alloc(dest_len + 1);
                    if (dest != NULL) {
                        memcpy(dest, dest_start, dest_len);
                        dest[dest_len] = '\0';
                        
                        char source_id[128];
                        char dest_id[128];
                        snprintf(source_id, sizeof(source_id), "ent_%s", source);
                        snprintf(dest_id, sizeof(dest_id), "ent_%s", dest);
                        
                        rels[idx].source_entity_id = gv_dup_cstr(source_id);
                        rels[idx].destination_entity_id = gv_dup_cstr(dest_id);
                        
                        gv_free(source);
                        gv_free(dest);
                    } else {
                        gv_free(source);
                        for (size_t i = 0; i < idx; i++) {
                            gv_free(rels[i].source_entity_id);
                            gv_free(rels[i].destination_entity_id);
                            gv_free(rels[i].relationship_type);
                        }
                        gv_free(rels);
                        return -1;
                    }
                }
            }
        }
        
        if (rels[idx].source_entity_id == NULL || rels[idx].destination_entity_id == NULL) {
            gv_free(source);
            for (size_t i = 0; i < idx; i++) {
                gv_free(rels[i].source_entity_id);
                gv_free(rels[i].destination_entity_id);
                gv_free(rels[i].relationship_type);
            }
            gv_free(rels);
            return -1;
        }
        
        idx++;
        p = source_end;
    }
    
    *relationships = rels;
    *relationship_count = idx;
    return 0;
}

static int extract_entities_llm(GV_LLM *llm, const char *text, const char *user_id,
                                 GV_GraphEntity **entities, size_t *entity_count) {
    if (llm == NULL || text == NULL || entities == NULL || entity_count == NULL) {
        return -1;
    }
    
    char prompt[8192];
    snprintf(prompt, sizeof(prompt),
        "You are an expert at extracting entities from text. Extract all entities mentioned in the following text.\n\n"
        "If the text contains self-references like 'I', 'me', 'my', use '%s' as the entity name.\n\n"
        "For each entity, provide:\n"
        "- entity: the entity name\n"
        "- entity_type: one of (person, organization, location, event, object, concept, user)\n\n"
        "Text: %s\n\n"
        "Return a JSON array of entities in this format:\n"
        "[{\"entity\": \"name\", \"entity_type\": \"type\"}, ...]",
        user_id ? user_id : "user", text);
    
    GV_LLMMessage messages[2];
    messages[0].role = "system";
    messages[0].content = "You are an expert at extracting entities from text. Return only valid JSON.";
    messages[1].role = "user";
    messages[1].content = prompt;
    
    GV_LLMResponse response;
    int result = llm_generate_response(llm, messages, 2, "{\"type\":\"json_object\"}", &response);
    
    if (result != 0 || response.content == NULL) {
        return -1;
    }
    
    int parse_result = parse_entities_json(response.content, entities, entity_count);
    
    gv_free(response.content);
    return parse_result;
}

static int extract_relationships_llm(GV_LLM *llm, const char *text, const char *user_id,
                                     const GV_GraphEntity *entities, size_t entity_count,
                                     GV_GraphRelationship **relationships, size_t *relationship_count) {
    if (llm == NULL || text == NULL || relationships == NULL || relationship_count == NULL) {
        return -1;
    }
    
    char entity_list[4096] = "";
    for (size_t i = 0; i < entity_count && i < 50; i++) {
        if (i > 0) {
            strncat(entity_list, ", ", sizeof(entity_list) - strlen(entity_list) - 1);
        }
        strncat(entity_list, entities[i].name, sizeof(entity_list) - strlen(entity_list) - 1);
    }
    
    char prompt[8192];
    snprintf(prompt, sizeof(prompt),
        "You are an expert at extracting relationships between entities from text.\n\n"
        "If the text contains self-references like 'I', 'me', 'my', use '%s' as the source entity.\n\n"
        "Entities mentioned: %s\n\n"
        "Text: %s\n\n"
        "Extract relationships between entities. Return a JSON array in this format:\n"
        "[{\"source\": \"entity1\", \"relationship\": \"relationship_type\", \"destination\": \"entity2\"}, ...]\n\n"
        "Relationship types should be concise and timeless (e.g., 'knows', 'works_with', 'located_in').",
        user_id ? user_id : "user", entity_list, text);
    
    GV_LLMMessage messages[2];
    messages[0].role = "system";
    messages[0].content = "You are an expert at extracting relationships from text. Return only valid JSON.";
    messages[1].role = "user";
    messages[1].content = prompt;
    
    GV_LLMResponse response;
    int result = llm_generate_response(llm, messages, 2, "{\"type\":\"json_object\"}", &response);
    
    if (result != 0 || response.content == NULL) {
        return -1;
    }
    
    int parse_result = parse_relationships_json(response.content, relationships, relationship_count);
    
    gv_free(response.content);
    return parse_result;
}

int context_graph_extract(GV_ContextGraph *graph,
                             const char *text,
                             const char *user_id,
                             const char *agent_id,
                             const char *run_id,
                             GV_GraphEntity **entities,
                             size_t *entity_count,
                             GV_GraphRelationship **relationships,
                             size_t *relationship_count) {
    /* Note: agent_id and run_id available for future metadata/filtering use */
    (void)agent_id;
    (void)run_id;
    if (graph == NULL || text == NULL || entities == NULL || entity_count == NULL ||
        relationships == NULL || relationship_count == NULL) {
        return -1;
    }
    
    *entities = NULL;
    *entity_count = 0;
    *relationships = NULL;
    *relationship_count = 0;
    
    if (!graph->config.enable_entity_extraction && !graph->config.enable_relationship_extraction) {
        return 0;
    }
    
    GV_LLM *llm = (GV_LLM *)graph->config.llm;
    if (llm == NULL) {
        return -1;
    }
    
    if (graph->config.enable_entity_extraction) {
        if (extract_entities_llm(llm, text, user_id, entities, entity_count) != 0) {
            return -1;
        }
        
        if (*entities != NULL && *entity_count > 0) {
            for (size_t i = 0; i < *entity_count; i++) {
                if (agent_id != NULL) {
                    (*entities)[i].agent_id = gv_dup_cstr(agent_id);
                }
                if (run_id != NULL) {
                    (*entities)[i].run_id = gv_dup_cstr(run_id);
                }
            }
        }
        
        if (*entities != NULL && *entity_count > 0) {
            GV_EmbeddingService *embedding_service = (GV_EmbeddingService *)graph->config.embedding_service;
            if (embedding_service != NULL) {
                const char **texts = (const char **)gv_alloc(*entity_count * sizeof(const char *));
                if (texts != NULL) {
                    for (size_t i = 0; i < *entity_count; i++) {
                        texts[i] = ((*entities)[i].embedding == NULL && (*entities)[i].name != NULL) 
                                  ? (*entities)[i].name : NULL;
                    }
                    
                    size_t *embedding_dims = NULL;
                    float **embeddings = NULL;
                    int batch_result = embedding_generate_batch(embedding_service, texts, *entity_count,
                                                                   &embedding_dims, &embeddings);
                    
                    if (embeddings != NULL) {
                        for (size_t i = 0; i < *entity_count; i++) {
                            if (batch_result > 0 && embeddings[i] != NULL && embedding_dims != NULL &&
                                embedding_dims[i] > 0 && (*entities)[i].embedding == NULL) {
                                (*entities)[i].embedding = embeddings[i];
                                (*entities)[i].embedding_dim = embedding_dims[i];
                                cg_note_dim(graph, embedding_dims[i]);
                            } else {
                                gv_free(embeddings[i]);
                            }
                        }
                        gv_free(embeddings);
                    }

                    gv_free(texts);
                    if (embedding_dims) gv_free(embedding_dims);
                }
            } else {
                for (size_t i = 0; i < *entity_count; i++) {
                    if ((*entities)[i].embedding == NULL && (*entities)[i].name != NULL) {
                        (*entities)[i].embedding = cg_embed(graph, (*entities)[i].name, &(*entities)[i].embedding_dim);
                        if ((*entities)[i].embedding == NULL) (*entities)[i].embedding_dim = 0;
                    }
                }
            }
        }
    }
    
    if (graph->config.enable_relationship_extraction && *entity_count > 0) {
        if (extract_relationships_llm(llm, text, user_id, *entities, *entity_count,
                                      relationships, relationship_count) != 0) {
            for (size_t i = 0; i < *entity_count; i++) {
                graph_entity_free(&(*entities)[i]);
            }
            gv_free(*entities);
            *entities = NULL;
            *entity_count = 0;
            return -1;
        }
    }
    
    return 0;
}

/** @brief Parse "<prefix><decimal id>"; 0 when @p s is not of that form. */
static uint64_t cg_parse_id(const char *s, const char *prefix) {
    size_t n = strlen(prefix);
    if (s == NULL || strncmp(s, prefix, n) != 0 || s[n] == '\0') return 0;
    uint64_t id = 0;
    for (const char *p = s + n; *p; p++) {
        if (*p < '0' || *p > '9' || id > (UINT64_MAX - 9) / 10) return 0;
        id = id * 10 + (uint64_t)(*p - '0');
    }
    return id;
}

/** @brief Oldest entity named @p name whose user scope matches @p user_id (NULL on either side matches); 0 if none. */
static uint64_t cg_find_named(const GV_KnowledgeGraph *kg, const char *name, const char *user_id) {
    for (size_t cap = 16;; cap *= 2) {
        uint64_t *ids = (uint64_t *)gv_alloc(cap * sizeof(uint64_t));
        if (ids == NULL) return 0;
        int n = kg_find_entities_by_name(kg, name, ids, cap);
        uint64_t hit = 0;
        for (int i = 0; i < n && hit == 0; i++) {
            const char *owner = kg_get_entity_prop(kg, ids[i], CG_PROP_USER);
            if (user_id == NULL || owner == NULL || strcmp(owner, user_id) == 0) hit = ids[i];
        }
        gv_free(ids);
        if (hit != 0 || n < (int)cap) return hit;
    }
}

/** @brief Resolve "ent_<id>", "ent_<name>" or a bare name to a live entity id. */
static uint64_t cg_resolve(const GV_KnowledgeGraph *kg, const char *ref) {
    if (ref == NULL) return 0;
    uint64_t id = cg_parse_id(ref, ENTITY_ID_PREFIX);
    if (id != 0 && kg_get_entity(kg, id) != NULL) return id;
    size_t plen = strlen(ENTITY_ID_PREFIX);
    if (strncmp(ref, ENTITY_ID_PREFIX, plen) == 0 && ref[plen] != '\0') {
        id = cg_find_named(kg, ref + plen, NULL);
        if (id != 0) return id;
    }
    return cg_find_named(kg, ref, NULL);
}

typedef struct {
    GV_KGHop *hops;
    size_t count;
    size_t cap;
    int failed;
} CG_Hops;

static int cg_hop_collect(const GV_KGHop *hop, void *ctx) {
    CG_Hops *h = (CG_Hops *)ctx;
    if (h->count == h->cap) {
        size_t nc = h->cap ? h->cap * 2 : 16;
        GV_KGHop *t = (GV_KGHop *)gv_realloc(h->hops, nc * sizeof(GV_KGHop));
        if (t == NULL) {
            h->failed = 1;
            return 1;
        }
        h->hops = t;
        h->cap = nc;
    }
    h->hops[h->count++] = *hop;
    return 0;
}

/** @brief Collect the hops of @p id (dir > 0 outgoing, 0 both); predicates stay valid while the graph lock is held. */
static int cg_hops(const GV_KnowledgeGraph *kg, uint64_t id, int dir, CG_Hops *out) {
    out->count = 0;
    out->failed = 0;
    if (kg_for_each_hop(kg, id, dir, NULL, cg_hop_collect, out) < 0 || out->failed) return -1;
    return 0;
}

typedef struct {
    uint64_t object;
    uint64_t relation_id;
} CG_EdgeProbe;

static int cg_edge_probe(const GV_KGHop *hop, void *ctx) {
    CG_EdgeProbe *p = (CG_EdgeProbe *)ctx;
    if (hop->neighbor_id != p->object) return 0;
    p->relation_id = hop->relation_id;
    return 1;
}

/** @brief Bump the mention count and update time of an entity or relation. */
static void cg_touch(GV_KnowledgeGraph *kg, int is_rel, uint64_t id, int64_t now) {
    if (is_rel) {
        int64_t m = kg_get_relation_prop_int64(kg, id, CG_PROP_MENTIONS, 0);
        kg_set_relation_prop_int64(kg, id, CG_PROP_MENTIONS, m + 1);
        kg_set_relation_prop_int64(kg, id, CG_PROP_UPDATED, now);
    } else {
        int64_t m = kg_get_entity_prop_int64(kg, id, CG_PROP_MENTIONS, 0);
        kg_set_entity_prop_int64(kg, id, CG_PROP_MENTIONS, m + 1);
        kg_set_entity_prop_int64(kg, id, CG_PROP_UPDATED, now);
    }
}

/** @brief With no configured dimension, let the first embedding into an empty KG set the indexed dimension. */
static void cg_pin_dimension_wlocked(GV_ContextGraph *graph, size_t dim) {
    GV_KnowledgeGraph *kg = graph->kg;
    if (graph->config.embedding_dimension != 0 || kg->config.embedding_dimension == dim) return;
    kg_lock_write(kg);
    if (kg->g->node_count == 0 && kg->embedding_count == 0) kg->config.embedding_dimension = dim;
    kg_unlock_write(kg);
}

/** @brief Insert @p ent or, when a same-named entity in scope exists, count the mention; caller holds the write lock. */
static void cg_upsert_entity_wlocked(GV_ContextGraph *graph, const GV_GraphEntity *ent,
                                     const float *generated, size_t generated_dim) {
    int64_t now = (int64_t)time(NULL);
    const float *embedding = ent->embedding != NULL && ent->embedding_dim > 0 ? ent->embedding : NULL;
    size_t dim = embedding != NULL ? ent->embedding_dim : 0;
    uint64_t id = cg_find_named(graph->kg, ent->name, ent->user_id);
    if (id != 0) {
        cg_touch(graph->kg, 0, id, now);
        if (embedding != NULL) {
            kg_lock_write(graph->kg);
            KG_EntityExt *x = kg_entity_ext(graph->kg, id);
            if (x != NULL) kg_embedding_set(graph->kg, x, embedding, dim);
            kg_unlock_write(graph->kg);
        }
        return;
    }
    if (embedding == NULL && generated != NULL) {
        embedding = generated;
        dim = generated_dim;
    }
    if (embedding != NULL) cg_pin_dimension_wlocked(graph, dim);
    GV_KnowledgeGraph *kg = graph->kg;
    id = kg_add_entity(kg, ent->name, cg_type_label(ent->entity_type), embedding, dim);
    if (id == 0) return;
    if (ent->user_id != NULL) kg_set_entity_prop(kg, id, CG_PROP_USER, ent->user_id);
    if (ent->agent_id != NULL) kg_set_entity_prop(kg, id, CG_PROP_AGENT, ent->agent_id);
    if (ent->run_id != NULL) kg_set_entity_prop(kg, id, CG_PROP_RUN, ent->run_id);
    kg_set_entity_prop_int64(kg, id, CG_PROP_MENTIONS, 1);
    kg_set_entity_prop_int64(kg, id, CG_PROP_UPDATED, now);
}

int context_graph_add_entities(GV_ContextGraph *graph,
                                  const GV_GraphEntity *entities,
                                  size_t entity_count) {
    if (graph == NULL || entities == NULL) {
        return -1;
    }
    for (size_t i = 0; i < entity_count; i++) {
        const GV_GraphEntity *ent = &entities[i];
        if (ent->name == NULL) {
            continue;
        }
        float *generated = NULL;
        size_t generated_dim = 0;
        if (ent->embedding == NULL || ent->embedding_dim == 0) {
            pthread_rwlock_rdlock(&graph->lock);
            int known = cg_find_named(graph->kg, ent->name, ent->user_id) != 0;
            pthread_rwlock_unlock(&graph->lock);
            if (!known) {
                generated = cg_embed(graph, ent->name, &generated_dim);
            }
        }
        pthread_rwlock_wrlock(&graph->lock);
        cg_upsert_entity_wlocked(graph, ent, generated, generated_dim);
        pthread_rwlock_unlock(&graph->lock);
        gv_free(generated);
    }
    return 0;
}

int context_graph_add_relationships(GV_ContextGraph *graph,
                                      const GV_GraphRelationship *relationships,
                                      size_t relationship_count) {
    if (graph == NULL || relationships == NULL) {
        return -1;
    }
    pthread_rwlock_wrlock(&graph->lock);
    GV_KnowledgeGraph *kg = graph->kg;
    int64_t now = (int64_t)time(NULL);
    for (size_t i = 0; i < relationship_count; i++) {
        const GV_GraphRelationship *rel = &relationships[i];
        const char *type = rel->relationship_type != NULL ? rel->relationship_type : CG_DEFAULT_PREDICATE;
        uint64_t src = cg_resolve(kg, rel->source_entity_id);
        uint64_t dst = cg_resolve(kg, rel->destination_entity_id);
        if (src == 0 || dst == 0) {
            continue;
        }
        CG_EdgeProbe probe = { dst, 0 };
        kg_for_each_hop(kg, src, 1, type, cg_edge_probe, &probe);
        if (probe.relation_id != 0) {
            cg_touch(kg, 1, probe.relation_id, now);
            continue;
        }
        uint64_t rid = kg_add_relation(kg, src, type, dst, 1.0f);
        if (rid != 0) {
            kg_set_relation_prop_int64(kg, rid, CG_PROP_MENTIONS, 1);
            kg_set_relation_prop_int64(kg, rid, CG_PROP_UPDATED, now);
        }
    }
    pthread_rwlock_unlock(&graph->lock);
    return 0;
}

typedef struct {
    uint64_t id;
    float similarity;
} CG_Scored;

static int cg_scored_desc(const void *a, const void *b) {
    float x = ((const CG_Scored *)a)->similarity, y = ((const CG_Scored *)b)->similarity;
    return (x < y) - (x > y);
}

/** @brief Entities ranked by cosine similarity to @p query, best first (caller holds the read lock). */
static int cg_rank(const GV_KnowledgeGraph *kg, const float *query, size_t dim,
                   CG_Scored **out, size_t *out_count) {
    *out = NULL;
    *out_count = 0;
    if (dim == kg->config.embedding_dimension) {
        size_t k = kg->embedding_count;
        if (k == 0) return 0;
        GV_KGSearchResult *res = (GV_KGSearchResult *)gv_calloc(k, sizeof(GV_KGSearchResult));
        CG_Scored *scored = (CG_Scored *)gv_alloc(k * sizeof(CG_Scored));
        int n = res != NULL && scored != NULL ? kg_search_similar(kg, query, dim, k, res) : -1;
        for (int i = 0; i < n; i++) {
            scored[i].id = res[i].entity_id;
            scored[i].similarity = res[i].similarity;
        }
        if (n > 0) kg_free_search_results(res, (size_t)n);
        gv_free(res);
        if (n < 0) {
            gv_free(scored);
            return -1;
        }
        *out = scored;
        *out_count = (size_t)n;
        return 0;
    }
    size_t total = kg->g->node_count;
    if (total == 0) return 0;
    uint64_t *ids = (uint64_t *)gv_alloc(total * sizeof(uint64_t));
    CG_Scored *scored = (CG_Scored *)gv_alloc(total * sizeof(CG_Scored));
    if (ids == NULL || scored == NULL) {
        gv_free(ids);
        gv_free(scored);
        return -1;
    }
    int n = kg_all_entity_ids(kg, ids, total);
    size_t count = 0;
    for (int i = 0; i < n; i++) {
        const GV_KGEntity *e = kg_get_entity(kg, ids[i]);
        if (e != NULL && e->embedding != NULL && e->dimension == dim) {
            scored[count].id = ids[i];
            scored[count].similarity = cosine_similarity(query, e->embedding, dim);
            count++;
        }
    }
    gv_free(ids);
    if (count > 1) qsort(scored, count, sizeof(CG_Scored), cg_scored_desc);
    *out = scored;
    *out_count = count;
    return 0;
}

/** @brief Whether string property @p key of entity @p id equals @p want (NULL @p want matches anything). */
static int cg_prop_is(const GV_KnowledgeGraph *kg, uint64_t id, const char *key, const char *want) {
    if (want == NULL) return 1;
    const char *have = kg_get_entity_prop(kg, id, key);
    return have != NULL && strcmp(have, want) == 0;
}

/** @brief Fill @p r with an owned copy of one (source, type, destination) triple. */
static void cg_emit(GV_GraphQueryResult *r, const char *source, const char *type,
                    const char *destination, float similarity) {
    r->source_name = gv_dup_cstr(source);
    r->relationship_type = gv_dup_cstr(type);
    r->destination_name = gv_dup_cstr(destination);
    r->similarity = similarity;
}

int context_graph_search(GV_ContextGraph *graph,
                             const float *query_embedding,
                             size_t embedding_dim,
                             const char *user_id,
                             const char *agent_id,
                             const char *run_id,
                             GV_GraphQueryResult *results,
                             size_t max_results) {
    if (graph == NULL || query_embedding == NULL || results == NULL) {
        return -1;
    }
    if (max_results == 0 || embedding_dim == 0) {
        return 0;
    }
    pthread_rwlock_rdlock(&graph->lock);
    const GV_KnowledgeGraph *kg = graph->kg;
    CG_Scored *ranked = NULL;
    size_t ranked_count = 0;
    if (cg_rank(kg, query_embedding, embedding_dim, &ranked, &ranked_count) != 0) {
        pthread_rwlock_unlock(&graph->lock);
        return -1;
    }
    size_t count = 0;
    CG_Hops hops = { 0 };
    for (size_t i = 0; i < ranked_count && count < max_results; i++) {
        if ((double)ranked[i].similarity < graph->config.similarity_threshold) {
            break;
        }
        uint64_t id = ranked[i].id;
        if (!cg_prop_is(kg, id, CG_PROP_USER, user_id) || !cg_prop_is(kg, id, CG_PROP_AGENT, agent_id) ||
            !cg_prop_is(kg, id, CG_PROP_RUN, run_id)) {
            continue;
        }
        const GV_KGEntity *source = kg_get_entity(kg, id);
        if (source == NULL || cg_hops(kg, id, 1, &hops) != 0) {
            continue;
        }
        for (size_t j = 0; j < hops.count && count < max_results; j++) {
            const GV_KGEntity *dest = kg_get_entity(kg, hops.hops[j].neighbor_id);
            if (dest != NULL) {
                cg_emit(&results[count++], source->name, hops.hops[j].predicate, dest->name,
                        ranked[i].similarity);
            }
        }
    }
    gv_free(hops.hops);
    gv_free(ranked);
    pthread_rwlock_unlock(&graph->lock);
    return (int)count;
}

int context_graph_get_related(GV_ContextGraph *graph,
                                  const char *entity_id,
                                  size_t max_depth,
                                  GV_GraphQueryResult *results,
                                  size_t max_results) {
    if (graph == NULL || entity_id == NULL || results == NULL) {
        return -1;
    }
    pthread_rwlock_rdlock(&graph->lock);
    const GV_KnowledgeGraph *kg = graph->kg;
    uint64_t start = cg_resolve(kg, entity_id);
    if (start == 0 || max_depth == 0 || max_results == 0) {
        pthread_rwlock_unlock(&graph->lock);
        return 0;
    }
    GV_IdBitmap *visited = gv_id_bitmap_create();
    GV_IdBitmap *emitted = gv_id_bitmap_create();
    uint64_t *frontier = (uint64_t *)gv_alloc(sizeof(uint64_t));
    uint64_t *next = NULL;
    size_t frontier_count = 1, frontier_cap = 1, next_count = 0, next_cap = 0;
    CG_Hops hops = { 0 };
    int rc = 0;
    size_t count = 0;
    if (visited == NULL || emitted == NULL || frontier == NULL || gv_id_bitmap_add(visited, start) < 0) {
        rc = -1;
        goto done;
    }
    frontier[0] = start;
    for (size_t depth = 0; depth < max_depth && frontier_count > 0 && count < max_results; depth++) {
        float similarity = 1.0f / ((float)depth + 1.0f);
        next_count = 0;
        for (size_t f = 0; f < frontier_count && count < max_results; f++) {
            uint64_t id = frontier[f];
            if (cg_hops(kg, id, 0, &hops) != 0) {
                rc = -1;
                goto done;
            }
            for (size_t j = 0; j < hops.count && count < max_results; j++) {
                const GV_KGHop *hop = &hops.hops[j];
                if (!gv_id_bitmap_contains(emitted, hop->relation_id)) {
                    gv_id_bitmap_add(emitted, hop->relation_id);
                    const GV_KGEntity *a = kg_get_entity(kg, hop->outgoing ? id : hop->neighbor_id);
                    const GV_KGEntity *b = kg_get_entity(kg, hop->outgoing ? hop->neighbor_id : id);
                    if (a != NULL && b != NULL) {
                        cg_emit(&results[count++], a->name, hop->predicate, b->name, similarity);
                    }
                }
                if (depth + 1 < max_depth && !gv_id_bitmap_contains(visited, hop->neighbor_id)) {
                    if (next_count == next_cap) {
                        size_t nc = next_cap ? next_cap * 2 : 16;
                        uint64_t *t = (uint64_t *)gv_realloc(next, nc * sizeof(uint64_t));
                        if (t == NULL) {
                            rc = -1;
                            goto done;
                        }
                        next = t;
                        next_cap = nc;
                    }
                    gv_id_bitmap_add(visited, hop->neighbor_id);
                    next[next_count++] = hop->neighbor_id;
                }
            }
        }
        uint64_t *swap = frontier;
        size_t swap_cap = frontier_cap;
        frontier = next;
        frontier_cap = next_cap;
        frontier_count = next_count;
        next = swap;
        next_cap = swap_cap;
    }
done:
    gv_free(hops.hops);
    gv_free(frontier);
    gv_free(next);
    gv_id_bitmap_free(visited);
    gv_id_bitmap_free(emitted);
    pthread_rwlock_unlock(&graph->lock);
    if (rc != 0) {
        for (size_t i = 0; i < count; i++) graph_query_result_free(&results[i]);
        return -1;
    }
    return (int)count;
}

int context_graph_delete_entities(GV_ContextGraph *graph,
                                      const char **entity_ids,
                                      size_t entity_count) {
    if (graph == NULL || entity_ids == NULL) {
        return -1;
    }
    pthread_rwlock_wrlock(&graph->lock);
    for (size_t i = 0; i < entity_count; i++) {
        uint64_t id = cg_parse_id(entity_ids[i], ENTITY_ID_PREFIX);
        if (id != 0) {
            kg_remove_entity(graph->kg, id);
        }
    }
    pthread_rwlock_unlock(&graph->lock);
    return 0;
}

int context_graph_delete_relationships(GV_ContextGraph *graph,
                                          const char **relationship_ids,
                                          size_t relationship_count) {
    if (graph == NULL || relationship_ids == NULL) {
        return -1;
    }
    pthread_rwlock_wrlock(&graph->lock);
    for (size_t i = 0; i < relationship_count; i++) {
        uint64_t id = cg_parse_id(relationship_ids[i], RELATIONSHIP_ID_PREFIX);
        if (id != 0) {
            kg_remove_relation(graph->kg, id);
        }
    }
    pthread_rwlock_unlock(&graph->lock);
    return 0;
}

void graph_entity_free(GV_GraphEntity *entity) {
    if (entity == NULL) {
        return;
    }
    gv_free(entity->entity_id);
    gv_free(entity->name);
    gv_free(entity->embedding);
    gv_free(entity->user_id);
    gv_free(entity->agent_id);
    gv_free(entity->run_id);
    memset(entity, 0, sizeof(GV_GraphEntity));
}

void graph_relationship_free(GV_GraphRelationship *relationship) {
    if (relationship == NULL) {
        return;
    }
    gv_free(relationship->relationship_id);
    gv_free(relationship->source_entity_id);
    gv_free(relationship->destination_entity_id);
    gv_free(relationship->relationship_type);
    memset(relationship, 0, sizeof(GV_GraphRelationship));
}

void graph_query_result_free(GV_GraphQueryResult *result) {
    if (result == NULL) {
        return;
    }
    gv_free(result->source_name);
    gv_free(result->relationship_type);
    gv_free(result->destination_name);
    memset(result, 0, sizeof(GV_GraphQueryResult));
}
