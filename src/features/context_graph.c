#include <stdarg.h>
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
#include "core/log.h"
#include "core/id_bitmap.h"
#include "search/distance.h"
#include "multimodal/embedding.h"
#include "features/json.h"

#define ENTITY_ID_PREFIX "ent_"
#define ENTITY_NAME_PREFIX "name:"
#define RELATIONSHIP_ID_PREFIX "rel_"
#define CG_PROMPT_TEXT_MAX 65536
#define CG_PROMPT_ENTITIES_MAX 16384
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
    if (kg_create_prop_index(graph->kg, CG_PROP_USER) != 0 ||
        kg_create_prop_index(graph->kg, CG_PROP_AGENT) != 0 ||
        kg_create_prop_index(graph->kg, CG_PROP_RUN) != 0) {
        kg_destroy(graph->kg);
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

/** @brief Parse the JSON document in an LLM reply, ignoring any prose or code fence around it. */
static GV_JsonValue *cg_parse_llm_json(const char *reply) {
    const char *obj = strchr(reply, '{'), *arr = strchr(reply, '[');
    const char *start = obj == NULL ? arr : (arr == NULL || obj < arr ? obj : arr);
    if (start == NULL) return NULL;
    const char *end = strrchr(start, *start == '{' ? '}' : ']');
    if (end == NULL) return NULL;
    size_t len = (size_t)(end - start) + 1;
    char *buf = (char *)gv_alloc(len + 1);
    if (buf == NULL) return NULL;
    memcpy(buf, start, len);
    buf[len] = '\0';
    GV_JsonError err;
    GV_JsonValue *root = gv_json_parse(buf, &err);
    gv_free(buf);
    return root;
}

/** @brief Item array of an LLM reply: the bare top-level array, root[@p key], or the first array member of the root object. */
static const GV_JsonValue *cg_json_items(const GV_JsonValue *root, const char *key) {
    if (gv_json_is_array(root)) return root;
    if (!gv_json_is_object(root)) return NULL;
    const GV_JsonValue *v = gv_json_object_get(root, key);
    if (gv_json_is_array(v)) return v;
    for (size_t i = 0; i < gv_json_object_length(root); i++) {
        v = gv_json_object_value_at(root, i);
        if (gv_json_is_array(v)) return v;
    }
    return NULL;
}

/** @brief First non-empty string member of @p item among @p k1 and @p k2. */
static const char *cg_json_str(const GV_JsonValue *item, const char *k1, const char *k2) {
    const char *s = gv_json_get_string(gv_json_object_get(item, k1));
    if ((s == NULL || *s == '\0') && k2 != NULL) s = gv_json_get_string(gv_json_object_get(item, k2));
    return s != NULL && *s != '\0' ? s : NULL;
}

/** @brief "name:<name>" reference for an extracted entity; never parsed as an id. */
static char *cg_entity_ref(const char *name) {
    size_t plen = strlen(ENTITY_NAME_PREFIX), n = strlen(name);
    char *ref = (char *)gv_alloc(plen + n + 1);
    if (ref != NULL) {
        memcpy(ref, ENTITY_NAME_PREFIX, plen);
        memcpy(ref + plen, name, n + 1);
    }
    return ref;
}

static int parse_entities_json(const char *json_response, GV_GraphEntity **entities, size_t *entity_count) {
    if (json_response == NULL || entities == NULL || entity_count == NULL) return -1;
    *entities = NULL;
    *entity_count = 0;
    GV_JsonValue *root = cg_parse_llm_json(json_response);
    const GV_JsonValue *items = root != NULL ? cg_json_items(root, "entities") : NULL;
    if (items == NULL) {
        gv_json_free(root);
        return -1;
    }
    size_t n = gv_json_array_length(items), idx = 0;
    GV_GraphEntity *ents = n ? (GV_GraphEntity *)gv_calloc(n, sizeof(GV_GraphEntity)) : NULL;
    if (n && ents == NULL) {
        gv_json_free(root);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        const GV_JsonValue *item = gv_json_array_get(items, i);
        const char *name = gv_json_is_object(item) ? cg_json_str(item, "entity", "name") : NULL;
        if (name == NULL) continue;
        ents[idx].name = gv_dup_cstr(name);
        if (ents[idx].name == NULL) {
            for (size_t j = 0; j < idx; j++) graph_entity_free(&ents[j]);
            gv_free(ents);
            gv_json_free(root);
            return -1;
        }
        const char *type = cg_json_str(item, "entity_type", "type");
        ents[idx].entity_type = type != NULL ? cg_type_from_label(type) : GV_ENTITY_TYPE_PERSON;
        idx++;
    }
    gv_json_free(root);
    if (idx == 0) {
        gv_free(ents);
        ents = NULL;
    }
    *entities = ents;
    *entity_count = idx;
    return 0;
}

static int parse_relationships_json(const char *json_response, GV_GraphRelationship **relationships, size_t *relationship_count) {
    if (json_response == NULL || relationships == NULL || relationship_count == NULL) return -1;
    *relationships = NULL;
    *relationship_count = 0;
    GV_JsonValue *root = cg_parse_llm_json(json_response);
    const GV_JsonValue *items = root != NULL ? cg_json_items(root, "relationships") : NULL;
    if (items == NULL) {
        gv_json_free(root);
        return -1;
    }
    size_t n = gv_json_array_length(items), idx = 0;
    GV_GraphRelationship *rels = n ? (GV_GraphRelationship *)gv_calloc(n, sizeof(GV_GraphRelationship)) : NULL;
    if (n && rels == NULL) {
        gv_json_free(root);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        const GV_JsonValue *item = gv_json_array_get(items, i);
        if (!gv_json_is_object(item)) continue;
        const char *src = cg_json_str(item, "source", NULL);
        const char *dst = cg_json_str(item, "destination", NULL);
        const char *type = cg_json_str(item, "relationship", "relationship_type");
        if (src == NULL || dst == NULL) continue;
        GV_GraphRelationship *r = &rels[idx];
        r->source_entity_id = cg_entity_ref(src);
        r->destination_entity_id = cg_entity_ref(dst);
        r->relationship_type = type != NULL ? gv_dup_cstr(type) : NULL;
        if (r->source_entity_id == NULL || r->destination_entity_id == NULL ||
            (type != NULL && r->relationship_type == NULL)) {
            for (size_t j = 0; j <= idx; j++) graph_relationship_free(&rels[j]);
            gv_free(rels);
            gv_json_free(root);
            return -1;
        }
        idx++;
    }
    gv_json_free(root);
    if (idx == 0) {
        gv_free(rels);
        rels = NULL;
    }
    *relationships = rels;
    *relationship_count = idx;
    return 0;
}

/** @brief printf into a new string; the caller frees it, NULL on failure. */
__attribute__((format(printf, 1, 2))) static char *cg_format(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    int len = vsnprintf(NULL, 0, fmt, args);
    va_end(args);
    char *out = len >= 0 ? (char *)gv_alloc((size_t)len + 1) : NULL;
    if (out != NULL) {
        va_start(args, fmt);
        vsnprintf(out, (size_t)len + 1, fmt, args);
        va_end(args);
    }
    return out;
}

/** @brief Bytes of @p text that go into a prompt: at most CG_PROMPT_TEXT_MAX, ending between UTF-8 characters. */
static int cg_prompt_text_len(const char *text) {
    size_t len = strlen(text);
    if (len <= CG_PROMPT_TEXT_MAX) return (int)len;
    size_t cut = CG_PROMPT_TEXT_MAX;
    while (cut > CG_PROMPT_TEXT_MAX - 3 && ((unsigned char)text[cut] & 0xC0) == 0x80) cut--;
    GV_LOG_WARN("context graph: extracting from the first %zu of %zu bytes of the text", cut, len);
    return (int)cut;
}

/** @brief Names of @p entities joined by ", ", without those that do not fit in CG_PROMPT_ENTITIES_MAX bytes; the caller frees it, NULL without memory. */
static char *cg_entity_names(const GV_GraphEntity *entities, size_t count) {
    size_t size = 1, pos = 0, left_out = 0;
    for (size_t i = 0; i < count; i++) size += strlen(entities[i].name) + 2;
    if (size > CG_PROMPT_ENTITIES_MAX + 1) size = CG_PROMPT_ENTITIES_MAX + 1;
    char *names = (char *)gv_alloc(size);
    if (names == NULL) return NULL;
    names[0] = '\0';
    for (size_t i = 0; i < count; i++) {
        const char *sep = pos > 0 ? ", " : "";
        if (strlen(sep) + strlen(entities[i].name) >= size - pos) {
            left_out++;
            continue;
        }
        pos += (size_t)snprintf(names + pos, size - pos, "%s%s", sep, entities[i].name);
    }
    if (left_out > 0) GV_LOG_WARN("context graph: %zu of %zu entities left out of the prompt", left_out, count);
    return names;
}

/** @brief JSON reply of @p llm to @p prompt under the system message @p system; the caller frees it, NULL on failure. */
static char *ask_llm(GV_LLM *llm, char *system, char *prompt) {
    GV_LLMMessage messages[2];
    messages[0].role = "system";
    messages[0].content = system;
    messages[1].role = "user";
    messages[1].content = prompt;
    GV_LLMResponse response;
    return llm_generate_response(llm, messages, 2, "json_object", &response) == 0 ? response.content : NULL;
}

static int extract_entities_llm(GV_LLM *llm, const char *text, int text_len, const char *user_id,
                                 GV_GraphEntity **entities, size_t *entity_count) {
    if (llm == NULL || text == NULL || entities == NULL || entity_count == NULL) {
        return -1;
    }
    
    char *prompt = cg_format(
        "You are an expert at extracting entities from text. Extract all entities mentioned in the following text.\n\n"
        "If the text contains self-references like 'I', 'me', 'my', use '%s' as the entity name.\n\n"
        "For each entity, provide:\n"
        "- entity: the entity name\n"
        "- entity_type: one of (person, organization, location, event, object, concept, user)\n\n"
        "Text: %.*s\n\n"
        "Return a JSON object in this format:\n"
        "{\"entities\": [{\"entity\": \"name\", \"entity_type\": \"type\"}, ...]}",
        user_id ? user_id : "user", text_len, text);
    if (prompt == NULL) return -1;

    char *reply = ask_llm(llm, "You are an expert at extracting entities from text. Return only valid JSON.", prompt);
    gv_free(prompt);
    if (reply == NULL) return -1;
    int rc = parse_entities_json(reply, entities, entity_count);
    gv_free(reply);
    return rc;
}

static int extract_relationships_llm(GV_LLM *llm, const char *text, int text_len, const char *user_id,
                                     const GV_GraphEntity *entities, size_t entity_count,
                                     GV_GraphRelationship **relationships, size_t *relationship_count) {
    if (llm == NULL || text == NULL || relationships == NULL || relationship_count == NULL) {
        return -1;
    }
    
    char *entity_list = cg_entity_names(entities, entity_count);
    if (entity_list == NULL) return -1;

    char *prompt = cg_format(
        "You are an expert at extracting relationships between entities from text.\n\n"
        "If the text contains self-references like 'I', 'me', 'my', use '%s' as the source entity.\n\n"
        "Entities mentioned: %s\n\n"
        "Text: %.*s\n\n"
        "Extract relationships between entities. Return a JSON object in this format:\n"
        "{\"relationships\": [{\"source\": \"entity1\", \"relationship\": \"relationship_type\", \"destination\": \"entity2\"}, ...]}\n\n"
        "Relationship types should be concise and timeless (e.g., 'knows', 'works_with', 'located_in').",
        user_id ? user_id : "user", entity_list, text_len, text);
    gv_free(entity_list);
    if (prompt == NULL) return -1;

    char *reply = ask_llm(llm, "You are an expert at extracting relationships from text. Return only valid JSON.", prompt);
    gv_free(prompt);
    if (reply == NULL) return -1;
    int rc = parse_relationships_json(reply, relationships, relationship_count);
    gv_free(reply);
    return rc;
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
    
    int text_len = cg_prompt_text_len(text);
    if (graph->config.enable_entity_extraction) {
        if (extract_entities_llm(llm, text, text_len, user_id, entities, entity_count) != 0) {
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
        if (extract_relationships_llm(llm, text, text_len, user_id, *entities, *entity_count,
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
    kg_lock_read(kg);
    size_t n = kg_name_count_locked(kg, name);
    uint64_t *ids = n ? (uint64_t *)gv_alloc(n * sizeof(uint64_t)) : NULL;
    uint64_t hit = 0;
    if (ids != NULL) {
        n = kg_find_entities_by_name_locked(kg, name, ids, n);
        for (size_t i = 0; i < n && hit == 0; i++) {
            const char *owner = kg_get_entity_prop_locked(kg, ids[i], CG_PROP_USER);
            if (user_id == NULL || owner == NULL || strcmp(owner, user_id) == 0) hit = ids[i];
        }
    }
    kg_unlock_read(kg);
    gv_free(ids);
    return hit;
}

/** @brief Resolve "name:<name>", "ent_<id>", "ent_<name>" or a bare name to a live entity id. */
static uint64_t cg_resolve(const GV_KnowledgeGraph *kg, const char *ref) {
    if (ref == NULL) return 0;
    if (strncmp(ref, ENTITY_NAME_PREFIX, strlen(ENTITY_NAME_PREFIX)) == 0)
        return cg_find_named(kg, ref + strlen(ENTITY_NAME_PREFIX), NULL);
    uint64_t id = cg_parse_id(ref, ENTITY_ID_PREFIX);
    if (id != 0) {
        kg_lock_read(kg);
        int live = kg_get_entity_locked(kg, id) != NULL;
        kg_unlock_read(kg);
        if (live) return id;
    }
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
    if (gv_array_reserve(&h->hops, sizeof(*h->hops), h->count, &h->cap) != 0) {
        h->failed = 1;
        return 1;
    }
    h->hops[h->count++] = *hop;
    return 0;
}

/** @brief Collect the hops of @p id (dir > 0 outgoing, 0 both); caller holds the KG read lock, which keeps predicates valid. */
static int cg_hops(const GV_KnowledgeGraph *kg, uint64_t id, int dir, CG_Hops *out) {
    out->count = 0;
    out->failed = 0;
    if (kg_for_each_hop_locked(kg, id, dir, NULL, cg_hop_collect, out) < 0 || out->failed) return -1;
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
        if (embedding != NULL) (void)kg_set_entity_embedding(graph->kg, id, embedding, dim);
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

/** @brief Best @p k entities by cosine similarity to @p query, best first; *exhausted is set when no further entity could follow. */
static int cg_rank(const GV_KnowledgeGraph *kg, const float *query, size_t dim, size_t k,
                   CG_Scored **out, size_t *out_count, int *exhausted) {
    *out = NULL;
    *out_count = 0;
    *exhausted = 1;
    kg_lock_read(kg);
    size_t indexed_dim = kg->config.embedding_dimension, pool = kg->embedding_count;
    kg_unlock_read(kg);
    if (dim == indexed_dim) {
        if (pool == 0) return 0;
        if (k > pool) k = pool;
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
        *exhausted = (size_t)n < k || k >= pool;
        return 0;
    }
    kg_lock_read(kg);
    size_t total = kg_entity_count_locked(kg);
    uint64_t *ids = total ? (uint64_t *)gv_alloc(total * sizeof(uint64_t)) : NULL;
    CG_Scored *scored = total ? (CG_Scored *)gv_alloc(total * sizeof(CG_Scored)) : NULL;
    if (total && (ids == NULL || scored == NULL)) {
        kg_unlock_read(kg);
        gv_free(ids);
        gv_free(scored);
        return -1;
    }
    size_t n = total ? kg_all_entity_ids_locked(kg, ids, total) : 0, count = 0;
    for (size_t i = 0; i < n; i++) {
        const GV_KGEntity *e = kg_get_entity_locked(kg, ids[i]);
        if (e != NULL && e->embedding != NULL && e->dimension == dim) {
            scored[count].id = ids[i];
            scored[count].similarity = cosine_similarity(query, e->embedding, dim);
            count++;
        }
    }
    kg_unlock_read(kg);
    gv_free(ids);
    if (count > 1) qsort(scored, count, sizeof(CG_Scored), cg_scored_desc);
    *out = scored;
    *out_count = count;
    return 0;
}

/** @brief Whether string property @p key of entity @p id equals @p want (NULL @p want matches anything); caller holds the KG read lock. */
static int cg_prop_is(const GV_KnowledgeGraph *kg, uint64_t id, const char *key, const char *want) {
    if (want == NULL) return 1;
    const char *have = kg_get_entity_prop_locked(kg, id, key);
    return have != NULL && strcmp(have, want) == 0;
}

/** @brief Ids whose indexed scope properties match every provided filter; -1 on OOM or a missing index. Caller holds the KG read lock. */
static int cg_scope_ids(const GV_KnowledgeGraph *kg, const char *user_id, const char *agent_id,
                        const char *run_id, uint64_t **out_ids, size_t *out_n) {
    const char *keys[3] = { CG_PROP_USER, CG_PROP_AGENT, CG_PROP_RUN };
    const char *vals[3] = { user_id, agent_id, run_id };
    long best = -1;
    int pick = -1;
    *out_ids = NULL;
    *out_n = 0;
    for (int i = 0; i < 3; i++) {
        if (vals[i] == NULL) continue;
        long c = kg_prop_index_count_locked(kg, keys[i], vals[i]);
        if (c < 0) return -1;
        if (pick < 0 || c < best) {
            best = c;
            pick = i;
        }
    }
    if (pick < 0) return -1;
    if (best == 0) return 0;
    uint64_t *ids = (uint64_t *)gv_alloc((size_t)best * sizeof(uint64_t));
    if (ids == NULL) return -1;
    size_t n = kg_find_entities_by_prop_locked(kg, keys[pick], vals[pick], ids, (size_t)best);
    size_t kept = 0;
    for (size_t i = 0; i < n; i++) {
        if (cg_prop_is(kg, ids[i], CG_PROP_USER, user_id) &&
            cg_prop_is(kg, ids[i], CG_PROP_AGENT, agent_id) &&
            cg_prop_is(kg, ids[i], CG_PROP_RUN, run_id))
            ids[kept++] = ids[i];
    }
    *out_ids = ids;
    *out_n = kept;
    return 0;
}

/** @brief Whether scoring the scoped set beats the global top-k path. */
static int cg_scope_fast(const GV_KnowledgeGraph *kg, const char *user_id, const char *agent_id,
                         const char *run_id) {
    const char *vals[3] = { user_id, agent_id, run_id };
    const char *keys[3] = { CG_PROP_USER, CG_PROP_AGENT, CG_PROP_RUN };
    long best = -1;
    kg_lock_read(kg);
    size_t nemb = kg->embedding_count;
    for (int i = 0; i < 3; i++) {
        if (vals[i] == NULL) continue;
        long c = kg_prop_index_count_locked(kg, keys[i], vals[i]);
        if (c < 0) {
            kg_unlock_read(kg);
            return 0;
        }
        if (best < 0 || c < best) best = c;
    }
    kg_unlock_read(kg);
    return best >= 0 && (best <= 256 || (nemb > 0 && (size_t)best * 8 <= nemb));
}

/** @brief Nonzero when two ranked scoped scores are equal, so tie order must follow the global ranker. */
static int cg_scores_tied(const CG_Scored *scored, size_t n) {
    for (size_t i = 1; i < n; i++)
        if (scored[i].similarity == scored[i - 1].similarity) return 1;
    return 0;
}

/** @brief Rank scoped entities by cosine similarity to @p query; 0, or -1 on error or a missing index. */
static int cg_rank_scoped(const GV_KnowledgeGraph *kg, const float *query, size_t dim,
                          const char *user_id, const char *agent_id, const char *run_id,
                          CG_Scored **out, size_t *out_count) {
    *out = NULL;
    *out_count = 0;
    kg_lock_read(kg);
    uint64_t *ids = NULL;
    size_t n = 0;
    if (cg_scope_ids(kg, user_id, agent_id, run_id, &ids, &n) != 0) {
        kg_unlock_read(kg);
        return -1;
    }
    CG_Scored *scored = n ? (CG_Scored *)gv_alloc(n * sizeof(CG_Scored)) : NULL;
    if (n && scored == NULL) {
        kg_unlock_read(kg);
        gv_free(ids);
        return -1;
    }
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        const GV_KGEntity *e = kg_get_entity_locked(kg, ids[i]);
        if (e != NULL && e->embedding != NULL && e->dimension == dim) {
            scored[count].id = ids[i];
            scored[count].similarity = cosine_similarity(query, e->embedding, dim);
            count++;
        }
    }
    kg_unlock_read(kg);
    gv_free(ids);
    if (count > 1) qsort(scored, count, sizeof(CG_Scored), cg_scored_desc);
    *out = scored;
    *out_count = count;
    return 0;
}

/** @brief Fill @p r with an owned copy of one (source, type, destination) triple. */
static void cg_emit(GV_GraphQueryResult *r, const char *source, const char *type,
                    const char *destination, float similarity) {
    r->source_name = gv_dup_cstr(source);
    r->relationship_type = gv_dup_cstr(type);
    r->destination_name = gv_dup_cstr(destination);
    r->similarity = similarity;
}

/** @brief Emit triples of the ranked entities that pass the scope filter; *more is set when ranking deeper could add results. */
static size_t cg_emit_ranked(const GV_ContextGraph *graph, const CG_Scored *ranked, size_t ranked_count,
                             const char *user_id, const char *agent_id, const char *run_id,
                             GV_GraphQueryResult *results, size_t max_results, CG_Hops *hops,
                             int *more) {
    const GV_KnowledgeGraph *kg = graph->kg;
    size_t count = 0;
    *more = 1;
    kg_lock_read(kg);
    for (size_t i = 0; i < ranked_count && count < max_results; i++) {
        if ((double)ranked[i].similarity < graph->config.similarity_threshold) {
            *more = 0;
            break;
        }
        uint64_t id = ranked[i].id;
        if (!cg_prop_is(kg, id, CG_PROP_USER, user_id) || !cg_prop_is(kg, id, CG_PROP_AGENT, agent_id) ||
            !cg_prop_is(kg, id, CG_PROP_RUN, run_id)) {
            continue;
        }
        const GV_KGEntity *source = kg_get_entity_locked(kg, id);
        if (source == NULL || cg_hops(kg, id, 1, hops) != 0) {
            continue;
        }
        for (size_t j = 0; j < hops->count && count < max_results; j++) {
            const GV_KGEntity *dest = kg_get_entity_locked(kg, hops->hops[j].neighbor_id);
            if (dest != NULL) {
                cg_emit(&results[count++], source->name, hops->hops[j].predicate, dest->name,
                        ranked[i].similarity);
            }
        }
    }
    kg_unlock_read(kg);
    if (count >= max_results) *more = 0;
    return count;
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
    CG_Hops hops = { 0 };
    size_t count = 0;
    int rc = 0;
    int scoped = 0;
    if ((user_id != NULL || agent_id != NULL || run_id != NULL) &&
        cg_scope_fast(graph->kg, user_id, agent_id, run_id)) {
        CG_Scored *ranked = NULL;
        size_t ranked_count = 0;
        int more = 0;
        if (cg_rank_scoped(graph->kg, query_embedding, embedding_dim, user_id, agent_id, run_id,
                           &ranked, &ranked_count) == 0 &&
            !cg_scores_tied(ranked, ranked_count)) {
            count = cg_emit_ranked(graph, ranked, ranked_count, user_id, agent_id, run_id,
                                   results, max_results, &hops, &more);
            (void)more;
            scoped = 1;
        }
        gv_free(ranked);
    }
    if (!scoped) {
        size_t want = max_results > SIZE_MAX / 4 ? SIZE_MAX : max_results * 4;
        if (want < 32) want = 32;
        for (;;) {
            CG_Scored *ranked = NULL;
            size_t ranked_count = 0;
            int exhausted = 1, more = 0;
            if (cg_rank(graph->kg, query_embedding, embedding_dim, want, &ranked, &ranked_count,
                        &exhausted) != 0) {
                rc = -1;
                break;
            }
            count = cg_emit_ranked(graph, ranked, ranked_count, user_id, agent_id, run_id,
                                   results, max_results, &hops, &more);
            gv_free(ranked);
            if (!more || exhausted || want > SIZE_MAX / 4) break;
            for (size_t i = 0; i < count; i++) graph_query_result_free(&results[i]);
            count = 0;
            want *= 4;
        }
    }
    gv_free(hops.hops);
    pthread_rwlock_unlock(&graph->lock);
    return rc != 0 ? -1 : (int)count;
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
    kg_lock_read(kg);
    uint64_t start = cg_resolve(kg, entity_id);
    if (start == 0 || max_depth == 0 || max_results == 0) {
        kg_unlock_read(kg);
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
                    const GV_KGEntity *a = kg_get_entity_locked(kg, hop->outgoing ? id : hop->neighbor_id);
                    const GV_KGEntity *b = kg_get_entity_locked(kg, hop->outgoing ? hop->neighbor_id : id);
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
    kg_unlock_read(kg);
    pthread_rwlock_unlock(&graph->lock);
    if (rc != 0) {
        for (size_t i = 0; i < count; i++) graph_query_result_free(&results[i]);
        return -1;
    }
    return (int)count;
}

/** @brief Remove every id of @p ids that carries @p prefix through @p remove_id, under the graph lock. */
static int cg_delete_ids(GV_ContextGraph *graph, const char **ids, size_t count, const char *prefix,
                         int (*remove_id)(GV_KnowledgeGraph *, uint64_t)) {
    if (graph == NULL || ids == NULL) return -1;
    pthread_rwlock_wrlock(&graph->lock);
    for (size_t i = 0; i < count; i++) {
        uint64_t id = cg_parse_id(ids[i], prefix);
        if (id != 0) remove_id(graph->kg, id);
    }
    pthread_rwlock_unlock(&graph->lock);
    return 0;
}

int context_graph_delete_entities(GV_ContextGraph *graph,
                                      const char **entity_ids,
                                      size_t entity_count) {
    return cg_delete_ids(graph, entity_ids, entity_count, ENTITY_ID_PREFIX, kg_remove_entity);
}

int context_graph_delete_relationships(GV_ContextGraph *graph,
                                          const char **relationship_ids,
                                          size_t relationship_count) {
    return cg_delete_ids(graph, relationship_ids, relationship_count, RELATIONSHIP_ID_PREFIX,
                         kg_remove_relation);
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
