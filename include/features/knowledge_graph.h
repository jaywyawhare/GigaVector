/**
 * @file knowledge_graph.h
 * @brief Knowledge graph layer combining graph structure, vector embeddings,
 *        and a triple store (Subject-Predicate-Object) for semantic reasoning.
 *
 * The knowledge graph provides:
 *  - Entity and relation management with property bags
 *  - SPO triple-pattern queries with wildcard support
 *  - Cosine-similarity semantic search over entity embeddings
 *  - Entity resolution / deduplication
 *  - Link prediction via embedding similarity + structural patterns
 *  - BFS traversal, shortest-path, and subgraph extraction
 *  - Hybrid (vector + graph) search
 *  - Degree-centrality analytics
 *  - Persistence through the graph-DB snapshot/WAL (magic "GVGR")
 */

#ifndef GIGAVECTOR_GV_KNOWLEDGE_GRAPH_H
#define GIGAVECTOR_GV_KNOWLEDGE_GRAPH_H

#include <stddef.h>
#include <stdint.h>

#include "core/id_bitmap.h"
#include "core/prop_value.h"
#include "features/graph_db.h"
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_KnowledgeGraph GV_KnowledgeGraph;
struct GV_Database;

/**
 * @brief Key-value property node (singly-linked list); the graph-DB property type.
 */
typedef GV_GraphProp GV_KGProp;

/**
 * @brief Key/value pair for bulk property assignment (input only, not owned).
 */
typedef struct {
    const char *key;                /**< Property key; must be non-NULL. */
    const char *value;              /**< Property value; must be non-NULL. */
} GV_KGPropKV;

typedef struct {
    uint64_t entity_id;             /**< Unique entity identifier (graph node id). */
    char *name;                     /**< Human-readable name. */
    char *type;                     /**< Entity type (e.g. "Person", "Organization"). */
    float *embedding;               /**< Optional embedding vector (NULL if absent). */
    size_t dimension;               /**< Embedding dimension (0 when no embedding). */
    GV_KGProp *properties;          /**< Linked list of key-value properties. */
    size_t prop_count;              /**< Number of properties. */
    uint64_t created_at;            /**< Creation timestamp (epoch seconds). */
    float confidence;               /**< Extraction confidence (0.0 - 1.0). */
} GV_KGEntity;

/**
 * @brief Directed relation between two entities (triple edge).
 */
typedef struct {
    uint64_t relation_id;           /**< Unique relation identifier. */
    uint64_t subject_id;            /**< Source entity ID. */
    uint64_t object_id;             /**< Target entity ID. */
    char *predicate;                /**< Relation label (e.g. "works_at"). */
    float weight;                   /**< Strength / confidence of the relation. */
    GV_KGProp *properties;          /**< Linked list of key-value properties. */
    uint64_t created_at;            /**< Creation timestamp (epoch seconds). */
} GV_KGRelation;

/**
 * @brief Materialised triple returned by SPO queries.
 */
typedef struct {
    uint64_t subject_id;            /**< Subject entity ID. */
    char *subject_name;             /**< Subject entity name (heap-allocated). */
    char *predicate;                /**< Predicate label (heap-allocated). */
    uint64_t object_id;             /**< Object entity ID. */
    char *object_name;              /**< Object entity name (heap-allocated). */
    float score;                    /**< Relevance / confidence score. */
} GV_KGTriple;

typedef struct {
    size_t entity_bucket_count;     /**< Entity hash-table buckets (default 4096). */
    size_t relation_bucket_count;   /**< Relation hash-table buckets (default 8192). */
    size_t embedding_dimension;     /**< Embedding vector dimension (default 128, 0 disables). */
    float similarity_threshold;     /**< Cosine threshold for entity dedup (default 0.7). */
    float link_prediction_threshold;/**< Threshold for link prediction (default 0.8). */
    size_t max_entities;            /**< Hard cap on entity count (default 1000000). */
} GV_KGConfig;

typedef struct {
    uint64_t *entity_ids;           /**< Array of entity IDs in the subgraph. */
    size_t entity_count;            /**< Number of entities. */
    uint64_t *relation_ids;         /**< Array of relation IDs in the subgraph. */
    size_t relation_count;          /**< Number of relations. */
} GV_KGSubgraph;

typedef struct {
    uint64_t entity_id;             /**< Matched entity ID. */
    char *name;                     /**< Entity name (heap-allocated). */
    char *type;                     /**< Entity type (heap-allocated). */
    float similarity;               /**< Cosine similarity to query. */
} GV_KGSearchResult;

/**
 * @brief Predicted (or duplicate-candidate) link between two entities.
 */
typedef struct {
    uint64_t entity_a;              /**< First entity ID. */
    uint64_t entity_b;              /**< Second entity ID. */
    char *predicted_predicate;      /**< Predicted predicate label (heap-allocated). */
    float confidence;               /**< Prediction confidence. */
} GV_KGLinkPrediction;

typedef struct {
    size_t entity_count;            /**< Total entities. */
    size_t relation_count;          /**< Total relations. */
    size_t triple_count;            /**< Total triples (== relation_count). */
    size_t type_count;              /**< Distinct entity types. */
    size_t predicate_count;         /**< Distinct predicate labels. */
    size_t embedding_count;         /**< Entities that carry embeddings. */
} GV_KGStats;

/**
 * @brief Initialise a configuration struct with default values.
 *
 * @param config  Configuration to initialise; must be non-NULL.
 */
void kg_config_init(GV_KGConfig *config);

/**
 * @brief Create a new knowledge graph.
 *
 * @param config  Configuration; NULL uses defaults.
 * @return Opaque handle, or NULL on allocation failure.
 */
GV_KnowledgeGraph *kg_create(const GV_KGConfig *config);

/**
 * @brief Destroy a knowledge graph and free all resources.
 *
 * @param kg  Knowledge graph to destroy; safe to call with NULL.
 */
void kg_destroy(GV_KnowledgeGraph *kg);

/**
 * @brief Add an entity to the knowledge graph.
 *
 * @param kg         Knowledge graph handle.
 * @param name       Entity name; must be non-NULL.
 * @param type       Entity type string; must be non-NULL.
 * @param embedding  Optional embedding vector (NULL to skip).
 * @param dimension  Dimension of the embedding (ignored when embedding is NULL).
 * @return Assigned entity_id (>0), or 0 on failure.
 */
uint64_t kg_add_entity(GV_KnowledgeGraph *kg, const char *name,
                           const char *type, const float *embedding,
                           size_t dimension);

/**
 * @brief Replace an entity's embedding (WAL-logged, reindexed, mirrored to the vector DB).
 * @return 0 on success, -1 when the entity is missing or the dimension differs.
 */
int kg_set_entity_embedding(GV_KnowledgeGraph *kg, uint64_t entity_id, const float *embedding,
                            size_t dimension);

/**
 * @brief Remove an entity and cascade-delete its relations.
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Entity to remove.
 * @return 0 on success, -1 on failure (not found or NULL kg).
 */
int kg_remove_entity(GV_KnowledgeGraph *kg, uint64_t entity_id);

/**
 * @brief Look up an entity by ID.
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Entity identifier.
 * @return Pointer to internal entity (do NOT free), or NULL if not found.
 */
const GV_KGEntity *kg_get_entity(const GV_KnowledgeGraph *kg,
                                     uint64_t entity_id);

/** @brief Deep copy of entity @p id into @p out (free with kg_entity_free_copy); 0 on success. */
int kg_get_entity_copy(GV_KnowledgeGraph *kg, uint64_t id, GV_KGEntity *out);

/** @brief Release the heap members of an entity filled by kg_get_entity_copy and zero it. */
void kg_entity_free_copy(GV_KGEntity *e);

/** @brief Owned copy of string property @p key of entity @p id, or NULL if missing or not a string. */
char *kg_get_entity_prop_copy(GV_KnowledgeGraph *kg, uint64_t id, const char *key);

/**
 * @brief Set (or overwrite) a property on an entity; setting "name" renames it.
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Target entity.
 * @param key        Property key; must be non-NULL.
 * @param value      Property value; must be non-NULL.
 * @return 0 on success, -1 on failure.
 */
int kg_set_entity_prop(GV_KnowledgeGraph *kg, uint64_t entity_id,
                           const char *key, const char *value);

/**
 * @brief Get the value of an entity property.
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Target entity.
 * @param key        Property key.
 * @return Property value (internal pointer, do NOT free), or NULL if missing.
 */
const char *kg_get_entity_prop(const GV_KnowledgeGraph *kg,
                                   uint64_t entity_id, const char *key);

/**
 * @brief Delete a property from an entity (WAL-logged); "name" cannot be removed.
 *
 * @return 0 if the property was removed, -1 if missing or on error.
 */
int kg_remove_entity_prop(GV_KnowledgeGraph *kg, uint64_t entity_id,
                          const char *key);

/**
 * @brief Delete a property from a relation (WAL-logged).
 *
 * Deleting "chunk_id" also drops the relation from the chunk index.
 *
 * @return 0 if the property was removed, -1 if missing or on error.
 */
int kg_remove_relation_prop(GV_KnowledgeGraph *kg, uint64_t relation_id,
                            const char *key);

/**
 * @brief Set an entity property as int64 (WAL-logged).
 *
 * @return 0 on success, -1 on error.
 */
int kg_set_entity_prop_int64(GV_KnowledgeGraph *kg, uint64_t entity_id,
                              const char *key, int64_t value);

/**
 * @brief Set an entity property as float64 (WAL-logged).
 *
 * @return 0 on success, -1 on error.
 */
int kg_set_entity_prop_float64(GV_KnowledgeGraph *kg, uint64_t entity_id,
                                const char *key, double value);

/**
 * @brief Set an entity property as bool (WAL-logged).
 *
 * @return 0 on success, -1 on error.
 */
int kg_set_entity_prop_bool(GV_KnowledgeGraph *kg, uint64_t entity_id,
                             const char *key, int value);

/**
 * @brief Set a relation property as int64 (WAL-logged).
 *
 * @return 0 on success, -1 on error.
 */
int kg_set_relation_prop_int64(GV_KnowledgeGraph *kg, uint64_t relation_id,
                                const char *key, int64_t value);

/**
 * @brief Set a relation property as float64 (WAL-logged).
 *
 * @return 0 on success, -1 on error.
 */
int kg_set_relation_prop_float64(GV_KnowledgeGraph *kg, uint64_t relation_id,
                                  const char *key, double value);

/**
 * @brief Set a relation property as bool (WAL-logged).
 *
 * @return 0 on success, -1 on error.
 */
int kg_set_relation_prop_bool(GV_KnowledgeGraph *kg, uint64_t relation_id,
                               const char *key, int value);

/**
 * @brief Get an entity property as int64.
 *
 * @param fallback Value returned when property is missing or wrong type.
 * @return Property value, or fallback.
 */
int64_t kg_get_entity_prop_int64(const GV_KnowledgeGraph *kg,
                                  uint64_t entity_id, const char *key,
                                  int64_t fallback);

/**
 * @brief Get an entity property as float64.
 *
 * @param fallback Value returned when property is missing or wrong type.
 * @return Property value, or fallback.
 */
double kg_get_entity_prop_float64(const GV_KnowledgeGraph *kg,
                                   uint64_t entity_id, const char *key,
                                   double fallback);

/**
 * @brief Get an entity property as int (bool).
 *
 * @param fallback Value returned when property is missing or wrong type.
 * @return Property value, or fallback.
 */
int kg_get_entity_prop_bool(const GV_KnowledgeGraph *kg,
                             uint64_t entity_id, const char *key,
                             int fallback);

/**
 * @brief Get a relation property as int64.
 *
 * @param fallback Value returned when property is missing or wrong type.
 * @return Property value, or fallback.
 */
int64_t kg_get_relation_prop_int64(const GV_KnowledgeGraph *kg,
                                    uint64_t relation_id, const char *key,
                                    int64_t fallback);

/**
 * @brief Get a relation property as float64.
 *
 * @param fallback Value returned when property is missing or wrong type.
 * @return Property value, or fallback.
 */
double kg_get_relation_prop_float64(const GV_KnowledgeGraph *kg,
                                     uint64_t relation_id, const char *key,
                                     double fallback);

/**
 * @brief Get a relation property as int (bool).
 *
 * @param fallback Value returned when property is missing or wrong type.
 * @return Property value, or fallback.
 */
int kg_get_relation_prop_bool(const GV_KnowledgeGraph *kg,
                               uint64_t relation_id, const char *key,
                               int fallback);

/**
 * @brief Find entities matching a given type.
 *
 * @param kg         Knowledge graph handle.
 * @param type       Entity type to match.
 * @param out_ids    Output array for matching entity IDs.
 * @param max_count  Capacity of out_ids.
 * @return Number of matches written, or -1 on error.
 */
int kg_find_entities_by_type(const GV_KnowledgeGraph *kg, const char *type,
                                 uint64_t *out_ids, size_t max_count);

/**
 * @brief Find entities by exact name match.
 *
 * @param kg         Knowledge graph handle.
 * @param name       Name to match.
 * @param out_ids    Output array for matching entity IDs.
 * @param max_count  Capacity of out_ids.
 * @return Number of matches written, or -1 on error.
 */
int kg_find_entities_by_name(const GV_KnowledgeGraph *kg, const char *name,
                                 uint64_t *out_ids, size_t max_count);

/**
 * @brief Add a directed relation (triple) between two entities.
 *
 * @param kg         Knowledge graph handle.
 * @param subject    Subject (source) entity ID; must exist.
 * @param predicate  Predicate label; must be non-NULL.
 * @param object     Object (target) entity ID; must exist.
 * @param weight     Relation weight / confidence.
 * @return Assigned relation_id (>0), or 0 on failure.
 */
uint64_t kg_add_relation(GV_KnowledgeGraph *kg, uint64_t subject,
                             const char *predicate, uint64_t object,
                             float weight);

/**
 * @brief Remove a relation by ID.
 *
 * @param kg          Knowledge graph handle.
 * @param relation_id Relation to remove.
 * @return 0 on success, -1 on failure.
 */
int kg_remove_relation(GV_KnowledgeGraph *kg, uint64_t relation_id);

/**
 * @brief Look up a relation by ID.
 *
 * @param kg          Knowledge graph handle.
 * @param relation_id Relation identifier.
 * @return Pointer to internal relation (do NOT free), or NULL if not found.
 */
const GV_KGRelation *kg_get_relation(const GV_KnowledgeGraph *kg,
                                         uint64_t relation_id);

/** @brief Deep copy of relation @p id into @p out (free with kg_relation_free_copy); 0 on success. */
int kg_get_relation_copy(GV_KnowledgeGraph *kg, uint64_t id, GV_KGRelation *out);

/** @brief Release the heap members of a relation filled by kg_get_relation_copy and zero it. */
void kg_relation_free_copy(GV_KGRelation *r);

/**
 * @brief Set (or overwrite) a property on a relation.
 *
 * @param kg          Knowledge graph handle.
 * @param relation_id Target relation.
 * @param key         Property key; must be non-NULL.
 * @param value       Property value; must be non-NULL.
 * @return 0 on success, -1 on failure.
 */
int kg_set_relation_prop(GV_KnowledgeGraph *kg, uint64_t relation_id,
                             const char *key, const char *value);

/**
 * @brief Query triples using an SPO pattern.  Pass NULL for any parameter to
 *        treat it as a wildcard.
 *
 * @param kg         Knowledge graph handle.
 * @param subject    Pointer to subject ID filter (NULL = wildcard).
 * @param predicate  Predicate string filter (NULL = wildcard).
 * @param object     Pointer to object ID filter (NULL = wildcard).
 * @param out        Output array for matching triples.
 * @param max_count  Capacity of out.
 * @return Number of triples written, or -1 on error.
 */
int kg_query_triples(const GV_KnowledgeGraph *kg, const uint64_t *subject,
                         const char *predicate, const uint64_t *object,
                         GV_KGTriple *out, size_t max_count);

/**
 * @brief Free an array of triples returned by kg_query_triples.
 *
 * @param triples  Array to free; safe to call with NULL.
 * @param count    Number of elements.
 */
void kg_free_triples(GV_KGTriple *triples, size_t count);

/**
 * @brief Find the k most similar entities by cosine similarity.
 *
 * @param kg              Knowledge graph handle.
 * @param query_embedding Query vector.
 * @param dimension       Query dimension (must match config).
 * @param k               Maximum results to return.
 * @param results         Output array (pre-allocated, at least k elements).
 * @return Number of results written, or -1 on error.
 */
int kg_search_similar(const GV_KnowledgeGraph *kg,
                          const float *query_embedding, size_t dimension,
                          size_t k, GV_KGSearchResult *results);

/**
 * @brief Combined name + embedding search.
 *
 * @param kg              Knowledge graph handle.
 * @param text            Text to match against entity names.
 * @param text_embedding  Embedding of the text (may be NULL).
 * @param dimension       Embedding dimension.
 * @param k               Maximum results.
 * @param results         Output array.
 * @return Number of results written, or -1 on error.
 */
int kg_search_by_text(const GV_KnowledgeGraph *kg, const char *text,
                          const float *text_embedding, size_t dimension,
                          size_t k, GV_KGSearchResult *results);

/**
 * @brief Free an array of search results.
 *
 * @param results  Array to free; safe to call with NULL.
 * @param count    Number of elements.
 */
void kg_free_search_results(GV_KGSearchResult *results, size_t count);

/**
 * @brief Resolve an entity: find an existing match or create a new one.
 *
 * Returns the full 64-bit entity_id. Entity IDs start at 1, so 0 is
 * reserved as the "error"/"not found" sentinel. Prefer this over
 * kg_resolve_entity() which narrows the id to int.
 *
 * @param kg         Knowledge graph handle.
 * @param name       Entity name.
 * @param type       Entity type.
 * @param embedding  Optional embedding (NULL to skip similarity check).
 * @param dimension  Embedding dimension.
 * @return entity_id of the resolved (existing or newly created) entity, or 0 on error.
 */
uint64_t kg_resolve_entity_id(GV_KnowledgeGraph *kg, const char *name,
                          const char *type, const float *embedding,
                          size_t dimension);

/**
 * @brief Resolve an entity, returning the id narrowed to int (legacy API).
 *
 * An id that does not fit becomes INT_MAX; new code should call kg_resolve_entity_id().
 *
 * @param kg         Knowledge graph handle.
 * @param name       Entity name.
 * @param type       Entity type.
 * @param embedding  Optional embedding (NULL to skip similarity check).
 * @param dimension  Embedding dimension.
 * @return entity_id clamped to [0, INT_MAX], or 0 on error.
 */
int kg_resolve_entity(GV_KnowledgeGraph *kg, const char *name,
                          const char *type, const float *embedding,
                          size_t dimension);

/**
 * @brief Find potential duplicate entities by embedding similarity.
 *
 * @param kg         Knowledge graph handle.
 * @param threshold  Cosine similarity threshold for duplicates.
 * @param out        Output array for duplicate pairs.
 * @param max_count  Capacity of out.
 * @return Number of pairs written, or -1 on error.
 */
int kg_find_duplicates(const GV_KnowledgeGraph *kg, float threshold,
                           GV_KGLinkPrediction *out, size_t max_count);

/**
 * @brief Merge two entities: move relations, copy properties, delete donor.
 *
 * @param kg        Knowledge graph handle.
 * @param keep_id   Entity to keep.
 * @param merge_id  Entity to merge into keep_id (will be deleted).
 * @return 0 on success, -1 on failure.
 */
int kg_merge_entities(GV_KnowledgeGraph *kg, uint64_t keep_id,
                          uint64_t merge_id);

/**
 * @brief Predict missing links for an entity.
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Source entity.
 * @param k          Maximum predictions.
 * @param results    Output array.
 * @return Number of predictions written, or -1 on error.
 */
int kg_predict_links(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                         size_t k, GV_KGLinkPrediction *results);

/**
 * @brief Get immediate neighbours of an entity (outgoing + incoming).
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Centre entity.
 * @param out_ids    Output array for neighbour IDs.
 * @param max_count  Capacity of out_ids.
 * @return Number of neighbours written, or -1 on error.
 */
int kg_get_neighbors(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                         uint64_t *out_ids, size_t max_count);

/**
 * @brief Roaring-bitmap set of relation IDs for a predicate (Dgraph-style
 *        typed posting). Returns a new owned GV_IdBitmap (free with
 *        gv_id_bitmap_free), or NULL on error; empty if the predicate is unused.
 *        Compose several with gv_id_bitmap_and / gv_id_bitmap_or for typed joins.
 */
GV_IdBitmap *kg_predicate_relation_set(const GV_KnowledgeGraph *kg, const char *predicate);

/**
 * @brief Roaring-bitmap set of neighbour entity IDs of an entity.
 * @param direction 0 = outgoing, 1 = incoming, 2 = both.
 * @return New owned GV_IdBitmap (free with gv_id_bitmap_free), or NULL on error.
 *         e.g. gv_id_bitmap_and(neighbors(A,2), neighbors(B,2)) = common neighbours.
 */
GV_IdBitmap *kg_entity_neighbor_set(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                    int direction);

/**
 * @brief A single adjacency hop, resolved by direct pointer dereference.
 *
 * All fields reference graph-internal storage; @p predicate is an interior
 * pointer (do NOT free) valid until the graph is next mutated.
 */
typedef struct {
    uint64_t    relation_id;   /**< Edge (relation) id. */
    uint64_t    neighbor_id;   /**< Entity id at the far end of the edge. */
    const char *predicate;     /**< Edge predicate label (interior pointer). */
    float       weight;        /**< Edge weight. */
    int         outgoing;      /**< 1 = edge leaves this node; 0 = enters it. */
} GV_KGHop;

/**
 * @brief Visitor callback for kg_for_each_hop; return non-zero to stop early.
 */
typedef int (*GV_KGHopVisitor)(const GV_KGHop *hop, void *ctx);

/**
 * @brief Visit an entity's adjacency in O(degree) with zero allocation.
 *
 * The graph read-lock is held for the duration of the call, so the visitor MUST
 * NOT re-enter the graph or mutate it; collect what you need and process after.
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Centre entity.
 * @param dir        1 = outgoing only, -1 = incoming only, 0 = both.
 * @param predicate  Optional predicate filter (NULL = any).
 * @param visit      Callback invoked per matching hop.
 * @param ctx        Opaque pointer forwarded to @p visit.
 * @return Number of hops visited, or -1 on error.
 */
int kg_for_each_hop(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                    int dir, const char *predicate,
                    GV_KGHopVisitor visit, void *ctx);

/**
 * @brief BFS traversal from a start entity.
 *
 * @param kg         Knowledge graph handle.
 * @param start      Start entity ID.
 * @param max_depth  Maximum BFS depth.
 * @param out_ids    Output array for reachable entity IDs.
 * @param max_count  Capacity of out_ids.
 * @return Number of entities written, or -1 on error.
 */
int kg_traverse(const GV_KnowledgeGraph *kg, uint64_t start,
                    size_t max_depth, uint64_t *out_ids, size_t max_count);

typedef struct {
    uint64_t entity_id;
    float activation;
} GV_KGActivation;

/**
 * @brief Spreading activation from seed entities with optional causal edge boost.
 */
int kg_spreading_activation(const GV_KnowledgeGraph *kg,
                            const uint64_t *seed_entities, size_t seed_count,
                            size_t max_depth, float causal_boost,
                            GV_KGActivation *out, size_t max_out);

/**
 * @brief Find the shortest path between two entities (BFS).
 *
 * @param kg        Knowledge graph handle.
 * @param from      Source entity ID.
 * @param to        Destination entity ID.
 * @param path_ids  Output array for entity IDs along the path (including from and to).
 * @param max_len   Capacity of path_ids.
 * @return Path length (number of entities), or -1 if unreachable / error.
 */
int kg_shortest_path(const GV_KnowledgeGraph *kg, uint64_t from,
                         uint64_t to, uint64_t *path_ids, size_t max_len);

/**
 * @brief Extract a subgraph within a given radius of a centre entity.
 *
 * @param kg        Knowledge graph handle.
 * @param center    Centre entity ID.
 * @param radius    Maximum hop distance.
 * @param subgraph  Output subgraph structure (caller provides, function fills).
 * @return 0 on success, -1 on error.
 */
int kg_extract_subgraph(const GV_KnowledgeGraph *kg, uint64_t center,
                            size_t radius, GV_KGSubgraph *subgraph);

/**
 * @brief Free resources within a subgraph structure.
 *
 * @param subgraph  Subgraph to free; safe to call with NULL.
 */
void kg_free_subgraph(GV_KGSubgraph *subgraph);

/**
 * @brief Hybrid search: embedding similarity filtered by entity type and predicate.
 *
 * @param kg               Knowledge graph handle.
 * @param query_embedding  Query vector.
 * @param dimension        Embedding dimension.
 * @param entity_type      Required entity type (NULL = any).
 * @param predicate_filter Required predicate on at least one relation (NULL = any).
 * @param k                Maximum results.
 * @param results          Output array.
 * @return Number of results written, or -1 on error.
 */
int kg_hybrid_search(const GV_KnowledgeGraph *kg,
                         const float *query_embedding, size_t dimension,
                         const char *entity_type, const char *predicate_filter,
                         size_t k, GV_KGSearchResult *results);

/**
 * @brief Compute aggregate statistics.
 *
 * @param kg     Knowledge graph handle.
 * @param stats  Output structure.
 * @return 0 on success, -1 on error.
 */
int kg_get_stats(const GV_KnowledgeGraph *kg, GV_KGStats *stats);

/**
 * @brief Compute degree centrality for an entity.
 *
 * Centrality = (in_degree + out_degree) / (total_entities - 1).
 *
 * @param kg         Knowledge graph handle.
 * @param entity_id  Entity to evaluate.
 * @return Centrality value in [0,1], or -1.0f on error.
 */
float kg_entity_centrality(const GV_KnowledgeGraph *kg, uint64_t entity_id);

/**
 * @brief Get distinct entity types.
 *
 * @param kg         Knowledge graph handle.
 * @param out_types  Output array of heap-allocated type strings (caller frees).
 * @param max_count  Capacity of out_types.
 * @return Number of types written, or -1 on error.
 */
int kg_get_entity_types(const GV_KnowledgeGraph *kg, char **out_types,
                            size_t max_count);

/**
 * @brief Get distinct predicate labels.
 *
 * @param kg             Knowledge graph handle.
 * @param out_predicates Output array of heap-allocated predicate strings (caller frees).
 * @param max_count      Capacity of out_predicates.
 * @return Number of predicates written, or -1 on error.
 */
int kg_get_predicates(const GV_KnowledgeGraph *kg, char **out_predicates,
                          size_t max_count);

/**
 * @brief Collect all entity IDs (up to max_count). Used by query engines that
 *        must enumerate unlabeled nodes.
 * @return Number written, or -1 on error.
 */
int kg_all_entity_ids(const GV_KnowledgeGraph *kg, uint64_t *out_ids, size_t max_count);

/**
 * @brief Attach a vector database so entity similarity resolves via db_search
 *        instead of the KG's private embedding store ("vectors as a predicate").
 *
 * When attached, entities added WITH an embedding are mirrored into the DB under
 * the id "kgent:{entity_id}", and kg_search_similar delegates to db_search. Pass
 * NULL to detach. The KG does not own the database. In combined-pipeline mode,
 * add entities WITHOUT embeddings so vectors live only in the DB (no duplication).
 *
 * @param kg  Knowledge graph handle.
 * @param db  Vector database to attach, or NULL to detach.
 */
void kg_attach_vector_db(GV_KnowledgeGraph *kg, struct GV_Database *db);

/**
 * @brief Index entity property @p key (exact match) for query planning; not persisted.
 * @return 0 on success, -1 on error.
 */
int kg_create_prop_index(GV_KnowledgeGraph *kg, const char *key);

/**
 * @brief Drop the entity property index on @p key.
 * @return 0 if it existed and was removed, -1 otherwise.
 */
int kg_drop_prop_index(GV_KnowledgeGraph *kg, const char *key);

/**
 * @brief Index the vectors held as text ("[0.1, 0.2]") in property @p prop of entities of type @p label.
 *
 * The index follows later changes and is not saved with the graph. Vectors of another
 * dimension, or with values that are not finite, are left out of it.
 *
 * @param name      Index name, or NULL for "<label>_<prop>_<l2|cosine|dot>".
 * @param metric    GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE or GV_DISTANCE_DOT_PRODUCT.
 * @param dimension Vector dimension, or 0 to take it from the first vector met.
 * @return 0 when the index exists afterwards, -1 on error or when the name is taken by another index.
 */
int kg_create_vector_index(GV_KnowledgeGraph *kg, const char *name, const char *label, const char *prop,
                           GV_DistanceType metric, size_t dimension);

/** @brief Drop the vector index @p name; 0, or -1 when there is none. */
int kg_drop_vector_index(GV_KnowledgeGraph *kg, const char *name);

/**
 * @brief Entities nearest to @p query by a vector index, closest first.
 *
 * @param within        Entities to choose from, or NULL for all; small sets are measured exactly.
 * @param out_ids       Room for @p k entity ids.
 * @param out_distances Room for @p k distances, or NULL; a dot product is negated.
 * @return Number of entities written, or -1 on error.
 */
int kg_vector_search(const GV_KnowledgeGraph *kg, const char *name, const float *query, size_t dimension, size_t k,
                     const uint64_t *within, size_t within_count, uint64_t *out_ids, float *out_distances);

/**
 * @brief Add a relation carrying a chunk_id facet (provenance for the shared join).
 *
 * Convenience over kg_add_relation + kg_set_relation_prop(rel, "chunk_id", ...).
 * @return relation_id (>0), or 0 on failure.
 */
uint64_t kg_add_relation_with_chunk(GV_KnowledgeGraph *kg, uint64_t subject,
                                     const char *predicate, uint64_t object,
                                     float weight, const char *chunk_id);

/**
 * @brief Add a relation and attach a batch of properties in one call.
 *
 * Convenience over kg_add_relation + repeated kg_set_relation_prop(). Properties
 * with a NULL key or value are skipped. Special keys (e.g. "chunk_id") are
 * indexed exactly as they would be via kg_set_relation_prop.
 *
 * @param kg         Knowledge graph handle.
 * @param subject    Subject (source) entity ID; must exist.
 * @param predicate  Predicate label; must be non-NULL.
 * @param object     Object (target) entity ID; must exist.
 * @param weight     Relation weight / confidence.
 * @param props      Array of key/value pairs (may be NULL when n_props == 0).
 * @param n_props    Number of entries in @p props.
 * @return relation_id (>0), or 0 on failure.
 */
uint64_t kg_add_relation_with_props(GV_KnowledgeGraph *kg, uint64_t subject,
                                    const char *predicate, uint64_t object,
                                    float weight,
                                    const GV_KGPropKV *props, size_t n_props);

/**
 * @brief Query all triples whose relation carries the given chunk_id facet.
 *
 * The cross-layer join primitive: given a chunk_id, return its graph facts.
 * @return Number of triples written, or -1 on error.
 */
int kg_query_triples_by_chunk(const GV_KnowledgeGraph *kg, const char *chunk_id,
                              GV_KGTriple *out, size_t max_count);

/**
 * @brief Remove every relation carrying the given chunk_id facet.
 *
 * Cross-layer rollback primitive: deletes a chunk's graph facts (e.g. when a
 * document ingest fails partway). Resolves relation ids via the chunk index,
 * so this is O(removed), not O(relations).
 *
 * @return Number of relations removed, or -1 on error.
 */
int kg_remove_relations_by_chunk(GV_KnowledgeGraph *kg, const char *chunk_id);

/**
 * @brief Multi-hop graph expansion (GraphRAG-style context retrieval).
 *
 * Starting from seed entity ids, collect every triple whose subject or object
 * is within @p radius hops of any seed.
 *
 * Seeds may reference unknown entities; unknown ids are skipped. Expansion
 * follows both outgoing and incoming edges per hop.
 *
 * @param kg          Knowledge graph handle.
 * @param seeds       Seed entity ids.
 * @param n_seeds     Number of seeds.
 * @param radius      Maximum hops from any seed (>= 1).
 * @param out         Output triple array; must be pre-allocated.
 * @param max_count   Capacity of out.
 * @return Number of triples written to out (deduplicated), or -1 on error.
 */
int kg_expand_context(const GV_KnowledgeGraph *kg,
                      const uint64_t *seeds, size_t n_seeds,
                      size_t radius, GV_KGTriple *out, size_t max_count);

/**
 * @brief Reverse-edge query: triples where @p object is the object of @p predicate.
 *
 * Thin convenience over kg_query_triples using the existing object index
 * ("who relates to X via p?"). @p predicate may be NULL (any).
 * @return Number of triples written, or -1 on error.
 */
int kg_query_reverse(const GV_KnowledgeGraph *kg, uint64_t object,
                     const char *predicate, GV_KGTriple *out, size_t max_count);

/**
 * @brief Read-only handle of the graph-DB storage core (entity/relation ids are node/edge ids).
 * @return graph owned by @p kg; never mutate it through graph_* writers.
 */
const GV_GraphDB *kg_graph(const GV_KnowledgeGraph *kg);

/**
 * @brief Save the knowledge graph as a "GVGR" v3 snapshot with a KG extension section.
 *
 * @param kg    Knowledge graph handle.
 * @param path  File path.
 * @return 0 on success, -1 on failure.
 */
int kg_save(const GV_KnowledgeGraph *kg, const char *path);

/**
 * @brief Load a knowledge graph from a binary file.
 *
 * Reads "GVGR" and legacy "GVKG" v1 files; a legacy file and its WAL are
 * migrated to "GVGR" on load.
 *
 * @param path  File path.
 * @return Loaded knowledge graph handle, or NULL on failure.
 */
GV_KnowledgeGraph *kg_load(const char *path);

/**
 * @brief Attach a write-ahead log for crash-safe durability.
 *
 * Every subsequent entity/relation/property mutation is appended to
 * "<snapshot_path>.wal" and fsync'd before the mutating call returns. After a
 * crash, kg_load(snapshot_path) replays the WAL over the last saved snapshot.
 *
 * @param kg  Knowledge graph handle.
 * @param snapshot_path Path of the snapshot file the log belongs to.
 * @return 0 on success, -1 on error.
 */
int kg_wal_attach(GV_KnowledgeGraph *kg, const char *snapshot_path);

/**
 * @brief Truncate and fsync the attached WAL (checkpoint).
 *
 * kg_save() already checkpoints automatically when saving to the path the WAL
 * was attached to; call this after saving elsewhere.
 *
 * @return 0 on success, -1 if no WAL is attached or on error.
 */
int kg_wal_checkpoint(GV_KnowledgeGraph *kg);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_KNOWLEDGE_GRAPH_H */
