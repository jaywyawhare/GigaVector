/**
  * @file knowledge_graph_internal.h
  * @brief Internal knowledge-graph storage structs, WAL macros and cross-file prototypes.
  *
  * Shared between knowledge_graph.c (core), knowledge_graph_query.c,
  * knowledge_graph_persist.c and the Cypher engine. Not a public API.
  */
#ifndef GV_FEATURES_KNOWLEDGE_GRAPH_INTERNAL_H
#define GV_FEATURES_KNOWLEDGE_GRAPH_INTERNAL_H

#include "features/knowledge_graph.h"
#include "core/id_bitmap.h"
#include "features/graph_prop_index.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>

#include "features/graph_db_internal.h"

#define KG_LEGACY_MAGIC     "GVKG"
#define KG_LEGACY_MAGIC_LEN 4
#define KG_LEGACY_VERSION   1
#define KG_EXT_TAG          0x3158474Bu
#define KG_INITIAL_IDX      64

typedef struct {
    uint64_t *ids;
    size_t    count;
    size_t    capacity;
} KG_IdList;

typedef struct KG_EntityExt {
    GV_KGEntity view;
    size_t      emb_slot_plus1;
} KG_EntityExt;

typedef struct KG_RelationExt {
    GV_KGRelation view;
} KG_RelationExt;

typedef struct KG_IndexEntry {
    uint64_t               key;
    KG_IdList              list;
    struct KG_IndexEntry  *next;
} KG_IndexEntry;

struct GV_KnowledgeGraph {
    GV_KGConfig config;
    GV_GraphDB *g;
    int indexing;

    KG_IndexEntry **name_index;
    size_t          name_bucket_count;
    KG_IndexEntry **predicate_index;
    KG_IndexEntry **chunk_index;
    size_t          rel_bucket_count;

    KG_EntityExt  **emb_nodes;
    size_t          embedding_count;
    size_t          embedding_cap;

    struct GV_Database *vdb;
    uint64_t    *vdb_pending_del;
    size_t       vdb_pending_n;
    size_t       vdb_pending_cap;

    GV_GraphPropIndex *prop_index;
    char             **prop_index_keys;
    size_t             prop_index_nkeys;

    char *legacy_path;
};

#define KG_WAL_OP_SET_EMBEDDING   (GV_GWAL_OP_EXT_BASE + 0)

#define KG_LWAL_ADD_ENTITY           1
#define KG_LWAL_REMOVE_ENTITY        2
#define KG_LWAL_ADD_RELATION         3
#define KG_LWAL_REMOVE_RELATION      4
#define KG_LWAL_SET_ENTITY_PROP      5
#define KG_LWAL_SET_RELATION_PROP    6
#define KG_LWAL_REMOVE_ENTITY_PROP   7
#define KG_LWAL_REMOVE_RELATION_PROP 8
#define KG_LWAL_MERGE_ENTITIES       9

#define KG_VDB_PREFIX    "kgent:"
#define KG_NAME_KEY      "name"

#define KG_RDLOCK(kg)   graph_read_lock((kg)->g)
#define KG_RDUNLOCK(kg) graph_read_unlock((kg)->g)
#define KG_WRLOCK(kg)   pthread_rwlock_wrlock(&(kg)->g->rwlock)
#define KG_WRUNLOCK(kg) pthread_rwlock_unlock(&(kg)->g->rwlock)

uint64_t kg_hash_string(const char *str);
KG_EntityExt *kg_entity_ext(const GV_KnowledgeGraph *kg, uint64_t entity_id);
KG_RelationExt *kg_relation_ext(const GV_KnowledgeGraph *kg, uint64_t relation_id);
KG_EntityExt *kg_entity_ext_ensure(GV_KnowledgeGraph *kg, NodeEntry *ne);
KG_RelationExt *kg_relation_ext_ensure(GV_KnowledgeGraph *kg, EdgeEntry *ee);
KG_IndexEntry *kg_index_find(KG_IndexEntry **table, size_t buckets, uint64_t key);
int kg_embedding_set(GV_KnowledgeGraph *kg, KG_EntityExt *x, const float *emb, size_t dim);
const float *kg_embedding_get(const GV_KnowledgeGraph *kg, uint64_t entity_id);
int kg_insert_entity_with_id(GV_KnowledgeGraph *kg, uint64_t eid, const char *name,
                             const char *type, const float *embedding, size_t dimension);
int kg_insert_relation_with_id(GV_KnowledgeGraph *kg, uint64_t rid, uint64_t subject,
                               const char *predicate, uint64_t object, float weight);
int kg_entity_prop_apply(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key,
                         GV_PropValue *v);
int kg_relation_prop_apply(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key,
                           GV_PropValue *v);
int kg_merge_entities_internal(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id);
void kg_rebuild_indexes(GV_KnowledgeGraph *kg);
void kg_install_hooks(GV_KnowledgeGraph *kg, GV_GraphDB *g);
void kg_on_node_free(void *ctx, GV_GraphNode *node, void *ext);
void kg_on_edge_free(void *ctx, GV_GraphEdge *edge, void *ext);
GV_KnowledgeGraph *kg_alloc_shell(const GV_KGConfig *config);
void kg_vdb_queue_delete(GV_KnowledgeGraph *kg, uint64_t entity_id);
void kg_vdb_flush(GV_KnowledgeGraph *kg);
void kg_fill_triple(const GV_KnowledgeGraph *kg, const GV_GraphEdge *e, GV_KGTriple *t);

void kg_lock_read(const GV_KnowledgeGraph *kg);
void kg_lock_write(GV_KnowledgeGraph *kg);
void kg_unlock_read(const GV_KnowledgeGraph *kg);
void kg_unlock_write(GV_KnowledgeGraph *kg);
const GV_KGEntity *kg_get_entity_locked(const GV_KnowledgeGraph *kg, uint64_t entity_id);
const GV_KGRelation *kg_get_relation_locked(const GV_KnowledgeGraph *kg, uint64_t relation_id);
const char *kg_get_entity_prop_locked(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                      const char *key);
const char *kg_get_relation_prop_locked(const GV_KnowledgeGraph *kg, uint64_t relation_id,
                                        const char *key);
int kg_for_each_hop_locked(const GV_KnowledgeGraph *kg, uint64_t entity_id, int dir,
                           const char *predicate, GV_KGHopVisitor visit, void *ctx);
size_t kg_entity_count_locked(const GV_KnowledgeGraph *kg);
size_t kg_name_count_locked(const GV_KnowledgeGraph *kg, const char *name);
size_t kg_type_count_locked(const GV_KnowledgeGraph *kg, const char *type);
/** Candidate count for an indexed key=value, or -1 when @p key is not indexed. */
long kg_prop_index_count_locked(const GV_KnowledgeGraph *kg, const char *key, const char *value);
size_t kg_find_entities_by_name_locked(const GV_KnowledgeGraph *kg, const char *name,
                                       uint64_t *out_ids, size_t max_count);
size_t kg_find_entities_by_type_locked(const GV_KnowledgeGraph *kg, const char *type,
                                       uint64_t *out_ids, size_t max_count);
size_t kg_find_entities_by_prop_locked(const GV_KnowledgeGraph *kg, const char *key,
                                       const char *value, uint64_t *out_ids, size_t max_count);
size_t kg_all_entity_ids_locked(const GV_KnowledgeGraph *kg, uint64_t *out_ids, size_t max_count);
int kg_get_entity_types_locked(const GV_KnowledgeGraph *kg, char **out_types, size_t max_count);
int kg_get_predicates_locked(const GV_KnowledgeGraph *kg, char **out_predicates, size_t max_count);
uint64_t kg_add_entity_locked(GV_KnowledgeGraph *kg, const char *name, const char *type);
uint64_t kg_add_relation_locked(GV_KnowledgeGraph *kg, uint64_t subject, const char *predicate,
                                uint64_t object, float weight);
int kg_remove_entity_locked(GV_KnowledgeGraph *kg, uint64_t entity_id);
int kg_set_entity_prop_locked(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key,
                              const char *value);
int kg_set_relation_prop_locked(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key,
                                const char *value);
int kg_remove_entity_prop_locked(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key);
int kg_remove_relation_prop_locked(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key);
int kg_create_prop_index_locked(GV_KnowledgeGraph *kg, const char *key);
int kg_drop_prop_index_locked(GV_KnowledgeGraph *kg, const char *key);

/* Already external-linkage set helpers. */
GV_IdBitmap *kg_predicate_relation_set(const GV_KnowledgeGraph *kg, const char *predicate);
GV_IdBitmap *kg_entity_neighbor_set(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                    int direction);
#endif /* GV_FEATURES_KNOWLEDGE_GRAPH_INTERNAL_H */
