/**
 * @file knowledge_graph_internal.h
 * @brief Storage structs, WAL macros and prototypes shared by the knowledge graph and the Cypher engine. Internal.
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

typedef struct {
    uint64_t *ids;
    size_t    count;
    size_t    capacity;
    GV_GdbIdSlots *at;   /**< Slots of ids, NULL until one is removed from a long list. */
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
    int                    mixed;   /**< Predicates: two texts with this hash have shared the list. */
    struct KG_IndexEntry  *next;
} KG_IndexEntry;

typedef struct KG_VecIndex KG_VecIndex;

/** What a vector index covers; the texts belong to the index. */
typedef struct {
    const char *name, *label, *prop;
    GV_DistanceType metric;
    size_t dim, count;
    int stale;      /**< its last rebuild failed: it must not be searched */
} KG_VecIndexInfo;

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
    unsigned char     *prop_index_odd;    /**< per key: a number was indexed that is no plain whole one; 2 when a value is missing */
    size_t             prop_index_nkeys;
    KG_VecIndex       *vec_index;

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
KG_EntityExt *kg_entity_ext_ensure(NodeEntry *ne);
KG_RelationExt *kg_relation_ext_ensure(EdgeEntry *ee);
/** Text all relations of predicate entry @p e share, or NULL when only the relations tell. */
const char *kg_predicate_text(const GV_KnowledgeGraph *kg, const KG_IndexEntry *e);
KG_IndexEntry *kg_index_find(KG_IndexEntry **table, size_t buckets, uint64_t key);
int kg_embedding_set(GV_KnowledgeGraph *kg, KG_EntityExt *x, const float *emb, size_t dim);
const float *kg_embedding_get(const GV_KnowledgeGraph *kg, uint64_t entity_id);
int kg_insert_entity_with_id(GV_KnowledgeGraph *kg, uint64_t eid, const char *name,
                             const char *type, const float *embedding, size_t dimension);
int kg_insert_relation_with_id(GV_KnowledgeGraph *kg, uint64_t rid, uint64_t subject,
                               const char *predicate, uint64_t object, float weight);
int kg_merge_entities_internal(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id);
void kg_rebuild_indexes(GV_KnowledgeGraph *kg);
void kg_install_hooks(GV_KnowledgeGraph *kg, GV_GraphDB *g);
void kg_on_node_free(void *ctx, GV_GraphNode *node, void *ext);
void kg_on_edge_free(void *ctx, GV_GraphEdge *edge, void *ext);
GV_KnowledgeGraph *kg_alloc_shell(const GV_KGConfig *config);
void kg_fill_triple(const GV_KnowledgeGraph *kg, const GV_GraphEdge *e, GV_KGTriple *t);

/** Bring the indexes on property @p key (NULL for all) of @p n up to date with its text, NULL when it is gone. */
void kg_vindex_update(GV_KnowledgeGraph *kg, const GV_GraphNode *n, const char *key, const char *text);
void kg_vindex_rebuild(GV_KnowledgeGraph *kg);
void kg_vindex_free_all(GV_KnowledgeGraph *kg);
int kg_create_vector_index_locked(GV_KnowledgeGraph *kg, const char *name, const char *label, const char *prop,
                                  GV_DistanceType metric, size_t dimension);
int kg_drop_vector_index_locked(GV_KnowledgeGraph *kg, const char *name);
KG_VecIndex *kg_vindex_named_locked(const GV_KnowledgeGraph *kg, const char *name);
KG_VecIndex *kg_vindex_find_locked(const GV_KnowledgeGraph *kg, const char *label, const char *prop, GV_DistanceType metric);
/** The index after @p ix, or the first for NULL. */
KG_VecIndex *kg_vindex_next_locked(const GV_KnowledgeGraph *kg, const KG_VecIndex *ix);
void kg_vindex_info(const KG_VecIndex *ix, KG_VecIndexInfo *out);
/** Storage row of an entity's vector, or SIZE_MAX when it has none in the index. */
size_t kg_vindex_row(const KG_VecIndex *ix, uint64_t entity_id);
/** Whether measuring @p rows vectors beats walking the index for @p k of them. */
int kg_vindex_scan_wins(const KG_VecIndex *ix, size_t k, uint64_t rows);
/** Up to @p n indexed entities spread evenly over the index; returns how many. */
size_t kg_vindex_spread(const KG_VecIndex *ix, uint64_t *ids, size_t n);
/** Nearest @p k entities among the storage rows @p rows (NULL for all), closest first; the count, or -1. */
int kg_vindex_search_locked(const KG_VecIndex *ix, const float *query, size_t dim, size_t k, size_t ef,
                            const GV_IdBitmap *rows, uint64_t *ids, float *dists);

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
/** Relations with predicate @p pred; all when it is NULL. */
size_t kg_predicate_count_locked(const GV_KnowledgeGraph *kg, const char *pred);
/** Whether @p key is indexed and every number under it is written the way "%lld" prints it, in at most 15 digits. */
int kg_prop_index_plain_locked(const GV_KnowledgeGraph *kg, const char *key);
/** Candidate count for an indexed key=value, or -1 when @p key is not indexed. */
long kg_prop_index_count_locked(const GV_KnowledgeGraph *kg, const char *key, const char *value);
size_t kg_find_entities_by_name_locked(const GV_KnowledgeGraph *kg, const char *name,
                                       uint64_t *out_ids, size_t max_count);
size_t kg_find_entities_by_type_locked(const GV_KnowledgeGraph *kg, const char *type,
                                       uint64_t *out_ids, size_t max_count);
size_t kg_find_entities_by_prop_locked(const GV_KnowledgeGraph *kg, const char *key,
                                       const char *value, uint64_t *out_ids, size_t max_count);
/**
 * Entities whose indexed property @p key may lie in [@p lo, @p hi] as Cypher orders values, a NULL bound being open: how
 * many, storing up to @p max_count, or -1 when no index tells. Without @p out_ids counting may stop above @p max_count.
 */
long kg_prop_range_locked(const GV_KnowledgeGraph *kg, const char *key, const char *lo, const char *hi,
                          uint64_t *out_ids, size_t max_count);
size_t kg_all_entity_ids_locked(const GV_KnowledgeGraph *kg, uint64_t *out_ids, size_t max_count);
int kg_get_entity_types_locked(const GV_KnowledgeGraph *kg, char **out_types, size_t max_count);
int kg_get_predicates_locked(const GV_KnowledgeGraph *kg, char **out_predicates, size_t max_count);
uint64_t kg_add_entity_locked(GV_KnowledgeGraph *kg, const char *name, const char *type);
uint64_t kg_add_relation_locked(GV_KnowledgeGraph *kg, uint64_t subject, const char *predicate,
                                uint64_t object, float weight);
int kg_remove_entity_locked(GV_KnowledgeGraph *kg, uint64_t entity_id);
int kg_remove_relation_locked(GV_KnowledgeGraph *kg, uint64_t relation_id);
int kg_set_entity_prop_locked(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key,
                              const char *value);
int kg_set_relation_prop_locked(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key,
                                const char *value);
int kg_remove_entity_prop_locked(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key);
int kg_remove_relation_prop_locked(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key);
int kg_create_prop_index_locked(GV_KnowledgeGraph *kg, const char *key);
int kg_drop_prop_index_locked(GV_KnowledgeGraph *kg, const char *key);

GV_IdBitmap *kg_predicate_relation_set(const GV_KnowledgeGraph *kg, const char *predicate);
GV_IdBitmap *kg_entity_neighbor_set(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                    int direction);
#endif
