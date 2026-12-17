/**
  * @file graph_db_internal.h
  * @brief Internal graph-DB storage structs, WAL macros and cross-file prototypes.
  *
  * Shared between graph_db.c (core), graph_db_traverse.c and graph_db_persist.c.
  * Not a public API; do not include outside the graph-DB engine.
  */
#ifndef GV_FEATURES_GRAPH_DB_INTERNAL_H
#define GV_FEATURES_GRAPH_DB_INTERNAL_H

#include "features/graph_db.h"
#include "features/graph_schema.h"
#include "features/graph_prop_index.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>

#define GV_GRAPH_MAGIC       "GVGR"
#define GV_GRAPH_MAGIC_LEN   4
#define GV_GRAPH_VERSION     3
#define GV_GRAPH_VERSION_V2  2
#define GV_GRAPH_VERSION_V1  1

typedef struct NodeEntry {
    GV_GraphNode node;
    void *ext;
    struct NodeEntry *next;
    struct NodeEntry *next_free;  /* slab freelist link */
    uint8_t in_use;               /* slab bookkeeping for destroy */
} NodeEntry;

typedef struct EdgeEntry {
    GV_GraphEdge edge;
    void *ext;
    struct EdgeEntry *next;
    struct EdgeEntry *next_free;  /* slab freelist link */
    uint8_t in_use;               /* slab bookkeeping for destroy */
} EdgeEntry;

/* label -> node id list, so graph_find_nodes_by_label is O(matching) not O(nodes) */
/* Opaque handle for multi-call repeatable-read transactions (graph_db.h). */
struct GV_GraphReadTxn {
    GV_GraphDB *g;
    uint64_t    version_at_begin;
};

typedef struct LabelEntry {
    char *label;
    uint64_t *ids;
    size_t count;
    size_t cap;
    struct LabelEntry *next;
} LabelEntry;

typedef void (*GV_GdbNodeFreeFn)(void *ctx, GV_GraphNode *node, void *ext);
typedef void (*GV_GdbEdgeFreeFn)(void *ctx, GV_GraphEdge *edge, void *ext);

struct GV_GraphDB {
    NodeEntry **node_buckets;       /**< Node hash table bucket array. */
    size_t node_bucket_count;       /**< Number of node buckets. */
    size_t node_count;              /**< Total number of nodes. */
    uint64_t next_node_id;          /**< Next auto-increment node ID. */

    EdgeEntry **edge_buckets;       /**< Edge hash table bucket array. */
    size_t edge_bucket_count;       /**< Number of edge buckets. */
    size_t edge_count;              /**< Total number of edges. */
    uint64_t next_edge_id;          /**< Next auto-increment edge ID. */

    LabelEntry **label_buckets;     /**< Label index bucket array. */
    size_t label_bucket_count;      /**< Number of label-index buckets. */

    struct NodeSlab *node_slabs;
    NodeEntry *node_free;
    struct EdgeSlab *edge_slabs;
    EdgeEntry *edge_free;

    int enforce_referential_integrity;

    /* Write-ahead log: mutations are appended + fsync'd before the mutating
     * call returns; graph_load replays the log over the last snapshot. */
    FILE *wal_file;
    char *wal_path;
    int   wal_replaying;            /* suppress logging during replay */

    uint64_t mutation_count;        /* bumped on every successful mutation */

    /* Edge-change journal for incremental CSR maintenance: records endpoint
     * pairs of edge add/remove since `journal_base_version`. Structural
     * mutations (node add/remove, txn commit, WAL replay) invalidate it. */
    GV_GraphEdgeDelta *edge_journal;
    size_t   edge_journal_len;
    size_t   edge_journal_cap;
    uint64_t journal_base_version;  /* journal covers versions > this */

    pthread_rwlock_t rwlock;        /**< Reader-writer lock for thread safety. */

    uint64_t uid;                   /**< Process-unique id; keys the CSR cache (never reused, unlike the pointer). */

    GV_GdbNodeFreeFn on_node_free;  /**< Ext teardown hook of a layered engine (NULL = none). */
    GV_GdbEdgeFreeFn on_edge_free;
    void *hook_ctx;

    GV_GraphSchema *schema;         /**< Borrowed constraint set enforced on mutations (NULL = off). */
    char **strtab;                  /**< Interned label strings shared by entries; freed on destroy. */
    size_t strtab_cap;              /**< Slots in strtab (power of two, 0 when unused). */
    size_t strtab_count;            /**< Occupied strtab slots. */
    char *strtab_last;
    size_t strtab_last_len;              /**< Most recently interned string, checked first. */

    GV_GraphPropIndex *prop_index;  /**< Node property index over prop_index_keys (NULL = none). */
    char  **prop_index_keys;
    size_t  prop_index_nkeys;

    pthread_mutex_t pr_mu;          /**< Guards the PageRank cache below. */
    uint64_t  pr_version;           /**< mutation_count the cached scores were computed at. */
    size_t    pr_iterations;
    float     pr_damping;
    uint64_t *pr_ids;               /**< Node ids sorted ascending (NULL = no cache). */
    float    *pr_scores;
    size_t    pr_count;
};

/* Linear-probe hash set for traversal visited tracking */
typedef struct {
    uint64_t *slots;
    int *occupied;
    size_t capacity;
    size_t count;
} VisitedSet;

/**
 * @brief Graph WAL ops; little-endian frames [u8 op][u32 len][payload].
 *   1 ADD_NODE            u64 id, str label
 *   2 REMOVE_NODE         u64 id
 *   3 ADD_EDGE            u64 id, u64 src, u64 dst, str label, f32 weight
 *   4 REMOVE_EDGE         u64 id
 *   5 SET_NODE_PROP       u64 id, str key, str value
 *   6 SET_EDGE_PROP       u64 id, str key, str value
 *   7 REMOVE_NODE_PROP    u64 id, str key
 *   8 REMOVE_EDGE_PROP    u64 id, str key
 *   9 SET_NODE_PROP_TYPED u64 id, str key, u8 type, str repr
 *  10 SET_EDGE_PROP_TYPED u64 id, str key, u8 type, str repr
 *  11 RETARGET_EDGE       u64 id, u64 new_src, u64 new_dst
 *  12 ADD_NODE_LABEL      u64 id, str label
 *  13 REMOVE_NODE_LABEL   u64 id, str label
 *  14 ADD_EDGE_LABEL      u64 id, str label
 *  15 REMOVE_EDGE_LABEL   u64 id, str label
 * Ops >= GV_GWAL_OP_EXT_BASE belong to layered engines (the knowledge graph)
 * and are ignored by plain graph replay.
 * str = u32 length + bytes
 */
#define GV_GWAL_OP_ADD_NODE      1
#define GV_GWAL_OP_REMOVE_NODE   2
#define GV_GWAL_OP_ADD_EDGE      3
#define GV_GWAL_OP_REMOVE_EDGE   4
#define GV_GWAL_OP_SET_NODE_PROP 5
#define GV_GWAL_OP_SET_EDGE_PROP 6
#define GV_GWAL_OP_REMOVE_NODE_PROP    7
#define GV_GWAL_OP_REMOVE_EDGE_PROP    8
#define GV_GWAL_OP_SET_NODE_PROP_TYPED 9
#define GV_GWAL_OP_SET_EDGE_PROP_TYPED 10
#define GV_GWAL_OP_RETARGET_EDGE       11
#define GV_GWAL_OP_ADD_NODE_LABEL      12
#define GV_GWAL_OP_REMOVE_NODE_LABEL   13
#define GV_GWAL_OP_ADD_EDGE_LABEL      14
#define GV_GWAL_OP_REMOVE_EDGE_LABEL   15
#define GV_GWAL_OP_EXT_BASE            32
#define GV_EDGE_JOURNAL_MAX 4096

/* --- Cross-file prototypes (split from graph_db.c) --- */
/* Shared hash-table / pool / WAL / visited-set helpers (graph_db.c) used by the
 * traversal (graph_db_traverse.c) and persistence (graph_db_persist.c) splits. */
NodeEntry *gdb_find_node_entry(const GV_GraphDB *g, uint64_t node_id);
/** @brief Shared copy of @p s owned by @p g (entries may point at it; never free it directly); NULL on OOM. */
char *gdb_intern(GV_GraphDB *g, const char *s);
EdgeEntry *gdb_find_edge_entry(const GV_GraphDB *g, uint64_t edge_id);
size_t gdb_idmap_lookup(const uint64_t *keys, const int *occ,
                    const size_t *idx_arr, size_t cap, uint64_t key);
uint64_t *gdb_collect_all_node_ids(const GV_GraphDB *g, size_t *out_count);
int  gdb_visited_init(VisitedSet *vs, size_t capacity);
void gdb_visited_free(VisitedSet *vs);
int  gdb_visited_contains(const VisitedSet *vs, uint64_t id);
int  gdb_visited_insert(VisitedSet *vs, uint64_t id);
int  gdb_visited_relax(VisitedSet *vs, uint64_t id, size_t depth);
void gdb_journal_break_locked(GV_GraphDB *g);
void gdb_graph_wal_close(GV_GraphDB *g);
int gdb_set_prop(GV_GraphProp **head, size_t *count, const char *key, const char *value);
int gdb_label_index_add(GV_GraphDB *g, const char *label, uint64_t node_id);
/**
 * @brief Use the entity's own interned @p legacy label slot as its one-entry label array.
 *
 * Saves an allocation per entity on load. The array is borrowed (cap 0): the first
 * ::gdb_labels_add copies it into an owned array, and freeing skips it.
 */
void gdb_labels_borrow(char **legacy, char ***labels, size_t *count, size_t *cap);

/** Append @p label to a label array without duplicates: 0 added, 1 present, -1 on OOM. */
int gdb_labels_add(char ***labels, size_t *count, size_t *cap, const char *label);
/** Add or remove a node/edge label (write lock held, no logging); 0 on success. */
int  gdb_label_mutate_locked(GV_GraphDB *g, int is_edge, int add, uint64_t id, const char *label);
int gdb_adj_add(GV_GraphEdgeRef **arr, size_t *count, size_t *cap,
            uint64_t edge_id, uint64_t neighbor_id);
NodeEntry *gdb_node_pool_alloc(GV_GraphDB *g);
void gdb_node_pool_free(GV_GraphDB *g, NodeEntry *e);
EdgeEntry *gdb_edge_pool_alloc(GV_GraphDB *g);
void gdb_edge_pool_free(GV_GraphDB *g, EdgeEntry *e);
void gdb_gwal_apply_record(GV_GraphDB *g, uint8_t op, const uint8_t *p, const uint8_t *end);
size_t gdb_gwal_parse_record(GV_GraphDB *g, const uint8_t *buf, size_t len);
uint64_t gdb_graph_uid(const GV_GraphDB *g);
int  gdb_node_insert_locked(GV_GraphDB *g, uint64_t id, const char *label);
int  gdb_node_remove_locked(GV_GraphDB *g, uint64_t id);
int  gdb_edge_insert_locked(GV_GraphDB *g, uint64_t id, uint64_t src, uint64_t dst,
                            const char *label, float weight);
int  gdb_edge_remove_locked(GV_GraphDB *g, uint64_t id);
int  gdb_edge_retarget_locked(GV_GraphDB *g, uint64_t id, uint64_t src, uint64_t dst);
/** Set a node/edge property, taking ownership of @p v (freed on failure). */
int  gdb_node_prop_set_locked(GV_GraphDB *g, uint64_t id, const char *key, GV_PropValue v);
int  gdb_edge_prop_set_locked(GV_GraphDB *g, uint64_t id, const char *key, GV_PropValue v);
int  gdb_node_prop_remove_locked(GV_GraphDB *g, uint64_t id, const char *key);
int  gdb_edge_prop_remove_locked(GV_GraphDB *g, uint64_t id, const char *key);
GV_GraphProp *gdb_prop_find(GV_GraphProp *head, const char *key);
/** Label-index posting list of @p label (NULL when unused); valid under the lock. */
const uint64_t *gdb_label_ids(const GV_GraphDB *g, const char *label, size_t *count);
void gdb_set_ext_hooks(GV_GraphDB *g, GV_GdbNodeFreeFn nf, GV_GdbEdgeFreeFn ef, void *ctx);

typedef struct GV_WalBuf GV_WalBuf;
int  gdb_wal_active(const GV_GraphDB *g);
/** Frame and append @p n encoded records with ONE fsync, then free them; 0 if logged or no log. */
int  gdb_wal_log_batch(GV_GraphDB *g, GV_WalBuf *recs, size_t n);
/** Toggle per-op WAL suppression (write lock held); returns the previous state. */
int  gdb_wal_suppress(GV_GraphDB *g, int on);
void gdb_wal_enc_id(GV_WalBuf *b, uint8_t op, uint64_t id);
void gdb_wal_enc_add_node(GV_WalBuf *b, uint64_t id, const char *label);
void gdb_wal_enc_add_edge(GV_WalBuf *b, uint64_t id, uint64_t src, uint64_t dst,
                          const char *label, float weight);
void gdb_wal_enc_set_prop(GV_WalBuf *b, uint8_t op, uint64_t id, const char *key,
                          const char *value);
void gdb_wal_enc_set_prop_typed(GV_WalBuf *b, uint8_t op, uint64_t id, const char *key,
                                GV_PropValue v);
void gdb_wal_enc_remove_prop(GV_WalBuf *b, uint8_t op, uint64_t id, const char *key);
void gdb_wal_enc_retarget(GV_WalBuf *b, uint64_t id, uint64_t src, uint64_t dst);

typedef int (*GV_GdbExtWriteFn)(const void *ctx, FILE *f);
typedef int (*GV_GdbExtReadFn)(void *ctx, GV_GraphDB *g, uint32_t tag, FILE *f, uint64_t len);
typedef struct {
    uint32_t         tag;
    GV_GdbExtWriteFn write;
    const void      *ctx;
} GV_GdbExtWriter;
typedef struct {
    GV_GdbExtReadFn  read;
    void            *ctx;
    GV_GdbNodeFreeFn on_node_free;
    GV_GdbEdgeFreeFn on_edge_free;
    void            *hook_ctx;
} GV_GdbLoadOps;
/** Atomic save (+ WAL checkpoint when @p path is the WAL base) with an optional extension. */
int  gdb_save_ex(const GV_GraphDB *g, const char *path, const GV_GdbExtWriter *ext);
/** Read a GVGR v1/v2/v3 snapshot body (after the 4-byte magic) into a new graph; NULL on error. */
GV_GraphDB *gdb_snapshot_read(FILE *f, const GV_GdbLoadOps *ops);
typedef void (*GV_GdbApplyFn)(void *ctx, uint8_t op, const uint8_t *p, const uint8_t *end);
/** Replay "<path>.wal" through @p apply (write lock held, logging suppressed) and keep it attached. */
int  gdb_wal_replay_attach(GV_GraphDB *g, const char *snapshot_path, GV_GdbApplyFn apply,
                           void *ctx, int *had_log);

typedef struct {
    uint64_t *ids;
    size_t   *depth;
    size_t   *parent;
    size_t    count;
    size_t    cap;
    VisitedSet seen;
} GV_GdbBfs;
int  gdb_bfs_init(GV_GdbBfs *b, size_t cap);
void gdb_bfs_free(GV_GdbBfs *b);
/** Undirected BFS from @p start up to @p max_depth; returns 1 once @p stop_at (0 = none) is found. */
int  gdb_bfs_run(const GV_GraphDB *g, uint64_t start, size_t max_depth, uint64_t stop_at,
                 GV_GdbBfs *b);

void gv_csr_cache_forget(uint64_t uid);

#endif /* GV_FEATURES_GRAPH_DB_INTERNAL_H */
