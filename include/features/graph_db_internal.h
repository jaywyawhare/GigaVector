/**
 * @file graph_db_internal.h
 * @brief Storage structs, WAL macros and prototypes shared by the graph DB's files. Internal.
 */
#ifndef GV_FEATURES_GRAPH_DB_INTERNAL_H
#define GV_FEATURES_GRAPH_DB_INTERNAL_H

#include "features/graph_algos.h"
#include "features/query_rows.h"
#include "features/graph_db.h"
#include "features/graph_schema.h"
#include "features/graph_prop_index.h"
#include "core/id_map.h"
#include "core/memory.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>

#define GV_GRAPH_MAGIC       "GVGR"
#define GV_GRAPH_MAGIC_LEN   4
#define GV_GRAPH_VERSION     3
#define GV_GRAPH_VERSION_PAGED 5
#define GV_GRAPH_VERSION_V4  4
#define GV_GRAPH_VERSION_V2  2
#define GV_GRAPH_VERSION_V1  1

typedef struct NodeEntry {
    GV_GraphNode node;
    void *ext;
    struct NodeEntry *next;
    struct NodeEntry *next_free;
    uint8_t in_use;
    uint8_t dirty;                /**< created or changed since it was read from the base */
} NodeEntry;

typedef struct EdgeEntry {
    GV_GraphEdge edge;
    void *ext;
    struct EdgeEntry *next;
    struct EdgeEntry *next_free;
    uint8_t in_use;
    uint8_t dirty;                /**< created or changed since it was read from the base */
} EdgeEntry;

struct GV_GraphReadTxn {
    GV_GraphDB *g;
    uint64_t    version_at_begin;
};

/** Slots of a long id list, filled once the scans for removed ids have cost as much as filling it. */
typedef struct {
    GV_IdMap map;
    size_t scanned;
} GV_GdbIdSlots;

typedef struct LabelEntry {
    char *label;
    uint64_t *ids;
    size_t count;
    size_t cap;
    GV_GdbIdSlots *at;            /**< Slots of ids, NULL until one is removed from a long list or its place is asked for. */
    int scattered;                /**< ids may be out of ascending order. */
    struct LabelEntry *next;
} LabelEntry;

/** Swap-remove @p id from the @p count ids at @p ids, whose slots are kept in @p at; 0, or -1 when absent. */
int gdb_ids_remove(uint64_t *ids, size_t *count, GV_GdbIdSlots **at, uint64_t id);
/** Note that @p id was put at @p slot of the list of @p at. */
void gdb_ids_added(GV_GdbIdSlots *at, uint64_t id, size_t slot);
void gdb_ids_slots_free(GV_GdbIdSlots **at);

/**
 * Numbers that sort the @p n nodes @p ids as they are listed under @p label, or for NULL among all nodes, into @p places;
 * UINT64_MAX for one not listed. 0, or -1 without memory. The read lock held; not for a graph over a mapped base.
 */
int gdb_places(const GV_GraphDB *g, const char *label, const uint64_t *ids, size_t n, uint64_t *places);

struct GV_GdbBase;

/** An edge recorded before its endpoint; prev is the entry before it for the same node. */
typedef struct {
    uint64_t edge_id;
    size_t prev;
} GV_GdbLoose;
#define GV_GDB_LOOSE_DONE (SIZE_MAX - 1)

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

    struct GV_GdbBase *base;        /**< Mapped snapshot serving records that have no entry yet, or NULL. */
    size_t record_limit;            /**< Records of the base held as entries before unchanged ones are dropped. */

    int enforce_referential_integrity;

    GV_GdbLoose *loose;             /**< Edges waiting for an endpoint that does not exist yet. */
    size_t loose_n, loose_cap;
    GV_IdMap loose_at;              /**< Missing node id -> its latest entry in loose, or GV_GDB_LOOSE_DONE. */

    FILE *wal_file;
    char *wal_path;
    int   wal_replaying;

    uint64_t mutation_count;

    GV_GraphEdgeDelta *edge_journal;
    size_t   edge_journal_len;
    size_t   edge_journal_cap;
    uint64_t journal_base_version;

    pthread_rwlock_t rwlock;        /**< Reader-writer lock for thread safety. */

    uint64_t uid;                   /**< Process-unique id; keys the CSR cache (never reused, unlike the pointer). */

    GV_GdbNodeFreeFn on_node_free;  /**< Ext teardown hook of a layered engine (NULL = none). */
    GV_GdbEdgeFreeFn on_edge_free;
    void *hook_ctx;

    GV_GraphSchema *schema;         /**< Borrowed constraint set enforced on mutations (NULL = off). */
    char **strtab;                  /**< Interned label strings shared by entries, each after its u32 number; freed on destroy. */
    char **strtab_names;            /**< The same strings by number. */
    size_t strtab_cap;              /**< Slots in strtab (power of two, 0 when unused). */
    size_t strtab_count;            /**< Occupied strtab slots. */
    char *strtab_last;              /**< Most recently interned string, checked first. */
    size_t strtab_last_len;

    GV_GraphPropIndex *prop_index;  /**< Node property index over prop_index_keys (NULL = none). */
    char  **prop_index_keys;
    size_t  prop_index_nkeys;

    pthread_mutex_t pr_mu;          /**< Guards the PageRank cache below, and label slots filled by a reader. */
    uint64_t  pr_version;           /**< mutation_count the cached scores were computed at. */
    size_t    pr_iterations;
    float     pr_damping;
    uint64_t *pr_ids;               /**< Node ids sorted ascending (NULL = no cache). */
    float    *pr_scores;
    size_t    pr_count;
};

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

/** @brief Ascending order of two uint64_t values, for qsort and bsearch. */
static inline int gdb_u64_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

/** @brief Bytes left in @p f after the current position, or -1 when unknown. */
static inline long gdb_file_left(FILE *f) {
    long cur = ftell(f);
    if (cur < 0 || fseek(f, 0, SEEK_END) != 0) return -1;
    long end = ftell(f);
    if (end < 0 || fseek(f, cur, SEEK_SET) != 0) return -1;
    return end - cur;
}

NodeEntry *gdb_find_node_entry(const GV_GraphDB *g, uint64_t node_id);
/** @brief Entry already in the hash table, ignoring the mapped base; NULL when absent. */
NodeEntry *gdb_bucket_node(const GV_GraphDB *g, uint64_t node_id);
EdgeEntry *gdb_bucket_edge(const GV_GraphDB *g, uint64_t edge_id);

#define GV_GDB_NODES 1
#define GV_GDB_EDGES 2
/** @brief Find or load the base record @p id; NULL when absent, removed or out of memory. */
NodeEntry *gdb_base_node(GV_GraphDB *g, uint64_t id);
EdgeEntry *gdb_base_edge(GV_GraphDB *g, uint64_t id);
/** Primary label (its intern number) and weight of the edge behind an adjacency ref. */
typedef struct {
    uint32_t label;
    float weight;
} GV_GdbEdgeTag;
#define GV_GDB_NO_LABEL UINT32_MAX
/** Adjacency of one node, valid while the graph lock is held; tags parallel the refs, NULL over a v4 snapshot. */
typedef struct {
    const GV_GraphEdgeRef *out, *in;
    const GV_GdbEdgeTag *out_tag, *in_tag;
    size_t out_count, in_count;
} GV_GdbAdj;
/** @brief Adjacency of @p id without creating its entry; 0, or -1 when there is no such node. */
int gdb_node_adj(const GV_GraphDB *g, uint64_t id, GV_GdbAdj *adj);
#define GV_GDB_ADJ_BLOCK 32
/** @brief gdb_node_adj() of up to GV_GDB_ADJ_BLOCK nodes with their memory prefetched; no refs for a missing node. */
void gdb_node_adj_block(const GV_GraphDB *g, const uint64_t *ids, size_t n, GV_GdbAdj *adj);
/** @brief Property of a node or edge, borrowed until the next mutation: 1, or 0 when absent. Reads mapped records in place. */
int gdb_get_prop(const GV_GraphDB *g, int is_edge, uint64_t id, const char *key, GV_PropValue *v);
/** @brief Tag of edge @p id without creating its entry; label GV_GDB_NO_LABEL when there is no such edge. */
GV_GdbEdgeTag gdb_edge_tag(const GV_GraphDB *g, uint64_t id);
/** @brief Tags of the borrowed array @p refs, or NULL when the base has none. */
GV_GdbEdgeTag *gdb_base_tags(const GV_GraphDB *g, const GV_GraphEdgeRef *refs);
/** @brief Turn every remaining record of the kinds in @p what into entries; 0 or -1. */
int gdb_base_load_all(const GV_GraphDB *g, int what);
#define GV_GDB_RECORD_LIMIT 65536u
/** @brief Drop the unchanged entries once more than the record limit were loaded; the write lock held, no entry in use. */
void gdb_base_trim(GV_GraphDB *g);
/** @brief Free the entries of one kind that @p give_back returns to the base, and slabs left empty. */
void gdb_evict_entries(GV_GraphDB *g, int edges, int (*give_back)(GV_GraphDB *g, const void *entry));
typedef int (*GV_GdbPropFn)(void *ctx, uint64_t node_id, const GV_PropValue *v);
/** @brief Call @p fn for every node with property @p key until it returns nonzero; no entries are created for v5 records. */
void gdb_each_node_prop(const GV_GraphDB *g, const char *key, GV_GdbPropFn fn, void *ctx);
/** @brief Hold off loading by other readers, so buckets and base are seen in one state. */
void gdb_base_lock(const GV_GraphDB *g);
void gdb_base_unlock(const GV_GraphDB *g);
/** @brief Ids of the nodes without an entry (base lock held); returns how many were stored. */
size_t gdb_base_node_ids(const GV_GraphDB *g, uint64_t *out, size_t max);
void gdb_base_free(GV_GraphDB *g);
/** @brief 1 when this build reads and writes the paged format. */
int gdb_paged_supported(void);
/** @brief Write @p g as GVGR v5 (a lock held, no extension sections); 0 or -1. */
int gdb_paged_write(const GV_GraphDB *g, FILE *f);
/** @brief Open the GVGR v5 or v4 file @p f; every byte is verified first. NULL when damaged or unreadable. */
GV_GraphDB *gdb_paged_read(FILE *f, const GV_GdbLoadOps *ops);
/** @brief Store all NodeEntry (or EdgeEntry) pointers in creation order; returns how many exist, storing up to @p max. */
size_t gdb_live_entries(const GV_GraphDB *g, int edges, void **out, size_t max);
/** @brief Index @p label with the @p count ids at @p ids, which outlive the graph; 0 or -1. */
int gdb_label_index_borrow(GV_GraphDB *g, const char *label, uint64_t *ids, size_t count);
/** @brief Decode "str key, u8 type, str repr" into an owned typed value; NULL on truncation. */
const uint8_t *gdb_get_typed_prop(const uint8_t *p, const uint8_t *end, char **key, GV_PropValue *v);

/** @brief Shared copy of @p s owned by @p g (entries may point at it; never free it directly); NULL on OOM. */
char *gdb_intern(GV_GraphDB *g, const char *s);
/** @brief Number of the interned string @p s. */
static inline uint32_t gdb_intern_number(const char *s) {
    uint32_t n;
    memcpy(&n, s - sizeof(n), sizeof(n));
    return n;
}
/** @brief Number of @p s when it is interned, else GV_GDB_NO_LABEL. */
uint32_t gdb_label_number(const GV_GraphDB *g, const char *s);
EdgeEntry *gdb_find_edge_entry(const GV_GraphDB *g, uint64_t edge_id);
uint64_t *gdb_collect_all_node_ids(const GV_GraphDB *g, size_t *out_count);
void gdb_journal_break_locked(GV_GraphDB *g);
void gdb_graph_wal_close(GV_GraphDB *g);
int gdb_label_index_add(GV_GraphDB *g, const char *label, uint64_t node_id);
/** @brief Borrow the interned @p legacy label slot as a one-entry label array (cap 0). */
void gdb_labels_borrow(char **legacy, char ***labels, size_t *count, size_t *cap);

/** @brief Append @p label without duplicates: 0 added, 1 present, -1 on OOM. */
int gdb_labels_add(char ***labels, size_t *count, size_t *cap, const char *label);
/** @brief Add or remove a node/edge label (write lock held, no logging); 0 on success. */
int  gdb_label_mutate_locked(GV_GraphDB *g, int is_edge, int add, uint64_t id, const char *label);
/** Bytes per slot of an owned adjacency array: the refs, then their tags starting at arr + cap. */
#define GV_GDB_ADJ_SLOT (sizeof(GV_GraphEdgeRef) + sizeof(GV_GdbEdgeTag))
/** @brief Add an edge ref to the out (or with @p in the in) list of @p n; 0 or -1. */
int gdb_adj_add(const GV_GraphDB *g, GV_GraphNode *n, int in, uint64_t edge_id, uint64_t neighbor_id, GV_GdbEdgeTag tag);
/** @brief Note that edge @p edge_id names the missing node @p node_id, to be listed there once it is created; 0 or -1. */
int gdb_loose_add(GV_GraphDB *g, uint64_t node_id, uint64_t edge_id);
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
/** @brief Free a property list and every key and value in it. */
void gdb_prop_list_free(GV_GraphProp *head);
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

/** Atomic save (+ WAL checkpoint when @p path is the WAL base) with an optional extension. */
int  gdb_save_ex(const GV_GraphDB *g, const char *path, const GV_GdbExtWriter *ext);
/** Read a GVGR v1 to v5 snapshot body (after the 4-byte magic) into a new graph; NULL on error. */
GV_GraphDB *gdb_snapshot_read(FILE *f, const GV_GdbLoadOps *ops);
typedef void (*GV_GdbApplyFn)(void *ctx, uint8_t op, const uint8_t *p, const uint8_t *end);
/** Replay "<path>.wal" through @p apply (write lock held, logging suppressed) and keep it attached. */
int  gdb_wal_replay_attach(GV_GraphDB *g, const char *snapshot_path, GV_GdbApplyFn apply,
                           void *ctx, int *had_log);

#define GV_GDB_OUT 1
#define GV_GDB_IN  2

/** Set of node ids: a small hash table that moves ids below @p limit to a bitmap once it has grown enough. */
typedef struct {
    uint64_t *slots;
    size_t cap, count;
    uint64_t *bits;
    uint64_t limit;
    int zero;
} GV_GdbSeen;
/** @brief Empty set for ids mostly below @p limit, with room for @p expect of them; 0 or -1. */
int  gdb_seen_init(GV_GdbSeen *s, uint64_t limit, size_t expect);
void gdb_seen_free(GV_GdbSeen *s);
int  gdb_seen_has(const GV_GdbSeen *s, uint64_t id);
/** @brief Add @p id: 1 when it was new, 0 when present, -1 when out of memory. */
int  gdb_seen_add(GV_GdbSeen *s, uint64_t id);
/** @brief Append the neighbours in @p refs that are new to @p s to @p out at @p count, up to @p max; the new count. */
size_t gdb_seen_collect(GV_GdbSeen *s, const GV_GraphEdgeRef *refs, size_t n, uint64_t *out, size_t count, size_t max);

/** Breadth-first search state: ids in discovery order, the unexpanded level being [level, level_end). */
typedef struct {
    uint64_t *ids;
    size_t *parent;               /**< Slot each id was reached from, or NULL when not tracked. */
    size_t count, cap;
    size_t level, level_end;
    int fixed;                    /**< ids belongs to the caller and cannot grow. */
    GV_GdbSeen seen;
} GV_GdbReach;
/** @brief Start at @p start, storing at most @p max ids in @p out, or with @p out NULL in a growing array; 0 or -1. */
int  gdb_reach_init(GV_GdbReach *r, const GV_GraphDB *g, uint64_t start, uint64_t *out, size_t max, int parents);
void gdb_reach_free(GV_GdbReach *r);
/** @brief Expand one level along @p dirs: 0, 1 when out is full, 2 with @p hit set at an id in @p stop, or -1. */
int  gdb_reach_level(const GV_GraphDB *g, GV_GdbReach *r, int dirs, const GV_GdbSeen *stop, size_t *hit);
/** @brief Expand up to @p max_depth levels or until the caller's array is full; 0 or -1. */
int  gdb_reach_run(const GV_GraphDB *g, GV_GdbReach *r, int dirs, size_t max_depth);

/** @brief gdb_node_adj() returning @p adj, or NULL when there is no such node. */
static inline const GV_GdbAdj *gdb_adj_of(const GV_GraphDB *g, uint64_t id, GV_GdbAdj *adj) {
    return gdb_node_adj(g, id, adj) == 0 ? adj : NULL;
}
/** @brief Fill @p out with the node ids of the non-empty @p ctx and zeroed scores; 0, or -1 with @p out empty. */
int gdb_ga_scores(const GV_GAContext *ctx, GV_GraphNodeScores *out);
/** @brief Pin @p g in *@p ctx and zero one score per node in @p out: 1, 0 for an empty graph (nothing pinned), or -1. */
static inline int gdb_scores_begin(const GV_GraphDB *g, GV_GAContext **ctx, GV_GraphNodeScores *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!g || !(*ctx = gv_ga_build(g))) return -1;
    int rc = gv_ga_count(*ctx) == 0 ? 0 : gdb_ga_scores(*ctx, out) != 0 ? -1 : 1;
    if (rc != 1) gv_ga_free(*ctx);
    return rc;
}
/** @brief Release @p ctx, and the scores too when @p rc is not 0; returns @p rc. */
static inline int gdb_scores_end(GV_GAContext *ctx, GV_GraphNodeScores *out, int rc) {
    if (rc != 0) graph_node_scores_free(out);
    gv_ga_free(ctx);
    return rc;
}
/** @brief As gdb_ga_scores() with uninitialized labels. */
int gdb_ga_labels(const GV_GAContext *ctx, GV_GraphNodeLabels *out);
/** @brief Adjacency of a node of @p ctx without creating its entry: @p adj, or NULL when absent. */
const GV_GdbAdj *gv_ga_adj(const GV_GAContext *ctx, uint64_t node_id, GV_GdbAdj *adj);
/** @brief Weight of ref @p i in the out (or with @p in the in) list of @p adj. */
double gv_ga_weight(const GV_GAContext *ctx, const GV_GdbAdj *adj, int in, size_t i);

void gv_csr_cache_forget(uint64_t uid);

#endif
