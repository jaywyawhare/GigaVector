#ifndef GV_COLD_STATE_H
#define GV_COLD_STATE_H

#include "cold_internal.h"

#include "core/id_map.h"

/**
 * @file cold_state.h
 * @brief Open index handle, snapshots and batched block loading, shared by the cold index's source files.
 */

#define COLD_COMMIT_TOKENS   128
#define COLD_LEASE_SUFFIX    ".lease"
#define COLD_AUTO_NPROBE     48
#define COLD_MIN_GROUPS       64
#define COLD_OLD_GROUPS       8
#define COLD_GROUP_SPREAD    3
#define COLD_SCAN_BYTES      (512u * 1024)
#define COLD_AUTO_RERANK     100
#define COLD_FILTER_BYTES    ((size_t)128 << 20)
#define COLD_MAX_K           ((size_t)1 << 20)

/** An immutable object of appended rows and deleted ids, loaded on first use. */
typedef struct {
    atomic_int refs;
    ColdId id;
    uint32_t rows;
    uint32_t dels;
    uint32_t crc;
    uint32_t extra_len;
    _Atomic(uint8_t *) data;
    _Atomic(uint8_t *) extra;   /**< Records of the appended rows, read only by queries that need them. */
    _Atomic(ColdAux *) aux;     /**< Indexes built in memory from @c extra. */
} ColdBlob;

typedef struct {
    atomic_int refs;
    ColdId id;
    uint8_t *root_bytes;
    size_t root_len;
    uint32_t version;
    ColdRoot root;
    _Atomic(ColdGroup *) *groups;
    _Atomic(ColdAux *) aux;
} ColdSeg;

typedef struct {
    ColdSeg *seg;
    ColdBlob *dead;
} ColdSegRef;

/** Newest pending write of one id. */
typedef struct {
    uint64_t id;
    uint32_t log;
    uint32_t row;
} ColdPending;

typedef struct {
    size_t count;
    ColdPending items[];
} ColdPendingSet;

/** An object that left the manifest: with which one, and when. */
typedef struct {
    ColdId id;
    uint64_t seq;
    int64_t time;
} ColdRetired;

/** One published state of the index. */
typedef struct ColdSnap {
    atomic_int refs;
    GV_ColdIndex *owner;       /**< Handle whose list of snapshots in use holds this one. */
    struct ColdSnap *newer;
    struct ColdSnap *older;
    uint64_t seq;
    ColdId tokens[COLD_COMMIT_TOKENS];
    uint32_t ntokens;
    char etag[GV_OBJECT_ETAG_MAX];
    size_t nsegs;
    ColdSegRef *segs;
    size_t nlogs;
    ColdBlob **logs;
    _Atomic(ColdPendingSet *) pending;
    size_t nretired;
    ColdRetired *retired;      /**< Oldest first; dropped entries raise the floors. */
    int64_t floor_time;        /**< Objects neither live nor retired may have left the manifest as late as this. */
    uint64_t floor_seq;
    int forgets;               /**< This snapshot was given its own shortened @c retired. */
} ColdSnap;

/** A stored promise that objects of manifest @c seq and later are in use until @c expires. */
typedef struct {
    ColdId id;
    uint64_t seq;
    int64_t start;
    int64_t expires;           /**< 0 when none is held. */
} ColdLease;

typedef struct ColdFlight ColdFlight;
/** @brief Queries that read or wait for @p w; the caller holds fetch_mu. */
size_t gv_cold_flight_refs(const ColdFlight *w);

struct GV_ColdIndex {
    GV_ObjectStore *store;
    char *prefix;
    char *manifest_key;
    char *tmp_dir;
    size_t dim;
    GV_DistanceType metric;
    ColdCodec codec;
    ColdCache *cache;
    uint64_t cache_bytes;
    size_t rows_per_list;
    size_t threads;
    size_t filter_copies;
    size_t max_segments;
    atomic_size_t nprobe;
    atomic_size_t rerank;
    pthread_mutex_t snap_mu;
    pthread_mutex_t commit_mu;
    ColdSnap *snap;
    ColdSnap *snaps;           /**< Every snapshot in use, newest first; guarded by snap_mu. */
    pthread_mutex_t lease_mu;
    ColdLease lease;
    uint32_t lease_sec;
    size_t code_bytes;         /**< Codes a filtered query reads at first beyond the near lists, at most. */
    pthread_mutex_t fetch_mu;
    pthread_cond_t fetch_cv;
    pthread_cond_t memory_cv;
    GV_IdMap flights;       /**< Reads other queries may wait for. */
    uint64_t memory_limit;
    uint64_t memory_used;
    uint64_t memory_peak;
    uint64_t memory_last;   /**< Tickets handed out and called up, so that waiting requests are served in order. */
    uint64_t memory_next;
};

typedef enum { CHECK_NONE, CHECK_TRAILER, CHECK_GIVEN, CHECK_POSTINGS } ColdCheck;

/** One verified read: @c len bytes at @c off of an object part. */
typedef struct {
    ColdId id;
    const char *suffix;
    uint32_t part;
    uint32_t off;
    uint32_t len;
    uint8_t *buf;
    ColdCheck check;
    uint32_t crc;
    uint32_t nblocks;            /**< CHECK_POSTINGS: adjacent blocks that make up the read. */
    const ColdPostBlock *blocks;
    uint32_t run_off;
    int in_run;
    int no_cache;
    int done;
    int status;
} ColdFetch;

typedef enum {
    LOAD_RAW,    /**< Buffer supplied by the caller. */
    LOAD_OWN,    /**< Buffer freed with the load. */
    LOAD_BLOB,   /**< Contents of a write object. */
    LOAD_EXTRA,  /**< Records of a write object. */
    LOAD_GROUP,  /**< Second-level block of a segment. */
    LOAD_AUX     /**< Attribute and text directory of a segment. */
} ColdLoadKind;

typedef struct {
    ColdLoadKind kind;
    void *owner;
    size_t group;
} ColdLoadItem;

/** Reads issued as one batch, and what each becomes. */
typedef struct {
    ColdFetch *fetch;
    ColdLoadItem *item;
    size_t count;
    size_t cap;
    GV_ColdIndex *owner;
    uint64_t held;       /**< Bytes granted of the owner's memory limit. */
} ColdLoad;

static inline uint64_t blob_size(uint64_t rows, uint64_t dels, size_t dim) {
    return 8 + (rows + dels) * 8 + rows * dim * 4;
}

static inline const uint64_t *blob_ids(const uint8_t *data) {
    return (const uint64_t *)(const void *)(data + 8);
}

static inline const float *blob_vectors(const ColdBlob *b, const uint8_t *data) {
    return (const float *)(const void *)(data + 8 + ((size_t)b->rows + b->dels) * 8);
}

static inline ColdCacheKey fetch_key(const ColdFetch *f, uint32_t off) {
    return (ColdCacheKey){f->id, f->part, off};
}

/** @brief Read of the checksummed block at @p a of segment @p id. */
static inline ColdFetch block_fetch(ColdId id, ColdAddr a, uint8_t *buf) {
    return (ColdFetch){.id = id, .part = a.part, .off = a.off, .len = a.len, .buf = buf, .check = CHECK_TRAILER};
}

/** @brief Round trips a batch of @p gets reads takes, its @p bytes priced in as well. */
double gv_cold_batch_cost(double gets, double bytes);
/** @brief Fill every fetch with verified bytes from the cache or the store, rereading damaged blocks once. 0 or GV_COLD_*. */
int gv_cold_fetch_all(GV_ColdIndex *ci, ColdFetch *f, size_t n, GV_ColdStats *st);

void gv_cold_load_free(ColdLoad *l);
/** @brief Queue one read; gv_cold_load_run() allocates its buffer unless @p kind is LOAD_RAW. 0 or -1. */
int gv_cold_load_add(ColdLoad *l, ColdFetch f, ColdLoadKind kind, void *owner, size_t group);
/** @brief Queue a segment's group unless it is loaded; 0 or -1. */
int gv_cold_load_group(ColdLoad *l, ColdSeg *s, size_t g);
/** @brief Queue a segment's directory unless it is loaded or absent; 0 or -1. */
int gv_cold_load_aux(ColdLoad *l, ColdSeg *s);
/** @brief Queue the snapshot's pending writes and dead lists, with the pending rows' records if @p extra. 0 or -1. */
int gv_cold_load_writes(ColdLoad *l, const GV_ColdIndex *ci, const ColdSnap *s, int extra);
/** @brief Wait for memory, fetch everything queued and publish what belongs to a segment or write object. 0 or GV_COLD_*. */
int gv_cold_load_run(GV_ColdIndex *ci, ColdLoad *l, GV_ColdStats *st);

/** @brief In-memory indexes of a write object whose records are loaded, built on first use; NULL when malformed. */
const ColdAux *gv_cold_blob_aux(ColdBlob *b);
/** @brief Newest pending write of every id, sorted by id; the logs must be loaded. NULL when out of memory. */
const ColdPendingSet *gv_cold_pending(ColdSnap *s);
/** @brief Newest pending write of @p id, or NULL. */
const ColdPending *gv_cold_pending_find(const ColdPendingSet *p, uint64_t id);
/** @brief 1 when segment row @p id has been neither deleted nor replaced. */
int gv_cold_row_live(const ColdSegRef *r, const ColdPendingSet *p, uint64_t id);

ColdSnap *gv_cold_snap_acquire(GV_ColdIndex *ci);
void gv_cold_snap_release(ColdSnap *s);
/** @brief Copy of @p base's segments and logs with room for one more of each; NULL when out of memory. */
ColdSnap *gv_cold_snap_copy(const ColdSnap *base);

/** Produce the successor of @p base; 0 and *@p next, or GV_COLD_*. */
typedef int (*ColdMutate)(GV_ColdIndex *ci, const ColdSnap *base, ColdSnap **next, void *arg);
/** @brief Apply @p fn to the newest manifest and publish the result; see its definition. 0 or GV_COLD_*. */
int gv_cold_commit(GV_ColdIndex *ci, ColdMutate fn, void *arg, int *attempted);

/** @brief Note in @p next, whose seq is set, which objects of @p base it no longer references; 0 or -1. */
int gv_cold_retire(const ColdSnap *base, ColdSnap *next);
/** @brief Store @p l for manifest @p seq unless it still holds for half of @p seconds; a build's never outlives a lapse. 0 or -1. */
int gv_cold_lease_renew(GV_ColdIndex *ci, ColdLease *l, uint64_t seq, int64_t seconds, int build);
/** @brief Renew the lease on what this handle reads, if it was opened with one; 0 or -1. */
int gv_cold_lease_read(GV_ColdIndex *ci);
/** @brief Renew the lease of a build on manifest @p seq; 0, or -1 when it failed or had lapsed. */
int gv_cold_lease_build(GV_ColdIndex *ci, ColdLease *l, uint64_t seq);
void gv_cold_lease_end(GV_ColdIndex *ci, ColdLease *l);

#endif
