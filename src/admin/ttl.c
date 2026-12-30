/**
 * @file ttl.c
 * @brief TTL (Time-to-Live) implementation.
 */

#include "admin/ttl.h"
#include "core/memory.h"
#include "core/atomic_file.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/soa_storage.h"
#include "core/utils.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "core/compat.h"
#include <pthread.h>

typedef struct GV_TTLEntry {
    size_t vector_index;
    uint64_t expire_at;
    uint64_t epoch;
    uint64_t fp;
    uint32_t gen;
    int has_fp;
    struct GV_TTLEntry *next;
    size_t heap_pos;
    int expiring;
} GV_TTLEntry;

#define TTL_NOT_IN_HEAP ((size_t)-1)
#define TTL_INITIAL_BUCKETS 1024

#define TTL_EPOCH_UNKNOWN UINT64_MAX

#define TTL_FILE_MAGIC 0x4C545647u
#define TTL_FILE_VERSION 1u
#define TTL_FILE_HEADER 48u
#define TTL_FILE_ENTRY 40u

struct GV_TTLManager {
    GV_TTLConfig config;

    GV_TTLEntry **buckets;
    size_t bucket_count;
    size_t entry_count;
    GV_TTLEntry **heap;
    size_t heap_size;
    size_t heap_cap;
    pthread_mutex_t mutex;

    uint64_t total_expired;
    uint64_t last_cleanup_time;

    GV_Database *db;
    int synced;
    uint64_t high_water;
    uint64_t hw_epoch;
    uint32_t next_gen;

    pthread_t cleanup_thread;
    int cleanup_running;
    int cleanup_stop_requested;
    int cleanup_auto;
    pthread_cond_t cleanup_cond;
    GV_Database *cleanup_db;
};

/** @brief Bucket of @p vector_index in a power-of-two table of @p bucket_count buckets. */
static size_t hash_index(size_t vector_index, size_t bucket_count) {
    return (size_t)gv_mix64((uint64_t)vector_index) & (bucket_count - 1);
}

/** @brief Link @p e into its hash bucket. */
static void bucket_link(GV_TTLManager *mgr, GV_TTLEntry *e) {
    size_t b = hash_index(e->vector_index, mgr->bucket_count);
    e->next = mgr->buckets[b];
    mgr->buckets[b] = e;
}

/** @brief Unlink @p e from its hash bucket without freeing it. */
static void bucket_unlink(GV_TTLManager *mgr, GV_TTLEntry *e) {
    GV_TTLEntry **pp = &mgr->buckets[hash_index(e->vector_index, mgr->bucket_count)];
    while (*pp) {
        if (*pp == e) { *pp = e->next; e->next = NULL; return; }
        pp = &(*pp)->next;
    }
}

/** @brief Double the bucket table once entries reach one per bucket. */
static void maybe_grow(GV_TTLManager *mgr) {
    if (mgr->entry_count < mgr->bucket_count) return;
    size_t new_count = mgr->bucket_count * 2;
    GV_TTLEntry **nb = gv_calloc(new_count, sizeof(GV_TTLEntry *));
    if (!nb) return;
    for (size_t i = 0; i < mgr->bucket_count; i++) {
        GV_TTLEntry *entry = mgr->buckets[i];
        while (entry) {
            GV_TTLEntry *next = entry->next;
            size_t b = hash_index(entry->vector_index, new_count);
            entry->next = nb[b];
            nb[b] = entry;
            entry = next;
        }
    }
    gv_free(mgr->buckets);
    mgr->buckets = nb;
    mgr->bucket_count = new_count;
}

/** @brief Store @p e at heap position @p i. */
static void heap_place(GV_TTLManager *mgr, size_t i, GV_TTLEntry *e) {
    mgr->heap[i] = e;
    e->heap_pos = i;
}

/** @brief Move the entry at @p i toward the root while it expires earlier than its parent. */
static void heap_sift_up(GV_TTLManager *mgr, size_t i) {
    GV_TTLEntry *e = mgr->heap[i];
    while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (mgr->heap[parent]->expire_at <= e->expire_at) break;
        heap_place(mgr, i, mgr->heap[parent]);
        i = parent;
    }
    heap_place(mgr, i, e);
}

/** @brief Move the entry at @p i toward the leaves while a child expires earlier. */
static void heap_sift_down(GV_TTLManager *mgr, size_t i) {
    GV_TTLEntry *e = mgr->heap[i];
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        uint64_t best = e->expire_at;
        if (l < mgr->heap_size && mgr->heap[l]->expire_at < best) { m = l; best = mgr->heap[l]->expire_at; }
        if (r < mgr->heap_size && mgr->heap[r]->expire_at < best) m = r;
        if (m == i) break;
        heap_place(mgr, i, mgr->heap[m]);
        i = m;
    }
    heap_place(mgr, i, e);
}

/** @brief Insert @p e into the expiry heap; -1 if the heap cannot grow. */
static int heap_push(GV_TTLManager *mgr, GV_TTLEntry *e) {
    if (mgr->heap_size == mgr->heap_cap) {
        size_t nc = mgr->heap_cap ? mgr->heap_cap * 2 : TTL_INITIAL_BUCKETS;
        GV_TTLEntry **nh = gv_realloc(mgr->heap, nc * sizeof(GV_TTLEntry *));
        if (!nh) return -1;
        mgr->heap = nh;
        mgr->heap_cap = nc;
    }
    heap_place(mgr, mgr->heap_size++, e);
    heap_sift_up(mgr, e->heap_pos);
    return 0;
}

/** @brief Remove @p e from the expiry heap in O(log n). */
static void heap_remove(GV_TTLManager *mgr, GV_TTLEntry *e) {
    size_t i = e->heap_pos;
    if (i == TTL_NOT_IN_HEAP) return;
    e->heap_pos = TTL_NOT_IN_HEAP;
    GV_TTLEntry *last = mgr->heap[--mgr->heap_size];
    if (i == mgr->heap_size) return;
    heap_place(mgr, i, last);
    heap_sift_up(mgr, i);
    heap_sift_down(mgr, last->heap_pos);
}

/** @brief Restore heap order after @p e's expire_at changed. */
static void heap_update(GV_TTLManager *mgr, GV_TTLEntry *e) {
    if (e->heap_pos == TTL_NOT_IN_HEAP) return;
    heap_sift_up(mgr, e->heap_pos);
    heap_sift_down(mgr, e->heap_pos);
}

static const GV_TTLConfig DEFAULT_CONFIG = {
    .default_ttl_seconds = 0,
    .cleanup_interval_seconds = 60,
    .lazy_expiration = 1,
    .max_expired_per_cleanup = 1000
};

void ttl_config_init(GV_TTLConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_TTLManager *ttl_create(const GV_TTLConfig *config) {
    GV_TTLManager *mgr = gv_calloc(1, sizeof(GV_TTLManager));
    if (!mgr) return NULL;

    mgr->config = config ? *config : DEFAULT_CONFIG;

    mgr->bucket_count = TTL_INITIAL_BUCKETS;
    mgr->buckets = gv_calloc(mgr->bucket_count, sizeof(GV_TTLEntry *));
    if (!mgr->buckets) {
        gv_free(mgr);
        return NULL;
    }

    if (pthread_mutex_init(&mgr->mutex, NULL) != 0) {
        gv_free(mgr->buckets);
        gv_free(mgr);
        return NULL;
    }

    if (pthread_cond_init(&mgr->cleanup_cond, NULL) != 0) {
        pthread_mutex_destroy(&mgr->mutex);
        gv_free(mgr->buckets);
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

/** @brief Free every entry and empty the table and heap; caller holds the mutex. */
static void clear_entries(GV_TTLManager *mgr) {
    for (size_t i = 0; i < mgr->bucket_count; i++) {
        GV_TTLEntry *entry = mgr->buckets[i];
        while (entry) {
            GV_TTLEntry *next = entry->next;
            gv_free(entry);
            entry = next;
        }
        mgr->buckets[i] = NULL;
    }
    mgr->heap_size = 0;
    mgr->entry_count = 0;
}

void ttl_destroy(GV_TTLManager *mgr) {
    if (!mgr) return;

    ttl_stop_background_cleanup(mgr);

    clear_entries(mgr);
    gv_free(mgr->buckets);
    gv_free(mgr->heap);

    pthread_cond_destroy(&mgr->cleanup_cond);
    pthread_mutex_destroy(&mgr->mutex);
    gv_free(mgr);
}

/** @brief Entry for @p vector_index, or NULL. */
static GV_TTLEntry *find_entry(GV_TTLManager *mgr, size_t vector_index) {
    GV_TTLEntry *entry = mgr->buckets[hash_index(vector_index, mgr->bucket_count)];
    while (entry) {
        if (entry->vector_index == vector_index) return entry;
        entry = entry->next;
    }
    return NULL;
}

/** @brief Unlink, unheap and free @p e; caller holds the mutex. */
static void drop_entry(GV_TTLManager *mgr, GV_TTLEntry *e) {
    bucket_unlink(mgr, e);
    heap_remove(mgr, e);
    gv_free(e);
    mgr->entry_count--;
}

/** @brief Create and index a new entry; caller holds the mutex and checked the slot is free. */
static GV_TTLEntry *insert_entry(GV_TTLManager *mgr, size_t vector_index, uint64_t expire_at,
                                 uint64_t epoch, uint64_t fp, int has_fp) {
    GV_TTLEntry *entry = gv_alloc(sizeof(GV_TTLEntry));
    if (!entry) return NULL;
    entry->vector_index = vector_index;
    entry->expire_at = expire_at;
    entry->epoch = epoch;
    entry->fp = fp;
    entry->has_fp = has_fp;
    entry->gen = ++mgr->next_gen;
    entry->expiring = 0;
    entry->heap_pos = TTL_NOT_IN_HEAP;
    entry->next = NULL;
    if (heap_push(mgr, entry) != 0) {
        gv_free(entry);
        return NULL;
    }
    bucket_link(mgr, entry);
    mgr->entry_count++;
    maybe_grow(mgr);
    return entry;
}

/** @brief Current wall-clock time in unix seconds. */
static uint64_t current_time_unix(void) {
    return (uint64_t)time(NULL);
}

/** @brief Fold @p len bytes into a running FNV-1a 64 hash. */
static uint64_t fnv64(uint64_t h, const void *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 0x100000001B3ULL; }
    return h;
}

/**
 * @brief Fingerprint of live row @p slot (vector bytes and metadata); caller holds a db lock.
 * @return 0 when the row is live and @p out is set, -1 when deleted or out of range.
 */
static int row_fingerprint(const GV_SoAStorage *rows, size_t slot, uint64_t *out) {
    if (!rows || slot >= rows->count || soa_storage_is_deleted(rows, slot) != 0) return -1;
    const float *data = soa_storage_get_data(rows, slot);
    if (!data) return -1;
    uint64_t h = fnv64(0xCBF29CE484222325ULL, data, rows->dimension * sizeof(float));
    for (const GV_Metadata *m = soa_storage_get_metadata(rows, slot); m; m = m->next) {
        static const unsigned char sep = 0xFF;
        if (m->key) h = fnv64(h, m->key, strlen(m->key));
        h = fnv64(h, &sep, 1);
        if (m->value) h = fnv64(h, m->value, strlen(m->value));
        h = fnv64(h, &sep, 1);
    }
    *out = gv_mix64(h);
    return 0;
}

/**
 * @brief Fingerprint slot @p slot of @p db together with the compaction epoch it belongs to.
 * @return 0 on success, -1 if the row is not live, -2 if a compaction kept racing the read.
 */
static int db_slot_fingerprint(GV_Database *db, size_t slot, uint64_t *fp, uint64_t *epoch) {
    for (int attempt = 0; attempt < 4; attempt++) {
        uint64_t e1 = db_compaction_epoch(db);
        pthread_rwlock_rdlock(&db->rwlock);
        int rc = row_fingerprint(db_row_store(db), slot, fp);
        pthread_rwlock_unlock(&db->rwlock);
        if (rc != 0) return -1;
        if (db_compaction_epoch(db) == e1) {
            *epoch = e1;
            return 0;
        }
    }
    return -2;
}

enum { SYNC_DROP = 0, SYNC_REFRESH = 1, SYNC_REMAP = 2, SYNC_KEEP = 3 };

typedef struct {
    size_t slot;
    uint64_t epoch;
    uint64_t fp;
    uint32_t gen;
    int has_fp;
    int action;
    size_t new_slot;
} TTLSyncRec;

typedef struct {
    uint64_t fp;
    size_t slot;
    int state;
} TTLFpSlot;

/** @brief Open-addressing insert of @p fp -> @p slot into a power-of-two table. */
static void fp_table_put(TTLFpSlot *t, size_t mask, uint64_t fp, size_t slot) {
    size_t i = (size_t)fp & mask;
    while (t[i].state) i = (i + 1) & mask;
    t[i].fp = fp;
    t[i].slot = slot;
    t[i].state = 1;
}

/** @brief Take an unclaimed slot with fingerprint @p fp; -1 if none is left. */
static int fp_table_take(TTLFpSlot *t, size_t mask, uint64_t fp, size_t *slot) {
    size_t i = (size_t)fp & mask;
    while (t[i].state) {
        if (t[i].state == 1 && t[i].fp == fp) {
            t[i].state = 2;
            *slot = t[i].slot;
            return 0;
        }
        i = (i + 1) & mask;
    }
    return -1;
}

/**
 * @brief Reconcile entries with @p db: drop deleted rows, refresh fingerprints, remap, apply default TTL.
 * @return 0 when applied, 1 when a concurrent compaction forced a retry later, -1 on error.
 */
static int ttl_sync(GV_TTLManager *mgr, GV_Database *db) {
    pthread_mutex_lock(&mgr->mutex);
    size_t n = 0;
    TTLSyncRec *recs = mgr->entry_count ? gv_calloc(mgr->entry_count, sizeof(TTLSyncRec)) : NULL;
    if (mgr->entry_count && !recs) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }
    for (size_t b = 0; b < mgr->bucket_count; b++) {
        for (GV_TTLEntry *e = mgr->buckets[b]; e; e = e->next) {
            if (e->expiring) continue;
            recs[n].slot = e->vector_index;
            recs[n].epoch = e->epoch;
            recs[n].fp = e->fp;
            recs[n].gen = e->gen;
            recs[n].has_fp = e->has_fp;
            n++;
        }
    }
    int first_sync = !mgr->synced;
    uint64_t hw = mgr->high_water, hw_epoch = mgr->hw_epoch;
    uint64_t default_ttl = mgr->config.default_ttl_seconds;
    pthread_mutex_unlock(&mgr->mutex);

    uint64_t e1 = db_compaction_epoch(db);
    int need_table = 0;
    for (size_t i = 0; i < n; i++)
        if (recs[i].has_fp && recs[i].epoch != e1) need_table = 1;

    size_t *new_slots = NULL;
    uint64_t *new_fps = NULL;
    size_t new_n = 0;
    TTLFpSlot *table = NULL;
    int rc = 0;

    pthread_rwlock_rdlock(&db->rwlock);
    const GV_SoAStorage *rows = db_row_store(db);
    size_t count = rows ? rows->count : 0;
    if (!rows) {
        rc = 1;
        goto unlock;
    }
    size_t mask = 0;
    if (need_table) {
        size_t cap = 16;
        while (cap < count * 2) cap <<= 1;
        mask = cap - 1;
        table = gv_calloc(cap, sizeof(TTLFpSlot));
        if (!table) { rc = -1; goto unlock; }
        for (size_t s = 0; s < count; s++) {
            uint64_t fp;
            if (row_fingerprint(rows, s, &fp) == 0) fp_table_put(table, mask, fp, s);
        }
    }
    for (size_t i = 0; i < n; i++) {
        TTLSyncRec *r = &recs[i];
        if (r->has_fp && r->epoch != e1) {
            r->action = fp_table_take(table, mask, r->fp, &r->new_slot) == 0 ? SYNC_REMAP : SYNC_DROP;
        } else if (r->has_fp && r->epoch == e1) {
            r->action = soa_storage_is_deleted(rows, r->slot) == 0 ? SYNC_KEEP : SYNC_DROP;
        } else {
            r->action = row_fingerprint(rows, r->slot, &r->fp) == 0 ? SYNC_REFRESH : SYNC_DROP;
        }
    }
    if (!first_sync && hw_epoch == e1 && default_ttl > 0 && count > hw) {
        new_slots = gv_alloc((count - hw) * sizeof(size_t));
        new_fps = gv_alloc((count - hw) * sizeof(uint64_t));
        if (!new_slots || !new_fps) { rc = -1; goto unlock; }
        for (size_t s = (size_t)hw; s < count; s++) {
            if (row_fingerprint(rows, s, &new_fps[new_n]) == 0) new_slots[new_n++] = s;
        }
    }
unlock:
    pthread_rwlock_unlock(&db->rwlock);
    gv_free(table);
    if (rc == 0 && db_compaction_epoch(db) != e1) rc = 1;
    if (rc != 0) {
        gv_free(recs);
        gv_free(new_slots);
        gv_free(new_fps);
        return rc;
    }

    pthread_mutex_lock(&mgr->mutex);
    GV_TTLEntry **moved = n ? gv_alloc(n * sizeof(GV_TTLEntry *)) : NULL;
    size_t moved_n = 0;
    for (size_t i = 0; i < n; i++) {
        TTLSyncRec *r = &recs[i];
        GV_TTLEntry *e = find_entry(mgr, r->slot);
        if (!e || e->gen != r->gen || e->expiring) continue;
        if (r->action == SYNC_DROP) {
            drop_entry(mgr, e);
        } else if (r->action == SYNC_REFRESH) {
            e->fp = r->fp;
            e->has_fp = 1;
            e->epoch = e1;
        } else if (r->action == SYNC_KEEP) {
            e->epoch = e1;
        } else if (r->new_slot == e->vector_index) {
            e->epoch = e1;
        } else if (moved) {
            bucket_unlink(mgr, e);
            e->vector_index = r->new_slot;
            e->epoch = e1;
            moved[moved_n++] = e;
        } else {
            drop_entry(mgr, e);
        }
    }
    for (size_t i = 0; i < moved_n; i++) {
        GV_TTLEntry *e = moved[i];
        if (find_entry(mgr, e->vector_index)) {
            heap_remove(mgr, e);
            gv_free(e);
            mgr->entry_count--;
        } else {
            bucket_link(mgr, e);
        }
    }
    gv_free(moved);
    uint64_t now = current_time_unix();
    for (size_t i = 0; i < new_n; i++) {
        if (!find_entry(mgr, new_slots[i]))
            insert_entry(mgr, new_slots[i], now + default_ttl, e1, new_fps[i], 1);
    }
    mgr->high_water = count;
    mgr->hw_epoch = e1;
    mgr->synced = 1;
    pthread_mutex_unlock(&mgr->mutex);

    gv_free(recs);
    gv_free(new_slots);
    gv_free(new_fps);
    return 0;
}

int ttl_set(GV_TTLManager *mgr, size_t vector_index, uint64_t ttl_seconds) {
    if (!mgr) return -1;

    if (ttl_seconds == 0) {
        return ttl_remove(mgr, vector_index);
    }

    uint64_t expire_at = current_time_unix() + ttl_seconds;
    return ttl_set_absolute(mgr, vector_index, expire_at);
}

int ttl_set_absolute(GV_TTLManager *mgr, size_t vector_index, uint64_t expire_at_unix) {
    if (!mgr) return -1;

    if (expire_at_unix == 0) {
        return ttl_remove(mgr, vector_index);
    }

    pthread_mutex_lock(&mgr->mutex);
    GV_Database *db = mgr->db;
    pthread_mutex_unlock(&mgr->mutex);

    uint64_t fp = 0, epoch = 0;
    int has_fp = 0;
    if (db) {
        if (db_slot_fingerprint(db, vector_index, &fp, &epoch) != 0) return -1;
        has_fp = 1;
    }

    pthread_mutex_lock(&mgr->mutex);

    GV_TTLEntry *entry = find_entry(mgr, vector_index);
    if (entry) {
        int claimed = entry->expiring;
        if (!claimed) {
            entry->expire_at = expire_at_unix;
            if (has_fp) {
                entry->fp = fp;
                entry->epoch = epoch;
                entry->has_fp = 1;
                entry->gen = ++mgr->next_gen;
            }
            heap_update(mgr, entry);
        }
        pthread_mutex_unlock(&mgr->mutex);
        return claimed ? -1 : 0;
    }

    entry = insert_entry(mgr, vector_index, expire_at_unix, epoch, fp, has_fp);
    pthread_mutex_unlock(&mgr->mutex);
    return entry ? 0 : -1;
}

int ttl_get(const GV_TTLManager *mgr, size_t vector_index, uint64_t *expire_at) {
    if (!mgr || !expire_at) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    GV_TTLEntry *entry = find_entry((GV_TTLManager *)mgr, vector_index);
    *expire_at = entry ? entry->expire_at : 0;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return 0;
}

int ttl_remove(GV_TTLManager *mgr, size_t vector_index) {
    if (!mgr) return -1;

    pthread_mutex_lock(&mgr->mutex);
    GV_TTLEntry *entry = find_entry(mgr, vector_index);
    int result = -1;
    if (entry && !entry->expiring) {
        drop_entry(mgr, entry);
        result = 0;
    }
    pthread_mutex_unlock(&mgr->mutex);

    return result;
}

int ttl_is_expired(const GV_TTLManager *mgr, size_t vector_index) {
    if (!mgr) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    GV_TTLEntry *entry = find_entry((GV_TTLManager *)mgr, vector_index);
    int expired = (entry && entry->expire_at <= current_time_unix()) ? 1 : 0;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return expired;
}

int ttl_get_remaining(const GV_TTLManager *mgr, size_t vector_index, uint64_t *remaining_seconds) {
    if (!mgr || !remaining_seconds) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    GV_TTLEntry *entry = find_entry((GV_TTLManager *)mgr, vector_index);
    *remaining_seconds = 0;
    if (entry) {
        uint64_t now = current_time_unix();
        if (entry->expire_at > now) *remaining_seconds = entry->expire_at - now;
    }
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return 0;
}

/**
 * @brief Delete @p slot only if it is live and (when @p has_fp) still has fingerprint @p fp.
 * @return 0 deleted, -2 row changed or gone (entry needs a sync), -1 delete failed.
 */
static int delete_if_unchanged(GV_Database *db, size_t slot, uint64_t fp, int has_fp) {
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    uint64_t cur = 0;
    uint64_t seq = 0;
    int status;
    if (row_fingerprint(db_row_store(db), slot, &cur) != 0 || (has_fp && cur != fp)) {
        status = -2;
    } else {
        status = db_delete_vector_by_index_locked(db, slot);
        if (status == 0) seq = db_cdc_reserve_locked(db);
    }
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (status == 0) db_emit_change_seq(db, seq, GV_CDC_DELETE, GV_EVENT_DELETE, slot, NULL, 0);
    return status;
}

/** @brief Refresh fingerprint and epoch of the TTL entry at @p slot after a failed identity check. */
static void ttl_refresh_claim(GV_TTLManager *mgr, GV_Database *db, size_t slot) {
    uint64_t fp = 0, epoch = 0;
    if (db_slot_fingerprint(db, slot, &fp, &epoch) != 0) return;
    pthread_mutex_lock(&mgr->mutex);
    GV_TTLEntry *entry = find_entry(mgr, slot);
    if (entry) {
        entry->fp = fp;
        entry->epoch = epoch;
        entry->has_fp = 1;
        entry->gen = ++mgr->next_gen;
    }
    pthread_mutex_unlock(&mgr->mutex);
}

typedef struct {
    size_t slot;
    uint64_t fp;
    int has_fp;
} TTLClaim;

int ttl_cleanup_expired(GV_TTLManager *mgr, GV_Database *db) {
    if (!mgr || !db) return -1;

    int row_backed = db_row_store(db) != NULL;
    if (row_backed && ttl_sync(mgr, db) < 0) return -1;

    pthread_mutex_lock(&mgr->mutex);

    uint64_t now = current_time_unix();
    size_t expired_count = 0;
    size_t max_expire = mgr->config.max_expired_per_cleanup;
    if (max_expire == 0) {
        mgr->last_cleanup_time = now;
        pthread_mutex_unlock(&mgr->mutex);
        return 0;
    }

    size_t want = max_expire < mgr->heap_size ? max_expire : mgr->heap_size;
    TTLClaim *claims = want ? gv_alloc(want * sizeof(TTLClaim)) : NULL;
    if (want && !claims) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    while (expired_count < want && mgr->heap_size > 0 && mgr->heap[0]->expire_at <= now) {
        GV_TTLEntry *entry = mgr->heap[0];
        heap_remove(mgr, entry);
        entry->expiring = 1;
        claims[expired_count].slot = entry->vector_index;
        claims[expired_count].fp = entry->fp;
        claims[expired_count].has_fp = entry->has_fp;
        expired_count++;
    }

    pthread_mutex_unlock(&mgr->mutex);

    int deleted_count = 0;
    db_wal_batch_begin();
    for (size_t i = 0; i < expired_count; i++) {
        int status = row_backed
            ? delete_if_unchanged(db, claims[i].slot, claims[i].fp, claims[i].has_fp)
            : (db_delete_vector_by_index(db, claims[i].slot) == 0 ? 0 : -1);
        if (status == -2 && row_backed) {
            ttl_refresh_claim(mgr, db, claims[i].slot);
            pthread_mutex_lock(&mgr->mutex);
            GV_TTLEntry *fresh = find_entry(mgr, claims[i].slot);
            uint64_t fp = fresh ? fresh->fp : 0;
            int has_fp = fresh ? fresh->has_fp : 0;
            pthread_mutex_unlock(&mgr->mutex);
            if (has_fp) status = delete_if_unchanged(db, claims[i].slot, fp, has_fp);
        }
        pthread_mutex_lock(&mgr->mutex);
        GV_TTLEntry *entry = find_entry(mgr, claims[i].slot);
        if (status == 0) {
            if (entry) drop_entry(mgr, entry);
            mgr->total_expired++;
            deleted_count++;
        } else if (entry) {
            entry->expiring = 0;
            if (heap_push(mgr, entry) != 0) drop_entry(mgr, entry);
        }
        pthread_mutex_unlock(&mgr->mutex);
    }
    if (db_wal_batch_end() != 0) deleted_count = -1;

    gv_free(claims);

    pthread_mutex_lock(&mgr->mutex);
    mgr->last_cleanup_time = now;
    pthread_mutex_unlock(&mgr->mutex);

    return deleted_count;
}

/** @brief Background loop: run a cleanup pass every cleanup_interval_seconds until stopped. */
static void *cleanup_thread_func(void *arg) {
    GV_TTLManager *mgr = (GV_TTLManager *)arg;

    pthread_mutex_lock(&mgr->mutex);

    while (!mgr->cleanup_stop_requested) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += (time_t)mgr->config.cleanup_interval_seconds;

        int rc = pthread_cond_timedwait(&mgr->cleanup_cond, &mgr->mutex, &ts);

        if (mgr->cleanup_stop_requested) {
            break;
        }

        if (rc == 0 || rc == ETIMEDOUT) {
            GV_Database *db = mgr->cleanup_db;
            pthread_mutex_unlock(&mgr->mutex);
            ttl_cleanup_expired(mgr, db);
            pthread_mutex_lock(&mgr->mutex);
        }
    }

    pthread_mutex_unlock(&mgr->mutex);
    return NULL;
}

int ttl_start_background_cleanup(GV_TTLManager *mgr, GV_Database *db) {
    if (!mgr || !db) return -1;

    pthread_mutex_lock(&mgr->mutex);

    if (mgr->cleanup_running) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    mgr->cleanup_db = db;
    mgr->cleanup_stop_requested = 0;
    mgr->cleanup_running = 1;
    mgr->cleanup_auto = 0;

    pthread_mutex_unlock(&mgr->mutex);

    if (pthread_create(&mgr->cleanup_thread, NULL, cleanup_thread_func, mgr) != 0) {
        pthread_mutex_lock(&mgr->mutex);
        mgr->cleanup_running = 0;
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    return 0;
}

void ttl_stop_background_cleanup(GV_TTLManager *mgr) {
    if (!mgr) return;

    pthread_mutex_lock(&mgr->mutex);

    if (!mgr->cleanup_running) {
        pthread_mutex_unlock(&mgr->mutex);
        return;
    }

    mgr->cleanup_stop_requested = 1;
    pthread_cond_signal(&mgr->cleanup_cond);

    pthread_mutex_unlock(&mgr->mutex);

    pthread_join(mgr->cleanup_thread, NULL);

    pthread_mutex_lock(&mgr->mutex);
    mgr->cleanup_running = 0;
    mgr->cleanup_auto = 0;
    mgr->cleanup_db = NULL;
    pthread_mutex_unlock(&mgr->mutex);
}

int ttl_is_background_cleanup_running(const GV_TTLManager *mgr) {
    if (!mgr) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    int running = mgr->cleanup_running;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);

    return running;
}

int ttl_bind_database(GV_TTLManager *mgr, GV_Database *db) {
    if (!mgr) return -1;

    pthread_mutex_lock(&mgr->mutex);
    int auto_running = mgr->cleanup_running && mgr->cleanup_auto;
    GV_Database *old = mgr->db;
    pthread_mutex_unlock(&mgr->mutex);
    if (auto_running && old != db) ttl_stop_background_cleanup(mgr);

    pthread_mutex_lock(&mgr->mutex);
    if (mgr->db != db) {
        mgr->db = db;
        mgr->synced = 0;
    }
    int lazy = mgr->config.lazy_expiration;
    pthread_mutex_unlock(&mgr->mutex);
    if (!db) return 0;

    if (db_row_store(db) && ttl_sync(mgr, db) < 0) return -1;

    if (!lazy && ttl_is_background_cleanup_running(mgr) == 0) {
        if (ttl_start_background_cleanup(mgr, db) != 0) return -1;
        pthread_mutex_lock(&mgr->mutex);
        mgr->cleanup_auto = 1;
        pthread_mutex_unlock(&mgr->mutex);
    }
    return 0;
}

int ttl_get_stats(const GV_TTLManager *mgr, GV_TTLStats *stats) {
    if (!mgr || !stats) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    stats->total_vectors_with_ttl = mgr->entry_count;
    stats->total_expired = mgr->total_expired;
    stats->last_cleanup_time = mgr->last_cleanup_time;
    stats->next_expiration_time = mgr->heap_size ? mgr->heap[0]->expire_at : 0;

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return 0;
}

int ttl_set_bulk(GV_TTLManager *mgr, const size_t *indices, size_t count, uint64_t ttl_seconds) {
    if (!mgr || !indices || count == 0) return -1;

    int success_count = 0;
    for (size_t i = 0; i < count; i++) {
        if (ttl_set(mgr, indices[i], ttl_seconds) == 0) {
            success_count++;
        }
    }

    return success_count;
}

int ttl_get_expiring_before(const GV_TTLManager *mgr, uint64_t before_unix,
                                size_t *indices, size_t max_indices) {
    if (!mgr || !indices || max_indices == 0) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    size_t found = 0;
    size_t *stack = mgr->heap_size ? gv_alloc(mgr->heap_size * sizeof(size_t)) : NULL;
    size_t sp = 0;
    if (stack) stack[sp++] = 0;
    while (sp > 0 && found < max_indices) {
        size_t i = stack[--sp];
        const GV_TTLEntry *entry = mgr->heap[i];
        if (entry->expire_at >= before_unix) continue;
        indices[found++] = entry->vector_index;
        size_t l = 2 * i + 1;
        if (l + 1 < mgr->heap_size) stack[sp++] = l + 1;
        if (l < mgr->heap_size) stack[sp++] = l;
    }
    gv_free(stack);

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return (int)found;
}

int ttl_save(const GV_TTLManager *mgr, const char *path) {
    if (!mgr || !path) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    size_t n = mgr->entry_count;
    size_t size = TTL_FILE_HEADER + n * TTL_FILE_ENTRY + 4;
    uint8_t *buf = gv_alloc(size);
    if (!buf) {
        pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
        return -1;
    }
    gv_put_u32(buf, TTL_FILE_MAGIC);
    gv_put_u32(buf + 4, TTL_FILE_VERSION);
    gv_put_u64(buf + 8, (uint64_t)n);
    gv_put_u64(buf + 16, mgr->total_expired);
    memset(buf + 24, 0, TTL_FILE_HEADER - 24);
    uint8_t *p = buf + TTL_FILE_HEADER;
    for (size_t b = 0; b < mgr->bucket_count; b++) {
        for (const GV_TTLEntry *e = mgr->buckets[b]; e; e = e->next) {
            gv_put_u64(p, (uint64_t)e->vector_index);
            gv_put_u64(p + 8, e->expire_at);
            gv_put_u64(p + 16, e->epoch);
            gv_put_u64(p + 24, e->fp);
            gv_put_u32(p + 32, (uint32_t)e->has_fp);
            gv_put_u32(p + 36, 0);
            p += TTL_FILE_ENTRY;
        }
    }
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);

    gv_put_u32(p, gv_crc32(buf, size - 4));
    int rc = gv_atomic_write_file(path, buf, size);
    gv_free(buf);
    return rc;
}

int ttl_load(GV_TTLManager *mgr, const char *path) {
    if (!mgr || !path) return -1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint8_t hdr[TTL_FILE_HEADER];
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) ||
        gv_get_u32(hdr) != TTL_FILE_MAGIC || gv_get_u32(hdr + 4) != TTL_FILE_VERSION) {
        fclose(f);
        return -1;
    }
    uint64_t n = gv_get_u64(hdr + 8);
    if (n > (SIZE_MAX - TTL_FILE_HEADER - 4) / TTL_FILE_ENTRY) {
        fclose(f);
        return -1;
    }
    size_t size = TTL_FILE_HEADER + (size_t)n * TTL_FILE_ENTRY + 4;
    uint8_t *buf = gv_alloc(size);
    if (!buf) {
        fclose(f);
        return -1;
    }
    memcpy(buf, hdr, sizeof(hdr));
    size_t rest = size - sizeof(hdr);
    int extra = 0;
    int ok = fread(buf + sizeof(hdr), 1, rest, f) == rest;
    if (ok) {
        unsigned char probe;
        extra = fread(&probe, 1, 1, f) != 0;
    }
    fclose(f);
    if (!ok || extra || gv_crc32(buf, size - 4) != gv_get_u32(buf + size - 4)) {
        gv_free(buf);
        return -1;
    }

    pthread_mutex_lock(&mgr->mutex);
    int busy = 0;
    for (size_t b = 0; b < mgr->bucket_count && !busy; b++)
        for (const GV_TTLEntry *e = mgr->buckets[b]; e; e = e->next)
            if (e->expiring) { busy = 1; break; }
    if (busy) {
        pthread_mutex_unlock(&mgr->mutex);
        gv_free(buf);
        return -1;
    }
    clear_entries(mgr);
    mgr->total_expired = gv_get_u64(buf + 16);
    mgr->synced = 0;
    int rc = 0;
    const uint8_t *p = buf + TTL_FILE_HEADER;
    for (uint64_t i = 0; i < n; i++, p += TTL_FILE_ENTRY) {
        size_t slot = (size_t)gv_get_u64(p);
        uint64_t expire_at = gv_get_u64(p + 8);
        if (expire_at == 0 || find_entry(mgr, slot)) continue;
        int has_fp = gv_get_u32(p + 32) ? 1 : 0;
        if (!insert_entry(mgr, slot, expire_at, has_fp ? TTL_EPOCH_UNKNOWN : 0,
                          gv_get_u64(p + 24), has_fp)) {
            rc = -1;
            break;
        }
    }
    if (rc != 0) clear_entries(mgr);
    pthread_mutex_unlock(&mgr->mutex);
    gv_free(buf);
    return rc;
}
