#include "storage/transaction.h"
#include "storage/soa_storage.h"
#include "storage/wal.h"
#include "storage/db_internal.h"
#include "schema/vector.h"
#include "core/memory.h"
#include "core/log.h"

#include <math.h>
#include <string.h>
#include <pthread.h>

struct GV_DBTxn {
    GV_Database *db;
    uint64_t read_version;
    uint64_t compaction_epoch;  /**< Slot numbering the staged deletes refer to. */
    GV_TxnState state;
    size_t dimension;
    float **ins_data;  size_t ins_n, ins_cap;
    size_t *del_idx;   size_t del_n, del_cap;
};

GV_DBTxn *db_begin(GV_Database *db) {
    if (!db) return NULL;
    GV_DBTxn *t = (GV_DBTxn *)gv_calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->db = db;
    t->dimension = db->dimension;
    t->state = GV_TXN_ACTIVE;
    pthread_mutex_lock(&db->txn_mutex);
    t->read_version = __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST);
    t->compaction_epoch = db_compaction_epoch(db);
    if (db->txn_active_count == db->txn_active_cap) {
        size_t nc = db->txn_active_cap ? db->txn_active_cap * 2 : 8;
        uint64_t *na = (uint64_t *)gv_realloc(db->txn_active_versions, nc * sizeof(uint64_t));
        if (!na) { pthread_mutex_unlock(&db->txn_mutex); gv_free(t); return NULL; }
        db->txn_active_versions = na;
        db->txn_active_cap = nc;
    }
    db->txn_active_versions[db->txn_active_count++] = t->read_version;
    pthread_mutex_unlock(&db->txn_mutex);
    return t;
}

GV_TxnState db_txn_state(const GV_DBTxn *t) { return t ? t->state : GV_TXN_ABORTED; }
uint64_t db_txn_read_version(const GV_DBTxn *t) { return t ? t->read_version : 0; }

/** One transaction stages at most this much vector data and this many deletes. */
#define GV_TXN_MAX_STAGED_BYTES ((size_t)256 << 20)
#define GV_TXN_MAX_DELETES      ((size_t)1 << 22)

int db_txn_add_vector(GV_DBTxn *t, const float *data, size_t dimension) {
    if (!t || !data || t->state != GV_TXN_ACTIVE || dimension != t->dimension) return -1;
    if (!db_vector_is_finite(data, dimension)) return -1;
    if (t->ins_n + 1 > GV_TXN_MAX_STAGED_BYTES / (dimension * sizeof(float))) return -1;
    if (t->ins_n == t->ins_cap) {
        size_t nc = t->ins_cap ? t->ins_cap * 2 : 8;
        float **na = (float **)gv_realloc(t->ins_data, nc * sizeof(float *));
        if (!na) return -1;
        t->ins_data = na; t->ins_cap = nc;
    }
    float *copy = (float *)gv_alloc(dimension * sizeof(float));
    if (!copy) return -1;
    memcpy(copy, data, dimension * sizeof(float));
    t->ins_data[t->ins_n++] = copy;
    return 0;
}

int db_txn_delete(GV_DBTxn *t, size_t vector_index) {
    if (!t || t->state != GV_TXN_ACTIVE || t->del_n >= GV_TXN_MAX_DELETES) return -1;
    if (t->del_n == t->del_cap) {
        size_t nc = t->del_cap ? t->del_cap * 2 : 8;
        size_t *nd = (size_t *)gv_realloc(t->del_idx, nc * sizeof(size_t));
        if (!nd) return -1;
        t->del_idx = nd; t->del_cap = nc;
    }
    t->del_idx[t->del_n++] = vector_index;
    return 0;
}

static int txn_is_deleted_locally(const GV_DBTxn *t, size_t idx) {
    for (size_t i = 0; i < t->del_n; i++) if (t->del_idx[i] == idx) return 1;
    return 0;
}

/** @brief Forget a transaction that read @p version. */
static void txn_deregister(GV_Database *db, uint64_t version) {
    pthread_mutex_lock(&db->txn_mutex);
    for (size_t i = 0; i < db->txn_active_count; i++) {
        if (db->txn_active_versions[i] == version) {
            db->txn_active_versions[i] = db->txn_active_versions[db->txn_active_count - 1];
            db->txn_active_count--;
            break;
        }
    }
    pthread_mutex_unlock(&db->txn_mutex);
}

static void txn_free(GV_DBTxn *t) {
    if (t->db != NULL) txn_deregister(t->db, t->read_version);
    for (size_t i = 0; i < t->ins_n; i++) gv_free(t->ins_data[i]);
    gv_free(t->ins_data);
    gv_free(t->del_idx);
    gv_free(t);
}

/** @brief Insert a hit into the @p k nearest results so far, taking over @p vec; a hit too far away is freed. */
static void txn_push(GV_SearchResult *results, size_t k, size_t *n, float dist, size_t id, GV_Vector *vec) {
    if (*n == k) {
        if (!(dist < results[k - 1].distance)) {
            vector_destroy(vec);
            return;
        }
        vector_destroy((GV_Vector *)results[k - 1].vector);
        --*n;
    }
    size_t p = (*n)++;
    for (; p > 0 && results[p - 1].distance > dist; p--) results[p] = results[p - 1];
    results[p] = (GV_SearchResult){ .distance = dist, .id = id, .vector = vec };
}

int db_txn_search(GV_DBTxn *t, const float *query, size_t k,
                  GV_SearchResult *results, GV_DistanceType metric) {
    if (!t || !query || !results || k == 0 || t->state != GV_TXN_ACTIVE) return -1;
    size_t dim = t->dimension;

    size_t fetch = k + t->del_n + t->ins_n + 8;
    GV_SearchResult *cand = (GV_SearchResult *)gv_calloc(fetch, sizeof(GV_SearchResult));
    if (!cand) return -1;
    int n = db_search_at_version(t->db, query, fetch, cand, metric, t->read_version);
    if (n < 0) { gv_free(cand); return -1; }

    GV_Vector q; q.dimension = dim; q.data = (float *)query; q.metadata = NULL;
    size_t out = 0;
    for (int i = 0; i < n; i++) {
        if (txn_is_deleted_locally(t, cand[i].id)) {
            if (cand[i].vector) vector_destroy((GV_Vector *)cand[i].vector);
            continue;
        }
        txn_push(results, k, &out, cand[i].distance, cand[i].id, (GV_Vector *)cand[i].vector);
    }
    for (size_t j = 0; j < t->ins_n; j++) {
        GV_Vector v; v.dimension = dim; v.data = t->ins_data[j]; v.metadata = NULL;
        float d = distance(&v, &q, metric);
        if (isnan(d)) continue;
        GV_Vector *copy = vector_create_from_data(dim, t->ins_data[j]);
        txn_push(results, k, &out, d, (size_t)-1 - j, copy);
    }
    gv_free(cand);
    return (int)out;
}

/** @brief Remember that @p slot waits for GC; write lock held. Without memory GC finds it by a scan. */
static void txn_pending_add(GV_Database *db, size_t slot) {
    if (db->txn_pending_n == db->txn_pending_cap) {
        size_t cap = db->txn_pending_cap ? db->txn_pending_cap * 2 : 64;
        size_t *grown = (size_t *)gv_realloc(db->txn_pending_slots, cap * sizeof(size_t));
        if (grown == NULL) return;
        db->txn_pending_slots = grown;
        db->txn_pending_cap = cap;
    }
    db->txn_pending_slots[db->txn_pending_n++] = slot;
}

/** @brief Oldest version an open transaction reads, or @p none without one; caller holds txn_mutex. */
static uint64_t txn_min_active_locked(const GV_Database *db, uint64_t none) {
    if (db->txn_active_count == 0) return none;
    uint64_t min = db->txn_active_versions[0];
    for (size_t i = 1; i < db->txn_active_count; i++) {
        if (db->txn_active_versions[i] < min) min = db->txn_active_versions[i];
    }
    return min;
}

/** @brief Version below which no reader needs deleted rows and every commit is durable. */
static uint64_t txn_safe_below(GV_Database *db) {
    pthread_mutex_lock(&db->txn_mutex);
    uint64_t v = txn_min_active_locked(db, __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST)) + 1;
    pthread_mutex_unlock(&db->txn_mutex);
    return v;
}

/** What a commit leaves to do once its log record is durable or lost. Until then its read version stays registered. */
typedef struct {
    DbOnSettled on;
    GV_Database *db;
    uint64_t read_version;
    uint64_t version;   /**< Commit version; 0 when the transaction was not applied. */
    uint64_t epoch;     /**< Slot numbering of the slots below. */
    size_t ins_n, del_n;
    uint64_t slots[];   /**< Inserted rows, then deleted ones. */
} TxnCommit;

/** @brief Take back a commit that could not be made durable. */
static void txn_undo(const TxnCommit *c) {
    GV_Database *db = c->db;
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    if (db_compaction_epoch(db) == c->epoch) {
        for (size_t i = 0; i < c->ins_n; i++) {
            size_t slot = (size_t)c->slots[i];
            if (db_validate_slot_locked(db, slot) == 0 && db_delete_vector_by_index_locked(db, slot) != 0)
                (void)db_delete_slot_locked(db, slot);
        }
        for (size_t i = 0; i < c->del_n; i++) soa_storage_set_delete_version(rows, (size_t)c->slots[c->ins_n + i], 0);
        db->generation += 1;
    } else {
        GV_LOG_ERROR("db_commit: a compaction renumbered the rows of a commit that is not durable; they stay visible");
    }
    pthread_rwlock_unlock(&db->rwlock);
}

static size_t txn_gc(GV_Database *db, uint64_t safe_below, int wait);

static void txn_settled(DbOnSettled *self, int durable) {
    TxnCommit *c = (TxnCommit *)self;
    if (c->version != 0 && !durable) txn_undo(c);
    txn_deregister(c->db, c->read_version);
    if (c->version != 0 && durable && c->del_n > 0) (void)txn_gc(c->db, txn_safe_below(c->db), 0);
    gv_free(c);
}

/** @brief Check, apply and log @p t under the commit locks, filling in @p c; the log batch is the caller's. A GV_TxnResult or -1. */
static int txn_apply(GV_DBTxn *t, TxnCommit *c) {
    GV_Database *db = t->db;
    pthread_mutex_lock(&db->txn_mutex);
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    int rc = t->del_n > 0 && rows == NULL ? -1 : GV_TXN_OK;
    if (t->del_n > 0 && db_compaction_epoch(db) != t->compaction_epoch) rc = GV_TXN_CONFLICT;
    for (size_t i = 0; rc == GV_TXN_OK && i < t->del_n; i++) {
        uint64_t dv = soa_storage_delete_version(rows, t->del_idx[i]);
        if (dv != 0 && dv > t->read_version) rc = GV_TXN_CONFLICT;
    }
    if (rc == GV_TXN_OK && t->ins_n > 0 && db_check_capacity_locked(db, t->ins_n) != 0) rc = -1;
    if (rc != GV_TXN_OK || (t->ins_n == 0 && t->del_n == 0)) {
        pthread_rwlock_unlock(&db->rwlock);
        pthread_mutex_unlock(&db->txn_mutex);
        return rc;
    }

    uint64_t cv = __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST) + 1;
    uint64_t mark = db->wal != NULL ? wal_mark(db->wal) : 0;
    uint64_t *slots = c->slots, *dels = slots + t->ins_n;
    size_t applied = 0, del_n = 0;
    int ok = 1;
    for (; applied < t->ins_n; applied++) {
        size_t slot = 0;
        if (db_insert_locked(db, t->ins_data[applied], t->dimension, NULL, NULL, 0, &slot) != 0) {
            ok = 0;
            break;
        }
        slots[applied] = (uint64_t)slot;
        db->count += 1;
        if (rows != NULL) {
            soa_storage_set_create_version(rows, slot, cv);
            soa_storage_set_delete_version(rows, slot, 0);
        }
    }
    for (size_t i = 0; ok && i < t->del_n; i++) {
        size_t idx = t->del_idx[i];
        if (db_validate_slot_locked(db, idx) != 0 || soa_storage_delete_version(rows, idx) != 0) {
            continue;
        }
        soa_storage_set_delete_version(rows, idx, cv);
        dels[del_n++] = (uint64_t)idx;
    }
    GV_WalOwed owed = { 0 };
    if (ok && db->wal != NULL) {
        pthread_mutex_lock(&db->wal_mutex);
        int r = wal_append_txn_at_deferred(db->wal, (const float *const *)t->ins_data, slots, t->dimension,
                                           t->ins_n, dels, del_n);
        if (db_log_end(db, r, &owed) != 0) {
            GV_LOG_ERROR("db_commit: WAL append failed - transaction rolled back (not durable)");
            ok = 0;
        }
    }
    if (!ok) {
        for (size_t i = 0; i < applied; i++) (void)db_delete_slot_locked(db, (size_t)slots[i]);
        for (size_t i = 0; i < del_n; i++) soa_storage_set_delete_version(rows, (size_t)dels[i], 0);
        db_wal_undo_locked(db, mark, &owed);
        pthread_rwlock_unlock(&db->rwlock);
        pthread_mutex_unlock(&db->txn_mutex);
        return -1;
    }

    c->version = cv;
    c->epoch = db_compaction_epoch(db);
    c->ins_n = t->ins_n;
    c->del_n = del_n;
    for (size_t i = 0; i < del_n; i++) txn_pending_add(db, (size_t)dels[i]);
    __atomic_store_n(&db->commit_version, cv, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&db->total_inserts, t->ins_n, __ATOMIC_RELAXED);
    db->generation += 1;
    if (t->ins_n) db_update_memory_usage(db);
    size_t n_ev = t->ins_n + del_n;
    uint64_t *seqs = n_ev ? (uint64_t *)gv_alloc(n_ev * sizeof(uint64_t)) : NULL;
    for (size_t i = 0; seqs && i < n_ev; i++) seqs[i] = db_cdc_reserve_locked(db);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->txn_mutex);
    (void)db_wal_settle(&owed);
    for (size_t i = 0; seqs && i < t->ins_n; i++) {
        db_emit_change_seq(db, seqs[i], GV_CDC_INSERT, GV_EVENT_INSERT, (size_t)slots[i],
                           t->ins_data[i], t->dimension);
    }
    for (size_t i = 0; seqs && i < del_n; i++) {
        db_emit_change_seq(db, seqs[t->ins_n + i], GV_CDC_DELETE, GV_EVENT_DELETE,
                           (size_t)dels[i], NULL, 0);
    }
    gv_free(seqs);
    return GV_TXN_OK;
}

int db_commit(GV_DBTxn *t) {
    if (!t) return -1;
    if (t->state != GV_TXN_ACTIVE) return -1;
    int rc = -1;
    TxnCommit *c = (TxnCommit *)gv_calloc(1, sizeof(*c) + (t->ins_n + t->del_n) * sizeof(uint64_t));
    if (c != NULL) {
        c->on.run = txn_settled;
        c->db = t->db;
        c->read_version = t->read_version;
        db_wal_batch_begin();
        rc = txn_apply(t, c);
        t->db = NULL;
        db_on_settled(&c->on);
        if (db_wal_batch_end() != 0 && rc == GV_TXN_OK) rc = -1;
    }
    txn_free(t);
    return rc;
}

int db_rollback(GV_DBTxn *t) {
    if (!t) return -1;
    t->state = GV_TXN_ABORTED;
    txn_free(t);
    return 0;
}

uint64_t db_txn_min_active_version(GV_Database *db) {
    if (!db) return 0;
    pthread_mutex_lock(&db->txn_mutex);
    uint64_t min = txn_min_active_locked(db, 0);
    pthread_mutex_unlock(&db->txn_mutex);
    return min;
}

size_t db_txn_gc_auto(GV_Database *db) {
    if (!db || !db_row_store(db)) return 0;
    return txn_gc(db, txn_safe_below(db), 1);
}

typedef struct {
    uint64_t safe_below;
    size_t *ids;
    uint64_t *seqs;
    size_t n, cap;
} TxnReclaim;

/** @brief Tombstone row @p i when no reader needs it; 1 while its delete still waits for GC. Write lock held. */
static int txn_gc_row(GV_Database *db, const GV_SoAStorage *rows, size_t i, TxnReclaim *r) {
    uint64_t dv = soa_storage_delete_version(rows, i);
    if (dv == 0 || soa_storage_is_deleted(rows, i) != 0) return 0;
    if (dv >= r->safe_below) return 1;
    if (r->n == r->cap) {
        size_t nc = r->cap ? r->cap * 2 : 64;
        size_t *gi = (size_t *)gv_realloc(r->ids, nc * sizeof(size_t));
        if (gi == NULL) return 1;
        r->ids = gi;
        uint64_t *gs = (uint64_t *)gv_realloc(r->seqs, nc * sizeof(uint64_t));
        if (gs == NULL) return 1;
        r->seqs = gs;
        r->cap = nc;
    }
    if (db_delete_vector_by_index_locked(db, i) != 0) return soa_storage_is_deleted(rows, i) == 0;
    r->ids[r->n] = i;
    r->seqs[r->n++] = db_cdc_reserve_locked(db);
    return 0;
}

/** @brief Tombstone the rows deleted below @p safe_below. Without @p wait the records stay unsynced: the commits already are durable. */
static size_t txn_gc(GV_Database *db, uint64_t safe_below, int wait) {
    TxnReclaim r = { .safe_below = safe_below };
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    size_t keep = 0;
    for (size_t j = 0; rows != NULL && j < db->txn_pending_n; j++) {
        size_t slot = db->txn_pending_slots[j];
        if (txn_gc_row(db, rows, slot, &r)) db->txn_pending_slots[keep++] = slot;
    }
    db->txn_pending_n = keep;
    if (rows != NULL && keep != rows->version_deleted) {
        db->txn_pending_n = 0;
        for (size_t i = 0; i < rows->count; i++)
            if (txn_gc_row(db, rows, i, &r)) txn_pending_add(db, i);
    }
    pthread_rwlock_unlock(&db->rwlock);
    int durable = 1;
    if (wait) durable = db_wal_batch_end() == 0;
    else db_wal_batch_drop();
    for (size_t k = 0; k < r.n; k++) {
        if (durable) {
            db_emit_change_seq(db, r.seqs[k], GV_CDC_DELETE, GV_EVENT_DELETE, r.ids[k], NULL, 0);
        } else {
            db_cdc_cancel(db, r.seqs[k]);
        }
    }
    gv_free(r.ids);
    gv_free(r.seqs);
    return durable ? r.n : 0;
}

size_t db_txn_gc(GV_Database *db, uint64_t safe_below) {
    return db != NULL ? txn_gc(db, safe_below, 1) : 0;
}
