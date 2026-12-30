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

static void txn_deregister(GV_DBTxn *t) {
    GV_Database *db = t->db;
    if (!db) return;
    pthread_mutex_lock(&db->txn_mutex);
    for (size_t i = 0; i < db->txn_active_count; i++) {
        if (db->txn_active_versions[i] == t->read_version) {
            db->txn_active_versions[i] = db->txn_active_versions[db->txn_active_count - 1];
            db->txn_active_count--;
            break;
        }
    }
    pthread_mutex_unlock(&db->txn_mutex);
}

static void txn_free(GV_DBTxn *t) {
    txn_deregister(t);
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

/** @brief Abort @p t with @p rc after releasing the commit locks the caller holds. */
static int txn_abort_locked(GV_DBTxn *t, int rc, int holds_wrlock) {
    GV_Database *db = t->db;
    if (holds_wrlock) pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->txn_mutex);
    t->state = GV_TXN_ABORTED;
    txn_free(t);
    return rc;
}

int db_commit(GV_DBTxn *t) {
    if (!t) return -1;
    if (t->state != GV_TXN_ACTIVE) return -1;
    GV_Database *db = t->db;

    pthread_mutex_lock(&db->txn_mutex);
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);

    if (t->del_n > 0 && db_compaction_epoch(db) != t->compaction_epoch) {
        return txn_abort_locked(t, GV_TXN_CONFLICT, 1);
    }
    for (size_t i = 0; i < t->del_n; i++) {
        uint64_t dv = soa_storage_delete_version(rows, t->del_idx[i]);
        if (dv != 0 && dv > t->read_version) return txn_abort_locked(t, GV_TXN_CONFLICT, 1);
    }
    if (t->ins_n == 0 && t->del_n == 0) {
        pthread_rwlock_unlock(&db->rwlock);
        pthread_mutex_unlock(&db->txn_mutex);
        t->state = GV_TXN_COMMITTED;
        txn_free(t);
        return GV_TXN_OK;
    }
    if (t->del_n > 0 && rows == NULL) return txn_abort_locked(t, -1, 1);
    if (t->ins_n > 0 && db_check_capacity_locked(db, t->ins_n) != 0) {
        return txn_abort_locked(t, -1, 1);
    }

    uint64_t *slots = t->ins_n ? (uint64_t *)gv_alloc(t->ins_n * sizeof(uint64_t)) : NULL;
    uint64_t *dels = t->del_n ? (uint64_t *)gv_alloc(t->del_n * sizeof(uint64_t)) : NULL;
    if ((t->ins_n && !slots) || (t->del_n && !dels)) {
        gv_free(slots);
        gv_free(dels);
        return txn_abort_locked(t, -1, 1);
    }

    uint64_t cv = __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST) + 1;
    uint64_t mark = db->wal != NULL ? wal_mark(db->wal) : 0;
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
    if (ok && db->wal != NULL) {
        pthread_mutex_lock(&db->wal_mutex);
        if (wal_append_txn_at(db->wal, (const float *const *)t->ins_data, slots, t->dimension,
                              t->ins_n, dels, del_n) != 0) {
            GV_LOG_ERROR("db_commit: WAL append failed - transaction rolled back (not durable)");
            ok = 0;
        }
        pthread_mutex_unlock(&db->wal_mutex);
    }
    if (!ok) {
        for (size_t i = 0; i < applied; i++) (void)db_delete_slot_locked(db, (size_t)slots[i]);
        for (size_t i = 0; i < del_n; i++) soa_storage_set_delete_version(rows, (size_t)dels[i], 0);
        if (db->wal != NULL) {
            pthread_mutex_lock(&db->wal_mutex);
            (void)wal_rollback(db->wal, mark);
            pthread_mutex_unlock(&db->wal_mutex);
        }
        gv_free(slots);
        gv_free(dels);
        return txn_abort_locked(t, -1, 1);
    }

    for (size_t i = 0; i < del_n; i++) db_txn_pending_add_locked(db, (size_t)dels[i]);
    __atomic_store_n(&db->commit_version, cv, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&db->total_inserts, t->ins_n, __ATOMIC_RELAXED);
    db->generation += 1;
    if (t->ins_n) db_update_memory_usage(db);
    size_t n_ev = t->ins_n + del_n;
    uint64_t *seqs = n_ev ? (uint64_t *)gv_alloc(n_ev * sizeof(uint64_t)) : NULL;
    for (size_t i = 0; seqs && i < n_ev; i++) seqs[i] = db_cdc_reserve_locked(db);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->txn_mutex);
    for (size_t i = 0; seqs && i < t->ins_n; i++) {
        db_emit_change_seq(db, seqs[i], GV_CDC_INSERT, GV_EVENT_INSERT, (size_t)slots[i],
                           t->ins_data[i], t->dimension);
    }
    for (size_t i = 0; seqs && i < del_n; i++) {
        db_emit_change_seq(db, seqs[t->ins_n + i], GV_CDC_DELETE, GV_EVENT_DELETE,
                           (size_t)dels[i], NULL, 0);
    }
    gv_free(seqs);
    gv_free(slots);
    gv_free(dels);

    t->state = GV_TXN_COMMITTED;
    txn_free(t);
    if (del_n > 0) (void)db_txn_gc_auto(db);
    return GV_TXN_OK;
}

int db_rollback(GV_DBTxn *t) {
    if (!t) return -1;
    t->state = GV_TXN_ABORTED;
    txn_free(t);
    return 0;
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

uint64_t db_txn_min_active_version(GV_Database *db) {
    if (!db) return 0;
    pthread_mutex_lock(&db->txn_mutex);
    uint64_t min = txn_min_active_locked(db, 0);
    pthread_mutex_unlock(&db->txn_mutex);
    return min;
}

size_t db_txn_gc_auto(GV_Database *db) {
    if (!db || !db_row_store(db)) return 0;
    pthread_mutex_lock(&db->txn_mutex);
    uint64_t safe_below = txn_min_active_locked(db, __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST)) + 1;
    pthread_mutex_unlock(&db->txn_mutex);
    return db_txn_gc(db, safe_below);
}

/** @brief Rebuild the pending-delete list from the rows; write lock held. 0 or -1. */
static int db_txn_pending_rebuild_locked(GV_Database *db, GV_SoAStorage *rows) {
    db->txn_pending_n = 0;
    db->txn_pending_scan = 0;
    if (rows == NULL) return 0;
    for (size_t i = 0; i < rows->count; i++) {
        if (soa_storage_is_deleted(rows, i) != 0 || soa_storage_delete_version(rows, i) == 0) continue;
        db_txn_pending_add_locked(db, i);
        if (db->txn_pending_scan) return -1;
    }
    return 0;
}

void db_txn_pending_add_locked(GV_Database *db, size_t slot) {
    if (db == NULL || db->txn_pending_scan) return;
    if (db->txn_pending_n == db->txn_pending_cap) {
        size_t nc = db->txn_pending_cap ? db->txn_pending_cap * 2 : 64;
        size_t *grown = (size_t *)gv_realloc(db->txn_pending_slots, nc * sizeof(size_t));
        if (grown == NULL) {
            db->txn_pending_scan = 1;
            return;
        }
        db->txn_pending_slots = grown;
        db->txn_pending_cap = nc;
    }
    db->txn_pending_slots[db->txn_pending_n++] = slot;
}

void db_txn_pending_remap_locked(GV_Database *db, const size_t *to, const uint8_t *drop, size_t rows) {
    if (db == NULL || db->txn_pending_scan || to == NULL) return;
    size_t keep = 0;
    for (size_t i = 0; i < db->txn_pending_n; i++) {
        size_t slot = db->txn_pending_slots[i];
        if (slot >= rows || (drop != NULL && drop[slot])) continue;
        db->txn_pending_slots[keep++] = to[slot];
    }
    db->txn_pending_n = keep;
}

/** @brief Reclaim one pending tombstone into @p ids / @p seqs; write lock held. 0 grew, -1 on OOM. */
static int db_txn_gc_one(GV_Database *db, size_t i, size_t **ids, uint64_t **seqs, size_t *reclaimed, size_t *cap) {
    if (*reclaimed == *cap) {
        size_t nc = *cap ? *cap * 2 : 64;
        size_t *gi = (size_t *)gv_realloc(*ids, nc * sizeof(size_t));
        if (gi == NULL) return -1;
        *ids = gi;
        uint64_t *gs = (uint64_t *)gv_realloc(*seqs, nc * sizeof(uint64_t));
        if (gs == NULL) return -1;
        *seqs = gs;
        *cap = nc;
    }
    if (db_delete_vector_by_index_locked(db, i) != 0) return 0;
    (*ids)[*reclaimed] = i;
    (*seqs)[*reclaimed] = db_cdc_reserve_locked(db);
    (*reclaimed)++;
    return 0;
}

size_t db_txn_gc(GV_Database *db, uint64_t safe_below) {
    if (!db) return 0;
    size_t reclaimed = 0, cap = 0;
    size_t *ids = NULL;
    uint64_t *seqs = NULL;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    size_t n = rows ? rows->count : 0;
    if (rows != NULL && (db->txn_pending_scan || db->txn_pending_n != rows->version_deleted))
        (void)db_txn_pending_rebuild_locked(db, rows);
    if (rows != NULL && !db->txn_pending_scan) {
        size_t keep = 0;
        for (size_t j = 0; j < db->txn_pending_n; j++) {
            size_t i = db->txn_pending_slots[j];
            if (i >= n) continue;
            uint64_t dv = soa_storage_delete_version(rows, i);
            if (dv == 0 || soa_storage_is_deleted(rows, i) != 0) continue;
            if (dv >= safe_below) {
                db->txn_pending_slots[keep++] = i;
                continue;
            }
            if (db_txn_gc_one(db, i, &ids, &seqs, &reclaimed, &cap) != 0) {
                db->txn_pending_slots[keep++] = i;
                for (size_t k = j + 1; k < db->txn_pending_n; k++)
                    db->txn_pending_slots[keep++] = db->txn_pending_slots[k];
                break;
            }
            if (soa_storage_is_deleted(rows, i) == 0) db->txn_pending_slots[keep++] = i;
        }
        db->txn_pending_n = keep;
    } else {
        for (size_t i = 0; i < n; i++) {
            uint64_t dv = soa_storage_delete_version(rows, i);
            if (dv == 0 || dv >= safe_below || soa_storage_is_deleted(rows, i) != 0) continue;
            if (db_txn_gc_one(db, i, &ids, &seqs, &reclaimed, &cap) != 0) break;
        }
    }
    pthread_rwlock_unlock(&db->rwlock);
    int durable = db_wal_batch_end() == 0;
    for (size_t k = 0; k < reclaimed; k++) {
        if (durable) {
            db_emit_change_seq(db, seqs[k], GV_CDC_DELETE, GV_EVENT_DELETE, ids[k], NULL, 0);
        } else {
            db_cdc_cancel(db, seqs[k]);
        }
    }
    gv_free(ids);
    gv_free(seqs);
    return durable ? reclaimed : 0;
}
