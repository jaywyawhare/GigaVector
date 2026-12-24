/**
 * @file mvcc.c
 * @brief Multi-Version Concurrency Control (MVCC) implementation.
 */

#include "specialized/mvcc.h"
#include "core/memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>

/**
 * @brief Linked-list node tracking active transaction IDs.
 */
typedef struct GV_TxnEntry {
    uint64_t gv_txn_id;
    struct GV_Transaction *txn;
    struct GV_TxnEntry *next;
} GV_TxnEntry;

/**
 * @brief Initial capacity for dynamic arrays.
 */
#define MVCC_INIT_CAP 64

/**
 * @brief MVCC Manager internal structure.
 */
struct GV_MVCCManager {
    size_t dimension;

    GV_MVCCVersion *versions;
    size_t ver_count;
    size_t ver_capacity;

    size_t next_vector_index;
    size_t *vec_pos;
    size_t vec_pos_capacity;

    uint64_t next_txn_id;

    GV_TxnEntry *active_txns;

    pthread_mutex_t mutex;
};

/**
 * @brief Transaction internal structure.
 */
struct GV_Transaction {
    GV_MVCCManager *mgr;
    uint64_t gv_txn_id;
    GV_TxnStatus status;

    size_t *added_indices;
    size_t added_count;
    size_t added_capacity;

    size_t *deleted_indices;
    size_t deleted_count;
    size_t deleted_capacity;

    uint64_t snapshot_txn_id;

    uint64_t *snapshot_active;
    size_t    snapshot_active_count;
};

static void txn_free(GV_Transaction *txn);

/**
 * @brief Check whether a given gv_txn_id is present in the active transaction list.
 *
 * Must be called while mgr->mutex is held.
 */
/**
 * @brief Was @p id active when @p txn took its snapshot?
 *
 * This replaces the live-active-list test for visibility decisions. A NULL txn
 * (the non-transactional gv_mvcc_is_visible path) has no frozen set, and the
 * caller falls back to the live list.
 */
/** @brief Binary search for @p id in a sorted array of @p n transaction ids. */
static int mvcc_sorted_contains(const uint64_t *ids, size_t n, uint64_t id)
{
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (ids[mid] == id) return 1;
        if (ids[mid] < id) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

/** @brief qsort comparator for uint64_t transaction ids. */
static int mvcc_cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int mvcc_in_snapshot(const GV_Transaction *txn, uint64_t id)
{
    if (!txn || !txn->snapshot_active) return 0;
    return mvcc_sorted_contains(txn->snapshot_active, txn->snapshot_active_count, id);
}

static int mvcc_is_active(const GV_MVCCManager *mgr, uint64_t gv_txn_id)
{
    const GV_TxnEntry *e = mgr->active_txns;
    while (e) {
        if (e->gv_txn_id == gv_txn_id)
            return 1;
        e = e->next;
    }
    return 0;
}

/**
 * @brief Remove a gv_txn_id from the active transaction list.
 *
 * Must be called while mgr->mutex is held.
 */
static void mvcc_remove_active(GV_MVCCManager *mgr, uint64_t gv_txn_id)
{
    GV_TxnEntry **pp = &mgr->active_txns;
    while (*pp) {
        if ((*pp)->gv_txn_id == gv_txn_id) {
            GV_TxnEntry *tmp = *pp;
            *pp = tmp->next;
            gv_free(tmp);
            return;
        }
        pp = &(*pp)->next;
    }
}

/**
 * @brief Determine the minimum snapshot_txn_id across all active transactions.
 *
 * This is the "low-water mark": any version deleted by a committed txn whose
 * gv_txn_id is below this value is invisible to every active transaction, and can
 * be garbage-collected.
 *
 * Must be called while mgr->mutex is held.
 * Returns UINT64_MAX if there are no active transactions.
 */
static uint64_t mvcc_min_active_snapshot(const GV_MVCCManager *mgr)
{
    (void)mgr;
    uint64_t min_id = UINT64_MAX;
    const GV_TxnEntry *e = mgr->active_txns;
    while (e) {
        if (e->gv_txn_id < min_id)
            min_id = e->gv_txn_id;
        e = e->next;
    }
    return min_id;
}

/**
 * @brief Ensure a version array has room for one more entry.
 */
static int mvcc_grow_versions(GV_MVCCManager *mgr)
{
    if (mgr->ver_count < mgr->ver_capacity)
        return 0;

    size_t new_cap = mgr->ver_capacity == 0 ? MVCC_INIT_CAP : mgr->ver_capacity * 2;
    GV_MVCCVersion *tmp = gv_realloc(mgr->versions, new_cap * sizeof(GV_MVCCVersion));
    if (!tmp)
        return -1;
    mgr->versions = tmp;
    mgr->ver_capacity = new_cap;
    return 0;
}

/** @brief Map a fresh vector id to version position @p pos, growing the id table. */
static int mvcc_assign_vector_index(GV_MVCCManager *mgr, size_t pos, size_t *out_id)
{
    size_t id = mgr->next_vector_index;
    if (id >= mgr->vec_pos_capacity) {
        size_t new_cap = mgr->vec_pos_capacity == 0 ? MVCC_INIT_CAP : mgr->vec_pos_capacity * 2;
        size_t *tmp = gv_realloc(mgr->vec_pos, new_cap * sizeof(size_t));
        if (!tmp)
            return -1;
        mgr->vec_pos = tmp;
        mgr->vec_pos_capacity = new_cap;
    }
    mgr->vec_pos[id] = pos;
    mgr->next_vector_index = id + 1;
    *out_id = id;
    return 0;
}

/** @brief Version position holding @p vector_index, or SIZE_MAX if unknown or reclaimed. */
static size_t mvcc_version_pos(const GV_MVCCManager *mgr, size_t vector_index)
{
    if (vector_index >= mgr->next_vector_index)
        return SIZE_MAX;
    return mgr->vec_pos[vector_index];
}

/**
 * @brief Append an index to a dynamic size_t array (used for added/deleted tracking).
 */
static int idx_array_push(size_t **arr, size_t *count, size_t *capacity, size_t value)
{
    if (*count >= *capacity) {
        size_t new_cap = *capacity == 0 ? MVCC_INIT_CAP : (*capacity) * 2;
        size_t *tmp = gv_realloc(*arr, new_cap * sizeof(size_t));
        if (!tmp)
            return -1;
        *arr = tmp;
        *capacity = new_cap;
    }
    (*arr)[(*count)++] = value;
    return 0;
}

/**
 * @brief Internal visibility check (does not lock; caller must hold mutex or
 *        ensure consistency by other means).
 *
 * A version is visible to a reader whose snapshot is @p snapshot_id when:
 *   1. create_txn <= snapshot_id  (version was created at or before the snapshot)
 *   2. create_txn is committed    (not active, not aborted)
 *   3. delete_txn == 0            (never deleted)
 *      OR delete_txn > snapshot_id  (deleted after the snapshot)
 *      OR delete_txn is NOT committed (pending delete from another txn)
 *
 * Additionally, a transaction can always see its own uncommitted writes:
 *   - If create_txn == reader_txn_id, it is visible (own insert).
 *   - If delete_txn == reader_txn_id, it is NOT visible (own pending delete).
 *
 * @param mgr        The MVCC manager.
 * @param ver        The version to test.
 * @param reader_txn The transaction ID of the reader.
 * @param snapshot   The snapshot_txn_id of the reader.
 * @return 1 if visible, 0 otherwise.
 */
static int mvcc_version_visible(const GV_MVCCManager *mgr,
                                const GV_MVCCVersion *ver,
                                uint64_t reader_txn,
                                uint64_t snapshot,
                                const GV_Transaction *reader)
{
    if (ver->create_txn == reader_txn) {
        if (ver->delete_txn == reader_txn)
            return 0;
        return 1;
    }

    if (ver->create_txn > snapshot)
        return 0;

    if (reader ? mvcc_in_snapshot(reader, ver->create_txn)
               : mvcc_is_active(mgr, ver->create_txn))
        return 0;

    if (ver->delete_txn == 0)
        return 1;

    if (ver->delete_txn == reader_txn)
        return 0;

    if (ver->delete_txn > snapshot)
        return 1;

    if (reader ? mvcc_in_snapshot(reader, ver->delete_txn)
               : mvcc_is_active(mgr, ver->delete_txn))
        return 1;

    return 0;
}

GV_MVCCManager *gv_mvcc_create(size_t dimension)
{
    GV_MVCCManager *mgr = gv_calloc(1, sizeof(GV_MVCCManager));
    if (!mgr)
        return NULL;

    mgr->dimension = dimension;
    mgr->versions = NULL;
    mgr->ver_count = 0;
    mgr->ver_capacity = 0;
    mgr->next_txn_id = 1;
    mgr->active_txns = NULL;

    if (pthread_mutex_init(&mgr->mutex, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

void gv_mvcc_destroy(GV_MVCCManager *mgr)
{
    if (!mgr)
        return;

    for (size_t i = 0; i < mgr->ver_count; i++) {
        gv_free(mgr->versions[i].data);
    }
    gv_free(mgr->versions);
    gv_free(mgr->vec_pos);

    GV_TxnEntry *e = mgr->active_txns;
    while (e) {
        GV_TxnEntry *next = e->next;
        txn_free(e->txn);
        gv_free(e);
        e = next;
    }

    pthread_mutex_destroy(&mgr->mutex);
    gv_free(mgr);
}

static void txn_free(GV_Transaction *txn)
{
    if (!txn) return;
    gv_free(txn->added_indices);
    gv_free(txn->deleted_indices);
    gv_free(txn->snapshot_active);
    gv_free(txn);
}

GV_Transaction *gv_txn_begin(GV_MVCCManager *mgr)
{
    if (!mgr)
        return NULL;

    GV_Transaction *txn = gv_calloc(1, sizeof(GV_Transaction));
    if (!txn)
        return NULL;

    txn->mgr = mgr;
    txn->status = GV_MVCC_TXN_ACTIVE;
    txn->added_indices = NULL;
    txn->added_count = 0;
    txn->added_capacity = 0;
    txn->deleted_indices = NULL;
    txn->deleted_count = 0;
    txn->deleted_capacity = 0;

    pthread_mutex_lock(&mgr->mutex);

    txn->gv_txn_id = mgr->next_txn_id++;
    txn->snapshot_txn_id = txn->gv_txn_id - 1;

    size_t n_active = 0;
    for (const GV_TxnEntry *e = mgr->active_txns; e; e = e->next) n_active++;
    GV_TxnEntry *entry = gv_alloc(sizeof(GV_TxnEntry));
    if (n_active > 0 && entry) {
        txn->snapshot_active = (uint64_t *)gv_alloc(n_active * sizeof(uint64_t));
    }
    if (!entry || (n_active > 0 && !txn->snapshot_active)) {
        pthread_mutex_unlock(&mgr->mutex);
        gv_free(entry);
        gv_free(txn->snapshot_active);
        gv_free(txn);
        return NULL;
    }
    size_t k = 0;
    for (const GV_TxnEntry *e = mgr->active_txns; e && k < n_active; e = e->next)
        txn->snapshot_active[k++] = e->gv_txn_id;
    txn->snapshot_active_count = k;
    if (k > 1)
        qsort(txn->snapshot_active, k, sizeof(uint64_t), mvcc_cmp_u64);

    entry->gv_txn_id = txn->gv_txn_id;
    entry->txn = txn;
    entry->next = mgr->active_txns;
    mgr->active_txns = entry;

    pthread_mutex_unlock(&mgr->mutex);
    return txn;
}

int gv_txn_commit(GV_Transaction *txn)
{
    if (!txn || !txn->mgr)
        return -1;
    if (txn->status != GV_MVCC_TXN_ACTIVE)
        return -1;

    GV_MVCCManager *mgr = txn->mgr;

    pthread_mutex_lock(&mgr->mutex);

    txn->status = GV_MVCC_TXN_COMMITTED;
    mvcc_remove_active(mgr, txn->gv_txn_id);

    pthread_mutex_unlock(&mgr->mutex);
    txn_free(txn);
    return 0;
}

int gv_txn_rollback(GV_Transaction *txn)
{
    if (!txn || !txn->mgr)
        return -1;
    if (txn->status != GV_MVCC_TXN_ACTIVE)
        return -1;

    GV_MVCCManager *mgr = txn->mgr;

    pthread_mutex_lock(&mgr->mutex);

    for (size_t i = 0; i < txn->added_count; i++) {
        size_t idx = txn->added_indices[i];
        if (idx < mgr->ver_count) {
            mgr->versions[idx].delete_txn = txn->gv_txn_id;
        }
    }

    for (size_t i = 0; i < txn->deleted_count; i++) {
        size_t idx = txn->deleted_indices[i];
        if (idx < mgr->ver_count) {
            if (mgr->versions[idx].delete_txn == txn->gv_txn_id)
                mgr->versions[idx].delete_txn = 0;
        }
    }

    txn->status = GV_MVCC_TXN_ABORTED;
    mvcc_remove_active(mgr, txn->gv_txn_id);

    pthread_mutex_unlock(&mgr->mutex);
    txn_free(txn);
    return 0;
}

uint64_t gv_txn_id(const GV_Transaction *txn)
{
    if (!txn)
        return 0;
    return txn->gv_txn_id;
}

GV_TxnStatus gv_txn_status(const GV_Transaction *txn)
{
    if (!txn)
        return GV_MVCC_TXN_ABORTED;
    return txn->status;
}

int gv_txn_add_vector(GV_Transaction *txn, const float *data, size_t dimension)
{
    if (!txn || !txn->mgr || !data)
        return -1;
    if (txn->status != GV_MVCC_TXN_ACTIVE)
        return -1;
    if (dimension == 0)
        return -1;

    GV_MVCCManager *mgr = txn->mgr;

    float *copy = gv_alloc(dimension * sizeof(float));
    if (!copy)
        return -1;
    memcpy(copy, data, dimension * sizeof(float));

    pthread_mutex_lock(&mgr->mutex);

    if (mvcc_grow_versions(mgr) != 0) {
        pthread_mutex_unlock(&mgr->mutex);
        gv_free(copy);
        return -1;
    }

    size_t ver_idx = mgr->ver_count;
    size_t vector_id;
    if (mvcc_assign_vector_index(mgr, ver_idx, &vector_id) != 0) {
        pthread_mutex_unlock(&mgr->mutex);
        gv_free(copy);
        return -1;
    }
    GV_MVCCVersion *ver = &mgr->versions[ver_idx];
    ver->vector_index = vector_id;
    ver->create_txn = txn->gv_txn_id;
    ver->delete_txn = 0;
    ver->data = copy;
    ver->dimension = dimension;
    mgr->ver_count++;

    if (idx_array_push(&txn->added_indices, &txn->added_count,
                       &txn->added_capacity, ver_idx) != 0) {
        mgr->versions[ver_idx].delete_txn = txn->gv_txn_id;
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    pthread_mutex_unlock(&mgr->mutex);
    return 0;
}

int gv_txn_delete_vector(GV_Transaction *txn, size_t vector_index)
{
    if (!txn || !txn->mgr)
        return -1;
    if (txn->status != GV_MVCC_TXN_ACTIVE)
        return -1;

    GV_MVCCManager *mgr = txn->mgr;

    pthread_mutex_lock(&mgr->mutex);

    size_t i = mvcc_version_pos(mgr, vector_index);
    if (i != SIZE_MAX) {
        GV_MVCCVersion *ver = &mgr->versions[i];
        if (!mvcc_version_visible(mgr, ver, txn->gv_txn_id, txn->snapshot_txn_id, txn)) {
            pthread_mutex_unlock(&mgr->mutex);
            return -1;
        }

        if (ver->delete_txn != 0 && ver->delete_txn != txn->gv_txn_id) {
            pthread_mutex_unlock(&mgr->mutex);
            return -1;
        }

        ver->delete_txn = txn->gv_txn_id;

        if (idx_array_push(&txn->deleted_indices, &txn->deleted_count,
                           &txn->deleted_capacity, i) != 0) {
            ver->delete_txn = 0;
            pthread_mutex_unlock(&mgr->mutex);
            return -1;
        }
        pthread_mutex_unlock(&mgr->mutex);
        return 0;
    }

    pthread_mutex_unlock(&mgr->mutex);
    return -1;
}

int gv_txn_get_vector(const GV_Transaction *txn, size_t vector_index, float *out)
{
    if (!txn || !txn->mgr || !out)
        return -1;

    GV_MVCCManager *mgr = txn->mgr;

    pthread_mutex_lock(&mgr->mutex);

    size_t i = mvcc_version_pos(mgr, vector_index);
    if (i != SIZE_MAX) {
        const GV_MVCCVersion *ver = &mgr->versions[i];
        if (mvcc_version_visible(mgr, ver, txn->gv_txn_id, txn->snapshot_txn_id, txn)) {
            memcpy(out, ver->data, ver->dimension * sizeof(float));
            pthread_mutex_unlock(&mgr->mutex);
            return 0;
        }
    }

    pthread_mutex_unlock(&mgr->mutex);
    return -1;
}

size_t gv_txn_count(const GV_Transaction *txn)
{
    if (!txn || !txn->mgr)
        return 0;

    GV_MVCCManager *mgr = txn->mgr;
    size_t count = 0;

    pthread_mutex_lock(&mgr->mutex);

    for (size_t i = 0; i < mgr->ver_count; i++) {
        if (mvcc_version_visible(mgr, &mgr->versions[i],
                                 txn->gv_txn_id, txn->snapshot_txn_id, txn))
            count++;
    }

    pthread_mutex_unlock(&mgr->mutex);
    return count;
}

int gv_mvcc_is_visible(const GV_MVCCManager *mgr, const GV_MVCCVersion *ver,
                       uint64_t gv_txn_id)
{
    if (!mgr || !ver)
        return 0;

    uint64_t snapshot = (gv_txn_id > 0) ? gv_txn_id - 1 : 0;

    pthread_mutex_lock((pthread_mutex_t *)&((GV_MVCCManager *)mgr)->mutex);
    int result = mvcc_version_visible(mgr, ver, gv_txn_id, snapshot, NULL);
    pthread_mutex_unlock((pthread_mutex_t *)&((GV_MVCCManager *)mgr)->mutex);

    return result;
}

int gv_mvcc_gc(GV_MVCCManager *mgr)
{
    if (!mgr)
        return -1;

    pthread_mutex_lock(&mgr->mutex);

    uint64_t min_active = mvcc_min_active_snapshot(mgr);

    size_t *remap = NULL;
    if (mgr->ver_count > 0) {
        remap = (size_t *)gv_alloc(mgr->ver_count * sizeof(size_t));
        if (!remap) { pthread_mutex_unlock(&mgr->mutex); return -1; }
    }

    size_t n_active = 0, n_frozen = 0;
    for (const GV_TxnEntry *e = mgr->active_txns; e; e = e->next) {
        n_active++;
        if (e->txn) n_frozen += e->txn->snapshot_active_count;
    }
    uint64_t *ids = NULL;
    if (n_active + n_frozen > 0) {
        ids = (uint64_t *)gv_alloc((n_active + n_frozen) * sizeof(uint64_t));
        if (!ids) { gv_free(remap); pthread_mutex_unlock(&mgr->mutex); return -1; }
    }
    uint64_t *active_ids = ids;
    uint64_t *frozen_ids = ids ? ids + n_active : NULL;
    size_t a = 0, f = 0;
    for (const GV_TxnEntry *e = mgr->active_txns; e; e = e->next) {
        active_ids[a++] = e->gv_txn_id;
        if (!e->txn) continue;
        memcpy(frozen_ids + f, e->txn->snapshot_active,
               e->txn->snapshot_active_count * sizeof(uint64_t));
        f += e->txn->snapshot_active_count;
    }
    if (n_active > 1) qsort(active_ids, n_active, sizeof(uint64_t), mvcc_cmp_u64);
    if (n_frozen > 1) qsort(frozen_ids, n_frozen, sizeof(uint64_t), mvcc_cmp_u64);

    size_t dst = 0;
    for (size_t src = 0; src < mgr->ver_count; src++) {
        GV_MVCCVersion *ver = &mgr->versions[src];
        int reclaimable = 0;

        if (ver->delete_txn != 0 &&
            ver->delete_txn < min_active &&
            !mvcc_sorted_contains(active_ids, n_active, ver->delete_txn) &&
            !mvcc_sorted_contains(frozen_ids, n_frozen, ver->delete_txn)) {
            reclaimable = 1;
        }

        if (reclaimable) {
            mgr->vec_pos[ver->vector_index] = SIZE_MAX;
            gv_free(ver->data);
            ver->data = NULL;
            if (remap) remap[src] = SIZE_MAX;
        } else {
            mgr->vec_pos[ver->vector_index] = dst;
            if (remap) remap[src] = dst;
            if (dst != src)
                mgr->versions[dst] = mgr->versions[src];
            dst++;
        }
    }

    size_t removed = mgr->ver_count - dst;

    if (remap) {
        for (GV_TxnEntry *e = mgr->active_txns; e; e = e->next) {
            GV_Transaction *t = e->txn;
            if (!t) continue;
            for (size_t i = 0; i < t->added_count; i++) {
                size_t old = t->added_indices[i];
                if (old < mgr->ver_count && remap[old] != SIZE_MAX)
                    t->added_indices[i] = remap[old];
            }
            for (size_t i = 0; i < t->deleted_count; i++) {
                size_t old = t->deleted_indices[i];
                if (old < mgr->ver_count && remap[old] != SIZE_MAX)
                    t->deleted_indices[i] = remap[old];
            }
        }
        gv_free(remap);
    }
    gv_free(ids);

    mgr->ver_count = dst;

    pthread_mutex_unlock(&mgr->mutex);

    return (int)removed;
}

size_t gv_mvcc_version_count(const GV_MVCCManager *mgr)
{
    if (!mgr)
        return 0;

    pthread_mutex_lock((pthread_mutex_t *)&((GV_MVCCManager *)mgr)->mutex);
    size_t count = mgr->ver_count;
    pthread_mutex_unlock((pthread_mutex_t *)&((GV_MVCCManager *)mgr)->mutex);

    return count;
}

size_t gv_mvcc_active_txn_count(const GV_MVCCManager *mgr)
{
    if (!mgr)
        return 0;

    pthread_mutex_lock((pthread_mutex_t *)&((GV_MVCCManager *)mgr)->mutex);
    size_t count = 0;
    const GV_TxnEntry *e = mgr->active_txns;
    while (e) {
        count++;
        e = e->next;
    }
    pthread_mutex_unlock((pthread_mutex_t *)&((GV_MVCCManager *)mgr)->mutex);

    return count;
}
