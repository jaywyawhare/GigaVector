/**
 * @file conditional.c
 * @brief CAS-style conditional mutation implementation.
 *
 * Provides compare-and-swap semantics for vector and metadata updates
 * with optimistic concurrency control via per-vector version tracking.
 */

#define _POSIX_C_SOURCE 200809L

#include "specialized/conditional.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/soa_storage.h"
#include "schema/metadata.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "core/compat.h"

/**
 * @brief Per-vector version tracking entry.
 */
typedef struct {
    uint64_t version;              /**< Monotonically increasing version counter. */
    uint64_t updated_at;           /**< Last update timestamp (microseconds since epoch). */
} GV_VersionSlot;

/**
 * @brief Initial capacity for the version tracking array.
 */
#define COND_INITIAL_CAPACITY 1024

/**
 * @brief Conditional-update manager internal structure.
 */
struct GV_CondManager {
    GV_Database *db;               /**< Bound database handle. */
    GV_VersionSlot *slots;         /**< Dynamic array of version slots indexed by vector index. */
    size_t slot_count;             /**< Number of allocated slots. */
};

/**
 * @brief Get current time in microseconds since epoch.
 */
static uint64_t now_microseconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

/**
 * @brief Ensure the version slots array can hold at least (index + 1) entries.
 *
 * Newly allocated slots are zero-initialized (version = 0, updated_at = 0).
 *
 * @return 0 on success, -1 on allocation failure.
 */
static int ensure_slot_capacity(GV_CondManager *mgr, size_t index)
{
    if (index < mgr->slot_count) return 0;

    size_t new_count = mgr->slot_count == 0 ? COND_INITIAL_CAPACITY : mgr->slot_count;
    while (new_count <= index) {
        new_count *= 2;
    }

    GV_VersionSlot *tmp = gv_realloc(mgr->slots, new_count * sizeof(GV_VersionSlot));
    if (!tmp) return -1;

    memset(tmp + mgr->slot_count, 0,
           (new_count - mgr->slot_count) * sizeof(GV_VersionSlot));

    mgr->slots = tmp;
    mgr->slot_count = new_count;
    return 0;
}

/** @brief 1 when @p key is present in @p meta. */
static int metadata_field_exists(const GV_Metadata *meta, const char *key)
{
    return metadata_find(meta, key) != NULL ? 1 : 0;
}

/**
 * @brief Evaluate a single condition against the current state of a vector.
 *
 * Caller must hold the database write lock.
 *
 * @return GV_COND_OK if the condition holds, GV_COND_FAILED otherwise.
 */
static GV_ConditionalResult evaluate_condition(const GV_CondManager *mgr,
                                                size_t index,
                                                const GV_Condition *cond)
{
    GV_Database *db = mgr->db;
    GV_SoAStorage *soa = db_row_store(db);

    switch (cond->type) {

    case GV_COND_VERSION_EQ: {
        uint64_t cur_ver = 0;
        if (index < mgr->slot_count) {
            cur_ver = mgr->slots[index].version;
        }
        return (cur_ver == cond->version) ? GV_COND_OK : GV_COND_CONFLICT;
    }

    case GV_COND_VERSION_LT: {
        uint64_t cur_ver = 0;
        if (index < mgr->slot_count) {
            cur_ver = mgr->slots[index].version;
        }
        return (cur_ver < cond->version) ? GV_COND_OK : GV_COND_CONFLICT;
    }

    case GV_COND_METADATA_EQ: {
        if (!cond->field_name || !cond->field_value) return GV_COND_FAILED;
        GV_Metadata *meta = soa_storage_get_metadata(soa, index);
        const char *val = metadata_find(meta, cond->field_name);
        if (!val || strcmp(val, cond->field_value) != 0) {
            return GV_COND_FAILED;
        }
        return GV_COND_OK;
    }

    case GV_COND_METADATA_EXISTS: {
        if (!cond->field_name) return GV_COND_FAILED;
        GV_Metadata *meta = soa_storage_get_metadata(soa, index);
        return metadata_field_exists(meta, cond->field_name) ? GV_COND_OK : GV_COND_FAILED;
    }

    case GV_COND_METADATA_NOT_EXISTS: {
        if (!cond->field_name) return GV_COND_FAILED;
        GV_Metadata *meta = soa_storage_get_metadata(soa, index);
        return metadata_field_exists(meta, cond->field_name) ? GV_COND_FAILED : GV_COND_OK;
    }

    case GV_COND_NOT_DELETED: {
        int deleted = soa_storage_is_deleted(soa, index);
        return (deleted == 0) ? GV_COND_OK : GV_COND_FAILED;
    }

    default:
        return GV_COND_FAILED;
    }
}

/**
 * @brief Evaluate all conditions for a given vector index.
 *
 * Returns the first non-OK result, or GV_COND_OK if all conditions pass.
 * Caller must hold the database write lock.
 */
static GV_ConditionalResult evaluate_all(const GV_CondManager *mgr,
                                          size_t index,
                                          const GV_Condition *conditions,
                                          size_t condition_count)
{
    for (size_t i = 0; i < condition_count; i++) {
        GV_ConditionalResult r = evaluate_condition(mgr, index, &conditions[i]);
        if (r != GV_COND_OK) return r;
    }
    return GV_COND_OK;
}

/**
 * @brief Bump the version for a vector index and record the update timestamp.
 *
 * Caller must hold the database write lock and must have already ensured
 * slot capacity via ensure_slot_capacity().
 */
static void bump_version(GV_CondManager *mgr, size_t index)
{
    mgr->slots[index].version++;
    mgr->slots[index].updated_at = now_microseconds();
}

GV_CondManager *cond_create(void *db)
{
    if (!db) return NULL;

    GV_CondManager *mgr = gv_calloc(1, sizeof(GV_CondManager));
    if (!mgr) return NULL;

    mgr->db = (GV_Database *)db;
    mgr->slots = NULL;
    mgr->slot_count = 0;

    return mgr;
}

void cond_destroy(GV_CondManager *mgr)
{
    if (!mgr) return;
    gv_free(mgr->slots);
    gv_free(mgr);
}

/**
 * @brief Take the write lock inside a WAL batch and check that @p index names a row with satisfied conditions.
 * @return GV_COND_OK with the lock held, else the failure result with the lock released.
 */
static GV_ConditionalResult cond_begin(GV_CondManager *mgr, size_t index,
                                       const GV_Condition *conditions, size_t condition_count)
{
    GV_Database *db = mgr->db;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    GV_ConditionalResult r = GV_COND_OK;
    if (!rows || index >= rows->count) {
        r = GV_COND_NOT_FOUND;
    } else if (ensure_slot_capacity(mgr, index) != 0) {
        r = GV_COND_FAILED;
    } else {
        r = evaluate_all(mgr, index, conditions, condition_count);
    }
    if (r != GV_COND_OK) {
        pthread_rwlock_unlock(&db->rwlock);
        (void)db_wal_batch_end();
    }
    return r;
}

/**
 * @brief Finish an operation begun by cond_begin: bump the version on success, release the lock, settle the WAL, emit CDC.
 * @param rc Result of the *_locked mutation (0 = applied).
 */
static GV_ConditionalResult cond_end(GV_CondManager *mgr, size_t index, int rc,
                                     GV_CDCEventType cdc_type, GV_EventType wh_type,
                                     const float *data)
{
    GV_Database *db = mgr->db;
    uint64_t seq = 0;
    if (rc == 0) {
        bump_version(mgr, index);
        seq = db_cdc_reserve_locked(db);
    }
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return GV_COND_FAILED;
    }
    if (rc != 0) return GV_COND_FAILED;
    db_emit_change_seq(db, seq, cdc_type, wh_type, index, data, data ? db->dimension : 0);
    return GV_COND_OK;
}

GV_ConditionalResult cond_update_vector(GV_CondManager *mgr, size_t index,
                                            const float *new_data, size_t dimension,
                                            const GV_Condition *conditions,
                                            size_t condition_count)
{
    if (!mgr || !new_data || dimension != mgr->db->dimension) return GV_COND_FAILED;
    GV_ConditionalResult r = cond_begin(mgr, index, conditions, condition_count);
    if (r != GV_COND_OK) return r;
    int rc = db_update_vector_locked(mgr->db, index, new_data, dimension);
    return cond_end(mgr, index, rc, GV_CDC_UPDATE, GV_EVENT_UPDATE, new_data);
}

GV_ConditionalResult cond_update_metadata(GV_CondManager *mgr, size_t index,
                                              const char *key, const char *value,
                                              const GV_Condition *conditions,
                                              size_t condition_count)
{
    if (!mgr || !key || !value) return GV_COND_FAILED;
    GV_ConditionalResult r = cond_begin(mgr, index, conditions, condition_count);
    if (r != GV_COND_OK) return r;
    int rc = db_update_vector_metadata_locked(mgr->db, index, &key, &value, 1);
    return cond_end(mgr, index, rc, GV_CDC_UPDATE, GV_EVENT_UPDATE, NULL);
}

GV_ConditionalResult cond_delete(GV_CondManager *mgr, size_t index,
                                     const GV_Condition *conditions,
                                     size_t condition_count)
{
    if (!mgr) return GV_COND_FAILED;
    GV_ConditionalResult r = cond_begin(mgr, index, conditions, condition_count);
    if (r != GV_COND_OK) return r;
    int rc = db_delete_vector_by_index_locked(mgr->db, index);
    return cond_end(mgr, index, rc, GV_CDC_DELETE, GV_EVENT_DELETE, NULL);
}

uint64_t cond_get_version(const GV_CondManager *mgr, size_t index)
{
    if (!mgr) return 0;

    /* Read lock is sufficient for a version query */
    pthread_rwlock_rdlock(&mgr->db->rwlock);

    uint64_t ver = 0;
    if (index < mgr->slot_count) {
        ver = mgr->slots[index].version;
    }

    pthread_rwlock_unlock(&mgr->db->rwlock);
    return ver;
}

int cond_batch_update(GV_CondManager *mgr,
                          const size_t *indices,
                          const float **vectors,
                          const GV_Condition **conditions,
                          const size_t *condition_counts,
                          size_t batch_size,
                          GV_ConditionalResult *results)
{
    if (!mgr || !indices || !vectors || !conditions || !condition_counts
        || batch_size == 0 || !results) {
        return -1;
    }

    GV_Database *db = mgr->db;
    uint64_t *seqs = (uint64_t *)gv_calloc(batch_size, sizeof(uint64_t));
    if (!seqs) return -1;
    int success_count = 0;

    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    for (size_t i = 0; i < batch_size; i++) {
        size_t idx = indices[i];
        if (!rows || idx >= rows->count) {
            results[i] = GV_COND_NOT_FOUND;
            continue;
        }
        if (ensure_slot_capacity(mgr, idx) != 0 || !vectors[i]) {
            results[i] = GV_COND_FAILED;
            continue;
        }
        GV_ConditionalResult r = evaluate_all(mgr, idx, conditions[i], condition_counts[i]);
        if (r != GV_COND_OK) {
            results[i] = r;
            continue;
        }
        if (db_update_vector_locked(db, idx, vectors[i], db->dimension) != 0) {
            results[i] = GV_COND_FAILED;
            continue;
        }
        bump_version(mgr, idx);
        seqs[i] = db_cdc_reserve_locked(db);
        results[i] = GV_COND_OK;
        success_count++;
    }
    pthread_rwlock_unlock(&db->rwlock);

    int durable = db_wal_batch_end() == 0;
    for (size_t i = 0; i < batch_size; i++) {
        if (results[i] != GV_COND_OK) continue;
        if (durable) {
            db_emit_change_seq(db, seqs[i], GV_CDC_UPDATE, GV_EVENT_UPDATE, indices[i], vectors[i],
                               db->dimension);
        } else {
            db_cdc_cancel(db, seqs[i]);
            results[i] = GV_COND_FAILED;
        }
    }
    gv_free(seqs);
    return durable ? success_count : 0;
}

GV_ConditionalResult cond_migrate_embedding(GV_CondManager *mgr, size_t index,
                                                const float *new_embedding,
                                                size_t dimension,
                                                uint64_t expected_version)
{
    if (!mgr || !new_embedding) return GV_COND_FAILED;

    GV_Condition cond;
    memset(&cond, 0, sizeof(cond));
    cond.type = GV_COND_VERSION_EQ;
    cond.version = expected_version;

    return cond_update_vector(mgr, index, new_embedding, dimension, &cond, 1);
}
