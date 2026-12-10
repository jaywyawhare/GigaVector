#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "index/ivf_retrain.h"
#include "index/ivfflat.h"
#include "index/ivfpq.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "storage/database.h"

#include "index/ivf_base.h"
#include "core/memory.h"

typedef struct {
    float (*inertia)(const void *index);
    float *(*snapshot)(const void *index, size_t *count);
    size_t (*nlist)(const void *index);
    int (*apply)(void *index, const float *centroids, size_t nlist);
} IvfRetrainOps;

static const IvfRetrainOps *ivf_retrain_ops(GV_IndexType type) {
    static const IvfRetrainOps flat = {ivfflat_compute_inertia, ivfflat_snapshot_live,
                                       ivfflat_nlist, ivfflat_apply_centroids};
    static const IvfRetrainOps sq8 = {ivfsq8_compute_inertia, ivfsq8_snapshot_live,
                                      ivfsq8_nlist, ivfsq8_apply_centroids};
    static const IvfRetrainOps tq = {ivfturboquant_compute_inertia, ivfturboquant_snapshot_live,
                                     ivfturboquant_nlist, ivfturboquant_apply_centroids};
    switch (type) {
        case GV_INDEX_TYPE_IVFFLAT: return &flat;
        case GV_INDEX_TYPE_IVFSQ8: return &sq8;
        case GV_INDEX_TYPE_IVFTURBOQUANT: return &tq;
        default: return NULL;
    }
}

/**
 * Compute current inertia for the IVF index stored in db->hnsw_index.
 * Returns -1.0f if the index type is not a supported IVF variant.
 */
static float db_compute_ivf_inertia(GV_Database *db) {
    if (!db) return -1.0f;
    const IvfRetrainOps *ops = ivf_retrain_ops(db->index_type);
    return ops ? ops->inertia(db->hnsw_index) : -1.0f;
}

/** Retrain the IVF coarse centroids; the caller must not hold db->rwlock. */
static int db_do_ivf_retrain(GV_Database *db) {
    if (!db) return -1;

    pthread_rwlock_rdlock(&db->rwlock);
    const IvfRetrainOps *ops = ivf_retrain_ops(db->index_type);
    void *index = db->hnsw_index;
    GV_IndexType type = db->index_type;
    size_t live = 0, nlist = 0;
    float *snap = NULL;
    if (ops && index) {
        nlist = ops->nlist(index);
        snap = ops->snapshot(index, &live);
    }
    size_t dim = db->dimension;
    pthread_rwlock_unlock(&db->rwlock);
    if (!snap) return -1;

    int rc = -1;
    float *centroids = NULL;
    size_t cbytes;
    if (live >= nlist && nlist > 0 && ivf_mul3_size(nlist, dim, sizeof(float), &cbytes) == 0) {
        centroids = (float *)gv_alloc(cbytes);
    }
    if (centroids && ivf_train_centroids(snap, live, dim, nlist, 10, centroids) == 0) {
        pthread_rwlock_wrlock(&db->rwlock);
        if (db->hnsw_index == index && db->index_type == type && ops->nlist(index) == nlist) {
            rc = ops->apply(index, centroids, nlist);
            if (rc == 0) {
                float new_inertia = ops->inertia(index);
                pthread_mutex_lock(&db->retrain_mutex);
                db->initial_inertia = (new_inertia > 0.0f) ? new_inertia : db->initial_inertia;
                db->inserts_since_retrain = 0;
                db->last_retrain_drift = 1.0f;
                pthread_mutex_unlock(&db->retrain_mutex);
            }
        }
        pthread_rwlock_unlock(&db->rwlock);
    }
    gv_free(centroids);
    gv_free(snap);
    return rc;
}

static void *retrain_thread_fn(void *arg) {
    GV_Database *db = (GV_Database *)arg;
    db_do_ivf_retrain(db);

    pthread_mutex_lock(&db->retrain_mutex);
    db->retrain_running = 0;
    pthread_mutex_unlock(&db->retrain_mutex);

    return NULL;
}

float ivf_retrain_check_drift(GV_Database *db) {
    if (!db) return -1.0f;

    pthread_rwlock_rdlock(&db->rwlock);
    float current_inertia = db_compute_ivf_inertia(db);
    pthread_rwlock_unlock(&db->rwlock);
    if (current_inertia < 0.0f) return -1.0f;

    pthread_mutex_lock(&db->retrain_mutex);
    db->inserts_since_retrain = 0;
    float drift = 1.0f;
    if (db->initial_inertia <= 0.0f) {
        db->initial_inertia = current_inertia;
    } else {
        drift = current_inertia / db->initial_inertia;
        db->last_retrain_drift = drift;
    }
    pthread_mutex_unlock(&db->retrain_mutex);

    return drift;
}

int ivf_retrain_trigger(GV_Database *db) {
    if (!db) return -1;

    pthread_mutex_lock(&db->retrain_mutex);
    if (db->retrain_running) {
        pthread_mutex_unlock(&db->retrain_mutex);
        return 0; /* already in progress */
    }
    /* Reap a previously-completed worker (finished, retrain_running cleared, but
     * never joined) before reusing the handle - otherwise pthread_create would
     * overwrite retrain_thread and leak the old thread's resources. Join outside
     * the lock (the worker's completion path also takes retrain_mutex). */
    if (db->retrain_thread_joinable) {
        pthread_t prev = db->retrain_thread;
        db->retrain_thread_joinable = 0;
        pthread_mutex_unlock(&db->retrain_mutex);
        pthread_join(prev, NULL);
        pthread_mutex_lock(&db->retrain_mutex);
        /* Another trigger may have raced in during the join window. */
        if (db->retrain_running) { pthread_mutex_unlock(&db->retrain_mutex); return 0; }
    }
    db->retrain_running = 1;

    int rc = pthread_create(&db->retrain_thread, NULL, retrain_thread_fn, db);
    if (rc != 0) {
        db->retrain_running = 0;
        pthread_mutex_unlock(&db->retrain_mutex);
        return -1;
    }
    db->retrain_thread_joinable = 1;
    pthread_mutex_unlock(&db->retrain_mutex);
    return 0;
}

void ivf_retrain_stop(GV_Database *db) {
    if (!db) return;

    /* Atomically claim the join under the mutex: capture the thread handle and
     * clear retrain_running so a concurrent caller sees "not running" and does
     * not attempt to join the same pthread_t (which is undefined behaviour).
     * Only the caller that observed running != 0 performs the join, outside
     * the lock, using the captured handle. */
    pthread_mutex_lock(&db->retrain_mutex);
    /* Join if a worker is still running OR finished but not yet reaped. */
    int should_join = db->retrain_running || db->retrain_thread_joinable;
    pthread_t thread = db->retrain_thread;
    db->retrain_running = 0;
    db->retrain_thread_joinable = 0;
    pthread_mutex_unlock(&db->retrain_mutex);

    if (should_join) {
        pthread_join(thread, NULL);
    }
}

void gv_db_set_retrain_config(GV_Database *db, float drift_threshold,
                               size_t min_new_vectors) {
    if (!db) return;
    pthread_mutex_lock(&db->retrain_mutex);
    db->retrain_enabled = 1;
    db->retrain_drift_threshold = drift_threshold;
    db->retrain_min_new_vectors = min_new_vectors;
    pthread_mutex_unlock(&db->retrain_mutex);
}

int gv_db_trigger_retrain(GV_Database *db) {
    if (!db) return -1;

    /* Await and reap any outstanding async worker (running or finished-unjoined),
     * then run synchronously on the calling thread. */
    ivf_retrain_stop(db);

    return db_do_ivf_retrain(db);
}

void gv_db_retrain_status(const GV_Database *db, int *is_running,
                           float *last_drift) {
    if (!db) return;

    /* Cast away const for mutex - the mutex is logically const here */
    GV_Database *mdb = (GV_Database *)(uintptr_t)db;
    pthread_mutex_lock(&mdb->retrain_mutex);
    if (is_running) *is_running = db->retrain_running;
    if (last_drift) *last_drift = db->last_retrain_drift;
    pthread_mutex_unlock(&mdb->retrain_mutex);
}
