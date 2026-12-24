#ifndef GIGAVECTOR_INDEX_IVF_RETRAIN_H
#define GIGAVECTOR_INDEX_IVF_RETRAIN_H

#include <stddef.h>
#include "storage/database.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Drift of the IVF index: mean squared distance of live vectors to their centroids over that at training.
 * Takes db->rwlock for reading, so the caller must not hold it.
 * @param db Database instance; must be non-NULL.
 * @return Drift ratio, or -1.0f on error.
 */
float ivf_retrain_check_drift(GV_Database *db);

/**
 * @brief Retrain the IVF index on a background thread; a no-op while a retrain is in progress.
 * @param db Database instance; must be non-NULL.
 * @return 0 on success (thread spawned), -1 on error.
 */
int ivf_retrain_trigger(GV_Database *db);

/**
 * @brief Join the background retrain thread, if any (called from db_close).
 * @param db Database instance; must be non-NULL.
 */
void ivf_retrain_stop(GV_Database *db);

/**
 * @brief Configure automatic IVF retraining, checked after each insert.
 * @param db                Database instance; must be non-NULL.
 * @param drift_threshold   Fractional drift above initial inertia that
 *                          triggers retrain (e.g. 0.15 = 15 %).
 * @param min_new_vectors   Minimum number of inserts before drift is
 *                          checked (default 50000).
 */
void gv_db_set_retrain_config(GV_Database *db, float drift_threshold,
                               size_t min_new_vectors);

/**
 * @brief Retrain the IVF index on the calling thread, after joining any background retrain.
 * @param db Database instance; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int gv_db_trigger_retrain(GV_Database *db);

/**
 * @brief Query the current retrain status.
 *
 * @param db         Database instance; must be non-NULL.
 * @param is_running Output: 1 if a retrain thread is active, else 0.
 *                   May be NULL.
 * @param last_drift Output: last drift ratio returned by
 *                   ivf_retrain_check_drift().  May be NULL.
 */
void gv_db_retrain_status(const GV_Database *db, int *is_running,
                           float *last_drift);

#ifdef __cplusplus
}
#endif

#endif
