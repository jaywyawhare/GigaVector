/**
 * @file admin_jobs.h
 * @brief Background runner for slow administrative API operations.
 */
#ifndef GIGAVECTOR_GV_ADMIN_JOBS_H
#define GIGAVECTOR_GV_ADMIN_JOBS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_JOB_QUEUED = 0,
    GV_JOB_RUNNING = 1,
    GV_JOB_SUCCEEDED = 2,
    GV_JOB_FAILED = 3
} GV_JobState;

typedef int (*GV_JobFn)(void *arg, char *msg, size_t msg_size);
typedef void (*GV_JobFreeFn)(void *arg);

typedef struct GV_AdminJobs GV_AdminJobs;

/** @brief Start a runner whose queue holds at most @p max_pending jobs (0 -> 16). */
GV_AdminJobs *admin_jobs_create(size_t max_pending);

/** @brief Finish the running job, drop queued ones and join the worker. */
void admin_jobs_destroy(GV_AdminJobs *jobs);

/**
 * @brief Queue a job.
 * @param kind short label, copied
 * @return 0 with *id_out set; -1 when the queue is full or on allocation failure.
 */
int admin_jobs_submit(GV_AdminJobs *jobs, const char *kind, GV_JobFn fn, void *arg,
                      GV_JobFreeFn free_fn, uint64_t *id_out);

/** @brief admin_jobs_submit for a job that belongs to @p scope (NULL = none), copied. */
int admin_jobs_submit_scoped(GV_AdminJobs *jobs, const char *scope, const char *kind, GV_JobFn fn,
                             void *arg, GV_JobFreeFn free_fn, uint64_t *id_out);

/** @brief 1 when job @p id was submitted under @p scope (NULL = none). */
int admin_jobs_in_scope(GV_AdminJobs *jobs, uint64_t id, const char *scope);

/**
 * @brief Look up a recent job by id.
 * @return 0 when found, -1 when unknown or already evicted.
 */
int admin_jobs_status(GV_AdminJobs *jobs, uint64_t id, GV_JobState *state,
                      char *kind, size_t kind_size, char *msg, size_t msg_size);

/** @brief Lower-case name of a job state. */
const char *admin_job_state_string(GV_JobState state);

#ifdef __cplusplus
}
#endif

#endif
