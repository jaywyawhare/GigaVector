/**
 * @file admin_jobs.c
 * @brief Single-worker bounded job queue for slow admin API operations.
 */
#include "api/admin_jobs.h"
#include "core/memory.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#define GV_JOB_HISTORY 128u
#define GV_JOB_MSG_MAX 256u
#define GV_JOB_KIND_MAX 32u
#define GV_JOB_SCOPE_MAX 64u

typedef struct {
    uint64_t id;
    GV_JobState state;
    char kind[GV_JOB_KIND_MAX];
    char msg[GV_JOB_MSG_MAX];
    char scope[GV_JOB_SCOPE_MAX];
    GV_JobFn fn;
    void *arg;
    GV_JobFreeFn free_fn;
} GV_Job;

struct GV_AdminJobs {
    GV_Job ring[GV_JOB_HISTORY];
    uint64_t next_id;
    uint64_t next_run_id;
    size_t pending;
    size_t max_pending;
    int stop;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    pthread_t worker;
};

/** @brief Ring slot for job @p id. */
static GV_Job *job_slot(GV_AdminJobs *jobs, uint64_t id) {
    return &jobs->ring[id % GV_JOB_HISTORY];
}

static void *admin_jobs_main(void *arg) {
    GV_AdminJobs *jobs = (GV_AdminJobs *)arg;
    pthread_mutex_lock(&jobs->mutex);
    for (;;) {
        while (!jobs->stop && jobs->pending == 0) {
            pthread_cond_wait(&jobs->cond, &jobs->mutex);
        }
        if (jobs->stop) break;
        GV_Job *job = job_slot(jobs, jobs->next_run_id);
        jobs->next_run_id++;
        jobs->pending--;
        job->state = GV_JOB_RUNNING;
        GV_JobFn fn = job->fn;
        void *job_arg = job->arg;
        GV_JobFreeFn free_fn = job->free_fn;
        uint64_t id = job->id;
        pthread_mutex_unlock(&jobs->mutex);

        char msg[GV_JOB_MSG_MAX] = {0};
        int rc = fn(job_arg, msg, sizeof(msg));
        if (free_fn) free_fn(job_arg);

        pthread_mutex_lock(&jobs->mutex);
        job = job_slot(jobs, id);
        if (job->id == id) {
            job->state = rc == 0 ? GV_JOB_SUCCEEDED : GV_JOB_FAILED;
            snprintf(job->msg, sizeof(job->msg), "%s", msg);
            job->fn = NULL;
            job->arg = NULL;
            job->free_fn = NULL;
        }
    }
    pthread_mutex_unlock(&jobs->mutex);
    return NULL;
}

GV_AdminJobs *admin_jobs_create(size_t max_pending) {
    GV_AdminJobs *jobs = gv_calloc(1, sizeof(*jobs));
    if (!jobs) return NULL;
    jobs->max_pending = max_pending ? max_pending : 16;
    if (jobs->max_pending > GV_JOB_HISTORY / 2) jobs->max_pending = GV_JOB_HISTORY / 2;
    jobs->next_id = 1;
    jobs->next_run_id = 1;
    if (pthread_mutex_init(&jobs->mutex, NULL) != 0) {
        gv_free(jobs);
        return NULL;
    }
    if (pthread_cond_init(&jobs->cond, NULL) != 0) {
        pthread_mutex_destroy(&jobs->mutex);
        gv_free(jobs);
        return NULL;
    }
    if (pthread_create(&jobs->worker, NULL, admin_jobs_main, jobs) != 0) {
        pthread_cond_destroy(&jobs->cond);
        pthread_mutex_destroy(&jobs->mutex);
        gv_free(jobs);
        return NULL;
    }
    return jobs;
}

void admin_jobs_destroy(GV_AdminJobs *jobs) {
    if (!jobs) return;
    pthread_mutex_lock(&jobs->mutex);
    jobs->stop = 1;
    pthread_cond_broadcast(&jobs->cond);
    pthread_mutex_unlock(&jobs->mutex);
    pthread_join(jobs->worker, NULL);

    for (uint64_t id = jobs->next_run_id; id < jobs->next_id; id++) {
        GV_Job *job = job_slot(jobs, id);
        if (job->id == id && job->state == GV_JOB_QUEUED && job->free_fn) {
            job->free_fn(job->arg);
        }
    }
    pthread_cond_destroy(&jobs->cond);
    pthread_mutex_destroy(&jobs->mutex);
    gv_free(jobs);
}

int admin_jobs_submit(GV_AdminJobs *jobs, const char *kind, GV_JobFn fn, void *arg,
                      GV_JobFreeFn free_fn, uint64_t *id_out) {
    return admin_jobs_submit_scoped(jobs, NULL, kind, fn, arg, free_fn, id_out);
}

int admin_jobs_in_scope(GV_AdminJobs *jobs, uint64_t id, const char *scope) {
    if (!jobs || id == 0) return 0;
    pthread_mutex_lock(&jobs->mutex);
    GV_Job *job = job_slot(jobs, id);
    int in = job->id == id && strcmp(job->scope, scope ? scope : "") == 0;
    pthread_mutex_unlock(&jobs->mutex);
    return in;
}

int admin_jobs_submit_scoped(GV_AdminJobs *jobs, const char *scope, const char *kind, GV_JobFn fn,
                             void *arg, GV_JobFreeFn free_fn, uint64_t *id_out) {
    if (!jobs || !fn || (scope && strlen(scope) >= GV_JOB_SCOPE_MAX)) return -1;
    pthread_mutex_lock(&jobs->mutex);
    if (jobs->stop || jobs->pending >= jobs->max_pending) {
        pthread_mutex_unlock(&jobs->mutex);
        return -1;
    }
    uint64_t id = jobs->next_id++;
    GV_Job *job = job_slot(jobs, id);
    memset(job, 0, sizeof(*job));
    job->id = id;
    job->state = GV_JOB_QUEUED;
    snprintf(job->kind, sizeof(job->kind), "%s", kind ? kind : "job");
    snprintf(job->scope, sizeof(job->scope), "%s", scope ? scope : "");
    job->fn = fn;
    job->arg = arg;
    job->free_fn = free_fn;
    jobs->pending++;
    pthread_cond_signal(&jobs->cond);
    pthread_mutex_unlock(&jobs->mutex);
    if (id_out) *id_out = id;
    return 0;
}

int admin_jobs_status(GV_AdminJobs *jobs, uint64_t id, GV_JobState *state,
                      char *kind, size_t kind_size, char *msg, size_t msg_size) {
    if (!jobs || id == 0) return -1;
    pthread_mutex_lock(&jobs->mutex);
    GV_Job *job = job_slot(jobs, id);
    int found = job->id == id;
    if (found) {
        if (state) *state = job->state;
        if (kind && kind_size) snprintf(kind, kind_size, "%s", job->kind);
        if (msg && msg_size) snprintf(msg, msg_size, "%s", job->msg);
    }
    pthread_mutex_unlock(&jobs->mutex);
    return found ? 0 : -1;
}

const char *admin_job_state_string(GV_JobState state) {
    switch (state) {
        case GV_JOB_QUEUED:    return "queued";
        case GV_JOB_RUNNING:   return "running";
        case GV_JOB_SUCCEEDED: return "succeeded";
        case GV_JOB_FAILED:    return "failed";
        default:               return "unknown";
    }
}
