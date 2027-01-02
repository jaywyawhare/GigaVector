/**
 * @file maintenance.c
 * @brief Background thread that runs one periodic maintenance pass for a server.
 */
#include "api/maintenance.h"
#include "core/memory.h"

#include <errno.h>
#include <pthread.h>
#include <time.h>

struct GV_Maintenance {
    void (*pass)(void *ctx);
    void (*soon)(void *ctx);
    void *ctx;
    size_t interval_sec;
    int stop;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    pthread_t thread;
};

/** @brief The time of the pass after one that ends now. */
static struct timespec maintenance_next(const GV_Maintenance *m) {
    struct timespec at;
    clock_gettime(CLOCK_REALTIME, &at);
    at.tv_sec += (time_t)m->interval_sec;
    return at;
}

static void *maintenance_main(void *arg) {
    GV_Maintenance *m = (GV_Maintenance *)arg;
    pthread_mutex_lock(&m->mutex);
    struct timespec until = maintenance_next(m);
    while (!m->stop) {
        int rc = 0;
        while (!m->stop && !m->soon && rc == 0) rc = pthread_cond_timedwait(&m->cond, &m->mutex, &until);
        if (m->stop || (rc != 0 && rc != ETIMEDOUT)) break;
        struct timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        int due = rc == ETIMEDOUT || now.tv_sec > until.tv_sec;
        void (*run)(void *ctx) = due ? m->pass : m->soon;
        if (!due) m->soon = NULL;
        pthread_mutex_unlock(&m->mutex);
        run(m->ctx);
        pthread_mutex_lock(&m->mutex);
        if (due) until = maintenance_next(m);
    }
    pthread_mutex_unlock(&m->mutex);
    return NULL;
}

GV_Maintenance *maintenance_start(size_t interval_sec, void (*pass)(void *ctx), void *ctx) {
    if (interval_sec == 0 || !pass) return NULL;
    GV_Maintenance *m = (GV_Maintenance *)gv_calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->pass = pass;
    m->ctx = ctx;
    m->interval_sec = interval_sec;
    if (pthread_mutex_init(&m->mutex, NULL) != 0) {
        gv_free(m);
        return NULL;
    }
    if (pthread_cond_init(&m->cond, NULL) != 0) {
        pthread_mutex_destroy(&m->mutex);
        gv_free(m);
        return NULL;
    }
    if (pthread_create(&m->thread, NULL, maintenance_main, m) != 0) {
        pthread_cond_destroy(&m->cond);
        pthread_mutex_destroy(&m->mutex);
        gv_free(m);
        return NULL;
    }
    return m;
}

void maintenance_run_soon(GV_Maintenance *m, void (*task)(void *ctx)) {
    if (!m) return;
    pthread_mutex_lock(&m->mutex);
    m->soon = task;
    pthread_cond_signal(&m->cond);
    pthread_mutex_unlock(&m->mutex);
}

void maintenance_stop(GV_Maintenance *m) {
    if (!m) return;
    pthread_mutex_lock(&m->mutex);
    m->stop = 1;
    pthread_cond_signal(&m->cond);
    pthread_mutex_unlock(&m->mutex);
    pthread_join(m->thread, NULL);
    pthread_cond_destroy(&m->cond);
    pthread_mutex_destroy(&m->mutex);
    gv_free(m);
}
