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
    void *ctx;
    size_t interval_sec;
    int stop;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    pthread_t thread;
};

static void *maintenance_main(void *arg) {
    GV_Maintenance *m = (GV_Maintenance *)arg;
    pthread_mutex_lock(&m->mutex);
    while (!m->stop) {
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += (time_t)m->interval_sec;
        int rc = 0;
        while (!m->stop && rc == 0) rc = pthread_cond_timedwait(&m->cond, &m->mutex, &until);
        if (m->stop || rc != ETIMEDOUT) break;
        pthread_mutex_unlock(&m->mutex);
        m->pass(m->ctx);
        pthread_mutex_lock(&m->mutex);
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
