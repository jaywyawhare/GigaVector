#ifndef GV_BENCH_LATENCY_STORE_H
#define GV_BENCH_LATENCY_STORE_H

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/memory.h"
#include "core/utils.h"
#include "storage/object_store.h"
#include "bench_util.h"

typedef struct {
    double get_p50_ms;
    double get_p99_ms;
    double put_ms;
    double stream_mb_s;
    double total_mb_s;
    size_t connections;
} LatencyModel;

typedef struct {
    GV_ObjectStore *inner;
    LatencyModel m;
    pthread_mutex_t mu;
    uint64_t rng;
    double wire_free;
    uint64_t batches;
    uint64_t gets;
    uint64_t bytes;
} LatencyStore;

static inline LatencyModel latency_model_default(void) {
    return (LatencyModel){63.0, 78.0, 100.0, 100.0, 1250.0, 128};
}

static inline void latency_sleep_until(double ms) {
    double left = ms - now_ms();
    if (left <= 0) return;
    struct timespec ts = {(time_t)(left / 1e3), (long)(fmod(left, 1e3) * 1e6)};
    nanosleep(&ts, NULL);
}

static inline double latency_uniform(LatencyStore *s) {
    s->rng = gv_mix64(s->rng + 0x9E3779B97F4A7C15ULL);
    return ((double)(s->rng >> 11) + 0.5) / 9007199254740992.0;
}

static inline double latency_first_byte(LatencyStore *s) {
    double sigma = log(s->m.get_p99_ms / s->m.get_p50_ms) / 2.3263;
    double z = sqrt(-2.0 * log(latency_uniform(s))) * cos(6.283185307179586 * latency_uniform(s));
    return s->m.get_p50_ms * exp(sigma * z);
}

static inline int latency_get_ranges(void *ctx, GV_ObjectRange *r, size_t n) {
    LatencyStore *s = (LatencyStore *)ctx;
    double start = now_ms(), last = 0.0;
    int rc = object_store_get_ranges(s->inner, r, n);
    size_t slots = n < s->m.connections ? n : s->m.connections, bytes = 0;
    double *busy = (double *)calloc(slots, sizeof(double));
    pthread_mutex_lock(&s->mu);
    for (size_t i = 0; i < n; i++) {
        size_t at = 0;
        for (size_t j = 1; j < slots; j++) if (busy[j] < busy[at]) at = j;
        busy[at] += latency_first_byte(s) + (double)r[i].got / (s->m.stream_mb_s * 1e3);
        if (busy[at] > last) last = busy[at];
        bytes += r[i].got;
    }
    if (s->wire_free < start) s->wire_free = start;
    s->wire_free += (double)bytes / (s->m.total_mb_s * 1e3);
    double floor_ms = s->wire_free + s->m.get_p50_ms;
    s->batches++;
    s->gets += n;
    s->bytes += bytes;
    pthread_mutex_unlock(&s->mu);
    free(busy);
    latency_sleep_until(start + last > floor_ms ? start + last : floor_ms);
    return rc;
}

static inline void latency_one_get(LatencyStore *s, double start, size_t len) {
    pthread_mutex_lock(&s->mu);
    double ms = latency_first_byte(s) + (double)len / (s->m.stream_mb_s * 1e3);
    s->batches++;
    s->gets++;
    s->bytes += len;
    pthread_mutex_unlock(&s->mu);
    latency_sleep_until(start + ms);
}

static inline int latency_get_tagged(void *ctx, const char *key, void **data, size_t *len, char etag[GV_OBJECT_ETAG_MAX]) {
    LatencyStore *s = (LatencyStore *)ctx;
    double start = now_ms();
    int rc = object_store_get_tagged(s->inner, key, data, len, etag);
    latency_one_get(s, start, rc == 0 ? *len : 0);
    return rc;
}

static inline int latency_get(void *ctx, const char *key, void **data, size_t *len) {
    LatencyStore *s = (LatencyStore *)ctx;
    double start = now_ms();
    int rc = object_store_get(s->inner, key, data, len);
    latency_one_get(s, start, rc == 0 ? *len : 0);
    return rc;
}

static inline int latency_put(void *ctx, const char *key, const void *data, size_t len) {
    LatencyStore *s = (LatencyStore *)ctx;
    double end = now_ms() + s->m.put_ms + (double)len / (s->m.stream_mb_s * 1e3);
    int rc = object_store_put(s->inner, key, data, len);
    latency_sleep_until(end);
    return rc;
}

static inline int latency_put_if(void *ctx, const char *key, const void *data, size_t len, const char *if_match,
                                 char etag[GV_OBJECT_ETAG_MAX]) {
    LatencyStore *s = (LatencyStore *)ctx;
    double end = now_ms() + s->m.put_ms + (double)len / (s->m.stream_mb_s * 1e3);
    int rc = if_match ? object_store_put_if_match(s->inner, key, data, len, if_match, etag)
                      : object_store_put_if_absent(s->inner, key, data, len, etag);
    latency_sleep_until(end);
    return rc;
}

static inline int latency_del(void *ctx, const char *key) {
    return object_store_delete(((LatencyStore *)ctx)->inner, key);
}

static inline int latency_exists(void *ctx, const char *key) {
    LatencyStore *s = (LatencyStore *)ctx;
    latency_one_get(s, now_ms(), 0);
    return object_store_exists(s->inner, key);
}

static inline int latency_list(void *ctx, const char *prefix, GV_ObjectListFn fn, void *arg) {
    return object_store_list(((LatencyStore *)ctx)->inner, prefix, fn, arg);
}

static inline GV_ObjectStore *latency_store_open(LatencyStore *state, GV_ObjectStore *inner, LatencyModel m) {
    memset(state, 0, sizeof(*state));
    state->inner = inner;
    state->m = m;
    state->rng = 42;
    pthread_mutex_init(&state->mu, NULL);
    GV_ObjectStoreOps ops = {.put = latency_put, .get = latency_get, .del = latency_del, .exists = latency_exists,
                             .ctx = state, .get_ranges = latency_get_ranges, .get_tagged = latency_get_tagged,
                             .put_if = latency_put_if, .list = latency_list};
    return object_store_wrap(&ops);
}

#endif
