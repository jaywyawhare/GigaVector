#ifndef GV_COLD_PROBE_H
#define GV_COLD_PROBE_H

#include <stdatomic.h>
#include <string.h>

#include "core/http_client.h"
#include "storage/object_store.h"

typedef struct {
    GV_ObjectStore *inner;
    atomic_int batches;
    atomic_int gets;
    atomic_llong bytes;
    atomic_int corrupt_next;
    atomic_int corrupt_skip;
    atomic_int fail_puts;
    atomic_int lose_reply;
    atomic_int false_conflict;
    atomic_int drop_put_if;
    atomic_int fail_at;
    int fail_after;
    atomic_int delay_ms;
    void (*before_put_if)(void *arg);
    void *before_arg;
    atomic_int hold;
    atomic_int fail_leases;
    void (*before_lease)(void *arg);
} Probe;

static int p_is_lease(const char *k) { return strstr(k, ".lease") != NULL; }

static void p_lease_read(Probe *p, const char *k) {
    void (*hook)(void *) = p->before_lease;
    if (!hook || !p_is_lease(k)) return;
    p->before_lease = NULL;
    hook(p->before_arg);
}

static int p_fails(Probe *p, int *skip) {
    int hit = atomic_load(&p->fail_at) > 0 && atomic_fetch_sub(&p->fail_at, 1) == 1;
    *skip = hit && !p->fail_after;
    return hit;
}

static int p_put(void *c, const char *k, const void *d, size_t n) {
    Probe *p = c;
    int skip, hit = p_fails(p, &skip);
    if (hit) return skip ? -1 : (object_store_put(p->inner, k, d, n), -1);
    if (p_is_lease(k) && atomic_load(&p->fail_leases) > 0 && atomic_fetch_sub(&p->fail_leases, 1) > 0) return -1;
    if (atomic_load(&p->fail_puts) > 0 && atomic_fetch_sub(&p->fail_puts, 1) > 0) return -1;
    return object_store_put(p->inner, k, d, n);
}
static int p_get(void *c, const char *k, void **d, size_t *n) {
    int skip;
    p_lease_read(c, k);
    return p_fails(c, &skip) ? -1 : object_store_get(((Probe *)c)->inner, k, d, n);
}
static int p_del(void *c, const char *k) {
    int skip, hit = p_fails(c, &skip), rc = skip ? -1 : object_store_delete(((Probe *)c)->inner, k);
    return hit ? -1 : rc;
}
static int p_exists(void *c, const char *k) { return object_store_exists(((Probe *)c)->inner, k); }
static int p_ranges(void *c, GV_ObjectRange *r, size_t n) {
    Probe *p = c;
    int skip;
    if (p_fails(p, &skip)) {
        for (size_t i = 0; i < n; i++) r[i].status = GV_OBJECT_ERROR;
        return -1;
    }
    if (atomic_load(&p->delay_ms)) gv_http_sleep_ms(atomic_load(&p->delay_ms));
    int rc = object_store_get_ranges(p->inner, r, n);
    atomic_fetch_add(&p->batches, 1);
    atomic_fetch_add(&p->gets, (int)n);
    for (size_t i = 0; i < n; i++) atomic_fetch_add(&p->bytes, (long long)r[i].got);
    if (atomic_load(&p->corrupt_skip) > 0) {
        atomic_fetch_sub(&p->corrupt_skip, 1);
    } else if (atomic_load(&p->corrupt_next) > 0 && r[0].got) {
        atomic_fetch_sub(&p->corrupt_next, 1);
        ((unsigned char *)r[0].buf)[r[0].got / 2] ^= 0x40;
    }
    int armed = 1;
    if (atomic_compare_exchange_strong(&p->hold, &armed, 2)) {
        ((unsigned char *)r[0].buf)[0] ^= 0x40;
        while (atomic_load(&p->hold)) gv_http_sleep_ms(1);
    }
    return rc;
}
static int p_tagged(void *c, const char *k, void **d, size_t *n, char e[GV_OBJECT_ETAG_MAX]) {
    Probe *p = c;
    int skip;
    p_lease_read(p, k);
    if (p_fails(p, &skip)) return GV_OBJECT_ERROR;
    if (!p_is_lease(k)) atomic_fetch_add(&p->batches, 1);
    return object_store_get_tagged(p->inner, k, d, n, e);
}
static int p_put_if(void *c, const char *k, const void *d, size_t n, const char *m, char e[GV_OBJECT_ETAG_MAX]) {
    Probe *p = c;
    void (*hook)(void *) = p->before_put_if;
    p->before_put_if = NULL;
    if (hook) hook(p->before_arg);
    if (atomic_load(&p->drop_put_if) > 0) {
        atomic_fetch_sub(&p->drop_put_if, 1);
        return GV_OBJECT_ERROR;
    }
    int skip, hit = p_fails(p, &skip);
    if (skip) return GV_OBJECT_ERROR;
    int rc = m ? object_store_put_if_match(p->inner, k, d, n, m, e) : object_store_put_if_absent(p->inner, k, d, n, e);
    if (hit) return GV_OBJECT_ERROR;
    if (rc == 0 && atomic_load(&p->lose_reply) > 0) {
        atomic_fetch_sub(&p->lose_reply, 1);
        return GV_OBJECT_ERROR;
    }
    if (rc == 0 && atomic_load(&p->false_conflict) > 0) {
        atomic_fetch_sub(&p->false_conflict, 1);
        return GV_OBJECT_CONFLICT;
    }
    return rc;
}
static int p_list(void *c, const char *x, GV_ObjectListFn f, void *a) {
    int skip;
    return p_fails(c, &skip) ? GV_OBJECT_ERROR : object_store_list(((Probe *)c)->inner, x, f, a);
}

static GV_ObjectStore *probe_open(Probe *p, const char *root) {
    memset(p, 0, sizeof(*p));
    p->inner = object_store_open_fs(root);
    GV_ObjectStoreOps ops = {.put = p_put, .get = p_get, .del = p_del, .exists = p_exists, .ctx = p,
                             .get_ranges = p_ranges, .get_tagged = p_tagged, .put_if = p_put_if, .list = p_list};
    return object_store_wrap(&ops);
}

static void probe_close(Probe *p, GV_ObjectStore *os) {
    object_store_destroy(os);
    object_store_destroy(p->inner);
}

#endif
