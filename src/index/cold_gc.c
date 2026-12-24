/**
 * @file cold_gc.c
 * @brief Garbage collection of the cold index: when objects left the manifest, who may still read them, and their removal.
 */

#include "cold_state.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/memory.h"
#include "core/utils.h"

#define RETIRED_MAX       4096
#define LEASE_MAGIC       UINT64_C(0x3145534145434c47)
#define LEASE_BYTES       44
#define LEASE_BUILD_SEC   3600
#define LEASE_CLOCK_SLACK 3600
#define LEASE_LAST_SHARE  8

/** @brief gv_alloc'd sorted low halves of the ids @p s references, one slot left free; NULL when out of memory. */
static uint64_t *snap_ids(const ColdSnap *s, size_t *count) {
    uint64_t *ids = (uint64_t *)gv_alloc((2 * s->nsegs + s->nlogs + 1) * sizeof(*ids));
    size_t n = 0;
    if (!ids) return NULL;
    for (size_t i = 0; i < s->nsegs; i++) {
        ids[n++] = s->segs[i].seg->id.lo;
        if (s->segs[i].dead) ids[n++] = s->segs[i].dead->id.lo;
    }
    for (size_t i = 0; i < s->nlogs; i++) ids[n++] = s->logs[i]->id.lo;
    qsort(ids, n, sizeof(*ids), gv_cold_cmp_u64);
    *count = n;
    return ids;
}

int gv_cold_retire(const ColdSnap *base, ColdSnap *next) {
    const ColdSnap *from = next->forgets ? next : base;
    size_t live, n = from->nretired;
    uint64_t *ids = snap_ids(next, &live);
    ColdRetired *all = (ColdRetired *)gv_alloc((base->nretired + 2 * base->nsegs + base->nlogs + 1) * sizeof(*all));
    if (!ids || !all) {
        gv_free(ids);
        gv_free(all);
        return -1;
    }
    int64_t now = (int64_t)time(NULL);
    if (n) memcpy(all, from->retired, n * sizeof(*all));
    for (size_t i = 0; i < 2 * base->nsegs + base->nlogs; i++) {
        const ColdSegRef *r = i < 2 * base->nsegs ? &base->segs[i / 2] : NULL;
        if (r && i % 2 && !r->dead) continue;
        ColdId id = !r ? base->logs[i - 2 * base->nsegs]->id : i % 2 ? r->dead->id : r->seg->id;
        if (!gv_cold_has_id(ids, live, id.lo)) all[n++] = (ColdRetired){id, next->seq, now};
    }
    next->floor_time = base->floor_time;
    next->floor_seq = base->floor_seq;
    size_t drop = n > RETIRED_MAX ? n - RETIRED_MAX : 0;
    for (size_t i = 0; i < drop; i++) {
        if (all[i].time > next->floor_time) next->floor_time = all[i].time;
        if (all[i].seq > next->floor_seq) next->floor_seq = all[i].seq;
    }
    memmove(all, all + drop, (n - drop) * sizeof(*all));
    gv_free(next->retired);
    next->retired = all;
    next->nretired = n - drop;
    gv_free(ids);
    return 0;
}

/** @brief Oldest manifest that this handle's snapshots came from. */
static uint64_t oldest_snapshot(GV_ColdIndex *ci) {
    uint64_t seq = UINT64_MAX;
    pthread_mutex_lock(&ci->snap_mu);
    for (const ColdSnap *s = ci->snaps; s; s = s->older) if (s->seq < seq) seq = s->seq;
    pthread_mutex_unlock(&ci->snap_mu);
    return seq;
}

int gv_cold_lease_renew(GV_ColdIndex *ci, ColdLease *l, uint64_t seq, int64_t seconds, int build) {
    int64_t now = (int64_t)time(NULL);
    if (l->expires && now >= l->expires) {
        if (build) return -1;
        l->expires = 0;
    }
    if (l->expires - now > seconds / 2) return 0;
    if (!l->expires) {
        l->start = now;
        if (gv_cold_id_new(&l->id) != 0) return -1;
    }
    uint8_t buf[LEASE_BYTES];
    gv_put_u64(buf, LEASE_MAGIC);
    gv_put_u32(buf + 8, (uint32_t)build);
    gv_put_u32(buf + 12, 0);
    gv_put_u64(buf + 16, seq);
    gv_put_u64(buf + 24, (uint64_t)l->start);
    gv_put_u64(buf + 32, (uint64_t)(now + seconds));
    gv_put_u32(buf + 40, gv_cold_crc(buf, LEASE_BYTES - 4));
    char *key = gv_cold_key(ci->prefix, l->id, COLD_LEASE_SUFFIX);
    int rc = key && object_store_put(ci->store, key, buf, sizeof(buf)) == 0 ? 0 : -1;
    gv_free(key);
    if (rc != 0) return l->expires - now > seconds / LEASE_LAST_SHARE ? 0 : -1;
    l->seq = seq;
    l->expires = now + seconds;
    return 0;
}

void gv_cold_lease_end(GV_ColdIndex *ci, ColdLease *l) {
    char *key = l->expires ? gv_cold_key(ci->prefix, l->id, COLD_LEASE_SUFFIX) : NULL;
    if (key) (void)object_store_delete(ci->store, key);
    gv_free(key);
    l->expires = 0;
}

int gv_cold_lease_read(GV_ColdIndex *ci) {
    if (ci->lease_sec == 0) return 0;
    pthread_mutex_lock(&ci->lease_mu);
    int rc = gv_cold_lease_renew(ci, &ci->lease, oldest_snapshot(ci), ci->lease_sec, 0);
    pthread_mutex_unlock(&ci->lease_mu);
    return rc;
}

int gv_cold_lease_build(GV_ColdIndex *ci, ColdLease *l, uint64_t seq) {
    return gv_cold_lease_renew(ci, l, seq, LEASE_BUILD_SEC, 1);
}

/** One listed object that may be garbage. */
typedef struct {
    char *key;
    uint64_t lo;
    int64_t mtime;
} Listed;

/** What one collection knows. */
typedef struct {
    size_t skip;
    int64_t before;         /**< Objects that left the manifest later than this stay. */
    uint64_t oldest;        /**< Oldest manifest anyone reads. */
    int64_t build_start;    /**< When the longest running build began; INT64_MAX without one. */
    Listed *seen;
    size_t count;
    size_t cap;
    int failed;
} Garbage;

/** @brief Parse an object name; 1 for a data object, with the low half of its id in *@p lo, 2 for a lease, 0 for anything else. */
static int object_kind(const char *s, uint64_t *lo) {
    for (int i = 0; i < 32; i++) {
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return 0;
    }
    *lo = strtoull(s + 16, NULL, 16);
    if (strcmp(s + 32, COLD_LEASE_SUFFIX) == 0) return 2;
    if (strcmp(s + 32, ".log") == 0 || strcmp(s + 32, ".dead") == 0) return 1;
    return strlen(s + 32) >= 3 && s[32] == '.' && strchr("cvd", s[33]) && strspn(s + 34, "0123456789") == strlen(s + 34);
}

/** @brief GV_ObjectListFn that keeps every object of the index. */
static int gc_visit(void *arg, const char *key, uint64_t size, int64_t mtime) {
    Garbage *g = (Garbage *)arg;
    uint64_t lo;
    (void)size;
    if (strlen(key) < g->skip || !object_kind(key + g->skip, &lo)) return 0;
    if (g->count == g->cap) {
        size_t cap = g->cap ? g->cap * 2 : 64;
        Listed *n = (Listed *)gv_realloc(g->seen, cap * sizeof(*n));
        if (!n) return g->failed = 1;
        g->seen = n;
        g->cap = cap;
    }
    char *copy = gv_dup_cstr(key);
    if (!copy) return g->failed = 1;
    g->seen[g->count++] = (Listed){copy, lo, mtime};
    return 0;
}

/** @brief Take the leases among the listed objects into account, removing expired ones; 0 or -1 when one cannot be read. */
static int gc_leases(GV_ColdIndex *ci, Garbage *g) {
    int64_t now = (int64_t)time(NULL);
    for (size_t i = 0; i < g->count; i++) {
        uint64_t lo;
        if (object_kind(g->seen[i].key + g->skip, &lo) != 2) continue;
        void *data = NULL;
        size_t len = 0;
        char etag[GV_OBJECT_ETAG_MAX];
        int rc = object_store_get_tagged(ci->store, g->seen[i].key, &data, &len, etag);
        const uint8_t *p = (const uint8_t *)data;
        int ok = rc == 0 && len == LEASE_BYTES && gv_get_u64(p) == LEASE_MAGIC && gv_get_u32(p + 40) == gv_cold_crc(p, LEASE_BYTES - 4);
        uint64_t seq = ok ? gv_get_u64(p + 16) : 0;
        int64_t start = ok ? (int64_t)gv_get_u64(p + 24) : 0, expires = ok ? (int64_t)gv_get_u64(p + 32) : 0;
        int build = ok && gv_get_u32(p + 8);
        gv_free(data);
        if (rc == GV_OBJECT_NOT_FOUND) continue;
        if (!ok) return -1;
        if (expires + LEASE_CLOCK_SLACK < now) {
            (void)object_store_delete(ci->store, g->seen[i].key);
        } else {
            if (seq < g->oldest) g->oldest = seq;
            if (build && start < g->build_start) g->build_start = start;
        }
    }
    return 0;
}

static int cmp_retired(const void *a, const void *b) {
    uint64_t x = ((const ColdRetired *)a)->id.lo, y = ((const ColdRetired *)b)->id.lo;
    return (x > y) - (x < y);
}

/** @brief 1 when object @p o, which the manifest @p s does not reference, may go; @p retired is s->retired sorted. */
static int gc_may_delete(const Garbage *g, const ColdSnap *s, const ColdRetired *retired, const Listed *o) {
    ColdRetired want = {.id = {0, o->lo}};
    const ColdRetired *r = s->nretired ? (const ColdRetired *)bsearch(&want, retired, s->nretired, sizeof(want), cmp_retired) : NULL;
    if (r) return r->time <= g->before && r->seq <= g->oldest;
    if (o->mtime <= 0 || o->mtime > g->before || s->floor_time > g->before || s->floor_seq > g->oldest) return 0;
    return g->build_start == INT64_MAX || o->mtime < g->build_start - LEASE_CLOCK_SLACK;
}

/** @brief ColdMutate dropping the retired ids in @p arg, a sorted array whose first element is their count. */
static int mutate_forget(GV_ColdIndex *ci, const ColdSnap *base, ColdSnap **next, void *arg) {
    const uint64_t *gone = (const uint64_t *)arg;
    (void)ci;
    ColdSnap *s = gv_cold_snap_copy(base);
    if (!s) return GV_COLD_ERROR;
    s->forgets = 1;
    s->retired = (ColdRetired *)gv_alloc((base->nretired + 1) * sizeof(*s->retired));
    for (size_t i = 0; s->retired && i < base->nretired; i++) {
        if (!gv_cold_has_id(gone + 1, (size_t)gone[0], base->retired[i].id.lo)) s->retired[s->nretired++] = base->retired[i];
    }
    if (!s->retired) {
        gv_cold_snap_release(s);
        return GV_COLD_ERROR;
    }
    *next = s;
    return 0;
}

/** @brief Delete what @p g found and nobody needs, then forget the removed ids; the count or GV_COLD_*. */
static long gc_sweep(GV_ColdIndex *ci, const Garbage *g, const ColdSnap *s) {
    size_t live, nids = 0, kept = 0;
    uint64_t *ids = snap_ids(s, &live), *gone = (uint64_t *)gv_alloc((s->nretired + 1) * sizeof(*gone));
    uint64_t *keep = (uint64_t *)gv_alloc((g->count + 1) * sizeof(*keep));
    ColdRetired *retired = (ColdRetired *)gv_alloc((s->nretired + 1) * sizeof(*retired));
    long deleted = ids && gone && keep && retired ? 0 : GV_COLD_ERROR;
    if (deleted == 0 && s->nretired) {
        memcpy(retired, s->retired, s->nretired * sizeof(*retired));
        qsort(retired, s->nretired, sizeof(*retired), cmp_retired);
    }
    for (size_t i = 0; deleted >= 0 && i < g->count; i++) {
        const Listed *o = &g->seen[i];
        uint64_t lo;
        if (object_kind(o->key + g->skip, &lo) != 1 || gv_cold_has_id(ids, live, lo)) continue;
        if (gc_may_delete(g, s, retired, o) && object_store_delete(ci->store, o->key) == 0) deleted++;
        else keep[kept++] = lo;
    }
    if (deleted >= 0) {
        qsort(keep, kept, sizeof(*keep), gv_cold_cmp_u64);
        for (size_t i = 0; i < s->nretired; i++) {
            const ColdRetired *r = &retired[i];
            if (r->time <= g->before && r->seq <= g->oldest && !gv_cold_has_id(keep, kept, r->id.lo)) gone[++nids] = r->id.lo;
        }
        gone[0] = nids;
    }
    int attempted;
    if (deleted >= 0 && nids) (void)gv_cold_commit(ci, mutate_forget, gone, &attempted);
    gv_free(ids);
    gv_free(gone);
    gv_free(keep);
    gv_free(retired);
    return deleted;
}

/** Reads the leases and then the live set after the listing, so objects published or leased in between are spared. */
long cold_index_gc(GV_ColdIndex *ci, uint64_t min_age_sec) {
    if (!ci) return GV_COLD_ERROR;
    int64_t now = (int64_t)time(NULL);
    Garbage g = {.before = min_age_sec < (uint64_t)now ? now - (int64_t)min_age_sec : 0, .build_start = INT64_MAX};
    size_t n = strlen(ci->prefix) + 2;
    char *dir = (char *)gv_alloc(n);
    long rc = dir ? cold_index_refresh(ci) : GV_COLD_ERROR;
    g.oldest = oldest_snapshot(ci);
    if (rc == 0) {
        snprintf(dir, n, "%s/", ci->prefix);
        g.skip = n - 1;
        rc = object_store_list(ci->store, dir, gc_visit, &g) == 0 && !g.failed && gc_leases(ci, &g) == 0 ? 0 : GV_COLD_ERROR;
    }
    if (rc == 0) rc = cold_index_refresh(ci);
    if (rc == 0) {
        ColdSnap *s = gv_cold_snap_acquire(ci);
        rc = gc_sweep(ci, &g, s);
        gv_cold_snap_release(s);
    }
    for (size_t i = 0; i < g.count; i++) gv_free(g.seen[i].key);
    gv_free(g.seen);
    gv_free(dir);
    return rc;
}
