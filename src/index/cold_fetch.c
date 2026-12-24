/**
 * @file cold_fetch.c
 * @brief Verified batched reads through the disk cache, and the lazily loaded parts of a snapshot.
 */

#include "cold_state.h"

#include <math.h>
#include <string.h>

#include "core/io_batch.h"

/** @brief 1 when @p f's bytes match their checksum. */
static int fetch_verified(const ColdFetch *f) {
    if (f->check == CHECK_NONE) return 1;
    if (f->check == CHECK_GIVEN) return gv_cold_crc(f->buf, f->len) == f->crc;
    if (f->check == CHECK_POSTINGS) {
        for (uint32_t i = 0; i < f->nblocks; i++) {
            const ColdPostBlock *b = &f->blocks[i];
            if (gv_cold_crc(f->buf + (b->off - f->blocks[0].off), b->len) != b->crc) return 0;
        }
        return 1;
    }
    return f->len >= 4 && gv_cold_crc(f->buf, f->len - 4) == gv_get_u32(f->buf + f->len - 4);
}

/** @brief Satisfy what the disk cache can; anything missing or damaged stays pending. */
static void fetch_from_cache(GV_ColdIndex *ci, ColdFetch *f, size_t n, GV_ColdStats *st) {
    GV_IoRead *io = (GV_IoRead *)gv_alloc(n * sizeof(*io));
    size_t *who = (size_t *)gv_alloc(n * sizeof(*who));
    size_t m = 0;
    for (size_t i = 0; io && who && i < n; i++) {
        if (f[i].no_cache || f[i].done) continue;
        ColdCacheKey exact = fetch_key(&f[i], f[i].off), run = fetch_key(&f[i], f[i].run_off);
        ColdCacheHit h;
        uint64_t skip = 0;
        if (f[i].in_run && gv_cold_cache_find(ci->cache, &run, &h) &&
            (uint64_t)f[i].off - f[i].run_off + f[i].len <= h.len) {
            skip = f[i].off - f[i].run_off;
        } else if (!gv_cold_cache_find(ci->cache, &exact, &h) || h.len < f[i].len) {
            continue;
        }
        io[m] = (GV_IoRead){.fd = h.fd, .buf = f[i].buf, .len = f[i].len, .off = h.pos + skip};
        who[m++] = i;
    }
    if (m) (void)gv_io_read_batch(io, m);
    for (size_t j = 0; j < m; j++) {
        ColdFetch *q = &f[who[j]];
        if (io[j].res == (long long)q->len && fetch_verified(q)) {
            q->done = 1;
            st->bytes_cached += q->len;
            continue;
        }
        ColdCacheKey exact = fetch_key(q, q->off), run = fetch_key(q, q->run_off);
        gv_cold_cache_drop(ci->cache, &exact);
        if (q->in_run) gv_cold_cache_drop(ci->cache, &run);
    }
    gv_free(io);
    gv_free(who);
}

static int cmp_fetch(const void *a, const void *b) {
    const ColdFetch *x = *(ColdFetch *const *)a, *y = *(ColdFetch *const *)b;
    if (x->id.hi != y->id.hi) return x->id.hi < y->id.hi ? -1 : 1;
    if (x->id.lo != y->id.lo) return x->id.lo < y->id.lo ? -1 : 1;
    if (x->part != y->part) return x->part < y->part ? -1 : 1;
    return (x->off > y->off) - (x->off < y->off);
}

/** Adjacent fetches read together. */
typedef struct {
    size_t first;
    size_t count;
    uint64_t off;
    uint64_t len;
    char *key;
    uint8_t *buf;
    size_t range;
    size_t ranges;
} ColdSpan;

double gv_cold_batch_cost(double gets, double bytes) {
    return ceil(gets / COLD_CONNECTIONS) + bytes / (double)COLD_TRIP_BYTES;
}

/** @brief 1 when sorted fetch @p f can join a read of [@p off, @p end) that starts with @p head. */
static int fetch_joins(const ColdFetch *head, uint64_t off, uint64_t end, const ColdFetch *f, size_t gap) {
    uint64_t upto = (uint64_t)f->off + f->len;
    return id_eq(head->id, f->id) && head->part == f->part && f->off <= end + gap &&
           (upto > end ? upto : end) - off <= COLD_GET_BYTES;
}

/** @brief Largest hole worth reading over so that the sorted fetches of @p q take the least time, within COLD_HOLE_BYTES more for each of up to four segments, or a quarter. */
static size_t fetch_gap(ColdFetch *const *q, size_t n) {
    static const size_t gaps[] = {(size_t)4 << 10, (size_t)8 << 10, (size_t)16 << 10, (size_t)32 << 10, (size_t)64 << 10,
                                  (size_t)128 << 10, (size_t)256 << 10};
    size_t best = gaps[0], room = SIZE_MAX;
    double least = INFINITY;
    size_t segs = 1;
    for (size_t i = 1; i < n; i++) segs += !id_eq(q[i]->id, q[i - 1]->id);
    for (size_t g = 0; g < sizeof(gaps) / sizeof(*gaps); g++) {
        const ColdFetch *head = NULL;
        uint64_t off = 0, end = 0, bytes = 0, gets = 0;
        for (size_t i = 0; i <= n; i++) {
            if (i < n && head && fetch_joins(head, off, end, q[i], gaps[g])) {
                if ((uint64_t)q[i]->off + q[i]->len > end) end = (uint64_t)q[i]->off + q[i]->len;
                continue;
            }
            bytes += end - off;
            gets += (end - off + COLD_GET_BYTES - 1) / COLD_GET_BYTES;
            if (i == n) break;
            head = q[i];
            off = head->off;
            end = off + head->len;
        }
        double cost = gv_cold_batch_cost((double)gets, (double)bytes);
        if (g == 0) {
            size_t holes = COLD_HOLE_BYTES * (segs < 4 ? segs : 4);
            room = (size_t)bytes + (holes > bytes / 4 ? holes : (size_t)bytes / 4);
        }
        if (cost >= least || bytes > room) continue;
        least = cost;
        best = gaps[g];
    }
    return best;
}

/** @brief One batch of store reads for the pending fetches in @p q; 0 or GV_COLD_ERROR when out of memory. */
static int fetch_from_store(GV_ColdIndex *ci, ColdFetch **q, size_t n, GV_ColdStats *st) {
    qsort(q, n, sizeof(*q), cmp_fetch);
    ColdSpan *spans = (ColdSpan *)gv_calloc(n, sizeof(*spans));
    if (!spans) return GV_COLD_ERROR;
    size_t ns = 0, nr = 0, gap = fetch_gap(q, n);
    for (size_t i = 0; i < n; i++) {
        ColdSpan *s = ns ? &spans[ns - 1] : NULL;
        const ColdFetch *head = s ? q[s->first] : NULL;
        uint64_t end = (uint64_t)q[i]->off + q[i]->len;
        if (s && fetch_joins(head, s->off, s->off + s->len, q[i], gap)) {
            s->count++;
            if (end - s->off > s->len) s->len = end - s->off;
        } else {
            spans[ns++] = (ColdSpan){.first = i, .count = 1, .off = q[i]->off, .len = q[i]->len};
        }
    }
    int rc = 0;
    for (size_t i = 0; i < ns; i++) {
        ColdSpan *s = &spans[i];
        const ColdFetch *head = q[s->first];
        s->ranges = (size_t)((s->len + COLD_GET_BYTES - 1) / COLD_GET_BYTES);
        s->range = nr;
        nr += s->ranges;
        s->key = head->suffix ? gv_cold_key(ci->prefix, head->id, head->suffix)
                              : gv_cold_part_key(ci->prefix, head->id, head->part);
        s->buf = s->count == 1 ? head->buf : (uint8_t *)gv_alloc((size_t)s->len);
        if (!s->key || !s->buf) rc = GV_COLD_ERROR;
    }
    GV_ObjectRange *r = rc == 0 ? (GV_ObjectRange *)gv_calloc(nr, sizeof(*r)) : NULL;
    if (r) {
        for (size_t i = 0; i < ns; i++) {
            ColdSpan *s = &spans[i];
            for (size_t j = 0; j < s->ranges; j++) {
                uint64_t skip = (uint64_t)j * COLD_GET_BYTES, left = s->len - skip;
                r[s->range + j] = (GV_ObjectRange){.key = s->key, .off = s->off + skip, .buf = s->buf + skip,
                                                   .len = (size_t)(left < COLD_GET_BYTES ? left : COLD_GET_BYTES)};
            }
        }
        (void)object_store_get_ranges(ci->store, r, nr);
        st->round_trips++;
        st->waves += (uint32_t)((nr + COLD_CONNECTIONS - 1) / COLD_CONNECTIONS);
        st->gets += (uint32_t)nr;
        for (size_t i = 0; i < ns; i++) {
            ColdSpan *s = &spans[i];
            int status = 0;
            for (size_t j = s->range; j < s->range + s->ranges; j++) {
                st->bytes_fetched += r[j].got;
                if (r[j].status != 0) status = r[j].status;
                else if (r[j].got != r[j].len && status == 0) status = GV_OBJECT_ERROR;
            }
            for (size_t j = s->first; j < s->first + s->count; j++) {
                ColdFetch *f = q[j];
                f->status = status;
                if (status != 0) continue;
                if (s->count > 1) memcpy(f->buf, s->buf + (f->off - s->off), f->len);
                f->done = fetch_verified(f);
            }
        }
    } else {
        rc = GV_COLD_ERROR;
    }
    for (size_t i = 0; i < ns; i++) {
        gv_free(spans[i].key);
        if (spans[i].count > 1) gv_free(spans[i].buf);
    }
    gv_free(r);
    gv_free(spans);
    return rc;
}

/** A store read under way that other queries wait for instead of repeating it. */
struct ColdFlight {
    uint64_t key;
    ColdFetch what;
    size_t refs;
    int over;
    uint8_t *data;   /**< The verified bytes, or NULL when the read failed. */
};

/** @brief Hash of the bytes @p f names. */
static uint64_t flight_key(const ColdFetch *f) {
    return gv_mix64(gv_mix64(f->id.lo ^ gv_mix64((uint64_t)f->part << 32 | f->off)) ^ f->len);
}

/** @brief Join the read under way for the same bytes as @p f, or start one and set *@p lead; NULL to read alone. */
static ColdFlight *flight_join(GV_ColdIndex *ci, const ColdFetch *f, int *lead) {
    uint64_t key = flight_key(f);
    *lead = 0;
    pthread_mutex_lock(&ci->fetch_mu);
    size_t at = gv_id_map_get(&ci->flights, key);
    ColdFlight *w = at == GV_ID_MAP_NONE ? NULL : (ColdFlight *)(uintptr_t)at;
    if (w && (!id_eq(w->what.id, f->id) || w->what.part != f->part || w->what.off != f->off || w->what.len != f->len)) {
        w = NULL;
    } else if (w) {
        w->refs++;
    } else if ((w = (ColdFlight *)gv_calloc(1, sizeof(*w)))) {
        *w = (ColdFlight){.key = key, .what = *f, .refs = 1};
        *lead = gv_id_map_put(&ci->flights, key, (size_t)(uintptr_t)w) == 0;
        if (!*lead) {
            gv_free(w);
            w = NULL;
        }
    }
    pthread_mutex_unlock(&ci->fetch_mu);
    return w;
}

size_t gv_cold_flight_refs(const ColdFlight *w) { return w->refs; }

/** @brief Drop one reference to @p w. */
static void flight_leave(GV_ColdIndex *ci, ColdFlight *w) {
    pthread_mutex_lock(&ci->fetch_mu);
    int last = --w->refs == 0;
    pthread_mutex_unlock(&ci->fetch_mu);
    if (!last) return;
    gv_free(w->data);
    gv_free(w);
}

/** @brief End the read this caller started and hand its bytes to whoever waits. */
static void flight_land(GV_ColdIndex *ci, ColdFlight *w, const ColdFetch *f) {
    pthread_mutex_lock(&ci->fetch_mu);
    gv_id_map_remove(&ci->flights, w->key);
    int wanted = w->refs > 1;
    pthread_mutex_unlock(&ci->fetch_mu);
    uint8_t *copy = wanted && f->done ? (uint8_t *)gv_alloc(f->len ? f->len : 1) : NULL;
    if (copy) memcpy(copy, f->buf, f->len);
    if (wanted) {
        pthread_mutex_lock(&ci->fetch_mu);
        w->data = copy;
        w->over = 1;
        pthread_cond_broadcast(&ci->fetch_cv);
        pthread_mutex_unlock(&ci->fetch_mu);
    }
    flight_leave(ci, w);
}

/** @brief Wait for another query's read of the bytes of @p f and copy them if it succeeded. */
static void flight_wait(GV_ColdIndex *ci, ColdFlight *w, ColdFetch *f, GV_ColdStats *st) {
    pthread_mutex_lock(&ci->fetch_mu);
    while (!w->over) pthread_cond_wait(&ci->fetch_cv, &ci->fetch_mu);
    pthread_mutex_unlock(&ci->fetch_mu);
    if (w->data) {
        memcpy(f->buf, w->data, f->len);
        f->done = fetch_verified(f);
        if (f->done) st->bytes_shared += f->len;
    }
    flight_leave(ci, w);
}

/** @brief Read the @p n fetches of @p q from the store, twice if need be; 0 or GV_COLD_*. */
static int fetch_own(GV_ColdIndex *ci, ColdFetch **q, size_t n, GV_ColdStats *st) {
    int rc = 0;
    for (int attempt = 0; rc == 0 && n > 0 && attempt < 2; attempt++) {
        st->round_trip_limit += attempt > 0;
        rc = fetch_from_store(ci, q, n, st);
        size_t m = 0;
        for (size_t i = 0; rc == 0 && i < n; i++) {
            if (q[i]->done) continue;
            if (q[i]->status == GV_OBJECT_NOT_FOUND) rc = GV_COLD_NOT_FOUND;
            q[m++] = q[i];
        }
        n = m;
    }
    return rc == 0 && n > 0 ? GV_COLD_ERROR : rc;
}

/** @brief fetch_own() sharing reads with other queries; lands its own before waiting, so none wait in a circle. 0 or GV_COLD_*. */
static int fetch_shared(GV_ColdIndex *ci, ColdFetch **fresh, size_t n, ColdFetch **q, GV_ColdStats *st) {
    ColdFlight **w = (ColdFlight **)gv_calloc(n, sizeof(*w));
    uint8_t *lead = (uint8_t *)gv_calloc(n, 1);
    size_t own = 0, left = 0;
    uint32_t trips = st->round_trips;
    for (size_t i = 0; i < n; i++) {
        int first = 0;
        if (w && lead && !fresh[i]->no_cache) w[i] = flight_join(ci, fresh[i], &first);
        if (lead) lead[i] = (uint8_t)first;
        if (!w || !w[i] || first) q[own++] = fresh[i];
    }
    int rc = fetch_own(ci, q, own, st);
    for (size_t i = 0; w && i < n; i++) if (w[i] && lead[i]) flight_land(ci, w[i], fresh[i]);
    for (size_t i = 0; w && i < n; i++) {
        if (!w[i] || lead[i]) continue;
        flight_wait(ci, w[i], fresh[i], st);
        if (!fresh[i]->done) q[left++] = fresh[i];
    }
    if (own < n && st->round_trips == trips) st->round_trips++;
    if (rc == 0 && left) {
        st->round_trip_limit++;
        rc = fetch_own(ci, q, left, st);
    }
    gv_free(lead);
    gv_free(w);
    return rc;
}

int gv_cold_fetch_all(GV_ColdIndex *ci, ColdFetch *f, size_t n, GV_ColdStats *st) {
    if (n == 0) return 0;
    if (ci->cache) fetch_from_cache(ci, f, n, st);
    ColdFetch **q = (ColdFetch **)gv_alloc(2 * n * sizeof(*q));
    if (!q) return GV_COLD_ERROR;
    ColdFetch **fresh = q + n;
    size_t nfresh = 0;
    for (size_t i = 0; i < n; i++) if (!f[i].done) fresh[nfresh++] = &f[i];
    int rc = nfresh ? fetch_shared(ci, fresh, nfresh, q, st) : 0;
    for (size_t i = 0; rc == 0 && ci->cache && i < nfresh; i++) {
        if (fresh[i]->no_cache) continue;
        ColdCacheKey key = fetch_key(fresh[i], fresh[i]->off);
        gv_cold_cache_put(ci->cache, &key, fresh[i]->buf, fresh[i]->len);
    }
    gv_free(q);
    return rc;
}

/** @brief Wait for room for @p bytes of reads, in order of arrival; a request beyond the limit waits to be alone. */
static void memory_take(GV_ColdIndex *ci, uint64_t bytes) {
    pthread_mutex_lock(&ci->fetch_mu);
    uint64_t ticket = ci->memory_last++;
    while (ci->memory_next != ticket || (ci->memory_used && ci->memory_used + bytes > ci->memory_limit))
        pthread_cond_wait(&ci->memory_cv, &ci->fetch_mu);
    ci->memory_next++;
    ci->memory_used += bytes;
    if (ci->memory_used > ci->memory_peak) ci->memory_peak = ci->memory_used;
    pthread_cond_broadcast(&ci->memory_cv);
    pthread_mutex_unlock(&ci->fetch_mu);
}

/** @brief Give back what memory_take() granted. */
static void memory_give(GV_ColdIndex *ci, uint64_t bytes) {
    pthread_mutex_lock(&ci->fetch_mu);
    ci->memory_used -= bytes;
    pthread_cond_broadcast(&ci->memory_cv);
    pthread_mutex_unlock(&ci->fetch_mu);
}

void gv_cold_load_free(ColdLoad *l) {
    for (size_t i = 0; i < l->count; i++) if (l->item[i].kind != LOAD_RAW) gv_free(l->fetch[i].buf);
    gv_free(l->fetch);
    gv_free(l->item);
    if (l->held) memory_give(l->owner, l->held);
    memset(l, 0, sizeof(*l));
}

int gv_cold_load_add(ColdLoad *l, ColdFetch f, ColdLoadKind kind, void *owner, size_t group) {
    if (l->count == l->cap) {
        size_t cap = l->cap ? l->cap * 2 : 32;
        ColdFetch *nf = (ColdFetch *)gv_realloc(l->fetch, cap * sizeof(*nf));
        if (nf) l->fetch = nf;
        ColdLoadItem *ni = nf ? (ColdLoadItem *)gv_realloc(l->item, cap * sizeof(*ni)) : NULL;
        if (!ni) return -1;
        l->item = ni;
        l->cap = cap;
    }
    if (f.len > COLD_MAX_BLOCK) return -1;
    if (kind == LOAD_RAW && !f.buf) return -1;
    if (kind != LOAD_RAW) f.buf = NULL;
    l->fetch[l->count] = f;
    l->item[l->count++] = (ColdLoadItem){kind, owner, group};
    return 0;
}

/** @brief Queue a write object unless it is loaded; 0 or -1. */
static int load_blob(ColdLoad *l, const GV_ColdIndex *ci, ColdBlob *b, const char *suffix, int extra) {
    uint32_t len = (uint32_t)blob_size(b->rows, b->dels, ci->dim);
    if (!atomic_load(&b->data) &&
        gv_cold_load_add(l, (ColdFetch){.id = b->id, .suffix = suffix, .len = len, .check = CHECK_GIVEN, .crc = b->crc},
                         LOAD_BLOB, b, 0) != 0)
        return -1;
    if (!extra || !b->extra_len || atomic_load(&b->extra)) return 0;
    return gv_cold_load_add(l, (ColdFetch){.id = b->id, .suffix = suffix, .off = len, .len = b->extra_len, .check = CHECK_TRAILER},
                            LOAD_EXTRA, b, 0);
}

int gv_cold_load_group(ColdLoad *l, ColdSeg *s, size_t g) {
    if (atomic_load(&s->groups[g])) return 0;
    return gv_cold_load_add(l, block_fetch(s->id, s->root.groups[g], NULL), LOAD_GROUP, s, g);
}

int gv_cold_load_aux(ColdLoad *l, ColdSeg *s) {
    if (s->root.aux.len == 0 || atomic_load(&s->aux)) return 0;
    return gv_cold_load_add(l, block_fetch(s->id, s->root.aux, NULL), LOAD_AUX, s, 0);
}

/** @brief Hand one fetched block to its segment or write object; 0 or -1. */
static int load_publish(const GV_ColdIndex *ci, ColdFetch *f, const ColdLoadItem *it) {
    ColdBlob *b = (ColdBlob *)it->owner;
    ColdSeg *s = (ColdSeg *)it->owner;
    uint8_t *none = NULL;
    switch (it->kind) {
    case LOAD_BLOB:
        if (gv_get_u32(f->buf) != b->rows || gv_get_u32(f->buf + 4) != b->dels) return -1;
        if (atomic_compare_exchange_strong(&b->data, &none, f->buf)) f->buf = NULL;
        return 0;
    case LOAD_EXTRA:
        if (atomic_compare_exchange_strong(&b->extra, &none, f->buf)) f->buf = NULL;
        return 0;
    case LOAD_GROUP: {
        ColdGroup *g = gv_cold_group_decode(f->buf, f->len, ci->dim, ci->codec.bits, s->version), *no_group = NULL;
        if (!g) return -1;
        if (!atomic_compare_exchange_strong(&s->groups[it->group], &no_group, g)) gv_cold_group_free(g);
        return 0;
    }
    case LOAD_AUX: {
        ColdAux *a = gv_cold_aux_decode(f->buf, f->len, ci->dim, ci->codec.bits), *no_aux = NULL;
        f->buf = NULL;
        if (!a || a->rows != s->root.rows || a->nlists != s->root.nlist || a->ngroups != s->root.ngroups ||
            !atomic_compare_exchange_strong(&s->aux, &no_aux, a)) {
            gv_cold_aux_free(a);
            return no_aux ? 0 : -1;
        }
        return 0;
    }
    default:
        return 0;
    }
}

int gv_cold_load_run(GV_ColdIndex *ci, ColdLoad *l, GV_ColdStats *st) {
    if (l->count == 0) return 0;
    for (size_t i = 0; i < l->count; i++) l->held += 2 * (uint64_t)l->fetch[i].len + 1;
    l->owner = ci;
    memory_take(ci, l->held);
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < l->count; i++) {
        ColdFetch *f = &l->fetch[i];
        if (l->item[i].kind != LOAD_RAW && !(f->buf = (uint8_t *)gv_alloc(f->len ? f->len : 1))) rc = GV_COLD_ERROR;
    }
    if (rc == 0) rc = gv_cold_fetch_all(ci, l->fetch, l->count, st);
    for (size_t i = 0; rc == 0 && i < l->count; i++) {
        if (load_publish(ci, &l->fetch[i], &l->item[i]) != 0) rc = GV_COLD_ERROR;
    }
    return rc;
}

int gv_cold_load_writes(ColdLoad *l, const GV_ColdIndex *ci, const ColdSnap *s, int extra) {
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < s->nlogs; i++) rc = load_blob(l, ci, s->logs[i], ".log", extra);
    for (size_t i = 0; rc == 0 && i < s->nsegs; i++) if (s->segs[i].dead) rc = load_blob(l, ci, s->segs[i].dead, ".dead", 0);
    return rc;
}

const ColdAux *gv_cold_blob_aux(ColdBlob *b) {
    ColdAux *a = atomic_load(&b->aux), *none = NULL;
    const uint8_t *extra = atomic_load(&b->extra);
    if (a || !extra) return a;
    a = gv_cold_aux_from_log(extra, b->extra_len - 4, b->rows);
    if (!a || atomic_compare_exchange_strong(&b->aux, &none, a)) return a;
    gv_cold_aux_free(a);
    return none;
}

static int cmp_pending(const void *a, const void *b) {
    const ColdPending *x = (const ColdPending *)a, *y = (const ColdPending *)b;
    if (x->id != y->id) return x->id < y->id ? -1 : 1;
    if (x->log != y->log) return x->log < y->log ? -1 : 1;
    return (x->row > y->row) - (x->row < y->row);
}

const ColdPendingSet *gv_cold_pending(ColdSnap *s) {
    ColdPendingSet *p = atomic_load(&s->pending);
    if (p) return p;
    size_t n = 0;
    for (size_t i = 0; i < s->nlogs; i++) n += (size_t)s->logs[i]->rows + s->logs[i]->dels;
    p = (ColdPendingSet *)gv_alloc(sizeof(*p) + n * sizeof(ColdPending));
    if (!p) return NULL;
    n = 0;
    for (size_t i = 0; i < s->nlogs; i++) {
        const uint64_t *ids = blob_ids(atomic_load(&s->logs[i]->data));
        size_t m = (size_t)s->logs[i]->rows + s->logs[i]->dels;
        for (size_t j = 0; j < m; j++) p->items[n++] = (ColdPending){ids[j], (uint32_t)i, (uint32_t)j};
    }
    qsort(p->items, n, sizeof(ColdPending), cmp_pending);
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        if (i + 1 < n && p->items[i + 1].id == p->items[i].id) continue;
        p->items[w++] = p->items[i];
    }
    p->count = w;
    ColdPendingSet *none = NULL;
    if (!atomic_compare_exchange_strong(&s->pending, &none, p)) {
        gv_free(p);
        p = none;
    }
    return p;
}

const ColdPending *gv_cold_pending_find(const ColdPendingSet *p, uint64_t id) {
    size_t lo = 0, hi = p->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (p->items[mid].id < id) lo = mid + 1;
        else hi = mid;
    }
    return lo < p->count && p->items[lo].id == id ? &p->items[lo] : NULL;
}

int gv_cold_row_live(const ColdSegRef *r, const ColdPendingSet *p, uint64_t id) {
    if (r->dead && gv_cold_has_id(blob_ids(atomic_load(&r->dead->data)), r->dead->dels, id)) return 0;
    return p->count == 0 || !gv_cold_pending_find(p, id);
}
