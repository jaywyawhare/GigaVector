/**
 * @file maxscore.c
 * @brief Windowed MAXSCORE top-k (see maxscore.h).
 */

#include "multimodal/maxscore.h"
#include "core/config.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/simd_target.h"
#include "core/utils.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define MS_UNLOADED UINT32_MAX
#define MS_SURVIVORS 8192u
#define MS_PROBE_RATIO 8u
#define MS_FILTER_RATIO 4u

typedef struct {
    const GV_PostList *pl;
    float weight;
    uint32_t bi;        /**< First block that may hold a document of the current window. */
    uint32_t loaded;    /**< Block unpacked in docs and s, or MS_UNLOADED. */
    float bound;        /**< Upper bound of one contribution in the current window. */
    uint32_t docs[GV_POST_BLOCK];
    float s[GV_POST_BLOCK];
} MsCursor;

typedef struct {
    float dist;
} MsScore;

GV_MIN_HEAP_DEFINE(ms_heap, MsScore)

typedef struct {
    uint32_t doc;
    float f;
} MsSurvivor;

typedef struct {
    const GV_MsQuery *q;
    MsCursor *cur;
    MsCursor **order;       /**< Cursors with documents in the window, by ascending bound. */
    float *prefix;          /**< prefix[i]: sum of the bounds of order[0..i). */
    MsScore *heap;
    size_t heap_n;
    MsSurvivor *keep;
    size_t keep_n, keep_cap;
    GV_MsHit *hits;
    float cut;              /**< Documents that cannot reach this are out; -FLT_MAX until k are known. */
    float slack;
    int avx2;
    uint32_t cand_n;
    uint64_t allow[64];
    uint64_t hit[64];
    float acc[GV_MS_WINDOW];
    float one[GV_MS_WINDOW];
    float f[GV_MS_WINDOW];
    uint32_t doc[GV_MS_WINDOW];
    uint8_t matched[GV_MS_WINDOW];
} Ms;

/** @brief Contribution of a posting with value bits @p val in document @p doc. */
static float ms_one(const GV_MsQuery *q, float w, uint32_t doc, uint32_t val) {
    float v = q->kind == GV_MS_TEXT ? (float)val : gv_post_float(val);
    switch (q->kind) {
        case GV_MS_TEXT:   return w * v / (v + q->norm0 + q->norm1 * (float)q->len[doc]);
        case GV_MS_COSINE: return w * v * q->per_doc[doc];
        case GV_MS_TF:     return w * v / (v + q->norm0 + q->norm1 * q->per_doc[doc]);
        case GV_MS_DOT:
        default:           return w * v;
    }
}

/** @brief Unpack block @p b and score all of its postings. */
static inline __attribute__((always_inline)) void ms_load_body(const GV_MsQuery *q, const GV_PostBlock *b, float w,
                                                               uint32_t *__restrict docs, float *__restrict s) {
    uint32_t vals[GV_POST_BLOCK];
    float v[GV_POST_BLOCK], d[GV_POST_BLOCK];
    uint32_t n = b->count;
    gv_post_unpack(b, docs, vals);
    if (q->kind == GV_MS_TEXT) {
        const uint32_t *len = q->len;
        float n0 = q->norm0, n1 = q->norm1;
        uint32_t dl[GV_POST_BLOCK];
        for (uint32_t i = 0; i < n; i++) dl[i] = len[docs[i]];
        for (uint32_t i = 0; i < n; i++) {
            float tf = (float)vals[i];
            s[i] = w * tf / (tf + n0 + n1 * (float)dl[i]);
        }
        return;
    }
    memcpy(v, vals, n * sizeof(*v));
    if (q->kind == GV_MS_DOT) {
        for (uint32_t i = 0; i < n; i++) s[i] = w * v[i];
        return;
    }
    const float *per = q->per_doc;
    for (uint32_t i = 0; i < n; i++) d[i] = per[docs[i]];
    if (q->kind == GV_MS_COSINE) {
        for (uint32_t i = 0; i < n; i++) s[i] = w * v[i] * d[i];
    } else {
        float n0 = q->norm0, n1 = q->norm1;
        for (uint32_t i = 0; i < n; i++) s[i] = w * v[i] / (v[i] + n0 + n1 * d[i]);
    }
}

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static void ms_load_avx2(const GV_MsQuery *q, const GV_PostBlock *b, float w, uint32_t *docs, float *s) {
    ms_load_body(q, b, w, docs, s);
}
#endif

/** @brief Unpack and score block @p bi of @p c unless it already is. */
static void ms_load(const Ms *m, MsCursor *c, uint32_t bi) {
    if (c->loaded == bi) return;
    c->loaded = bi;
#if GV_HAVE_TARGET_AVX2
    if (m->avx2) {
        ms_load_avx2(m->q, &c->pl->blk[bi], c->weight, c->docs, c->s);
        return;
    }
#endif
    ms_load_body(m->q, &c->pl->blk[bi], c->weight, c->docs, c->s);
}

/** @brief First of @p n ascending documents that is >= @p doc. */
static inline uint32_t ms_lower(const uint32_t *docs, uint32_t n, uint32_t doc) {
    const uint32_t *p = docs;
    while (n > 1) {
        uint32_t half = n / 2;
        p += p[half - 1] < doc ? half : 0;
        n -= half;
    }
    return (uint32_t)(p - docs) + (*p < doc);
}

/** @brief Largest contribution of a posting in block @p b, for documents of window @p win. */
static inline float ms_block_bound(const GV_MsQuery *q, float w, const GV_PostBlock *b, uint32_t win) {
    float hi, a, z;
    switch (q->kind) {
        case GV_MS_TEXT:
            hi = b->hi * q->bound_scale;
            return w * (hi < 1.0f ? hi : 1.0f);
        case GV_MS_TF:
            return w > 0.0f && b->hi > 0.0f ? w * b->hi / (b->hi + q->norm0 + q->norm1 * q->per_window[win]) : 0.0f;
        default:
            a = w * b->hi;
            z = w * b->lo;
            hi = a > z ? a : z;
            if (q->kind == GV_MS_COSINE) hi *= q->per_window[win];
            return hi > 0.0f ? hi : 0.0f;
    }
}

/** @brief Largest absolute contribution @p t can make, for the rounding margin. */
static float ms_magnitude(const GV_MsQuery *q, const GV_MsTerm *t) {
    if (q->kind == GV_MS_TEXT || q->kind == GV_MS_TF) return fabsf(t->weight);
    float m = 0.0f;
    for (uint32_t i = 0; i < t->pl->n; i++) {
        float a = fabsf(t->pl->blk[i].hi), b = fabsf(t->pl->blk[i].lo);
        if (a > m) m = a;
        if (b > m) m = b;
    }
    return fabsf(t->weight) * (q->kind == GV_MS_COSINE ? 1.0f : m);
}

/** @brief Whether @p a ranks before @p b. */
static int ms_before(const void *ctx, const GV_MsHit *a, const GV_MsHit *b) {
    const GV_MsQuery *q = ctx;
    if (a->score != b->score) return a->score > b->score;
    return q->ids ? q->ids[a->doc] < q->ids[b->doc] : a->doc < b->doc;
}

GV_RANK_HEAP_DEFINE(ms_hits, GV_MsHit, ms_before)

/** @brief Turn the heap @p hits into a list, best first. */
static void ms_sort(const GV_MsQuery *q, GV_MsHit *hits, size_t n) {
    while (n-- > 1) {
        GV_MsHit last = hits[n], top = hits[0];
        ms_hits_sift(q, hits, n, last);
        hits[n] = top;
    }
}

/** @brief Score the survivors exactly and leave the best q->k of them in m->hits as a heap; returns their number. */
static size_t ms_settle(Ms *m) {
    size_t n = 0;
    for (size_t i = 0; i < m->keep_n; i++) {
        if (m->keep[i].f < m->cut) continue;
        ms_hits_offer(m->q, m->hits, &n, m->q->k, (GV_MsHit){m->keep[i].doc, m->q->exact(m->q->ctx, m->keep[i].doc)});
    }
    return n;
}

/** @brief Make room among the survivors: drop those out of reach, or keep only the exact best when most are tied. */
static void ms_compact(Ms *m) {
    size_t n = 0;
    for (size_t i = 0; i < m->keep_n; i++)
        if (m->keep[i].f >= m->cut) m->keep[n++] = m->keep[i];
    m->keep_n = n;
    if (n <= m->keep_cap - GV_MS_WINDOW) return;
    n = ms_settle(m);
    float low = m->cut;
    for (size_t i = 0; i < n; i++) m->keep[i] = (MsSurvivor){m->hits[i].doc, (float)m->hits[i].score + m->slack};
    m->cut = low;
    m->keep_n = n;
}

/** @brief Take the finished candidates of a window and raise the bar. */
static void ms_collect(Ms *m) {
    size_t k = m->q->k;
    if (m->keep_n + m->cand_n > m->keep_cap) ms_compact(m);
    for (uint32_t i = 0; i < m->cand_n; i++) {
        float f = m->f[i];
        if (f < m->cut) continue;
        m->keep[m->keep_n++] = (MsSurvivor){m->doc[i], f};
        if (m->heap_n < k || f > m->heap[0].dist) {
            ms_heap_push(m->heap, &m->heap_n, k, (MsScore){f});
            if (m->heap_n == k) m->cut = m->heap[0].dist - m->slack;
        }
    }
}

/** @brief Drop candidates that cannot reach the bar even with @p rest more. */
static void ms_prune(Ms *m, float rest, int matched) {
    float need = m->cut - rest;
    uint32_t n = 0;
    if (m->cut == -FLT_MAX) return;
    for (uint32_t i = 0; i < m->cand_n; i++) {
        float f = m->f[i];
        m->doc[n] = m->doc[i];
        m->f[n] = f;
        if (matched) m->matched[n] = m->matched[i];
        n += f >= need;
    }
    m->cand_n = n;
}

/** @brief Add the contributions of @p c to the candidates that contain it. */
static void ms_probe(Ms *m, MsCursor *c, int matched) {
    const GV_PostBlock *blk = c->pl->blk;
    uint32_t n = m->cand_n, bi = c->bi, nb = c->pl->n;
    for (uint32_t i = 0; i < n;) {
        bi = gv_post_block(c->pl, bi, m->doc[i]);
        if (bi == nb) return;
        const GV_PostBlock *b = &blk[bi];
        while (i < n && m->doc[i] < b->first) i++;
        uint32_t j = i, last = b->last;
        while (j < n && m->doc[j] <= last) j++;
        uint32_t run = j - i;
        if (run == 0) continue;
        if (c->loaded != bi && run * MS_PROBE_RATIO * 4 < b->count) {
            for (; i < j; i++) {
                int at = gv_post_in_block(b, m->doc[i]);
                if (at < 0) continue;
                m->f[i] += ms_one(m->q, c->weight, m->doc[i], gv_post_val(b, (size_t)at));
                m->matched[i] = 1;
            }
            continue;
        }
        ms_load(m, c, bi);
        if (matched || run * MS_PROBE_RATIO < b->count) {
            for (; i < j; i++) {
                uint32_t at = ms_lower(c->docs, b->count, m->doc[i]);
                int same = c->docs[at] == m->doc[i];
                m->f[i] += same ? c->s[at] : 0.0f;
                if (matched) m->matched[i] |= (uint8_t)same;
            }
            continue;
        }
        uint32_t base = m->doc[i] & ~(GV_MS_WINDOW - 1u);
        uint32_t lo = ms_lower(c->docs, b->count, base);
        uint32_t hi = last - base < GV_MS_WINDOW ? b->count : ms_lower(c->docs, b->count, base + GV_MS_WINDOW);
        for (uint32_t p = lo; p < hi; p++) m->one[c->docs[p] - base] = c->s[p];
        for (; i < j; i++) m->f[i] += m->one[m->doc[i] - base];
        for (uint32_t p = lo; p < hi; p++) m->one[c->docs[p] - base] = 0.0f;
    }
}

/** @brief Candidates of a window with one leading term @p c, skipping blocks out of reach. */
static void ms_single(Ms *m, MsCursor *c, uint32_t base, float rest) {
    const GV_PostBlock *blk = c->pl->blk;
    uint32_t n = 0, end = base + (GV_MS_WINDOW - 1u);
    float need = m->cut == -FLT_MAX ? -FLT_MAX : m->cut - rest;
    int filtered = m->q->allow != NULL;
    for (uint32_t bi = c->bi; bi < c->pl->n && blk[bi].first <= end; bi++) {
        if (ms_block_bound(m->q, c->weight, &blk[bi], base / GV_MS_WINDOW) < need) continue;
        ms_load(m, c, bi);
        uint32_t cnt = blk[bi].count;
        uint32_t lo = blk[bi].first >= base ? 0 : ms_lower(c->docs, cnt, base);
        uint32_t hi = blk[bi].last <= end ? cnt : ms_lower(c->docs, cnt, end + 1);
        for (uint32_t p = lo; p < hi; p++) {
            uint32_t l = c->docs[p] - base;
            m->doc[n] = c->docs[p];
            m->f[n] = c->s[p];
            n += (c->s[p] >= need) & (!filtered || (m->allow[l >> 6] >> (l & 63) & 1));
        }
    }
    m->cand_n = n;
}

/** @brief Candidates of a window with several leading terms @p lead[0..n), summed in m->acc. */
static void ms_gather(Ms *m, MsCursor **lead, size_t n, uint32_t base, float rest) {
    uint32_t end = base + (GV_MS_WINDOW - 1u), postings = 0, out = 0;
    float need = m->cut == -FLT_MAX ? -FLT_MAX : m->cut - rest;
    float *acc = m->acc;
    uint64_t *hit = m->hit;
    for (size_t t = 0; t < n; t++) {
        MsCursor *c = lead[t];
        const GV_PostBlock *blk = c->pl->blk;
        for (uint32_t bi = c->bi; bi < c->pl->n && blk[bi].first <= end; bi++) {
            ms_load(m, c, bi);
            uint32_t cnt = blk[bi].count;
            uint32_t lo = blk[bi].first >= base ? 0 : ms_lower(c->docs, cnt, base);
            uint32_t hi = blk[bi].last <= end ? cnt : ms_lower(c->docs, cnt, end + 1);
            for (uint32_t p = lo; p < hi; p++) {
                uint32_t l = c->docs[p] - base;
                acc[l] += c->s[p];
                hit[l >> 6] |= (uint64_t)1 << (l & 63);
            }
            postings += hi - lo;
        }
    }
    int wipe = postings > GV_MS_WINDOW / 8;
    for (uint32_t w = 0; w < 64; w++) {
        uint64_t bits = hit[w], ok = m->q->allow ? m->allow[w] : ~(uint64_t)0;
        hit[w] = 0;
        while (bits) {
            uint32_t b = (uint32_t)__builtin_ctzll(bits), l = w * 64 + b;
            m->doc[out] = base + l;
            m->f[out] = acc[l];
            out += (acc[l] >= need) & (ok >> b & 1);
            if (!wipe) acc[l] = 0.0f;
            bits &= bits - 1;
        }
    }
    if (wipe) memset(acc, 0, sizeof(m->acc));
    m->cand_n = out;
}

/** @brief Evaluate a window by looking every term up for the allowed documents. */
static void ms_lookup(Ms *m, size_t active, uint32_t base) {
    uint32_t n = 0;
    for (uint32_t w = 0; w < 64; w++) {
        for (uint64_t bits = m->allow[w]; bits; bits &= bits - 1) {
            m->doc[n] = base + w * 64 + (uint32_t)__builtin_ctzll(bits);
            m->f[n] = 0.0f;
            m->matched[n++] = 0;
        }
    }
    m->cand_n = n;
    for (size_t t = active; t-- > 0 && m->cand_n > 0;) {
        ms_prune(m, m->prefix[t + 1], 1);
        ms_probe(m, m->order[t], 1);
    }
    n = 0;
    for (uint32_t i = 0; i < m->cand_n; i++) {
        m->doc[n] = m->doc[i];
        m->f[n] = m->f[i];
        n += m->matched[i];
    }
    m->cand_n = n;
    ms_collect(m);
}

/** @brief Position the cursors on the window at @p base and order those present; *@p next gets the first later document. */
static size_t ms_enter(Ms *m, uint32_t base, uint32_t *postings, uint32_t *next) {
    uint32_t end = base + (GV_MS_WINDOW - 1u), win = base / GV_MS_WINDOW;
    size_t active = 0;
    *postings = 0;
    *next = UINT32_MAX;
    for (size_t t = 0; t < m->q->n; t++) {
        MsCursor *c = &m->cur[t];
        const GV_PostBlock *blk = c->pl->blk;
        uint32_t bi = c->bi = gv_post_block(c->pl, c->bi, base), nb = c->pl->n;
        if (bi == nb) continue;
        uint32_t first = blk[bi].first;
        if (c->loaded == bi && first < base) first = c->docs[ms_lower(c->docs, blk[bi].count, base)];
        if (first < base) first = base;
        if (first > end) {
            if (first < *next) *next = first;
            continue;
        }
        float bound = 0.0f;
        for (; bi < nb && blk[bi].first <= end; bi++) {
            float b = ms_block_bound(m->q, c->weight, &blk[bi], win);
            if (b > bound) bound = b;
            *postings += blk[bi].last - blk[bi].first < GV_MS_WINDOW ? blk[bi].count : 1u;
        }
        if (blk[bi - 1].last > end) {
            uint32_t later = c->loaded == bi - 1 ? c->docs[ms_lower(c->docs, blk[bi - 1].count, end + 1)] : end + 1;
            if (later < *next) *next = later;
        } else if (bi < nb && blk[bi].first < *next) *next = blk[bi].first;
        c->bound = bound;
        size_t at = active++;
        for (; at > 0 && m->order[at - 1]->bound > bound; at--) m->order[at] = m->order[at - 1];
        m->order[at] = c;
    }
    m->prefix[0] = 0.0f;
    for (size_t t = 0; t < active; t++) m->prefix[t + 1] = m->prefix[t] + m->order[t]->bound;
    return active;
}

/** @brief Evaluate every window. */
static void ms_run(Ms *m) {
    const GV_MsQuery *q = m->q;
    for (uint32_t base = 0;;) {
        uint32_t postings, next, allowed = GV_MS_WINDOW;
        if (q->allow) {
            uint64_t id = gv_id_bitmap_next(q->allow, base);
            if (id >= UINT32_MAX) return;
            base = (uint32_t)id & ~(GV_MS_WINDOW - 1u);
            allowed = gv_id_bitmap_window(q->allow, base, m->allow);
        }
        size_t active = ms_enter(m, base, &postings, &next), aside = 0;
        while (aside < active && m->prefix[aside + 1] < m->cut) aside++;
        if (aside < active && q->allow && (uint64_t)allowed * MS_FILTER_RATIO < postings) {
            ms_lookup(m, active, base);
        } else if (aside < active) {
            float rest = m->prefix[aside];
            if (active - aside == 1) ms_single(m, m->order[aside], base, rest);
            else ms_gather(m, m->order + aside, active - aside, base, rest);
            for (size_t t = aside; t-- > 0 && m->cand_n > 0;) {
                if (t + 1 < aside) ms_prune(m, m->prefix[t + 1], 0);
                ms_probe(m, m->order[t], 0);
            }
            ms_collect(m);
        }
        if (next == UINT32_MAX || base > UINT32_MAX - 2 * GV_MS_WINDOW) return;
        base = next & ~(GV_MS_WINDOW - 1u);
    }
}

/** @brief Score every document that contains a term, in document order. */
static size_t ms_exhaustive(Ms *m) {
    const GV_MsQuery *q = m->q;
    size_t n = 0;
    for (;;) {
        uint32_t base = UINT32_MAX;
        for (size_t t = 0; t < q->n; t++) {
            MsCursor *c = &m->cur[t];
            if (c->bi < c->pl->n && c->pl->blk[c->bi].first < base) base = c->pl->blk[c->bi].first;
        }
        if (base == UINT32_MAX) return n;
        for (size_t t = 0; t < q->n; t++) {
            MsCursor *c = &m->cur[t];
            for (; c->bi < c->pl->n && c->pl->blk[c->bi].first - base < GV_MS_WINDOW; c->bi++) {
                const GV_PostBlock *b = &c->pl->blk[c->bi];
                for (uint32_t i = 0; i < b->count; i++) {
                    uint32_t doc = gv_post_doc(b, i), bi, at;
                    int seen = q->allow && !gv_id_bitmap_contains(q->allow, doc);
                    for (size_t u = 0; u < t && !seen; u++) seen = gv_post_find(q->terms[u].pl, doc, &bi, &at);
                    if (!seen) ms_hits_offer(q, m->hits, &n, q->k, (GV_MsHit){doc, q->exact(q->ctx, doc)});
                }
            }
        }
    }
}

int gv_ms_search(const GV_MsQuery *q, GV_MsHit *out) {
    if (q->n == 0 || q->k == 0) return 0;
    size_t total = 0;
    for (size_t t = 0; t < q->n; t++) total += q->terms[t].pl->count;
    GV_MsQuery local = *q;
    if (local.k > total) local.k = total;
    if (local.k == 0) return 0;
    size_t cap = local.k + 2u * GV_MS_WINDOW + MS_SURVIVORS;
    Ms *m = gv_alloc(sizeof(*m));
    MsCursor *cur = gv_alloc(q->n * sizeof(*cur));
    MsCursor **order = gv_alloc(q->n * sizeof(*order));
    float *prefix = gv_alloc((q->n + 1) * sizeof(*prefix));
    MsScore *heap = gv_alloc(local.k * sizeof(*heap));
    MsSurvivor *keep = gv_alloc(cap * sizeof(*keep));
    int rc = -1;
    if (!m || !cur || !order || !prefix || !heap || !keep) goto out;
    memset(m, 0, offsetof(Ms, f));
    m->q = &local;
    m->cur = cur;
    m->order = order;
    m->prefix = prefix;
    m->heap = heap;
    m->keep = keep;
    m->keep_cap = cap;
    m->hits = out;
    m->cut = -FLT_MAX;
    m->avx2 = gv_cpu_has_avx2_fma();
    double sum = 0.0;
    for (size_t t = 0; t < q->n; t++) {
        cur[t].pl = q->terms[t].pl;
        cur[t].weight = q->terms[t].weight;
        cur[t].bi = 0;
        cur[t].loaded = MS_UNLOADED;
        sum += ms_magnitude(q, &q->terms[t]);
    }
    m->slack = (float)(sum * ((double)q->n + 8.0) * 2.4e-7);
    size_t n;
    if (q->exhaustive) {
        n = ms_exhaustive(m);
    } else {
        ms_run(m);
        n = ms_settle(m);
    }
    ms_sort(&local, out, n);
    rc = (int)n;
out:
    gv_free(keep);
    gv_free(heap);
    gv_free(prefix);
    gv_free(order);
    gv_free(cur);
    gv_free(m);
    return rc;
}
