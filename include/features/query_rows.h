#ifndef GV_FEATURES_QUERY_ROWS_H
#define GV_FEATURES_QUERY_ROWS_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"

typedef int (*GV_RowEqFn)(void *ctx, size_t a, size_t b);
typedef int (*GV_RowCmpFn)(void *ctx, size_t a, size_t b);

typedef struct {
    size_t   *slot;
    uint64_t *hash;
    size_t    mask;
    size_t    n;
} GV_InternSet;

/** Start value of the FNV-1a 64-bit hashes below. */
#define GV_HASH_SEED 14695981039346656037ULL

/** @brief FNV-1a 64-bit hash of @p len bytes. */
static inline uint64_t gv_hash_bytes(const void *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t h = GV_HASH_SEED;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/** @brief FNV-1a 64-bit hash of @p s folded into @p h, followed by a 0x1f separator. */
static inline uint64_t gv_hash_str_fold(uint64_t h, const char *s) {
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        h ^= *p;
        h *= 1099511628211ULL;
    }
    h ^= 0x1f;
    return h * 1099511628211ULL;
}

/** @brief FNV-1a 64-bit hash of an array of @p n strings (NULL hashes as ""). */
static inline uint64_t gv_hash_cells(char *const *cells, size_t n) {
    uint64_t h = GV_HASH_SEED;
    for (size_t i = 0; i < n; i++) h = gv_hash_str_fold(h, cells[i]);
    return h;
}

/** @brief True when two arrays of @p n strings are equal cell by cell (NULL equals ""). */
static inline int gv_cells_eq(char *const *a, char *const *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (strcmp(a[i] ? a[i] : "", b[i] ? b[i] : "") != 0) return 0;
    return 1;
}

/** @brief Release an intern set. */
static inline void gv_intern_free(GV_InternSet *s) {
    gv_free(s->slot);
    gv_free(s->hash);
    s->slot = NULL;
    s->hash = NULL;
    s->mask = 0;
    s->n = 0;
}

/** @brief Return the id of an equal earlier entry, or insert @p id and return it; SIZE_MAX on OOM. */
static inline size_t gv_intern(GV_InternSet *s, uint64_t h, size_t id,
                               GV_RowEqFn eq, void *ctx) {
    if (!s->slot || (s->n + 1) * 2 > s->mask + 1) {
        size_t cap = s->slot ? (s->mask + 1) * 2 : 64;
        size_t *ns = (size_t *)gv_calloc(cap, sizeof(size_t));
        uint64_t *nh = (uint64_t *)gv_alloc(cap * sizeof(uint64_t));
        if (!ns || !nh) { gv_free(ns); gv_free(nh); return SIZE_MAX; }
        for (size_t i = 0; s->slot && i <= s->mask; i++) {
            if (!s->slot[i]) continue;
            size_t p = (size_t)s->hash[i] & (cap - 1);
            while (ns[p]) p = (p + 1) & (cap - 1);
            ns[p] = s->slot[i];
            nh[p] = s->hash[i];
        }
        gv_free(s->slot);
        gv_free(s->hash);
        s->slot = ns;
        s->hash = nh;
        s->mask = cap - 1;
    }
    size_t p = (size_t)h & s->mask;
    while (s->slot[p]) {
        if (s->hash[p] == h && eq(ctx, s->slot[p] - 1, id)) return s->slot[p] - 1;
        p = (p + 1) & s->mask;
    }
    s->slot[p] = id + 1;
    s->hash[p] = h;
    s->n++;
    return id;
}

/** @brief Stable merge sort of @p n row indices under @p cmp; returns -1 on OOM (order unchanged). */
static inline int gv_idx_sort(size_t *idx, size_t n, GV_RowCmpFn cmp, void *ctx) {
    if (n < 2) return 0;
    size_t *tmp = (size_t *)gv_alloc(n * sizeof(size_t));
    if (!tmp) return -1;
    size_t *src = idx, *dst = tmp;
    for (size_t w = 1; w < n; w *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * w) {
            size_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
            size_t i = lo, j = mid, k = lo;
            while (i < mid && j < hi) dst[k++] = cmp(ctx, src[j], src[i]) < 0 ? src[j++] : src[i++];
            while (i < mid) dst[k++] = src[i++];
            while (j < hi) dst[k++] = src[j++];
        }
        size_t *t = src; src = dst; dst = t;
    }
    if (src != idx) memcpy(idx, src, n * sizeof(size_t));
    gv_free(tmp);
    return 0;
}

/** @brief Order of two row indices under @p cmp with the index as a stable tie-break. */
static inline int gv_idx_cmp_total(GV_RowCmpFn cmp, void *ctx, size_t a, size_t b) {
    int c = cmp(ctx, a, b);
    return c ? c : (a < b ? -1 : a > b);
}

/** @brief Restore the max-heap property below slot @p p of a @p k-element index heap. */
static inline void gv_idx_sift(size_t *heap, size_t k, size_t p, GV_RowCmpFn cmp, void *ctx) {
    for (;;) {
        size_t l = 2 * p + 1, m = p;
        if (l < k && gv_idx_cmp_total(cmp, ctx, heap[l], heap[m]) > 0) m = l;
        if (l + 1 < k && gv_idx_cmp_total(cmp, ctx, heap[l + 1], heap[m]) > 0) m = l + 1;
        if (m == p) return;
        size_t t = heap[p]; heap[p] = heap[m]; heap[m] = t;
        p = m;
    }
}

/** @brief Ascending order of two size_t values. */
static inline int gv_size_cmp(const void *a, const void *b) {
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return x < y ? -1 : x > y;
}

/** @brief Move the first @p k of @p n indices in stable sorted order to idx[0..k) via a k-heap; -1 on OOM. */
static inline int gv_idx_topk(size_t *idx, size_t n, size_t k, GV_RowCmpFn cmp, void *ctx) {
    if (k >= n) return gv_idx_sort(idx, n, cmp, ctx);
    if (k == 0) return 0;
    for (size_t r = k / 2; r-- > 0;) gv_idx_sift(idx, k, r, cmp, ctx);
    for (size_t i = k; i < n; i++) {
        if (gv_idx_cmp_total(cmp, ctx, idx[i], idx[0]) >= 0) continue;
        idx[0] = idx[i];
        gv_idx_sift(idx, k, 0, cmp, ctx);
    }
    qsort(idx, k, sizeof(size_t), gv_size_cmp);
    return gv_idx_sort(idx, k, cmp, ctx);
}

#endif
