#ifndef GIGAVECTOR_GV_MAXSCORE_H
#define GIGAVECTOR_GV_MAXSCORE_H

#include <stddef.h>
#include <stdint.h>

#include "core/id_bitmap.h"
#include "multimodal/post_list.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file maxscore.h
 * @brief Exact top-k over additive term scores, evaluated in windows of 4096 documents.
 *
 * In each window the terms whose bounds alone cannot reach the current k-th score are set aside. The others
 * are added up in a small array, documents that cannot catch up any more are dropped, and only then are the
 * terms set aside looked up, strongest first. Single-precision sums only select: every document within
 * rounding error of the k-th score is scored again by the owner's exact function, which also decides ties.
 */

#define GV_MS_WINDOW 4096u

typedef enum {
    GV_MS_TEXT,     /**< weight * tf / (tf + norm0 + norm1 * len[doc]); block bounds hold tf / (tf + norm) at a reference norm. */
    GV_MS_DOT,      /**< weight * value. */
    GV_MS_COSINE,   /**< weight * value * per_doc[doc]; per_window holds the largest per_doc of a window. */
    GV_MS_TF        /**< weight * v / (v + norm0 + norm1 * per_doc[doc]), v >= 0; per_window holds the smallest per_doc. */
} GV_MsKind;

typedef struct {
    const GV_PostList *pl;
    float weight;
} GV_MsTerm;

typedef struct {
    uint32_t doc;
    double score;
} GV_MsHit;

typedef struct {
    const GV_MsTerm *terms;
    size_t n;
    size_t k;
    GV_MsKind kind;
    int exhaustive;             /**< Score every matching document with exact(). */
    float norm0, norm1;
    float bound_scale;          /**< GV_MS_TEXT: factor that makes stored block bounds valid now. */
    const uint32_t *len;
    const float *per_doc;
    const float *per_window;
    const GV_IdBitmap *allow;   /**< Documents that may be returned, or NULL for all. */
    const uint64_t *ids;        /**< Public id per document for breaking ties, or NULL when they are the same. */
    double (*exact)(const void *ctx, uint32_t doc);
    const void *ctx;
} GV_MsQuery;

/**
 * Heap of the best k elements of @p type, worst first. BEFORE(ctx, a, b) tells whether *a ranks before *b.
 * PREFIX_sift() puts @p v at the root of @p n elements; PREFIX_offer() adds @p v when it is among the best @p k.
 */
#define GV_RANK_HEAP_DEFINE(prefix, type, before)                                          \
static inline void prefix##_sift(const void *ctx, type *h, size_t n, type v) {             \
    size_t i = 0;                                                                          \
    for (size_t c = 1; c < n; c = 2 * i + 1) {                                             \
        if (c + 1 < n && before(ctx, &h[c], &h[c + 1])) c++;                               \
        if (!before(ctx, &v, &h[c])) break;                                                \
        h[i] = h[c];                                                                       \
        i = c;                                                                             \
    }                                                                                      \
    h[i] = v;                                                                              \
}                                                                                          \
static inline void prefix##_offer(const void *ctx, type *h, size_t *n, size_t k, type v) { \
    if (*n >= k) {                                                                         \
        if (before(ctx, &v, &h[0])) prefix##_sift(ctx, h, *n, v);                          \
        return;                                                                            \
    }                                                                                      \
    size_t i = (*n)++;                                                                     \
    for (; i > 0 && before(ctx, &h[(i - 1) / 2], &v); i = (i - 1) / 2) h[i] = h[(i - 1) / 2]; \
    h[i] = v;                                                                              \
}

/** @brief Best q->k documents matching any term, best first and ties by lower id, into @p out; count or -1. */
int gv_ms_search(const GV_MsQuery *q, GV_MsHit *out);

#ifdef __cplusplus
}
#endif

#endif
