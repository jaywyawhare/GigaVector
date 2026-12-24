#ifndef GV_HEAP_H
#define GV_HEAP_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "core/memory.h"
#include "core/utils.h"

/** Bounded heap of @p type items ordered by their dist field: parents compare @p OVER (> or <) their children. */
#define GV_HEAP_DEFINE_BY(prefix, type, OVER)                                  \
static void prefix##_sift_down(type *heap, size_t size, size_t i) {            \
    while (1) {                                                                \
        size_t l = 2 * i + 1, r = l + 1, top = i;                              \
        if (l < size && heap[l].dist OVER heap[top].dist) top = l;             \
        if (r < size && heap[r].dist OVER heap[top].dist) top = r;             \
        if (top == i) break;                                                   \
        type tmp = heap[i]; heap[i] = heap[top]; heap[top] = tmp;              \
        i = top;                                                               \
    }                                                                          \
}                                                                              \
                                                                               \
static void prefix##_push(type *heap, size_t *size, size_t cap, type item) {   \
    if (*size < cap) {                                                         \
        heap[*size] = item;                                                    \
        (*size)++;                                                             \
        size_t i = *size - 1;                                                  \
        while (i > 0) {                                                        \
            size_t parent = (i - 1) / 2;                                       \
            if (heap[i].dist OVER heap[parent].dist) {                         \
                type tmp = heap[i]; heap[i] = heap[parent];                    \
                heap[parent] = tmp; i = parent;                                \
            } else break;                                                      \
        }                                                                      \
    } else if (heap[0].dist OVER item.dist) {                                  \
        heap[0] = item;                                                        \
        prefix##_sift_down(heap, *size, 0);                                    \
    }                                                                          \
}

/** Keeps the smallest dists, the largest of them at the root. */
#define GV_HEAP_DEFINE(prefix, type) GV_HEAP_DEFINE_BY(prefix, type, >)

/** Keeps the largest dists, the smallest of them at the root. */
#define GV_MIN_HEAP_DEFINE(prefix, type) GV_HEAP_DEFINE_BY(prefix, type, <)

/** Swap two @p size byte elements in place. */
static inline void gv_topk_swap(unsigned char *a, unsigned char *b, size_t size) {
    while (size--) {
        unsigned char t = *a;
        *a++ = *b;
        *b++ = t;
    }
}

/** Reorder @p base so its first min(@p k, @p n) elements are the best under @p cmp in sorted order; returns that count. */
static inline size_t gv_topk_select(void *base, size_t n, size_t size, size_t k,
                                    int (*cmp)(const void *, const void *)) {
    unsigned char *a = (unsigned char *)base;
    if (k > n) k = n;
    if (k == 0) return 0;
    size_t lo = 0, hi = n - 1;
    while (k < n && lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cmp(a + mid * size, a + lo * size) < 0) gv_topk_swap(a + mid * size, a + lo * size, size);
        if (cmp(a + hi * size, a + lo * size) < 0) gv_topk_swap(a + hi * size, a + lo * size, size);
        if (cmp(a + hi * size, a + mid * size) < 0) gv_topk_swap(a + hi * size, a + mid * size, size);
        gv_topk_swap(a + mid * size, a + hi * size, size);
        size_t store = lo;
        for (size_t i = lo; i < hi; i++) {
            if (cmp(a + i * size, a + hi * size) < 0) {
                gv_topk_swap(a + i * size, a + store * size, size);
                store++;
            }
        }
        gv_topk_swap(a + store * size, a + hi * size, size);
        if (store == k - 1 || store == k) break;
        if (store < k) lo = store + 1;
        else hi = store - 1;
    }
    qsort(base, k, size, cmp);
    return k;
}

#endif
