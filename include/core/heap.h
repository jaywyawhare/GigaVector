#ifndef GV_HEAP_H
#define GV_HEAP_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "core/memory.h"
#include "core/utils.h"

/*
 * Macro-generated heaps for top-k selection. Item type must have a `dist` field.
 *
 * GV_HEAP_DEFINE (max-heap): root = largest dist. Use for distance metrics
 *   where lower is better - push evicts the worst (largest) candidate.
 *
 * GV_MIN_HEAP_DEFINE (min-heap): root = smallest dist. Use for similarity
 *   scores where higher is better - push evicts the worst (smallest) candidate.
 *
 * Both generate:
 *   static void prefix_sift_down(type *heap, size_t size, size_t i);
 *   static void prefix_push(type *heap, size_t *size, size_t cap, type item);
 */
#define GV_HEAP_DEFINE(prefix, type)                                           \
static void prefix##_sift_down(type *heap, size_t size, size_t i) {            \
    while (1) {                                                                \
        size_t l = 2 * i + 1, r = l + 1, largest = i;                         \
        if (l < size && heap[l].dist > heap[largest].dist) largest = l;        \
        if (r < size && heap[r].dist > heap[largest].dist) largest = r;        \
        if (largest == i) break;                                               \
        type tmp = heap[i]; heap[i] = heap[largest]; heap[largest] = tmp;      \
        i = largest;                                                           \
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
            if (heap[i].dist > heap[parent].dist) {                            \
                type tmp = heap[i]; heap[i] = heap[parent];                    \
                heap[parent] = tmp; i = parent;                                \
            } else break;                                                      \
        }                                                                      \
    } else if (item.dist < heap[0].dist) {                                     \
        heap[0] = item;                                                        \
        prefix##_sift_down(heap, *size, 0);                                    \
    }                                                                          \
}

/* Min-heap: root = smallest dist. Evicts smallest when full, keeping top-k largest. */
#define GV_MIN_HEAP_DEFINE(prefix, type)                                       \
static void prefix##_sift_down(type *heap, size_t size, size_t i) {            \
    while (1) {                                                                \
        size_t l = 2 * i + 1, r = l + 1, smallest = i;                        \
        if (l < size && heap[l].dist < heap[smallest].dist) smallest = l;      \
        if (r < size && heap[r].dist < heap[smallest].dist) smallest = r;      \
        if (smallest == i) break;                                              \
        type tmp = heap[i]; heap[i] = heap[smallest]; heap[smallest] = tmp;    \
        i = smallest;                                                          \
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
            if (heap[i].dist < heap[parent].dist) {                            \
                type tmp = heap[i]; heap[i] = heap[parent];                    \
                heap[parent] = tmp; i = parent;                                \
            } else break;                                                      \
        }                                                                      \
    } else if (item.dist > heap[0].dist) {                                     \
        heap[0] = item;                                                        \
        prefix##_sift_down(heap, *size, 0);                                    \
    }                                                                          \
}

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

#endif /* GV_HEAP_H */
