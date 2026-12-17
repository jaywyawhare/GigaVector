#include <float.h>
#include "core/memory.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "core/utils.h"

#include "index/exact_search.h"
#include "search/distance.h"
#include "storage/soa_storage.h"
#include "schema/vector.h"
#include "schema/metadata.h"

typedef struct {
    float  dist;
    size_t id;
    size_t rank;
} ExactHit;

/** @brief True if @p a sorts after @p b: by distance then id, or by id alone when @p by_id. */
static int exact_after(ExactHit a, ExactHit b, int by_id) {
    if (by_id) return a.id > b.id;
    return a.dist > b.dist || (a.dist == b.dist && a.id > b.id);
}

/** @brief Restore the max-heap property below @p i. */
static void exact_sift_down(ExactHit *h, size_t n, size_t i, int by_id) {
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && exact_after(h[l], h[m], by_id)) m = l;
        if (r < n && exact_after(h[r], h[m], by_id)) m = r;
        if (m == i) return;
        ExactHit t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

/** @brief Restore the max-heap property above @p i. */
static void exact_sift_up(ExactHit *h, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!exact_after(h[i], h[p], 0)) return;
        ExactHit t = h[i]; h[i] = h[p]; h[p] = t;
        i = p;
    }
}

/** @brief Sort a max-heap of @p n hits ascending in place. */
static void exact_heap_drain(ExactHit *h, size_t n, int by_id) {
    for (size_t end = n; end > 1; --end) {
        ExactHit t = h[0]; h[0] = h[end - 1]; h[end - 1] = t;
        exact_sift_down(h, end - 1, 0, by_id);
    }
}

int exact_knn_search_vectors(GV_Vector *const *vectors, size_t count,
                                const GV_Vector *query, size_t k,
                                GV_SearchResult *results, GV_DistanceType distance_type) {
    if (vectors == NULL && count > 0) {
        return -1;
    }
    if (query == NULL || results == NULL) {
        return -1;
    }
    if (query->dimension == 0 || query->data == NULL) {
        return -1;
    }
    if (count == 0 || k == 0) {
        return 0;
    }
    if (k > count) {
        k = count;
    }
    for (size_t i = 0; i < k; ++i) {
        results[i].vector = NULL;
        results[i].sparse_vector = NULL;
        results[i].is_sparse = 0;
        results[i].distance = FLT_MAX;
    }

    ExactHit *heap = (ExactHit *)gv_alloc(k * sizeof(ExactHit));
    if (heap == NULL) {
        return -1;
    }
    size_t filled = 0;
    for (size_t i = 0; i < count; ++i) {
        const GV_Vector *v = vectors[i];
        if (v == NULL || v->data == NULL || v->dimension != query->dimension) {
            continue;
        }
        float dist = distance(v, query, distance_type);
        if (isnan(dist)) {
            continue;
        }
        if (filled < k) {
            heap[filled] = (ExactHit){ dist, i, 0 };
            exact_sift_up(heap, filled++);
        } else if (dist < heap[0].dist) {
            heap[0] = (ExactHit){ dist, i, 0 };
            exact_sift_down(heap, k, 0, 0);
        }
    }
    exact_heap_drain(heap, filled, 0);
    for (size_t j = 0; j < filled; ++j) heap[j].rank = j;
    for (size_t j = filled / 2; j > 0; --j) exact_sift_down(heap, filled, j - 1, 1);
    exact_heap_drain(heap, filled, 1);

    size_t p = 0;
    for (size_t i = 0; i < count && p < filled; ++i) {
        if (heap[p].id != i) continue;
        const ExactHit hit = heap[p++];
        GV_Vector *copy = vector_create_from_data(vectors[i]->dimension, vectors[i]->data);
        if (copy == NULL) {
            continue;
        }
        copy->metadata = metadata_copy(vectors[i]->metadata);
        results[hit.rank].vector = copy;
        results[hit.rank].distance = hit.dist;
        results[hit.rank].id = i;
    }
    gv_free(heap);

    size_t out = 0;
    for (size_t j = 0; j < filled; ++j) {
        if (results[j].vector == NULL) continue;
        if (out != j) {
            results[out] = results[j];
            results[j].vector = NULL;
            results[j].distance = FLT_MAX;
        }
        ++out;
    }
    return (int)out;
}

/** @brief Point vec_ptrs[row] at a view of every live row reachable from @p root, without recursion. */
static int exact_collect_kdtree(const GV_KDNode *root, const GV_SoAStorage *storage,
                                GV_Vector *views, GV_Vector **vec_ptrs, size_t n) {
    size_t cap = 64, top = 0;
    const GV_KDNode **stack = (const GV_KDNode **)gv_alloc(cap * sizeof(*stack));
    if (stack == NULL) {
        return -1;
    }
    stack[top++] = root;
    while (top > 0) {
        const GV_KDNode *node = stack[--top];
        size_t vi = node->vector_index;
        if (vi < n && vec_ptrs[vi] == NULL && !soa_storage_is_deleted(storage, vi) &&
            soa_storage_get_vector_view(storage, vi, &views[vi]) == 0) {
            vec_ptrs[vi] = &views[vi];
        }
        if (top + 2 > cap) {
            const GV_KDNode **t = (const GV_KDNode **)gv_realloc(stack, cap * 2 * sizeof(*stack));
            if (t == NULL) {
                gv_free(stack);
                return -1;
            }
            stack = t;
            cap *= 2;
        }
        if (node->right) stack[top++] = node->right;
        if (node->left) stack[top++] = node->left;
    }
    gv_free(stack);
    return 0;
}

int exact_knn_search_kdtree(const GV_KDNode *root, const GV_SoAStorage *storage, size_t total_count,
                               const GV_Vector *query, size_t k,
                               GV_SearchResult *results, GV_DistanceType distance_type) {
    if (query == NULL || results == NULL || storage == NULL) {
        return -1;
    }
    if (query->dimension == 0 || query->data == NULL || query->dimension != storage->dimension) {
        return -1;
    }
    size_t n = total_count < storage->count ? total_count : storage->count;
    if (n == 0 || k == 0) {
        return 0;
    }

    GV_Vector **vec_ptrs = (GV_Vector **)gv_calloc(n, sizeof(GV_Vector *));
    GV_Vector *vec_views = (GV_Vector *)gv_calloc(n, sizeof(GV_Vector));
    if (!vec_ptrs || !vec_views) {
        gv_free(vec_ptrs);
        gv_free(vec_views);
        return -1;
    }
    if (root == NULL) {
        for (size_t i = 0; i < n; i++) {
            if (soa_storage_is_deleted(storage, i) ||
                soa_storage_get_vector_view(storage, i, &vec_views[i]) != 0) {
                continue;
            }
            vec_ptrs[i] = &vec_views[i];
        }
    } else if (exact_collect_kdtree(root, storage, vec_views, vec_ptrs, n) != 0) {
        gv_free(vec_views);
        gv_free(vec_ptrs);
        return -1;
    }

    int r = exact_knn_search_vectors(vec_ptrs, n, query, k, results, distance_type);
    gv_free(vec_views);
    gv_free(vec_ptrs);
    return r;
}
