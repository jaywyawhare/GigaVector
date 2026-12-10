#include <float.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include "core/utils.h"

#include "index/exact_search.h"
#include "search/distance.h"
#include "storage/soa_storage.h"
#include "schema/vector.h"
#include "schema/metadata.h"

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

    size_t filled = 0;
    for (size_t i = 0; i < count; ++i) {
        GV_Vector *v = vectors[i];
        if (v == NULL || v->data == NULL || v->dimension != query->dimension) {
            continue;
        }
        float dist = distance(v, query, distance_type);
        if (dist < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) {
            continue;
        }

        if (filled < k) {
            GV_Vector *copy = vector_create_from_data(v->dimension, v->data);
            if (copy != NULL && v->metadata != NULL) {
                GV_Metadata *src = v->metadata;
                GV_Metadata **dst = &copy->metadata;
                while (src != NULL) {
                    GV_Metadata *new_meta = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
                    if (new_meta == NULL) break;
                    new_meta->key = gv_dup_cstr(src->key);
                    if (new_meta->key == NULL) {
                        gv_free(new_meta);
                        break;
                    }
                    new_meta->value = gv_dup_cstr(src->value);
                    if (new_meta->value == NULL) {
                        gv_free(new_meta->key);
                        gv_free(new_meta);
                        break;
                    }
                    new_meta->next = NULL;
                    *dst = new_meta;
                    dst = &new_meta->next;
                    src = src->next;
                }
            }
            if (copy == NULL) {
                /* OOM: skip this candidate rather than store the borrowed storage
                 * vector `v`, which the caller would later vector_destroy() -
                 * freeing storage-owned data (heap corruption). */
                continue;
            }
            results[filled].vector = copy;
            results[filled].sparse_vector = NULL;
            results[filled].is_sparse = 0;
            results[filled].distance = dist;
            results[filled].id = i;
            ++filled;
            for (size_t j = filled; j > 0 && j > 1; --j) {
                if (results[j - 1].distance < results[j - 2].distance) {
                    GV_SearchResult tmp = results[j - 1];
                    results[j - 1] = results[j - 2];
                    results[j - 2] = tmp;
                } else {
                    break;
                }
            }
        } else if (dist < results[k - 1].distance) {
            GV_Vector *copy = vector_create_from_data(v->dimension, v->data);
            if (copy != NULL && v->metadata != NULL) {
                GV_Metadata *src = v->metadata;
                GV_Metadata **dst = &copy->metadata;
                while (src != NULL) {
                    GV_Metadata *new_meta = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
                    if (new_meta == NULL) break;
                    new_meta->key = gv_dup_cstr(src->key);
                    if (new_meta->key == NULL) {
                        gv_free(new_meta);
                        break;
                    }
                    new_meta->value = gv_dup_cstr(src->value);
                    if (new_meta->value == NULL) {
                        gv_free(new_meta->key);
                        gv_free(new_meta);
                        break;
                    }
                    new_meta->next = NULL;
                    *dst = new_meta;
                    dst = &new_meta->next;
                    src = src->next;
                }
            }
            if (copy == NULL) {
                /* OOM: skip rather than leak the displaced copy or store the
                 * borrowed storage vector `v` (which the caller would free). */
                continue;
            }
            /* Free the owned copy currently occupying the worst slot before
             * overwriting it, otherwise it leaks. */
            if (results[k - 1].vector) vector_destroy((GV_Vector *)results[k - 1].vector);
            results[k - 1].vector = copy;
            results[k - 1].sparse_vector = NULL;
            results[k - 1].is_sparse = 0;
            results[k - 1].distance = dist;
            results[k - 1].id = i;
            for (size_t j = k; j > 0 && j > 1; --j) {
                if (results[j - 1].distance < results[j - 2].distance) {
                    GV_SearchResult tmp = results[j - 1];
                    results[j - 1] = results[j - 2];
                    results[j - 2] = tmp;
                } else {
                    break;
                }
            }
        }
    }
    return (int)filled;
}

/** Point vec_ptrs[row] at a view of every live row reachable from node. */
static void exact_collect_kdtree(const GV_KDNode *node, const GV_SoAStorage *storage,
                                 GV_Vector *views, GV_Vector **vec_ptrs, size_t n) {
    if (node == NULL) {
        return;
    }
    size_t vi = node->vector_index;
    if (vi < n && !soa_storage_is_deleted(storage, vi) &&
        soa_storage_get_vector_view(storage, vi, &views[vi]) == 0) {
        vec_ptrs[vi] = &views[vi];
    }
    exact_collect_kdtree(node->left, storage, views, vec_ptrs, n);
    exact_collect_kdtree(node->right, storage, views, vec_ptrs, n);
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
    } else {
        exact_collect_kdtree(root, storage, vec_views, vec_ptrs, n);
    }

    int r = exact_knn_search_vectors(vec_ptrs, n, query, k, results, distance_type);
    gv_free(vec_views);
    gv_free(vec_ptrs);
    return r;
}
