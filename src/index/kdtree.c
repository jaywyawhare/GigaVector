#include <stdint.h>
#include "core/memory.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <float.h>
#include <math.h>

#include "index/kdtree.h"
#include "search/distance.h"
#include "schema/metadata.h"
#include "core/utils.h"
#include "schema/vector.h"
#include "storage/soa_storage.h"

static GV_KDNode *kdtree_create_node(size_t vector_index, size_t axis) {
    GV_KDNode *node = (GV_KDNode *)gv_alloc(sizeof(GV_KDNode));
    if (node == NULL) {
        return NULL;
    }

    node->vector_index = vector_index;
    node->axis = axis;
    node->left = NULL;
    node->right = NULL;
    return node;
}

typedef struct {
    const GV_KDNode *node;
    float bound;
    int check;
} GV_KDFrame;

typedef struct {
    GV_KDFrame *items;
    size_t n;
    size_t cap;
} GV_KDStack;

static int kd_push(GV_KDStack *st, const GV_KDNode *node, float bound, int check) {
    if (st->n == st->cap) {
        size_t nc = st->cap ? st->cap * 2 : 64;
        GV_KDFrame *g = st->items ? (GV_KDFrame *)gv_realloc(st->items, nc * sizeof(GV_KDFrame))
                                  : (GV_KDFrame *)gv_alloc(nc * sizeof(GV_KDFrame));
        if (g == NULL) {
            return -1;
        }
        st->items = g;
        st->cap = nc;
    }
    st->items[st->n++] = (GV_KDFrame){ node, bound, check };
    return 0;
}

int kdtree_insert(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index, size_t depth) {
    if (root == NULL || storage == NULL || vector_index >= storage->count) {
        return -1;
    }
    const float *point_data = soa_storage_get_data(storage, vector_index);
    if (point_data == NULL) {
        return -1;
    }

    GV_KDNode **slot = root;
    while (*slot != NULL) {
        GV_KDNode *current = *slot;
        const float *current_data = soa_storage_get_data(storage, current->vector_index);
        if (current_data == NULL) {
            return -1;
        }
        size_t axis = current->axis;
        slot = (point_data[axis] < current_data[axis]) ? &current->left : &current->right;
        depth++;
    }

    GV_KDNode *node = kdtree_create_node(vector_index, depth % storage->dimension);
    if (node == NULL) {
        return -1;
    }
    *slot = node;
    return 0;
}

/** @brief Write one present node's body (axis, vector, optional metadata). */
static int kdtree_save_node(const GV_KDNode *node, const GV_SoAStorage *storage, FILE *out, uint32_t version) {
    if (write_u8(out, 1) != 0 || node->vector_index >= storage->count) {
        return -1;
    }
    const float *data = soa_storage_get_data(storage, node->vector_index);
    if (data == NULL || storage->dimension > UINT32_MAX || node->axis > UINT32_MAX) {
        return -1;
    }
    if (write_u32(out, (uint32_t)node->axis) != 0 || write_floats(out, data, storage->dimension) != 0) {
        return -1;
    }
    if (version >= 2 && write_metadata(out, soa_storage_get_metadata(storage, node->vector_index)) != 0) {
        return -1;
    }
    return 0;
}

int kdtree_save_recursive(const GV_KDNode *node, const GV_SoAStorage *storage, FILE *out, uint32_t version) {
    if (out == NULL || storage == NULL) {
        return -1;
    }
    GV_KDStack st = { NULL, 0, 0 };
    int rc = kd_push(&st, node, 0.0f, 0);
    while (rc == 0 && st.n > 0) {
        const GV_KDNode *cur = st.items[--st.n].node;
        if (cur == NULL) {
            rc = write_u8(out, 0) != 0 ? -1 : 0;
            continue;
        }
        if (kdtree_save_node(cur, storage, out, version) != 0 ||
            kd_push(&st, cur->right, 0.0f, 0) != 0 || kd_push(&st, cur->left, 0.0f, 0) != 0) {
            rc = -1;
        }
    }
    gv_free(st.items);
    return rc;
}

/** Read one serialized node body (axis, vector, metadata) and append it to @p storage. */
static GV_KDNode *kdtree_load_node(GV_SoAStorage *storage, FILE *in, size_t dimension, uint32_t version) {
    uint32_t axis_u32 = 0;
    if (read_u32(in, &axis_u32) != 0 || axis_u32 >= dimension) {
        return NULL;
    }

    float *temp_data = (float *)gv_alloc(dimension * sizeof(float));
    if (temp_data == NULL) {
        return NULL;
    }
    if (read_floats(in, temp_data, dimension) != 0) {
        gv_free(temp_data);
        return NULL;
    }

    GV_Metadata *metadata = NULL;
    if (version >= 2) {
        GV_Vector temp_vec;
        temp_vec.dimension = dimension;
        temp_vec.data = NULL;
        temp_vec.metadata = NULL;
        if (read_metadata_into_vector(in, &temp_vec) != 0) {
            gv_free(temp_data);
            return NULL;
        }
        metadata = temp_vec.metadata;
    }

    size_t vector_index = soa_storage_add(storage, temp_data, metadata);
    gv_free(temp_data);
    if (vector_index == (size_t)-1) {
        metadata_free(metadata);
        return NULL;
    }
    return kdtree_create_node(vector_index, (size_t)axis_u32);
}

int kdtree_load_recursive(GV_KDNode **root, GV_SoAStorage *storage, FILE *in, size_t dimension, uint32_t version) {
    if (root == NULL || in == NULL || dimension == 0 || storage == NULL) {
        return -1;
    }
    if (storage->dimension != dimension || dimension > SIZE_MAX / sizeof(float)) {
        return -1;
    }

    *root = NULL;
    size_t cap = 64, top = 0;
    GV_KDNode ***stack = (GV_KDNode ***)gv_alloc(cap * sizeof(*stack));
    if (stack == NULL) {
        return -1;
    }
    stack[top++] = root;

    while (top > 0) {
        GV_KDNode **slot = stack[--top];
        uint8_t present = 0;
        if (read_u8(in, &present) != 0 || present > 1) {
            goto fail;
        }
        if (present == 0) {
            *slot = NULL;
            continue;
        }
        GV_KDNode *node = kdtree_load_node(storage, in, dimension, version);
        if (node == NULL) {
            goto fail;
        }
        *slot = node;
        if (top + 2 > cap) {
            GV_KDNode ***grown = (GV_KDNode ***)gv_realloc(stack, cap * 2 * sizeof(*stack));
            if (grown == NULL) {
                goto fail;
            }
            stack = grown;
            cap *= 2;
        }
        stack[top++] = &node->right;
        stack[top++] = &node->left;
    }
    gv_free(stack);
    return 0;

fail:
    gv_free(stack);
    kdtree_destroy_recursive(*root);
    *root = NULL;
    return -1;
}

void kdtree_destroy_recursive(GV_KDNode *node) {
    while (node != NULL) {
        if (node->left != NULL) {
            GV_KDNode *l = node->left;
            node->left = l->right;
            l->right = node;
            node = l;
        } else {
            GV_KDNode *next = node->right;
            gv_free(node);
            node = next;
        }
    }
}

typedef struct {
    GV_SearchResult *results;
    size_t count;
    size_t capacity;
    float worst_distance;
    GV_DistanceType distance_type;
    const char *filter_key;
    const char *filter_value;
} GV_KNNContext;

typedef struct {
    GV_SoAStorage *storage;
    GV_Vector *temp_views;
    size_t temp_views_capacity;
} GV_KNNStorageContext;

static GV_Vector *knn_get_vector_view(GV_KNNStorageContext *storage_ctx, size_t index) {
    if (storage_ctx == NULL || storage_ctx->storage == NULL) {
        return NULL;
    }
    if (index >= storage_ctx->temp_views_capacity) {
        size_t new_capacity = (storage_ctx->temp_views_capacity == 0) ? 16 : storage_ctx->temp_views_capacity * 2;
        while (new_capacity <= index) {
            new_capacity *= 2;
        }
        GV_Vector *new_views = (GV_Vector *)gv_realloc(storage_ctx->temp_views, new_capacity * sizeof(GV_Vector));
        if (new_views == NULL) {
            return NULL;
        }
        storage_ctx->temp_views = new_views;
        storage_ctx->temp_views_capacity = new_capacity;
    }
    if (soa_storage_get_vector_view(storage_ctx->storage, index, &storage_ctx->temp_views[index]) != 0) {
        return NULL;
    }
    return &storage_ctx->temp_views[index];
}

/* Build a caller-owned deep copy (data + metadata) of the vector at @p index by
 * fetching a FRESH view from storage. Unlike reading a stored `results[].vector`
 * pointer, this never depends on the transient temp_views array (which may have
 * been reallocated mid-search or freed before the caller reads the results).
 * Returns NULL on failure. */
static GV_Vector *kd_materialize_owned_copy(const GV_SoAStorage *storage, size_t index) {
    GV_Vector view;
    if (soa_storage_get_vector_view((GV_SoAStorage *)storage, index, &view) != 0) {
        return NULL;
    }
    GV_Vector *copy = vector_create_from_data(view.dimension, view.data);
    if (copy == NULL) return NULL;
    if (view.metadata != NULL) {
        GV_Metadata *src = view.metadata;
        GV_Metadata *dst_head = NULL, *dst_tail = NULL;
        while (src != NULL) {
            GV_Metadata *new_meta = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
            if (new_meta == NULL) {
                while (dst_head != NULL) {
                    GV_Metadata *next = dst_head->next;
                    gv_free(dst_head->key);
                    gv_free(dst_head->value);
                    gv_free(dst_head);
                    dst_head = next;
                }
                vector_destroy(copy);
                return NULL;
            }
            new_meta->key = src->key ? gv_dup_cstr(src->key) : NULL;
            new_meta->value = src->value ? gv_dup_cstr(src->value) : NULL;
            new_meta->next = NULL;
            if (dst_head == NULL) dst_head = dst_tail = new_meta;
            else { dst_tail->next = new_meta; dst_tail = new_meta; }
            src = src->next;
        }
        copy->metadata = dst_head;
    }
    return copy;
}

static void knn_insert_result(GV_KNNContext *ctx, GV_KNNStorageContext *storage_ctx, size_t vector_index, float distance) {
    if (ctx == NULL || storage_ctx == NULL) {
        return;
    }

    GV_Vector *vector = knn_get_vector_view(storage_ctx, vector_index);
    if (vector == NULL) {
        return;
    }

    if (ctx->count < ctx->capacity) {
        ctx->results[ctx->count].vector = vector;
        ctx->results[ctx->count].distance = distance;
        ctx->results[ctx->count].id = vector_index;
        ctx->count++;

        for (size_t i = ctx->count - 1; i > 0; --i) {
            if (ctx->results[i].distance < ctx->results[i - 1].distance) {
                GV_SearchResult temp = ctx->results[i];
                ctx->results[i] = ctx->results[i - 1];
                ctx->results[i - 1] = temp;
            } else {
                break;
            }
        }

        if (ctx->count == ctx->capacity) {
            ctx->worst_distance = ctx->results[ctx->count - 1].distance;
        }
    } else if (distance < ctx->worst_distance) {
        ctx->results[ctx->count - 1].vector = vector;
        ctx->results[ctx->count - 1].distance = distance;
        ctx->results[ctx->count - 1].id = vector_index;

        for (size_t i = ctx->count - 1; i > 0; --i) {
            if (ctx->results[i].distance < ctx->results[i - 1].distance) {
                GV_SearchResult temp = ctx->results[i];
                ctx->results[i] = ctx->results[i - 1];
                ctx->results[i - 1] = temp;
            } else {
                break;
            }
        }

        ctx->worst_distance = ctx->results[ctx->count - 1].distance;
    }
}

static int knn_check_metadata_filter(const GV_SoAStorage *storage, size_t vector_index, const char *key, const char *value) {
    if (key == NULL || value == NULL) {
        return 1;
    }
    if (storage == NULL) {
        return 0;
    }
    GV_Metadata *metadata = soa_storage_get_metadata(storage, vector_index);
    if (metadata == NULL) {
        return 0;
    }
    GV_Vector temp_vec;
    temp_vec.dimension = storage->dimension;
    temp_vec.data = NULL;
    temp_vec.metadata = metadata;
    const char *meta_value = vector_get_metadata(&temp_vec, key);
    if (meta_value == NULL) {
        return 0;
    }
    return (strcmp(meta_value, value) == 0) ? 1 : 0;
}

/** @brief Iterative k-NN walk over the tree. */
static int knn_search_iter(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query,
                           GV_KNNContext *ctx, GV_KNNStorageContext *storage_ctx) {
    GV_KDStack st = { NULL, 0, 0 };
    int rc = kd_push(&st, root, 0.0f, 0);
    while (rc == 0 && st.n > 0) {
        GV_KDFrame f = st.items[--st.n];
        const GV_KDNode *node = f.node;
        if (f.check && ctx->count >= ctx->capacity && ctx->distance_type == GV_DISTANCE_EUCLIDEAN &&
            f.bound >= ctx->worst_distance * ctx->worst_distance) {
            continue;
        }

        const float *node_data = soa_storage_get_data(storage, node->vector_index);
        if (node_data != NULL && soa_storage_is_deleted(storage, node->vector_index) != 1 &&
            knn_check_metadata_filter(storage, node->vector_index, ctx->filter_key, ctx->filter_value)) {
            GV_Vector node_vec;
            node_vec.dimension = storage->dimension;
            node_vec.data = (float *)node_data;
            node_vec.metadata = soa_storage_get_metadata(storage, node->vector_index);
            knn_insert_result(ctx, storage_ctx, node->vector_index, distance(&node_vec, query, ctx->distance_type));
        }

        if (node_data == NULL) {
            if ((node->right && kd_push(&st, node->right, 0.0f, 0) != 0) ||
                (node->left && kd_push(&st, node->left, 0.0f, 0) != 0)) {
                rc = -1;
            }
            continue;
        }
        float query_value = query->data[node->axis];
        float node_value = node_data[node->axis];
        float diff = query_value - node_value;
        const GV_KDNode *near = (query_value < node_value) ? node->left : node->right;
        const GV_KDNode *far = (query_value < node_value) ? node->right : node->left;
        if ((far && kd_push(&st, far, diff * diff, 1) != 0) ||
            (near && kd_push(&st, near, 0.0f, 0) != 0)) {
            rc = -1;
        }
    }
    gv_free(st.items);
    return rc;
}

int kdtree_knn_search(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type) {
    if (storage == NULL || query == NULL || results == NULL) {
        return -1;
    }

    if (query->dimension == 0 || query->data == NULL || query->dimension != storage->dimension ||
        (unsigned)distance_type > GV_DISTANCE_JACCARD) {
        return -1;
    }
    if (root == NULL || k == 0) {
        return 0;
    }

    GV_KNNContext ctx;
    ctx.results = results;
    ctx.count = 0;
    ctx.capacity = k;
    ctx.worst_distance = FLT_MAX;
    ctx.distance_type = distance_type;
    ctx.filter_key = NULL;
    ctx.filter_value = NULL;

    GV_KNNStorageContext storage_ctx;
    storage_ctx.storage = (GV_SoAStorage *)storage;
    storage_ctx.temp_views = NULL;
    storage_ctx.temp_views_capacity = 0;

    memset(results, 0, k * sizeof(GV_SearchResult));

    if (knn_search_iter(root, storage, query, &ctx, &storage_ctx) != 0) {
        gv_free(storage_ctx.temp_views);
        memset(results, 0, k * sizeof(GV_SearchResult));
        return -1;
    }

    /* Materialize owned deep copies from FRESH views (by id) so results stay
     * valid after temp_views is freed and are immune to the mid-search realloc
     * that relocated the transient view pointers. */
    for (size_t i = 0; i < ctx.count; ++i) {
        ctx.results[i].vector = ctx.results[i].is_sparse
            ? NULL
            : kd_materialize_owned_copy(storage, ctx.results[i].id);
    }

    gv_free(storage_ctx.temp_views);
    return (int)ctx.count;
}

int kdtree_knn_search_filtered(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, size_t k,
                                   GV_SearchResult *results, GV_DistanceType distance_type,
                                   const char *filter_key, const char *filter_value) {
    if (storage == NULL || query == NULL || results == NULL) {
        return -1;
    }

    if (query->dimension == 0 || query->data == NULL || query->dimension != storage->dimension ||
        (unsigned)distance_type > GV_DISTANCE_JACCARD) {
        return -1;
    }
    if (root == NULL || k == 0) {
        return 0;
    }

    GV_KNNContext ctx;
    ctx.results = results;
    ctx.count = 0;
    ctx.capacity = k;
    ctx.worst_distance = FLT_MAX;
    ctx.distance_type = distance_type;
    ctx.filter_key = filter_key;
    ctx.filter_value = filter_value;

    GV_KNNStorageContext storage_ctx;
    storage_ctx.storage = (GV_SoAStorage *)storage;
    storage_ctx.temp_views = NULL;
    storage_ctx.temp_views_capacity = 0;

    memset(results, 0, k * sizeof(GV_SearchResult));

    if (knn_search_iter(root, storage, query, &ctx, &storage_ctx) != 0) {
        gv_free(storage_ctx.temp_views);
        memset(results, 0, k * sizeof(GV_SearchResult));
        return -1;
    }

    /* Materialize owned deep copies from FRESH views (by id) so results stay
     * valid after temp_views is freed and are immune to the mid-search realloc
     * that relocated the transient view pointers. */
    for (size_t i = 0; i < ctx.count; ++i) {
        ctx.results[i].vector = ctx.results[i].is_sparse
            ? NULL
            : kd_materialize_owned_copy(storage, ctx.results[i].id);
    }

    gv_free(storage_ctx.temp_views);
    return (int)ctx.count;
}

typedef struct {
    GV_SearchResult *results;
    size_t count;
    size_t capacity;
    float radius;
    GV_DistanceType distance_type;
    const char *filter_key;
    const char *filter_value;
} GV_RangeContext;

static void range_insert_result(GV_RangeContext *ctx, GV_KNNStorageContext *storage_ctx, size_t vector_index, float distance) {
    if (ctx == NULL || storage_ctx == NULL || distance > ctx->radius) {
        return;
    }

    if (ctx->count >= ctx->capacity) {
        return;
    }

    GV_Vector *vector = knn_get_vector_view(storage_ctx, vector_index);
    if (vector == NULL) {
        return;
    }

    ctx->results[ctx->count].vector = vector;
    ctx->results[ctx->count].distance = distance;
    ctx->results[ctx->count].id = vector_index;
    ctx->count++;
}

/** @brief Iterative range walk, near side before far side. */
static int range_search_iter(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query,
                             GV_RangeContext *ctx, GV_KNNStorageContext *storage_ctx) {
    GV_KDStack st = { NULL, 0, 0 };
    int rc = kd_push(&st, root, 0.0f, 0);
    while (rc == 0 && st.n > 0) {
        const GV_KDNode *node = st.items[--st.n].node;
        const float *node_data = soa_storage_get_data(storage, node->vector_index);
        if (node_data == NULL) {
            if ((node->right && kd_push(&st, node->right, 0.0f, 0) != 0) ||
                (node->left && kd_push(&st, node->left, 0.0f, 0) != 0)) {
                rc = -1;
            }
            continue;
        }

        if (soa_storage_is_deleted(storage, node->vector_index) != 1 &&
            knn_check_metadata_filter(storage, node->vector_index, ctx->filter_key, ctx->filter_value)) {
            GV_Vector node_vec;
            node_vec.dimension = storage->dimension;
            node_vec.data = (float *)node_data;
            node_vec.metadata = soa_storage_get_metadata(storage, node->vector_index);
            float dist = distance(&node_vec, query, ctx->distance_type);
            if (dist <= ctx->radius) {
                range_insert_result(ctx, storage_ctx, node->vector_index, dist);
            }
        }

        float query_value = query->data[node->axis];
        float node_value = node_data[node->axis];
        float diff = query_value - node_value;
        const GV_KDNode *near = (query_value < node_value) ? node->left : node->right;
        const GV_KDNode *far = (query_value < node_value) ? node->right : node->left;
        int visit_far = ctx->distance_type != GV_DISTANCE_EUCLIDEAN || diff * diff <= ctx->radius * ctx->radius;
        if ((visit_far && far && kd_push(&st, far, 0.0f, 0) != 0) ||
            (near && kd_push(&st, near, 0.0f, 0) != 0)) {
            rc = -1;
        }
    }
    gv_free(st.items);
    return rc;
}

int kdtree_range_search(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, float radius,
                            GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type) {
    if (storage == NULL || query == NULL || results == NULL ||
        isnan(radius) || (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) {
        return -1;
    }

    if (query->dimension == 0 || query->data == NULL || query->dimension != storage->dimension ||
        (unsigned)distance_type > GV_DISTANCE_JACCARD) {
        return -1;
    }
    if (root == NULL || max_results == 0) {
        return 0;
    }

    GV_RangeContext ctx;
    ctx.results = results;
    ctx.count = 0;
    ctx.capacity = max_results;
    ctx.radius = radius;
    ctx.distance_type = distance_type;
    ctx.filter_key = NULL;
    ctx.filter_value = NULL;

    GV_KNNStorageContext storage_ctx;
    storage_ctx.storage = (GV_SoAStorage *)storage;
    storage_ctx.temp_views = NULL;
    storage_ctx.temp_views_capacity = 0;

    memset(results, 0, max_results * sizeof(GV_SearchResult));

    if (range_search_iter(root, storage, query, &ctx, &storage_ctx) != 0) {
        gv_free(storage_ctx.temp_views);
        memset(results, 0, max_results * sizeof(GV_SearchResult));
        return -1;
    }

    /* Replace the transient view pointers with owned deep copies (fetched fresh
     * by id) so the caller does not read freed temp_views memory. */
    for (size_t i = 0; i < ctx.count; ++i) {
        ctx.results[i].vector = ctx.results[i].is_sparse
            ? NULL
            : kd_materialize_owned_copy(storage, ctx.results[i].id);
    }

    gv_free(storage_ctx.temp_views);
    return (int)ctx.count;
}

int kdtree_range_search_filtered(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, float radius,
                                     GV_SearchResult *results, size_t max_results,
                                     GV_DistanceType distance_type,
                                     const char *filter_key, const char *filter_value) {
    if (storage == NULL || query == NULL || results == NULL ||
        isnan(radius) || (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) {
        return -1;
    }

    if (query->dimension == 0 || query->data == NULL || query->dimension != storage->dimension ||
        (unsigned)distance_type > GV_DISTANCE_JACCARD) {
        return -1;
    }
    if (root == NULL || max_results == 0) {
        return 0;
    }

    GV_RangeContext ctx;
    ctx.results = results;
    ctx.count = 0;
    ctx.capacity = max_results;
    ctx.radius = radius;
    ctx.distance_type = distance_type;
    ctx.filter_key = filter_key;
    ctx.filter_value = filter_value;

    GV_KNNStorageContext storage_ctx;
    storage_ctx.storage = (GV_SoAStorage *)storage;
    storage_ctx.temp_views = NULL;
    storage_ctx.temp_views_capacity = 0;

    memset(results, 0, max_results * sizeof(GV_SearchResult));

    if (range_search_iter(root, storage, query, &ctx, &storage_ctx) != 0) {
        gv_free(storage_ctx.temp_views);
        memset(results, 0, max_results * sizeof(GV_SearchResult));
        return -1;
    }

    /* Replace the transient view pointers with owned deep copies (fetched fresh
     * by id) so the caller does not read freed temp_views memory. */
    for (size_t i = 0; i < ctx.count; ++i) {
        ctx.results[i].vector = ctx.results[i].is_sparse
            ? NULL
            : kd_materialize_owned_copy(storage, ctx.results[i].id);
    }

    gv_free(storage_ctx.temp_views);
    return (int)ctx.count;
}

/** @brief Node with the minimum @p target_axis coordinate under @p node; NULL on OOM. */
static GV_KDNode *kdtree_find_min(GV_KDNode *node, size_t target_axis, const GV_SoAStorage *storage) {
    GV_KDNode *best = NULL;
    float best_value = 0.0f;
    GV_KDStack st = { NULL, 0, 0 };
    if (node == NULL || kd_push(&st, node, 0.0f, 0) != 0) {
        return NULL;
    }
    while (st.n > 0) {
        GV_KDNode *cur = (GV_KDNode *)st.items[--st.n].node;
        int consider = 1;
        if (cur->axis == target_axis && cur->left != NULL) {
            consider = 0;
            if (kd_push(&st, cur->left, 0.0f, 0) != 0) break;
        } else if (cur->axis != target_axis) {
            if ((cur->right && kd_push(&st, cur->right, 0.0f, 0) != 0) ||
                (cur->left && kd_push(&st, cur->left, 0.0f, 0) != 0)) {
                break;
            }
        }
        if (consider) {
            const float *d = soa_storage_get_data(storage, cur->vector_index);
            if (d != NULL && (best == NULL || d[target_axis] < best_value)) {
                best = cur;
                best_value = d[target_axis];
            }
        }
    }
    int oom = st.n > 0;
    gv_free(st.items);
    return oom ? NULL : best;
}

/** @brief Remove @p vector_index from the subtree at @p slot. */
static void kdtree_delete_iter(GV_KDNode **slot, size_t vector_index, size_t depth,
                               const GV_SoAStorage *storage) {
    while (*slot != NULL) {
        GV_KDNode *node = *slot;
        size_t axis = depth % storage->dimension;

        if (node->vector_index != vector_index) {
            const float *node_data = soa_storage_get_data(storage, node->vector_index);
            const float *target_data = soa_storage_get_data(storage, vector_index);
            if (node_data == NULL || target_data == NULL) {
                return;
            }
            slot = (target_data[axis] < node_data[axis]) ? &node->left : &node->right;
            depth++;
            continue;
        }

        if (node->right == NULL && node->left == NULL) {
            gv_free(node);
            *slot = NULL;
            return;
        }
        GV_KDNode *min_node = kdtree_find_min(node->right ? node->right : node->left, axis, storage);
        if (min_node == NULL) {
            return;
        }
        if (node->right == NULL) {
            node->right = node->left;
            node->left = NULL;
        }
        node->vector_index = min_node->vector_index;
        vector_index = min_node->vector_index;
        slot = &node->right;
        depth++;
    }
}

int kdtree_delete(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index) {
    if (root == NULL || storage == NULL || vector_index >= storage->count) {
        return -1;
    }

    if (*root == NULL) {
        return -1;
    }

    if (soa_storage_is_deleted(storage, vector_index) == 1) {
        return -1;
    }

    kdtree_delete_iter(root, vector_index, 0, storage);
    if (soa_storage_mark_deleted(storage, vector_index) != 0) {
        return -1;
    }

    return 0;
}

int kdtree_update(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index, const float *new_data) {
    if (root == NULL || storage == NULL || new_data == NULL || vector_index >= storage->count) {
        return -1;
    }

    if (soa_storage_is_deleted(storage, vector_index) == 1) {
        return -1;
    }

    int delete_status = kdtree_delete(root, storage, vector_index);
    if (delete_status != 0) {
        return -1;
    }

    if (soa_storage_update_data(storage, vector_index, new_data) != 0) {
        return -1;
    }

    int insert_status = kdtree_insert(root, storage, vector_index, 0);
    if (insert_status != 0) {
        return -1;
    }

    return 0;
}
