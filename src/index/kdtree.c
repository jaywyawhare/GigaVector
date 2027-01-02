#include <stdint.h>
#include "core/memory.h"
#include "core/heap.h"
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

#define KDTREE_FORMAT_SOA 2u
#define KDTREE_SOA_MAGIC  0x4B445432u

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

/** @brief 1 when (@p a, @p ida) sorts before (@p b, @p idb): by value, NaN last, then by row, so equal values still split. */
static inline int kd_less(float a, size_t ida, float b, size_t idb) {
    if (a < b) return 1;
    if (b < a) return 0;
    int na = isnan(a) != 0, nb = isnan(b) != 0;
    return na != nb ? nb : ida < idb;
}

typedef struct {
    const GV_KDNode *node;
    float bound; /**< Least squared distance of the subtree; -1 to always visit it. */
} GV_KDFrame;

typedef struct {
    GV_KDFrame *items;
    size_t n;
    size_t cap;
} GV_KDStack;

/** @brief Push @p node unless it is NULL; -1 on OOM. */
static int kd_push(GV_KDStack *st, const GV_KDNode *node, float bound) {
    if (node == NULL) {
        return 0;
    }
    if (st->n == st->cap) {
        size_t nc = st->cap ? st->cap * 2 : 64;
        GV_KDFrame *g = (GV_KDFrame *)gv_realloc(st->items, nc * sizeof(GV_KDFrame));
        if (g == NULL) {
            return -1;
        }
        st->items = g;
        st->cap = nc;
    }
    st->items[st->n++] = (GV_KDFrame){ node, bound };
    return 0;
}

/** @brief Push both children so the query's side pops first; the left one, both unbounded, when @p row is NULL. */
static int kd_push_children(GV_KDStack *st, const GV_KDNode *node, const float *row, const float *query) {
    int left = 1;
    float bound = -1.0f;
    if (row != NULL) {
        float diff = query[node->axis] - row[node->axis];
        left = query[node->axis] < row[node->axis];
        bound = isnan(diff) ? -1.0f : diff * diff;
    }
    return kd_push(st, left ? node->right : node->left, bound) != 0 ||
           kd_push(st, left ? node->left : node->right, -1.0f) != 0 ? -1 : 0;
}

typedef struct {
    float v;
    size_t id;
} GV_KDKey;

/** @brief Partition @p k[0..n) around its @p mid-th key: smaller ones before it, larger ones after. */
static void kd_select(GV_KDKey *k, size_t n, size_t mid) {
    size_t lo = 0, hi = n - 1;
    while (lo < hi) {
        GV_KDKey pivot = k[lo + (hi - lo) / 2];
        size_t i = lo, j = hi;
        for (;;) {
            while (kd_less(k[i].v, k[i].id, pivot.v, pivot.id)) i++;
            while (kd_less(pivot.v, pivot.id, k[j].v, k[j].id)) j--;
            if (i >= j) break;
            GV_KDKey t = k[i];
            k[i++] = k[j];
            k[j--] = t;
        }
        if (mid <= j) hi = j;
        else lo = j + 1;
    }
}

typedef struct {
    size_t lo, hi, depth;
    GV_KDNode **slot;
} GV_KDBuildFrame;

/** @brief Build a balanced tree over @p ids (permuted in place) whose root sits at @p depth. */
static int kdtree_build_balanced(GV_KDNode **root, const GV_SoAStorage *storage, size_t *ids, size_t n, size_t depth) {
    *root = NULL;
    if (n == 0) return 0;
    GV_KDKey *keys = (GV_KDKey *)gv_alloc(n * sizeof(GV_KDKey));
    if (keys == NULL) return -1;
    GV_KDBuildFrame st[8 * sizeof(size_t) + 1]; /* halving keeps at most one pending sibling per level */
    size_t top = 0;
    st[top++] = (GV_KDBuildFrame){ 0, n, depth, root };
    int rc = 0;
    while (top > 0) {
        GV_KDBuildFrame f = st[--top];
        size_t m = f.hi - f.lo, mid = m / 2;
        size_t axis = f.depth % storage->dimension;
        for (size_t i = 0; i < m; i++) {
            keys[i].id = ids[f.lo + i];
            keys[i].v = soa_storage_row(storage, keys[i].id)[axis];
        }
        kd_select(keys, m, mid);
        for (size_t i = 0; i < m; i++) ids[f.lo + i] = keys[i].id;

        GV_KDNode *node = kdtree_create_node(keys[mid].id, axis);
        if (node == NULL) {
            rc = -1;
            break;
        }
        *f.slot = node;
        size_t p = f.lo + mid;
        if (p + 1 < f.hi) st[top++] = (GV_KDBuildFrame){ p + 1, f.hi, f.depth + 1, &node->right };
        if (p > f.lo) st[top++] = (GV_KDBuildFrame){ f.lo, p, f.depth + 1, &node->left };
    }
    gv_free(keys);
    if (rc != 0) {
        kdtree_destroy_recursive(*root);
        *root = NULL;
    }
    return rc;
}

/** @brief Depth a tree of @p n rows may reach before an insert rebuilds part of it: twice the depth of a balanced one. */
static size_t kd_depth_limit(size_t n) {
    size_t bits = 0;
    while (n > 0) {
        n >>= 1;
        bits++;
    }
    return 2 * bits + 2;
}

typedef struct {
    size_t *v;
    size_t n, cap;
} GV_KDIds;

/** @brief Append the rows of the subtree @p node to @p out; -1 on OOM. */
static int kd_collect(const GV_KDNode *node, GV_KDIds *out) {
    GV_KDStack st = { NULL, 0, 0 };
    int rc = kd_push(&st, node, -1.0f);
    while (rc == 0 && st.n > 0) {
        const GV_KDNode *cur = st.items[--st.n].node;
        if (out->n == out->cap) {
            size_t nc = out->cap ? out->cap * 2 : 64;
            size_t *grown = (size_t *)gv_realloc(out->v, nc * sizeof(size_t));
            if (grown == NULL) {
                rc = -1;
                break;
            }
            out->v = grown;
            out->cap = nc;
        }
        out->v[out->n++] = cur->vector_index;
        rc = kd_push_children(&st, cur, NULL, NULL);
    }
    gv_free(st.items);
    return rc;
}

/**
 * @brief Rebuild the lowest lopsided subtree above the new leaf @p leaf, which sits @p depth links below @p root.
 *
 * Going up from the leaf, the first node with more than 2/3 of its rows on one side is rebuilt. That costs its size
 * times its depth, and a share of that many inserts went into it since it was last even: O(log^2 n) per insert over time.
 * Without memory the tree stays as it is, which is valid.
 */
static void kd_rebalance(GV_KDNode **root, const GV_SoAStorage *storage, const GV_KDNode *leaf, size_t depth) {
    GV_KDNode ***path = (GV_KDNode ***)gv_alloc((depth + 1) * sizeof(*path));
    if (path == NULL) return;
    const float *row = soa_storage_row(storage, leaf->vector_index);
    GV_KDNode **slot = root;
    for (size_t i = 0; i < depth; i++) {
        GV_KDNode *cur = *slot;
        path[i] = slot;
        slot = kd_less(row[cur->axis], leaf->vector_index, soa_storage_row(storage, cur->vector_index)[cur->axis],
                       cur->vector_index) ? &cur->left : &cur->right;
    }
    path[depth] = slot;

    GV_KDIds ids = { NULL, 0, 0 };
    int rc = kd_collect(leaf, &ids);
    for (size_t at = depth; rc == 0 && at-- > 0;) {
        GV_KDNode *node = *path[at];
        size_t below = ids.n, mark;
        rc = kd_collect(path[at + 1] == &node->left ? node->right : node->left, &ids);
        mark = ids.n;
        GV_KDNode self = { .vector_index = node->vector_index };
        if (rc == 0) rc = kd_collect(&self, &ids);
        size_t other = mark - below, big = below > other ? below : other;
        if (rc != 0 || (at > 0 && big * 3 <= ids.n * 2)) continue;
        GV_KDNode *fresh = NULL;
        if (kdtree_build_balanced(&fresh, storage, ids.v, ids.n, at) == 0) {
            kdtree_destroy_recursive(node);
            *path[at] = fresh;
        }
        break;
    }
    gv_free(ids.v);
    gv_free(path);
}

/** @brief Link the detached @p node (row already in @p storage) into the tree, setting its axis. */
static int kdtree_link_node(GV_KDNode **root, const GV_SoAStorage *storage, GV_KDNode *node) {
    const float *point_data = soa_storage_get_data(storage, node->vector_index);
    if (point_data == NULL) {
        return -1;
    }
    GV_KDNode **slot = root;
    size_t depth = 0;
    while (*slot != NULL) {
        GV_KDNode *current = *slot;
        const float *current_data = soa_storage_get_data(storage, current->vector_index);
        if (current_data == NULL) {
            return -1;
        }
        size_t axis = current->axis;
        slot = kd_less(point_data[axis], node->vector_index, current_data[axis], current->vector_index)
                   ? &current->left : &current->right;
        depth++;
    }
    node->axis = depth % storage->dimension;
    node->left = NULL;
    node->right = NULL;
    *slot = node;
    if (depth > kd_depth_limit(storage->count)) kd_rebalance(root, storage, node, depth);
    return 0;
}

int kdtree_insert(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index, size_t depth) {
    (void)depth;
    if (root == NULL || storage == NULL || vector_index >= storage->count) {
        return -1;
    }
    GV_KDNode *node = kdtree_create_node(vector_index, 0);
    if (node == NULL) {
        return -1;
    }
    if (kdtree_link_node(root, storage, node) != 0) {
        gv_free(node);
        return -1;
    }
    return 0;
}

int kdtree_save_recursive(const GV_KDNode *node, const GV_SoAStorage *storage, FILE *out, uint32_t version) {
    (void)node;
    if (out == NULL || storage == NULL) {
        return -1;
    }
    if (write_u8(out, (uint8_t)KDTREE_FORMAT_SOA) != 0 || write_u32(out, KDTREE_SOA_MAGIC) != 0) {
        return -1;
    }
    return soa_storage_save(storage, out, version);
}

/** @brief Load the SoA payload and build a balanced tree over its live rows. */
static int kdtree_load_soa(GV_KDNode **root, GV_SoAStorage *storage, FILE *in, uint32_t version) {
    uint32_t magic = 0;
    if (read_u32(in, &magic) != 0 || magic != KDTREE_SOA_MAGIC) {
        return -1;
    }
    if (soa_storage_load(storage, in, version) != 0) {
        return -1;
    }
    size_t n = storage->count, live = 0;
    size_t *ids = (size_t *)gv_alloc((n ? n : 1) * sizeof(size_t));
    if (ids == NULL) {
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        if (soa_storage_is_deleted(storage, i) != 1) ids[live++] = i;
    }
    int rc = kdtree_build_balanced(root, storage, ids, live, 0);
    gv_free(ids);
    return rc;
}

/** @brief Read one legacy node body (axis, vector, metadata) and append it to @p storage. */
static GV_KDNode *kdtree_load_node(GV_SoAStorage *storage, FILE *in, size_t dimension, uint32_t version) {
    uint32_t axis_u32 = 0;
    if (read_u32(in, &axis_u32) != 0 || axis_u32 >= dimension) {
        return NULL;
    }

    float *temp_data = (float *)gv_alloc(dimension * sizeof(float));
    if (temp_data == NULL) {
        return NULL;
    }
    GV_Vector holder = { .dimension = dimension, .data = NULL, .metadata = NULL };
    if (read_floats(in, temp_data, dimension) != 0 ||
        (version >= 2 && read_metadata_into_vector(in, &holder) != 0)) {
        metadata_free(holder.metadata);
        gv_free(temp_data);
        return NULL;
    }

    size_t vector_index = soa_storage_add(storage, temp_data, holder.metadata);
    gv_free(temp_data);
    if (vector_index == (size_t)-1) {
        metadata_free(holder.metadata);
        return NULL;
    }
    GV_KDNode *node = kdtree_create_node(vector_index, (size_t)axis_u32);
    if (node == NULL) {
        soa_storage_mark_deleted(storage, vector_index);
    }
    return node;
}

/** @brief Legacy pre-order node format; @p first is the already-read presence flag of the root. */
static int kdtree_load_legacy(GV_KDNode **root, GV_SoAStorage *storage, FILE *in, size_t dimension,
                              uint32_t version, uint8_t first) {
    size_t cap = 64, top = 0;
    GV_KDNode ***stack = (GV_KDNode ***)gv_alloc(cap * sizeof(*stack));
    if (stack == NULL) {
        return -1;
    }
    stack[top++] = root;

    int have_flag = 1;
    while (top > 0) {
        GV_KDNode **slot = stack[--top];
        uint8_t present = first;
        if (!have_flag && (read_u8(in, &present) != 0 || present > 1)) {
            goto fail;
        }
        have_flag = 0;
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
    return -1;
}

int kdtree_load_recursive(GV_KDNode **root, GV_SoAStorage *storage, FILE *in, size_t dimension, uint32_t version) {
    if (root == NULL || in == NULL || dimension == 0 || storage == NULL) {
        return -1;
    }
    if (storage->dimension != dimension || dimension > SIZE_MAX / sizeof(float)) {
        return -1;
    }

    *root = NULL;
    uint8_t first = 0;
    if (read_u8(in, &first) != 0) {
        return -1;
    }
    int rc;
    if (first == KDTREE_FORMAT_SOA) {
        rc = kdtree_load_soa(root, storage, in, version);
    } else if (first <= 1) {
        rc = kdtree_load_legacy(root, storage, in, dimension, version, first);
    } else {
        rc = -1;
    }
    if (rc != 0) {
        kdtree_destroy_recursive(*root);
        *root = NULL;
    }
    return rc;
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
    float radius;
    GV_DistanceType distance_type;
    const char *filter_key;
    const char *filter_value;
} GV_KNNContext;

/** @brief Caller-owned copy (data + metadata) of row @p index, or NULL on failure. */
static GV_Vector *kd_materialize_owned_copy(const GV_SoAStorage *storage, size_t index) {
    const float *data = soa_storage_get_data(storage, index);
    if (data == NULL) return NULL;
    GV_Vector *copy = vector_create_from_data(storage->dimension, data);
    if (copy == NULL) return NULL;
    GV_Metadata *meta = soa_storage_get_metadata(storage, index);
    if (meta != NULL) {
        copy->metadata = metadata_copy(meta);
        if (copy->metadata == NULL) {
            vector_destroy(copy);
            return NULL;
        }
    }
    return copy;
}

static void knn_insert_result(GV_KNNContext *ctx, size_t vector_index, float distance) {
    size_t i;
    if (ctx->count < ctx->capacity) {
        i = ctx->count++;
    } else if (distance < ctx->worst_distance) {
        i = ctx->count - 1;
    } else {
        return;
    }
    ctx->results[i].vector = NULL;
    ctx->results[i].distance = distance;
    ctx->results[i].id = vector_index;
    for (; i > 0 && ctx->results[i].distance < ctx->results[i - 1].distance; --i) {
        GV_SearchResult temp = ctx->results[i];
        ctx->results[i] = ctx->results[i - 1];
        ctx->results[i - 1] = temp;
    }
    if (ctx->count == ctx->capacity) {
        ctx->worst_distance = ctx->results[ctx->count - 1].distance;
    }
}

/** @brief Distance from the query to row @p vi when it is live and passes the filter; NAN otherwise. */
static float kd_row_distance(const GV_SoAStorage *storage, size_t vi, const GV_Vector *query,
                             const GV_KNNContext *ctx, const float *node_data) {
    if (soa_storage_is_deleted(storage, vi) == 1 ||
        !metadata_match(soa_storage_get_metadata(storage, vi), ctx->filter_key, ctx->filter_value)) {
        return NAN;
    }
    return gv_distance_raw(node_data, query->data, storage->dimension, ctx->distance_type);
}

/** A row and its distance to the query. */
typedef struct {
    float dist;
    size_t id;
} GV_KDHit;

GV_HEAP_DEFINE(kd_hits, GV_KDHit)

static int kd_hit_cmp(const void *a, const void *b) {
    const GV_KDHit *x = (const GV_KDHit *)a, *y = (const GV_KDHit *)b;
    return x->dist != y->dist ? (x->dist > y->dist) - (x->dist < y->dist) : (x->id > y->id) - (x->id < y->id);
}

/** @brief Store the @p n hits as the results, nearest first and by row among equals. */
static void kd_store_hits(GV_KNNContext *ctx, GV_KDHit *hits, size_t n) {
    qsort(hits, n, sizeof(*hits), kd_hit_cmp);
    for (size_t i = 0; i < n; ++i) {
        ctx->results[i].vector = NULL;
        ctx->results[i].distance = hits[i].dist;
        ctx->results[i].id = hits[i].id;
    }
    ctx->count = n;
}

#define GV_KD_SCAN_SHARE 16
#define GV_KD_SCAN_ROWS 64

/** @brief Offer the @p m gathered rows to the heap @p hits. */
static void kd_scan_flush(const GV_Vector *query, const GV_KNNContext *ctx, const float *const *rows, const size_t *ids,
                          size_t m, GV_KDHit *hits, size_t *n, size_t cap) {
    float d[GV_KD_SCAN_ROWS];
    gv_distance_gather(query->data, rows, m, query->dimension, ctx->distance_type, d);
    for (size_t i = 0; i < m; ++i)
        if (!isnan(d[i])) kd_hits_push(hits, n, cap, (GV_KDHit){ d[i], ids[i] });
}

/** @brief k-NN by reading every live row in storage order. */
static int knn_search_scan(const GV_SoAStorage *storage, const GV_Vector *query, GV_KNNContext *ctx) {
    size_t cap = ctx->capacity < storage->count ? ctx->capacity : storage->count, n = 0, m = 0, run = 0;
    const float *rows[GV_KD_SCAN_ROWS];
    size_t ids[GV_KD_SCAN_ROWS];
    GV_KDHit *hits = (GV_KDHit *)gv_alloc((cap ? cap : 1) * sizeof(GV_KDHit));
    if (hits == NULL) return -1;
    for (size_t i = 0; i < storage->count; i += run) {
        const float *base = soa_storage_run(storage, i, &run);
        for (size_t r = 0; r < run; ++r) {
            if (soa_storage_is_deleted(storage, i + r) == 1) continue;
            if (ctx->filter_key && !metadata_match(soa_storage_get_metadata(storage, i + r), ctx->filter_key, ctx->filter_value))
                continue;
            rows[m] = base + r * storage->dimension;
            ids[m++] = i + r;
            if (m < GV_KD_SCAN_ROWS) continue;
            kd_scan_flush(query, ctx, rows, ids, m, hits, &n, cap);
            m = 0;
        }
    }
    if (m > 0) kd_scan_flush(query, ctx, rows, ids, m, hits, &n, cap);
    for (size_t i = 0; i < n; ++i)
        hits[i].dist = gv_distance_raw(soa_storage_row(storage, hits[i].id), query->data, storage->dimension,
                                       ctx->distance_type);
    kd_store_hits(ctx, hits, n);
    gv_free(hits);
    return 0;
}

/** @brief k-NN walk over the tree; reads the rows in order instead once the tree turns out not to rule many out. */
static int knn_search_iter(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query,
                           GV_KNNContext *ctx) {
    if (ctx->distance_type != GV_DISTANCE_EUCLIDEAN) return knn_search_scan(storage, query, ctx);
    GV_KDStack st = { NULL, 0, 0 };
    size_t left = storage->count / GV_KD_SCAN_SHARE + 1;
    int rc = kd_push(&st, root, -1.0f);
    while (rc == 0 && st.n > 0) {
        GV_KDFrame f = st.items[--st.n];
        const GV_KDNode *node = f.node;
        if (ctx->count >= ctx->capacity && f.bound >= ctx->worst_distance * ctx->worst_distance) continue;
        if (left-- == 0) {
            rc = knn_search_scan(storage, query, ctx);
            break;
        }

        const float *node_data = soa_storage_get_data(storage, node->vector_index);
        if (node_data != NULL) {
            float d = kd_row_distance(storage, node->vector_index, query, ctx, node_data);
            if (!isnan(d)) knn_insert_result(ctx, node->vector_index, d);
        }
        rc = kd_push_children(&st, node, node_data, query->data);
    }
    gv_free(st.items);
    return rc;
}

/** @brief Replace the result ids in ctx with owned copies; returns the count or -1. */
static int kd_finish(GV_KNNContext *ctx, const GV_SoAStorage *storage, size_t cap, int rc) {
    if (rc != 0) {
        memset(ctx->results, 0, cap * sizeof(GV_SearchResult));
        return -1;
    }
    for (size_t i = 0; i < ctx->count; ++i) {
        ctx->results[i].vector = kd_materialize_owned_copy(storage, ctx->results[i].id);
    }
    return (int)ctx->count;
}

/** @brief Validate a search's common arguments; 1 when the search should run. */
static int kd_args_ok(const GV_SoAStorage *storage, const GV_Vector *query, const void *results,
                      GV_DistanceType distance_type) {
    return storage != NULL && query != NULL && results != NULL && query->dimension != 0 &&
           query->data != NULL && query->dimension == storage->dimension &&
           (unsigned)distance_type <= GV_DISTANCE_JACCARD;
}

int kdtree_knn_search(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type) {
    return kdtree_knn_search_filtered(root, storage, query, k, results, distance_type, NULL, NULL);
}

int kdtree_knn_search_filtered(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, size_t k,
                                   GV_SearchResult *results, GV_DistanceType distance_type,
                                   const char *filter_key, const char *filter_value) {
    if (!kd_args_ok(storage, query, results, distance_type)) {
        return -1;
    }
    if (root == NULL || k == 0) {
        return 0;
    }

    GV_KNNContext ctx = { results, 0, k, FLT_MAX, 0.0f, distance_type, filter_key, filter_value };
    memset(results, 0, k * sizeof(GV_SearchResult));
    return kd_finish(&ctx, storage, k, knn_search_iter(root, storage, query, &ctx));
}

/** @brief Iterative range walk, near side before far side, keeping the nearest rows. */
static int range_search_iter(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query,
                             GV_KNNContext *ctx) {
    GV_KDStack st = { NULL, 0, 0 };
    size_t cap = ctx->capacity < storage->count ? ctx->capacity : storage->count;
    GV_KDHit *hits = (GV_KDHit *)gv_alloc((cap ? cap : 1) * sizeof(GV_KDHit));
    int rc = hits ? kd_push(&st, root, -1.0f) : -1;
    while (rc == 0 && st.n > 0) {
        GV_KDFrame f = st.items[--st.n];
        const GV_KDNode *node = f.node;
        if (ctx->distance_type == GV_DISTANCE_EUCLIDEAN && !(f.bound <= ctx->radius * ctx->radius)) continue;

        const float *node_data = soa_storage_get_data(storage, node->vector_index);
        if (node_data != NULL) {
            float dist = kd_row_distance(storage, node->vector_index, query, ctx, node_data);
            if (dist <= ctx->radius) kd_hits_push(hits, &ctx->count, cap, (GV_KDHit){ dist, node->vector_index });
        }
        rc = kd_push_children(&st, node, node_data, query->data);
    }
    gv_free(st.items);
    if (rc == 0) kd_store_hits(ctx, hits, ctx->count);
    gv_free(hits);
    return rc;
}

int kdtree_range_search(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, float radius,
                            GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type) {
    return kdtree_range_search_filtered(root, storage, query, radius, results, max_results, distance_type,
                                        NULL, NULL);
}

int kdtree_range_search_filtered(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, float radius,
                                     GV_SearchResult *results, size_t max_results,
                                     GV_DistanceType distance_type,
                                     const char *filter_key, const char *filter_value) {
    if (!kd_args_ok(storage, query, results, distance_type) ||
        isnan(radius) || (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) {
        return -1;
    }
    if (root == NULL || max_results == 0) {
        return 0;
    }

    GV_KNNContext ctx = { results, 0, max_results, FLT_MAX, radius, distance_type, filter_key, filter_value };
    memset(results, 0, max_results * sizeof(GV_SearchResult));
    return kd_finish(&ctx, storage, max_results, range_search_iter(root, storage, query, &ctx));
}

/** @brief Node with the minimum @p target_axis coordinate under @p node; NULL on OOM. */
static GV_KDNode *kdtree_find_min(GV_KDNode *node, size_t target_axis, const GV_SoAStorage *storage) {
    GV_KDNode *best = NULL;
    float best_value = 0.0f;
    GV_KDStack st = { NULL, 0, 0 };
    if (kd_push(&st, node, -1.0f) != 0) {
        return NULL;
    }
    while (st.n > 0) {
        GV_KDNode *cur = (GV_KDNode *)st.items[--st.n].node;
        if (cur->axis == target_axis && cur->left != NULL) {
            if (kd_push(&st, cur->left, -1.0f) != 0) break;
            continue;
        }
        if (cur->axis != target_axis && kd_push_children(&st, cur, NULL, NULL) != 0) break;
        const float *d = soa_storage_get_data(storage, cur->vector_index);
        if (d != NULL && (best == NULL || kd_less(d[target_axis], cur->vector_index, best_value, best->vector_index))) {
            best = cur;
            best_value = d[target_axis];
        }
    }
    int oom = st.n > 0;
    gv_free(st.items);
    return oom ? NULL : best;
}

/**
 * @brief Unlink @p vector_index from the subtree at @p slot (the row itself is untouched).
 * @return 1 if a node was removed, 0 if the row is not in the tree, -1 on allocation failure.
 */
static int kdtree_unlink(GV_KDNode **slot, size_t vector_index, const GV_SoAStorage *storage) {
    size_t depth = 0;
    int moved = 0;
    while (*slot != NULL) {
        GV_KDNode *node = *slot;
        size_t axis = depth % storage->dimension;

        if (node->vector_index != vector_index) {
            const float *node_data = soa_storage_get_data(storage, node->vector_index);
            const float *target_data = soa_storage_get_data(storage, vector_index);
            if (node_data == NULL || target_data == NULL) {
                return moved ? -1 : 0;
            }
            slot = kd_less(target_data[axis], vector_index, node_data[axis], node->vector_index) ? &node->left : &node->right;
            depth++;
            continue;
        }

        if (node->right == NULL && node->left == NULL) {
            gv_free(node);
            *slot = NULL;
            return 1;
        }
        GV_KDNode *min_node = kdtree_find_min(node->right ? node->right : node->left, axis, storage);
        if (min_node == NULL) {
            return -1;
        }
        if (node->right == NULL) {
            node->right = node->left;
            node->left = NULL;
        }
        node->vector_index = min_node->vector_index;
        vector_index = min_node->vector_index;
        slot = &node->right;
        depth++;
        moved = 1;
    }
    return moved ? -1 : 0;
}

int kdtree_delete(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index) {
    if (root == NULL || storage == NULL || vector_index >= storage->count) {
        return -1;
    }
    if (*root == NULL || soa_storage_is_deleted(storage, vector_index) == 1) {
        return -1;
    }
    (void)kdtree_unlink(root, vector_index, storage);
    return soa_storage_mark_deleted(storage, vector_index) != 0 ? -1 : 0;
}

int kdtree_update(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index, const float *new_data) {
    if (root == NULL || storage == NULL || new_data == NULL || vector_index >= storage->count) {
        return -1;
    }
    if (soa_storage_is_deleted(storage, vector_index) == 1) {
        return -1;
    }

    GV_KDNode *node = kdtree_create_node(vector_index, 0);
    if (node == NULL) {
        return -1;
    }
    if (kdtree_unlink(root, vector_index, storage) < 0) {
        gv_free(node);
        return -1;
    }
    int rc = soa_storage_update_data(storage, vector_index, new_data);
    if (kdtree_link_node(root, storage, node) != 0) {
        gv_free(node);
        return -1;
    }
    return rc == 0 ? 0 : -1;
}
