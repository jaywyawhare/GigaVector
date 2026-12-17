#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/atomic_file.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/utils.h"
#include "search/distance.h"
#include "specialized/dedup.h"
#include "specialized/embedded.h"

#define GV_EMBEDDED_MAGIC "GVEM"
#define GV_EMBEDDED_MAGIC_LEN 4
#define GV_EMBEDDED_FILE_VERSION 2
#define GV_EMBEDDED_FILE_VERSION_V1 1

#define GV_EMBEDDED_HNSW_M_DEFAULT 16
#define GV_EMBEDDED_HNSW_M_MAX 128
#define GV_EMBEDDED_HNSW_EF_CONSTRUCTION 100
#define GV_EMBEDDED_HNSW_EF_MAX 4096
#define GV_EMBEDDED_HNSW_EF_SEARCH_MIN 64
#define GV_EMBEDDED_NONE ((size_t)-1)
#define GV_EMBEDDED_UNLINKED UINT32_MAX

typedef struct {
    size_t *neighbors;     /**< Out-links (capacity 2*M); NULL while the row is not in the graph. */
    size_t neighbor_count;
} GV_EmbeddedHNSWNode;

typedef struct {
    GV_EmbeddedHNSWNode *nodes;
    size_t capacity;
    size_t M;               /**< Links chosen per insert; nodes keep up to 2*M. */
    size_t ef_construction;
    size_t entry;           /**< Graph entry row, GV_EMBEDDED_NONE when empty. */
} GV_EmbeddedHNSW;

#define GV_EMBEDDED_LSH_TABLES_DEFAULT 8
#define GV_EMBEDDED_LSH_BITS_DEFAULT   12
#define GV_EMBEDDED_LSH_SEED           42

typedef struct {
    size_t *indices;
    size_t count;
    size_t capacity;
} GV_EmbeddedLSHBucket;

typedef struct {
    float *hyperplanes;            /**< [num_tables * num_bits][dimension], row-major. */
    GV_EmbeddedLSHBucket **tables; /**< [num_tables][num_buckets] */
    size_t num_tables;
    size_t num_bits;
    size_t num_buckets;
    size_t dimension;
} GV_EmbeddedLSH;

typedef struct {
    float dist;
    size_t idx;
} GV_EmbeddedHeapItem;

GV_HEAP_DEFINE(emb_heap, GV_EmbeddedHeapItem)
GV_MIN_HEAP_DEFINE(emb_minheap, GV_EmbeddedHeapItem)

struct GV_EmbeddedDB {
    size_t dimension;
    int index_type;
    size_t max_vectors;
    size_t memory_limit_mb;
    int quantize;            /**< Accepted config value, persisted; storage is always float32. */

    float *vectors;          /**< [capacity * dimension] floats. */
    size_t count;            /**< Next insertion slot (total slots used). */
    size_t capacity;         /**< Allocated slot count. */

    uint8_t *deleted;
    size_t deleted_bytes;

    size_t memory_used;

    GV_EmbeddedHNSW *hnsw;
    GV_EmbeddedLSH  *lsh;
};

/** @brief 1 when allocating @p size more bytes stays within the memory budget. */
static int emb_budget_ok(const GV_EmbeddedDB *db, size_t size) {
    if (db->memory_limit_mb == 0) return 1;
    size_t limit = db->memory_limit_mb * 1024UL * 1024UL;
    return db->memory_used <= limit && size <= limit - db->memory_used;
}

static void *emb_tracked_calloc(GV_EmbeddedDB *db, size_t nmemb, size_t size) {
    if (size != 0 && nmemb > SIZE_MAX / size) return NULL;
    size_t total = nmemb * size;
    if (!emb_budget_ok(db, total)) return NULL;
    void *ptr = gv_calloc(nmemb, size);
    if (ptr) db->memory_used += total;
    return ptr;
}

static void *emb_tracked_realloc(GV_EmbeddedDB *db, void *ptr, size_t old_size, size_t new_size) {
    if (new_size > old_size && !emb_budget_ok(db, new_size - old_size)) return NULL;
    void *new_ptr = gv_realloc(ptr, new_size);
    if (new_ptr) {
        if (new_size > old_size) {
            db->memory_used += (new_size - old_size);
        } else {
            db->memory_used -= (old_size - new_size);
        }
    }
    return new_ptr;
}

static void emb_tracked_free(GV_EmbeddedDB *db, void *ptr, size_t size) {
    if (ptr) {
        gv_free(ptr);
        db->memory_used = db->memory_used >= size ? db->memory_used - size : 0;
    }
}

static int emb_is_deleted(const GV_EmbeddedDB *db, size_t idx) {
    if (idx >= db->count) return 1;
    return (db->deleted[idx / 8] >> (idx % 8)) & 1;
}

static void emb_mark_deleted(GV_EmbeddedDB *db, size_t idx) {
    db->deleted[idx / 8] |= (uint8_t)(1U << (idx % 8));
}

static void emb_clear_deleted(GV_EmbeddedDB *db, size_t idx) {
    db->deleted[idx / 8] &= (uint8_t)~(1U << (idx % 8));
}

static const float *emb_row(const GV_EmbeddedDB *db, size_t idx) {
    return db->vectors + idx * db->dimension;
}

/** @brief Clamp an embedded distance selector to a GV_DistanceType (unknown -> EUCLIDEAN). */
static GV_DistanceType emb_metric(int dist_type) {
    return (dist_type >= GV_DISTANCE_EUCLIDEAN && dist_type <= GV_DISTANCE_JACCARD)
               ? (GV_DistanceType)dist_type : GV_DISTANCE_EUCLIDEAN;
}

/** @brief Order heap items by ascending distance. */
static int emb_item_cmp(const void *a, const void *b) {
    float da = ((const GV_EmbeddedHeapItem *)a)->dist;
    float db = ((const GV_EmbeddedHeapItem *)b)->dist;
    return (da > db) - (da < db);
}

/** @brief Pop a max-heap into out[] in ascending distance order; empties the heap. */
static size_t emb_heap_drain(GV_EmbeddedHeapItem *heap, size_t size, GV_EmbeddedHeapItem *out) {
    size_t n = size;
    for (size_t i = n; i-- > 0;) {
        out[i] = heap[0];
        heap[0] = heap[--size];
        if (size > 0) emb_heap_sift_down(heap, size, 0);
    }
    return n;
}

/** @brief Exact top-k over all live rows, scored in blocks with the batched kernels. */
static void emb_brute_search(const GV_EmbeddedDB *db, const float *query, int dist_type,
                             size_t k, GV_EmbeddedHeapItem *heap, size_t *heap_size) {
    enum { BLK = 64 };
    float d[BLK];
    GV_DistanceType m = emb_metric(dist_type);
    for (size_t base = 0; base < db->count; base += BLK) {
        size_t n = db->count - base < BLK ? db->count - base : BLK;
        gv_distance_rows(query, emb_row(db, base), n, db->dimension, m, d);
        for (size_t j = 0; j < n; ++j) {
            size_t i = base + j;
            if (emb_is_deleted(db, i)) continue;
            emb_heap_push(heap, heap_size, k, (GV_EmbeddedHeapItem){d[j], i});
        }
    }
}

static size_t emb_hnsw_links(const GV_EmbeddedHNSW *h) {
    return 2 * h->M;
}

static GV_EmbeddedHNSW *emb_hnsw_create(GV_EmbeddedDB *db, size_t capacity) {
    GV_EmbeddedHNSW *h = (GV_EmbeddedHNSW *)emb_tracked_calloc(db, 1, sizeof(GV_EmbeddedHNSW));
    if (!h) return NULL;

    h->M = GV_EMBEDDED_HNSW_M_DEFAULT;
    h->ef_construction = GV_EMBEDDED_HNSW_EF_CONSTRUCTION;
    h->entry = GV_EMBEDDED_NONE;
    h->capacity = capacity;

    h->nodes = (GV_EmbeddedHNSWNode *)emb_tracked_calloc(db, capacity, sizeof(GV_EmbeddedHNSWNode));
    if (!h->nodes) {
        emb_tracked_free(db, h, sizeof(GV_EmbeddedHNSW));
        return NULL;
    }
    return h;
}

static void emb_hnsw_destroy(GV_EmbeddedDB *db, GV_EmbeddedHNSW *h) {
    if (!h) return;
    for (size_t i = 0; i < h->capacity; ++i) {
        emb_tracked_free(db, h->nodes[i].neighbors, emb_hnsw_links(h) * sizeof(size_t));
    }
    emb_tracked_free(db, h->nodes, h->capacity * sizeof(GV_EmbeddedHNSWNode));
    emb_tracked_free(db, h, sizeof(GV_EmbeddedHNSW));
}

static int emb_hnsw_ensure_capacity(GV_EmbeddedDB *db, GV_EmbeddedHNSW *h, size_t needed) {
    if (needed <= h->capacity) return 0;

    size_t max_nodes = SIZE_MAX / sizeof(GV_EmbeddedHNSWNode);
    if (needed > max_nodes) return -1;
    size_t new_cap = h->capacity == 0 ? 64 : h->capacity;
    while (new_cap < needed) new_cap = new_cap > max_nodes / 2 ? max_nodes : new_cap * 2;

    GV_EmbeddedHNSWNode *new_nodes = (GV_EmbeddedHNSWNode *)emb_tracked_realloc(
        db, h->nodes, h->capacity * sizeof(GV_EmbeddedHNSWNode),
        new_cap * sizeof(GV_EmbeddedHNSWNode));
    if (!new_nodes) return -1;

    memset(&new_nodes[h->capacity], 0, (new_cap - h->capacity) * sizeof(GV_EmbeddedHNSWNode));
    h->nodes = new_nodes;
    h->capacity = new_cap;
    return 0;
}

/** @brief Graph distance: squared L2 while building, the query metric while searching. */
static float emb_hnsw_dist(const GV_EmbeddedDB *db, const float *q, size_t idx,
                           GV_DistanceType m, int build) {
    return build ? gv_l2sq_raw(q, emb_row(db, idx), db->dimension)
                 : gv_distance_raw(q, emb_row(db, idx), db->dimension, m);
}

/**
 * @brief Best-first beam search from the entry row; writes up to @p ef nearest rows ascending to @p out.
 * Deleted rows and @p skip are traversed but never returned.
 */
static int emb_hnsw_beam(const GV_EmbeddedDB *db, const float *q, size_t ef, GV_DistanceType m,
                         int build, size_t skip, GV_EmbeddedHeapItem *out, size_t *out_n) {
    const GV_EmbeddedHNSW *h = db->hnsw;
    *out_n = 0;
    if (h->entry == GV_EMBEDDED_NONE || h->entry >= db->count || ef == 0) return 0;

    size_t ccap = 2 * ef + 16;
    uint8_t *visited = (uint8_t *)gv_calloc((db->count + 7) / 8, 1);
    GV_EmbeddedHeapItem *w = (GV_EmbeddedHeapItem *)gv_alloc(ef * sizeof(GV_EmbeddedHeapItem));
    GV_EmbeddedHeapItem *c = (GV_EmbeddedHeapItem *)gv_alloc(ccap * sizeof(GV_EmbeddedHeapItem));
    int rc = -1;
    if (!visited || !w || !c) goto done;

    size_t wn = 0, cn = 0;
    size_t e = h->entry;
    GV_EmbeddedHeapItem start = {emb_hnsw_dist(db, q, e, m, build), e};
    visited[e / 8] |= (uint8_t)(1U << (e % 8));
    emb_minheap_push(c, &cn, ccap, start);
    if (e != skip && !emb_is_deleted(db, e)) emb_heap_push(w, &wn, ef, start);

    while (cn > 0) {
        GV_EmbeddedHeapItem cur = c[0];
        c[0] = c[--cn];
        if (cn > 0) emb_minheap_sift_down(c, cn, 0);
        if (wn == ef && cur.dist > w[0].dist) break;
        if (cur.idx >= h->capacity) continue;

        const GV_EmbeddedHNSWNode *node = &h->nodes[cur.idx];
        if (!node->neighbors) continue;
        for (size_t n = 0; n < node->neighbor_count; ++n) {
            size_t nb = node->neighbors[n];
            if (nb >= db->count || ((visited[nb / 8] >> (nb % 8)) & 1)) continue;
            visited[nb / 8] |= (uint8_t)(1U << (nb % 8));

            float d = emb_hnsw_dist(db, q, nb, m, build);
            if (wn == ef && !(d < w[0].dist)) continue;
            if (cn == ccap) {
                GV_EmbeddedHeapItem *grown = (GV_EmbeddedHeapItem *)gv_realloc(
                    c, 2 * ccap * sizeof(GV_EmbeddedHeapItem));
                if (!grown) goto done;
                c = grown;
                ccap *= 2;
            }
            GV_EmbeddedHeapItem item = {d, nb};
            emb_minheap_push(c, &cn, ccap, item);
            if (nb != skip && !emb_is_deleted(db, nb)) emb_heap_push(w, &wn, ef, item);
        }
    }
    *out_n = emb_heap_drain(w, wn, out);
    rc = 0;

done:
    gv_free(c);
    gv_free(w);
    gv_free(visited);
    return rc;
}

/**
 * @brief HNSW neighbour heuristic over @p cand (ascending squared L2 to the base row):
 * keep a candidate only when it is closer to the base than to every row already kept.
 */
static size_t emb_hnsw_select(const GV_EmbeddedDB *db, const GV_EmbeddedHeapItem *cand, size_t n,
                              size_t max, size_t *out) {
    size_t kept = 0;
    for (size_t i = 0; i < n && kept < max; ++i) {
        const float *ci = emb_row(db, cand[i].idx);
        int diverse = 1;
        for (size_t j = 0; j < kept; ++j) {
            if (gv_l2sq_raw(ci, emb_row(db, out[j]), db->dimension) < cand[i].dist) {
                diverse = 0;
                break;
            }
        }
        if (diverse) out[kept++] = cand[i].idx;
    }
    return kept;
}

/** @brief Add the edge from -> to, re-pruning from's list with the heuristic when it is full. */
static int emb_hnsw_link(GV_EmbeddedDB *db, size_t from, size_t to) {
    GV_EmbeddedHNSW *h = db->hnsw;
    GV_EmbeddedHNSWNode *node = &h->nodes[from];
    size_t links = emb_hnsw_links(h);
    if (!node->neighbors) return 0;
    for (size_t i = 0; i < node->neighbor_count; ++i) {
        if (node->neighbors[i] == to) return 0;
    }
    if (node->neighbor_count < links) {
        node->neighbors[node->neighbor_count++] = to;
        return 0;
    }

    GV_EmbeddedHeapItem *cand = (GV_EmbeddedHeapItem *)gv_alloc((links + 1) * sizeof(GV_EmbeddedHeapItem));
    if (!cand) return -1;
    const float *base = emb_row(db, from);
    for (size_t i = 0; i < links; ++i) {
        size_t nb = node->neighbors[i];
        cand[i] = (GV_EmbeddedHeapItem){gv_l2sq_raw(base, emb_row(db, nb), db->dimension), nb};
    }
    cand[links] = (GV_EmbeddedHeapItem){gv_l2sq_raw(base, emb_row(db, to), db->dimension), to};
    qsort(cand, links + 1, sizeof(GV_EmbeddedHeapItem), emb_item_cmp);
    node->neighbor_count = emb_hnsw_select(db, cand, links + 1, links, node->neighbors);
    gv_free(cand);
    return 0;
}

/** @brief Link row @p idx into the graph (or relink it after an overwrite). */
static int emb_hnsw_insert(GV_EmbeddedDB *db, size_t idx) {
    GV_EmbeddedHNSW *h = db->hnsw;
    if (emb_hnsw_ensure_capacity(db, h, idx + 1) != 0) return -1;

    GV_EmbeddedHNSWNode *node = &h->nodes[idx];
    if (!node->neighbors) {
        node->neighbors = (size_t *)emb_tracked_calloc(db, emb_hnsw_links(h), sizeof(size_t));
        if (!node->neighbors) return -1;
        node->neighbor_count = 0;
    }
    if (h->entry == GV_EMBEDDED_NONE) {
        h->entry = idx;
        return 0;
    }

    size_t ef = h->ef_construction;
    GV_EmbeddedHeapItem *cand = (GV_EmbeddedHeapItem *)gv_alloc(ef * sizeof(GV_EmbeddedHeapItem));
    size_t *sel = (size_t *)gv_alloc(h->M * sizeof(size_t));
    int rc = -1;
    size_t n = 0;
    if (cand && sel &&
        emb_hnsw_beam(db, emb_row(db, idx), ef, GV_DISTANCE_EUCLIDEAN, 1, idx, cand, &n) == 0) {
        size_t s = emb_hnsw_select(db, cand, n, h->M, sel);
        memcpy(node->neighbors, sel, s * sizeof(size_t));
        node->neighbor_count = s;
        rc = 0;
        for (size_t i = 0; i < s && rc == 0; ++i) rc = emb_hnsw_link(db, sel[i], idx);
    }
    gv_free(sel);
    gv_free(cand);
    return rc;
}

static int emb_hnsw_search(const GV_EmbeddedDB *db, const float *query, size_t k,
                           int dist_type, GV_EmbeddedHeapItem *heap, size_t *heap_size) {
    size_t ef = k * 2 > GV_EMBEDDED_HNSW_EF_SEARCH_MIN ? k * 2 : GV_EMBEDDED_HNSW_EF_SEARCH_MIN;
    if (db->count <= ef) {
        emb_brute_search(db, query, dist_type, k, heap, heap_size);
        return 0;
    }

    GV_EmbeddedHeapItem *out = (GV_EmbeddedHeapItem *)gv_alloc(ef * sizeof(GV_EmbeddedHeapItem));
    if (!out) return -1;
    size_t n = 0;
    if (emb_hnsw_beam(db, query, ef, emb_metric(dist_type), 0, GV_EMBEDDED_NONE, out, &n) != 0) {
        gv_free(out);
        return -1;
    }
    for (size_t i = 0; i < n; ++i) emb_heap_push(heap, heap_size, k, out[i]);
    gv_free(out);
    return 0;
}

static GV_EmbeddedLSH *emb_lsh_create(GV_EmbeddedDB *db) {
    GV_EmbeddedLSH *l = (GV_EmbeddedLSH *)emb_tracked_calloc(db, 1, sizeof(GV_EmbeddedLSH));
    if (!l) return NULL;

    l->num_tables  = GV_EMBEDDED_LSH_TABLES_DEFAULT;
    l->num_bits    = GV_EMBEDDED_LSH_BITS_DEFAULT;
    l->dimension   = db->dimension;
    l->num_buckets = (size_t)1 << l->num_bits;

    size_t total_planes = l->num_tables * l->num_bits;
    l->hyperplanes = (float *)emb_tracked_calloc(db, total_planes * db->dimension, sizeof(float));
    l->tables = (GV_EmbeddedLSHBucket **)emb_tracked_calloc(db, l->num_tables, sizeof(GV_EmbeddedLSHBucket *));
    if (l->hyperplanes && l->tables) {
        dedup_lsh_hyperplanes(l->hyperplanes, total_planes, db->dimension, GV_EMBEDDED_LSH_SEED);
        size_t t = 0;
        for (; t < l->num_tables; ++t) {
            l->tables[t] = (GV_EmbeddedLSHBucket *)emb_tracked_calloc(db, l->num_buckets,
                                                                     sizeof(GV_EmbeddedLSHBucket));
            if (!l->tables[t]) break;
        }
        if (t == l->num_tables) return l;
    }

    if (l->tables) {
        for (size_t t = 0; t < l->num_tables; ++t) {
            emb_tracked_free(db, l->tables[t], l->num_buckets * sizeof(GV_EmbeddedLSHBucket));
        }
        emb_tracked_free(db, l->tables, l->num_tables * sizeof(GV_EmbeddedLSHBucket *));
    }
    emb_tracked_free(db, l->hyperplanes, total_planes * db->dimension * sizeof(float));
    emb_tracked_free(db, l, sizeof(GV_EmbeddedLSH));
    return NULL;
}

static void emb_lsh_destroy(GV_EmbeddedDB *db, GV_EmbeddedLSH *l) {
    if (!l) return;
    for (size_t t = 0; t < l->num_tables; ++t) {
        for (size_t b = 0; b < l->num_buckets; ++b) {
            emb_tracked_free(db, l->tables[t][b].indices, l->tables[t][b].capacity * sizeof(size_t));
        }
        emb_tracked_free(db, l->tables[t], l->num_buckets * sizeof(GV_EmbeddedLSHBucket));
    }
    emb_tracked_free(db, l->tables, l->num_tables * sizeof(GV_EmbeddedLSHBucket *));
    emb_tracked_free(db, l->hyperplanes, l->num_tables * l->num_bits * l->dimension * sizeof(float));
    emb_tracked_free(db, l, sizeof(GV_EmbeddedLSH));
}

static size_t emb_lsh_bucket(const GV_EmbeddedLSH *l, const float *data, size_t table_idx) {
    uint32_t hash = dedup_lsh_signature(data, l->hyperplanes + table_idx * l->num_bits * l->dimension,
                                        l->num_bits, l->dimension);
    return (size_t)hash % l->num_buckets;
}

static int emb_lsh_bucket_add(GV_EmbeddedDB *db, GV_EmbeddedLSHBucket *bucket, size_t idx) {
    if (bucket->count >= bucket->capacity) {
        size_t new_cap = bucket->capacity == 0 ? 8 : bucket->capacity * 2;
        size_t *new_indices = (size_t *)emb_tracked_realloc(
            db, bucket->indices, bucket->capacity * sizeof(size_t),
            new_cap * sizeof(size_t));
        if (!new_indices) return -1;
        bucket->indices = new_indices;
        bucket->capacity = new_cap;
    }
    bucket->indices[bucket->count++] = idx;
    return 0;
}

static int emb_lsh_insert(GV_EmbeddedDB *db, size_t vec_idx) {
    GV_EmbeddedLSH *l = db->lsh;
    const float *data = emb_row(db, vec_idx);
    for (size_t t = 0; t < l->num_tables; ++t) {
        if (emb_lsh_bucket_add(db, &l->tables[t][emb_lsh_bucket(l, data, t)], vec_idx) != 0) {
            return -1;
        }
    }
    return 0;
}

static int emb_lsh_search(const GV_EmbeddedDB *db, const float *query, size_t k,
                          int dist_type, GV_EmbeddedHeapItem *heap, size_t *heap_size) {
    GV_EmbeddedLSH *l = db->lsh;
    GV_DistanceType m = emb_metric(dist_type);

    uint8_t *seen = (uint8_t *)gv_calloc((db->count + 7) / 8, 1);
    if (!seen) return -1;

    for (size_t t = 0; t < l->num_tables; ++t) {
        const GV_EmbeddedLSHBucket *bucket = &l->tables[t][emb_lsh_bucket(l, query, t)];
        for (size_t i = 0; i < bucket->count; ++i) {
            size_t vec_idx = bucket->indices[i];
            if (vec_idx >= db->count) continue;
            if (seen[vec_idx / 8] & (1U << (vec_idx % 8))) continue;
            seen[vec_idx / 8] |= (uint8_t)(1U << (vec_idx % 8));
            if (emb_is_deleted(db, vec_idx)) continue;

            float dist = gv_distance_raw(query, emb_row(db, vec_idx), db->dimension, m);
            emb_heap_push(heap, heap_size, k, (GV_EmbeddedHeapItem){dist, vec_idx});
        }
    }

    gv_free(seen);
    return 0;
}

static int emb_ensure_capacity(GV_EmbeddedDB *db, size_t needed) {
    if (needed <= db->capacity) return 0;
    if (db->max_vectors > 0 && needed > db->max_vectors) return -1;

    size_t row_bytes = db->dimension * sizeof(float);
    size_t max_rows = SIZE_MAX / row_bytes;
    if (needed > max_rows) return -1;

    size_t new_cap = db->capacity == 0 ? 64 : db->capacity;
    while (new_cap < needed) new_cap = new_cap > max_rows / 2 ? max_rows : new_cap * 2;
    if (db->max_vectors > 0 && new_cap > db->max_vectors) new_cap = db->max_vectors;

    size_t new_del_bytes = new_cap / 8 + 1;
    if (new_del_bytes > db->deleted_bytes) {
        uint8_t *new_del = (uint8_t *)emb_tracked_realloc(db, db->deleted, db->deleted_bytes, new_del_bytes);
        if (!new_del) return -1;
        memset(new_del + db->deleted_bytes, 0, new_del_bytes - db->deleted_bytes);
        db->deleted = new_del;
        db->deleted_bytes = new_del_bytes;
    }

    float *new_vecs = (float *)emb_tracked_realloc(db, db->vectors, db->capacity * row_bytes,
                                                   new_cap * row_bytes);
    if (!new_vecs) return -1;
    memset(new_vecs + db->capacity * db->dimension, 0, (new_cap - db->capacity) * row_bytes);
    db->vectors = new_vecs;
    db->capacity = new_cap;
    return 0;
}

/** @brief Add row @p idx to the configured index; on failure the row is marked deleted. */
static int emb_index_row(GV_EmbeddedDB *db, size_t idx) {
    int rc = 0;
    if (db->hnsw) {
        rc = emb_hnsw_insert(db, idx);
    } else if (db->lsh) {
        rc = emb_lsh_insert(db, idx);
    }
    if (rc != 0) emb_mark_deleted(db, idx);
    return rc;
}

void embedded_config_init(GV_EmbeddedConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(GV_EmbeddedConfig));
    config->dimension       = 0;
    config->index_type      = GV_EMBEDDED_INDEX_FLAT;
    config->max_vectors     = 0;
    config->memory_limit_mb = 64;
    config->mmap_storage    = 0;
    config->storage_path    = NULL;
    config->quantize        = 0;
}

GV_EmbeddedDB *embedded_open(const GV_EmbeddedConfig *config) {
    if (!config || config->dimension == 0) return NULL;
    if (config->dimension > SIZE_MAX / sizeof(float)) return NULL;

    if (config->index_type != GV_EMBEDDED_INDEX_FLAT &&
        config->index_type != GV_EMBEDDED_INDEX_HNSW &&
        config->index_type != GV_EMBEDDED_INDEX_LSH) {
        return NULL;
    }

    if (config->quantize != 0 && config->quantize != 4 && config->quantize != 8) {
        return NULL;
    }

    GV_EmbeddedDB *db = (GV_EmbeddedDB *)gv_calloc(1, sizeof(GV_EmbeddedDB));
    if (!db) return NULL;

    db->dimension       = config->dimension;
    db->index_type      = config->index_type;
    db->max_vectors     = config->max_vectors;
    db->memory_limit_mb = config->memory_limit_mb > 0 ? config->memory_limit_mb : 64;
    db->quantize        = config->quantize;
    db->memory_used     = sizeof(GV_EmbeddedDB);

    size_t init_cap = 64;
    if (db->max_vectors > 0 && init_cap > db->max_vectors) {
        init_cap = db->max_vectors;
    }

    if (emb_ensure_capacity(db, init_cap) != 0) {
        embedded_close(db);
        return NULL;
    }

    if (db->index_type == GV_EMBEDDED_INDEX_HNSW) {
        db->hnsw = emb_hnsw_create(db, init_cap);
        if (!db->hnsw) {
            embedded_close(db);
            return NULL;
        }
    } else if (db->index_type == GV_EMBEDDED_INDEX_LSH) {
        db->lsh = emb_lsh_create(db);
        if (!db->lsh) {
            embedded_close(db);
            return NULL;
        }
    }

    return db;
}

void embedded_close(GV_EmbeddedDB *db) {
    if (!db) return;

    if (db->hnsw) emb_hnsw_destroy(db, db->hnsw);
    if (db->lsh)  emb_lsh_destroy(db, db->lsh);

    emb_tracked_free(db, db->vectors, db->capacity * db->dimension * sizeof(float));
    emb_tracked_free(db, db->deleted, db->deleted_bytes);
    gv_free(db);
}

int embedded_add(GV_EmbeddedDB *db, const float *vector) {
    if (!db || !vector) return -1;
    if (db->count >= (size_t)INT32_MAX) return -1;
    if (db->max_vectors > 0 && db->count >= db->max_vectors) return -1;
    if (emb_ensure_capacity(db, db->count + 1) != 0) return -1;

    size_t idx = db->count;
    memcpy(db->vectors + idx * db->dimension, vector, db->dimension * sizeof(float));
    emb_clear_deleted(db, idx);
    db->count++;

    if (emb_index_row(db, idx) != 0) return -1;
    return (int)idx;
}

int embedded_add_with_id(GV_EmbeddedDB *db, size_t id, const float *vector) {
    if (!db || !vector) return -1;
    if (id == SIZE_MAX) return -1;
    if (db->max_vectors > 0 && id >= db->max_vectors) return -1;

    size_t needed = id + 1;
    if (emb_ensure_capacity(db, needed) != 0) return -1;

    while (db->count < needed) {
        emb_mark_deleted(db, db->count);
        db->count++;
    }

    memcpy(db->vectors + id * db->dimension, vector, db->dimension * sizeof(float));
    emb_clear_deleted(db, id);

    return emb_index_row(db, id) == 0 ? 0 : -1;
}

int embedded_search(const GV_EmbeddedDB *db, const float *query, size_t k,
                    int distance_type, GV_EmbeddedResult *results) {
    if (!db || !query || !results || k == 0) return -1;
    if (db->count == 0) return 0;
    if (k > db->count) k = db->count;

    GV_EmbeddedHeapItem *heap = (GV_EmbeddedHeapItem *)gv_alloc(k * sizeof(GV_EmbeddedHeapItem));
    if (!heap) return -1;
    size_t heap_size = 0;

    int rc = 0;
    if (db->index_type == GV_EMBEDDED_INDEX_HNSW && db->hnsw) {
        rc = emb_hnsw_search(db, query, k, distance_type, heap, &heap_size);
    } else if (db->index_type == GV_EMBEDDED_INDEX_LSH && db->lsh) {
        rc = emb_lsh_search(db, query, k, distance_type, heap, &heap_size);
    } else {
        emb_brute_search(db, query, distance_type, k, heap, &heap_size);
    }

    GV_EmbeddedHeapItem *sorted = rc == 0
        ? (GV_EmbeddedHeapItem *)gv_alloc((heap_size ? heap_size : 1) * sizeof(GV_EmbeddedHeapItem))
        : NULL;
    if (!sorted) {
        gv_free(heap);
        return -1;
    }
    size_t n = emb_heap_drain(heap, heap_size, sorted);
    for (size_t i = 0; i < n; ++i) {
        results[i].index    = sorted[i].idx;
        results[i].distance = sorted[i].dist;
    }
    gv_free(sorted);
    gv_free(heap);
    return (int)n;
}

int embedded_delete(GV_EmbeddedDB *db, size_t index) {
    if (!db) return -1;
    if (index >= db->count) return -1;
    if (emb_is_deleted(db, index)) return -1;

    emb_mark_deleted(db, index);
    return 0;
}

int embedded_get(const GV_EmbeddedDB *db, size_t index, float *output) {
    if (!db || !output) return -1;
    if (index >= db->count) return -1;
    if (emb_is_deleted(db, index)) return -1;

    memcpy(output, emb_row(db, index), db->dimension * sizeof(float));
    return 0;
}

size_t embedded_count(const GV_EmbeddedDB *db) {
    if (!db) return 0;

    size_t active = 0;
    for (size_t i = 0; i < db->count; ++i) {
        if (!emb_is_deleted(db, i)) active++;
    }
    return active;
}

size_t embedded_memory_usage(const GV_EmbeddedDB *db) {
    if (!db) return 0;
    return db->memory_used;
}

int embedded_save(const GV_EmbeddedDB *db, const char *path) {
    if (!db || !path) return -1;

    GV_AtomicFile af;
    FILE *f = gv_atomic_open(&af, path);
    if (!f) return -1;

    int ok = fwrite(GV_EMBEDDED_MAGIC, 1, GV_EMBEDDED_MAGIC_LEN, f) == GV_EMBEDDED_MAGIC_LEN &&
             write_u32(f, GV_EMBEDDED_FILE_VERSION) == 0 &&
             write_u64(f, (uint64_t)db->dimension) == 0 &&
             write_u64(f, (uint64_t)db->count) == 0 &&
             write_u32(f, (uint32_t)db->index_type) == 0 &&
             write_u32(f, (uint32_t)db->quantize) == 0 &&
             write_u64(f, (uint64_t)db->max_vectors) == 0 &&
             write_u64(f, (uint64_t)db->memory_limit_mb) == 0;

    size_t del_bytes = (db->count + 7) / 8;
    if (ok && del_bytes > 0) ok = fwrite(db->deleted, 1, del_bytes, f) == del_bytes;

    size_t vec_floats = db->count * db->dimension;
    if (ok && vec_floats > 0) ok = fwrite(db->vectors, sizeof(float), vec_floats, f) == vec_floats;

    if (ok && db->index_type == GV_EMBEDDED_INDEX_HNSW && db->hnsw) {
        const GV_EmbeddedHNSW *h = db->hnsw;
        ok = write_u64(f, (uint64_t)h->M) == 0 &&
             write_u64(f, (uint64_t)h->ef_construction) == 0 &&
             write_u64(f, h->entry == GV_EMBEDDED_NONE ? UINT64_MAX : (uint64_t)h->entry) == 0;
        for (size_t i = 0; ok && i < db->count; ++i) {
            const GV_EmbeddedHNSWNode *node = i < h->capacity ? &h->nodes[i] : NULL;
            if (!node || !node->neighbors) {
                ok = write_u32(f, GV_EMBEDDED_UNLINKED) == 0;
                continue;
            }
            ok = write_u32(f, (uint32_t)node->neighbor_count) == 0;
            for (size_t n = 0; ok && n < node->neighbor_count; ++n) {
                ok = write_u64(f, (uint64_t)node->neighbors[n]) == 0;
            }
        }
    }

    if (ok && db->index_type == GV_EMBEDDED_INDEX_LSH && db->lsh) {
        const GV_EmbeddedLSH *l = db->lsh;
        size_t plane_floats = l->num_tables * l->num_bits * l->dimension;
        ok = write_u64(f, (uint64_t)l->num_tables) == 0 &&
             write_u64(f, (uint64_t)l->num_bits) == 0 &&
             write_u64(f, (uint64_t)l->num_buckets) == 0 &&
             fwrite(l->hyperplanes, sizeof(float), plane_floats, f) == plane_floats;
    }

    return gv_atomic_commit(&af, ok);
}

/** @brief Byte count from the current position of @p f to its end, or -1. */
static long long emb_bytes_left(FILE *f) {
    long pos = ftell(f);
    if (pos < 0 || fseek(f, 0, SEEK_END) != 0) return -1;
    long end = ftell(f);
    if (end < pos || fseek(f, pos, SEEK_SET) != 0) return -1;
    return (long long)(end - pos);
}

/** @brief Read a version 2 graph section into db->hnsw; every id is validated against the row count. */
static int emb_load_hnsw(GV_EmbeddedDB *db, FILE *f) {
    GV_EmbeddedHNSW *h = db->hnsw;
    uint64_t M64 = 0, ef64 = 0, entry64 = 0;
    if (read_u64(f, &M64) != 0 || read_u64(f, &ef64) != 0 || read_u64(f, &entry64) != 0) return -1;
    if (M64 == 0 || M64 > GV_EMBEDDED_HNSW_M_MAX) return -1;
    if (ef64 == 0 || ef64 > GV_EMBEDDED_HNSW_EF_MAX) return -1;
    if (entry64 != UINT64_MAX && entry64 >= db->count) return -1;

    h->M = (size_t)M64;
    h->ef_construction = (size_t)ef64;
    if (emb_hnsw_ensure_capacity(db, h, db->count) != 0) return -1;

    size_t links = emb_hnsw_links(h);
    for (size_t i = 0; i < db->count; ++i) {
        uint32_t nc = 0;
        if (read_u32(f, &nc) != 0) return -1;
        if (nc == GV_EMBEDDED_UNLINKED) continue;
        if (nc > links) return -1;

        GV_EmbeddedHNSWNode *node = &h->nodes[i];
        node->neighbors = (size_t *)emb_tracked_calloc(db, links, sizeof(size_t));
        if (!node->neighbors) return -1;
        for (uint32_t n = 0; n < nc; ++n) {
            uint64_t nb = 0;
            if (read_u64(f, &nb) != 0 || nb >= db->count || nb == i) return -1;
            node->neighbors[n] = (size_t)nb;
        }
        node->neighbor_count = nc;
    }

    if (entry64 == UINT64_MAX) return 0;
    if (!h->nodes[entry64].neighbors) return -1;
    h->entry = (size_t)entry64;
    return 0;
}

/** @brief Parse an embedded database file (version 1 or 2) from @p f. */
static GV_EmbeddedDB *emb_load_stream(FILE *f) {
    char magic[GV_EMBEDDED_MAGIC_LEN];
    if (fread(magic, 1, GV_EMBEDDED_MAGIC_LEN, f) != GV_EMBEDDED_MAGIC_LEN ||
        memcmp(magic, GV_EMBEDDED_MAGIC, GV_EMBEDDED_MAGIC_LEN) != 0) {
        return NULL;
    }

    uint32_t version = 0;
    if (read_u32(f, &version) != 0 ||
        (version != GV_EMBEDDED_FILE_VERSION && version != GV_EMBEDDED_FILE_VERSION_V1)) {
        return NULL;
    }

    uint64_t dim64 = 0, count64 = 0, max_vec64 = 0, mem_limit64 = 0;
    uint32_t idx_type = 0, quant = 0;
    if (read_u64(f, &dim64) != 0 || read_u64(f, &count64) != 0 ||
        read_u32(f, &idx_type) != 0 || read_u32(f, &quant) != 0 ||
        read_u64(f, &max_vec64) != 0 || read_u64(f, &mem_limit64) != 0) {
        return NULL;
    }

    if (dim64 == 0 || dim64 > SIZE_MAX / sizeof(float)) return NULL;
    if (count64 > (uint64_t)(SIZE_MAX / sizeof(float)) / dim64 || count64 >= (uint64_t)INT32_MAX) return NULL;
    if (max_vec64 > SIZE_MAX || mem_limit64 > SIZE_MAX / (1024UL * 1024UL)) return NULL;
    if (max_vec64 > 0 && count64 > max_vec64) return NULL;

    long long left = emb_bytes_left(f);
    uint64_t payload = (count64 + 7) / 8 + count64 * dim64 * sizeof(float);
    if (left < 0 || payload > (uint64_t)left) return NULL;

    GV_EmbeddedConfig config;
    embedded_config_init(&config);
    config.dimension       = (size_t)dim64;
    config.index_type      = (int)idx_type;
    config.quantize        = (int)quant;
    config.max_vectors     = (size_t)max_vec64;
    config.memory_limit_mb = 0;

    GV_EmbeddedDB *db = embedded_open(&config);
    if (!db) return NULL;
    db->memory_limit_mb = 0;

    size_t count = (size_t)count64;
    if (count > 0) {
        if (emb_ensure_capacity(db, count) != 0) goto fail;
        size_t del_bytes = (count + 7) / 8;
        size_t vec_floats = count * db->dimension;
        if (fread(db->deleted, 1, del_bytes, f) != del_bytes) goto fail;
        if (count % 8) db->deleted[count / 8] &= (uint8_t)((1U << (count % 8)) - 1);
        if (fread(db->vectors, sizeof(float), vec_floats, f) != vec_floats) goto fail;
        db->count = count;
    }

    if (version == GV_EMBEDDED_FILE_VERSION_V1) {
        if (count > 0 && quant > 0) {
            long long skip = 2LL * (long long)db->dimension * (long long)sizeof(float) +
                             (long long)count * (long long)((db->dimension * quant + 7) / 8);
            if (skip > emb_bytes_left(f) || fseek(f, (long)skip, SEEK_CUR) != 0) goto fail;
        }
        if (db->index_type == GV_EMBEDDED_INDEX_HNSW) {
            for (size_t i = 0; i < count; ++i) {
                if (!emb_is_deleted(db, i) && emb_hnsw_insert(db, i) != 0) goto fail;
            }
        }
    } else if (db->index_type == GV_EMBEDDED_INDEX_HNSW) {
        if (emb_load_hnsw(db, f) != 0) goto fail;
    }

    if (db->index_type == GV_EMBEDDED_INDEX_LSH &&
        (version == GV_EMBEDDED_FILE_VERSION || count > 0)) {
        GV_EmbeddedLSH *l = db->lsh;
        uint64_t nt64 = 0, nb64 = 0, nbk64 = 0;
        if (read_u64(f, &nt64) != 0 || read_u64(f, &nb64) != 0 || read_u64(f, &nbk64) != 0) goto fail;
        if (nt64 != l->num_tables || nb64 != l->num_bits || nbk64 != l->num_buckets) goto fail;
        size_t plane_floats = l->num_tables * l->num_bits * l->dimension;
        if (fread(l->hyperplanes, sizeof(float), plane_floats, f) != plane_floats) goto fail;
        for (size_t i = 0; i < count; ++i) {
            if (!emb_is_deleted(db, i) && emb_lsh_insert(db, i) != 0) goto fail;
        }
    }

    db->memory_limit_mb = mem_limit64 > 0 ? (size_t)mem_limit64 : 64;
    return db;

fail:
    embedded_close(db);
    return NULL;
}

GV_EmbeddedDB *embedded_load(const char *path) {
    if (!path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    GV_EmbeddedDB *db = emb_load_stream(f);
    fclose(f);
    return db;
}

int embedded_compact(GV_EmbeddedDB *db) {
    if (!db) return -1;

    size_t write_pos = 0;
    for (size_t read_pos = 0; read_pos < db->count; ++read_pos) {
        if (emb_is_deleted(db, read_pos)) continue;
        if (write_pos != read_pos) {
            memcpy(db->vectors + write_pos * db->dimension, emb_row(db, read_pos),
                   db->dimension * sizeof(float));
        }
        write_pos++;
    }
    if (write_pos == db->count) return 0;

    db->count = write_pos;
    memset(db->deleted, 0, db->deleted_bytes);

    if (db->index_type == GV_EMBEDDED_INDEX_HNSW && db->hnsw) {
        emb_hnsw_destroy(db, db->hnsw);
        db->hnsw = emb_hnsw_create(db, db->capacity);
        if (!db->hnsw) return -1;
        for (size_t i = 0; i < db->count; ++i) {
            if (emb_hnsw_insert(db, i) != 0) return -1;
        }
    } else if (db->index_type == GV_EMBEDDED_INDEX_LSH && db->lsh) {
        for (size_t t = 0; t < db->lsh->num_tables; ++t) {
            for (size_t b = 0; b < db->lsh->num_buckets; ++b) {
                db->lsh->tables[t][b].count = 0;
            }
        }
        for (size_t i = 0; i < db->count; ++i) {
            if (emb_lsh_insert(db, i) != 0) return -1;
        }
    }

    return 0;
}
