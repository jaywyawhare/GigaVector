/**
 * @file graph_distributed.c
 * @brief Cross-partition graph traversal (see graph_distributed.h).
 */

#include "features/graph_distributed.h"
#include "core/memory.h"

#include <string.h>

typedef struct {
    uint64_t *slots;
    size_t    cap;
    size_t    count;
} IdSet;

static size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

/** @brief Allocate an id set sized for about @p hint ids. */
static int idset_init(IdSet *s, size_t hint) {
    s->cap = next_pow2(hint * 2 + 16);
    s->count = 0;
    s->slots = (uint64_t *)gv_calloc(s->cap, sizeof(uint64_t));
    return s->slots ? 0 : -1;
}

/** @brief Release an id set. */
static void idset_free(IdSet *s) { gv_free(s->slots); s->slots = NULL; }

/** @brief Insert into the table without growing (the caller guarantees a free slot). */
static int idset_put(uint64_t *slots, size_t cap, uint64_t id) {
    uint64_t h = (id * 1099511628211ULL) & (cap - 1);
    while (slots[h] != 0) {
        if (slots[h] == id) return 0;
        h = (h + 1) & (cap - 1);
    }
    slots[h] = id;
    return 1;
}

/** @brief Double the table. @return 0 or -1 on OOM. */
static int idset_grow(IdSet *s) {
    size_t ncap = s->cap * 2;
    uint64_t *ns = (uint64_t *)gv_calloc(ncap, sizeof(uint64_t));
    if (!ns) return -1;
    for (size_t i = 0; i < s->cap; i++)
        if (s->slots[i] != 0) idset_put(ns, ncap, s->slots[i]);
    gv_free(s->slots);
    s->slots = ns;
    s->cap = ncap;
    return 0;
}

/** @brief Insert @p id (0 is never a node id). @return 1 if new, 0 if present, -1 on OOM. */
static int idset_add(IdSet *s, uint64_t id) {
    if (id == 0) return 0;
    if ((s->count + 1) * 2 > s->cap && idset_grow(s) != 0) return -1;
    int r = idset_put(s->slots, s->cap, id);
    s->count += (size_t)r;
    return r;
}

static uint32_t default_placement(uint64_t node_id, size_t nparts, void *ctx) {
    (void)ctx;
    return (uint32_t)(node_id % nparts);
}

int graph_dist_khop_multi_batch(GV_GraphNeighborBatchFn fetch, void *fetch_ctx,
                                size_t max_nodes, const uint64_t *starts, size_t n_starts,
                                size_t k, size_t min_hops,
                                uint64_t *out_ids, size_t max_out) {
    if (!fetch || !out_ids || max_out == 0 || !starts || n_starts == 0) return -1;
    if (max_nodes < 16) max_nodes = 16;
    if (max_nodes < n_starts) max_nodes = n_starts;

    IdSet visited;
    if (idset_init(&visited, max_nodes) != 0) return -1;

    uint64_t *frontier = (uint64_t *)gv_alloc(max_nodes * sizeof(uint64_t));
    uint64_t *next = (uint64_t *)gv_alloc(max_nodes * sizeof(uint64_t));
    size_t *nstart = (size_t *)gv_alloc(max_nodes * sizeof(size_t));
    size_t *ncount = (size_t *)gv_alloc(max_nodes * sizeof(size_t));
    int rc = -1;
    if (!frontier || !next || !nstart || !ncount) goto out;

    size_t out_n = 0;
    size_t fn = 0;
    for (size_t i = 0; i < n_starts; i++) {
        int added = idset_add(&visited, starts[i]);
        if (added < 0) goto out;
        if (!added) continue;
        if (min_hops == 0 && out_n < max_out) out_ids[out_n++] = starts[i];
        if (fn < max_nodes) frontier[fn++] = starts[i];
    }

    for (size_t hop = 0; hop < k && fn > 0; hop++) {
        uint64_t *ids = NULL;
        memset(ncount, 0, fn * sizeof(size_t));
        if (fetch(frontier, fn, max_nodes, &ids, nstart, ncount, fetch_ctx) != 0) {
            gv_free(ids);
            goto out;
        }
        size_t nn = 0;
        int oom = 0;
        for (size_t i = 0; i < fn && !oom; i++) {
            size_t cnt = ncount[i] < max_nodes ? ncount[i] : max_nodes;
            for (size_t j = 0; j < cnt; j++) {
                uint64_t m = ids[nstart[i] + j];
                int added = idset_add(&visited, m);
                if (added < 0) { oom = 1; break; }
                if (!added) continue;
                if (hop + 1 >= min_hops && out_n < max_out) out_ids[out_n++] = m;
                if (nn < max_nodes) next[nn++] = m;
            }
        }
        gv_free(ids);
        if (oom) goto out;
        uint64_t *tmp = frontier; frontier = next; next = tmp;
        fn = nn;
    }
    rc = (int)out_n;

out:
    gv_free(frontier);
    gv_free(next);
    gv_free(nstart);
    gv_free(ncount);
    idset_free(&visited);
    return rc;
}

typedef struct {
    GV_GraphNeighborFn fetch;
    void              *ctx;
} SingleFetchAdapter;

/** @brief Batch adapter that calls a single-node fetch per node into one growable buffer. */
static int single_fetch_batch(const uint64_t *nodes, size_t n, size_t max_per_node,
                              uint64_t **ids_out, size_t *start, size_t *count, void *vctx) {
    SingleFetchAdapter *a = (SingleFetchAdapter *)vctx;
    size_t cap = max_per_node < 64 ? 64 : max_per_node;
    size_t used = 0;
    uint64_t *buf = (uint64_t *)gv_alloc(cap * sizeof(uint64_t));
    if (!buf) return -1;
    for (size_t i = 0; i < n; i++) {
        if (cap - used < max_per_node) {
            size_t ncap = cap * 2;
            while (ncap - used < max_per_node) ncap *= 2;
            uint64_t *nb = (uint64_t *)gv_realloc(buf, ncap * sizeof(uint64_t));
            if (!nb) { gv_free(buf); return -1; }
            buf = nb;
            cap = ncap;
        }
        int got = a->fetch(nodes[i], buf + used, max_per_node, a->ctx);
        start[i] = used;
        count[i] = got > 0 ? (size_t)got : 0;
        if (count[i] > max_per_node) count[i] = max_per_node;
        used += count[i];
    }
    *ids_out = buf;
    return 0;
}

int graph_dist_khop_multi(GV_GraphNeighborFn fetch, void *fetch_ctx,
                          size_t max_nodes, const uint64_t *starts, size_t n_starts,
                          size_t k, size_t min_hops,
                          uint64_t *out_ids, size_t max_out) {
    if (!fetch) return -1;
    SingleFetchAdapter a = { fetch, fetch_ctx };
    return graph_dist_khop_multi_batch(single_fetch_batch, &a, max_nodes, starts, n_starts,
                                       k, min_hops, out_ids, max_out);
}

int graph_dist_khop_fetch(GV_GraphNeighborFn fetch, void *fetch_ctx,
                          size_t max_nodes, uint64_t start, size_t k,
                          size_t min_hops, uint64_t *out_ids, size_t max_out) {
    return graph_dist_khop_multi(fetch, fetch_ctx, max_nodes, &start, 1,
                                 k, min_hops, out_ids, max_out);
}

typedef struct {
    GV_GraphDB *const  *parts;
    size_t              nparts;
    GV_GraphPlacementFn place;
    void               *place_ctx;
    const char         *predicate;
} LocalFetchCtx;

/** @brief Neighbour fetch that routes to a local partition array by placement. */
static int local_fetch(uint64_t node_id, uint64_t *out, size_t max, void *ctx) {
    LocalFetchCtx *c = (LocalFetchCtx *)ctx;
    uint32_t p = c->place ? c->place(node_id, c->nparts, c->place_ctx)
                          : default_placement(node_id, c->nparts, NULL);
    if (p >= c->nparts || !c->parts[p]) return 0;
    return graph_get_out_neighbors_typed(c->parts[p], node_id, c->predicate, out, max);
}

int graph_dist_khop(GV_GraphDB *const *parts, size_t nparts,
                    GV_GraphPlacementFn place, void *place_ctx,
                    uint64_t start, size_t k, const char *predicate,
                    uint64_t *out_ids, size_t max_out) {
    if (!parts || nparts == 0) return -1;

    size_t total = 0;
    for (size_t i = 0; i < nparts; i++) {
        if (parts[i]) total += graph_node_count(parts[i]);
    }

    LocalFetchCtx c = { parts, nparts, place, place_ctx, predicate };
    return graph_dist_khop_fetch(local_fetch, &c, total ? total : 16,
                                 start, k, 0, out_ids, max_out);
}
