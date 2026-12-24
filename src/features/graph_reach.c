/**
 * @file graph_reach.c
 * @brief Level by level search over adjacency: visited-id set, k-hop reachability and shortest path by hops.
 */
#define _POSIX_C_SOURCE 200112L

#include "features/graph_db_internal.h"
#include "core/memory.h"
#include "core/utils.h"

#include <string.h>

#define SEEN_SLOTS 64u
#define SEEN_BITMAP_COST 4u

int gdb_seen_init(GV_GdbSeen *s, uint64_t limit, size_t expect) {
    size_t cap = SEEN_SLOTS;
    while (cap < expect * 2) cap *= 2;
    *s = (GV_GdbSeen){.cap = cap, .limit = limit};
    s->slots = (uint64_t *)gv_calloc(cap, sizeof(uint64_t));
    return s->slots ? 0 : -1;
}

void gdb_seen_free(GV_GdbSeen *s) {
    gv_free(s->slots);
    gv_free(s->bits);
    memset(s, 0, sizeof(*s));
}

/** @brief Slot of the nonzero @p id in a table of @p cap slots, or the empty slot where it belongs. */
static inline size_t seen_slot(const uint64_t *slots, size_t cap, uint64_t id) {
    size_t h = (size_t)gv_mix64(id) & (cap - 1);
    while (slots[h] != 0 && slots[h] != id) h = (h + 1) & (cap - 1);
    return h;
}

int gdb_seen_has(const GV_GdbSeen *s, uint64_t id) {
    if (s->bits && id < s->limit) return (int)(s->bits[id >> 6] >> (id & 63) & 1u);
    return id == 0 ? s->zero : s->slots[seen_slot(s->slots, s->cap, id)] == id;
}

/** @brief Double the table, or move ids below the limit to a bitmap once that costs little more; 0 or -1. */
static int seen_grow(GV_GdbSeen *s) {
    size_t cap = s->cap * 2;
    uint64_t *slots = (uint64_t *)gv_calloc(cap, sizeof(uint64_t));
    if (!slots) return -1;
    if (!s->bits && s->limit / 64 < (uint64_t)cap * SEEN_BITMAP_COST) {
        s->bits = (uint64_t *)gv_calloc((size_t)(s->limit / 64) + 1, sizeof(uint64_t));
        if (s->bits && s->zero && s->limit > 0) s->bits[0] |= 1u;
    }
    s->count = 0;
    for (size_t i = 0; i < s->cap; i++) {
        uint64_t id = s->slots[i];
        if (id == 0) continue;
        if (s->bits && id < s->limit) {
            s->bits[id >> 6] |= (uint64_t)1 << (id & 63);
        } else {
            slots[seen_slot(slots, cap, id)] = id;
            s->count++;
        }
    }
    gv_free(s->slots);
    s->slots = slots;
    s->cap = cap;
    return 0;
}

int gdb_seen_add(GV_GdbSeen *s, uint64_t id) {
    if (s->bits && id < s->limit) {
        uint64_t *w = &s->bits[id >> 6], m = (uint64_t)1 << (id & 63);
        int fresh = (*w & m) == 0;
        *w |= m;
        return fresh;
    }
    if (id == 0) {
        int fresh = !s->zero;
        s->zero = 1;
        return fresh;
    }
    size_t h = seen_slot(s->slots, s->cap, id);
    if (s->slots[h] == id) return 0;
    s->slots[h] = id;
    return ++s->count * 2 > s->cap && seen_grow(s) != 0 ? -1 : 1;
}

size_t gdb_seen_collect(GV_GdbSeen *s, const GV_GraphEdgeRef *refs, size_t n, uint64_t *out, size_t count, size_t max) {
    for (size_t i = 0; i < n && count < max; i++)
        if (gdb_seen_add(s, refs[i].neighbor_id) == 1) out[count++] = refs[i].neighbor_id;
    return count;
}

int gdb_reach_init(GV_GdbReach *r, const GV_GraphDB *g, uint64_t start, uint64_t *out, size_t max, int parents) {
    memset(r, 0, sizeof(*r));
    r->ids = out;
    r->cap = max;
    r->fixed = out != NULL;
    if (!out) {
        r->cap = 256;
        r->ids = (uint64_t *)gv_alloc(r->cap * sizeof(uint64_t));
        r->parent = parents ? (size_t *)gv_alloc(r->cap * sizeof(size_t)) : NULL;
    }
    if (!r->ids || (parents && !r->parent) || gdb_seen_init(&r->seen, g->next_node_id, 0) != 0) {
        gdb_reach_free(r);
        return -1;
    }
    if (r->cap > 0) {
        r->ids[0] = start;
        if (r->parent) r->parent[0] = 0;
        r->count = r->level_end = 1;
    }
    (void)gdb_seen_add(&r->seen, start);
    return 0;
}

void gdb_reach_free(GV_GdbReach *r) {
    if (!r->fixed) gv_free(r->ids);
    gv_free(r->parent);
    gdb_seen_free(&r->seen);
    memset(r, 0, sizeof(*r));
}

/** @brief Room for @p n more ids: 1, 0 when the caller's array is too small for all of them, or -1. */
static int reach_reserve(GV_GdbReach *r, size_t n) {
    if (n <= r->cap - r->count) return 1;
    if (r->fixed) return 0;
    size_t cap = r->cap * 2;
    while (cap - r->count < n) cap *= 2;
    uint64_t *ids = (uint64_t *)gv_realloc(r->ids, cap * sizeof(uint64_t));
    if (ids) r->ids = ids;
    size_t *parent = ids && r->parent ? (size_t *)gv_realloc(r->parent, cap * sizeof(size_t)) : NULL;
    if (parent) r->parent = parent;
    if (!ids || (r->parent && !parent)) return -1;
    r->cap = cap;
    return 1;
}

/** @brief Append the unseen neighbours among @p n refs of the node in slot @p from; 0, 1 when full, or -1. */
static int reach_refs(GV_GdbReach *r, const GV_GraphEdgeRef *refs, size_t n, size_t from) {
    int room = reach_reserve(r, n);
    if (room < 0) return -1;
    size_t k = 0;
    while (k < n) {
        if (room && r->seen.bits) {
            uint64_t *bits = r->seen.bits, limit = r->seen.limit, *ids = r->ids;
            size_t *parent = r->parent, count = r->count;
            for (; k < n && refs[k].neighbor_id < limit; k++) {
                uint64_t id = refs[k].neighbor_id, w = bits[id >> 6];
                bits[id >> 6] = w | (uint64_t)1 << (id & 63);
                ids[count] = id;
                if (parent) parent[count] = from;
                count += (size_t)(~(w >> (id & 63)) & 1u);
            }
            r->count = count;
            if (k == n) break;
        }
        uint64_t id = refs[k++].neighbor_id;
        int fresh = gdb_seen_add(&r->seen, id);
        if (fresh < 0) return -1;
        if (!fresh) continue;
        if (r->count == r->cap) return 1;
        r->ids[r->count] = id;
        if (r->parent) r->parent[r->count] = from;
        r->count++;
    }
    return r->fixed && r->count == r->cap;
}

int gdb_reach_level(const GV_GraphDB *g, GV_GdbReach *r, int dirs, const GV_GdbSeen *stop, size_t *hit) {
    size_t lo = r->level, hi = r->level_end;
    GV_GdbAdj adj[GV_GDB_ADJ_BLOCK];
    for (size_t at = lo; at < hi; at += GV_GDB_ADJ_BLOCK) {
        size_t n = hi - at < GV_GDB_ADJ_BLOCK ? hi - at : GV_GDB_ADJ_BLOCK, before = r->count;
        gdb_node_adj_block(g, r->ids + at, n, adj);
        for (size_t i = 0; i < n; i++) {
            int rc = dirs & GV_GDB_OUT ? reach_refs(r, adj[i].out, adj[i].out_count, at + i) : 0;
            if (rc == 0 && (dirs & GV_GDB_IN)) rc = reach_refs(r, adj[i].in, adj[i].in_count, at + i);
            if (rc != 0) return rc;
        }
        for (size_t i = before; stop && i < r->count; i++)
            if (gdb_seen_has(stop, r->ids[i]) && gdb_adj_of(g, r->ids[i], &adj[0])) {
                *hit = i;
                return 2;
            }
    }
    r->level = hi;
    r->level_end = r->count;
    return 0;
}

int gdb_reach_run(const GV_GraphDB *g, GV_GdbReach *r, int dirs, size_t max_depth) {
    for (size_t d = 0; d < max_depth && r->level < r->level_end; d++) {
        int rc = gdb_reach_level(g, r, dirs, NULL, NULL);
        if (rc != 0) return rc < 0 ? -1 : 0;
    }
    return 0;
}

int graph_bfs(const GV_GraphDB *g, uint64_t start, size_t max_depth, uint64_t *out_ids, size_t max_count) {
    if (!g || !out_ids) return -1;
    graph_read_lock(g);
    GV_GdbAdj adj;
    GV_GdbReach r;
    int n = -1;
    if (gdb_node_adj(g, start, &adj) == 0 && gdb_reach_init(&r, g, start, out_ids, max_count, 0) == 0) {
        if (max_count <= 1 || gdb_reach_run(g, &r, GV_GDB_OUT | GV_GDB_IN, max_depth) == 0) n = (int)r.count;
        gdb_reach_free(&r);
    }
    graph_read_unlock(g);
    return n;
}

/** @brief Slot of @p id, looked for in the last level first; SIZE_MAX when the search did not reach it. */
static size_t reach_slot(const GV_GdbReach *r, uint64_t id) {
    for (size_t i = r->level; i < r->count; i++) if (r->ids[i] == id) return i;
    for (size_t i = 0; i < r->level; i++) if (r->ids[i] == id) return i;
    return SIZE_MAX;
}

/** @brief Join the two searches at slot @p sa of @p a and @p sb of @p b into @p out; -1 when it has no room. */
static int hops_join(const GV_GdbReach *a, size_t sa, const GV_GdbReach *b, size_t sb, uint64_t *out, size_t max) {
    size_t n = 1, tail = 0;
    if (sa == SIZE_MAX || sb == SIZE_MAX) return -1;
    for (size_t s = sa; s != 0; s = a->parent[s]) n++;
    for (size_t s = sb; s != 0; s = b->parent[s]) tail++;
    if (n + tail > max) return -1;
    size_t i = n;
    for (size_t s = sa;; s = a->parent[s]) {
        out[--i] = a->ids[s];
        if (s == 0) break;
    }
    for (size_t s = sb; s != 0; n++) {
        s = b->parent[s];
        out[n] = b->ids[s];
    }
    return (int)n;
}

int graph_shortest_path_hops(const GV_GraphDB *g, uint64_t from, uint64_t to, uint64_t *path_ids, size_t max_len) {
    if (!g || !path_ids || max_len == 0) return -1;
    graph_read_lock(g);
    GV_GdbAdj adj;
    GV_GdbReach s[2] = {{0}, {0}};
    int rc = -1;
    if (gdb_node_adj(g, from, &adj) != 0 || gdb_node_adj(g, to, &adj) != 0) {
        graph_read_unlock(g);
        return -1;
    }
    if (from == to) {
        path_ids[0] = from;
        rc = 1;
    } else if (gdb_reach_init(&s[0], g, from, NULL, 0, 1) == 0 && gdb_reach_init(&s[1], g, to, NULL, 0, 1) == 0) {
        for (size_t hops = 1; hops < max_len; hops++) {
            size_t w[2] = {s[0].level_end - s[0].level, s[1].level_end - s[1].level}, hit = 0;
            if (w[0] == 0 || w[1] == 0) break;
            int side = w[1] < w[0];
            int st = gdb_reach_level(g, &s[side], GV_GDB_OUT | GV_GDB_IN, &s[!side].seen, &hit);
            if (st == 0) continue;
            if (st == 2) {
                size_t other = reach_slot(&s[!side], s[side].ids[hit]);
                rc = hops_join(&s[0], side ? other : hit, &s[1], side ? hit : other, path_ids, max_len);
            }
            break;
        }
    }
    gdb_reach_free(&s[0]);
    gdb_reach_free(&s[1]);
    graph_read_unlock(g);
    return rc;
}
