/**
 * @file graph_interval.c
 * @brief Reads of a graph as it was: edges filtered by when they held and when they were recorded.
 */
#include "features/graph_db_internal.h"

/** @brief Bound @p key of an edge, or @p none when it has no such int64 property. */
static int64_t edge_bound(const GV_GraphDB *g, uint64_t edge_id, const char *key, int64_t none) {
    GV_PropValue v = gv_prop_null();
    return gdb_get_prop(g, 1, edge_id, key, &v) && v.type == GV_PROP_INT64 ? v.as.i : none;
}

/** @brief Whether @p at lies before the end @p key of an edge; an edge without that end never ends. */
static int ends_after(const GV_GraphDB *g, uint64_t id, const char *key, int64_t at) {
    int64_t end = edge_bound(g, id, key, GV_GRAPH_TIME_MAX);
    return end == GV_GRAPH_TIME_MAX || end > at;
}

/** @brief Whether the edge held at @p at. */
static int edge_holds(const GV_GraphDB *g, uint64_t id, GV_GraphAsOf at) {
    return edge_bound(g, id, "valid_from", GV_GRAPH_TIME_MIN) <= at.valid && ends_after(g, id, "valid_to", at.valid) &&
           edge_bound(g, id, "recorded_from", GV_GRAPH_TIME_MIN) <= at.recorded &&
           ends_after(g, id, "recorded_to", at.recorded);
}

int graph_get_edge_interval(const GV_GraphDB *g, uint64_t edge_id, GV_GraphInterval *out) {
    if (!g || !out) return -1;
    graph_read_lock(g);
    int rc = gdb_edge_tag(g, edge_id).label == GV_GDB_NO_LABEL ? -1 : 0;
    if (rc == 0)
        *out = (GV_GraphInterval){edge_bound(g, edge_id, "valid_from", GV_GRAPH_TIME_MIN),
                                  edge_bound(g, edge_id, "valid_to", GV_GRAPH_TIME_MAX),
                                  edge_bound(g, edge_id, "recorded_from", GV_GRAPH_TIME_MIN),
                                  edge_bound(g, edge_id, "recorded_to", GV_GRAPH_TIME_MAX)};
    graph_read_unlock(g);
    return rc;
}

/** An edge filter: its label number, whether one is asked for, and the time. */
typedef struct {
    uint32_t label;
    int typed;
    GV_GraphAsOf at;
} AsOf;

static AsOf as_of(const GV_GraphDB *g, const char *label, GV_GraphAsOf at) {
    return (AsOf){label ? gdb_label_number(g, label) : GV_GDB_NO_LABEL, label != NULL, at};
}

/** @brief Whether ref @p i of a list passes the filter. */
static int ref_holds(const GV_GraphDB *g, const AsOf *f, const GV_GraphEdgeRef *refs, const GV_GdbEdgeTag *tags, size_t i) {
    if (f->typed && (tags ? tags[i] : gdb_edge_tag(g, refs[i].edge_id)).label != f->label) return 0;
    return edge_holds(g, refs[i].edge_id, f->at);
}

int graph_get_neighbors_as_of(const GV_GraphDB *g, uint64_t node_id, int dirs, const char *label, GV_GraphAsOf at,
                              uint64_t *out_ids, uint64_t *out_edges, size_t max_count) {
    if (!g || !out_ids) return -1;
    graph_read_lock(g);
    GV_GdbAdj adj;
    int n = gdb_node_adj(g, node_id, &adj) == 0 ? 0 : -1;
    AsOf f = as_of(g, label, at);
    for (int in = 0; n >= 0 && in < 2; in++) {
        if (!(dirs & (in ? GV_GRAPH_IN : GV_GRAPH_OUT)) || (f.typed && f.label == GV_GDB_NO_LABEL)) continue;
        const GV_GraphEdgeRef *refs = in ? adj.in : adj.out;
        size_t count = in ? adj.in_count : adj.out_count;
        for (size_t i = 0; i < count && (size_t)n < max_count; i++) {
            if (!ref_holds(g, &f, refs, in ? adj.in_tag : adj.out_tag, i)) continue;
            if (out_edges) out_edges[n] = refs[i].edge_id;
            out_ids[n++] = refs[i].neighbor_id;
        }
    }
    graph_read_unlock(g);
    return n;
}

int graph_bfs_as_of(const GV_GraphDB *g, uint64_t start, int dirs, const char *label, size_t max_depth, GV_GraphAsOf at,
                    uint64_t *out_ids, size_t max_count) {
    if (!g || !out_ids) return -1;
    graph_read_lock(g);
    GV_GdbAdj adj;
    GV_GdbSeen seen = {0};
    AsOf f = as_of(g, label, at);
    size_t n = 0, from = 0, to = 1;
    int rc = gdb_node_adj(g, start, &adj) == 0 && gdb_seen_init(&seen, g->next_node_id, 64) == 0 ? 0 : -1;
    if (rc != 0 || max_count == 0) goto done;
    out_ids[n++] = start;
    if (gdb_seen_add(&seen, start) < 0) rc = -1;
    for (size_t d = 0; rc == 0 && d < max_depth && from < to && n < max_count; d++, from = to, to = n)
        for (size_t k = from; rc == 0 && k < to; k++) {
            if (gdb_node_adj(g, out_ids[k], &adj) != 0) continue;
            for (int in = 0; in < 2; in++) {
                if (!(dirs & (in ? GV_GRAPH_IN : GV_GRAPH_OUT))) continue;
                const GV_GraphEdgeRef *refs = in ? adj.in : adj.out;
                size_t count = in ? adj.in_count : adj.out_count;
                for (size_t i = 0; rc == 0 && i < count && n < max_count; i++) {
                    if (gdb_seen_has(&seen, refs[i].neighbor_id) || !ref_holds(g, &f, refs, in ? adj.in_tag : adj.out_tag, i)) continue;
                    if (gdb_seen_add(&seen, refs[i].neighbor_id) < 0) rc = -1;
                    else out_ids[n++] = refs[i].neighbor_id;
                }
            }
        }
done:
    gdb_seen_free(&seen);
    graph_read_unlock(g);
    return rc == 0 ? (int)n : -1;
}
