/**
 * @file test_graph_paged.c
 * @brief Mapped graph snapshots: round trips, damage, old versions, changes and readers over records not loaded yet.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "core/utils.h"
#include "features/graph_db.h"
#include "features/graph_db_internal.h"
#include "features/knowledge_graph.h"
#include "storage/page_file.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                               \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);     \
            return -1;                                                  \
        }                                                               \
    } while (0)

#define N 600
#define DEG 4

/** Node ids are sparse (3 * i + 1) and inserted out of order, so the file has to sort them. */
static uint64_t nid(int i) {
    return (uint64_t)i * 3 + 1;
}

static GV_GraphDB *build(void) {
    GV_GraphDB *g = graph_create(NULL);
    for (int k = 0; k < N; k++) {
        int i = (k * 7 + 3) % N;
        char v[32];
        snprintf(v, sizeof(v), "name-%d", i);
        if (graph_add_node_with_id(g, nid(i), i % 2 ? "Odd" : "Even") == 0) return NULL;
        if (i % 5 == 0 && graph_set_node_prop(g, nid(i), "name", v) != 0) return NULL;
        if (i % 5 == 0 && graph_set_node_prop_int64(g, nid(i), "rank", i) != 0) return NULL;
        if (i % 9 == 0 && graph_node_add_label(g, nid(i), "Ninth") != 0) return NULL;
    }
    for (int k = 0; k < N * DEG; k++) {
        int i = k % N;
        uint64_t e = graph_add_edge(g, nid(i), nid((i * 11 + k / N * 17 + 1) % N), k % 3 ? "KNOWS" : "OWNS",
                                    1.0f + (float)(k % 7));
        if (e == 0 || (k % 8 == 0 && graph_set_edge_prop(g, e, "since", "2020") != 0)) return NULL;
        if (k % 16 == 0 && graph_edge_add_label(g, e, "STRONG") != 0) return NULL;
    }
    for (int k = 5; k < N * DEG; k += 50)
        if (graph_remove_edge(g, (uint64_t)k) != 0) return NULL;
    return g;
}

static int same_props(const GV_GraphProp *a, const GV_GraphProp *b) {
    size_t n = 0, m = 0;
    for (const GV_GraphProp *q = b; q; q = q->next) m++;
    for (; a; a = a->next, n++) {
        const GV_GraphProp *q = b;
        while (q && strcmp(q->key, a->key) != 0) q = q->next;
        if (!q || q->value.type != a->value.type || gv_prop_compare(a->value, q->value) != 0) return 0;
    }
    return n == m;
}

static int same_labels(char *const *a, size_t na, char *const *b, size_t nb) {
    if (na != nb) return 0;
    for (size_t i = 0; i < na; i++)
        if (strcmp(a[i], b[i]) != 0) return 0;
    return 1;
}

static int same_node(const GV_GraphNode *a, const GV_GraphNode *b) {
    if (!a || !b) return a == b;
    return a->node_id == b->node_id && strcmp(a->label, b->label) == 0 &&
           same_labels(a->labels, a->label_count, b->labels, b->label_count) &&
           same_props(a->properties, b->properties) && a->prop_count == b->prop_count &&
           a->out_count == b->out_count && a->in_count == b->in_count &&
           (a->out_count == 0 || memcmp(a->out_edges, b->out_edges, a->out_count * sizeof(GV_GraphEdgeRef)) == 0) &&
           (a->in_count == 0 || memcmp(a->in_edges, b->in_edges, a->in_count * sizeof(GV_GraphEdgeRef)) == 0);
}

static int same_edge(const GV_GraphEdge *a, const GV_GraphEdge *b) {
    if (!a || !b) return a == b;
    return a->edge_id == b->edge_id && a->source_id == b->source_id && a->target_id == b->target_id &&
           a->weight == b->weight && strcmp(a->label, b->label) == 0 &&
           same_labels(a->labels, a->label_count, b->labels, b->label_count) && same_props(a->properties, b->properties);
}

/** Compare every record of two graphs; @p step 1 loads everything, larger steps leave records in the file. */
static int same_graph(const GV_GraphDB *a, const GV_GraphDB *b, uint64_t step) {
    if (graph_node_count(a) != graph_node_count(b) || graph_edge_count(a) != graph_edge_count(b)) return 0;
    for (uint64_t id = 0; id < (uint64_t)N * 3 + 60; id += step)
        if (!same_node(graph_get_node(a, id), graph_get_node(b, id))) return 0;
    for (uint64_t id = 0; id < (uint64_t)N * DEG + 60; id += step)
        if (!same_edge(graph_get_edge(a, id), graph_get_edge(b, id))) return 0;
    static const char *const labels[] = {"Odd", "Even", "Ninth", "New", "none"};
    for (size_t i = 0; i < 5; i++) {
        uint64_t x[N + 64], y[N + 64];
        int n = graph_find_nodes_by_label(a, labels[i], x, N + 64);
        if (n != graph_find_nodes_by_label(b, labels[i], y, N + 64) || (n > 0 && memcmp(x, y, (size_t)n * 8) != 0))
            return 0;
    }
    return 1;
}

/** Adjacency, labels and traversals agree; these reads leave records in the file. */
static int same_reads(const GV_GraphDB *a, const GV_GraphDB *b) {
    static const char *const preds[] = {NULL, "KNOWS", "OWNS", "LINK", "none"};
    int (*const lists[])(const GV_GraphDB *, uint64_t, uint64_t *, size_t) = {
        graph_get_edges_out, graph_get_edges_in, graph_get_neighbors};
    uint64_t x[N + 64], y[N + 64];
    for (uint64_t id = 0; id < (uint64_t)N * 3 + 60; id++) {
        for (size_t i = 0; i < 8; i++) {
            int n = i < 5 ? graph_get_out_neighbors_typed(a, id, preds[i], x, 64) : lists[i - 5](a, id, x, 64);
            int m = i < 5 ? graph_get_out_neighbors_typed(b, id, preds[i], y, 64) : lists[i - 5](b, id, y, 64);
            if (n != m || (n > 0 && memcmp(x, y, (size_t)n * 8) != 0)) return 0;
        }
        if (graph_degree(a, id) != graph_degree(b, id) || graph_in_degree(a, id) != graph_in_degree(b, id) ||
            graph_out_degree(a, id) != graph_out_degree(b, id) ||
            graph_clustering_coefficient(a, id) != graph_clustering_coefficient(b, id))
            return 0;
    }
    for (int i = 0; i < 20; i++) {
        int n = graph_bfs(a, nid(i), 3, x, N + 64);
        if (n != graph_bfs(b, nid(i), 3, y, N + 64) || n < 1 || memcmp(x, y, (size_t)n * 8) != 0) return 0;
        n = graph_dfs(a, nid(i), 3, x, N + 64);
        if (n != graph_dfs(b, nid(i), 3, y, N + 64) || n < 1 || memcmp(x, y, (size_t)n * 8) != 0) return 0;
    }
    return 1;
}

static int id_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint32_t file_version(const char *path) {
    unsigned char h[8] = {0};
    FILE *f = fopen(path, "rb");
    if (!f || fread(h, 1, 8, f) != 8) return 0;
    fclose(f);
    return gv_get_u32(h + 4);
}

/** The same edits on any graph: grow, shrink and remove around records that may still be in the file. */
static int mutate(GV_GraphDB *g) {
    for (int i = 0; i < 20; i++) {
        if (graph_add_node_with_id(g, (uint64_t)N * 3 + 1 + (uint64_t)i, i % 2 ? "New" : "Even") == 0) return -1;
        if (graph_add_edge(g, nid(i * 3), (uint64_t)N * 3 + 1 + (uint64_t)i, "LINK", 2.0f) == 0) return -1;
        if (graph_add_edge(g, nid(i * 3), nid(i * 5), "LINK", 2.0f) == 0) return -1;
    }
    for (int i = 100; i < 120; i++)
        if (graph_remove_node(g, nid(i)) != 0 || graph_get_node(g, nid(i)) != NULL) return -1;
    for (uint64_t e = 1501; e < 1600; e += 7) {
        int had = graph_get_edge(g, e) != NULL;
        if ((graph_remove_edge(g, e) == 0) != had || graph_get_edge(g, e) != NULL) return -1;
        if (graph_remove_edge(g, e) == 0) return -1;
    }
    if (graph_add_node_with_id(g, nid(7), "Dup") != 0) return -1;
    if (graph_add_node_with_id(g, nid(110), "New") == 0) return -1;
    if (graph_set_node_prop(g, nid(25), "name", "changed") != 0) return -1;
    if (graph_node_add_label(g, nid(26), "New") != 0) return -1;
    if (graph_node_remove_label(g, nid(9), "Ninth") != 0) return -1;
    return 0;
}

static int test_roundtrip(void) {
    static const char *const maps[] = {"1", "0"};
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4", ".gvg");
    for (size_t m = 0; m < 2; m++) {
        gv_test_setenv("GV_SNAPSHOT_MMAP", maps[m]);
        gv_test_remove_db(path);
        GV_GraphDB *want = build();
        ASSERT(want && graph_save(want, path) == 0 && file_version(path) == 5, "save v5");
        GV_GraphDB *g = graph_load(path);
        ASSERT(g && same_reads(want, g), "reads without loading");
        ASSERT(same_graph(want, g, 7) && same_reads(want, g), "reads over a partly loaded graph");
        ASSERT(same_graph(want, g, 1) && same_reads(want, g), "all records survive");
        graph_destroy(g);

        for (uint64_t step = 1; step < 40; step += 12) {
            g = graph_load(path);
            ASSERT(g && same_graph(want, g, step), "partly loaded graph");
            ASSERT(graph_save(g, path) == 0, "save a partly loaded graph over its own file");
            ASSERT(same_graph(want, g, 1), "still served from the replaced file");
            graph_destroy(g);
        }

        g = graph_load(path);
        uint64_t a[N], b[N];
        ASSERT(g && graph_get_node(g, nid(4)) && graph_get_all_node_ids(g, a, N) == N, "ids of loaded and unloaded nodes");
        ASSERT(graph_get_all_node_ids(want, b, N) == N, "ids");
        qsort(a, N, 8, id_cmp);
        qsort(b, N, 8, id_cmp);
        ASSERT(memcmp(a, b, sizeof(a)) == 0, "same id set");
        ASSERT(graph_find_nodes_by_prop(g, "rank", gv_prop_int64(100), gv_prop_int64(199), a, N) == 20, "property scan");
        graph_destroy(g);

        g = graph_load(path);
        ASSERT(g && graph_index_node_prop(g, "rank") == 0 &&
               graph_find_nodes_by_prop(g, "rank", gv_prop_int64(100), gv_prop_int64(199), a, N) == 20, "property index");
        graph_destroy(g);
        g = graph_load(path);
        ASSERT(g && graph_wal_attach(g, path) == 0 && mutate(g) == 0 && mutate(want) == 0, "edit mapped and plain graphs");
        ASSERT(same_reads(want, g), "reads see the edits");
        ASSERT(same_graph(want, g, 1), "edits agree");
        graph_destroy(g);

        g = graph_load(path);
        ASSERT(g && same_graph(want, g, 1), "log replays over the mapped records");
        ASSERT(graph_save(g, path) == 0, "checkpoint");
        graph_destroy(g);
        g = graph_load(path);
        ASSERT(g && same_graph(want, g, 1), "checkpointed edits");
        graph_destroy(g);
        graph_destroy(want);
    }
    gv_test_setenv("GV_SNAPSHOT_MMAP", "1");
    gv_test_remove_db(path);
    GV_GraphDB *empty = graph_create(NULL);
    ASSERT(graph_save(empty, path) == 0, "save empty");
    graph_destroy(empty);
    empty = graph_load(path);
    ASSERT(empty && graph_node_count(empty) == 0 && graph_get_node(empty, 1) == NULL, "empty graph");
    ASSERT(graph_add_node(empty, "First") == 1, "first node of an empty snapshot");
    graph_destroy(empty);
    gv_test_remove_db(path);
    return 0;
}

static int test_damage(void) {
    static const char *const eager[] = {"32", "0"};
    char path[512], bad[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4d", ".gvg");
    gv_test_make_temp_path(bad, sizeof(bad), "gv_g4b", ".gvg");
    gv_test_remove_db(path);
    gv_test_remove_db(bad);
    GV_GraphDB *g = build();
    ASSERT(g && graph_save(g, path) == 0, "save");
    graph_destroy(g);
    size_t n;
    unsigned char *d = gv_test_read_file(path, &n);
    ASSERT(d, "read");
    for (size_t m = 0; m < 2; m++) {
        gv_test_setenv("GV_SNAPSHOT_EAGER_MB", eager[m]);
        for (size_t at = m; at < n; at += 997) {
            d[at] ^= 0x10;
            ASSERT(gv_test_write_file(bad, d, n) == 0, "write");
            d[at] ^= 0x10;
            ASSERT(graph_load(bad) == NULL, "damage anywhere is refused at open");
        }
    }
    gv_test_setenv("GV_SNAPSHOT_EAGER_MB", "32");
    free(d);
    gv_test_remove_db(path);
    gv_test_remove_db(bad);
    return 0;
}

/** Write a version 3 file by hand: two nodes with a property and an extra label, one edge. */
static int write_v3(const char *path) {
    FILE *f = fopen(path, "wb");
    int bad = !f || fwrite("GVGR", 1, 4, f) != 4 || write_u32(f, 3) || write_u64(f, 2) || write_u64(f, 1) ||
              write_u64(f, 9) || write_u64(f, 6);
    bad = bad || write_u64(f, 8) || write_string(f, "Person") || write_u32(f, 1) || write_string(f, "name") ||
          write_u8(f, GV_PROP_STRING) || write_string(f, "Ada") || write_u32(f, 1) || write_string(f, "Pilot");
    bad = bad || write_u64(f, 2) || write_string(f, "City") || write_u32(f, 0) || write_u32(f, 0);
    bad = bad || write_u64(f, 5) || write_u64(f, 8) || write_u64(f, 2) || write_string(f, "LIVES") ||
          write_f32(f, 0.5f) || write_u32(f, 0) || write_u32(f, 0) || write_u32(f, 0);
    return (f && fclose(f) != 0) || bad ? -1 : 0;
}

static int check_v3(const GV_GraphDB *g) {
    const GV_GraphNode *a = g ? graph_get_node(g, 8) : NULL;
    const GV_GraphEdge *e = g ? graph_get_edge(g, 5) : NULL;
    return a && e && a->label_count == 2 && strcmp(a->labels[1], "Pilot") == 0 && a->out_count == 1 &&
           a->out_edges[0].neighbor_id == 2 && strcmp(a->properties->value.as.s, "Ada") == 0 && e->weight == 0.5f &&
           graph_get_node(g, 2)->in_count == 1;
}

static int test_old_version(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g3", ".gvg");
    gv_test_remove_db(path);
    ASSERT(write_v3(path) == 0, "write v3");
    GV_GraphDB *g = graph_load(path);
    ASSERT(check_v3(g), "v3 loads");
    ASSERT(graph_save(g, path) == 0 && file_version(path) == 5, "upgrade");
    graph_destroy(g);
    g = graph_load(path);
    ASSERT(check_v3(g) && graph_add_node(g, "Next") == 9 && graph_add_edge(g, 9, 2, "X", 1.0f) == 6, "ids continue");
    graph_destroy(g);
    gv_test_remove_db(path);
    return 0;
}

/** @brief Offset of a version 4 blob holding the properties of @p p and the labels after the first. */
static uint64_t v4_blob(GV_PfWriter *w, const GV_GraphProp *p, char *const *labels, size_t nl) {
    char *repr[8];
    uint32_t n = 0, len = 8;
    if (!p && nl <= 1) return UINT64_MAX;
    for (const GV_GraphProp *q = p; q; q = q->next, n++) {
        repr[n] = gv_prop_to_string(q->value);
        len += 9 + (uint32_t)(strlen(q->key) + strlen(repr[n]));
    }
    for (size_t i = 1; i < nl; i++) len += 4 + (uint32_t)strlen(labels[i]);
    uint64_t at = gv_pfw_section_pos(w);
    gv_pfw_u32(w, len);
    gv_pfw_u32(w, n);
    n = 0;
    for (const GV_GraphProp *q = p; q; q = q->next, n++) {
        uint8_t type = (uint8_t)q->value.type;
        gv_pfw_str(w, q->key);
        gv_pfw_write(w, &type, 1);
        gv_pfw_str(w, repr[n]);
        gv_free(repr[n]);
    }
    gv_pfw_u32(w, nl > 1 ? (uint32_t)nl - 1 : 0);
    for (size_t i = 1; i < nl; i++) gv_pfw_str(w, labels[i]);
    return at;
}

/** What write_v4 gets wrong on purpose. */
static enum { V4_GOOD, V4_ONE_SIDED, V4_UNSORTED } g_v4;

/** @brief Write @p g as version 4: no label and weight next to the adjacency, strings without a final zero byte. */
static int write_v4(const GV_GraphDB *g, const char *path) {
    static const char *const names[] = {"Odd", "Even", "KNOWS", "OWNS", "Ninth"};
    static uint64_t aux[N * DEG + 1];
    GV_PfWriter w;
    FILE *f = fopen(path, "wb");
    if (!f || gv_pfw_open(&w, f) != 0) return -1;
    gv_pfw_begin(&w, 1, 64);
    gv_pfw_write(&w, "GVGR", 4);
    gv_pfw_u32(&w, 4);
    gv_pfw_u64(&w, graph_node_count(g));
    gv_pfw_u64(&w, graph_edge_count(g));
    gv_pfw_u64(&w, nid(N - 1) + 1);
    gv_pfw_u64(&w, (uint64_t)N * DEG + 1);
    for (int pass = 0; pass < 4; pass++) {
        static const uint32_t secs[] = {2, 3, 4, 5};
        uint64_t out = 0, in = 0;
        gv_pfw_begin(&w, secs[pass], 64);
        for (int i = 0; i < N; i++) {
            const GV_GraphNode *n = graph_get_node(g, nid(i));
            size_t n_in = g_v4 == V4_ONE_SIDED && i % 3 == 0 ? 0 : n->in_count;
            if (pass == 0) aux[i] = v4_blob(&w, n->properties, n->labels, n->label_count);
            if (pass == 1) {
                gv_pfw_u64(&w, g_v4 == V4_UNSORTED && i < 2 ? nid(1 - i) : n->node_id);
                gv_pfw_u64(&w, out);
                gv_pfw_u64(&w, in);
                gv_pfw_u32(&w, (uint32_t)n->out_count);
                gv_pfw_u32(&w, (uint32_t)n_in);
                gv_pfw_u32(&w, i % 2 ? 0 : 1);
                gv_pfw_u32(&w, 0);
                gv_pfw_u64(&w, aux[i]);
            }
            out += n->out_count;
            in += n_in;
            if (pass == 2 && n->out_count) gv_pfw_write(&w, n->out_edges, n->out_count * sizeof(GV_GraphEdgeRef));
            if (pass == 3 && n_in) gv_pfw_write(&w, n->in_edges, n_in * sizeof(GV_GraphEdgeRef));
        }
    }
    for (int pass = 0; pass < 2; pass++) {
        gv_pfw_begin(&w, pass ? 7 : 6, 64);
        for (uint64_t id = 1; id <= (uint64_t)N * DEG; id++) {
            const GV_GraphEdge *e = graph_get_edge(g, id);
            if (!e) continue;
            if (!pass) {
                aux[id] = v4_blob(&w, e->properties, e->labels, e->label_count);
                continue;
            }
            gv_pfw_u64(&w, id);
            gv_pfw_u64(&w, e->source_id);
            gv_pfw_u64(&w, e->target_id);
            gv_pfw_u32(&w, e->label[0] == 'K' ? 2 : 3);
            gv_pfw_write(&w, &e->weight, sizeof(float));
            gv_pfw_u64(&w, aux[id]);
        }
    }
    uint64_t count[5];
    gv_pfw_begin(&w, 8, 64);
    for (int l = 0; l < 5; l++) {
        uint64_t ids[N];
        count[l] = (uint64_t)graph_find_nodes_by_label(g, names[l], ids, N);
        gv_pfw_write(&w, ids, count[l] * 8);
    }
    gv_pfw_begin(&w, 9, 64);
    for (uint32_t l = 0; l < 5; l++) {
        if (count[l] == 0) continue;
        gv_pfw_u32(&w, l);
        gv_pfw_u32(&w, 0);
        gv_pfw_u64(&w, count[l]);
    }
    gv_pfw_begin(&w, 10, 8);
    gv_pfw_u32(&w, 5);
    for (int l = 0; l < 5; l++) gv_pfw_str(&w, names[l]);
    int rc = gv_pfw_finish(&w);
    return fclose(f) == 0 ? rc : -1;
}

/** Version 4 files answer alike, are upgraded when saved from any load state, and take edits. */
static int test_v4(void) {
    char path[512], next[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4f", ".gvg");
    gv_test_make_temp_path(next, sizeof(next), "gv_g4n", ".gvg");
    gv_test_remove_db(path);
    gv_test_remove_db(next);
    GV_GraphDB *want = build();
    ASSERT(want && write_v4(want, path) == 0 && file_version(path) == 4, "write v4");
    for (uint64_t step = 1; step < 40; step += 12) {
        GV_GraphDB *g = graph_load(path);
        ASSERT(g && same_reads(want, g), "v4 reads without loading");
        ASSERT(step == 1 || same_graph(want, g, step), "v4 records");
        ASSERT(graph_save(g, next) == 0 && file_version(next) == 5, "v4 is upgraded");
        graph_destroy(g);
        g = graph_load(next);
        ASSERT(g && same_reads(want, g) && same_graph(want, g, 1), "the upgrade is complete");
        graph_destroy(g);
    }
    GV_GraphDB *g = graph_load(path);
    ASSERT(g && mutate(g) == 0 && mutate(want) == 0 && same_reads(want, g) && same_graph(want, g, 1), "v4 takes edits");
    ASSERT(graph_save(g, next) == 0, "save the edits");
    graph_destroy(g);
    g = graph_load(next);
    ASSERT(g && same_graph(want, g, 1) && same_reads(want, g), "edits survive");
    graph_destroy(g);
    graph_destroy(want);
    gv_test_remove_db(path);
    gv_test_remove_db(next);
    return 0;
}

/** Edges that a file lists at their source only are listed at both ends once it is open, and stay so when it is saved. */
static int test_one_sided_file(void) {
    char path[512], next[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g1s", ".gvg");
    gv_test_make_temp_path(next, sizeof(next), "gv_g1n", ".gvg");
    gv_test_remove_db(path);
    gv_test_remove_db(next);
    GV_GraphDB *want = build();
    g_v4 = V4_ONE_SIDED;
    ASSERT(want && write_v4(want, path) == 0, "write");
    g_v4 = V4_GOOD;
    for (int round = 0; round < 2; round++) {
        GV_GraphDB *g = graph_load(round ? next : path);
        ASSERT(g, "load");
        for (int i = 0; i < N; i++) {
            uint64_t a[64], b[64];
            int n = graph_get_edges_in(want, nid(i), a, 64), m = graph_get_edges_in(g, nid(i), b, 64);
            qsort(a, n > 0 ? (size_t)n : 0, 8, id_cmp);
            qsort(b, m > 0 ? (size_t)m : 0, 8, id_cmp);
            ASSERT(n == m && memcmp(a, b, (size_t)n * 8) == 0, "every edge is listed at its target");
            int farthest = (i * 37 + 5) % N;
            uint64_t p[64];
            ASSERT(graph_shortest_path_hops(want, nid(i), nid(farthest), a, 64) == graph_shortest_path_hops(g, nid(i), nid(farthest), p, 64),
                   "path lengths");
        }
        ASSERT(round || graph_save(g, next) == 0, "save");
        graph_destroy(g);
    }
    graph_destroy(want);
    gv_test_remove_db(path);
    gv_test_remove_db(next);
    return 0;
}

/** Files whose checksums are right but whose records are out of order, or whose adjacency names no label, are refused. */
static int test_bad_records(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4r", ".gvg");
    gv_test_remove_db(path);
    GV_GraphDB *g = build();
    g_v4 = V4_UNSORTED;
    int rc = g ? write_v4(g, path) : -1;
    g_v4 = V4_GOOD;
    ASSERT(rc == 0 && graph_load(path) == NULL, "records out of order");
    GV_GdbAdj adj;
    ASSERT(gdb_node_adj(g, nid(3), &adj) == 0 && adj.out_count > 0 && adj.out_tag, "adjacency");
    ((GV_GdbEdgeTag *)(uintptr_t)adj.out_tag)[0].label = 1000;
    ASSERT(graph_save(g, path) == 0 && graph_load(path) == NULL, "an adjacency label past the table");
    graph_destroy(g);
    gv_test_remove_db(path);
    return 0;
}

/** Copying getters agree with the borrowing ones, and own what they return. */
static int check_copies(const GV_GraphDB *g, uint64_t id) {
    char *label = graph_copy_node_label(g, id), *name = graph_copy_node_prop(g, id, "name"), *el = NULL;
    uint64_t s = 0, t = 0;
    float w = 0;
    int i = (int)((id - 1) / 3), bad = !label || !label[0] || (i % 5 == 0) != (name != NULL);
    if (graph_copy_edge(g, id, &s, &t, &w, &el) == 0) bad |= !el || !s || !t || w <= 0;
    gv_free(label);
    gv_free(name);
    gv_free(el);
    return bad;
}

typedef struct { const GV_GraphDB *g; int seed, stop, failed; } Copier;

static void *copy_main(void *arg) {
    Copier *c = arg;
    for (int k = 0; !__atomic_load_n(&c->stop, __ATOMIC_RELAXED); k++) c->failed |= check_copies(c->g, nid((k * 7 + c->seed) % N));
    return NULL;
}

/** Text from the copying getters survives a writer that evicts and changes the records it came from. */
static int test_copies(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g5c", ".gvg");
    gv_test_remove_db(path);
    GV_GraphDB *g = build();
    ASSERT(g && graph_save(g, path) == 0, "save");
    graph_destroy(g);
    g = graph_load(path);
    ASSERT(g && graph_set_record_limit(g, 0) == 0, "load");
    pthread_t th[3];
    Copier c[3];
    for (int t = 0; t < 3; t++) {
        c[t] = (Copier){g, t * 41, 0, 0};
        ASSERT(pthread_create(&th[t], NULL, copy_main, &c[t]) == 0, "thread");
    }
    int bad = 0;
    for (int i = 0; i < 1500; i++) {
        char v[32];
        snprintf(v, sizeof(v), "other-%d", i);
        bad |= graph_set_node_prop(g, nid(i * 5 % N), "name", v) != 0;
        bad |= graph_set_node_prop(g, nid((i * 11 + 1) % N), "seen", v) != 0;
    }
    for (int t = 0; t < 3; t++) {
        __atomic_store_n(&c[t].stop, 1, __ATOMIC_RELAXED);
        pthread_join(th[t], NULL);
        bad |= c[t].failed;
    }
    ASSERT(!bad, "copies under a writer");
    ASSERT(!graph_copy_node_label(g, 2) && !graph_copy_node_prop(g, 2, "name") && !graph_copy_node_prop(g, nid(5), "rank") &&
           !graph_copy_edge_prop(g, 0, "since") && graph_copy_edge(g, 0, NULL, NULL, NULL, NULL) == -1, "nothing to copy");
    ASSERT(graph_copy_edge(g, 1, NULL, NULL, NULL, NULL) == 0, "every output may be left out");
    graph_destroy(g);
    gv_test_remove_db(path);
    return 0;
}

/** Property getters answer the same over records in the file and over entries, without creating entries. */
static int test_property_reads(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4p", ".gvg");
    gv_test_remove_db(path);
    GV_GraphDB *want = build();
    ASSERT(want && graph_save(want, path) == 0, "save");
    GV_GraphDB *g = graph_load(path);
    ASSERT(g, "load");
    for (int i = 0; i < N; i++) {
        const char *a = graph_get_node_prop(want, nid(i), "name"), *b = graph_get_node_prop(g, nid(i), "name");
        ASSERT((a == NULL) == (b == NULL) && (!a || strcmp(a, b) == 0), "node string");
        ASSERT(graph_get_node_prop_int64(g, nid(i), "rank", -1) == (i % 5 ? -1 : i), "node integer");
        ASSERT(graph_get_node_prop(g, nid(i), "rank") == NULL && graph_get_node_prop(g, nid(i), "nam") == NULL, "type and key");
    }
    for (uint64_t e = 0; e <= (uint64_t)N * DEG + 1; e++) {
        const char *a = graph_get_edge_prop(want, e, "since"), *b = graph_get_edge_prop(g, e, "since");
        ASSERT((a == NULL) == (b == NULL) && (!a || strcmp(a, b) == 0), "edge string");
    }
    ASSERT(gdb_live_entries(g, 0, NULL, 0) == 0 && gdb_live_entries(g, 1, NULL, 0) == 0, "nothing was loaded");
    ASSERT(graph_set_node_prop(g, nid(5), "name", "new") == 0 &&
           strcmp(graph_get_node_prop(g, nid(5), "name"), "new") == 0, "an edit wins over the file");
    graph_destroy(g);
    graph_destroy(want);
    gv_test_remove_db(path);
    return 0;
}

static int test_kg_reads_plain(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4k", ".gvg");
    gv_test_remove_db(path);
    GV_GraphDB *g = build();
    ASSERT(g && graph_save(g, path) == 0, "save");
    graph_destroy(g);
    GV_KnowledgeGraph *kg = kg_load(path);
    ASSERT(kg, "knowledge graph opens a plain paged graph");
    uint64_t ids[N];
    ASSERT(kg_all_entity_ids(kg, ids, N) == N, "all entities are visible");
    ASSERT(kg_save(kg, path) == 0 && file_version(path) == 3, "extension sections keep v3");
    kg_destroy(kg);
    g = graph_load(path);
    ASSERT(g && graph_node_count(g) == N, "plain graph reads it back");
    graph_destroy(g);
    gv_test_remove_db(path);
    return 0;
}

typedef struct {
    const GV_GraphDB *g, *want;
    int seed, failed;
} Reader;

static void *reader_main(void *arg) {
    Reader *r = arg;
    for (int k = 0; k < N; k++) {
        int i = (k * 13 + r->seed * 41) % N;
        uint64_t x[64], y[64];
        int n = graph_get_out_neighbors_typed(r->g, nid(i), "KNOWS", x, 64);
        int m = graph_get_out_neighbors_typed(r->want, nid(i), "KNOWS", y, 64);
        if (n != m || (n > 0 && memcmp(x, y, (size_t)n * 8) != 0)) r->failed = 1;
        if (!graph_get_node(r->g, nid((i * 5) % N))) r->failed = 1;
        if (n > 0 && graph_get_edges_out(r->g, nid(i), x, 1) == 1 && !graph_get_edge(r->g, x[0])) r->failed = 1;
        if (k % 200 == 0) {
            uint64_t ids[N + 64];
            if (graph_get_all_node_ids(r->g, ids, N + 64) < N) r->failed = 1;
        }
    }
    return NULL;
}

static int test_concurrent(void) {
    char path[512], other[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4c", ".gvg");
    gv_test_make_temp_path(other, sizeof(other), "gv_g4o", ".gvg");
    gv_test_remove_db(path);
    gv_test_remove_db(other);
    GV_GraphDB *want = build();
    ASSERT(want && graph_save(want, path) == 0, "save");
    for (int round = 0; round < 6; round++) {
        GV_GraphDB *g = graph_load(path);
        ASSERT(g && (round < 3 || graph_set_record_limit(g, 8) == 0), "load");
        pthread_t th[4];
        Reader r[4];
        for (int t = 0; t < 4; t++) {
            r[t] = (Reader){g, want, t, 0};
            ASSERT(pthread_create(&th[t], NULL, reader_main, &r[t]) == 0, "thread");
        }
        int bad = 0;
        for (int i = 0; round % 2 && i < 20; i++) {
            uint64_t id = graph_add_node(g, "New");
            bad |= id == 0 || graph_add_edge(g, id, nid(i), "LINK", 1.0f) == 0;
            bad |= graph_set_node_prop(g, nid(N - 1 - i), "seen", "1") != 0;
        }
        bad |= graph_save(g, other) != 0;
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            bad |= r[t].failed;
        }
        ASSERT(!bad, "readers, a writer and a save share a mapped graph");
        GV_GraphDB *back = graph_load(other);
        ASSERT(back && same_graph(g, back, 1), "the save is consistent");
        graph_destroy(back);
        graph_destroy(g);
        char wal[600];
        snprintf(wal, sizeof(wal), "%s.wal", path);
        remove(wal);
    }
    graph_destroy(want);
    gv_test_remove_db(path);
    gv_test_remove_db(other);
    return 0;
}

/** One random change, the same for every graph given the same numbers; the result must agree too. */
static int random_edit(GV_GraphDB *g, const uint32_t r[4]) {
    static const char *const labels[] = {"Odd", "Even", "Ninth", "New"};
    uint64_t a = r[1] % (N * 3 + 40), b = r[2] % (N * 3 + 40), e = r[3] % (N * DEG + 200);
    char v[32];
    snprintf(v, sizeof(v), "v%u", (unsigned)(r[2] % 50));
    switch (r[0] % 12) {
    case 0: return (int)graph_add_node(g, labels[r[1] % 4]);
    case 1: case 2: return (int)graph_add_edge(g, a, b, r[3] % 2 ? "KNOWS" : "LINK", 2.0f);
    case 3: return r[3] % 8 || a <= nid(20) ? 0 : graph_remove_node(g, a);
    case 4: case 5: return graph_remove_edge(g, e);
    case 6: return graph_set_node_prop(g, a, "name", v);
    case 7: return graph_set_edge_prop(g, e, "since", v);
    case 8: return graph_node_add_label(g, a, labels[r[2] % 4]);
    case 9: return graph_node_remove_label(g, a, labels[r[2] % 4]);
    case 10: return r[2] % 2 ? graph_edge_remove_label(g, e, r[2] % 4 ? "KNOWS" : "OWNS") : graph_edge_add_label(g, e, "STRONG");
    default: return graph_set_node_prop_int64(g, a, "rank", (int64_t)(r[2] % 300));
    }
}

static int same_scan(const GV_GraphDB *a, const GV_GraphDB *b, int64_t lo) {
    uint64_t x[N * 2], y[N * 2];
    int n = graph_find_nodes_by_prop(a, "rank", gv_prop_int64(lo), gv_prop_int64(lo + 60), x, N * 2);
    if (n < 0 || n != graph_find_nodes_by_prop(b, "rank", gv_prop_int64(lo), gv_prop_int64(lo + 60), y, N * 2)) return 0;
    qsort(x, (size_t)n, 8, id_cmp);
    qsort(y, (size_t)n, 8, id_cmp);
    return n == 0 || memcmp(x, y, (size_t)n * 8) == 0;
}

/** Records dropped again under edits never change what the graph says. */
static int test_record_limit(void) {
    static const size_t limits[] = {0, 8, 200, 100000};
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_g4l", ".gvg");
    ASSERT(graph_set_record_limit(NULL, 1) == -1, "no graph");
    for (int v = 0; v < 8; v++) {
        gv_test_remove_db(path);
        GV_GraphDB *want = build();
        ASSERT(want && (v < 4 ? graph_save(want, path) : write_v4(want, path)) == 0, "save");
        GV_GraphDB *g = graph_load(path);
        ASSERT(g && same_graph(want, g, 1) && gdb_live_entries(g, 0, NULL, 0) == N, "everything is loaded");
        ASSERT(graph_set_record_limit(g, 0) == 0 && gdb_live_entries(g, 0, NULL, 0) == 0 &&
               gdb_live_entries(g, 1, NULL, 0) == 0, "everything is dropped");
        ASSERT(g->node_slabs == NULL && g->edge_slabs == NULL, "with its memory");
        ASSERT(same_scan(want, g, 100) && (v >= 4 || gdb_live_entries(g, 0, NULL, 0) == 0), "a scan loads nothing");
        ASSERT(graph_index_node_prop(want, "rank") == 0 && (v % 2 || graph_index_node_prop(g, "rank") == 0), "index");
        ASSERT(graph_set_record_limit(g, limits[v % 4]) == 0, "limit");
        uint32_t x = 2463534242u + (uint32_t)v;
        for (int i = 0; i < 4000; i++) {
            uint32_t r[4];
            for (int k = 0; k < 4; k++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; r[k] = x >> 3; }
            ASSERT(random_edit(want, r) == random_edit(g, r), "an edit has the same outcome");
            if (i % 5 == 0) ASSERT(same_node(graph_get_node(want, r[1] % (N * 3)), graph_get_node(g, r[1] % (N * 3))), "node");
            if (i % 7 == 0) ASSERT(same_edge(graph_get_edge(want, r[2] % (N * DEG)), graph_get_edge(g, r[2] % (N * DEG))), "edge");
            if (i % 1000 == 999) {
                ASSERT(same_reads(want, g), "reads after edits");
                ASSERT(same_scan(want, g, r[0] % 250), "scan after edits");
                ASSERT(same_graph(want, g, 1), "graph after edits");
            }
        }
        ASSERT(graph_save(g, path) == 0 && graph_set_record_limit(g, 0) == 0 && same_graph(want, g, 1), "still served from the old file");
        graph_destroy(g);
        g = graph_load(path);
        ASSERT(g && same_graph(want, g, 1), "saved edits");
        graph_destroy(g);
        graph_destroy(want);
    }
    gv_test_remove_db(path);
    return 0;
}

int main(void) {
    struct {
        const char *name;
        int (*fn)(void);
    } tests[] = {
        {"roundtrip", test_roundtrip},
        {"damage", test_damage},
        {"old_version", test_old_version},
        {"v4", test_v4},
        {"one_sided_file", test_one_sided_file},
        {"bad_records", test_bad_records},
        {"copies", test_copies},
        {"property_reads", test_property_reads},
        {"kg_reads_plain", test_kg_reads_plain},
        {"concurrent", test_concurrent},
        {"record_limit", test_record_limit},
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        printf("  %s ... ", tests[i].name);
        fflush(stdout);
        int ok = tests[i].fn() == 0;
        printf("%s\n", ok ? "OK" : "FAILED");
        failures += !ok;
    }
    return failures ? 1 : 0;
}
