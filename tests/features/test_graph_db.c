#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "features/graph_db.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_create_destroy(void) {
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g != NULL, "create with NULL config");
    ASSERT(graph_node_count(g) == 0, "empty graph node count");
    ASSERT(graph_edge_count(g) == 0, "empty graph edge count");
    graph_destroy(g);

    GV_GraphDBConfig cfg;
    graph_config_init(&cfg);
    ASSERT(cfg.node_bucket_count == 4096, "default node buckets");
    ASSERT(cfg.edge_bucket_count == 8192, "default edge buckets");
    ASSERT(cfg.enforce_referential_integrity == 1, "default ref integrity");

    cfg.node_bucket_count = 128;
    g = graph_create(&cfg);
    ASSERT(g != NULL, "create with custom config");
    graph_destroy(g);

    graph_destroy(NULL);
    return 0;
}

static int test_add_get_nodes(void) {
    GV_GraphDB *g = graph_create(NULL);

    uint64_t n1 = graph_add_node(g, "Person");
    ASSERT(n1 > 0, "add node 1");
    uint64_t n2 = graph_add_node(g, "Person");
    ASSERT(n2 > 0, "add node 2");
    uint64_t n3 = graph_add_node(g, "Company");
    ASSERT(n3 > 0, "add node 3");
    ASSERT(n1 != n2 && n2 != n3, "unique node IDs");

    ASSERT(graph_node_count(g) == 3, "node count");

    const GV_GraphNode *node = graph_get_node(g, n1);
    ASSERT(node != NULL, "get node 1");
    ASSERT(strcmp(node->label, "Person") == 0, "node 1 label");

    ASSERT(graph_get_node(g, 99999) == NULL, "get nonexistent node");

    graph_destroy(g);
    return 0;
}

static int test_node_properties(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n = graph_add_node(g, "Person");

    ASSERT(graph_set_node_prop(g, n, "name", "Alice") == 0, "set prop name");
    ASSERT(graph_set_node_prop(g, n, "age", "30") == 0, "set prop age");

    const char *name = graph_get_node_prop(g, n, "name");
    ASSERT(name != NULL && strcmp(name, "Alice") == 0, "get prop name");

    const char *age = graph_get_node_prop(g, n, "age");
    ASSERT(age != NULL && strcmp(age, "30") == 0, "get prop age");

    ASSERT(graph_set_node_prop(g, n, "name", "Bob") == 0, "overwrite prop");
    name = graph_get_node_prop(g, n, "name");
    ASSERT(name != NULL && strcmp(name, "Bob") == 0, "get overwritten prop");

    ASSERT(graph_get_node_prop(g, n, "email") == NULL, "get missing prop");

    ASSERT(graph_set_node_prop(g, 99999, "k", "v") != 0, "set prop on invalid node");

    graph_destroy(g);
    return 0;
}

static int test_find_nodes_by_label(void) {
    GV_GraphDB *g = graph_create(NULL);
    graph_add_node(g, "Person");
    graph_add_node(g, "Person");
    graph_add_node(g, "Company");
    graph_add_node(g, "Person");

    uint64_t ids[10];
    int n = graph_find_nodes_by_label(g, "Person", ids, 10);
    ASSERT(n == 3, "find 3 Person nodes");

    n = graph_find_nodes_by_label(g, "Company", ids, 10);
    ASSERT(n == 1, "find 1 Company node");

    n = graph_find_nodes_by_label(g, "Unknown", ids, 10);
    ASSERT(n == 0, "find 0 Unknown nodes");

    graph_destroy(g);
    return 0;
}

static int test_remove_node(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "A");
    uint64_t n2 = graph_add_node(g, "B");
    graph_add_edge(g, n1, n2, "LINK", 1.0f);

    ASSERT(graph_node_count(g) == 2, "2 nodes before remove");
    ASSERT(graph_edge_count(g) == 1, "1 edge before remove");

    /* Remove node should cascade-delete edges */
    ASSERT(graph_remove_node(g, n1) == 0, "remove node");
    ASSERT(graph_node_count(g) == 1, "1 node after remove");
    ASSERT(graph_edge_count(g) == 0, "0 edges after cascade remove");
    ASSERT(graph_get_node(g, n1) == NULL, "removed node gone");

    ASSERT(graph_remove_node(g, 99999) != 0, "remove nonexistent");

    graph_destroy(g);
    return 0;
}

static int test_add_get_edges(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "A");
    uint64_t n2 = graph_add_node(g, "B");
    uint64_t n3 = graph_add_node(g, "C");

    uint64_t e1 = graph_add_edge(g, n1, n2, "KNOWS", 1.0f);
    ASSERT(e1 > 0, "add edge 1");
    uint64_t e2 = graph_add_edge(g, n2, n3, "LIKES", 2.5f);
    ASSERT(e2 > 0, "add edge 2");
    ASSERT(graph_edge_count(g) == 2, "edge count");

    const GV_GraphEdge *edge = graph_get_edge(g, e1);
    ASSERT(edge != NULL, "get edge 1");
    ASSERT(edge->source_id == n1, "edge source");
    ASSERT(edge->target_id == n2, "edge target");
    ASSERT(strcmp(edge->label, "KNOWS") == 0, "edge label");
    ASSERT(edge->weight >= 0.99f && edge->weight <= 1.01f, "edge weight");

    ASSERT(graph_get_edge(g, 99999) == NULL, "get nonexistent edge");

    graph_destroy(g);
    return 0;
}

static int test_edge_properties(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "A");
    uint64_t n2 = graph_add_node(g, "B");
    uint64_t e = graph_add_edge(g, n1, n2, "REL", 1.0f);

    ASSERT(graph_set_edge_prop(g, e, "since", "2024") == 0, "set edge prop");
    const char *val = graph_get_edge_prop(g, e, "since");
    ASSERT(val != NULL && strcmp(val, "2024") == 0, "get edge prop");
    ASSERT(graph_get_edge_prop(g, e, "missing") == NULL, "missing edge prop");

    graph_destroy(g);
    return 0;
}

static int test_adjacency_queries(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "A");
    uint64_t b = graph_add_node(g, "B");
    uint64_t c = graph_add_node(g, "C");

    graph_add_edge(g, a, b, "R1", 1.0f);
    graph_add_edge(g, a, c, "R2", 1.0f);
    uint64_t e3 = graph_add_edge(g, b, a, "R3", 1.0f);

    uint64_t out[10];
    int n = graph_get_edges_out(g, a, out, 10);
    ASSERT(n == 2, "a has 2 outgoing edges");

    n = graph_get_edges_in(g, a, out, 10);
    ASSERT(n == 1, "a has 1 incoming edge");
    ASSERT(out[0] == e3, "incoming edge is e3");

    n = graph_get_neighbors(g, a, out, 10);
    ASSERT(n == 2, "a has 2 unique neighbors");

    graph_destroy(g);
    return 0;
}

static int test_remove_edge(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "A");
    uint64_t n2 = graph_add_node(g, "B");
    uint64_t e = graph_add_edge(g, n1, n2, "R", 1.0f);

    ASSERT(graph_remove_edge(g, e) == 0, "remove edge");
    ASSERT(graph_edge_count(g) == 0, "0 edges after remove");
    ASSERT(graph_get_edge(g, e) == NULL, "removed edge gone");
    ASSERT(graph_remove_edge(g, 99999) != 0, "remove nonexistent edge");

    graph_destroy(g);
    return 0;
}

static int test_bfs_dfs(void) {
    /*  1 -> 2 -> 3 -> 4
     *  |         ^
     *  +-> 5 ----+
     */
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "N");
    uint64_t n2 = graph_add_node(g, "N");
    uint64_t n3 = graph_add_node(g, "N");
    uint64_t n4 = graph_add_node(g, "N");
    uint64_t n5 = graph_add_node(g, "N");

    graph_add_edge(g, n1, n2, "E", 1.0f);
    graph_add_edge(g, n2, n3, "E", 1.0f);
    graph_add_edge(g, n3, n4, "E", 1.0f);
    graph_add_edge(g, n1, n5, "E", 1.0f);
    graph_add_edge(g, n5, n3, "E", 1.0f);

    uint64_t visited[10];
    int n = graph_bfs(g, n1, 10, visited, 10);
    ASSERT(n == 5, "BFS reaches all 5 nodes");
    ASSERT(visited[0] == n1, "BFS starts at n1");

    n = graph_bfs(g, n1, 1, visited, 10);
    ASSERT(n == 3, "BFS depth 1: n1, n2, n5");

    n = graph_dfs(g, n1, 10, visited, 10);
    ASSERT(n == 5, "DFS reaches all 5 nodes");

    graph_destroy(g);
    return 0;
}

static int test_shortest_path(void) {
    /*  1 --1.0--> 2 --1.0--> 4
     *  |                      ^
     *  +--5.0--> 3 --1.0-----+
     */
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "N");
    uint64_t n2 = graph_add_node(g, "N");
    uint64_t n3 = graph_add_node(g, "N");
    uint64_t n4 = graph_add_node(g, "N");

    graph_add_edge(g, n1, n2, "E", 1.0f);
    graph_add_edge(g, n2, n4, "E", 1.0f);
    graph_add_edge(g, n1, n3, "E", 5.0f);
    graph_add_edge(g, n3, n4, "E", 1.0f);

    GV_GraphPath path;
    int rc = graph_shortest_path(g, n1, n4, &path);
    ASSERT(rc == 0, "shortest path found");
    ASSERT(path.length == 2, "path length 2 (n1->n2->n4)");
    ASSERT(path.total_weight >= 1.99f && path.total_weight <= 2.01f, "path weight ~2.0");
    ASSERT(path.node_ids[0] == n1, "path starts at n1");
    ASSERT(path.node_ids[2] == n4, "path ends at n4");
    graph_free_path(&path);

    uint64_t isolated = graph_add_node(g, "Isolated");
    rc = graph_shortest_path(g, n1, isolated, &path);
    ASSERT(rc != 0, "no path to isolated node");

    graph_destroy(g);
    return 0;
}

static int test_degree(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "A");
    uint64_t b = graph_add_node(g, "B");
    uint64_t c = graph_add_node(g, "C");

    graph_add_edge(g, a, b, "R", 1.0f);
    graph_add_edge(g, a, c, "R", 1.0f);
    graph_add_edge(g, b, a, "R", 1.0f);

    ASSERT(graph_out_degree(g, a) == 2, "a out_degree 2");
    ASSERT(graph_in_degree(g, a) == 1, "a in_degree 1");
    ASSERT(graph_degree(g, a) == 3, "a total degree 3");
    ASSERT(graph_degree(g, c) == 1, "c total degree 1");

    graph_destroy(g);
    return 0;
}

static int test_pagerank(void) {
    /* Simple 3-node graph: 1 -> 2 -> 3, 3 -> 1 */
    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "N");
    uint64_t n2 = graph_add_node(g, "N");
    uint64_t n3 = graph_add_node(g, "N");

    graph_add_edge(g, n1, n2, "E", 1.0f);
    graph_add_edge(g, n2, n3, "E", 1.0f);
    graph_add_edge(g, n3, n1, "E", 1.0f);

    float pr1 = graph_pagerank(g, n1, 50, 0.85f);
    float pr2 = graph_pagerank(g, n2, 50, 0.85f);
    float pr3 = graph_pagerank(g, n3, 50, 0.85f);

    /* Symmetric cycle: all should have equal PageRank ~0.333 */
    ASSERT(pr1 > 0.3f && pr1 < 0.4f, "pr1 ~0.333");
    ASSERT(pr2 > 0.3f && pr2 < 0.4f, "pr2 ~0.333");
    float sum = pr1 + pr2 + pr3;
    ASSERT(sum > 0.95f && sum < 1.05f, "PageRank sums to ~1.0");

    graph_destroy(g);
    return 0;
}

static int test_connected_components(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "A");
    uint64_t b = graph_add_node(g, "B");
    uint64_t c = graph_add_node(g, "C");
    uint64_t d = graph_add_node(g, "D");

    graph_add_edge(g, a, b, "R", 1.0f);
    graph_add_edge(g, c, d, "R", 1.0f);
    /* Two disconnected components: {a,b} and {c,d} */

    uint64_t comps[4];
    int n = graph_connected_components(g, comps, 4);
    ASSERT(n == 2, "2 connected components");

    graph_destroy(g);
    return 0;
}

static int test_clustering_coefficient(void) {
    /* Triangle: a-b, b-c, a-c => cc = 1.0 */
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "A");
    uint64_t b = graph_add_node(g, "B");
    uint64_t c = graph_add_node(g, "C");

    graph_add_edge(g, a, b, "R", 1.0f);
    graph_add_edge(g, b, c, "R", 1.0f);
    graph_add_edge(g, a, c, "R", 1.0f);

    float cc = graph_clustering_coefficient(g, a);
    ASSERT(cc > 0.95f, "full triangle clustering = 1.0");

    /* Star: a->b, a->c, a->d (no edges among b,c,d) => cc = 0 */
    uint64_t d = graph_add_node(g, "D");
    graph_add_edge(g, a, d, "R", 1.0f);
    /* b,c,d have one edge among them (b->c), 3 possible => 1/3 */

    graph_destroy(g);
    return 0;
}

static int test_save_load(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_gv_graph", ".gvgr") == 0,
           "make temp path");

    GV_GraphDB *g = graph_create(NULL);
    uint64_t n1 = graph_add_node(g, "Person");
    uint64_t n2 = graph_add_node(g, "Company");
    graph_set_node_prop(g, n1, "name", "Alice");
    uint64_t e = graph_add_edge(g, n1, n2, "WORKS_AT", 1.0f);
    graph_set_edge_prop(g, e, "role", "Engineer");

    ASSERT(graph_save(g, path) == 0, "save graph");
    graph_destroy(g);

    GV_GraphDB *g2 = graph_load(path);
    ASSERT(g2 != NULL, "load graph");
    ASSERT(graph_node_count(g2) == 2, "loaded node count");
    ASSERT(graph_edge_count(g2) == 1, "loaded edge count");

    const char *name = graph_get_node_prop(g2, n1, "name");
    ASSERT(name != NULL && strcmp(name, "Alice") == 0, "loaded node prop");

    const GV_GraphEdge *edge = graph_get_edge(g2, e);
    ASSERT(edge != NULL, "loaded edge exists");
    ASSERT(strcmp(edge->label, "WORKS_AT") == 0, "loaded edge label");

    const char *role = graph_get_edge_prop(g2, e, "role");
    ASSERT(role != NULL && strcmp(role, "Engineer") == 0, "loaded edge prop");

    graph_destroy(g2);
    unlink(path);
    return 0;
}


static int test_multi_label_index(void) {
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g != NULL, "create");
    uint64_t n = graph_add_node(g, "A");
    ASSERT(n != 0, "add node");
    ASSERT(graph_node_add_label(g, n, "B") == 0, "add label B");
    ASSERT(graph_node_add_label(g, n, "B") != 0, "duplicate label rejected");
    const GV_GraphNode *node = graph_get_node(g, n);
    ASSERT(node && graph_node_has_label(node, "A") && graph_node_has_label(node, "B"),
           "node keeps both labels");
    ASSERT(strcmp(node->label, "A") == 0, "primary label unchanged by add");
    uint64_t ids[4];
    ASSERT(graph_find_nodes_by_label(g, "A", ids, 4) == 1, "indexed under A");
    ASSERT(graph_find_nodes_by_label(g, "B", ids, 4) == 1, "indexed under B");

    ASSERT(graph_node_remove_label(g, n, "A") == 0, "remove primary label");
    ASSERT(graph_find_nodes_by_label(g, "A", ids, 4) == 0, "unindexed from A");
    node = graph_get_node(g, n);
    ASSERT(strcmp(node->label, "B") == 0 && !graph_node_has_label(node, "A"),
           "next label became primary");
    ASSERT(graph_node_remove_label(g, n, "B") != 0, "last label cannot be removed");

    ASSERT(graph_node_add_label(g, n, "C") == 0, "add label C");
    ASSERT(graph_remove_node(g, n) == 0, "remove node");
    ASSERT(graph_find_nodes_by_label(g, "B", ids, 4) == 0, "removal unindexes B");
    ASSERT(graph_find_nodes_by_label(g, "C", ids, 4) == 0, "removal unindexes C");
    graph_destroy(g);
    return 0;
}

static int test_multi_label_persisted(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graph_labels", ".gvgr") == 0,
           "temp path");
    char wal_path[540];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);

    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "Person");
    uint64_t b = graph_add_node(g, "Person");
    uint64_t e = graph_add_edge(g, a, b, "KNOWS", 1.0f);
    ASSERT(graph_node_add_label(g, a, "Admin") == 0, "add label before save");
    ASSERT(graph_edge_add_label(g, e, "TRUSTS") == 0, "edge label before save");
    ASSERT(graph_save(g, path) == 0, "save");
    ASSERT(graph_wal_attach(g, path) == 0, "attach wal");
    ASSERT(graph_node_add_label(g, b, "Admin") == 0, "add label after save (WAL)");
    ASSERT(graph_node_remove_label(g, a, "Person") == 0, "remove label after save (WAL)");
    graph_destroy(g);

    GV_GraphDB *r = graph_load(path);
    ASSERT(r != NULL, "load");
    uint64_t ids[4];
    ASSERT(graph_find_nodes_by_label(r, "Admin", ids, 4) == 2, "Admin on both after replay");
    ASSERT(graph_find_nodes_by_label(r, "Person", ids, 4) == 1 && ids[0] == b,
           "Person only on b after replay");
    const GV_GraphNode *na = graph_get_node(r, a);
    ASSERT(na && strcmp(na->label, "Admin") == 0, "primary label of a follows removal");
    const GV_GraphEdge *ge = graph_get_edge(r, e);
    ASSERT(ge && ge->label_count == 2 && strcmp(ge->label, "KNOWS") == 0,
           "edge labels persisted");
    ASSERT(graph_edge_remove_label(r, e, "KNOWS") == 0, "drop loaded edge label");
    ASSERT(graph_node_remove_label(r, b, "Admin") == 0, "drop loaded node label");
    ASSERT(graph_node_add_label(r, a, "Person") == 0, "re-add a label that is interned");
    uint64_t c = graph_add_node(r, "Admin");
    ASSERT(c != 0, "new node with an interned label");
    ASSERT(graph_remove_edge(r, e) == 0 && graph_remove_node(r, b) == 0, "remove loaded edge and node");
    ASSERT(graph_save(r, path) == 0, "resave");
    graph_destroy(r);
    r = graph_load(path);
    ASSERT(r != NULL, "reload");
    ASSERT(graph_find_nodes_by_label(r, "Admin", ids, 4) == 2, "Admin on a and c");
    ASSERT(graph_find_nodes_by_label(r, "Person", ids, 4) == 1 && ids[0] == a, "Person back on a");
    graph_destroy(r);
    unlink(path);
    unlink(wal_path);
    return 0;
}

static int test_snapshot_v2_loads(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graph_v2", ".gvgr") == 0,
           "temp path");
    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "open");
    const unsigned char v2[] = {
        'G','V','G','R', 2,0,0,0,
        1,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  2,0,0,0,0,0,0,0,  1,0,0,0,0,0,0,0,
        1,0,0,0,0,0,0,0,  1,0,0,0,'X',  0,0,0,0,
        0,0,0,0
    };
    fwrite(v2, 1, sizeof(v2), f);
    fclose(f);
    GV_GraphDB *g = graph_load(path);
    ASSERT(g != NULL, "v2 snapshot loads");
    uint64_t ids[2];
    ASSERT(graph_find_nodes_by_label(g, "X", ids, 2) == 1 && ids[0] == 1, "v2 node indexed");
    const GV_GraphNode *n = graph_get_node(g, 1);
    ASSERT(n && n->label_count == 1 && graph_node_has_label(n, "X"), "v2 label seeded");
    graph_destroy(g);
    unlink(path);
    return 0;
}

static int test_traversal_bounds(void) {
    GV_GraphDB *g = graph_create(NULL);
    const size_t N = 100000;
    uint64_t prev = graph_add_node(g, "C"), first = prev, last = prev;
    for (size_t i = 1; i < N; i++) {
        uint64_t n = graph_add_node(g, "C");
        graph_add_edge(g, prev, n, "NEXT", 1.0f);
        prev = last = n;
    }
    uint64_t *out = (uint64_t *)malloc(N * sizeof(uint64_t));
    ASSERT(out != NULL, "alloc");
    int d = graph_dfs(g, first, (size_t)-1, out, N);
    int b = graph_bfs(g, first, (size_t)-1, out, N);
    ASSERT(d == (int)N, "iterative DFS walks a 100k chain without recursion");
    ASSERT(b == (int)N && out[N - 1] == last, "BFS reaches the chain end");
    ASSERT(graph_bfs(g, first, 2, out, N) == 3, "BFS honours max_depth");
    ASSERT(graph_dfs(g, first, 2, out, 2) == 2, "DFS clamps to max_count");
    free(out);
    graph_destroy(g);

    g = graph_create(NULL);
    prev = first = last = graph_add_node(g, "C");
    for (size_t i = 1; i < 1000; i++) {
        uint64_t n = graph_add_node(g, "C");
        graph_add_edge(g, prev, n, "NEXT", 1.0f);
        prev = last = n;
    }
    GV_GraphPath paths[2];
    int np = graph_all_paths(g, first, last, (size_t)-1, paths, 2);
    ASSERT(np == 1 && paths[0].length == 999, "all_paths with SIZE_MAX depth");
    graph_free_path(&paths[0]);
    graph_destroy(g);
    return 0;
}

static int test_find_by_prop_clamp_and_index(void) {
    GV_GraphDB *g = graph_create(NULL);
    for (int i = 0; i < 10; i++) {
        uint64_t n = graph_add_node(g, "N");
        graph_set_node_prop_int64(g, n, "age", i);
    }
    uint64_t ids[3];
    GV_PropValue lo = gv_prop_int64(0), hi = gv_prop_int64(100);
    ASSERT(graph_find_nodes_by_prop(g, "age", lo, hi, ids, 3) == 3, "scan result clamped");
    ASSERT(graph_index_node_prop(g, "age") == 0, "build index");
    ASSERT(graph_find_nodes_by_prop(g, "age", lo, hi, ids, 3) == 3, "index result clamped");
    uint64_t all[16];
    GV_PropValue lo5 = gv_prop_int64(5);
    ASSERT(graph_find_nodes_by_prop(g, "age", lo5, hi, all, 16) == 5, "index range");
    ASSERT(graph_set_node_prop_int64(g, all[0], "age", 1) == 0, "update indexed prop");
    ASSERT(graph_find_nodes_by_prop(g, "age", lo5, hi, all, 16) == 4, "index follows update");
    ASSERT(graph_remove_node(g, all[0]) == 0, "remove indexed node");
    ASSERT(graph_find_nodes_by_prop(g, "age", lo5, hi, all, 16) == 3, "index follows removal");
    graph_destroy(g);
    return 0;
}

static int test_clustering_reciprocal(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "A"), b = graph_add_node(g, "B"), c = graph_add_node(g, "C");
    graph_add_edge(g, a, b, "R", 1.0f);
    graph_add_edge(g, a, c, "R", 1.0f);
    graph_add_edge(g, b, c, "R", 1.0f);
    graph_add_edge(g, c, b, "R", 1.0f);
    graph_add_edge(g, b, c, "R2", 1.0f);
    float cc = graph_clustering_coefficient(g, a);
    ASSERT(cc > 0.99f && cc <= 1.0f, "reciprocal/parallel edges count once");
    graph_destroy(g);
    return 0;
}

static int test_pagerank_cache(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "A"), b = graph_add_node(g, "B");
    graph_add_edge(g, a, b, "R", 1.0f);
    float pb1 = graph_pagerank(g, b, 30, 0.85f);
    float pb2 = graph_pagerank(g, b, 30, 0.85f);
    ASSERT(pb1 > 0.0f && pb1 == pb2, "cached score is stable");
    uint64_t c = graph_add_node(g, "C");
    graph_add_edge(g, c, a, "R", 1.0f);
    ASSERT(graph_pagerank(g, c, 30, 0.85f) > 0.0f, "new node scored after mutation");
    ASSERT(graph_pagerank(g, b, 30, 0.85f) != pb1, "cache invalidated by mutation");
    graph_destroy(g);
    return 0;
}

static int test_schema_enforced(void) {
    GV_GraphDB *g = graph_create(NULL);
    GV_GraphSchema *s = graph_schema_create();
    ASSERT(g && s, "create");
    uint64_t a = graph_add_node(g, "Person");
    uint64_t b = graph_add_node(g, "Person");
    ASSERT(graph_set_node_prop(g, a, "email", "a@x") == 0, "pre-schema prop");
    graph_schema_add_unique(s, "Person", "email", 1);
    graph_schema_add_required(s, "Person", "email", 1);
    graph_schema_add_type(s, "Person", "age", 1, GV_PROP_INT64);
    graph_schema_add_range_int(s, "Person", "age", 1, 0, 150);
    ASSERT(graph_set_schema(g, s) == 0, "attach schema");

    ASSERT(graph_set_node_prop(g, b, "email", "a@x") != 0, "unique violation rejected");
    ASSERT(graph_set_node_prop(g, b, "email", "b@x") == 0, "distinct value accepted");
    ASSERT(graph_set_node_prop(g, b, "age", "old") != 0, "type violation rejected");
    ASSERT(graph_set_node_prop_int64(g, b, "age", 200) != 0, "range violation rejected");
    ASSERT(graph_set_node_prop_int64(g, b, "age", 40) == 0, "valid int accepted");
    ASSERT(graph_set_node_prop(g, a, "email", "c@x") == 0, "own unique value may change");
    ASSERT(graph_set_node_prop(g, b, "email", "a@x") == 0, "released unique value reusable");
    ASSERT(graph_validate_node(g, a, NULL, 0) == 0, "a conforms");

    uint64_t c = graph_add_node(g, "Robot");
    ASSERT(graph_node_add_label(g, c, "Person") != 0, "label add checks REQUIRED");
    ASSERT(graph_set_node_prop(g, c, "email", "c@x") == 0, "robot prop (no constraint)");
    ASSERT(graph_node_add_label(g, c, "Person") != 0, "label add checks UNIQUE");
    ASSERT(graph_set_node_prop(g, c, "email", "d@x") == 0, "robot prop changed");
    ASSERT(graph_node_add_label(g, c, "Person") == 0, "conforming label add");

    GV_GraphWriteTxn *t = graph_write_txn_begin(g);
    uint64_t d = graph_write_txn_add_node(t, "Person");
    ASSERT(graph_write_txn_set_node_prop(t, d, "email", "d@x") != 0, "txn unique check");
    ASSERT(graph_write_txn_set_node_prop(t, d, "email", "e@x") == 0, "txn valid prop");
    ASSERT(graph_write_txn_commit(t) == 0, "txn commit");

    ASSERT(graph_set_schema(g, NULL) == 0, "detach");
    ASSERT(graph_set_node_prop(g, b, "age", "old") == 0, "no checks once detached");
    graph_destroy(g);
    graph_schema_destroy(s);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestEntry;

/** @brief DFS revisits a node reached by a shorter path; hop paths respect max_len. */
static int test_dfs_depth_relax_and_hop_limit(void) {
    for (int order = 0; order < 2; order++) {
        GV_GraphDB *g = graph_create(NULL);
        ASSERT(g != NULL, "create");
        uint64_t a = graph_add_node(g, "N"), b = graph_add_node(g, "N");
        uint64_t c = graph_add_node(g, "N"), d = graph_add_node(g, "N");
        if (order == 0) {
            graph_add_edge(g, a, b, "E", 1.0f);
            graph_add_edge(g, a, c, "E", 1.0f);
        } else {
            graph_add_edge(g, a, c, "E", 1.0f);
            graph_add_edge(g, a, b, "E", 1.0f);
        }
        graph_add_edge(g, b, c, "E", 1.0f);
        graph_add_edge(g, c, d, "E", 1.0f);
        uint64_t out[8];
        int n = graph_dfs(g, a, 2, out, 8);
        ASSERT(n == 4, "DFS reports each reachable node once");
        int saw_d = 0;
        for (int i = 0; i < n; i++) saw_d |= out[i] == d;
        ASSERT(saw_d, "DFS reaches d via the depth-1 route to c");
        graph_destroy(g);
    }

    GV_GraphDB *g = graph_create(NULL);
    uint64_t ids[4];
    for (int i = 0; i < 4; i++) ids[i] = graph_add_node(g, "N");
    for (int i = 0; i < 3; i++) graph_add_edge(g, ids[i], ids[i + 1], "E", 1.0f);
    uint64_t path[4];
    ASSERT(graph_shortest_path_hops(g, ids[0], ids[3], path, 3) == -1, "path longer than max_len rejected");
    ASSERT(graph_shortest_path_hops(g, ids[0], ids[3], path, 4) == 4, "path of exactly max_len found");
    ASSERT(path[0] == ids[0] && path[3] == ids[3], "hop path endpoints");
    graph_destroy(g);
    return 0;
}

/** @brief Write @p n bytes of @p data to @p path. */
static int write_bytes(const char *path, const unsigned char *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(data, 1, n, f) == n;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static int test_snapshot_truncated_and_corrupt(void) {
    char path[512], bad[540];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graph_corrupt", ".gvgr") == 0, "temp path");
    snprintf(bad, sizeof(bad), "%s.bad", path);
    GV_GraphDB *g = graph_create(NULL);
    uint64_t ids[40];
    for (int i = 0; i < 40; i++) {
        ids[i] = graph_add_node(g, i % 3 ? "Person" : "Company");
        char v[32];
        snprintf(v, sizeof(v), "value-%d", i);
        ASSERT(graph_set_node_prop(g, ids[i], "name", v) == 0, "node prop");
        if (i % 5 == 0) ASSERT(graph_node_add_label(g, ids[i], "Tagged") == 0, "extra label");
    }
    for (int i = 0; i < 39; i++) {
        uint64_t e = graph_add_edge(g, ids[i], ids[(i * 7 + 1) % 40], i % 2 ? "KNOWS" : "OWNS", 1.0f + (float)i);
        ASSERT(e != 0 && graph_set_edge_prop(g, e, "since", "2020") == 0, "edge with prop");
        if (i % 4 == 0) ASSERT(graph_edge_add_label(g, e, "STRONG") == 0, "edge extra label");
    }
    ASSERT(graph_save(g, path) == 0, "save");
    graph_destroy(g);

    FILE *f = fopen(path, "rb");
    ASSERT(f != NULL, "reopen");
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f);
    rewind(f);
    unsigned char *data = (unsigned char *)malloc(n);
    ASSERT(data && fread(data, 1, n, f) == n, "slurp");
    fclose(f);

    GV_GraphDB *full = graph_load(path);
    ASSERT(full && graph_node_count(full) == 40 && graph_edge_count(full) == 39, "intact snapshot loads");
    uint64_t out[64];
    ASSERT(graph_find_nodes_by_label(full, "Tagged", out, 64) == 8, "extra labels survive");
    graph_destroy(full);

    for (size_t cut = 0; cut < n; cut++) {
        ASSERT(write_bytes(bad, data, cut) == 0, "write prefix");
        GV_GraphDB *r = graph_load(bad);
        ASSERT(r == NULL, "truncated snapshot is rejected");
    }
    unsigned seed = 77;
    for (int round = 0; round < 400; round++) {
        unsigned char *mut = (unsigned char *)malloc(n);
        memcpy(mut, data, n);
        for (int k = 0; k < 3; k++) {
            seed = seed * 1103515245u + 12345u;
            mut[(seed >> 8) % n] ^= (unsigned char)(1u << ((seed >> 4) & 7));
        }
        ASSERT(write_bytes(bad, mut, n) == 0, "write mutant");
        GV_GraphDB *r = graph_load(bad);
        if (r) graph_destroy(r);
        free(mut);
    }
    free(data);
    unlink(bad);
    unlink(path);
    return 0;
}

int main(void) {
    TestEntry tests[] = {
        {"create/destroy",          test_create_destroy},
        {"add/get nodes",           test_add_get_nodes},
        {"node properties",         test_node_properties},
        {"find nodes by label",     test_find_nodes_by_label},
        {"remove node (cascade)",   test_remove_node},
        {"add/get edges",           test_add_get_edges},
        {"edge properties",         test_edge_properties},
        {"adjacency queries",       test_adjacency_queries},
        {"remove edge",             test_remove_edge},
        {"BFS/DFS",                 test_bfs_dfs},
        {"shortest path",           test_shortest_path},
        {"degree",                  test_degree},
        {"PageRank",                test_pagerank},
        {"connected components",    test_connected_components},
        {"clustering coefficient",  test_clustering_coefficient},
        {"save/load",               test_save_load},
        {"multi-label index",       test_multi_label_index},
        {"multi-label persisted",   test_multi_label_persisted},
        {"snapshot truncated/corrupt", test_snapshot_truncated_and_corrupt},
        {"v2 snapshot loads",       test_snapshot_v2_loads},
        {"traversal bounds",        test_traversal_bounds},
        {"find by prop clamp/index", test_find_by_prop_clamp_and_index},
        {"clustering reciprocal",   test_clustering_reciprocal},
        {"pagerank cache",          test_pagerank_cache},
        {"schema enforced",         test_schema_enforced},
        {"DFS depth relax / hop limit", test_dfs_depth_relax_and_hop_limit},
    };

    int total = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;

    for (int i = 0; i < total; i++) {
        if (tests[i].fn() == 0) {
            passed++;
        }
    }
    return (passed == total) ? 0 : 1;
}
