#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>

#include "features/graph_db.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

/* Build a small graph, save the snapshot, then mutate with the WAL attached
 * and never save again - simulating a crash after the mutations. */
static int test_wal_replay_after_crash(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal", ".gvgr") == 0,
           "temp path");

    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g != NULL, "create");
    ASSERT(graph_save(g, path) == 0, "initial snapshot save");
    ASSERT(graph_wal_attach(g, path) == 0, "wal attach");

    uint64_t a = graph_add_node(g, "Person");
    uint64_t b = graph_add_node(g, "Person");
    uint64_t c = graph_add_node(g, "Company");
    ASSERT(a && b && c, "add nodes");
    uint64_t e1 = graph_add_edge(g, a, b, "KNOWS", 2.0f);
    uint64_t e2 = graph_add_edge(g, a, c, "WORKS_AT", 1.0f);
    ASSERT(e1 && e2, "add edges");
    ASSERT(graph_set_node_prop(g, a, "name", "Alice") == 0, "node prop");
    ASSERT(graph_set_edge_prop(g, e1, "since", "2020") == 0, "edge prop");

    /* Mutations that must also survive replay. */
    uint64_t d = graph_add_node(g, "Person");
    ASSERT(d, "add node d");
    ASSERT(graph_remove_node(g, b) == 0, "remove b");   /* cascades e1 */
    ASSERT(graph_remove_edge(g, e2) == 0, "remove edge e2");

    /* Crash: destroy without saving. The WAL file survives on disk. */
    graph_destroy(g);

    /* Recovery: load snapshot + replay WAL. */
    GV_GraphDB *r = graph_load(path);
    ASSERT(r != NULL, "load + replay");

    ASSERT(graph_node_count(r) == 3, "replayed node count (a, c, d)");
    uint64_t ids[8];
    int n = graph_find_nodes_by_label(r, "Person", ids, 8);
    ASSERT(n == 2, "replayed Person count");
    ASSERT(graph_get_node_prop(r, a, "name") != NULL &&
           strcmp(graph_get_node_prop(r, a, "name"), "Alice") == 0,
           "replayed node prop");
    ASSERT(graph_in_degree(r, c) == 0 && graph_out_degree(r, c) == 0,
           "removed edges stayed removed");
    ASSERT(graph_edge_count(r) == 0, "all edges gone via cascade + removal");

    /* The recovered WAL stays attached: further mutations keep logging. */
    uint64_t f = graph_add_node(r, "Person");
    ASSERT(f > 0, "post-recovery mutation");
    graph_destroy(r);

    /* Reload once more: snapshot + grown WAL must include post-recovery op. */
    GV_GraphDB *r2 = graph_load(path);
    ASSERT(r2 != NULL, "second reload");
    ASSERT(graph_node_count(r2) == 4, "second reload includes new node");
    graph_destroy(r2);

    unlink(path);
    char wal_path[540];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    unlink(wal_path);
    return 0;
}

/* A save to the attached snapshot path truncates the WAL (checkpoint). */
static int test_wal_checkpoint_on_save(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_ckpt", ".gvgr") == 0,
           "temp path");

    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g != NULL, "create");
    ASSERT(graph_save(g, path) == 0, "save empty");
    ASSERT(graph_wal_attach(g, path) == 0, "attach");

    uint64_t a = graph_add_node(g, "X");
    ASSERT(a, "add node");

    /* Saving to the attached path checkpoints the WAL away. */
    ASSERT(graph_save(g, path) == 0, "checkpointing save");

    graph_destroy(g);

    /* No crash happened; the log was truncated at save time, so loading must
     * produce exactly the saved state either way. */
    GV_GraphDB *r = graph_load(path);
    ASSERT(r != NULL, "reload after checkpoint");
    ASSERT(graph_node_count(r) == 1, "state intact after checkpoint");
    graph_destroy(r);

    unlink(path);
    char wal_path[540];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    unlink(wal_path);
    return 0;
}

static void unlink_with_wal(const char *path) {
    char wal_path[540];
    unlink(path);
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    unlink(wal_path);
}

static int test_wal_large_record(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_big", ".gvgr") == 0,
           "temp path");
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0,
           "save + attach");
    size_t big_len = 64 * 1024;
    char *big = (char *)malloc(big_len + 1);
    ASSERT(big != NULL, "alloc");
    memset(big, 'x', big_len);
    big[big_len] = '\0';
    uint64_t a = graph_add_node(g, "Doc");
    ASSERT(a && graph_set_node_prop(g, a, "body", big) == 0, "large prop set");
    graph_destroy(g);

    GV_GraphDB *r = graph_load(path);
    const char *v = r ? graph_get_node_prop(r, a, "body") : NULL;
    int ok = v && strlen(v) == big_len;
    free(big);
    if (r) graph_destroy(r);
    unlink_with_wal(path);
    ASSERT(ok, "64 KiB property survived WAL replay");
    return 0;
}

static int test_wal_torn_tail(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_torn", ".gvgr") == 0,
           "temp path");
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0,
           "save + attach");
    ASSERT(graph_add_node(g, "A") != 0, "add A");
    graph_destroy(g);

    char wal_path[540];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    FILE *wf = fopen(wal_path, "ab");
    ASSERT(wf != NULL, "open wal");
    const unsigned char torn[] = {1, 0xff, 0x00, 0x00, 0x00, 0x07};
    fwrite(torn, 1, sizeof(torn), wf);
    fclose(wf);

    GV_GraphDB *r = graph_load(path);
    ASSERT(r && graph_node_count(r) == 1, "replay stops at torn tail");
    ASSERT(graph_add_node(r, "B") != 0, "append after recovery");
    graph_destroy(r);

    GV_GraphDB *r2 = graph_load(path);
    int ok = r2 && graph_node_count(r2) == 2;
    if (r2) graph_destroy(r2);
    unlink_with_wal(path);
    ASSERT(ok, "post-recovery append replayed after the torn tail was cut");
    return 0;
}

static int test_wal_failure_not_applied(void) {
#ifdef __linux__
    if (access("/dev/full", W_OK) != 0) return 0;
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_full", ".gvgr") == 0,
           "temp path");
    char wal_path[540];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    unlink(wal_path);
    if (symlink("/dev/full", wal_path) != 0) return 0;

    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_wal_attach(g, path) == 0, "attach to /dev/full");
    ASSERT(graph_add_node(g, "X") == 0, "add_node fails when the WAL write fails");
    ASSERT(graph_node_count(g) == 0, "failed add_node was not applied");
    graph_destroy(g);
    unlink(wal_path);
#endif
    return 0;
}

static int test_snapshot_atomic(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphsnap_atomic", ".gvgr") == 0,
           "temp path");
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_add_node(g, "A") != 0, "add A");
    ASSERT(graph_save(g, path) == 0, "first save");

    char tmp_path[540];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    ASSERT(access(tmp_path, F_OK) != 0, "no temp file left behind");
    ASSERT(gv_test_mkdir(tmp_path) == 0, "block temp path");
    ASSERT(graph_add_node(g, "B") != 0, "add B");
    ASSERT(graph_save(g, path) != 0, "save fails when the temp file cannot be created");
    rmdir(tmp_path);
    graph_destroy(g);

    GV_GraphDB *r = graph_load(path);
    int ok = r && graph_node_count(r) == 1;
    if (r) graph_destroy(r);
    unlink_with_wal(path);
    ASSERT(ok, "previous snapshot still loads after a failed save");
    return 0;
}

int main(void) {
    if (test_wal_replay_after_crash() != 0) return 1;
    printf("ok: WAL replay after crash\n");
    if (test_wal_checkpoint_on_save() != 0) return 1;
    printf("ok: WAL checkpoint on save\n");
    if (test_wal_large_record() != 0) return 1;
    printf("ok: WAL large record\n");
    if (test_wal_torn_tail() != 0) return 1;
    printf("ok: WAL torn tail cut on recovery\n");
    if (test_wal_failure_not_applied() != 0) return 1;
    printf("ok: WAL failure does not apply mutation\n");
    if (test_snapshot_atomic() != 0) return 1;
    printf("ok: atomic snapshot\n");
    printf("All graph-WAL tests PASSED\n");
    return 0;
}
