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

    uint64_t d = graph_add_node(g, "Person");
    ASSERT(d, "add node d");
    ASSERT(graph_remove_node(g, b) == 0, "remove b");
    ASSERT(graph_remove_edge(g, e2) == 0, "remove edge e2");

    graph_destroy(g);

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

    uint64_t f = graph_add_node(r, "Person");
    ASSERT(f > 0, "post-recovery mutation");
    graph_destroy(r);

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

    ASSERT(graph_save(g, path) == 0, "checkpointing save");

    graph_destroy(g);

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
    gv_test_remove_db(path);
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
    gv_test_remove_db(path);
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

/** @brief Changes logged after one that hit a full disk survive a reload. */
static int test_wal_full_disk(void) {
#ifndef _WIN32
    char path[512], wal_path[540];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_nospace", ".gvgr") == 0, "temp path");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0, "save + attach");
    ASSERT(graph_add_node(g, "A") != 0, "add A");
    long whole = gv_test_file_size(wal_path);
    for (int pass = 0; pass < 2; ++pass) {
        ASSERT(gv_test_cap_file_size(whole + 5) == 0, "fill the disk");
        uint64_t failed = graph_add_node(g, "a label longer than what is left on the disk");
        ASSERT(gv_test_cap_file_size(-1) == 0, "make room");
        ASSERT(failed == 0, "add fails on a full disk");
        ASSERT(gv_test_file_size(wal_path) == whole, "and leaves no part of its record");
        ASSERT(graph_add_node(g, "B") != 0, "add once there is room");
        graph_destroy(g);
        g = graph_load(path);
        ASSERT(g && graph_node_count(g) == (size_t)pass + 2, "every acknowledged node is replayed");
        whole = gv_test_file_size(wal_path);
    }
    graph_destroy(g);
    gv_test_remove_db(path);
#endif
    return 0;
}

static int test_snapshot_atomic(void) {
    char dir[512], path[600];
    ASSERT(gv_test_make_temp_path(dir, sizeof(dir), "gv_graphsnap_atomic", "") == 0,
           "temp dir path");
    ASSERT(gv_test_mkdir(dir) == 0, "mkdir");
    snprintf(path, sizeof(path), "%s/g.gvgr", dir);
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_add_node(g, "A") != 0, "add A");
    ASSERT(graph_save(g, path) == 0, "first save");
    ASSERT(graph_add_node(g, "B") != 0, "add B");

    int blocked = 0;
#ifndef _WIN32
    if (geteuid() != 0 && chmod(dir, 0500) == 0) {
        blocked = 1;
        ASSERT(graph_save(g, path) != 0, "save fails when the temp file cannot be created");
        chmod(dir, 0700);
    }
#endif
    graph_destroy(g);

    GV_GraphDB *r = graph_load(path);
    int ok = r && graph_node_count(r) == 1;
    if (r) graph_destroy(r);
    gv_test_remove_db(path);
    rmdir(dir);
    ASSERT(ok || !blocked, "previous snapshot still loads after a failed save");
    ASSERT(ok, "snapshot round trip");
    return 0;
}

static int shrink_file(const char *p, long n) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    char *buf = (char *)malloc((size_t)n + 1);
    size_t got = buf ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    if (!buf || got != (size_t)n) { free(buf); return -1; }
    f = fopen(p, "wb");
    int rc = (f && fwrite(buf, 1, (size_t)n, f) == (size_t)n) ? 0 : -1;
    if (f) fclose(f);
    free(buf);
    return rc;
}

static int test_wal_txn_all_or_nothing(void) {
    char path[512], wal_path[540];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_txn", ".gvgr") == 0,
           "temp path");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0, "save + attach");
    ASSERT(graph_add_node(g, "Before") != 0, "single op");
    long before = gv_test_file_size(wal_path);
    GV_GraphWriteTxn *t = graph_write_txn_begin(g);
    uint64_t x = graph_write_txn_add_node(t, "T");
    uint64_t y = graph_write_txn_add_node(t, "T");
    ASSERT(x && y && graph_write_txn_add_edge(t, x, y, "E", 1.0f) != 0, "stage");
    ASSERT(graph_write_txn_commit(t) == 0, "commit");
    graph_destroy(g);
    long after = gv_test_file_size(wal_path);
    ASSERT(before > 0 && after > before + 20, "txn appended");

    ASSERT(shrink_file(wal_path, after - 3) == 0, "truncate");
    GV_GraphDB *r = graph_load(path);
    ASSERT(r != NULL, "load");
    uint64_t ids[4];
    ASSERT(graph_node_count(r) == 1 && graph_find_nodes_by_label(r, "T", ids, 4) == 0,
           "partial txn frame is not applied");
    graph_destroy(r);
    gv_test_remove_db(path);
    return 0;
}

static int test_wal_crc_rejects_corruption(void) {
    char path[512], wal_path[540];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_crc", ".gvgr") == 0,
           "temp path");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0, "save + attach");
    ASSERT(graph_add_node(g, "A") != 0, "add A");
    long mid = gv_test_file_size(wal_path);
    ASSERT(graph_add_node(g, "BBBB") != 0, "add B");
    graph_destroy(g);

    FILE *f = fopen(wal_path, "r+b");
    ASSERT(f != NULL, "open wal");
    long end = gv_test_file_size(wal_path);
    ASSERT(end > mid + 2, "second frame present");
    fseek(f, end - 2, SEEK_SET);
    fputc('Z', f);
    fclose(f);

    GV_GraphDB *r = graph_load(path);
    uint64_t ids[2];
    int ok = r && graph_node_count(r) == 1 && graph_find_nodes_by_label(r, "A", ids, 2) == 1;
    if (r) graph_destroy(r);
    int cut = gv_test_file_size(wal_path) == mid;
    gv_test_remove_db(path);
    ASSERT(ok, "corrupt frame (bad CRC) is not applied");
    ASSERT(cut, "corrupt tail is cut on recovery");
    return 0;
}

static int test_wal_legacy_frames_replay(void) {
    char path[512], wal_path[540];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphwal_legacy", ".gvgr") == 0,
           "temp path");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0, "save");
    graph_destroy(g);
    const unsigned char rec[] = {1, 13, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 'L'};
    ASSERT(gv_test_write_file(wal_path, rec, sizeof(rec)) == 0, "write wal");
    GV_GraphDB *r = graph_load(path);
    int ok = r && graph_get_node(r, 7) != NULL;
    ok = ok && graph_add_node(r, "M") != 0;
    if (r) graph_destroy(r);
    GV_GraphDB *r2 = graph_load(path);
    ok = ok && r2 && graph_node_count(r2) == 2;
    if (r2) graph_destroy(r2);
    gv_test_remove_db(path);
    ASSERT(ok, "legacy frames replay and mix with new frames");
    return 0;
}

static int check_values(const GV_GraphDB *g, uint64_t n, uint64_t m, uint64_t e) {
    static const double want[] = {123456789.5, 1.0 / 7.0, -1.7976931348623157e308, 5e-324, 1e15, 2.0};
    char key[8];
    for (int i = 0; i < 6; i++) {
        snprintf(key, sizeof(key), "f%d", i);
        ASSERT(graph_get_node_prop_float64(g, n, key, -1) == want[i], "node float");
        ASSERT(graph_get_edge_prop_float64(g, e, key, -1) == want[i], "edge float");
    }
    const GV_GraphNode *x = graph_get_node(g, n), *y = graph_get_node(g, m);
    ASSERT(x && x->label_count == 1 && strcmp(x->label, "Second") == 0, "the primary label was removed");
    ASSERT(y && y->label_count == 2 && strcmp(y->label, "First") == 0 && strcmp(y->labels[1], "Extra") == 0, "a label was added");
    uint64_t id;
    ASSERT(graph_find_nodes_by_label(g, "First", &id, 1) == 1 && id == m, "label index");
    ASSERT(graph_find_nodes_by_label(g, "Second", &id, 1) == 1 && id == n, "label index");
    const GV_GraphEdge *z = graph_get_edge(g, e);
    ASSERT(z && z->label_count == 1 && strcmp(z->label, "NOW") == 0, "edge labels");
    GV_GraphInterval iv;
    ASSERT(graph_get_edge_interval(g, e, &iv) == 0 && iv.valid_from == -5 && iv.valid_to == 70 && iv.recorded_from == 3 &&
           iv.recorded_to == GV_GRAPH_TIME_MAX, "interval");
    uint64_t out[2];
    ASSERT(graph_get_neighbors_as_of(g, n, 1, NULL, (GV_GraphAsOf){69, 3}, out, NULL, 2) == 1 && out[0] == m, "holds");
    ASSERT(graph_get_neighbors_as_of(g, n, 1, NULL, (GV_GraphAsOf){70, 3}, out, NULL, 2) == 0, "ended");
    return 0;
}

/** Floats, label changes and edge intervals come back unchanged from the log and from a snapshot. */
static int test_values_survive(void) {
    static const double vals[] = {123456789.5, 1.0 / 7.0, -1.7976931348623157e308, 5e-324, 1e15, 2.0};
    char path[512], key[8];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_graphval", ".gvgr") == 0, "temp path");
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0, "attach");
    uint64_t n = graph_add_node(g, "First"), m = graph_add_node(g, "First"), e = graph_add_edge(g, n, m, "WAS", 1.0f);
    for (int i = 0; i < 6; i++) {
        snprintf(key, sizeof(key), "f%d", i);
        ASSERT(graph_set_node_prop_float64(g, n, key, vals[i]) == 0 && graph_set_edge_prop_float64(g, e, key, vals[i]) == 0, "set");
    }
    ASSERT(graph_node_add_label(g, n, "Second") == 0 && graph_node_remove_label(g, n, "First") == 0 &&
           graph_node_add_label(g, m, "Extra") == 0 && graph_edge_add_label(g, e, "NOW") == 0 &&
           graph_edge_remove_label(g, e, "WAS") == 0, "labels");
    GV_GraphInterval first = {0, 1, 0, 1}, iv = {-5, 70, 3, GV_GRAPH_TIME_MAX};
    ASSERT(graph_set_edge_interval(g, e, &first) == 0, "interval");
    GV_GraphWriteTxn *t = graph_write_txn_begin(g);
    ASSERT(graph_write_txn_set_edge_interval(t, e, &iv) == 0 && graph_write_txn_commit(t) == 0, "interval in a transaction");
    ASSERT(check_values(g, n, m, e) == 0, "in memory");
    graph_destroy(g);
    g = graph_load(path);
    ASSERT(g && check_values(g, n, m, e) == 0, "replayed from the log");
    ASSERT(graph_save(g, path) == 0, "save");
    graph_destroy(g);
    g = graph_load(path);
    ASSERT(g && check_values(g, n, m, e) == 0, "loaded from the snapshot");
    graph_destroy(g);
    gv_test_remove_db(path);
    return 0;
}

int main(void) {
    if (test_values_survive() != 0) return 1;
    printf("ok: values survive\n");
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
    if (test_wal_full_disk() != 0) return 1;
    printf("ok: WAL on a full disk\n");
    if (test_snapshot_atomic() != 0) return 1;
    printf("ok: atomic snapshot\n");
    if (test_wal_txn_all_or_nothing() != 0) return 1;
    printf("ok: WAL txn all-or-nothing\n");
    if (test_wal_crc_rejects_corruption() != 0) return 1;
    printf("ok: WAL CRC rejects corruption\n");
    if (test_wal_legacy_frames_replay() != 0) return 1;
    printf("ok: WAL legacy frames replay\n");
    printf("All graph-WAL tests PASSED\n");
    return 0;
}
