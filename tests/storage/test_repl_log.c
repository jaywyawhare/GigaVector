#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "storage/repl_log.h"
#include "../test_tmp.h"

static int failures = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", (m)); failures++; } } while (0)

typedef struct {
    uint64_t index[16];
    uint64_t term[16];
    size_t n;
} Seen;

static int collect(void *ctx, uint64_t index, uint64_t term, const uint8_t *rec, size_t len) {
    Seen *s = (Seen *)ctx;
    if (s->n >= 16 || len != 1 || rec[0] != (uint8_t)index) return -1;
    s->index[s->n] = index;
    s->term[s->n] = term;
    s->n++;
    return 0;
}

int main(void) {
    char db_path[512];
    gv_test_make_temp_path(db_path, sizeof(db_path), "gv_repl_log", ".gv");
    gv_test_remove_db(db_path);
    GV_Database *db = db_open(db_path, 4, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open db with WAL");
    if (db == NULL) return 1;

    GV_ReplLog *log = repl_log_open(db);
    CHECK(log != NULL, "open repl log");
    if (log != NULL) {
        uint8_t r[8];
        for (uint8_t i = 0; i < 6; i++) {
            r[0] = i;
            CHECK(repl_log_append(log, i, 1, r, 1) == 0, "append");
        }
        CHECK(repl_log_commit(log, 2, 0) == 0, "commit through 2");
        CHECK(repl_log_truncate(log, 4) == 0, "truncate divergent suffix from 4");
        r[0] = 4;
        CHECK(repl_log_append(log, 4, 2, r, 1) == 0, "append replacement entry 4 (term 2)");
        repl_log_close(log);
    }

    char repl_path[600];
    snprintf(repl_path, sizeof(repl_path), "%s.repl", db_wal_path(db));
    FILE *f = fopen(repl_path, "ab");
    CHECK(f != NULL, "open repl file for tearing");
    if (f != NULL) {
        fwrite("\x47\x56\x52\x4c\x01\x00", 1, 6, f);
        fclose(f);
    }

    log = repl_log_open(db);
    CHECK(log != NULL, "reopen repl log");
    if (log != NULL) {
        Seen seen;
        memset(&seen, 0, sizeof(seen));
        uint64_t applied = 99;
        CHECK(repl_log_load(log, &applied, collect, &seen) == 0, "load");
        CHECK(applied == 2, "applied index restored from the commit marker");
        CHECK(seen.n == 3, "entries 2..4 survive (5 was truncated)");
        if (seen.n == 3) {
            CHECK(seen.index[0] == 2 && seen.index[2] == 4, "indices in order");
            CHECK(seen.term[2] == 2, "replacement entry keeps its new term");
        }
        CHECK(repl_log_commit(log, 5, 1) == 0, "commit everything");
        repl_log_close(log);

        log = repl_log_open(db);
        memset(&seen, 0, sizeof(seen));
        CHECK(log != NULL && repl_log_load(log, &applied, collect, &seen) == 0, "load after full commit");
        CHECK(applied == 5 && seen.n == 0, "nothing pending after full commit");
        repl_log_close(log);
    }

    log = repl_log_open(db);
    CHECK(log != NULL, "open repl log for compaction");
    if (log != NULL) {
        uint64_t applied = 0;
        CHECK(repl_log_load(log, &applied, NULL, NULL) == 0, "load before compaction");
        size_t big = 256u * 1024u;
        uint8_t *payload = (uint8_t *)calloc(1, big);
        CHECK(payload != NULL, "alloc compaction payload");
        uint64_t idx = applied;
        for (int i = 0; payload != NULL && i < 20; i++, idx++) {
            CHECK(repl_log_append(log, idx, 3, payload, big) == 0, "append large entry");
        }
        free(payload);
        uint64_t last = idx - 1;
        CHECK(repl_log_commit(log, last + 1, 1) == 0, "commit compacts the log");
        long sz = gv_test_file_size(repl_path);
        CHECK(sz >= 0 && sz < 4096, "log rewritten to a single commit marker");
        uint8_t r1 = (uint8_t)(last + 1);
        CHECK(repl_log_append(log, last + 1, 3, &r1, 1) == 0, "append after compaction reaches the new file");
        repl_log_close(log);

        log = repl_log_open(db);
        Seen seen;
        memset(&seen, 0, sizeof(seen));
        CHECK(log != NULL && repl_log_load(log, &applied, collect, &seen) == 0, "load after compaction");
        CHECK(applied == last + 1, "commit marker survives compaction");
        CHECK(seen.n == 1 && seen.index[0] == last + 1, "post-compaction append survives reopen");
        repl_log_close(log);
    }

#ifndef _WIN32
    remove(repl_path);
    log = repl_log_open(db);
    CHECK(log != NULL, "open repl log for a full disk");
    if (log != NULL) {
        uint8_t rec = 0;
        CHECK(repl_log_append(log, 0, 1, &rec, 1) == 0, "append before the disk fills");
        long whole = gv_test_file_size(repl_path);
        CHECK(gv_test_cap_file_size(whole + 10) == 0, "fill the disk");
        rec = 1;
        int rc = repl_log_append(log, 1, 1, &rec, 1);
        CHECK(gv_test_cap_file_size(-1) == 0, "make room");
        CHECK(rc != 0, "append on a full disk fails");
        CHECK(gv_test_file_size(repl_path) == whole, "and leaves no part of its frame");
        CHECK(repl_log_append(log, 1, 1, &rec, 1) == 0, "append once there is room");
        repl_log_close(log);

        log = repl_log_open(db);
        Seen seen;
        uint64_t applied = 0;
        memset(&seen, 0, sizeof(seen));
        CHECK(log != NULL && repl_log_load(log, &applied, collect, &seen) == 0, "load after a full disk");
        CHECK(seen.n == 2, "every acknowledged entry is there");
        repl_log_close(log);
    }
#endif

    db_close(db);
    gv_test_remove_db(db_path);
    if (failures == 0) printf("test_repl_log: all passed\n");
    return failures ? 1 : 0;
}
