/**
 * @file test_scroll_cursor.c
 * @brief Scroll cursor paging: full pages, rows inserted meanwhile, exhaustion, close and bad arguments.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "storage/database.h"
#include "storage/scroll_cursor.h"
#include "storage/transaction.h"
#include "core/types.h"

#define ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return -1; \
        } \
    } while (0)

#define DIM       4
#define N_INIT  500
#define PAGE_SZ  50

static void make_vec(float *buf, size_t id) {
    for (int d = 0; d < DIM; d++) {
        buf[d] = (float)id;
    }
}

static int test_full_scroll(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db_open");

    float vec[DIM];
    for (size_t i = 0; i < N_INIT; i++) {
        make_vec(vec, i);
        ASSERT(db_add_vector(db, vec, DIM) == 0, "db_add_vector");
    }
    ASSERT((size_t)db->count == N_INIT, "count after inserts");

    GV_ScrollCursor cursor;
    ASSERT(gv_db_cursor_open(db, NULL, PAGE_SZ, &cursor) == 0, "cursor_open");
    ASSERT(cursor.exhausted == 0, "not exhausted initially");
    ASSERT(cursor.page_size == PAGE_SZ, "page_size stored");
    ASSERT(cursor.snapshot_count == N_INIT, "snapshot_count == N_INIT");

    int seen[N_INIT];
    memset(seen, 0, sizeof(seen));

    GV_SearchResult *page = (GV_SearchResult *)malloc(PAGE_SZ * sizeof(GV_SearchResult));
    ASSERT(page != NULL, "alloc page buffer");

    size_t total = 0;
    int pages = 0;

    while (!cursor.exhausted) {
        size_t n = 0;
        ASSERT(gv_db_cursor_next(db, &cursor, page, &n) == 0, "cursor_next");
        ASSERT(n <= PAGE_SZ, "page count <= page_size");

        for (size_t j = 0; j < n; j++) {
            size_t id = page[j].id;
            ASSERT(id < N_INIT, "id in valid range");
            ASSERT(seen[id] == 0, "no duplicate id");
            seen[id] = 1;
        }

        total += n;
        pages++;

        ASSERT(pages <= N_INIT + 1, "too many pages");
    }

    ASSERT(total == N_INIT, "total == N_INIT");
    ASSERT(pages == N_INIT / PAGE_SZ, "correct page count");

    size_t n_after = 0;
    ASSERT(gv_db_cursor_next(db, &cursor, page, &n_after) == 0, "cursor_next after exhaustion");
    ASSERT(n_after == 0, "zero results after exhaustion");

    free(page);
    gv_db_cursor_close(&cursor);
    ASSERT(cursor.page_size == 0, "cursor zeroed after close");

    db_close(db);
    return 0;
}

static int test_snapshot_isolation(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db_open");

    float vec[DIM];
    for (size_t i = 0; i < N_INIT; i++) {
        make_vec(vec, i);
        ASSERT(db_add_vector(db, vec, DIM) == 0, "insert pre-cursor");
    }

    GV_ScrollCursor cursor;
    ASSERT(gv_db_cursor_open(db, NULL, PAGE_SZ, &cursor) == 0, "cursor_open");

    for (size_t i = N_INIT; i < N_INIT + 100; i++) {
        make_vec(vec, i);
        ASSERT(db_add_vector(db, vec, DIM) == 0, "insert post-cursor");
    }

    GV_SearchResult *page = (GV_SearchResult *)malloc(PAGE_SZ * sizeof(GV_SearchResult));
    ASSERT(page != NULL, "alloc page buffer");

    size_t total = 0;
    int seen[N_INIT];
    memset(seen, 0, sizeof(seen));

    while (!cursor.exhausted) {
        size_t n = 0;
        ASSERT(gv_db_cursor_next(db, &cursor, page, &n) == 0, "cursor_next");
        for (size_t j = 0; j < n; j++) {
            size_t id = page[j].id;
            ASSERT(id < N_INIT, "snapshot isolation: id < N_INIT");
            ASSERT(seen[id] == 0, "no duplicate id");
            seen[id] = 1;
        }
        total += n;
    }

    ASSERT(total == N_INIT, "snapshot total == N_INIT");

    free(page);
    gv_db_cursor_close(&cursor);
    db_close(db);
    return 0;
}

static int test_invalid_args(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db_open");

    GV_ScrollCursor cursor;

    ASSERT(gv_db_cursor_open(NULL, NULL, PAGE_SZ, &cursor) == -1, "NULL db");
    ASSERT(gv_db_cursor_open(db, NULL, 0, &cursor) == -1, "zero page_size");
    ASSERT(gv_db_cursor_open(db, NULL, PAGE_SZ, NULL) == -1, "NULL out");

    ASSERT(gv_db_cursor_open(db, NULL, PAGE_SZ, &cursor) == 0, "valid open");

    GV_SearchResult res;
    size_t n = 0;
    ASSERT(gv_db_cursor_next(NULL, &cursor, &res, &n) == -1, "NULL db");
    ASSERT(gv_db_cursor_next(db, NULL, &res, &n) == -1, "NULL cursor");
    ASSERT(gv_db_cursor_next(db, &cursor, NULL, &n) == -1, "NULL out");
    ASSERT(gv_db_cursor_next(db, &cursor, &res, NULL) == -1, "NULL n");

    gv_db_cursor_close(NULL);
    gv_db_cursor_close(&cursor);

    db_close(db);
    return 0;
}

static int test_empty_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db_open");

    GV_ScrollCursor cursor;
    ASSERT(gv_db_cursor_open(db, NULL, PAGE_SZ, &cursor) == 0, "cursor_open on empty db");

    GV_SearchResult page[PAGE_SZ];
    size_t n = 999;
    ASSERT(gv_db_cursor_next(db, &cursor, page, &n) == 0, "cursor_next on empty db");
    ASSERT(n == 0, "zero results on empty db");
    ASSERT(cursor.exhausted != 0, "exhausted on empty db");

    gv_db_cursor_close(&cursor);
    db_close(db);
    return 0;
}

static int test_generation_counter(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db_open");
    ASSERT(db->generation == 0, "initial generation == 0");

    float vec[DIM];
    make_vec(vec, 0);
    ASSERT(db_add_vector(db, vec, DIM) == 0, "insert");
    ASSERT(db->generation == 1, "generation after insert");

    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete");
    ASSERT(db->generation == 2, "generation after delete");

    db_close(db);
    return 0;
}

/** @brief Pages by offset list every live row once around deleted blocks and waiting transaction deletes. */
static int test_scroll_offsets_with_deletes(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db_open");
    float vec[DIM];
    const size_t n = 5000;
    for (size_t i = 0; i < n; i++) {
        make_vec(vec, i);
        ASSERT(db_add_vector(db, vec, DIM) == 0, "insert");
    }
    for (size_t i = 0; i < n; i++)
        if ((i >= 900 && i < 3200) || i % 7 == 0) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
    GV_ScrollResult page[300];
    GV_DBTxn *reader = NULL;
    for (int round = 0; round < 2; round++) {
        size_t want = 0, offset = 0;
        for (int got; (got = db_scroll(db, offset, 300, page)) > 0; offset += (size_t)got) {
            for (int i = 0; i < got; i++, want++) {
                while ((want >= 900 && want < 3200) || want % 7 == 0 || (round && want == 4001)) want++;
                ASSERT(page[i].index == want, "next live row");
            }
        }
        ASSERT(offset + (size_t)round == database_live_count(db) && db_scroll(db, n, 300, page) == 0, "every live row once");
        if (round) break;
        reader = db_begin(db);
        GV_DBTxn *t = db_begin(db);
        ASSERT(db_txn_delete(t, 4001) == 0 && db_commit(t) == GV_TXN_OK, "delete in a transaction");
    }
    db_rollback(reader);
    db_close(db);
    return 0;
}

int main(void) {
    int failed = 0;

#define RUN(fn) \
    do { \
        printf("  %-45s", #fn); \
        if ((fn)() == 0) { \
            printf("PASS\n"); \
        } else { \
            printf("FAIL\n"); \
            failed++; \
        } \
    } while (0)

    printf("scroll_cursor tests\n");
    RUN(test_full_scroll);
    RUN(test_snapshot_isolation);
    RUN(test_invalid_args);
    RUN(test_empty_db);
    RUN(test_generation_counter);
    RUN(test_scroll_offsets_with_deletes);

    if (failed == 0) {
        printf("All tests passed.\n");
        return 0;
    } else {
        printf("%d test(s) FAILED.\n", failed);
        return 1;
    }
}
