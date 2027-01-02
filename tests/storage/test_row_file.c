/**
 * @file test_row_file.c
 * @brief GV_ROW_FILE=1: HNSW and RaBitQ databases with their vectors in a file answer like ones with them on the heap.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../test_tmp.h"
#include "core/compat.h"
#include "storage/database.h"
#include "storage/db_internal.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define DIM 64
#define N 3000
#define K 10

static float g_rows[(N + 200) * DIM];

/** @brief Rows around 20 centres, the same on every run. */
static void fill_rows(void) {
    uint32_t s = 12345;
    for (size_t i = 0; i < N + 200; ++i)
        for (size_t d = 0; d < DIM; ++d) {
            s = s * 1664525u + 1013904223u;
            g_rows[i * DIM + d] = (float)((i % 20 * 31 + d * 7) % 17) + (float)(s >> 20) / 4096.0f;
        }
}

/** @brief Write, update, delete, reopen and compact at @p path; the answers of both states go to @p ids and @p dist. */
static int run_database(const char *path, GV_IndexType type, int in_file, size_t *ids, float *dist) {
    GV_Database *db = db_open(path, DIM, type);
    ASSERT(db != NULL, "open");
    ASSERT(soa_storage_file_backed(db_row_store(db)) == in_file, "where new rows go");
    ASSERT(db_add_vectors(db, g_rows, N, DIM) == 0 && db_wait_indexed(db) == 0, "insert");
    ASSERT(db_update_vector(db, 7, g_rows + N * DIM, DIM) == 0, "update a row of this process");
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);

    db = db_open(path, DIM, type);
    ASSERT(db != NULL && soa_storage_file_backed(db_row_store(db)) == in_file, "reopen");
    ASSERT(db_add_vectors(db, g_rows + (N + 1) * DIM, 150, DIM) == 0, "insert after reopen");
    ASSERT(db_update_vector(db, 11, g_rows + (N + 160) * DIM, DIM) == 0, "update a row of the snapshot");
    for (size_t i = 100; i < 200; ++i) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
    ASSERT(db_wait_indexed(db) == 0, "index");
    db_set_exact_search_threshold(db, 1000000);
    for (int round = 0; round < 2; ++round) {
        for (size_t q = 0; q < 50; ++q) {
            GV_SearchResult r[K];
            memset(r, 0, sizeof(r));
            ASSERT(db_search(db, g_rows + q * 61 * DIM, K, r, GV_DISTANCE_EUCLIDEAN) == K, "search");
            for (size_t j = 0; j < K; ++j) {
                *ids++ = r[j].id;
                *dist++ = r[j].distance;
            }
            gv_search_results_free(r, K);
        }
        if (round == 0) ASSERT(db_compact(db) == 0, "compact");
        ASSERT(soa_storage_file_backed(db_row_store(db)) == in_file, "where the compacted rows are");
    }
    db_close(db);
    return 0;
}

static int test_row_file_same_answers(GV_IndexType type) {
#ifdef _WIN32
    (void)type;
    return 0;
#else
    static size_t ids[2][2 * 50 * K];
    static float dist[2][2 * 50 * K];
    char dir[512], path[2][600];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_row_file") == 0, "dir");
    fill_rows();
    for (int i = 0; i < 2; ++i) {
        snprintf(path[i], sizeof(path[i]), "%s/%d.db", dir, i);
        ASSERT(gv_test_setenv("GV_ROW_FILE", i ? "1" : "0") == 0, "setenv");
        if (run_database(path[i], type, i, ids[i], dist[i]) != 0) return -1;
    }
    ASSERT(memcmp(ids[0], ids[1], sizeof(ids[0])) == 0, "same rows");
    ASSERT(memcmp(dist[0], dist[1], sizeof(dist[0])) == 0, "same distances");
    gv_test_rmrf(dir);
    return 0;
#endif
}

int main(void) {
    int passed = (test_row_file_same_answers(GV_INDEX_TYPE_HNSW) == 0) + (test_row_file_same_answers(GV_INDEX_TYPE_RABITQ) == 0);
    printf("%d/2 tests passed\n", passed);
    return passed == 2 ? 0 : 1;
}
