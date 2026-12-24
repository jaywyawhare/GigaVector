#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "core/log.h"
#include "storage/database.h"
#include "../test_tmp.h"

#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n  last error: %s\n", __FILE__, __LINE__, #c, gv_last_error()); return 1; } } while (0)

/** @brief 1 when the last open failed and its reason mentions @p a and @p b. */
static int why(const GV_Database *db, const char *a, const char *b) {
    return db == NULL && strstr(gv_last_error(), a) != NULL && strstr(gv_last_error(), b) != NULL;
}

int main(void) {
    char dir[256], path[512], missing[512];
    CHECK(gv_test_mkdtemp(dir, sizeof(dir), "gv_open_err") == 0);
    snprintf(path, sizeof(path), "%s/db", dir);
    snprintf(missing, sizeof(missing), "%s/no/such/dir/db", dir);

    CHECK(why(db_open(missing, 4, GV_INDEX_TYPE_HNSW), "no/such/dir", "No such file"));
    CHECK(why(db_open(NULL, 0, GV_INDEX_TYPE_HNSW), "dimension", ""));
    CHECK(why(db_open(path, 0, GV_INDEX_TYPE_HNSW), "no readable snapshot", path));
    CHECK(rmdir(dir) == 0 && gv_test_mkdir(dir) == 0);
    CHECK(why(db_open(NULL, 4, GV_INDEX_TYPE_IVFDISK), "IVFDISK", "path"));
    CHECK(why(db_open(NULL, 4, (GV_IndexType)99), "99", "range"));
    GV_IVFPQConfig bad = { .nlist = 8, .m = 3, .nbits = 8, .nprobe = 1, .train_iters = 1 };
    CHECK(why(db_open_with_ivfpq_config(NULL, 4, GV_INDEX_TYPE_IVFPQ, &bad), "dimension 4", "configuration"));

    const float v[4] = { 1, 2, 3, 4 };
    GV_Database *db = db_open(path, 4, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL && gv_last_error()[0] == '\0' && db_add_vector(db, v, 4) == 0);
    CHECK(why(db_open(path, 4, GV_INDEX_TYPE_HNSW), "already open", path));
    db_close(db);
    CHECK(why(db_open(path, 5, GV_INDEX_TYPE_HNSW), "another dimension", ".wal"));
    CHECK(gv_test_file_size(path) < 0);
    db = db_open(path, 0, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL && db->dimension == 4 && db->index_type == GV_INDEX_TYPE_HNSW && db->count == 1);
    db_close(db);

    db = db_open(path, 4, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL && gv_last_error()[0] == '\0' && db_save(db, NULL) == 0);
    db_close(db);
    CHECK(why(db_open(path, 5, GV_INDEX_TYPE_HNSW), "dimension mismatch", "file has 4"));
    CHECK(why(db_open(path, 4, GV_INDEX_TYPE_FLAT), "index-type mismatch", ""));
    db = db_open(path, 0, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL && db->dimension == 4 && db->index_type == GV_INDEX_TYPE_HNSW && db->count == 1);
    db_close(db);
    CHECK(why(db_open_mmap(missing, 4, GV_INDEX_TYPE_HNSW), "cannot map", "No such file"));

    FILE *f = fopen(path, "r+b");
    CHECK(f != NULL && fputs("garbage!", f) >= 0 && fclose(f) == 0);
    CHECK(why(db_open(path, 4, GV_INDEX_TYPE_HNSW), "db_open", path));
    CHECK(why(db_open(path, 0, GV_INDEX_TYPE_HNSW), "header", path));
    gv_last_error_clear();
    CHECK(gv_last_error()[0] == '\0');
    gv_test_rmrf(dir);
    printf("all open error tests passed\n");
    return 0;
}
