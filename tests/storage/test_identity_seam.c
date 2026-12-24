#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include "storage/database.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s\n", (msg)); failures++; } \
    else { printf("ok: %s\n", (msg)); } \
} while (0)

static void fill(float *v, size_t d, float base) {
    for (size_t i = 0; i < d; ++i) v[i] = base + (float)i;
}

/** @brief Ids survive save and reopen: in a ".ids" sidecar for stream snapshots, inside the file for page snapshots. */
static void round_trip(GV_IndexType type, int sidecar, const float *a, const float *b) {
    const size_t D = 4;
    char path[512], idspath[528];
    gv_test_make_temp_path(path, sizeof(path), "test_identity_seam", ".db");
    snprintf(idspath, sizeof(idspath), "%s.ids", path);
    gv_test_remove_db(path);

    GV_Database *db = db_open(path, D, type);
    ASSERT(db != NULL, "file db_open");
    db_add_vector_with_id(db, "docX:0000", a, D);
    db_add_vector_with_id(db, "docX:0001", b, D);
    ASSERT(db_save(db, path) == 0, "db_save");
    db_close(db);
    ASSERT((access(idspath, F_OK) == 0) == sidecar, ".ids sidecar only for stream snapshots");

    db = db_open(path, D, type);
    ASSERT(db != NULL, "reopen file db");
    size_t at = 999;
    ASSERT(db_get_index_by_id(db, "docX:0001", &at) == 0 && at == 1, "id map survived save/load (docX:0001 -> 1)");
    db_close(db);
    gv_test_remove_db(path);
}

/** @brief Deleting a document works for ids of any length and leaves documents whose id only starts the same. */
static void long_doc_id(const float *v) {
    const size_t D = 4;
    char doc[301], id[320];
    memset(doc, 'd', sizeof(doc) - 1);
    doc[sizeof(doc) - 1] = '\0';
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open for long ids");
    for (int i = 0; i < 2; ++i) {
        snprintf(id, sizeof(id), "%s:%04d", doc, i);
        ASSERT(db_add_vector_with_id(db, id, v, D) == 0, "add a chunk of the long document");
    }
    snprintf(id, sizeof(id), "%sx:0000", doc);
    ASSERT(db_add_vector_with_id(db, id, v, D) == 0, "add a chunk of its neighbour");
    ASSERT(db_delete_by_doc(db, doc) == 2, "delete_by_doc removes both chunks of a 300 byte id");
    size_t at;
    ASSERT(db_get_index_by_id(db, id, &at) == 0, "the neighbour stays");
    doc[70] = '\0';
    ASSERT(db_delete_by_doc(db, doc) == 0, "a prefix of the id is another document");
    db_close(db);
}

int main(void) {
    const size_t D = 4;
    float a[4], b[4], c[4];
    fill(a, D, 1.0f); fill(b, D, 2.0f); fill(c, D, 3.0f);

    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL, "db_open");

    ASSERT(db_add_vector_with_id(db, "docA:0000", a, D) == 0, "add docA:0000");
    ASSERT(db_add_vector_with_id(db, "docA:0001", b, D) == 0, "add docA:0001");
    ASSERT(db_add_vector_with_id(db, "docB:0000", c, D) == 0, "add docB:0000");

    size_t idx = 999;
    ASSERT(db_get_index_by_id(db, "docA:0001", &idx) == 0 && idx == 1, "resolve docA:0001 -> 1");
    ASSERT(db_get_index_by_id(db, "nope", &idx) != 0, "resolve missing id fails");

    int deleted = db_delete_by_doc(db, "docA");
    ASSERT(deleted == 2, "delete_by_doc(docA) removes 2");
    ASSERT(db_get_index_by_id(db, "docA:0000", &idx) != 0, "docA:0000 gone from map");
    ASSERT(db_get_index_by_id(db, "docB:0000", &idx) == 0, "docB:0000 still present");

    ASSERT(db_delete_by_id(db, "docB:0000") == 0, "delete_by_id(docB:0000)");
    ASSERT(db_get_index_by_id(db, "docB:0000", &idx) != 0, "docB:0000 gone after delete_by_id");

    db_close(db);

    round_trip(GV_INDEX_TYPE_FLAT, 1, a, b);
    round_trip(GV_INDEX_TYPE_HNSW, 0, a, b);

    long_doc_id(a);

    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL IDENTITY-SEAM TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
