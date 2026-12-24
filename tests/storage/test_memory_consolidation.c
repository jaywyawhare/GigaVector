/**
 * @file test_memory_consolidation.c
 * @brief Unit tests for memory consolidation (memory_consolidation.h).
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "storage/database.h"
#include "storage/memory_layer.h"
#include "storage/memory_consolidation.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

#define DIM 4

static GV_MemoryLayer *create_test_layer(GV_Database **out_db) {
    *out_db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!*out_db) return NULL;

    GV_MemoryLayerConfig mlconfig = {0};
    mlconfig.consolidation_threshold = 0.8;
    return memory_layer_create(*out_db, &mlconfig);
}

static void cleanup(GV_MemoryLayer *layer, GV_Database *db) {
    memory_layer_destroy(layer);
    db_close(db);
}

static int test_find_similar_empty(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    GV_MemoryPair pairs[10];
    memset(pairs, 0, sizeof(pairs));
    size_t actual_count = 999;

    int ret = memory_find_similar(layer, 0.5, pairs, 10, &actual_count);
    ASSERT(ret == 0, "find_similar on empty layer should succeed");
    ASSERT(actual_count == 0, "empty layer should return 0 pairs");

    cleanup(layer, db);
    return 0;
}

static int test_find_similar_with_data(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.99f, 0.01f, 0.0f, 0.0f};
    float emb3[DIM] = {0.0f, 0.0f, 0.0f, 1.0f};

    GV_MemoryMetadata meta1;
    memset(&meta1, 0, sizeof(meta1));
    meta1.memory_type = GV_MEMORY_TYPE_FACT;
    meta1.timestamp = time(NULL);
    meta1.importance_score = 0.9;

    char *id1 = memory_add(layer, "The sky is blue", emb1, &meta1, NULL);
    ASSERT(id1 != NULL, "add memory 1");

    char *id2 = memory_add(layer, "The sky appears blue", emb2, NULL, NULL);
    ASSERT(id2 != NULL, "add memory 2");

    char *id3 = memory_add(layer, "Dogs are mammals", emb3, NULL, NULL);
    ASSERT(id3 != NULL, "add memory 3");

    GV_MemoryPair pairs[10];
    memset(pairs, 0, sizeof(pairs));
    size_t actual_count = 0;

    int ret = memory_find_similar(layer, 0.1, pairs, 10, &actual_count);
    ASSERT(ret == 0, "find_similar should succeed");

    memory_pairs_free(pairs, actual_count);
    gv_free(id1);
    gv_free(id2);
    gv_free(id3);
    cleanup(layer, db);
    return 0;
}

static int test_memory_merge(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.9f, 0.1f, 0.0f, 0.0f};

    char *id1 = memory_add(layer, "User likes Python", emb1, NULL, NULL);
    ASSERT(id1 != NULL, "add memory 1");

    char *id2 = memory_add(layer, "User prefers Python over Java", emb2, NULL, NULL);
    ASSERT(id2 != NULL, "add memory 2");

    char *merged_id = memory_merge(layer, id1, id2);
    if (merged_id != NULL) {
        GV_MemoryResult result;
        int ret = memory_get(layer, merged_id, &result);
        if (ret == 0) {
            ASSERT(result.content != NULL, "merged memory should have content");
            float merged_emb[DIM];
            ASSERT(memory_get_embedding(layer, merged_id, merged_emb, DIM) == 0,
                   "merged memory should have embedding");
            int flat = 1;
            for (size_t i = 0; i < DIM; i++) {
                if (fabsf(merged_emb[i] - 0.5f) > 0.01f) {
                    flat = 0;
                    break;
                }
            }
            ASSERT(!flat, "merged embedding should not be flat 0.5");
            memory_result_free(&result);
        }
        gv_free(merged_id);
    }

    gv_free(id1);
    gv_free(id2);
    cleanup(layer, db);
    return 0;
}

static int test_memory_merge_invalid(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    char *result = memory_merge(layer, "nonexistent-1", "nonexistent-2");
    ASSERT(result == NULL, "merge with invalid IDs should return NULL");

    cleanup(layer, db);
    return 0;
}

static int test_memory_link(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.0f, 1.0f, 0.0f, 0.0f};

    char *id1 = memory_add(layer, "Python is a programming language", emb1, NULL, NULL);
    ASSERT(id1 != NULL, "add memory 1");

    char *id2 = memory_add(layer, "Python is used for machine learning", emb2, NULL, NULL);
    ASSERT(id2 != NULL, "add memory 2");

    int ret = memory_link(layer, id1, id2);
    ASSERT(ret == 0, "linking memories should succeed");

    gv_free(id1);
    gv_free(id2);
    cleanup(layer, db);
    return 0;
}

static int test_memory_link_invalid(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    int ret = memory_link(layer, "fake-id-1", "fake-id-2");
    ASSERT(ret == -1, "linking invalid IDs should fail");

    cleanup(layer, db);
    return 0;
}

static int test_memory_archive(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    char *id = memory_add(layer, "Old fact that is no longer relevant", emb, NULL, NULL);
    ASSERT(id != NULL, "add memory");

    int ret = memory_archive(layer, id);
    ASSERT(ret == 0, "archiving memory should succeed");

    gv_free(id);
    cleanup(layer, db);
    return 0;
}

static int test_memory_archive_invalid(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    int ret = memory_archive(layer, "nonexistent-id");
    ASSERT(ret == -1, "archiving non-existent memory should fail");

    cleanup(layer, db);
    return 0;
}

static int test_memory_pairs_free_null(void) {
    memory_pairs_free(NULL, 0);
    memory_pairs_free(NULL, 5);
    memory_pair_free(NULL);
    return 0;
}

static int test_memory_pairs_free_empty(void) {
    GV_MemoryPair pairs[3];
    memset(pairs, 0, sizeof(pairs));
    memory_pairs_free(pairs, 0);
    return 0;
}

static int test_consolidate_pair(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.95f, 0.05f, 0.0f, 0.0f};

    char *id1 = memory_add(layer, "User enjoys hiking", emb1, NULL, NULL);
    ASSERT(id1 != NULL, "add memory 1");

    char *id2 = memory_add(layer, "User likes outdoor activities like hiking", emb2, NULL, NULL);
    ASSERT(id2 != NULL, "add memory 2");

    char *consolidated = memory_consolidate_pair(layer, id1, id2, GV_CONSOLIDATION_MERGE);
    if (consolidated != NULL) {
        gv_free(consolidated);
    }

    gv_free(id1);
    gv_free(id2);
    cleanup(layer, db);
    return 0;
}

/** @brief Update one memory from another while allocation @p fail_at fails (never when negative); @p fired tells whether it did. */
static int update_from_new(long fail_at, int *fired) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.8f, 0.2f, 0.0f, 0.0f};
    GV_MemoryMetadata better = {.memory_type = GV_MEMORY_TYPE_PREFERENCE, .importance_score = 0.75};

    char *id1 = memory_add(layer, "User works at Company A", emb1, NULL, NULL);
    ASSERT(id1 != NULL, "add memory 1");

    char *id2 = memory_add(layer, "User now works at Company B", emb2, &better, NULL);
    ASSERT(id2 != NULL, "add memory 2");

    uint64_t failures = gv_alloc_failures();
    if (fail_at >= 0) gv_alloc_set_fail_after(fail_at);
    int rc = memory_update_from_new(layer, id1, id2);
    gv_alloc_reset_fail();
    *fired = gv_alloc_failures() != failures;

    GV_MemoryResult got;
    int kept = memory_get(layer, id2, &got) == 0;
    if (kept) memory_result_free(&got);
    ASSERT(rc == 0 || kept, "a failed update keeps the new memory");
    int found = memory_get(layer, id1, &got) == 0;
    int taken = found && got.metadata != NULL && got.metadata->memory_type == GV_MEMORY_TYPE_PREFERENCE;
    int moved = found && got.content != NULL && strcmp(got.content, "User now works at Company B") == 0;
    float vec[DIM] = {0};
    moved = moved && memory_get_embedding(layer, id1, vec, DIM) == 0 && memcmp(vec, emb2, sizeof(vec)) == 0;
    int same_id = found && got.memory_id != NULL && strcmp(got.memory_id, id1) == 0;
    if (found) memory_result_free(&got);
    ASSERT(!found || (same_id && (kept || (taken && moved))),
           "the new memory goes only once the old one has its text, embedding and metadata");
    ASSERT(*fired || (rc == 0 && !kept && taken && moved), "the update succeeds and keeps the id of the old memory");

    gv_free(id1);
    gv_free(id2);
    cleanup(layer, db);
    return 0;
}

static int test_memory_update_from_new(void) {
    int fired = 0;
    if (update_from_new(-1, &fired) != 0) return -1;
    fired = 1;
    for (long f = 0; fired; f++) {
        if (update_from_new(f, &fired) == 0) continue;
        fprintf(stderr, "  allocation %ld failed\n", f);
        return -1;
    }
    return 0;
}

/** @brief 1 when @p links holds exactly one link of @p type to @p target. */
static int has_link(const GV_MemoryLink *links, int n, const char *target, GV_MemoryLinkType type) {
    int found = 0;
    for (int i = 0; i < n; i++) found += strcmp(links[i].target_memory_id, target) == 0 && links[i].link_type == type;
    return found == 1;
}

/** @brief Update a linked memory from another linked one while allocation @p fail_at fails (never when negative). */
static int update_linked(long fail_at, int *fired) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");
    char *ids[5];
    for (int i = 0; i < 5; i++) {
        float vec[DIM] = {1.0f, (float)i, 0.0f, 0.0f};
        ids[i] = memory_add(layer, "User enjoys hiking", vec, NULL, NULL);
        ASSERT(ids[i] != NULL, "add memory");
    }
    const char *old = ids[0], *fresh = ids[1], *a = ids[2], *b = ids[3], *c = ids[4];
    ASSERT(memory_link_create(layer, old, a, GV_LINK_SUPPORTS, 0.9f, "first") == 0 &&
           memory_link_create(layer, old, b, GV_LINK_EXTENDS, 0.9f, NULL) == 0 &&
           memory_link_create(layer, old, fresh, GV_LINK_SIMILAR, 0.9f, NULL) == 0 &&
           memory_link_create(layer, fresh, a, GV_LINK_SUPPORTS, 0.8f, NULL) == 0 &&
           memory_link_create(layer, fresh, b, GV_LINK_CAUSAL, 0.8f, NULL) == 0 &&
           memory_link_create(layer, fresh, c, GV_LINK_EXAMPLE, 0.8f, NULL) == 0, "links");

    uint64_t failures = gv_alloc_failures();
    if (fail_at >= 0) gv_alloc_set_fail_after(fail_at);
    int rc = memory_update_from_new(layer, old, fresh);
    gv_alloc_reset_fail();
    *fired = gv_alloc_failures() != failures;
    ASSERT(rc == 0 || *fired, "update");

    GV_MemoryLink links[8];
    int n = memory_link_get(layer, old, links, 8);
    int found = n >= 0;
    ASSERT(found || *fired, "the old memory stays");
    ASSERT(!found || rc != 0 || n == 4, "the links of both memories, none to either of them");
    ASSERT(!found || has_link(links, n, a, GV_LINK_SUPPORTS), "a link both had is there once");
    ASSERT(!found || has_link(links, n, b, GV_LINK_EXTENDS), "an old link stays");
    ASSERT(!found || rc != 0 || has_link(links, n, b, GV_LINK_CAUSAL), "beside a new one of another type");
    ASSERT(!found || rc != 0 || has_link(links, n, c, GV_LINK_EXAMPLE), "a new link is added");
    for (int i = 0; i < n; i++) memory_link_free(&links[i]);
    for (int i = 0; i < 5; i++) gv_free(ids[i]);
    cleanup(layer, db);
    return 0;
}

static int test_update_from_new_keeps_links(void) {
    int fired = 0;
    if (update_linked(-1, &fired) != 0) return -1;
    fired = 1;
    for (long f = 0; fired; f++) {
        if (update_linked(f, &fired) == 0) continue;
        fprintf(stderr, "  allocation %ld failed\n", f);
        return -1;
    }
    return 0;
}

static int test_update_from_new_without_content(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    const float vec[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    char *id = memory_add(layer, "User enjoys hiking", vec, NULL, NULL);
    ASSERT(id != NULL, "add memory");
    const char *key = "memory_id", *bare = "bare";
    ASSERT(db_add_vector_with_rich_metadata(db, vec, DIM, &key, &bare, 1) == 0, "add a row without content");

    ASSERT(memory_update_from_new(layer, id, bare) != 0, "a memory without text updates nothing");
    GV_MemoryResult got;
    ASSERT(memory_get(layer, bare, &got) == 0, "the new memory stays");
    memory_result_free(&got);
    ASSERT(memory_get(layer, id, &got) == 0, "the old memory stays");
    ASSERT(got.content != NULL && strcmp(got.content, "User enjoys hiking") == 0, "with its text");
    memory_result_free(&got);

    gv_free(id);
    cleanup(layer, db);
    return 0;
}

static int test_find_similar_high_threshold(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.0f, 1.0f, 0.0f, 0.0f};

    char *id1 = memory_add(layer, "Cats are felines", emb1, NULL, NULL);
    ASSERT(id1 != NULL, "add memory 1");

    char *id2 = memory_add(layer, "Cars are vehicles", emb2, NULL, NULL);
    ASSERT(id2 != NULL, "add memory 2");

    GV_MemoryPair pairs[10];
    memset(pairs, 0, sizeof(pairs));
    size_t actual_count = 0;

    int ret = memory_find_similar(layer, 0.99, pairs, 10, &actual_count);
    ASSERT(ret == 0, "find_similar with high threshold should succeed");
    (void)actual_count;

    memory_pairs_free(pairs, actual_count);
    gv_free(id1);
    gv_free(id2);
    cleanup(layer, db);
    return 0;
}

static int test_merge_rows_without_content(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");

    const float vec[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    const char *key = "memory_id";
    const char *ids[] = {"bare_1", "bare_2"};
    for (int i = 0; i < 2; i++) {
        ASSERT(db_add_vector_with_rich_metadata(db, vec, DIM, &key, &ids[i], 1) == 0, "add a row without content");
    }

    GV_MemoryResult got;
    memset(&got, 0xA5, sizeof(got));
    ASSERT(memory_get(layer, ids[0], &got) == 0, "get the row");
    ASSERT(got.content == NULL, "missing content reads as NULL");
    ASSERT(got.memory_id != NULL && strcmp(got.memory_id, ids[0]) == 0, "id");
    memory_result_free(&got);

    ASSERT(memory_merge(layer, ids[0], "missing") == NULL, "merge with a missing memory fails");
    char *merged = memory_merge(layer, ids[0], ids[1]);
    ASSERT(merged != NULL, "merge rows without content");
    gv_free(merged);
    cleanup(layer, db);
    return 0;
}

typedef struct {
    GV_MemoryLayer *layer;
    atomic_int done;
} Finder;

static void *find_all(void *arg) {
    Finder *f = (Finder *)arg;
    GV_MemoryPair pairs[4];
    size_t n = 0;
    (void)memory_find_similar(f->layer, 0.5, pairs, 4, &n);
    memory_pairs_free(pairs, n);
    atomic_store(&f->done, 1);
    return NULL;
}

static int test_find_similar_waits_for_writers(void) {
    GV_Database *db;
    GV_MemoryLayer *layer = create_test_layer(&db);
    ASSERT(layer != NULL, "memory layer creation");
    const float vec[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 3; i++) ASSERT(db_add_vector(db, vec, DIM) == 0, "add a row that is no memory");

    Finder f = {.layer = layer};
    pthread_t t;
    pthread_rwlock_wrlock(&db->rwlock);
    ASSERT(pthread_create(&t, NULL, find_all, &f) == 0, "thread");
    struct timespec pause = {0, 100 * 1000 * 1000};
    nanosleep(&pause, NULL);
    int early = atomic_load(&f.done);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_join(t, NULL);
    cleanup(layer, db);
    ASSERT(!early, "rows are not read while a writer holds the lock");
    return 0;
}

int main(void) {
    int failed = 0;
    int passed = 0;

    struct { const char *name; int (*fn)(void); } tests[] = {
        {"test_find_similar_empty",           test_find_similar_empty},
        {"test_find_similar_with_data",       test_find_similar_with_data},
        {"test_memory_merge",                 test_memory_merge},
        {"test_memory_merge_invalid",         test_memory_merge_invalid},
        {"test_memory_link",                  test_memory_link},
        {"test_memory_link_invalid",          test_memory_link_invalid},
        {"test_memory_archive",              test_memory_archive},
        {"test_memory_archive_invalid",      test_memory_archive_invalid},
        {"test_memory_pairs_free_null",      test_memory_pairs_free_null},
        {"test_memory_pairs_free_empty",     test_memory_pairs_free_empty},
        {"test_consolidate_pair",            test_consolidate_pair},
        {"test_memory_update_from_new",      test_memory_update_from_new},
        {"test_update_from_new_keeps_links", test_update_from_new_keeps_links},
        {"test_update_from_new_without_content", test_update_from_new_without_content},
        {"test_find_similar_high_threshold", test_find_similar_high_threshold},
        {"test_merge_rows_without_content",  test_merge_rows_without_content},
        {"test_find_similar_waits_for_writers", test_find_similar_waits_for_writers},
    };

    int num_tests = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < num_tests; i++) {
        int result = tests[i].fn();
        if (result == 0) {
            printf("  OK   %s\n", tests[i].name);
            passed++;
        } else {
            printf("  FAILED %s\n", tests[i].name);
            failed++;
        }
    }

    printf("\n%d/%d tests passed\n", passed, num_tests);
    return failed > 0 ? 1 : 0;
}
