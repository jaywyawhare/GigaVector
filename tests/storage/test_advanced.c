#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_open_from_memory(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "tmp_memory_test", ".bin");
    const char *path = path_buf;
    gv_test_remove_db(path);
    
    GV_Database *db1 = db_open(path, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db1 != NULL, "create db");
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db1, v, 3) == 0, "add vector");
    ASSERT(db_save(db1, NULL) == 0, "save");
    
    FILE *f = fopen(path, "rb");
    ASSERT(f != NULL, "open file");
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    
    void *data = gv_alloc(size);
    ASSERT(data != NULL, "allocate memory");
    ASSERT(fread(data, 1, size, f) == (size_t)size, "read snapshot bytes");
    fclose(f);
    
    GV_Database *db2 = db_open_from_memory(data, size, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db2 != NULL, "open from memory");
    
    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1];
    int n = db_search(db2, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search from memory");
    gv_search_results_free(res, (size_t)(n > 0 ? n : 0));

    gv_free(data);
    db_close(db1);
    db_close(db2);
    gv_test_remove_db(path);
    return 0;
}

static int test_open_mmap(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "tmp_mmap_test", ".bin");
    const char *path = path_buf;
    gv_test_remove_db(path);
    
    GV_Database *db1 = db_open(path, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db1 != NULL, "create db");
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db1, v, 3) == 0, "add vector");
    ASSERT(db_save(db1, NULL) == 0, "save");
    db_close(db1);
    
    GV_Database *db2 = db_open_mmap(path, 3, GV_INDEX_TYPE_KDTREE);
    if (db2 != NULL) {
        float q[3] = {1.0f, 2.0f, 3.0f};
        GV_SearchResult res[1];
        int n = db_search(db2, q, 1, res, GV_DISTANCE_EUCLIDEAN);
        ASSERT(n == 1, "search from mmap");
        gv_search_results_free(res, (size_t)(n > 0 ? n : 0));
        db_close(db2);
    }
    
    gv_test_remove_db(path);
    return 0;
}

static int test_cosine_normalized(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    db_set_cosine_normalized(db, 1);
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db, v, 3) == 0, "add vector");
    
    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_COSINE);
    ASSERT(n == 1, "cosine search with normalization");
    gv_search_results_free(res, (size_t)(n > 0 ? n : 0));

    db_close(db);
    return 0;
}

static int test_index_suggest(void) {
    GV_IndexType idx;
    
    idx = index_suggest(8, 1000);
    ASSERT(idx == GV_INDEX_TYPE_KDTREE || idx == GV_INDEX_TYPE_HNSW, "low dim small dataset");
    
    idx = index_suggest(128, 1000000);
    ASSERT(idx == GV_INDEX_TYPE_HNSW || idx == GV_INDEX_TYPE_IVFPQ, "high dim large dataset");

    idx = index_suggest_with_budget(128, 2000000, 128u * 1024u * 1024u, 0);
    ASSERT(idx == GV_INDEX_TYPE_IVFDISK, "very large high-D over budget suggests IVFDisk (db_open-buildable; DISKANN is not)");

    idx = index_suggest_with_budget(64, 500000, 32u * 1024u * 1024u, 0);
    ASSERT(idx == GV_INDEX_TYPE_IVFDISK, "large collection over budget suggests IVFDisk");
    
    return 0;
}

static int test_ivfpq_opts(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_IVFPQ);
    if (db == NULL) {
        return 0;
    }
    
    float train_data[256 * 8];
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 8; j++) {
            train_data[i * 8 + j] = (float)((i + j) % 10) / 10.0f;
        }
    }
    
    ASSERT(db_ivfpq_train(db, train_data, 256, 8) == 0, "train");
    
    float v[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    ASSERT(db_add_vector(db, v, 8) == 0, "add vector");
    
    float q[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    GV_SearchResult res[1];
    int n = db_search_ivfpq_opts(db, q, 1, res, GV_DISTANCE_EUCLIDEAN, 4, 0);
    ASSERT(n == 1, "search with opts");
    gv_search_results_free(res, (size_t)(n > 0 ? n : 0));

    db_close(db);
    return 0;
}

static int test_resource_limits(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    GV_ResourceLimits limits = {0};
    limits.max_memory_bytes = 1024 * 1024;
    limits.max_vectors = 100;
    limits.max_concurrent_operations = 10;
    
    ASSERT(db_set_resource_limits(db, &limits) == 0, "set resource limits");
    
    GV_ResourceLimits retrieved = {0};
    db_get_resource_limits(db, &retrieved);
    ASSERT(retrieved.max_memory_bytes == limits.max_memory_bytes, "retrieve memory limit");
    ASSERT(retrieved.max_vectors == limits.max_vectors, "retrieve vector limit");
    
    size_t mem_usage = db_get_memory_usage(db);
    (void)mem_usage;

    size_t concurrent_ops = db_get_concurrent_operations(db);
    (void)concurrent_ops;
    
    db_close(db);
    return 0;
}

static int test_compaction(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    db_set_compaction_interval(db, 60);
    db_set_wal_compaction_threshold(db, 1024 * 1024);
    db_set_deleted_ratio_threshold(db, 0.1);
    
    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "add vector");
    
    ASSERT(db_compact(db) == 0, "manual compact");
    
    db_close(db);
    return 0;
}

static int test_background_compaction(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    if (db_start_background_compaction(db) == 0) {
        float v[2] = {1.0f, 2.0f};
        ASSERT(db_add_vector(db, v, 2) == 0, "add vector");
        
        db_stop_background_compaction(db);
    }
    
    db_close(db);
    return 0;
}

#if defined(_WIN32) || defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define HOOK_THREADS 0
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define HOOK_THREADS 0
#endif
#endif
#ifndef HOOK_THREADS
#define HOOK_THREADS 1
#endif

#if HOOK_THREADS
#include <dlfcn.h>
#include <errno.h>

static GV_Database *g_no_thread_for; /**< While set, no thread starts, and unlocks of its compaction mutex are watched. */
static int g_refused;
static int g_seen_running;

int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*run)(void *), void *arg) {
    static int (*real)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
    if (g_no_thread_for != NULL) {
        g_refused++;
        return EAGAIN;
    }
    if (!real) *(void **)&real = dlsym(RTLD_NEXT, "pthread_create");
    return real(thread, attr, run, arg);
}

int pthread_mutex_unlock(pthread_mutex_t *m) {
    static int (*real)(pthread_mutex_t *);
    if (g_no_thread_for != NULL && m == &g_no_thread_for->compaction_mutex) g_seen_running += g_no_thread_for->compaction_running;
    if (!real) *(void **)&real = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    return real(m);
}
#endif

/** @brief When the compaction thread cannot start, nobody who takes the mutex sees it as running. */
static int test_background_compaction_no_thread(void) {
#if HOOK_THREADS
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    g_no_thread_for = db;
    int rc = db_start_background_compaction(db);
    g_no_thread_for = NULL;
    if (g_refused > 0) {
        ASSERT(rc == -1, "start reports the missing thread");
        ASSERT(g_seen_running == 0, "never published as running");
        ASSERT(db_start_background_compaction(db) == 0, "starts once threads are available");
    }
    db_close(db);
#endif
    return 0;
}

static int test_detailed_stats(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db, v, 3) == 0, "add vector");
    
    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1];
    int sn = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    gv_search_results_free(res, (size_t)(sn > 0 ? sn : 0));

    GV_DetailedStats stats;
    if (db_get_detailed_stats(db, &stats) == 0) {
        ASSERT(stats.basic_stats.total_inserts >= 1, "detailed stats inserts");
        ASSERT(stats.basic_stats.total_queries >= 1, "detailed stats queries");
        db_free_detailed_stats(&stats);
    }
    
    db_close(db);
    return 0;
}

static int test_health_check(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db, v, 3) == 0, "add vector");
    
    int health = db_health_check(db);
    ASSERT(health <= 0, "health check");
    
    db_close(db);
    return 0;
}

static int test_record_latency_recall(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    db_record_latency(db, 1000, 1);
    db_record_latency(db, 500, 0);
    db_record_recall(db, 0.95);
    
    db_close(db);
    return 0;
}

static int test_range_search_filtered(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v1[2] = {0.0f, 0.0f};
    float v2[2] = {1.0f, 0.0f};
    float v3[2] = {2.0f, 0.0f};
    
    ASSERT(db_add_vector_with_metadata(db, v1, 2, "tag", "a") == 0, "add vector 1");
    ASSERT(db_add_vector_with_metadata(db, v2, 2, "tag", "b") == 0, "add vector 2");
    ASSERT(db_add_vector_with_metadata(db, v3, 2, "tag", "a") == 0, "add vector 3");
    
    float q[2] = {0.0f, 0.0f};
    GV_SearchResult res[10];
    int n = db_range_search_filtered(db, q, 2.5f, res, 10, GV_DISTANCE_EUCLIDEAN, "tag", "a");
    ASSERT(n >= 0, "range search filtered");

    for (int i = 0; i < n; i++) {
        if (res[i].vector) vector_destroy((GV_Vector *)res[i].vector);
    }
    db_close(db);
    return 0;
}

static int test_add_vectors_with_metadata(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float vectors[3 * 3] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
    const char *keys[] = {"id", "id", "id"};
    const char *values[] = {"1", "2", "3"};
    
    ASSERT(db_add_vectors_with_metadata(db, vectors, keys, values, 3, 3) == 0, "batch add with metadata");
    
    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search batch added");
    gv_search_results_free(res, (size_t)(n > 0 ? n : 0));

    db_close(db);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_open_from_memory();
    rc |= test_open_mmap();
    rc |= test_cosine_normalized();
    rc |= test_index_suggest();
    rc |= test_ivfpq_opts();
    rc |= test_resource_limits();
    rc |= test_compaction();
    rc |= test_background_compaction();
    rc |= test_background_compaction_no_thread();
    rc |= test_detailed_stats();
    rc |= test_health_check();
    rc |= test_record_latency_recall();
    rc |= test_range_search_filtered();
    rc |= test_add_vectors_with_metadata();
    return rc;
}

