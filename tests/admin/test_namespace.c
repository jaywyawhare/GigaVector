#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include "admin/namespace.h"
#include "storage/database.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_config_init(void) {
    GV_NamespaceConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    namespace_config_init(&cfg);
    ASSERT(cfg.name == NULL,                    "name should be NULL");
    ASSERT(cfg.dimension == 0,                  "dimension should be 0");
    ASSERT(cfg.index_type == GV_NS_INDEX_HNSW,  "index_type should be HNSW");
    ASSERT(cfg.max_vectors == 0,                "max_vectors should be 0");
    ASSERT(cfg.max_memory_bytes == 0,           "max_memory_bytes should be 0");
    return 0;
}

static int test_manager_create_destroy(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "manager_create(NULL) should succeed");
    namespace_manager_destroy(mgr);

    namespace_manager_destroy(NULL);
    return 0;
}

static int test_create_and_get(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");

    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.name = "vectors_v1";
    cfg.dimension = 128;

    GV_Namespace *ns = namespace_create(mgr, &cfg);
    ASSERT(ns != NULL, "namespace_create should succeed");

    GV_Namespace *ns2 = namespace_get(mgr, "vectors_v1");
    ASSERT(ns2 != NULL, "namespace_get should find the namespace");

    GV_Namespace *ns3 = namespace_get(mgr, "nonexistent");
    ASSERT(ns3 == NULL, "namespace_get for unknown should return NULL");

    namespace_manager_destroy(mgr);
    return 0;
}

static int test_exists_and_delete(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");

    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.name = "temp_ns";
    cfg.dimension = 4;
    ASSERT(namespace_create(mgr, &cfg) != NULL, "create ns");

    ASSERT(namespace_exists(mgr, "temp_ns") == 1, "should exist");
    ASSERT(namespace_exists(mgr, "nope") == 0,    "should not exist");

    ASSERT(namespace_delete(mgr, "temp_ns") == 0, "delete should succeed");
    ASSERT(namespace_exists(mgr, "temp_ns") == 0, "should not exist after delete");

    namespace_manager_destroy(mgr);
    return 0;
}

static int test_list_namespaces(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");

    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.dimension = 8;

    cfg.name = "alpha";
    ASSERT(namespace_create(mgr, &cfg) != NULL, "create alpha");
    cfg.name = "beta";
    ASSERT(namespace_create(mgr, &cfg) != NULL, "create beta");

    char **names = NULL;
    size_t count = 0;
    ASSERT(namespace_list(mgr, &names, &count) == 0, "list");
    ASSERT(count == 2, "should have 2 namespaces");

    if (names) {
        for (size_t i = 0; i < count; i++) gv_free(names[i]);
        gv_free(names);
    }

    namespace_manager_destroy(mgr);
    return 0;
}

static int test_add_vector_and_count(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");

    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.name = "vec_ns";
    cfg.dimension = 3;
    GV_Namespace *ns = namespace_create(mgr, &cfg);
    ASSERT(ns != NULL, "create ns");

    float v1[] = {1.0f, 2.0f, 3.0f};
    float v2[] = {4.0f, 5.0f, 6.0f};
    ASSERT(namespace_add_vector(ns, v1, 3) == 0, "add v1");
    ASSERT(namespace_add_vector(ns, v2, 3) == 0, "add v2");
    ASSERT(namespace_count(ns) == 2, "count should be 2");

    namespace_manager_destroy(mgr);
    return 0;
}

static int test_get_info(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");

    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.name = "info_ns";
    cfg.dimension = 16;
    cfg.index_type = GV_NS_INDEX_HNSW;
    GV_Namespace *ns = namespace_create(mgr, &cfg);
    ASSERT(ns != NULL, "create ns");

    GV_NamespaceInfo info;
    memset(&info, 0, sizeof(info));
    ASSERT(namespace_get_info(ns, &info) == 0, "get_info");
    ASSERT(info.dimension == 16, "dimension should be 16");
    ASSERT(info.index_type == GV_NS_INDEX_HNSW, "index type should be HNSW");
    namespace_free_info(&info);

    namespace_manager_destroy(mgr);
    return 0;
}

static int test_get_db(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");

    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.name = "db_ns";
    cfg.dimension = 4;
    GV_Namespace *ns = namespace_create(mgr, &cfg);
    ASSERT(ns != NULL, "create ns");

    GV_Database *db = namespace_get_db(ns);
    ASSERT(db != NULL, "get_db should return non-NULL");

    namespace_manager_destroy(mgr);
    return 0;
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static int test_name_validation(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");
    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.dimension = 4;
    const char *bad[] = {"", "../escape", "a/b", "dot.name", "sp ace",
                         "0123456789012345678901234567890123456789012345678901234567890123"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        cfg.name = bad[i];
        ASSERT(namespace_create(mgr, &cfg) == NULL, "invalid name rejected");
    }
    cfg.name = "Ok_name-1";
    ASSERT(namespace_create(mgr, &cfg) != NULL, "valid name accepted");
    cfg.name = "bad_type";
    cfg.index_type = (GV_NSIndexType)99;
    ASSERT(namespace_create(mgr, &cfg) == NULL, "unknown index type rejected");
    namespace_manager_destroy(mgr);
    return 0;
}

static int test_all_index_types(void) {
    GV_NamespaceManager *mgr = namespace_manager_create(NULL);
    ASSERT(mgr != NULL, "create manager");
    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.dimension = 8;
    const GV_NSIndexType types[] = {GV_NS_INDEX_FLAT, GV_NS_INDEX_LSH, GV_NS_INDEX_IVFFLAT};
    const char *names[] = {"t_flat", "t_lsh", "t_ivfflat"};
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        cfg.name = names[i];
        cfg.index_type = types[i];
        GV_Namespace *ns = namespace_create(mgr, &cfg);
        ASSERT(ns != NULL, "create typed namespace");
        ASSERT((int)namespace_get_db(ns)->index_type == (int)types[i], "db uses requested index type");
        GV_NamespaceInfo info;
        ASSERT(namespace_get_info(ns, &info) == 0, "get_info");
        ASSERT(info.index_type == types[i], "info reports requested index type");
        namespace_free_info(&info);
    }
    namespace_manager_destroy(mgr);
    return 0;
}

static int test_acquire_delete_files(void) {
    char dir[512], gvdb[640], manifest[640];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ns_del") == 0, "mkdtemp");
    snprintf(gvdb, sizeof(gvdb), "%s/del_ns.gvdb", dir);
    snprintf(manifest, sizeof(manifest), "%s/del_ns.manifest.json", dir);

    GV_NamespaceManager *mgr = namespace_manager_create(dir);
    ASSERT(mgr != NULL, "create manager");
    GV_NamespaceConfig cfg;
    namespace_config_init(&cfg);
    cfg.name = "del_ns";
    cfg.dimension = 4;
    cfg.index_type = GV_NS_INDEX_FLAT;
    GV_Namespace *ns = namespace_create(mgr, &cfg);
    ASSERT(ns != NULL, "create ns");
    float v[4] = {1, 2, 3, 4};
    ASSERT(namespace_add_vector(ns, v, 4) == 0, "add vector");
    ASSERT(namespace_save(ns) == 0, "save");
    ASSERT(file_exists(gvdb) && file_exists(manifest), "db and manifest written");

    namespace_manager_destroy(mgr);
    mgr = namespace_manager_create(dir);
    ASSERT(mgr != NULL, "reopen manager");
    ASSERT(namespace_manager_load_all(mgr) == 1, "reload one namespace");
    GV_Namespace *held = namespace_acquire(mgr, "del_ns");
    ASSERT(held != NULL, "acquire");
    ASSERT((int)namespace_get_db(held)->index_type == (int)GV_INDEX_TYPE_FLAT, "index type survives reload");

    ASSERT(namespace_delete(mgr, "del_ns") == 0, "delete while referenced");
    ASSERT(namespace_exists(mgr, "del_ns") == 0, "hidden after delete");
    ASSERT(namespace_acquire(mgr, "del_ns") == NULL, "no new references after delete");
    ASSERT(namespace_create(mgr, &cfg) == NULL, "name busy until last release");
    ASSERT(namespace_count(held) == 1, "referenced handle still usable");
    ASSERT(file_exists(gvdb), "files kept while referenced");

    namespace_release(held);
    ASSERT(!file_exists(gvdb), "db file removed after last release");
    ASSERT(!file_exists(manifest), "manifest removed after last release");
    ASSERT(namespace_create(mgr, &cfg) != NULL, "name reusable after release");

    namespace_manager_destroy(mgr);
    remove(manifest);
    remove(gvdb);
    rmdir(dir);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing config_init...",          test_config_init},
        {"Testing manager_create_destroy..",test_manager_create_destroy},
        {"Testing create_and_get...",       test_create_and_get},
        {"Testing exists_and_delete...",    test_exists_and_delete},
        {"Testing list_namespaces...",      test_list_namespaces},
        {"Testing add_vector_and_count...", test_add_vector_and_count},
        {"Testing get_info...",             test_get_info},
        {"Testing get_db...",               test_get_db},
        {"Testing name_validation...",      test_name_validation},
        {"Testing all_index_types...",      test_all_index_types},
        {"Testing acquire_delete_files...", test_acquire_delete_files},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
