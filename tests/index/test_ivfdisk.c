#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gigavector.h"
#include "core/id_bitmap.h"
#include "core/sim_time.h"
#include "core/utils.h"
#include "index/flat.h"
#include "index/ivfdisk.h"
#include "index/index_maintenance.h"
#include "storage/posting_list.h"
#include "storage/soa_storage.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
        return -1; \
    } \
} while (0)

#ifndef _WIN32
#include <dirent.h>
static void gv_ivfdisk_cleanup_tmp(void)
{
    const char *root = gv_test_tmp_root();
    DIR *d = opendir(root);
    if (!d) return;
    char pidtag[32];
    snprintf(pidtag, sizeof(pidtag), "_%lu_", gv_test_pid());
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "gv_ivfdisk", 10) != 0) continue;
        if (strstr(ent->d_name, pidtag) == NULL) continue;
        char full[1024];
        int n = snprintf(full, sizeof(full), "%s/%s", root, ent->d_name);
        if (n > 0 && (size_t)n < sizeof(full)) gv_test_rmrf(full);
    }
    closedir(d);
}
#else
static void gv_ivfdisk_cleanup_tmp(void) { }
#endif

static int test_ivfdisk_create_train_search(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_test") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 8;
    cfg.nprobe = 2;
    cfg.train_iters = 8;
    cfg.data_dir = dir;

    const size_t dim = 8;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[80 * 8];
    for (size_t i = 0; i < 80; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)(i + d) * 0.01f;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 80) == 0, "train");
    ASSERT(ivfdisk_is_trained(idx) == 1, "trained");

    for (size_t i = 0; i < 40; ++i) {
        ASSERT(ivfdisk_insert(idx, train + i * dim, dim, i) == 0, "insert");
    }
    ASSERT(ivfdisk_count(idx) == 40, "count");

    float query[8];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = ivfdisk_search(idx, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search found");
    ASSERT(results[0].id == 0, "nearest self");

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_save_load_roundtrip(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_save") == 0, "mkdtemp save dir");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.nprobe = 2;
    cfg.data_dir = dir;

    const size_t dim = 4;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[20 * 4];
    for (size_t i = 0; i < 20; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)i * 0.1f + (float)d * 0.01f;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 20) == 0, "train");
    for (size_t i = 0; i < 10; ++i) {
        ASSERT(ivfdisk_insert(idx, train + i * dim, dim, i) == 0, "insert");
    }

    char snap_path[512];
    int fd = gv_test_mkstemp(snap_path, sizeof(snap_path), "gv_ivfdisk_snap");
    ASSERT(fd >= 0, "mkstemp snap");
    FILE *out = fdopen(fd, "wb");
    ASSERT(out != NULL, "fdopen out");
    ASSERT(ivfdisk_save(idx, out, 4) == 0, "save head");
    ASSERT(fclose(out) == 0, "close out");

    FILE *in = fopen(snap_path, "rb");
    ASSERT(in != NULL, "fopen in");
    GV_IVFDiskIndex *loaded = NULL;
    ASSERT(ivfdisk_load(&loaded, in, dim, dir, 4) == 0, "load head");
    ASSERT(fclose(in) == 0, "close in");
    unlink(snap_path);

    ASSERT(loaded != NULL, "loaded");
    ASSERT(ivfdisk_is_trained(loaded) == 1, "loaded trained");
    ASSERT(ivfdisk_count(loaded) == 10, "loaded count");

    float query[4];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[3];
    memset(results, 0, sizeof(results));
    int found = ivfdisk_search(loaded, query, 3, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "loaded search");

    ivfdisk_destroy(loaded);
    ivfdisk_destroy(idx);
    return 0;
}

static int test_db_ivfdisk_save_load(void)
{
    char db_path[512];
    int db_fd = gv_test_mkstemp(db_path, sizeof(db_path), "gv_db_ivfdisk");
    ASSERT(db_fd >= 0, "mkstemp db");
    close(db_fd);
    unlink(db_path);

    const size_t dim = 4;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 8;
    cfg.nprobe = 2;
    GV_Database *db = db_open_with_ivfdisk_config(db_path, dim, GV_INDEX_TYPE_IVFDISK, &cfg);
    ASSERT(db != NULL, "db open");

    float train[64 * 4];
    for (size_t i = 0; i < 64; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)(i + d) / 32.f;
        }
    }
    ASSERT(db_ivfdisk_train(db, train, 64, dim) == 0, "db train");

    for (size_t i = 0; i < 16; ++i) {
        ASSERT(db_add_vector(db, train + i * dim, dim) == 0, "db add");
    }

    ASSERT(db_save(db, NULL) == 0, "db save");
    db_close(db);

    db = db_open(db_path, dim, GV_INDEX_TYPE_IVFDISK);
    ASSERT(db != NULL, "db reopen");
    ASSERT(db->count == 16, "db count");

    float query[4];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = db_search(db, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "db search after load");

    for (int i = 0; i < found; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
    }

    db_close(db);
    unlink(db_path);
    char data_dir[544];
    snprintf(data_dir, sizeof(data_dir), "%s.ivfdisk", db_path);
    (void)data_dir;
    return 0;
}

static int test_ivfdisk_delete_update(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_del") == 0, "mkdtemp");

    const size_t dim = 8;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.nprobe = 4;
    cfg.data_dir = dir;

    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[40 * 8];
    for (size_t i = 0; i < 40; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)(i + d) * 0.05f;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 40) == 0, "train");
    for (size_t i = 0; i < 20; ++i) {
        ASSERT(ivfdisk_insert(idx, train + i * dim, dim, i) == 0, "insert");
    }

    ASSERT(ivfdisk_delete(idx, 0, train) == 0, "delete");
    float updated[8];
    for (size_t d = 0; d < dim; ++d) updated[d] = 99.f + (float)d;
    ASSERT(ivfdisk_update(idx, 1, updated, dim) == 0, "update");

    GV_SearchResult results[10];
    memset(results, 0, sizeof(results));
    int found = ivfdisk_search(idx, train, 10, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search after delete/update");
    for (int i = 0; i < found; ++i) {
        ASSERT(results[i].id != 0, "deleted id absent");
    }

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_sq8_and_hnsw(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_sq8") == 0, "mkdtemp");

    const size_t dim = 16;
    const size_t n = 128;
    float *data = (float *)gv_alloc(n * dim * sizeof(float));
    ASSERT(data != NULL, "alloc");
    for (size_t i = 0; i < n * dim; ++i) {
        data[i] = (float)((i * 13u) % 997u) / 997.f;
    }

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 16;
    cfg.nprobe = 8;
    cfg.use_sq8 = 1;
    cfg.use_hnsw_head = 1;
    cfg.data_dir = dir;

    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create sq8/hnsw");
    ASSERT(ivfdisk_train(idx, data, n) == 0, "train");
    for (size_t i = 0; i < n; ++i) {
        ASSERT(ivfdisk_insert(idx, data + i * dim, dim, i) == 0, "insert");
    }

    uint64_t linear = ivfdisk_nearest_head(idx, data);
    (void)linear;

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = ivfdisk_search(idx, data, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "sq8 search");
    ASSERT(results[0].id == 0, "self nearest");

    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

static int test_ivfdisk_recall_vs_flat(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_recall") == 0, "mkdtemp");

    const size_t dim = 32;
    const size_t n = 2000;
    const size_t k = 10;

    float *data = (float *)gv_alloc(n * dim * sizeof(float));
    ASSERT(data != NULL, "alloc data");
    for (size_t i = 0; i < n * dim; ++i) {
        data[i] = (float)((i * 17u) % 1000u) / 1000.f;
    }

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 64;
    cfg.nprobe = 16;
    cfg.use_sq8 = 1;
    cfg.data_dir = dir;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");
    ASSERT(ivfdisk_train(idx, data, n) == 0, "train");
    for (size_t i = 0; i < n; ++i) {
        ASSERT(ivfdisk_insert(idx, data + i * dim, dim, i) == 0, "insert");
    }

    void *flat = flat_create(dim, NULL, NULL);
    ASSERT(flat != NULL, "flat create");
    for (size_t i = 0; i < n; ++i) {
        GV_Vector *v = vector_create_from_data(dim, data + i * dim);
        ASSERT(v != NULL, "vec");
        ASSERT(flat_insert(flat, v) == 0, "flat insert");
    }

    size_t hits = 0;
    for (size_t qi = 0; qi < 50; ++qi) {
        const float *query = data + (qi * 7 % n) * dim;
        GV_SearchResult ivf_res[10], flat_res[10];
        memset(ivf_res, 0, sizeof(ivf_res));
        memset(flat_res, 0, sizeof(flat_res));

        GV_Vector qv;
        qv.dimension = dim;
        qv.data = (float *)query;
        qv.metadata = NULL;

        int nf = ivfdisk_search(idx, query, k, ivf_res, GV_DISTANCE_EUCLIDEAN);
        int nb = flat_search(flat, &qv, k, flat_res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        ASSERT(nf > 0 && nb > 0, "searches");

        for (int i = 0; i < nf; ++i) {
            float exact = gv_distance_raw(query, data + ivf_res[i].id * dim, dim, GV_DISTANCE_EUCLIDEAN);
            hits += exact <= flat_res[nb - 1].distance + 1e-6f;
        }
        for (int i = 0; i < nb; ++i) {
            if (flat_res[i].vector) vector_destroy((GV_Vector *)flat_res[i].vector);
        }
    }

    double recall = (double)hits / (50.0 * (double)k);
    ASSERT(recall >= 0.9, "recall >= 90% on benchmark suite");

    flat_destroy(flat);
    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

static int test_ivfdisk_border_replication(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_border") == 0, "mkdtemp");

    const size_t dim = 2;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 2;
    cfg.nprobe = 2;
    cfg.border_ratio = 10.f;
    cfg.data_dir = dir;

    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[100 * 2];
    for (size_t i = 0; i < 50; ++i) {
        train[i * 2] = 0.f;
        train[i * 2 + 1] = (float)i * 0.01f;
        train[(50 + i) * 2] = 10.f;
        train[(50 + i) * 2 + 1] = (float)i * 0.01f;
    }
    ASSERT(ivfdisk_train(idx, train, 100) == 0, "train");

    float border[2] = {5.f, 0.f};
    uint64_t heads[2];
    size_t nh = 0;
    ASSERT(ivfdisk_insert_routed(idx, border, dim, 999, heads, &nh, 2) == 0, "insert routed");
    ASSERT(nh == 2, "border vector replicated to two heads");
    ASSERT(ivfdisk_head_live_count(idx, heads[0]) >= 1, "primary head live");
    ASSERT(ivfdisk_head_live_count(idx, heads[1]) >= 1, "secondary head live");

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_head_ratio_enforced(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_ratio") == 0, "mkdtemp");

    const size_t dim = 32;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 512;
    cfg.cache_size_mb = 1;
    cfg.head_ratio = 0.001f;
    cfg.data_dir = dir;

    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float *train = (float *)gv_alloc(cfg.nlist * dim * sizeof(float));
    ASSERT(train != NULL, "alloc train");
    for (size_t i = 0; i < cfg.nlist * dim; ++i) {
        train[i] = (float)i * 0.001f;
    }
    ASSERT(ivfdisk_train(idx, train, cfg.nlist) != 0, "train rejects centroid RAM over head_ratio");
    gv_free(train);
    ivfdisk_destroy(idx);
    return 0;
}

static int test_db_ivfdisk_wal_replay(void)
{
    char db_path[512];
    int db_fd = gv_test_mkstemp(db_path, sizeof(db_path), "gv_ivfdisk_wal");
    ASSERT(db_fd >= 0, "mkstemp db");
    close(db_fd);
    unlink(db_path);

    char wal_path[544];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", db_path);
    remove(wal_path);

    const size_t dim = 4;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.nprobe = 2;

    GV_Database *db = db_open_with_ivfdisk_config(db_path, dim, GV_INDEX_TYPE_IVFDISK, &cfg);
    ASSERT(db != NULL, "db open");
    ASSERT(db_set_wal(db, wal_path) == 0, "set wal");

    float train[32 * 4];
    for (size_t i = 0; i < 32; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)(i + d) / 16.f;
        }
    }
    ASSERT(db_ivfdisk_train(db, train, 32, dim) == 0, "train");
    ASSERT(db_save(db, NULL) == 0, "save after train");

    for (size_t i = 0; i < 8; ++i) {
        ASSERT(db_add_vector(db, train + i * dim, dim) == 0, "add");
    }
    db_close(db);

    db = db_open(db_path, dim, GV_INDEX_TYPE_IVFDISK);
    ASSERT(db != NULL, "reopen");
    ASSERT(db->count == 8, "wal replay count");

    float query[4];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[4];
    memset(results, 0, sizeof(results));
    int found = db_search(db, query, 4, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search after wal replay");
    for (int i = 0; i < found; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
    }

    db_close(db);
    unlink(db_path);
    remove(wal_path);
    return 0;
}

static int test_db_ivfdisk_mmap_open(void)
{
    char db_path[512];
    int db_fd = gv_test_mkstemp(db_path, sizeof(db_path), "gv_ivfdisk_mmap");
    ASSERT(db_fd >= 0, "mkstemp db");
    close(db_fd);
    unlink(db_path);

    const size_t dim = 4;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.nprobe = 2;

    GV_Database *db = db_open_with_ivfdisk_config(db_path, dim, GV_INDEX_TYPE_IVFDISK, &cfg);
    ASSERT(db != NULL, "db open");

    float train[24 * 4];
    for (size_t i = 0; i < 24; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)(i + d) / 12.f;
        }
    }
    ASSERT(db_ivfdisk_train(db, train, 24, dim) == 0, "train");
    for (size_t i = 0; i < 6; ++i) {
        ASSERT(db_add_vector(db, train + i * dim, dim) == 0, "add");
    }
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);

    db = db_open_mmap(db_path, dim, GV_INDEX_TYPE_IVFDISK);
    ASSERT(db != NULL, "mmap open");
    ASSERT(db->count == 6, "mmap count");

    float query[4];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[3];
    memset(results, 0, sizeof(results));
    int found = db_search(db, query, 3, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "mmap search");
    for (int i = 0; i < found; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
    }

    db_close(db);
    unlink(db_path);
    return 0;
}

static int test_ivfdisk_maintenance_merge(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_maint_m") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.nprobe = 2;
    cfg.data_dir = dir;

    const size_t dim = 4;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[32 * 4];
    for (size_t i = 0; i < 32; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)(i + d) * 0.05f;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 32) == 0, "train");

    for (size_t i = 0; i < 8; ++i) {
        ASSERT(ivfdisk_insert_to_head(idx, 0, train, dim, i) == 0, "insert to head 0");
    }
    for (size_t r = 0; r < 2; ++r) {
        for (size_t i = 0; i < 8; ++i) {
            float updated[4];
            for (size_t d = 0; d < dim; ++d) {
                updated[d] = train[d] + (float)(i + r) * 0.01f;
            }
            ASSERT(ivfdisk_update(idx, i, updated, dim) == 0, "update");
        }
    }

    struct GV_PostingCatalog *cat = ivfdisk_catalog(idx);
    ASSERT(cat != NULL, "catalog");
    size_t segs_before = posting_catalog_segment_count_for_head(cat, 0);
    ASSERT(segs_before > 1, "updates create multiple segments");

    GV_IVFDiskMaintenanceConfig mcfg;
    ivfdisk_maintenance_config_init(&mcfg);
    mcfg.live_ratio_threshold = 0.6f;
    GV_IVFDiskMaintenanceStats mstats;
    ASSERT(ivfdisk_maintenance_run(idx, &mcfg, &mstats) == 0, "maintenance");
    ASSERT(mstats.merges > 0 || mstats.defrags > 0, "merge or defrag ran");

    size_t segs_after = posting_catalog_segment_count_for_head(cat, 0);
    ASSERT(segs_after <= segs_before, "segment count reduced");

    float query[4];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[3];
    memset(results, 0, sizeof(results));
    ASSERT(ivfdisk_search(idx, query, 3, results, GV_DISTANCE_EUCLIDEAN) > 0, "search after merge");

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_maintenance_split(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_maint_s") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 2;
    cfg.nprobe = 2;
    cfg.max_list_bytes = 1024;
    cfg.data_dir = dir;

    const size_t dim = 2;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[40 * 2];
    for (size_t i = 0; i < 20; ++i) {
        train[i * 2] = 0.f;
        train[i * 2 + 1] = (float)i * 0.01f;
    }
    for (size_t i = 0; i < 20; ++i) {
        train[(20 + i) * 2] = 10.f;
        train[(20 + i) * 2 + 1] = (float)i * 0.01f;
    }
    ASSERT(ivfdisk_train(idx, train, 40) == 0, "train");
    size_t nlist_before = ivfdisk_nlist(idx);

    for (size_t i = 0; i < 30; ++i) {
        ASSERT(ivfdisk_insert_to_head(idx, 0, train + (i % 20) * dim, dim, i) == 0,
               "insert to head 0");
    }

    GV_IVFDiskMaintenanceStats mstats;
    ASSERT(ivfdisk_maintenance_run(idx, NULL, &mstats) == 0, "maintenance split");
    ASSERT(mstats.splits > 0, "split executed");
    ASSERT(ivfdisk_nlist(idx) > nlist_before, "nlist grew after split");

    float query[2] = {0.f, 0.05f};
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    ASSERT(ivfdisk_search(idx, query, 5, results, GV_DISTANCE_EUCLIDEAN) > 0, "search after split");

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_head_checkpoint_replay(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_ckpt") == 0, "mkdtemp");

    char snap_path[512];
    int snap_fd = gv_test_mkstemp(snap_path, sizeof(snap_path), "gv_ivfdisk_ckpt_snap");
    ASSERT(snap_fd >= 0, "mkstemp snap");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.data_dir = dir;

    const size_t dim = 4;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[16 * 4];
    for (size_t i = 0; i < 16; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)i * 0.1f;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 16) == 0, "train");
    for (size_t i = 0; i < 4; ++i) {
        ASSERT(ivfdisk_insert(idx, train + i * dim, dim, i) == 0, "insert");
    }

    FILE *out = fdopen(snap_fd, "wb");
    ASSERT(out != NULL, "fdopen snap");
    ASSERT(ivfdisk_save(idx, out, 4) == 0, "save snap");
    ASSERT(fclose(out) == 0, "close snap");

    float extra[4] = {9.f, 9.1f, 9.2f, 9.3f};
    uint64_t new_head = 0;
    ASSERT(ivfdisk_add_centroid(idx, extra, &new_head) == 0, "add centroid");
    ASSERT(new_head == 4, "new head id");
    ASSERT(ivfdisk_head_checkpoint(idx) == 0, "checkpoint");
    ivfdisk_destroy(idx);

    FILE *in = fopen(snap_path, "rb");
    ASSERT(in != NULL, "fopen snap");
    GV_IVFDiskIndex *loaded = NULL;
    ASSERT(ivfdisk_load(&loaded, in, dim, dir, 4) == 0, "reload with checkpoint");
    ASSERT(fclose(in) == 0, "close snap in");
    unlink(snap_path);

    ASSERT(ivfdisk_nlist(loaded) == 5, "nlist from checkpoint replay");
    ASSERT(ivfdisk_is_trained(loaded) == 1, "still trained");

    float query[4];
    memcpy(query, extra, dim * sizeof(float));
    GV_SearchResult results[3];
    memset(results, 0, sizeof(results));
    ASSERT(ivfdisk_search(loaded, query, 3, results, GV_DISTANCE_EUCLIDEAN) >= 0, "search ok");

    ivfdisk_destroy(loaded);
    return 0;
}

static int test_ivfdisk_lazy_merge_on_search(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_lazy") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 2;
    cfg.nprobe = 2;
    cfg.data_dir = dir;

    const size_t dim = 4;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[8 * 4];
    for (size_t i = 0; i < 8; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)i + (float)d * 0.01f;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 8) == 0, "train");
    for (size_t i = 0; i < 4; ++i) {
        ASSERT(ivfdisk_insert(idx, train + i * dim, dim, i) == 0, "insert");
    }
    for (size_t i = 0; i < 4; ++i) {
        float updated[4];
        for (size_t d = 0; d < dim; ++d) {
            updated[d] = train[i * dim + d] + 100.f;
        }
        ASSERT(ivfdisk_update(idx, i, updated, dim) == 0, "update");
    }

    struct GV_PostingCatalog *cat = ivfdisk_catalog(idx);
    size_t segs_before = posting_catalog_segment_count_for_head(cat, 0);
    ASSERT(segs_before > 1, "updates create multiple segments");

    float query[4];
    memcpy(query, train, dim * sizeof(float));
    GV_SearchResult results[2];
    memset(results, 0, sizeof(results));
    ASSERT(ivfdisk_search(idx, query, 2, results, GV_DISTANCE_EUCLIDEAN) > 0, "search");

    ASSERT(posting_catalog_segment_count_for_head(cat, 0) == segs_before,
           "search leaves the segment layout untouched");
    GV_IVFDiskMaintenanceConfig mcfg;
    ivfdisk_maintenance_config_init(&mcfg);
    mcfg.live_ratio_threshold = 1.0f;
    mcfg.segment_count_max = 1;
    ASSERT(ivfdisk_maintenance_run(idx, &mcfg, NULL) == 0, "maintenance merge");
    size_t segs_after = posting_catalog_segment_count_for_head(cat, 0);
    ASSERT(segs_after < segs_before, "maintenance merge reduced segments");

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_maintenance_multi_split(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_msplit") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 2;
    cfg.nprobe = 2;
    cfg.max_list_bytes = 512;
    cfg.data_dir = dir;

    const size_t dim = 2;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[40 * 2];
    for (size_t i = 0; i < 20; ++i) {
        train[i * 2] = 0.f;
        train[i * 2 + 1] = (float)i * 0.01f;
    }
    for (size_t i = 0; i < 20; ++i) {
        train[(20 + i) * 2] = 10.f;
        train[(20 + i) * 2 + 1] = (float)i * 0.01f;
    }
    ASSERT(ivfdisk_train(idx, train, 40) == 0, "train");
    size_t nlist_before = ivfdisk_nlist(idx);

    for (size_t i = 0; i < 50; ++i) {
        ASSERT(ivfdisk_insert_to_head(idx, 0, train + (i % 20) * dim, dim, i) == 0,
               "insert to head 0");
    }

    GV_IVFDiskMaintenanceStats mstats;
    ASSERT(ivfdisk_maintenance_run(idx, NULL, &mstats) == 0, "maintenance split");
    ASSERT(mstats.splits > 0, "split executed");
    ASSERT(ivfdisk_nlist(idx) >= nlist_before + 2, "K=ceil split created >=2 new heads");

    ivfdisk_destroy(idx);
    return 0;
}

static int test_ivfdisk_head_checkpoint_timer(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_ckpt_t") == 0, "mkdtemp");

    gv_sim_time_set_mode(GV_TIME_SIM);
    gv_sim_time_reset(1700000000ULL);

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.head_checkpoint_interval_sec = 60;
    cfg.head_wal_checkpoint_bytes = 1024u * 1024u;
    cfg.data_dir = dir;

    const size_t dim = 4;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float train[8 * 4];
    for (size_t i = 0; i < 8; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            train[i * dim + d] = (float)i;
        }
    }
    ASSERT(ivfdisk_train(idx, train, 8) == 0, "train");

    float extra[4] = {9.f, 9.1f, 9.2f, 9.3f};
    uint64_t new_head = 0;
    ASSERT(ivfdisk_add_centroid(idx, extra, &new_head) == 0, "add centroid");

    char wal_path[1024];
    snprintf(wal_path, sizeof(wal_path), "%s/head_wal.bin", dir);
    ASSERT(access(wal_path, F_OK) == 0, "head wal exists before timer checkpoint");

    gv_sim_time_advance_sec(61);
    ASSERT(ivfdisk_head_checkpoint_if_needed(idx) == 0, "timer checkpoint");
    ASSERT(access(wal_path, F_OK) != 0, "head wal truncated after timer checkpoint");
    ASSERT(ivfdisk_nlist(idx) == 5, "centroid count preserved");

    gv_sim_time_set_mode(GV_TIME_WALL);
    ivfdisk_destroy(idx);
    return 0;
}

static int ivfdisk_save_snapshot(GV_IVFDiskIndex *idx, char *path, size_t cap)
{
    int fd = gv_test_mkstemp(path, cap, "gv_ivfdisk_snap2");
    if (fd < 0) return -1;
    FILE *out = fdopen(fd, "wb");
    if (!out) return -1;
    int rc = ivfdisk_save(idx, out, 4);
    if (fclose(out) != 0) rc = -1;
    return rc;
}

static GV_IVFDiskIndex *ivfdisk_reload(const char *snap, size_t dim, const char *dir)
{
    FILE *in = fopen(snap, "rb");
    if (!in) return NULL;
    GV_IVFDiskIndex *loaded = NULL;
    if (ivfdisk_load(&loaded, in, dim, dir, 4) != 0) loaded = NULL;
    fclose(in);
    return loaded;
}

static int test_ivfdisk_split_reopen_reachable(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_sreopen") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 2;
    cfg.nprobe = 2;
    cfg.max_list_bytes = 512;
    cfg.border_ratio = 0.f;
    cfg.data_dir = dir;

    const size_t dim = 2;
    const size_t n = 40;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");

    float data[40 * 2];
    for (size_t i = 0; i < n; ++i) {
        data[i * 2] = (i % 2) ? 10.f : 0.f;
        data[i * 2 + 1] = (float)i * 0.25f;
    }
    ASSERT(ivfdisk_train(idx, data, n) == 0, "train");
    for (size_t i = 0; i < n; ++i) {
        ASSERT(ivfdisk_insert_to_head(idx, 0, data + i * dim, dim, i) == 0, "insert to head 0");
    }

    char snap[512];
    ASSERT(ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "save before split");

    GV_IVFDiskMaintenanceStats mstats;
    ASSERT(ivfdisk_maintenance_run(idx, NULL, &mstats) == 0, "maintenance");
    ASSERT(mstats.splits > 0, "split executed");
    size_t nlist_after = ivfdisk_nlist(idx);
    ivfdisk_destroy(idx);

    GV_IVFDiskIndex *loaded = ivfdisk_reload(snap, dim, dir);
    unlink(snap);
    ASSERT(loaded != NULL, "reload after split");
    ASSERT(ivfdisk_nlist(loaded) == nlist_after, "split heads restored from head log");
    ivfdisk_set_nprobe(loaded, ivfdisk_nlist(loaded));

    for (size_t i = 0; i < n; ++i) {
        GV_SearchResult r[1];
        memset(r, 0, sizeof(r));
        ASSERT(ivfdisk_search(loaded, data + i * dim, 1, r, GV_DISTANCE_EUCLIDEAN) == 1,
               "vector reachable after reopen");
        ASSERT(r[0].id == i && r[0].distance < 1e-4f, "reopened search finds the vector");
    }

    ASSERT(ivfdisk_delete(loaded, 3, NULL) == 0, "delete after reopen");
    GV_SearchResult r[2];
    memset(r, 0, sizeof(r));
    int found = ivfdisk_search(loaded, data + 3 * dim, 2, r, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found >= 1, "search after delete");
    for (int i = 0; i < found; ++i) ASSERT(r[i].id != 3, "deleted vector not returned");

    ivfdisk_destroy(loaded);
    return 0;
}

static int test_ivfdisk_head_wal_torn_tail(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_torn") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.data_dir = dir;

    const size_t dim = 4;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");
    float train[16 * 4];
    for (size_t i = 0; i < 16; ++i) {
        for (size_t d = 0; d < dim; ++d) train[i * dim + d] = (float)i * 0.1f + (float)d;
    }
    ASSERT(ivfdisk_train(idx, train, 16) == 0, "train");

    char snap[512];
    ASSERT(ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "save");
    float extra[4] = {9.f, 9.1f, 9.2f, 9.3f};
    uint64_t new_head = 0;
    ASSERT(ivfdisk_add_centroid(idx, extra, &new_head) == 0, "add centroid");
    ivfdisk_destroy(idx);

    char wal[1024];
    snprintf(wal, sizeof(wal), "%s/head_wal.bin", dir);
    FILE *f = fopen(wal, "ab");
    ASSERT(f != NULL, "open head wal");
    const unsigned char torn[7] = {0x57, 0x48, 0x56, 0x47, 0x01, 0x00, 0x00};
    ASSERT(fwrite(torn, 1, sizeof(torn), f) == sizeof(torn), "append torn record");
    ASSERT(fclose(f) == 0, "close head wal");

    GV_IVFDiskIndex *loaded = ivfdisk_reload(snap, dim, dir);
    ASSERT(loaded != NULL, "reload ignores torn tail");
    ASSERT(ivfdisk_nlist(loaded) == 5, "complete record replayed");
    ASSERT(ivfdisk_add_centroid(loaded, train, &new_head) == 0 && new_head == 5, "append after truncation");
    ivfdisk_destroy(loaded);

    loaded = ivfdisk_reload(snap, dim, dir);
    unlink(snap);
    ASSERT(loaded != NULL, "second reload");
    ASSERT(ivfdisk_nlist(loaded) == 6, "record appended after torn tail is replayed");
    ivfdisk_destroy(loaded);
    return 0;
}

static GV_IVFDiskIndex *trained_index(const char *dir, size_t dim, size_t wal_checkpoint_bytes)
{
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.data_dir = dir;
    cfg.head_wal_checkpoint_bytes = wal_checkpoint_bytes;
    float train[16 * 64];
    for (size_t i = 0; i < 16 * dim; ++i) train[i] = (float)(i / dim) * 0.1f + (float)(i % dim);
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    if (idx && ivfdisk_train(idx, train, 16) != 0) {
        ivfdisk_destroy(idx);
        idx = NULL;
    }
    return idx;
}

/** @brief A moved centroid survives a reopen when logging it also triggers a checkpoint. */
static int test_ivfdisk_moved_head_checkpoint(void)
{
    char dir[512], snap[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_moved") == 0, "mkdtemp");
    GV_IVFDiskIndex *idx = trained_index(dir, 4, 1);
    ASSERT(idx != NULL && ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "train and save");
    const float moved[4] = {9.f, 9.1f, 9.2f, 9.3f}, added[4] = {-5.f, -5.1f, -5.2f, -5.3f};
    uint64_t head = 0;
    ASSERT(ivfdisk_add_centroid(idx, added, &head) == 0 && head == 4, "add a centroid");
    ASSERT(ivfdisk_set_centroid(idx, 2, moved) == 0, "move a centroid");
    ivfdisk_destroy(idx);

    idx = ivfdisk_reload(snap, 4, dir);
    unlink(snap);
    ASSERT(idx != NULL && ivfdisk_nlist(idx) == 5, "reload");
    ASSERT(memcmp(ivfdisk_centroid(idx, 2), moved, sizeof(moved)) == 0, "moved centroid survives");
    ASSERT(memcmp(ivfdisk_centroid(idx, 4), added, sizeof(added)) == 0, "added centroid survives");
    ivfdisk_destroy(idx);
    return 0;
}

/** @brief A move that failed because the new log could not be made durable is not replayed later. */
static int test_ivfdisk_failed_move_not_replayed(void)
{
#ifndef _WIN32
    if (geteuid() == 0) return 0;
    char dir[512], snap[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_nomove") == 0, "mkdtemp");
    GV_IVFDiskIndex *idx = trained_index(dir, 4, 1u << 20);
    ASSERT(idx != NULL && ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "train and save");
    float before[4];
    const float moved[4] = {9.f, 9.1f, 9.2f, 9.3f};
    memcpy(before, ivfdisk_centroid(idx, 2), sizeof(before));
    ASSERT(chmod(dir, 0300) == 0, "make the directory unreadable");
    int rc = ivfdisk_set_centroid(idx, 2, moved);
    ASSERT(chmod(dir, 0700) == 0, "restore the directory");
    ASSERT(rc != 0, "the move fails");
    ASSERT(memcmp(ivfdisk_centroid(idx, 2), before, sizeof(before)) == 0, "and is not applied");
    ivfdisk_destroy(idx);

    idx = ivfdisk_reload(snap, 4, dir);
    unlink(snap);
    ASSERT(idx != NULL, "reload");
    ASSERT(memcmp(ivfdisk_centroid(idx, 2), before, sizeof(before)) == 0, "nor replayed");
    ivfdisk_destroy(idx);
#endif
    return 0;
}

/** @brief Centroid changes logged after one that hit a full disk survive a reopen. */
static int test_ivfdisk_head_wal_full_disk(void)
{
#ifndef _WIN32
    char dir[512], snap[512], wal[600];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_full") == 0, "mkdtemp");
    snprintf(wal, sizeof(wal), "%s/head_wal.bin", dir);
    GV_IVFDiskIndex *idx = trained_index(dir, 64, 1u << 20);
    ASSERT(idx != NULL && ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "train and save");
    float moved[64];
    for (size_t d = 0; d < 64; ++d) moved[d] = 9.f + (float)d * 0.1f;
    ASSERT(ivfdisk_set_centroid(idx, 1, moved) == 0, "first move");
    long whole = gv_test_file_size(wal);
    ASSERT(gv_test_cap_file_size(whole + 100) == 0, "fill the disk");
    int rc = ivfdisk_set_centroid(idx, 2, moved);
    ASSERT(gv_test_cap_file_size(-1) == 0, "make room");
    ASSERT(rc != 0, "a move on a full disk fails");
    ASSERT(gv_test_file_size(wal) == whole, "and leaves no part of its record");
    uint64_t head = 0;
    ASSERT(ivfdisk_set_centroid(idx, 3, moved) == 0, "move once there is room");
    ASSERT(ivfdisk_add_centroid(idx, moved, &head) == 0 && head == 4, "add once there is room");
    ivfdisk_destroy(idx);

    idx = ivfdisk_reload(snap, 64, dir);
    unlink(snap);
    ASSERT(idx != NULL && ivfdisk_nlist(idx) == 5, "the added head is replayed");
    ASSERT(memcmp(ivfdisk_centroid(idx, 3), moved, sizeof(moved)) == 0, "and so is the move");
    ASSERT(memcmp(ivfdisk_centroid(idx, 2), moved, sizeof(moved)) != 0, "but not the failed one");
    ivfdisk_destroy(idx);
#endif
    return 0;
}

/** @brief A head log that cannot be cut back after a failed append is replaced by a checkpoint. */
static int test_ivfdisk_head_wal_uncuttable(void)
{
#ifdef __linux__
    if (access("/dev/full", W_OK) != 0) return 0;
    char dir[512], snap[512], wal[600];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_uncut") == 0, "mkdtemp");
    snprintf(wal, sizeof(wal), "%s/head_wal.bin", dir);
    GV_IVFDiskIndex *idx = trained_index(dir, 4, 1u << 20);
    ASSERT(idx != NULL && ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "train and save");
    const float added[4] = {9.f, 9.1f, 9.2f, 9.3f};
    uint64_t head = 0;
    ASSERT(symlink("/dev/full", wal) == 0, "a log that can be neither written nor truncated");
    ASSERT(ivfdisk_add_centroid(idx, added, &head) != 0 && ivfdisk_nlist(idx) == 4, "the append fails");
    ASSERT(ivfdisk_add_centroid(idx, added, &head) == 0 && head == 4, "the next one starts a new log");
    ivfdisk_destroy(idx);

    idx = ivfdisk_reload(snap, 4, dir);
    unlink(snap);
    ASSERT(idx != NULL && ivfdisk_nlist(idx) == 5, "which is replayed");
    ASSERT(memcmp(ivfdisk_centroid(idx, 4), added, sizeof(added)) == 0, "with the added head");
    ivfdisk_destroy(idx);
#endif
    return 0;
}

static int test_ivfdisk_update_reopen_latest_wins(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_upd") == 0, "mkdtemp");

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 2;
    cfg.nprobe = 2;
    cfg.border_ratio = 0.f;
    cfg.data_dir = dir;

    const size_t dim = 2;
    GV_IVFDiskIndex *idx = ivfdisk_create(dim, &cfg);
    ASSERT(idx != NULL, "create");
    float train[8 * 2] = {0, 0, 0, 1, 1, 0, 1, 1, 50, 50, 50, 51, 51, 50, 51, 51};
    ASSERT(ivfdisk_train(idx, train, 8) == 0, "train");
    ASSERT(ivfdisk_insert(idx, train, dim, 7) == 0, "insert");
    float moved[2] = {50.5f, 50.5f};
    ASSERT(ivfdisk_update(idx, 7, moved, dim) == 0, "update to the other head");

    char snap[512];
    ASSERT(ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "save");
    ivfdisk_destroy(idx);

    GV_IVFDiskIndex *loaded = ivfdisk_reload(snap, dim, dir);
    unlink(snap);
    ASSERT(loaded != NULL, "reload");
    GV_SearchResult r[2];
    memset(r, 0, sizeof(r));
    int found = ivfdisk_search(loaded, moved, 2, r, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found == 1, "exactly one live copy after reopen");
    ASSERT(r[0].id == 7 && r[0].distance < 1e-4f, "updated copy wins");
    ivfdisk_destroy(loaded);
    return 0;
}

#define CLUSTER_DIM 32

/** @brief Overlapping clusters, unit length. */
static float *clustered_rows(size_t n, uint32_t seed)
{
    float *out = (float *)gv_alloc(n * CLUSTER_DIM * sizeof(float));
    if (!out) return NULL;
    uint32_t rng = seed;
    for (size_t i = 0; i < n; ++i) {
        uint32_t c = gv_xorshift32(&rng) % 40, crng = c * 7919u + 13u;
        float norm = 0;
        for (size_t d = 0; d < CLUSTER_DIM; ++d) {
            float centre = (float)(gv_xorshift32(&crng) % 2000) / 1000.f - 1.f;
            float v = centre + 0.8f * ((float)(gv_xorshift32(&rng) % 2000) / 1000.f - 1.f);
            out[i * CLUSTER_DIM + d] = v;
            norm += v * v;
        }
        for (size_t d = 0; d < CLUSTER_DIM; ++d) out[i * CLUSTER_DIM + d] /= sqrtf(norm);
    }
    return out;
}

/** @brief recall@10 against an exact scan of the rows that are neither dead nor outside @p allow. */
static double ivfdisk_recall(GV_IVFDiskIndex *idx, const float *data, size_t n, const uint8_t *dead,
                             GV_DistanceType metric, const GV_IdBitmap *allow)
{
    float *queries = clustered_rows(30, 991);
    float *dist = (float *)gv_alloc(n * sizeof(float));
    size_t hits = 0, want = 0;
    for (size_t q = 0; queries && dist && q < 30; ++q) {
        GV_SearchResult r[10];
        const float *qv = queries + q * CLUSTER_DIM;
        int found = ivfdisk_search_filtered(idx, qv, 10, r, metric, allow);
        for (size_t i = 0; i < n; ++i) {
            int skip = (dead && dead[i]) || (allow && !gv_id_bitmap_contains(allow, i));
            dist[i] = skip ? INFINITY : gv_distance_raw(qv, data + i * CLUSTER_DIM, CLUSTER_DIM, metric);
        }
        for (int i = 0; i < found; ++i) {
            size_t closer = 0;
            for (int j = 0; j < i; ++j) if (r[j].id == r[i].id) hits = 0, want += 1000000;
            for (size_t j = 0; j < n; ++j) closer += dist[j] < dist[r[i].id];
            hits += closer < 10 && isfinite(dist[r[i].id]) && fabsf(r[i].distance - dist[r[i].id]) < 1e-2f;
        }
        size_t have = 0;
        for (size_t i = 0; i < n; ++i) have += isfinite(dist[i]);
        want += have < 10 ? have : 10;
    }
    gv_free(queries);
    gv_free(dist);
    return want ? (double)hits / (double)want : 1.0;
}

static GV_IVFDiskIndex *ivfdisk_built(const char *stem, char *dir, size_t cap, const float *data, size_t n, int sq8,
                                      size_t max_list_bytes)
{
    if (gv_test_mkdtemp(dir, cap, stem) != 0) return NULL;
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.use_sq8 = sq8;
    cfg.data_dir = dir;
    if (max_list_bytes) cfg.max_list_bytes = max_list_bytes;
    GV_IVFDiskIndex *idx = ivfdisk_create(CLUSTER_DIM, &cfg);
    size_t *ids = (size_t *)gv_alloc(n * sizeof(size_t));
    for (size_t i = 0; ids && i < n; ++i) ids[i] = i;
    if (!idx || !ids || ivfdisk_train(idx, data, n) != 0 ||
        ivfdisk_insert_batch(idx, data, n, CLUSTER_DIM, ids) != 0) {
        ivfdisk_destroy(idx);
        idx = NULL;
    }
    gv_free(ids);
    return idx;
}

static int test_ivfdisk_coded_recall(void)
{
    const size_t n = 6000;
    float *data = clustered_rows(n, 5);
    ASSERT(data != NULL, "data");
    for (int sq8 = 0; sq8 < 2; ++sq8) {
        char dir[512];
        GV_IVFDiskIndex *idx = ivfdisk_built("gv_ivfdisk_coded", dir, sizeof(dir), data, n, sq8, 0);
        ASSERT(idx != NULL, "build with automatic nlist");
        ASSERT(ivfdisk_nlist(idx) > 100, "nlist chosen from the data");
        ivfdisk_set_nprobe(idx, 64);
        GV_DistanceType metrics[] = { GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_DOT_PRODUCT, GV_DISTANCE_COSINE, GV_DISTANCE_MANHATTAN };
        for (size_t m = 0; m < 4; ++m) {
            double r = ivfdisk_recall(idx, data, n, NULL, metrics[m], NULL);
            fprintf(stderr, "  sq8 %d metric %zu recall %.3f\n", sq8, m, r);
            ASSERT(r >= (sq8 ? 0.85 : 0.93), "recall");
        }
        ivfdisk_destroy(idx);
    }
    gv_free(data);
    return 0;
}

/** A range search returns the nearest rows inside the radius, all of them when they fit. */
static int test_ivfdisk_range(void)
{
    const size_t n = 6000;
    char dir[512];
    float *data = clustered_rows(n, 8), *dist = (float *)gv_alloc(n * sizeof(float));
    GV_IVFDiskIndex *idx = data && dist ? ivfdisk_built("gv_ivfdisk_range", dir, sizeof(dir), data, n, 0, 0) : NULL;
    ASSERT(idx != NULL, "build");
    GV_IdBitmap *allow = gv_id_bitmap_create();
    for (size_t i = 0; i < n; i += 9) ASSERT(gv_id_bitmap_add(allow, i) == 0, "allow");
    GV_DistanceType metrics[] = { GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_DOT_PRODUCT, GV_DISTANCE_COSINE };
    static GV_SearchResult r[6000];
    for (size_t m = 0; m < 3; ++m) {
        for (int filtered = 0; filtered < 2; ++filtered) {
            size_t found = 0, inside = 0, nearby = 0, capped = 0;
            for (size_t q = 0; q < 20; ++q) {
                const float *qv = data + q * 37 * CLUSTER_DIM;
                float radius = metrics[m] == GV_DISTANCE_EUCLIDEAN ? 0.9f : metrics[m] == GV_DISTANCE_COSINE ? 0.4f : -0.6f;
                int got = ivfdisk_range_search(idx, qv, radius, r, n, metrics[m], filtered ? allow : NULL);
                ASSERT(got >= 0, "range");
                for (size_t i = 0; i < n; ++i) {
                    dist[i] = gv_distance_raw(qv, data + i * CLUSTER_DIM, CLUSTER_DIM, metrics[m]);
                    inside += dist[i] <= radius && (!filtered || i % 9 == 0);
                }
                for (int i = 0; i < got; ++i) {
                    ASSERT(r[i].distance <= radius && fabsf(r[i].distance - dist[r[i].id]) < 1e-3f, "inside the radius");
                    ASSERT(!filtered || r[i].id % 9 == 0, "allowed");
                    ASSERT(i == 0 || r[i - 1].distance <= r[i].distance, "ascending");
                }
                found += (size_t)got;
                if (got > 3) {
                    GV_SearchResult top[3];
                    ASSERT(ivfdisk_range_search(idx, qv, radius, top, 3, metrics[m], filtered ? allow : NULL) == 3, "capped");
                    for (int i = 0; i < 3; ++i) nearby += fabsf(top[i].distance - r[i].distance) < 1e-4f;
                    capped += 3;
                }
            }
            fprintf(stderr, "  metric %zu filtered %d: %zu of %zu rows inside\n", m, filtered, found, inside);
            ASSERT(inside > 60 && (double)found >= 0.95 * (double)inside, "range recall");
            ASSERT((double)nearby >= 0.9 * (double)capped, "a cap keeps the nearest");
        }
    }
    ASSERT(ivfdisk_range_search(idx, data, -1.0f, r, 5, GV_DISTANCE_EUCLIDEAN, NULL) == -1, "negative radius");
    ASSERT(ivfdisk_range_search(idx, data, NAN, r, 5, GV_DISTANCE_EUCLIDEAN, NULL) == -1, "NaN radius");
    ASSERT(ivfdisk_range_search(idx, data, 1.0f, r, 0, GV_DISTANCE_EUCLIDEAN, NULL) == 0, "no room");
    gv_id_bitmap_free(allow);
    ivfdisk_destroy(idx);
    gv_free(data);
    gv_free(dist);
    return 0;
}

static int test_ivfdisk_filtered(void)
{
    const size_t n = 6000;
    char dir[512];
    float *data = clustered_rows(n, 6);
    GV_IVFDiskIndex *idx = data ? ivfdisk_built("gv_ivfdisk_filter", dir, sizeof(dir), data, n, 0, 0) : NULL;
    ASSERT(idx != NULL, "build");
    size_t steps[] = { 2, 50, 1500 };
    for (size_t s = 0; s < 3; ++s) {
        GV_IdBitmap *allow = gv_id_bitmap_create();
        for (size_t i = 1; i < n; i += steps[s]) ASSERT(gv_id_bitmap_add(allow, i) == 0, "allow");
        double r = ivfdisk_recall(idx, data, n, NULL, GV_DISTANCE_EUCLIDEAN, allow);
        fprintf(stderr, "  one in %zu allowed: recall %.3f\n", steps[s], r);
        ASSERT(r >= 0.9, "filtered recall");
        gv_id_bitmap_free(allow);
    }
    GV_IdBitmap *none = gv_id_bitmap_create();
    GV_SearchResult r[4];
    ASSERT(ivfdisk_search_filtered(idx, data, 4, r, GV_DISTANCE_EUCLIDEAN, none) == 0, "empty allow-list");
    ASSERT(gv_id_bitmap_add(none, 999999) == 0, "unknown id");
    ASSERT(ivfdisk_search_filtered(idx, data, 4, r, GV_DISTANCE_EUCLIDEAN, none) == 0, "unknown id matches nothing");
    gv_id_bitmap_free(none);
    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

static int test_ivfdisk_churn_reload(void)
{
    const size_t n = 5000;
    char dir[512], snap[512];
    float *data = clustered_rows(n, 8), *other = clustered_rows(n, 9);
    uint8_t *dead = (uint8_t *)gv_calloc(n, 1);
    GV_IVFDiskIndex *idx = data && other && dead ? ivfdisk_built("gv_ivfdisk_churn", dir, sizeof(dir), data, n, 0, 8192) : NULL;
    ASSERT(idx != NULL, "build");
    for (size_t i = 0; i < 300; ++i) {
        size_t id = i * 10;
        ASSERT(ivfdisk_delete(idx, id, NULL) == 0, "delete");
        ASSERT(ivfdisk_delete(idx, id, NULL) != 0, "second delete fails");
        dead[id] = 1;
        id += 5;
        memcpy(data + id * CLUSTER_DIM, other + id * CLUSTER_DIM, CLUSTER_DIM * sizeof(float));
        ASSERT(ivfdisk_update(idx, id, data + id * CLUSTER_DIM, CLUSTER_DIM) == 0, "update");
    }
    for (size_t id = 0; id < 100; id += 10) {
        ASSERT(ivfdisk_insert(idx, data + id * CLUSTER_DIM, CLUSTER_DIM, id) == 0, "insert a deleted id again");
        dead[id] = 0;
    }
    size_t live = 0, splits = 0;
    GV_IVFDiskMaintenanceConfig mc;
    ivfdisk_maintenance_config_init(&mc);
    for (int round = 0; round < 3; ++round) {
        ivfdisk_set_nprobe(idx, ivfdisk_nlist(idx));
        ASSERT(ivfdisk_recall(idx, data, n, dead, GV_DISTANCE_EUCLIDEAN, NULL) >= 0.99, "recall after churn");
        live = 0;
        for (size_t h = 0; h < ivfdisk_nlist(idx); ++h) live += ivfdisk_head_live_count(idx, h);
        ASSERT(live >= n - 290 && live <= 2 * n, "live counts");
        if (round == 0) {
            GV_IVFDiskMaintenanceStats ms;
            do {
                ASSERT(ivfdisk_maintenance_run(idx, &mc, &ms) == 0, "maintenance");
                splits += ms.splits;
            } while (ms.jobs_run > 0 && splits < 1000);
            ASSERT(splits > 0, "lists beyond the limit were split");
        } else if (round == 1) {
            ASSERT(ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "save");
            ivfdisk_destroy(idx);
            idx = ivfdisk_reload(snap, CLUSTER_DIM, dir);
            unlink(snap);
            ASSERT(idx != NULL, "reload");
            size_t again = 0;
            for (size_t h = 0; h < ivfdisk_nlist(idx); ++h) again += ivfdisk_head_live_count(idx, h);
            ASSERT(again == live, "live counts rebuilt");
        }
    }
    ivfdisk_destroy(idx);
    gv_free(data);
    gv_free(other);
    gv_free(dead);
    return 0;
}

/** @brief Most segments any head has. */
static size_t longest_chain(GV_IVFDiskIndex *idx)
{
    size_t most = 0;
    for (size_t h = 0; h < ivfdisk_nlist(idx); ++h) {
        GV_PostingHeadSize sz;
        posting_catalog_head_size(ivfdisk_catalog(idx), h, &sz);
        if (sz.segment_count > most) most = sz.segment_count;
    }
    return most;
}

static int test_ivfdisk_single_writes_fold(void)
{
    const size_t n = 800;
    char dir[512], snap[512];
    float *data = clustered_rows(n, 11), *other = clustered_rows(n, 12);
    uint8_t *dead = (uint8_t *)gv_calloc(n, 1);
    GV_IVFDiskIndex *idx = data && other && dead ? ivfdisk_built("gv_ivfdisk_fold", dir, sizeof(dir), data, n, 0, 0) : NULL;
    ASSERT(idx != NULL, "build");
    uint32_t rng = 3;
    for (size_t op = 0; op < 6000; ++op) {
        size_t id = gv_xorshift32(&rng) % n;
        if (!dead[id] && gv_xorshift32(&rng) % 3 == 0) {
            ASSERT(ivfdisk_delete(idx, id, NULL) == 0, "delete");
            dead[id] = 1;
            continue;
        }
        memcpy(data + id * CLUSTER_DIM, other + (gv_xorshift32(&rng) % n) * CLUSTER_DIM, CLUSTER_DIM * sizeof(float));
        ASSERT((dead[id] ? ivfdisk_insert(idx, data + id * CLUSTER_DIM, CLUSTER_DIM, id)
                         : ivfdisk_update(idx, id, data + id * CLUSTER_DIM, CLUSTER_DIM)) == 0, "write");
        dead[id] = 0;
    }
    ASSERT(longest_chain(idx) <= 24, "small segments were folded");
    for (int round = 0; round < 2; ++round) {
        ivfdisk_set_nprobe(idx, ivfdisk_nlist(idx));
        ASSERT(ivfdisk_recall(idx, data, n, dead, GV_DISTANCE_EUCLIDEAN, NULL) >= 0.999, "every write is found");
        for (size_t id = 0; id < n; ++id) {
            ASSERT((ivfdisk_delete(idx, id, NULL) == 0) == !dead[id], "live set matches");
            if (!dead[id]) ASSERT(ivfdisk_insert(idx, data + id * CLUSTER_DIM, CLUSTER_DIM, id) == 0, "put back");
        }
        if (round == 1) break;
        ASSERT(ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "save");
        ivfdisk_destroy(idx);
        idx = ivfdisk_reload(snap, CLUSTER_DIM, dir);
        unlink(snap);
        ASSERT(idx != NULL, "reload");
    }
    ivfdisk_destroy(idx);
    gv_free(data);
    gv_free(other);
    gv_free(dead);
    return 0;
}

static int test_ivfdisk_fold_unreadable_tail(void)
{
    char dir[512], path[600];
    float *data = clustered_rows(64, 13);
    ASSERT(data != NULL && gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_tail") == 0, "setup");
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 1;
    cfg.data_dir = dir;
    GV_IVFDiskIndex *idx = ivfdisk_create(CLUSTER_DIM, &cfg);
    ASSERT(idx && ivfdisk_train(idx, data, 64) == 0, "train");
    for (size_t i = 0; i < 8; ++i) ASSERT(ivfdisk_insert(idx, data + i * CLUSTER_DIM, CLUSTER_DIM, i) == 0, "insert");
    ASSERT(longest_chain(idx) == 8, "one segment per write so far");
    snprintf(path, sizeof(path), "%s/segments/ext_%016llx.gvx", dir, 1ull);
    FILE *f = fopen(path, "r+b");
    uint8_t junk[16];
    memset(junk, 0xa5, sizeof(junk));
    ASSERT(f && fseek(f, -(long)(CLUSTER_DIM * sizeof(float)), SEEK_END) == 0 &&
           fwrite(junk, 1, sizeof(junk), f) == sizeof(junk) && fclose(f) == 0, "damage the newest vector");
    ASSERT(ivfdisk_insert(idx, data + 8 * CLUSTER_DIM, CLUSTER_DIM, 8) == 0, "a write does not depend on old segments");
    ASSERT(longest_chain(idx) == 9 && ivfdisk_count(idx) == 9, "nothing was dropped");
    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

static int test_ivfdisk_batch_same_id(void)
{
    char dir[512];
    float *data = clustered_rows(400, 10);
    GV_IVFDiskIndex *idx = data ? ivfdisk_built("gv_ivfdisk_same", dir, sizeof(dir), data, 400, 0, 0) : NULL;
    ASSERT(idx != NULL, "build");
    size_t ids[3] = { 500, 500, 7 };
    ASSERT(ivfdisk_insert_batch(idx, data + 10 * CLUSTER_DIM, 3, CLUSTER_DIM, ids) == 0, "batch naming an id twice");
    ivfdisk_set_nprobe(idx, ivfdisk_nlist(idx));
    GV_SearchResult r[3];
    ASSERT(ivfdisk_search(idx, data + 11 * CLUSTER_DIM, 3, r, GV_DISTANCE_EUCLIDEAN) == 3, "search");
    ASSERT((r[0].id == 500 || r[1].id == 500) && r[2].id != 500 && r[1].distance < 1e-3f, "last copy wins, once");
    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

static int test_ivfdisk_untrained_auto_roundtrip(void)
{
    char dir[512], snap[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_ivfdisk_auto") == 0, "mkdtemp");
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    ASSERT(cfg.nlist == 0, "automatic by default");
    cfg.data_dir = dir;
    GV_IVFDiskIndex *idx = ivfdisk_create(CLUSTER_DIM, &cfg);
    ASSERT(idx != NULL && !ivfdisk_is_trained(idx), "create");
    ASSERT(ivfdisk_save_snapshot(idx, snap, sizeof(snap)) == 0, "save untrained");
    ivfdisk_destroy(idx);
    idx = ivfdisk_reload(snap, CLUSTER_DIM, dir);
    unlink(snap);
    ASSERT(idx != NULL && !ivfdisk_is_trained(idx), "load untrained");
    float *data = clustered_rows(1000, 3);
    ASSERT(data && ivfdisk_train(idx, data, 1000) == 0 && ivfdisk_nlist(idx) > 1, "train after load");
    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

typedef struct {
    GV_IVFDiskIndex *idx;
    const float *data;
    int ok;
} SearchThread;

static void *search_thread(void *arg)
{
    SearchThread *t = (SearchThread *)arg;
    t->ok = 1;
    for (size_t i = 0; i < 150; ++i) {
        GV_SearchResult r[5];
        int n = ivfdisk_search(t->idx, t->data + i * CLUSTER_DIM, 5, r, GV_DISTANCE_EUCLIDEAN);
        t->ok = t->ok && n == 5 && r[0].id == i;
    }
    return NULL;
}

static int test_ivfdisk_concurrent_search(void)
{
    char dir[512];
    float *data = clustered_rows(3000, 12);
    GV_IVFDiskIndex *idx = data ? ivfdisk_built("gv_ivfdisk_conc", dir, sizeof(dir), data, 3000, 0, 0) : NULL;
    ASSERT(idx != NULL, "build");
    pthread_t th[4];
    SearchThread ctx[4];
    for (int i = 0; i < 4; ++i) {
        ctx[i] = (SearchThread){ idx, data, 0 };
        ASSERT(pthread_create(&th[i], NULL, search_thread, &ctx[i]) == 0, "thread");
    }
    int ok = 1;
    for (int i = 0; i < 4; ++i) {
        pthread_join(th[i], NULL);
        ok = ok && ctx[i].ok;
    }
    ASSERT(ok, "every thread finds every vector");
    ivfdisk_destroy(idx);
    gv_free(data);
    return 0;
}

int main(void)
{
    struct { const char *name; int (*fn)(void); } tests[] = {
        { "create/train/search", test_ivfdisk_create_train_search },
        { "save/load roundtrip", test_ivfdisk_save_load_roundtrip },
        { "db save/load", test_db_ivfdisk_save_load },
        { "delete/update", test_ivfdisk_delete_update },
        { "sq8/hnsw head", test_ivfdisk_sq8_and_hnsw },
        { "recall vs flat", test_ivfdisk_recall_vs_flat },
        { "border replication", test_ivfdisk_border_replication },
        { "head_ratio enforced", test_ivfdisk_head_ratio_enforced },
        { "wal replay", test_db_ivfdisk_wal_replay },
        { "mmap open", test_db_ivfdisk_mmap_open },
        { "maintenance merge", test_ivfdisk_maintenance_merge },
        { "maintenance split", test_ivfdisk_maintenance_split },
        { "maintenance multi split", test_ivfdisk_maintenance_multi_split },
        { "lazy merge on search", test_ivfdisk_lazy_merge_on_search },
        { "head checkpoint replay", test_ivfdisk_head_checkpoint_replay },
        { "head checkpoint timer", test_ivfdisk_head_checkpoint_timer },
        { "split reopen reachable", test_ivfdisk_split_reopen_reachable },
        { "head wal torn tail", test_ivfdisk_head_wal_torn_tail },
        { "moved head checkpoint", test_ivfdisk_moved_head_checkpoint },
        { "failed move not replayed", test_ivfdisk_failed_move_not_replayed },
        { "head wal on a full disk", test_ivfdisk_head_wal_full_disk },
        { "head wal that cannot be cut", test_ivfdisk_head_wal_uncuttable },
        { "update reopen latest wins", test_ivfdisk_update_reopen_latest_wins },
        { "coded recall", test_ivfdisk_coded_recall },
        { "filtered search", test_ivfdisk_filtered },
        { "range search", test_ivfdisk_range },
        { "churn, maintenance, reload", test_ivfdisk_churn_reload },
        { "single writes fold", test_ivfdisk_single_writes_fold },
        { "fold with an unreadable tail", test_ivfdisk_fold_unreadable_tail },
        { "batch naming an id twice", test_ivfdisk_batch_same_id },
        { "untrained automatic nlist", test_ivfdisk_untrained_auto_roundtrip },
        { "concurrent search", test_ivfdisk_concurrent_search },
    };
    int failed = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        fprintf(stderr, "Running %s...\n", tests[i].name);
        if (tests[i].fn() != 0) failed++;
    }
    gv_ivfdisk_cleanup_tmp();
    if (failed) {
        fprintf(stderr, "%d test(s) failed\n", failed);
        return 1;
    }
    fprintf(stderr, "All IVFDisk tests passed\n");
    return 0;
}
