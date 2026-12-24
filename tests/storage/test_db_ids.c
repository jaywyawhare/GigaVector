#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "core/compat.h"
#include "schema/metadata.h"
#include "core/utils.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "../test_tmp.h"

#define D 8
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return -1; } } while (0)

static void fill(float *v, size_t seed) {
    for (size_t i = 0; i < D; i++) v[i] = (float)((seed * 31 + i * 17) % 97 + seed) / 128.0f;
}

/** @brief row_is for index types that keep no readable rows: exactly one hit near @p want carries @p id, with @p tag. */
static int found_by_search(GV_Database *db, const char *id, const float *want, const char *tag) {
    GV_SearchResult r[16];
    int n = db_search(db, want, 16, r, GV_DISTANCE_EUCLIDEAN), hits = 0, tagged = 0;
    for (int i = 0; i < n; i++) {
        int mine = 0, tag_ok = 0;
        for (const GV_Metadata *m = r[i].vector ? r[i].vector->metadata : NULL; m; m = m->next) {
            mine |= strcmp(m->key, "chunk_id") == 0 && strcmp(m->value, id) == 0;
            tag_ok |= tag != NULL && strcmp(m->key, "tag") == 0 && strcmp(m->value, tag) == 0;
        }
        hits += mine;
        tagged += mine && tag_ok;
    }
    if (n > 0) gv_search_results_free(r, (size_t)n);
    size_t slot = 0;
    char name[64];
    if (hits != 1 || tagged != 1) printf("  search for %s: %d results, %d with the id, %d with the tag\n", id, n, hits, tagged);
    return hits == 1 && tagged == 1 && db_get_index_by_id(db, id, &slot) == 0 &&
           db_get_id_by_index_copy(db, slot, name, sizeof(name)) == 0 && strcmp(name, id) == 0;
}

/** @brief 1 when @p id reads back the vector of @p seed and metadata tag @p tag. */
static int row_is(GV_Database *db, const char *id, size_t seed, const char *tag) {
    float want[D], got[D];
    GV_Metadata *m = NULL;
    size_t slot = 0;
    fill(want, seed);
    int rc = db_get_by_id(db, id, got, D, &m, &slot);
    if (rc == -4) return found_by_search(db, id, want, tag);
    if (rc != 0) return 0;
    int ok = memcmp(want, got, sizeof(want)) == 0;
    const char *t = NULL, *cid = NULL;
    for (GV_Metadata *p = m; p; p = p->next) {
        if (strcmp(p->key, "tag") == 0) t = p->value;
        if (strcmp(p->key, "chunk_id") == 0) cid = p->value;
    }
    ok = ok && cid != NULL && strcmp(cid, id) == 0 && (tag == NULL ? t == NULL : t != NULL && strcmp(t, tag) == 0);
    char name[64];
    ok = ok && db_get_id_by_index_copy(db, slot, name, sizeof(name)) == 0 && strcmp(name, id) == 0;
    metadata_free(m);
    return ok;
}

static int put(GV_Database *db, const char *id, size_t seed, const char *tag, GV_IdMode mode) {
    float v[D];
    const char *k[2] = { "tag", "chunk_id" }, *val[2] = { tag, "someone-else" };
    fill(v, seed);
    GV_BatchItem it = { v, D, k, val, 2 };
    int st = 0;
    return db_add_vectors_by_id(db, &it, &id, mode, 1, NULL, &st) == 1 ? 0 : st;
}

static int test_modes(GV_IndexType type) {
    char dir[256], path[512];
    CHECK(gv_test_mkdtemp(dir, sizeof(dir), "gv_ids") == 0);
    snprintf(path, sizeof(path), "%s/db", dir);
    GV_Database *db = db_open(path, D, type);
    CHECK(db != NULL);
    if (type == GV_INDEX_TYPE_IVFFLAT || type == GV_INDEX_TYPE_IVFSQ8 || type == GV_INDEX_TYPE_IVFPQ ||
        type == GV_INDEX_TYPE_PQ || type == GV_INDEX_TYPE_IVFTURBOQUANT || type == GV_INDEX_TYPE_IVFDISK) {
        static float t[1024 * D];
        for (size_t i = 0; i < 1024; i++) fill(t + i * D, i);
        int rc = type == GV_INDEX_TYPE_IVFFLAT ? db_ivfflat_train(db, t, 1024, D)
               : type == GV_INDEX_TYPE_IVFTURBOQUANT ? db_ivfturboquant_train(db, t, 1024, D)
               : type == GV_INDEX_TYPE_IVFDISK ? db_ivfdisk_train(db, t, 1024, D)
               : type == GV_INDEX_TYPE_IVFSQ8 ? db_ivfsq8_train(db, t, 1024, D)
               : type == GV_INDEX_TYPE_IVFPQ ? db_ivfpq_train(db, t, 1024, D) : db_pq_train(db, t, 1024, D);
        CHECK(rc == 0 && db_save(db, NULL) == 0);
    }
    CHECK(put(db, "a", 1, "one", GV_ID_INSERT) == 0);
    CHECK(put(db, "b", 2, "two", GV_ID_INSERT) == 0);
    CHECK(put(db, "a", 3, "x", GV_ID_INSERT) == GV_BATCH_EEXISTS);
    CHECK(put(db, "", 3, "x", GV_ID_INSERT) == GV_BATCH_EINVAL);
    CHECK(row_is(db, "a", 1, "one") && row_is(db, "b", 2, "two"));
    CHECK(put(db, "a", 4, "four", GV_ID_UPSERT) == 0);
    CHECK(row_is(db, "a", 4, "four") && row_is(db, "b", 2, "two"));

    float bad[D];
    fill(bad, 5);
    bad[3] = NAN;
    CHECK(db_upsert_by_id(db, "a", bad, D, NULL, NULL, 0) == -1);
    CHECK(db_upsert_by_id(db, "a", bad, D - 1, NULL, NULL, 0) == -1);
    CHECK(row_is(db, "a", 4, "four"));

    const char *k = "tag", *v = "five";
    float nv[D];
    fill(nv, 5);
    float probe[D];
    if (db_get_by_id(db, "a", probe, D, NULL, NULL) == -4) {
        CHECK(db_update_by_id(db, "a", nv, D, &k, &v, 1) == -1 && row_is(db, "a", 4, "four"));
        CHECK(db_update_by_id(db, "a", nv, D, NULL, NULL, 0) == 0 && row_is(db, "a", 5, "four"));
        CHECK(db_upsert_by_id(db, "a", nv, D, &k, &v, 1) == 0);
    } else {
        CHECK(db_update_by_id(db, "a", nv, D, &k, &v, 1) == 0);
    }
    CHECK(row_is(db, "a", 5, "five"));
    const char *ck = "chunk_id", *cv = "stolen";
    CHECK(db_update_by_id(db, "a", NULL, 0, &ck, &cv, 1) == 0 && row_is(db, "a", 5, "five"));
    CHECK(db_update_by_id(db, "nobody", nv, D, NULL, NULL, 0) == -1);

    size_t slot = 0;
    float got[D];
    CHECK(db_get_index_by_id(db, "b", &slot) == 0 && db_delete_vector_by_index(db, slot) == 0);
    CHECK(db_get_by_id(db, "b", got, D, NULL, NULL) == -2);
    CHECK(db_get_index_by_id(db, "b", &slot) != 0);
    CHECK(put(db, "b", 6, "six", GV_ID_INSERT) == 0);
    CHECK(put(db, "c", 7, "seven", GV_ID_INSERT) == 0);
    CHECK(db_delete_by_id(db, "c") == 0 && db_delete_by_id(db, "c") != 0);

    db_close(db);
    db = db_open(path, D, type);
    CHECK(db != NULL);
    CHECK(row_is(db, "a", 5, "five") && row_is(db, "b", 6, "six") && db_get_by_id(db, "c", got, D, NULL, NULL) == -2);
    CHECK(db_save(db, NULL) == 0);
    CHECK(put(db, "a", 8, "eight", GV_ID_UPSERT) == 0);
    db_close(db);
    db = db_open(path, D, type);
    CHECK(db != NULL && row_is(db, "a", 8, "eight") && row_is(db, "b", 6, "six"));
    if (db_compact(db) == 0) CHECK(row_is(db, "a", 8, "eight") && row_is(db, "b", 6, "six"));
    db_close(db);
    gv_test_rmrf(dir);
    return 0;
}

static int test_batch(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL);
    enum { N = 1500 };
    static float data[N][D];
    static char names[N][16];
    static const char *ids[N];
    static GV_BatchItem it[N];
    static size_t slots[N];
    static int st[N];
    for (size_t i = 0; i < N; i++) {
        fill(data[i], i);
        snprintf(names[i], sizeof(names[i]), "r%zu", i % 1000);
        ids[i] = i == 7 ? NULL : names[i];
        it[i] = (GV_BatchItem){ data[i], D, NULL, NULL, 0 };
    }
    data[1200][0] = INFINITY;
    CHECK(db_add_vectors_by_id(db, it, ids, GV_ID_UPSERT, N, slots, st) == N - 1 && st[1200] == GV_BATCH_ENONFINITE);
    CHECK(row_is(db, "r200", 200, NULL) && row_is(db, "r499", 1499, NULL) && row_is(db, "r500", 500, NULL));
    size_t live = 0;
    for (size_t i = 0; i < N; i++) live += st[i] == 0 && db_get_vector_copy(db, slots[i], data[0], D, NULL) == 0;
    CHECK(live == 1001);
    const char *same[2] = { "z", "z" };
    fill(data[0], 0);
    CHECK(db_add_vectors_by_id(db, it, same, GV_ID_INSERT, 2, slots, st) == 1 && st[1] == GV_BATCH_EEXISTS);
    CHECK(db_add_vectors_by_id(db, it, same, GV_ID_UPSERT, 2, slots, st) == 2 && row_is(db, "z", 1, NULL));
    db_close(db);
    return 0;
}

/** @brief Every row, id and pair of one database replaces those of another; a mismatch changes nothing. */
static int test_replace_rows(void) {
    GV_Database *a = db_open(NULL, D, GV_INDEX_TYPE_HNSW), *b = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    GV_Database *narrow = db_open(NULL, D - 1, GV_INDEX_TYPE_FLAT), *ivf = db_open(NULL, D, GV_INDEX_TYPE_IVFFLAT);
    CHECK(a && b && narrow && ivf);
    char id[16];
    for (size_t i = 0; i < 600; i++) {
        snprintf(id, sizeof(id), "k%zu", i);
        CHECK(put(b, id, i, "new", GV_ID_INSERT) == 0);
        if (i < 5) CHECK(put(a, id, i + 1000, "old", GV_ID_INSERT) == 0);
    }
    float v[D];
    fill(v, 77);
    CHECK(put(a, "gone", 1, "old", GV_ID_INSERT) == 0 && db_add_vector(b, v, D) == 0 && db_delete_by_id(b, "k9") == 0);
    CHECK(db_replace_rows(a, narrow) == -1 && db_replace_rows(a, ivf) == -1 && db_replace_rows(a, a) == -1);
    CHECK(row_is(a, "k3", 1003, "old"));
    CHECK(db_replace_rows(a, b) == 600 && database_live_count(a) == 600);
    CHECK(row_is(a, "k3", 3, "new") && row_is(a, "k599", 599, "new"));
    CHECK(db_get_by_id(a, "gone", v, D, NULL, NULL) == -2 && db_get_by_id(a, "k9", v, D, NULL, NULL) == -2);

    GV_ResourceLimits lim;
    memset(&lim, 0, sizeof(lim));
    lim.max_vectors = database_count(a) + 300;
    CHECK(db_set_resource_limits(a, &lim) == 0);
    CHECK(db_replace_rows(a, b) == -1 && row_is(a, "k3", 3, "new") && row_is(a, "k599", 599, "new"));
    CHECK(database_live_count(a) == 600);
    db_close(a);
    db_close(b);
    db_close(narrow);
    db_close(ivf);
    return 0;
}

typedef struct { GV_Database *db; int id; int failed; } Worker;

static void *hammer(void *arg) {
    Worker *w = (Worker *)arg;
    for (size_t i = 0; i < 300; i++) {
        float got[D];
        if (w->id < 2) {
            if (put(w->db, "shared", i, "t", GV_ID_UPSERT) != 0) w->failed = 1;
        } else if (db_get_by_id(w->db, "shared", got, D, NULL, NULL) != 0) {
            w->failed = 1;
        }
    }
    return NULL;
}

/** @brief db_update_row changes vector and metadata of a live row together, keeps its id and refuses others. */
static int test_update_row(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL && put(db, "a", 1, "one", GV_ID_INSERT) == 0);
    size_t at;
    float v[D] = {0}, bad[D] = {0};
    const char *k[] = {"t", "chunk_id"}, *vals[] = {"two", "b"};
    v[0] = 7;
    bad[0] = 0.0f / 0.0f;
    CHECK(db_get_index_by_id(db, "a", &at) == 0 && db_update_row(db, at, v, D, k, vals, 2) == 0);
    float got[D];
    GV_Metadata *m = NULL;
    CHECK(db_get_by_id(db, "a", got, D, &m, NULL) == 0 && got[0] == 7);
    metadata_free(m);
    CHECK(db_get_by_id(db, "b", got, D, NULL, NULL) == -2);
    CHECK(db_update_row(db, at, bad, D, NULL, NULL, 0) == -1 && db_update_row(db, at + 1, v, D, NULL, NULL, 0) == -2);
    CHECK(db_delete_by_id(db, "a") == 0 && db_update_row(db, at, v, D, NULL, NULL, 0) == -2);
    db_close(db);
    return 0;
}

/** @brief Compact a database again and again until told to stop. */
static void *compactor(void *arg) {
    Worker *w = (Worker *)arg;
    while (!__atomic_load_n(&w->failed, __ATOMIC_RELAXED)) {
        (void)put(w->db, "gone", 1, "t", GV_ID_UPSERT);
        (void)db_delete_by_id(w->db, "gone");
        (void)db_compact(w->db);
    }
    return NULL;
}

static int g_held;

/** @brief Stop a compaction that built its copy until the replacing thread had time to start. */
static void hold_built(const char *step) {
    if (strcmp(step, "compact-built") != 0) return;
    __atomic_store_n(&g_held, 1, __ATOMIC_RELEASE);
    usleep(300000);
}

/** @brief Replacing every row while a compaction renumbers them deletes the old rows, never the new ones. */
static int test_replace_during_compaction(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT), *src = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    CHECK(db && src);
    char id[16];
    for (size_t i = 0; i < 1000; i++) {
        snprintf(id, sizeof(id), "o%zu", i);
        CHECK(put(db, id, i, "old", GV_ID_INSERT) == 0);
    }
    for (size_t i = 0; i < 500; i++) CHECK(db_delete_vector_by_index(db, i) == 0);
    for (size_t i = 0; i < 300; i++) {
        snprintf(id, sizeof(id), "n%zu", i);
        CHECK(put(src, id, i + 5000, "new", GV_ID_INSERT) == 0);
    }
    __atomic_store_n(&g_held, 0, __ATOMIC_RELEASE);
    db_maint_step_hook = hold_built;
    db_set_deleted_ratio_threshold(db, 0.1);
    db_set_compaction_interval(db, 1);
    CHECK(db_start_background_compaction(db) == 0);
    while (!__atomic_load_n(&g_held, __ATOMIC_ACQUIRE)) usleep(1000);
    int64_t got = db_replace_rows(db, src);
    db_stop_background_compaction(db);
    db_maint_step_hook = NULL;
    CHECK(got == 300 && database_live_count(db) == 300);
    for (size_t i = 0; i < 300; i++) {
        snprintf(id, sizeof(id), "n%zu", i);
        CHECK(row_is(db, id, i + 5000, "new"));
    }
    db_close(db);
    db_close(src);
    return 0;
}

/** @brief Ids restored from a map that belongs to other row numbers point at the rows that carry them. */
static int test_stale_id_map(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL);
    char id[16];
    for (size_t i = 0; i < 6; i++) {
        snprintf(id, sizeof(id), "s%zu", i);
        CHECK(put(db, id, i, "t", GV_ID_INSERT) == 0);
    }
    for (size_t i = 0; i < 5; i++) {
        snprintf(id, sizeof(id), "s%zu", i);
        CHECK(point_id_set(db->id_map, id, i + 1) == 0);
    }
    CHECK(point_id_set(db->id_map, "s5", 60) == 0);
    db_recover_id_map(db);
    for (size_t i = 0; i < 6; i++) {
        snprintf(id, sizeof(id), "s%zu", i);
        CHECK(row_is(db, id, i, "t"));
    }
    db_close(db);
    return 0;
}

/** @brief Lookups by id stay valid while compaction replaces the id map. */
static int test_lookup_during_compaction(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL && put(db, "d:1", 0, "t", GV_ID_INSERT) == 0);
    Worker w = { db, 0, 0 };
    pthread_t t;
    CHECK(pthread_create(&t, NULL, compactor, &w) == 0);
    int bad = 0;
    for (int i = 0; i < 20000; i++) {
        size_t slot = 0;
        char id[16];
        float got[D];
        bad |= db_get_index_by_id(db, "d:1", &slot) != 0;
        (void)db_get_id_by_index_copy(db, slot, id, sizeof(id));
        bad |= db_get_by_id(db, "d:1", got, D, NULL, NULL) != 0;
        if (i % 100 == 0) bad |= db_delete_by_doc(db, "none") != 0;
    }
    __atomic_store_n(&w.failed, 1, __ATOMIC_RELAXED);
    pthread_join(t, NULL);
    db_close(db);
    CHECK(!bad);
    return 0;
}

/** @brief A reader never finds an id missing while writers replace its row, and one row is left. */
static int test_concurrent_upsert(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL && put(db, "shared", 0, "t", GV_ID_INSERT) == 0);
    pthread_t t[4];
    Worker w[4];
    for (int i = 0; i < 4; i++) {
        w[i] = (Worker){ db, i, 0 };
        CHECK(pthread_create(&t[i], NULL, hammer, &w[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    for (int i = 0; i < 4; i++) CHECK(!w[i].failed);
    float got[D];
    size_t live = 0;
    for (size_t i = 0; i < 601; i++) live += db_get_vector_copy(db, i, got, D, NULL) == 0;
    CHECK(live == 1);
    db_close(db);
    return 0;
}

#ifndef _WIN32
/** @brief Copy directory @p from over a fresh @p to. */
static int copy_dir(const char *from, const char *to) {
    char cmd[1200];
    (void)gv_test_rmrf(to);
    snprintf(cmd, sizeof(cmd), "cp -R '%s' '%s'", from, to);
    return system(cmd);
}

#define LOG_BYTES (8u << 20)

/** @brief Read a log, zero-padded to LOG_BYTES; @p len is where its preallocated zeros begin. */
static char *read_log(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    char *buf = (char *)calloc(1, LOG_BYTES);
    size_t n = buf != NULL ? fread(buf, 1, LOG_BYTES, f) : 0;
    fclose(f);
    while (n > 0 && buf[n - 1] == 0) n--;
    *len = n;
    return buf;
}

/** @brief Cut the log anywhere inside an upsert batch: each id keeps exactly one row, the old one or a new one. */
static int test_upsert_cut(GV_IndexType type, size_t stride) {
    static const char *names[4] = { "a", "b", "a", "c" };
    char dir[256], live[300], base[300], path[320], wal[340];
    CHECK(gv_test_mkdtemp(dir, sizeof(dir), "gv_ids_cut") == 0);
    snprintf(live, sizeof(live), "%s/live", dir);
    snprintf(base, sizeof(base), "%s/base", dir);
    snprintf(path, sizeof(path), "%s/db", live);
    snprintf(wal, sizeof(wal), "%s.wal", path);
    CHECK(gv_test_mkdir(live) == 0);
    GV_Database *db = db_open(path, D, type);
    CHECK(db != NULL);
    if (type == GV_INDEX_TYPE_IVFDISK) {
        static float t[1024 * D];
        for (size_t i = 0; i < 1024; i++) fill(t + i * D, i);
        CHECK(db_ivfdisk_train(db, t, 1024, D) == 0);
    }
    CHECK(put(db, "a", 1, "t", GV_ID_INSERT) == 0 && put(db, "b", 2, "t", GV_ID_INSERT) == 0 && db_save(db, NULL) == 0);
    CHECK(put(db, "c", 3, "t", GV_ID_INSERT) == 0);
    db_close(db);
    CHECK(copy_dir(live, base) == 0);
    size_t before_len = 0, after_len = 0;
    char *before = read_log(wal, &before_len);

    float v[4][D];
    GV_BatchItem it[4];
    const char *k = "tag", *tag = "t";
    int st[4];
    for (size_t i = 0; i < 4; i++) {
        fill(v[i], 11 + i);
        it[i] = (GV_BatchItem){ v[i], D, &k, &tag, 1 };
    }
    db = db_open(path, D, type);
    CHECK(db != NULL && db_add_vectors_by_id(db, it, names, GV_ID_UPSERT, 4, NULL, st) == 4);
    db_close(db);
    char *after = read_log(wal, &after_len);
    CHECK(before != NULL && after != NULL && after_len > before_len);
    CHECK(copy_dir(live, base) == 0);

    size_t replaced = 0;
    for (size_t cut = before_len;; cut += stride) {
        if (cut > after_len) cut = after_len;
        CHECK(copy_dir(base, live) == 0);
        FILE *f = fopen(wal, "wb");
        CHECK(f != NULL && fwrite(before, 1, before_len, f) == before_len &&
              fwrite(after + before_len, 1, cut - before_len, f) == cut - before_len &&
              fwrite(before + before_len, 1, 4096, f) == 4096 && fclose(f) == 0);
        for (int pass = 0; pass < 2; pass++) {
            db = db_open(path, D, type);
            CHECK(db != NULL);
            float got[D];
            size_t rows = 0;
            for (size_t i = 0; i < 16; i++) rows += db_get_vector_copy(db, i, got, D, NULL) == 0;
            int a = row_is(db, "a", 1, "t") ? 0 : row_is(db, "a", 11, "t") ? 1 : row_is(db, "a", 13, "t") ? 2 : -1;
            int b = row_is(db, "b", 2, "t") ? 0 : row_is(db, "b", 12, "t") ? 1 : -1;
            int c = row_is(db, "c", 3, "t") ? 0 : row_is(db, "c", 14, "t") ? 1 : -1;
            db_close(db);
            if (rows != 3 || a < 0 || b < 0 || c < 0) {
                printf("  type %d, log cut at %zu of %zu..%zu: %zu rows, a %d b %d c %d\n",
                       (int)type, cut, before_len, after_len, rows, a, b, c);
                return -1;
            }
            replaced = (size_t)(a + b + c);
        }
        if (cut == after_len) break;
    }
    CHECK(replaced == 4);
    free(before);
    free(after);
    gv_test_rmrf(dir);
    return 0;
}
#endif

int main(void) {
    static const GV_IndexType types[] = {
        GV_INDEX_TYPE_FLAT, GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_KDTREE, GV_INDEX_TYPE_LSH, GV_INDEX_TYPE_IVFFLAT,
        GV_INDEX_TYPE_IVFSQ8, GV_INDEX_TYPE_IVFPQ, GV_INDEX_TYPE_PQ, GV_INDEX_TYPE_IVFTURBOQUANT,
        GV_INDEX_TYPE_IVFDISK, GV_INDEX_TYPE_DISKANN, GV_INDEX_TYPE_RABITQ
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        if (test_modes(types[i]) != 0) {
            printf("  index type %d\n", (int)types[i]);
            bad = 1;
        }
    }
    bad |= test_batch() != 0;
#ifndef _WIN32
    bad |= test_upsert_cut(GV_INDEX_TYPE_FLAT, 1) != 0;
    bad |= test_upsert_cut(GV_INDEX_TYPE_HNSW, 5) != 0;
    bad |= test_upsert_cut(GV_INDEX_TYPE_IVFDISK, 5) != 0;
#endif
    bad |= test_update_row() != 0;
    bad |= test_lookup_during_compaction() != 0;
    bad |= test_replace_rows() != 0;
    bad |= test_replace_during_compaction() != 0;
    bad |= test_stale_id_map() != 0;
    bad |= test_concurrent_upsert() != 0;
    printf(bad ? "FAILED\n" : "all id tests passed\n");
    return bad;
}
