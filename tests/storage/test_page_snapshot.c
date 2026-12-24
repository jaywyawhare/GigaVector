#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/crc32.h"
#include "core/utils.h"
#include "multimodal/bm25.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "storage/db_index_ops.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/page_file.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                               \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);     \
            return -1;                                                  \
        }                                                               \
    } while (0)

#define DIM 64
#define N 4500
#define NQ 20
#define K 10

typedef struct {
    const char *name, *eager, *mmap;
} Mode;

static const Mode MODES[] = {{"eager", "32", "1"}, {"lazy", "0", "1"}, {"heap", "32", "0"}};
#define NMODES (sizeof(MODES) / sizeof(MODES[0]))

static void set_mode(const Mode *m) {
    gv_test_setenv("GV_SNAPSHOT_EAGER_MB", m->eager);
    gv_test_setenv("GV_SNAPSHOT_MMAP", m->mmap);
}

static __thread uint32_t rng = 12345;
static uint32_t rnd(void) {
    return gv_xorshift32(&rng);
}

static void vec_of(float *v, unsigned seed) {
    uint32_t keep = rng;
    rng = seed * 2654435761u + 1;
    for (int j = 0; j < DIM; j++) v[j] = (float)(rnd() % 2000) / 1000.0f - 1.0f;
    rng = keep;
}

static int test_container(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_pf", ".bin");
    FILE *f = fopen(path, "wb");
    ASSERT(f, "create");
    GV_PfWriter w;
    ASSERT(gv_pfw_open(&w, f) == 0, "writer");
    gv_pfw_begin(&w, 7, 64);
    gv_pfw_str(&w, "hello");
    gv_pfw_begin(&w, 9, GV_PF_MAP_ALIGN);
    for (uint32_t i = 0; i < 50000; i++) gv_pfw_u32(&w, i == 40000 ? UINT32_MAX : i);
    gv_pfw_begin(&w, 11, 64);
    ASSERT(gv_pfw_finish(&w) == 0, "finish");
    fclose(f);
    size_t n;
    unsigned char *good = gv_test_read_file(path, &n);

    for (size_t m = 0; m < NMODES; m++) {
        set_mode(&MODES[m]);
        f = fopen(path, "rb");
        GV_PageFile *pf = gv_pf_open(f, path);
        ASSERT(pf, "open");
        const void *p;
        ASSERT(gv_pf_load(pf, 7, 9, &p) == 0 && memcmp((const char *)p + 4, "hello", 5) == 0, "section 7");
        ASSERT(gv_pf_load(pf, 7, 8, &p) != 0, "wrong length");
        ASSERT(gv_pf_load(pf, 11, 0, &p) == 0, "empty section");
        ASSERT(gv_pf_load(pf, 99, 0, &p) != 0, "absent section");
        ASSERT(gv_pf_limit_i32(pf, 9, 50000) == 0, "values in range");
        GV_PfRegion rg;
        ASSERT(gv_pf_region(pf, 9, 250000, &rg) == 0 && rg.len >= 250000, "region");
        ASSERT(gv_pf_verify_section(pf, 9) == 0, "section 9 verifies");
        uint32_t *u = rg.addr;
        ASSERT(u[0] == 0 && u[49999] == 49999, "region bytes");
        u[0] = 77;
        u[62000] = 5;
        gv_pf_schedule(pf, 9, &rg, 1);
        gv_pf_opened(pf, 1);
        fclose(f);
        ASSERT(gv_pf_verify_all(pf) == 0, "verify all");
        ASSERT(u[0] == 77 && u[1] == 1 && u[62000] == 5, "private writes survive verification");
        gv_pf_region_free(pf, &rg);
        gv_pf_unref(pf);

        f = fopen(path, "rb");
        pf = gv_pf_open(f, path);
        int rc = gv_pf_limit_i32(pf, 9, 49999);
        if (rc == 0) rc = gv_pf_region(pf, 9, 200000, &rg) != 0 || gv_pf_verify_section(pf, 9) != 0;
        ASSERT(rc != 0 && gv_pf_damaged(pf), "value out of range is damage");
        gv_pf_region_free(pf, &rg);
        gv_pf_unref(pf);
        fclose(f);
    }

    unsigned char *bad = malloc(n);
    for (size_t at = 0; GV_TEST_MAPS_FILES && at < n; at += 1500) {
        memcpy(bad, good, n);
        bad[at] ^= 0x10;
        ASSERT(gv_test_write_file(path, bad, n) == 0, "write damaged copy");
        for (size_t m = 0; m < 2; m++) {
            set_mode(&MODES[m]);
            f = fopen(path, "rb");
            GV_PageFile *pf = gv_pf_open(f, path);
            if (pf) {
                ASSERT(m == 1, "eager open refuses damage");
                gv_pf_opened(pf, 0);
                ASSERT(gv_pf_verify_all(pf) != 0 && gv_pf_damaged(pf), "lazy open finds damage");
                ASSERT(gv_pf_touch(pf, 0, 1) != 0, "damage is permanent");
            }
            gv_pf_unref(pf);
            fclose(f);
        }
    }
    for (size_t cut = 1; cut < n; cut = cut * 3 + 1) {
        ASSERT(gv_test_write_file(path, good, n - cut) == 0, "truncate");
        f = fopen(path, "rb");
        ASSERT(gv_pf_open(f, path) == NULL, "truncated file refused");
        fclose(f);
    }
    free(bad);
    free(good);
    remove(path);
    return 0;
}

static void meta_of(int i, char tag[16], char num[16], char id[24]) {
    snprintf(tag, 16, "t%d", i % 37);
    snprintf(num, 16, "%d", i);
    snprintf(id, 24, "doc-%d", i);
}

static int add_row(GV_Database *db, int i) {
    float v[DIM];
    char tag[16], num[16], id[24];
    vec_of(v, (unsigned)i);
    meta_of(i, tag, num, id);
    const char *keys[] = {"tag", "num"}, *vals[] = {tag, num};
    return db_add_vector_with_id_meta(db, id, v, DIM, keys, vals, i % 11 == 0 ? 0 : 2);
}

static GV_Database *build_db(const char *path) {
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    if (!db) return NULL;
    db_wal_batch_begin();
    for (int i = 0; i < N; i++)
        if (add_row(db, i) != 0) return NULL;
    for (int i = 0; i < N; i += 97)
        if (db_delete_vector_by_index(db, (size_t)i) != 0) return NULL;
    if (db_wal_batch_end() != 0 || db_wait_indexed(db) != 0) return NULL;
    return db;
}

typedef struct {
    size_t id[NQ][K];
    float d[NQ][K];
    int n[NQ];
    size_t fid[NQ][K];
    int fn[NQ];
} Answers;

/** Run the query set; returns the number of calls that failed. */
static int ask(GV_Database *db, Answers *a) {
    int failed = 0;
    memset(a, 0, sizeof(*a));
    for (int q = 0; q < NQ; q++) {
        float v[DIM];
        GV_SearchResult r[K];
        char tag[16];
        vec_of(v, 900000u + (unsigned)q);
        a->n[q] = db_search_ids(db, v, K, r, GV_DISTANCE_EUCLIDEAN);
        failed += a->n[q] < 0;
        for (int i = 0; i < a->n[q]; i++) {
            a->id[q][i] = r[i].id;
            a->d[q][i] = r[i].distance;
        }
        snprintf(tag, sizeof(tag), "t%d", q % 37);
        a->fn[q] = db_search_filtered(db, v, K, r, GV_DISTANCE_EUCLIDEAN, "tag", tag);
        failed += a->fn[q] < 0;
        for (int i = 0; i < a->fn[q]; i++) {
            a->fid[q][i] = r[i].id;
            vector_destroy((GV_Vector *)r[i].vector);
        }
    }
    return failed;
}

static int check_rows(GV_Database *db, int upto) {
    for (int i = 0; i < upto; i += 7) {
        float want[DIM], got[DIM];
        char tag[16], num[16], id[24];
        size_t at = SIZE_MAX;
        GV_Metadata *m = NULL;
        vec_of(want, (unsigned)i);
        meta_of(i, tag, num, id);
        int rc = db_get_vector_copy(db, (size_t)i, got, DIM, &m);
        if (i % 97 == 0 && i < N) {
            ASSERT(rc == -2, "deleted row stays deleted");
            continue;
        }
        ASSERT(rc == 0 && memcmp(want, got, sizeof(got)) == 0, "vector survives");
        size_t pairs = 0;
        for (const GV_Metadata *e = m; e; e = e->next) pairs++;
        ASSERT(pairs == (i % 11 == 0 ? 1u : 3u), "metadata presence");
        metadata_free(m);
        const char *nv = db_get_metadata_value(db, (size_t)i, "num");
        ASSERT(i % 11 == 0 ? nv == NULL : nv && strcmp(nv, num) == 0, "metadata value");
        ASSERT(db_get_index_by_id(db, id, &at) == 0 && at == (size_t)i, "id lookup");
        const char *back = db_get_id_by_index(db, (size_t)i);
        ASSERT(back && strcmp(back, id) == 0, "reverse id lookup");
    }
    return 0;
}

static int test_db_roundtrip(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_v9", ".gvdb");
    for (size_t m = 0; m < NMODES; m++) {
        set_mode(&MODES[m]);
        gv_test_remove_db(path);
        Answers want, got;
        GV_Database *db = build_db(path);
        ASSERT(db && ask(db, &want) == 0, "build");
        ASSERT(want.fn[0] == K && want.n[0] == K, "enough answers");
        ASSERT(db_save(db, NULL) == 0, "save");
        db_close(db);

        for (int round = 0; round < 2; round++) {
            db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
            ASSERT(db && db->snapshot, "v9 opens as a page file");
            ASSERT(ask(db, &got) == 0 && memcmp(&want, &got, sizeof(got)) == 0, "same answers");
            ASSERT(check_rows(db, N) == 0, "rows");
            ASSERT(db_verify_snapshot(db) == 0, "verifies");
            if (round == 0) ASSERT(db_save(db, NULL) == 0, "save again while still mapped");
            db_close(db);
        }

        db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
        ASSERT(db, "reopen for changes");
        for (int i = N; i < 2 * N; i++) ASSERT(add_row(db, i) == 0, "insert beyond the mapped slack");
        float v[DIM];
        vec_of(v, 777777);
        ASSERT(db_update_vector(db, 5, v, DIM) == 0, "update mapped row");
        const char *keys[] = {"tag"}, *vals[] = {"special"};
        ASSERT(db_update_vector_metadata(db, 8, keys, vals, 1) == 0, "update mapped metadata");
        ASSERT(db_delete_by_id(db, "doc-9") == 0, "delete mapped id");
        db_close(db);

        for (int round = 0; round < 3; round++) {
            db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
            ASSERT(db && db->soa_storage->count == 2 * N, "log replays over the mapped rows");
            GV_SearchResult r[K];
            size_t at;
            float r_row[DIM];
            ASSERT(db_search_ids(db, v, 1, r, GV_DISTANCE_EUCLIDEAN) == 1 && r[0].id == 5, "updated vector is found");
            vec_of(v, 8);
            ASSERT(db_search_filtered(db, v, K, r, GV_DISTANCE_EUCLIDEAN, "tag", "special") == 1 && r[0].id == 8, "new tag");
            vector_destroy((GV_Vector *)r[0].vector);
            const char *num = db_get_metadata_value(db, 8, "num");
            ASSERT(num && strcmp(num, "8") == 0, "merged metadata keeps the old key");
            ASSERT(db_get_index_by_id(db, "doc-9", &at) != 0 || db_get_vector_copy(db, at, r_row, DIM, NULL) == -2,
                   "deleted id has no row");
            ASSERT(db_get_index_by_id(db, "doc-10", &at) == 0 && at == 10, "other id stays");
            ASSERT(db_get_index_by_id(db, "doc-8999", &at) == 0 && at == 8999, "new id");
            vec_of(v, 777777);
            if (round == 0) ASSERT(db_save(db, NULL) == 0, "save changed db");
            if (round == 1) {
                db->deleted_ratio_threshold = 0.0;
                ASSERT(db_compact(db) == 0 && db->snapshot == NULL, "compact drops the mapping");
                ASSERT(db_get_index_by_id(db, "doc-8999", &at) == 0, "id after compaction");
                db_close(db);
                break;
            }
            db_close(db);
        }
    }
    gv_test_remove_db(path);
    return 0;
}

/**
 * @brief Running out of memory over a mapped snapshot fails the call; it neither loses metadata nor counts as damage.
 * The background check stays off: it allocates too and could take the failure meant for the call.
 */
static int test_db_out_of_memory(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_v9o", ".gvdb");
    set_mode(&MODES[1]);
    gv_test_remove_db(path);
    GV_Database *db = build_db(path);
    ASSERT(db && db_save(db, NULL) == 0, "build");
    db_close(db);
    gv_test_setenv("GV_SNAPSHOT_BACKGROUND", "0");
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && db->snapshot, "mapped");
    gv_test_setenv("GV_SNAPSHOT_BACKGROUND", "1");
    const char *keys[] = {"tag"}, *vals[] = {"t8"};
    for (long n = 0; n < 6; n++) {
        gv_alloc_set_fail_after(n);
        int rc = db_update_vector_metadata(db, 8, keys, vals, 1);
        gv_alloc_reset_fail();
        ASSERT(!gv_pf_damaged(db->snapshot), "an update without memory is no damage");
        const char *num = db_get_metadata_value(db, 8, "num");
        ASSERT(rc != 0 || (num && strcmp(num, "8") == 0), "an update keeps the other keys");
    }
    int failed = 0;
    for (long n = 5; n < 400; n += 13) {
        gv_alloc_set_fail_after(n);
        failed += db_compact_now(db) != 0;
        gv_alloc_reset_fail();
        ASSERT(!gv_pf_damaged(db->snapshot), "a compaction without memory is no damage");
        if (db->snapshot == NULL) break;
    }
    ASSERT(failed > 0, "some allocation failed the compaction");
    if (db->snapshot != NULL) ASSERT(check_rows(db, N) == 0, "every row keeps its metadata");
    db_close(db);
    gv_test_remove_db(path);
    return 0;
}

static int test_db_mmap_and_memory(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_v9m", ".gvdb");
    set_mode(&MODES[1]);
    gv_test_remove_db(path);
    Answers want, got;
    GV_Database *db = build_db(path);
    ASSERT(db && ask(db, &want) == 0 && db_save(db, NULL) == 0, "build");
    db_close(db);
    db = db_open_mmap(path, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && ask(db, &got) == 0 && memcmp(&want, &got, sizeof(got)) == 0, "db_open_mmap");
    db_close(db);
    size_t n;
    unsigned char *b = gv_test_read_file(path, &n);
    db = db_open_from_memory(b, n, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && ask(db, &got) == 0 && memcmp(&want, &got, sizeof(got)) == 0, "db_open_from_memory");
    db_close(db);
    b[n / 2] ^= 1;
    db = db_open_from_memory(b, n, DIM, GV_INDEX_TYPE_HNSW);
    if (db) {
        ASSERT(ask(db, &got) == 0 && memcmp(&want, &got, sizeof(got)) == 0, "padding damage changes nothing");
        db_close(db);
    }
    free(b);
    gv_test_remove_db(path);
    return 0;
}

static int test_db_old_version(void) {
    char path[512], old[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_v9o", ".gvdb");
    gv_test_make_temp_path(old, sizeof(old), "gv_v8", ".gvdb");
    set_mode(&MODES[0]);
    gv_test_remove_db(path);
    gv_test_remove_db(old);
    Answers want, got;
    GV_Database *db = build_db(path);
    ASSERT(db && ask(db, &want) == 0, "build");
    FILE *f = fopen(old, "wb");
    ASSERT(f && db_write_header(f, DIM, db->count, 8, 0) == 0 && write_u32(f, GV_INDEX_TYPE_HNSW) == 0 &&
           gv_hnsw_save(db->hnsw_index, f, 8) == 0 && write_u64(f, 0) == 0, "write a v8 snapshot");
    fclose(f);
    db_close(db);
    size_t n;
    unsigned char *b = gv_test_read_file(old, &n);
    uint32_t crc = gv_crc32_finish(gv_crc32_update_bulk(gv_crc32_init(), b, n));
    b = realloc(b, n + 4);
    gv_put_u32(b + n, crc);
    ASSERT(gv_test_write_file(old, b, n + 4) == 0, "append crc");
    free(b);
    db = db_open(old, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && db->snapshot == NULL, "v8 opens");
    ASSERT(ask(db, &got) == 0 && memcmp(&want, &got, sizeof(got)) == 0, "v8 answers");
    ASSERT(db_save(db, NULL) == 0, "upgrade");
    db_close(db);
    db = db_open(old, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && db->snapshot && ask(db, &got) == 0 && memcmp(&want, &got, sizeof(got)) == 0, "upgraded answers");
    db_close(db);
    gv_test_remove_db(path);
    gv_test_remove_db(old);
    return 0;
}

/** Every answer from a db with a damaged page is either right or an error, and the damage is never saved. */
static int test_db_damage(void) {
    char path[512], copy[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_v9d", ".gvdb");
    gv_test_make_temp_path(copy, sizeof(copy), "gv_v9e", ".gvdb");
    set_mode(&MODES[1]);
    gv_test_remove_db(path);
    Answers want, got;
    GV_Database *db = build_db(path);
    ASSERT(db && ask(db, &want) == 0 && db_save(db, NULL) == 0, "build");
    db_close(db);
    size_t n;
    unsigned char *b = gv_test_read_file(path, &n);
    size_t opened = 0, errors = 0;
    gv_test_setenv("GV_SNAPSHOT_BACKGROUND", "0");
    for (size_t at = 100; at < n; at += 4096 * 9 + 13) {
        gv_test_remove_db(copy);
        b[at] ^= 0x41;
        ASSERT(gv_test_write_file(copy, b, n) == 0, "write damaged copy");
        b[at] ^= 0x41;
        db = db_open(copy, DIM, GV_INDEX_TYPE_HNSW);
        if (!db) continue;
        opened++;
        errors += (size_t)ask(db, &got);
        for (int q = 0; q < NQ; q++) {
            ASSERT(got.n[q] < 0 || (got.n[q] == want.n[q] && memcmp(got.id[q], want.id[q], sizeof(got.id[q])) == 0),
                   "no wrong answer");
            ASSERT(got.fn[q] < 0 || (got.fn[q] == want.fn[q] && memcmp(got.fid[q], want.fid[q], sizeof(got.fid[q])) == 0),
                   "no wrong filtered answer");
        }
        ASSERT(db_verify_snapshot(db) != 0, "verification reports the damage");
        ASSERT(ask(db, &got) == 2 * NQ, "every query fails once damage is known");
        float v[DIM];
        ASSERT(db_get_vector_copy(db, 1, v, DIM, NULL) != 0, "row reads fail");
        ASSERT(db_save(db, NULL) != 0, "a damaged snapshot is not saved over");
        db_close(db);
    }
    ASSERT(!GV_TEST_MAPS_FILES || opened > 10, "some copies opened lazily");
    gv_test_setenv("GV_SNAPSHOT_BACKGROUND", "1");
    printf("    %zu damaged copies opened, %zu early errors\n", opened, errors);
    set_mode(&MODES[0]);
    b[n / 3] ^= 1;
    ASSERT(gv_test_write_file(copy, b, n) == 0, "damaged copy");
    ASSERT(db_open(copy, DIM, GV_INDEX_TYPE_HNSW) == NULL, "small snapshots are verified at open");
    free(b);
    gv_test_remove_db(path);
    gv_test_remove_db(copy);
    return 0;
}

typedef struct {
    GV_Database *db;
    const Answers *want;
    int failed;
} Reader;

static void *reader_main(void *arg) {
    Reader *r = arg;
    Answers got;
    for (int i = 0; i < 3; i++) {
        if (ask(r->db, &got) != 0) r->failed = 1;
        for (int q = 0; q < NQ; q++)
            if (got.fn[q] != K) r->failed = 1;
    }
    for (int i = 1; i < N; i += 5) {
        char num[16];
        float v[DIM];
        GV_Metadata *m = NULL;
        snprintf(num, sizeof(num), "%d", i);
        int rc = db_get_vector_copy(r->db, (size_t)i, v, DIM, &m);
        if (rc != (i % 97 == 0 ? -2 : 0)) r->failed = 1;
        if (rc == 0 && (!m || (m->next != NULL) != (i % 11 != 0))) r->failed = 1;
        metadata_free(m);
    }
    return NULL;
}

static int test_db_concurrent(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_v9c", ".gvdb");
    set_mode(&MODES[1]);
    gv_test_remove_db(path);
    Answers want;
    GV_Database *db = build_db(path);
    ASSERT(db && ask(db, &want) == 0 && db_save(db, NULL) == 0, "build");
    db_close(db);
    for (int round = 0; round < 2; round++) {
        db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
        ASSERT(db, "open");
        pthread_t th[4];
        Reader r[4];
        for (int t = 0; t < 4; t++) {
            r[t] = (Reader){db, &want, 0};
            ASSERT(pthread_create(&th[t], NULL, reader_main, &r[t]) == 0, "thread");
        }
        int bad = 0;
        for (int i = 0; i < 200; i++) bad |= add_row(db, 100000 + round * 1000 + i) != 0;
        if (round == 1) bad |= db_save(db, NULL) != 0;
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            bad |= r[t].failed;
        }
        ASSERT(!bad, "readers and a writer share a lazy snapshot");
        db_close(db);
    }
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && db->soa_storage->count == N + 400, "all inserts survive");
    db_close(db);
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db, "close right after open");
    db_close(db);
    gv_test_remove_db(path);
    return 0;
}

#define DOCS 3000

static void text_of(int i, char *out, size_t cap) {
    size_t at = 0;
    uint32_t keep = rng;
    rng = (uint32_t)i * 7919u + 3;
    for (int w = 0; w < 12; w++) at += (size_t)snprintf(out + at, cap - at, "w%u ", rnd() % (w < 6 ? 40 : 3000));
    rng = keep;
}

static int bm25_ask(GV_BM25Index *ix, GV_BM25Result out[NQ][K], int n[NQ]) {
    int failed = 0;
    memset(out, 0, sizeof(GV_BM25Result) * NQ * K);
    for (int q = 0; q < NQ; q++) {
        char text[64];
        snprintf(text, sizeof(text), "w%d w%d w%d", q, q * 37 + 41, q * 91 + 100);
        n[q] = bm25_search(ix, text, K, out[q]);
        failed += n[q] < 0;
    }
    return failed;
}

/** Apply the same edits to both indexes. */
static int bm25_edit(GV_BM25Index *ix) {
    char t[256];
    for (int i = 0; i < DOCS; i += 13) ASSERT(bm25_remove_document(ix, (size_t)i * 3) == 0, "remove");
    ASSERT(bm25_remove_document(ix, 0) != 0, "remove twice");
    for (int i = 1; i < DOCS; i += 17) {
        text_of(i + 50000, t, sizeof(t));
        ASSERT(bm25_update_document(ix, (size_t)i * 3, t) == 0, "replace");
    }
    for (int i = 0; i < 500; i++) {
        text_of(i + 90000, t, sizeof(t));
        ASSERT(bm25_add_document(ix, (size_t)i * 3 + 1, t) == 0, "add between old ids");
    }
    return 0;
}

static int bm25_same(GV_BM25Index *a, GV_BM25Index *b) {
    GV_BM25Result ra[NQ][K], rb[NQ][K];
    int na[NQ], nb[NQ];
    GV_BM25Stats sa, sb;
    ASSERT(bm25_ask(a, ra, na) == 0 && bm25_ask(b, rb, nb) == 0, "search");
    ASSERT(memcmp(na, nb, sizeof(na)) == 0 && memcmp(ra, rb, sizeof(ra)) == 0, "same ranking and scores");
    ASSERT(bm25_get_stats(a, &sa) == 0 && bm25_get_stats(b, &sb) == 0, "stats");
    ASSERT(sa.total_documents == sb.total_documents && sa.total_terms == sb.total_terms &&
           sa.total_postings == sb.total_postings && sa.avg_document_length == sb.avg_document_length, "same stats");
    for (int i = 0; i < 3 * DOCS; i += 11) {
        double x = -1, y = -1;
        ASSERT(bm25_has_document(a, (size_t)i) == bm25_has_document(b, (size_t)i), "same documents");
        ASSERT(bm25_score_document(a, (size_t)i, "w1 w2 w50", &x) == 0 &&
               bm25_score_document(b, (size_t)i, "w1 w2 w50", &y) == 0 && x == y, "same document score");
    }
    ASSERT(bm25_get_doc_freq(a, "w3") == bm25_get_doc_freq(b, "w3"), "same document frequency");
    return 0;
}

static int test_bm25_roundtrip(void) {
    char path[512], t[256];
    gv_test_make_temp_path(path, sizeof(path), "gv_bm3", ".bm25");
    for (size_t m = 0; m < NMODES; m++) {
        set_mode(&MODES[m]);
        GV_BM25Index *ref = bm25_create(NULL);
        for (int i = 0; i < DOCS; i++) {
            text_of(i, t, sizeof(t));
            ASSERT(bm25_add_document(ref, (size_t)i * 3, t) == 0, "add");
        }
        ASSERT(bm25_save(ref, path) == 0, "save");
        GV_BM25Index *ix = bm25_load(path);
        ASSERT(ix && bm25_same(ref, ix) == 0, "loaded index matches");
        ASSERT(bm25_edit(ref) == 0 && bm25_edit(ix) == 0 && bm25_same(ref, ix) == 0, "edits match");
        ASSERT(bm25_save(ix, path) == 0, "save over the mapped file");
        bm25_destroy(ix);
        ix = bm25_load(path);
        ASSERT(ix && bm25_same(ref, ix) == 0, "edited index reloads");
        for (int i = 0; i <= 3 * DOCS; i++) {
            (void)bm25_remove_document(ix, (size_t)i);
        }
        GV_BM25Stats st;
        ASSERT(bm25_get_stats(ix, &st) == 0 && st.total_documents == 0 && st.total_terms == 0 && st.total_postings == 0,
               "everything can be removed");
        ASSERT(bm25_add_document(ix, 4, "w1 again") == 0 && bm25_get_doc_freq(ix, "w1") == 1, "dropped term comes back");
        ASSERT(bm25_save(ix, path) == 0, "save tiny");
        bm25_destroy(ix);
        ix = bm25_load(path);
        ASSERT(ix && bm25_has_document(ix, 4) && bm25_get_doc_freq(ix, "again") == 1, "tiny reload");
        bm25_destroy(ix);
        bm25_destroy(ref);
    }
    remove(path);
    return 0;
}

static int test_bm25_damage(void) {
    char path[512], t[256];
    gv_test_make_temp_path(path, sizeof(path), "gv_bmd", ".bm25");
    set_mode(&MODES[1]);
    GV_BM25Index *ref = bm25_create(NULL);
    for (int i = 0; i < DOCS; i++) {
        text_of(i, t, sizeof(t));
        ASSERT(bm25_add_document(ref, (size_t)i, t) == 0, "add");
    }
    GV_BM25Result want[NQ][K], got[NQ][K];
    int nw[NQ], ng[NQ];
    ASSERT(bm25_ask(ref, want, nw) == 0 && bm25_save(ref, path) == 0, "save");
    bm25_destroy(ref);
    size_t n, opened = 0;
    unsigned char *b = gv_test_read_file(path, &n);
    for (size_t at = 200; at < n; at += 4096 * 3 + 5) {
        b[at] ^= 2;
        ASSERT(gv_test_write_file(path, b, n) == 0, "damaged copy");
        b[at] ^= 2;
        GV_BM25Index *ix = bm25_load(path);
        if (!ix) continue;
        opened++;
        (void)bm25_ask(ix, got, ng);
        for (int q = 0; q < NQ; q++)
            ASSERT(ng[q] < 0 || (ng[q] == nw[q] && memcmp(got[q], want[q], sizeof(want[q])) == 0), "no wrong ranking");
        ASSERT(bm25_save(ix, path) != 0, "damaged index is not saved");
        ASSERT(bm25_ask(ix, got, ng) == NQ, "queries fail once damage is known");
        ASSERT(bm25_add_document(ix, 99999, "w1 w2") != 0 || bm25_ask(ix, got, ng) == NQ, "no recovery");
        bm25_destroy(ix);
    }
    ASSERT(!GV_TEST_MAPS_FILES || opened > 5, "some copies opened lazily");
    free(b);
    remove(path);
    return 0;
}

static void *bm25_reader(void *arg) {
    GV_BM25Index *ix = arg;
    GV_BM25Result r[NQ][K];
    int n[NQ];
    long bad = 0;
    for (int i = 0; i < 5; i++) bad += bm25_ask(ix, r, n);
    return (void *)(intptr_t)bad;
}

static int test_bm25_concurrent(void) {
    char path[512], t[256];
    gv_test_make_temp_path(path, sizeof(path), "gv_bmc", ".bm25");
    set_mode(&MODES[1]);
    GV_BM25Index *ix = bm25_create(NULL);
    for (int i = 0; i < DOCS; i++) {
        text_of(i, t, sizeof(t));
        ASSERT(bm25_add_document(ix, (size_t)i, t) == 0, "add");
    }
    ASSERT(bm25_save(ix, path) == 0, "save");
    bm25_destroy(ix);
    ix = bm25_load(path);
    ASSERT(ix, "load");
    pthread_t th[4];
    for (int i = 0; i < 4; i++) ASSERT(pthread_create(&th[i], NULL, bm25_reader, ix) == 0, "thread");
    int bad = 0;
    for (int i = 0; i < 300; i++) {
        text_of(i + 7000, t, sizeof(t));
        bad |= bm25_update_document(ix, (size_t)i * 2, t) != 0;
    }
    for (int i = 0; i < 4; i++) {
        void *r = NULL;
        pthread_join(th[i], &r);
        bad |= r != NULL;
    }
    ASSERT(!bad, "readers and a writer share a lazy index");
    bm25_destroy(ix);
    remove(path);
    return 0;
}

/** With an argument, run only the tests whose name contains it. */
int main(int argc, char **argv) {
    struct {
        const char *name;
        int (*fn)(void);
    } tests[] = {
        {"container", test_container},
        {"db_roundtrip", test_db_roundtrip},
        {"db_out_of_memory", test_db_out_of_memory},
        {"db_mmap_and_memory", test_db_mmap_and_memory},
        {"db_old_version", test_db_old_version},
        {"db_damage", test_db_damage},
        {"db_concurrent", test_db_concurrent},
        {"bm25_roundtrip", test_bm25_roundtrip},
        {"bm25_damage", test_bm25_damage},
        {"bm25_concurrent", test_bm25_concurrent},
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        if (argc > 1 && strstr(tests[i].name, argv[1]) == NULL) continue;
        printf("  %s ... ", tests[i].name);
        fflush(stdout);
        if (tests[i].fn() == 0) printf("OK\n");
        else {
            printf("FAILED\n");
            failures++;
        }
    }
    return failures ? 1 : 0;
}
