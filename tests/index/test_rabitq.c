/**
 * test_rabitq.c - direct tests for the RaBitQ index (src/index/rabitq.c):
 * create/destroy, insert/search round-trip, self-query recall on a small
 * synthetic set, delete, update, and DB-level integration.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "gigavector.h"
#include "index/rabitq.h"
#include "storage/soa_storage.h"
#include "../test_tmp.h"

#define ASSERT(cond) do { if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); return -1; } } while (0)

static float rf(unsigned int *s) {
    *s = *s * 1664525u + 1013904223u;
    return (float)(*s >> 8) / (float)(1u << 24);
}

static int test_rabitq_create_destroy(void) {
    const size_t dim = 16;
    GV_RaBitQConfig cfg = { .seed = 42, .rerank_factor = 0 };
    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);

    void *index = rabitq_create(dim, &cfg, storage);
    ASSERT(index != NULL);
    ASSERT(rabitq_count(index) == 0);

    rabitq_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_rabitq_insert_search_roundtrip(void) {
    const size_t dim = 16;
    const int n = 64;
    GV_RaBitQConfig cfg = { .seed = 42, .rerank_factor = 0 };
    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);
    void *index = rabitq_create(dim, &cfg, storage);
    ASSERT(index != NULL);

    unsigned int s = 7u;
    float first[16];
    for (int i = 0; i < n; i++) {
        float data[16];
        for (size_t j = 0; j < dim; j++) data[j] = rf(&s);
        if (i == 0) memcpy(first, data, sizeof(first));
        GV_Vector *vec = vector_create_from_data(dim, data);
        ASSERT(vec != NULL);
        ASSERT(rabitq_insert(index, vec) == 0);
    }
    ASSERT(rabitq_count(index) == (size_t)n);

    GV_Vector *query = vector_create_from_data(dim, first);
    ASSERT(query != NULL);
    GV_SearchResult results[10];
    memset(results, 0, sizeof(results));
    int count = rabitq_search(index, query, 10, results, GV_DISTANCE_COSINE, NULL, NULL);
    ASSERT(count > 0);

    int found = 0;
    for (int i = 0; i < count; i++) {
        if (results[i].id == 0) found = 1;
    }
    ASSERT(found);

    for (int i = 0; i < count; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(query);
    rabitq_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_rabitq_recall(void) {
    const size_t dim = 32;
    const int n = 200;
    GV_RaBitQConfig cfg = { .seed = 123, .rerank_factor = 8 };
    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);
    void *index = rabitq_create(dim, &cfg, storage);
    ASSERT(index != NULL);

    float (*vecs)[32] = malloc((size_t)n * sizeof(*vecs));
    ASSERT(vecs != NULL);

    unsigned int s = 99u;
    for (int i = 0; i < n; i++) {
        for (size_t j = 0; j < dim; j++) vecs[i][j] = rf(&s);
        GV_Vector *vec = vector_create_from_data(dim, vecs[i]);
        ASSERT(vec != NULL);
        ASSERT(rabitq_insert(index, vec) == 0);
    }

    int hits = 0, trials = 40;
    for (int t = 0; t < trials; t++) {
        int target = (t * 5) % n;
        GV_Vector *q = vector_create_from_data(dim, vecs[target]);
        ASSERT(q != NULL);
        GV_SearchResult results[10];
        memset(results, 0, sizeof(results));
        int count = rabitq_search(index, q, 10, results, GV_DISTANCE_COSINE, NULL, NULL);
        for (int i = 0; i < count; i++) {
            if (results[i].id == (size_t)target) { hits++; break; }
        }
        for (int i = 0; i < count; i++) vector_destroy((GV_Vector *)results[i].vector);
        vector_destroy(q);
    }

    ASSERT(hits >= (trials * 8) / 10);

    free(vecs);
    rabitq_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_rabitq_delete_update(void) {
    const size_t dim = 16;
    GV_RaBitQConfig cfg = { .seed = 42, .rerank_factor = 0 };
    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);
    void *index = rabitq_create(dim, &cfg, storage);
    ASSERT(index != NULL);

    unsigned int s = 3u;
    for (int i = 0; i < 8; i++) {
        float data[16];
        for (size_t j = 0; j < dim; j++) data[j] = rf(&s);
        GV_Vector *vec = vector_create_from_data(dim, data);
        ASSERT(vec != NULL);
        ASSERT(rabitq_insert(index, vec) == 0);
    }
    ASSERT(rabitq_count(index) == 8);

    ASSERT(rabitq_delete(index, 2) == 0);

    float nd[16];
    for (size_t j = 0; j < dim; j++) nd[j] = (float)j;
    ASSERT(rabitq_update(index, 0, nd, dim) == 0);

    rabitq_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_rabitq_db_integration(void) {
    const size_t dim = 16;
    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_RABITQ);
    if (db == NULL) return 0;

    unsigned int s = 55u;
    for (int i = 0; i < 32; i++) {
        float data[16];
        for (size_t j = 0; j < dim; j++) data[j] = rf(&s);
        ASSERT(db_add_vector(db, data, dim) == 0);
    }

    float query[16];
    for (size_t j = 0; j < dim; j++) query[j] = (float)j / 16.0f;
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = db_search(db, query, 5, results, GV_DISTANCE_COSINE);
    ASSERT(count > 0);

    gv_search_results_free(results, (size_t)count);
    db_close(db);
    return 0;
}

static int test_rabitq_load_rejects_bad_counts(void) {
    FILE *f = tmpfile();
    ASSERT(f != NULL);
    uint32_t magic = 0x52425451u;
    uint64_t hdr[6] = { 16, 42, 4, 10, 2, 1 };
    ASSERT(fwrite(&magic, sizeof(magic), 1, f) == 1);
    ASSERT(fwrite(hdr, sizeof(hdr), 1, f) == 1);
    rewind(f);
    void *idx = NULL;
    ASSERT(rabitq_load(&idx, f, 16, 7, NULL) == -1);
    ASSERT(idx == NULL);
    fclose(f);
    return 0;
}

static int test_rabitq_dot_range_negative_radius(void) {
    const size_t dim = 16;
    GV_RaBitQConfig cfg = { .seed = 42, .rerank_factor = 0 };
    void *index = rabitq_create(dim, &cfg, NULL);
    ASSERT(index != NULL);
    float data[16];
    for (size_t j = 0; j < dim; j++) data[j] = 1.0f;
    GV_Vector *vec = vector_create_from_data(dim, data);
    ASSERT(vec != NULL && rabitq_insert(index, vec) == 0);
    GV_Vector *q = vector_create_from_data(dim, data);
    GV_SearchResult res[1];
    memset(res, 0, sizeof(res));
    int n = rabitq_range_search(index, q, -8.0f, res, 1, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 1 && fabsf(res[0].distance + 16.0f) < 1e-4f);
    gv_search_results_free(res, (size_t)n);
    vector_destroy(q);
    rabitq_destroy(index);
    return 0;
}

/** Standard normal sample (Box-Muller over rf). */
static float gauss(unsigned int *s) {
    float u1 = rf(s), u2 = rf(s);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

#define CL_DIM 32
#define CL_N 4000
#define CL_CLUSTERS 20

/** 20 Gaussian clusters (sigma 1) around centres drawn from [-10, 10]^32. */
static float *make_clustered(unsigned int seed) {
    float *data = (float *)malloc((size_t)CL_N * CL_DIM * sizeof(float));
    float centres[CL_CLUSTERS][CL_DIM];
    if (!data) return NULL;
    unsigned int s = seed;
    for (int c = 0; c < CL_CLUSTERS; c++)
        for (int j = 0; j < CL_DIM; j++) centres[c][j] = rf(&s) * 20.0f - 10.0f;
    for (int i = 0; i < CL_N; i++)
        for (int j = 0; j < CL_DIM; j++) data[i * CL_DIM + j] = centres[i % CL_CLUSTERS][j] + gauss(&s);
    return data;
}

/** recall@k of rabitq_search against brute force over data, for nq queries near data rows. */
static double clustered_recall(void *index, const float *data, size_t n, int nq, size_t k) {
    unsigned int s = 4242u;
    size_t hits = 0;
    for (int q = 0; q < nq; q++) {
        float qv[CL_DIM];
        size_t base = ((size_t)q * 97u) % n;
        for (int j = 0; j < CL_DIM; j++) qv[j] = data[base * CL_DIM + j] + 0.5f * gauss(&s);
        float best[16];
        gv_test_nearest_l2(data, n, CL_DIM, qv, k, best, NULL);
        GV_Vector *query = vector_create_from_data(CL_DIM, qv);
        GV_SearchResult res[16];
        memset(res, 0, sizeof(res));
        int got = rabitq_search(index, query, k, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        for (int r = 0; r < got; r++) {
            if (res[r].distance * res[r].distance <= best[k - 1] * 1.0001f) hits++;
        }
        gv_search_results_free(res, got > 0 ? (size_t)got : 0);
        vector_destroy(query);
    }
    return (double)hits / ((double)nq * (double)k);
}

static void *build_clustered(const float *data, size_t n, GV_SoAStorage *storage) {
    void *index = rabitq_create(CL_DIM, NULL, storage);
    if (!index) return NULL;
    for (size_t i = 0; i < n; i++) {
        GV_Vector *v = vector_create_from_data(CL_DIM, &data[i * CL_DIM]);
        if (!v || rabitq_insert(index, v) != 0) { vector_destroy(v); rabitq_destroy(index); return NULL; }
    }
    return index;
}

/** IVF-RaBitQ at default settings must reach recall@10 >= 0.9 on clustered data. */
static int test_rabitq_clustered_recall(void) {
    float *data = make_clustered(17u);
    ASSERT(data != NULL);
    void *index = build_clustered(data, CL_N, NULL);
    ASSERT(index != NULL);
    double recall = clustered_recall(index, data, CL_N, 50, 10);
    fprintf(stderr, "  rabitq clustered recall@10 = %.3f\n", recall);
    ASSERT(recall >= 0.9);
    rabitq_destroy(index);
    free(data);
    return 0;
}

/** Current format: save then load (self-owned and into a caller storage) gives identical results. */
static int test_rabitq_save_load(void) {
    const size_t n = 2000;
    float *data = make_clustered(29u);
    ASSERT(data != NULL);
    void *index = build_clustered(data, n, NULL);
    ASSERT(index != NULL);
    ASSERT(rabitq_delete(index, 5) == 0);

    FILE *f = tmpfile();
    ASSERT(f != NULL);
    ASSERT(rabitq_save(index, f, 7) == 0);

    for (int pass = 0; pass < 2; pass++) {
        rewind(f);
        GV_SoAStorage *ext = pass ? soa_storage_create(CL_DIM, 0) : NULL;
        void *loaded = NULL;
        ASSERT(rabitq_load(&loaded, f, CL_DIM, 7, ext) == 0 && loaded != NULL);
        ASSERT(rabitq_count(loaded) == n);
        ASSERT(!pass || rabitq_get_storage(loaded) == ext);
        ASSERT(soa_storage_is_deleted(rabitq_get_storage(loaded), 5) == 1);
        for (int q = 0; q < 10; q++) {
            GV_Vector *query = vector_create_from_data(CL_DIM, &data[(size_t)(q * 131 + 7) * CL_DIM]);
            GV_SearchResult a[10], b[10];
            memset(a, 0, sizeof(a));
            memset(b, 0, sizeof(b));
            int na = rabitq_search(index, query, 10, a, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
            int nb = rabitq_search(loaded, query, 10, b, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
            int same = na == nb && na > 0;
            for (int r = 0; same && r < na; r++) same = a[r].id == b[r].id;
            gv_search_results_free(a, (size_t)(na > 0 ? na : 0));
            gv_search_results_free(b, (size_t)(nb > 0 ? nb : 0));
            vector_destroy(query);
            ASSERT(same);
        }
        rabitq_destroy(loaded);
        soa_storage_destroy(ext);
    }
    fclose(f);
    rabitq_destroy(index);
    free(data);
    return 0;
}

/** Legacy format (magic RBTQ, global codes + deleted bytes + storage) still loads and searches. */
static int test_rabitq_load_v1(void) {
    const size_t dim = 16, n = 40, cap = 64, cw = 1;
    GV_SoAStorage *st = soa_storage_create(dim, 0);
    ASSERT(st != NULL);
    unsigned int s = 11u;
    float rows[40][16];
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < dim; j++) rows[i][j] = rf(&s);
        ASSERT(soa_storage_add(st, rows[i], NULL) == i);
    }
    ASSERT(soa_storage_mark_deleted(st, 3) == 0);

    FILE *f = tmpfile();
    ASSERT(f != NULL);
    uint32_t magic = 0x52425451u;
    uint64_t hdr[6] = { dim, 42, 4, n, cap, cw };
    ASSERT(fwrite(&magic, sizeof(magic), 1, f) == 1);
    ASSERT(fwrite(hdr, sizeof(hdr), 1, f) == 1);
    uint64_t zero_codes[64] = { 0 };
    uint8_t deleted[64] = { 0 };
    deleted[3] = 1;
    ASSERT(fwrite(zero_codes, sizeof(uint64_t), cap * cw, f) == cap * cw);
    ASSERT(fwrite(deleted, 1, cap, f) == cap);
    ASSERT(soa_storage_save(st, f, 7) == 0);
    rewind(f);

    void *index = NULL;
    ASSERT(rabitq_load(&index, f, dim, 7, NULL) == 0 && index != NULL);
    ASSERT(rabitq_count(index) == n);
    GV_RaBitQConfig cfg;
    ASSERT(rabitq_get_config(index, &cfg) == 0 && cfg.seed == 42 && cfg.rerank_factor == 4);
    for (size_t t = 0; t < n; t += 7) {
        if (t == 3) continue;
        GV_Vector *q = vector_create_from_data(dim, rows[t]);
        GV_SearchResult res[1];
        memset(res, 0, sizeof(res));
        int got = rabitq_search(index, q, 1, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        ASSERT(got == 1 && res[0].id == t);
        gv_search_results_free(res, 1);
        vector_destroy(q);
    }
    fclose(f);
    rabitq_destroy(index);
    soa_storage_destroy(st);
    return 0;
}

/** Updating a row moves it: the new position is found, the old one is gone. */
static int test_rabitq_update_moves_row(void) {
    float *data = make_clustered(5u);
    ASSERT(data != NULL);
    void *index = build_clustered(data, 1500, NULL);
    ASSERT(index != NULL);
    float target[CL_DIM];
    memcpy(target, &data[1 * CL_DIM], sizeof(target));
    ASSERT(rabitq_update(index, 0, target, CL_DIM) == 0);
    GV_Vector *q = vector_create_from_data(CL_DIM, target);
    GV_SearchResult res[2];
    memset(res, 0, sizeof(res));
    int got = rabitq_search(index, q, 2, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == 2);
    ASSERT((res[0].id == 0 || res[0].id == 1) && (res[1].id == 0 || res[1].id == 1));
    ASSERT(res[0].distance < 1e-4f && res[1].distance < 1e-4f);
    gv_search_results_free(res, 2);
    vector_destroy(q);
    rabitq_destroy(index);
    free(data);
    return 0;
}

/** @brief 1 when a self query finds every row of @p data[0, n) at distance 0. */
static int finds_every_row(void *index, const float *data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        GV_Vector *q = vector_create_from_data(CL_DIM, &data[i * CL_DIM]);
        GV_SearchResult r[1];
        memset(r, 0, sizeof(r));
        int got = rabitq_search(index, q, 1, r, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        int ok = got == 1 && r[0].id == i && r[0].distance < 1e-3f;
        gv_search_results_free(r, got > 0 ? (size_t)got : 0);
        vector_destroy(q);
        if (!ok) return 0;
    }
    return 1;
}

/** Many updates in random order keep the packed lists consistent through every tail length. */
static int test_rabitq_update_churn(void) {
    const size_t n = 1100;
    float *data = make_clustered(6u), *fresh = make_clustered(7u);
    ASSERT(data != NULL && fresh != NULL);
    void *index = build_clustered(data, n, NULL);
    ASSERT(index != NULL);
    unsigned int s = 3u;
    for (int i = 0; i < 3000; i++) {
        size_t id = (size_t)(rf(&s) * (float)n) % n, from = (size_t)(rf(&s) * CL_N) % CL_N;
        for (size_t j = 0; j < CL_DIM; j++) data[id * CL_DIM + j] = fresh[from * CL_DIM + j] + (float)i * 1e-3f;
        ASSERT(rabitq_update(index, id, &data[id * CL_DIM], CL_DIM) == 0);
    }
    ASSERT(finds_every_row(index, data, n));
    rabitq_destroy(index);
    free(data);
    free(fresh);
    return 0;
}

/** Format 2 (per-row codes in the old layout) loads by re-encoding its rows. */
static int test_rabitq_load_v2(void) {
    const size_t n = 300, nlist = 2;
    float *data = make_clustered(8u);
    GV_SoAStorage *st = soa_storage_create(CL_DIM, 0);
    FILE *f = tmpfile();
    ASSERT(data != NULL && st != NULL && f != NULL);
    for (size_t i = 0; i < n; i++) ASSERT(soa_storage_add(st, &data[i * CL_DIM], NULL) == i);
    uint32_t head[2] = { 0x32515452u, 2 };
    uint64_t hdr[8] = { CL_DIM, 42, 10, nlist, 0, n, nlist, n };
    ASSERT(fwrite(head, sizeof(head), 1, f) == 1 && fwrite(hdr, sizeof(hdr), 1, f) == 1);
    ASSERT(fwrite(data, sizeof(float), nlist * CL_DIM, f) == nlist * CL_DIM);
    for (size_t i = 0; i < n; i++) {
        uint32_t list = 0;
        float row[3] = { 1.0f, 0.8f, 1.0f };
        uint64_t code = 0;
        ASSERT(fwrite(&list, 4, 1, f) == 1 && fwrite(row, 4, 3, f) == 3 && fwrite(&code, 8, 1, f) == 1);
    }
    ASSERT(soa_storage_save(st, f, 7) == 0);
    rewind(f);
    void *index = NULL;
    ASSERT(rabitq_load(&index, f, CL_DIM, 7, NULL) == 0 && index != NULL);
    ASSERT(rabitq_count(index) == n && finds_every_row(index, data, n));
    rabitq_destroy(index);
    fclose(f);
    soa_storage_destroy(st);
    free(data);
    return 0;
}

/** A list that names a row twice or a row that does not exist is refused, as is a cut file. */
static int test_rabitq_load_corrupt(void) {
    const size_t n = 200;
    float *data = make_clustered(9u);
    void *index = data ? build_clustered(data, n, NULL) : NULL;
    ASSERT(index != NULL);
    const long first_id = 8 + 64 + (long)(CL_DIM * sizeof(float)) + 8;
    uint64_t bad[2] = { 1, 1000000 };
    for (int i = 0; i < 3; i++) {
        FILE *f = tmpfile();
        ASSERT(f != NULL && rabitq_save(index, f, 7) == 0);
        FILE *g = f;
        if (i < 2) {
            ASSERT(fseek(f, first_id, SEEK_SET) == 0 && fwrite(&bad[i], 8, 1, f) == 1);
        } else {
            char buf[4096];
            g = tmpfile();
            rewind(f);
            ASSERT(g != NULL && fread(buf, 1, sizeof(buf), f) == sizeof(buf) && fwrite(buf, 1, sizeof(buf), g) == sizeof(buf));
            fclose(f);
        }
        rewind(g);
        void *loaded = NULL;
        ASSERT(rabitq_load(&loaded, g, CL_DIM, 7, NULL) != 0 && loaded == NULL);
        fclose(g);
    }
    rabitq_destroy(index);
    free(data);
    return 0;
}

/** An allow-list search and range return the nearest allowed rows, at every size of list. */
static int test_rabitq_allowed(void) {
    enum { DIM = 32, ROWS = 6000, TOP = 10 };
    static float data[ROWS][DIM];
    static const size_t every[] = { 1, 5, 50, 1000 };
    GV_RaBitQConfig cfg = { .seed = 42, .rerank_factor = 0 };
    GV_SoAStorage *storage = soa_storage_create(DIM, 0);
    void *index = rabitq_create(DIM, &cfg, storage);
    ASSERT(storage != NULL && index != NULL);
    unsigned int s = 11u;
    for (size_t i = 0; i < ROWS; i++) {
        for (size_t j = 0; j < DIM; j++) data[i][j] = rf(&s);
        ASSERT(rabitq_insert(index, vector_create_from_data(DIM, data[i])) == 0);
    }
    float q[DIM];
    for (size_t j = 0; j < DIM; j++) q[j] = rf(&s);
    GV_Vector *query = vector_create_from_data(DIM, q);
    for (size_t e = 0; e < sizeof(every) / sizeof(every[0]); e++) {
        GV_IdBitmap *allow = gv_id_bitmap_create();
        float best[TOP];
        int nb = 0;
        for (size_t i = 0; i < ROWS; i += every[e]) {
            ASSERT(gv_id_bitmap_add(allow, i) == 0);
            float d = 0;
            for (size_t j = 0; j < DIM; j++) d += (q[j] - data[i][j]) * (q[j] - data[i][j]);
            if (nb == TOP && d >= best[TOP - 1]) continue;
            int at = nb < TOP ? nb++ : TOP - 1;
            for (; at > 0 && best[at - 1] > d; at--) best[at] = best[at - 1];
            best[at] = d;
        }
        for (int range = 0; range < 2; range++) {
            GV_SearchResult r[TOP];
            memset(r, 0, sizeof(r));
            int n = range ? rabitq_range_search_allowed(index, query, 1e6f, r, TOP, GV_DISTANCE_EUCLIDEAN, allow)
                          : rabitq_search_allowed(index, query, TOP, r, GV_DISTANCE_EUCLIDEAN, allow);
            ASSERT(n == nb);
            int hit = 0;
            for (int i = 0; i < n; i++) {
                ASSERT(gv_id_bitmap_contains(allow, r[i].id) == 1);
                hit += r[i].distance <= sqrtf(best[nb - 1]) * 1.0001f;
                vector_destroy((GV_Vector *)r[i].vector);
            }
            ASSERT(hit >= nb - 1);
        }
        gv_id_bitmap_free(allow);
    }
    GV_IdBitmap *none = gv_id_bitmap_create();
    GV_SearchResult r[TOP];
    ASSERT(rabitq_search_allowed(index, query, TOP, r, GV_DISTANCE_EUCLIDEAN, none) == 0);
    gv_id_bitmap_free(none);
    vector_destroy(query);
    rabitq_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_rabitq_load_rejects_bad_counts();
    rc |= test_rabitq_dot_range_negative_radius();
    rc |= test_rabitq_create_destroy();
    rc |= test_rabitq_insert_search_roundtrip();
    rc |= test_rabitq_recall();
    rc |= test_rabitq_delete_update();
    rc |= test_rabitq_db_integration();
    rc |= test_rabitq_clustered_recall();
    rc |= test_rabitq_save_load();
    rc |= test_rabitq_load_v1();
    rc |= test_rabitq_update_moves_row();
    rc |= test_rabitq_update_churn();
    rc |= test_rabitq_load_v2();
    rc |= test_rabitq_load_corrupt();
    rc |= test_rabitq_allowed();
    if (rc == 0) printf("All rabitq tests PASSED.\n");
    return rc != 0;
}
