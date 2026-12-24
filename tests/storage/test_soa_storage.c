#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../test_tmp.h"
#include "storage/soa_storage.h"
#include "schema/metadata.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_soa_storage_create(void) {
    GV_SoAStorage *s = soa_storage_create(4, 0);
    ASSERT(s != NULL, "create soa storage");
    ASSERT(s->dimension == 4, "dimension matches");
    ASSERT(s->count == 0, "initial count is 0");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_create_zero_dim(void) {
    GV_SoAStorage *s = soa_storage_create(0, 0);
    ASSERT(s == NULL, "zero dimension fails");
    return 0;
}

static int test_soa_storage_add(void) {
    GV_SoAStorage *s = soa_storage_create(4, 0);
    ASSERT(s != NULL, "create storage");
    float data[4] = {1,2,3,4};
    size_t idx = soa_storage_add(s, data, NULL);
    ASSERT(idx == 0, "add returns index 0");
    ASSERT(soa_storage_count(s) == 1, "count is 1");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_add_null(void) {
    GV_SoAStorage *s = soa_storage_create(4, 0);
    size_t idx = soa_storage_add(s, NULL, NULL);
    ASSERT(idx == (size_t)-1, "add null data fails");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_get_data(void) {
    GV_SoAStorage *s = soa_storage_create(2, 0);
    float d1[2] = {1.5f, 2.5f};
    soa_storage_add(s, d1, NULL);
    const float *ret = soa_storage_get_data(s, 0);
    ASSERT(ret != NULL, "get_data returns");
    ASSERT(ret[0] == 1.5f, "first element matches");
    ASSERT(ret[1] == 2.5f, "second element matches");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_get_data_oob(void) {
    GV_SoAStorage *s = soa_storage_create(2, 0);
    const float *ret = soa_storage_get_data(s, 100);
    ASSERT(ret == NULL, "oob returns null");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_dimension(void) {
    GV_SoAStorage *s = soa_storage_create(8, 0);
    ASSERT(soa_storage_dimension(s) == 8, "dimension matches");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_count(void) {
    GV_SoAStorage *s = soa_storage_create(2, 0);
    ASSERT(soa_storage_count(s) == 0, "initial count 0");
    float d[2] = {1,2};
    soa_storage_add(s, d, NULL);
    ASSERT(soa_storage_count(s) == 1, "count after add");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_mark_deleted(void) {
    GV_SoAStorage *s = soa_storage_create(2, 0);
    float d[2] = {1,2};
    soa_storage_add(s, d, NULL);
    int rc = soa_storage_mark_deleted(s, 0);
    ASSERT(rc == 0, "mark_deleted succeeds");
    ASSERT(soa_storage_is_deleted(s, 0) == 1, "is_deleted returns true");
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_storage_update_data(void) {
    GV_SoAStorage *s = soa_storage_create(2, 0);
    float d[2] = {1,2};
    soa_storage_add(s, d, NULL);
    float newd[2] = {9,9};
    int rc = soa_storage_update_data(s, 0, newd);
    ASSERT(rc == 0, "update_data succeeds");
    const float *ret = soa_storage_get_data(s, 0);
    ASSERT(ret[0] == 9 && ret[1] == 9, "data updated");
    soa_storage_destroy(s);
    return 0;
}

#define SEG_DIM 8
#define SEG_ROWS 150000u

static void seg_fill(float *v, size_t i) {
    for (size_t d = 0; d < SEG_DIM; d++) v[d] = (float)(i * SEG_DIM + d);
}

static int seg_row_ok(const float *r, size_t i) {
    for (size_t d = 0; d < SEG_DIM; d++) {
        if (r[d] != (float)(i * SEG_DIM + d)) return 0;
    }
    return 1;
}

static GV_SoAStorage *seg_build(size_t rows) {
    GV_SoAStorage *s = soa_storage_create(SEG_DIM, 1);
    if (s == NULL) return NULL;
    float v[SEG_DIM];
    for (size_t i = 0; i < rows; i++) {
        seg_fill(v, i);
        GV_Metadata *meta = NULL;
        if (i % 1000 == 0) {
            GV_Vector tmp = { .dimension = SEG_DIM, .data = NULL, .metadata = NULL };
            char val[32];
            snprintf(val, sizeof(val), "%zu", i);
            if (vector_set_metadata(&tmp, "row", val) != 0) { soa_storage_destroy(s); return NULL; }
            meta = tmp.metadata;
        }
        if (soa_storage_add(s, v, meta) != i) { soa_storage_destroy(s); return NULL; }
    }
    return s;
}

static int seg_meta_ok(const GV_SoAStorage *s, size_t idx, size_t orig) {
    GV_Metadata *m = soa_storage_get_metadata(s, idx);
    if (orig % 1000 != 0) return m == NULL;
    char val[32];
    snprintf(val, sizeof(val), "%zu", orig);
    return m != NULL && strcmp(m->key, "row") == 0 && strcmp(m->value, val) == 0;
}

static int test_soa_segment_growth_and_stability(void) {
    GV_SoAStorage *s = soa_storage_create(SEG_DIM, 1);
    ASSERT(s != NULL, "create");
    const size_t probes[] = {0, 15, 16, 17, 31, 32, 1023, 1024, 65535, 65536, 65537, 131071, 131072, SEG_ROWS - 1};
    const size_t np = sizeof(probes) / sizeof(probes[0]);
    const float *ptrs[sizeof(probes) / sizeof(probes[0])] = {0};
    float v[SEG_DIM];
    for (size_t i = 0; i < SEG_ROWS; i++) {
        seg_fill(v, i);
        ASSERT(soa_storage_add(s, v, NULL) == i, "dense indices across segments");
        for (size_t p = 0; p < np; p++) {
            if (probes[p] == i) ptrs[p] = soa_storage_get_data(s, i);
        }
    }
    ASSERT(s->seg_count > 3, "growth crossed several segments");
    ASSERT(s->capacity >= SEG_ROWS, "capacity covers count");
    for (size_t p = 0; p < np; p++) {
        ASSERT(ptrs[p] == soa_storage_get_data(s, probes[p]), "row pointer stable across growth");
        ASSERT(ptrs[p] == soa_storage_row(s, probes[p]), "row accessor matches get_data");
        ASSERT(seg_row_ok(ptrs[p], probes[p]), "row content intact after growth");
    }
    ASSERT(soa_storage_reserve(s, SEG_ROWS * 3) == 0, "reserve more segments");
    for (size_t p = 0; p < np; p++) {
        ASSERT(ptrs[p] == soa_storage_row(s, probes[p]), "row pointer stable across reserve");
    }
    size_t cap = 0;
    for (size_t j = 0; j < s->seg_count; j++) cap += soa_storage_segment_rows(s, j);
    ASSERT(cap == s->capacity, "segment rows sum to capacity");
    size_t seen = 0, n = 0;
    for (size_t i = 0; i < s->count; i += n) {
        const float *r = soa_storage_run(s, i, &n);
        ASSERT(r != NULL && n > 0, "run non-empty");
        for (size_t k = 0; k < n; k++) {
            ASSERT(r + k * SEG_DIM == soa_storage_row(s, i + k), "run rows are contiguous");
        }
        ASSERT(seg_row_ok(r + (n - 1) * SEG_DIM, i + n - 1), "run tail content");
        seen += n;
    }
    ASSERT(seen == SEG_ROWS, "runs cover every row exactly once");
    ASSERT(soa_storage_run(s, s->count, &n) == NULL && n == 0, "run past count is empty");
    GV_SoACursor cur = {0};
    for (size_t i = 0; i < s->count; i += 997) {
        size_t off;
        const GV_SoASegment *g = soa_storage_cursor(s, &cur, i, &off);
        ASSERT(g->data + off * SEG_DIM == soa_storage_row(s, i), "cursor resolves row");
    }
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_segment_compact_copy(void) {
    GV_SoAStorage *s = seg_build(SEG_ROWS);
    ASSERT(s != NULL, "build");
    for (size_t i = 0; i < SEG_ROWS; i += 3) ASSERT(soa_storage_mark_deleted(s, i) == 0, "delete");
    soa_storage_set_create_version(s, 1, 7);
    uint8_t *drop = (uint8_t *)malloc(SEG_ROWS);
    GV_SoAStorage *c = soa_storage_create(SEG_DIM, 0);
    ASSERT(drop != NULL && c != NULL, "alloc");
    soa_storage_copy_deleted(s, SEG_ROWS, drop);
    ASSERT(soa_storage_copy_kept(c, s, 0, 1001, drop) == 0 && soa_storage_copy_kept(c, s, 1001, SEG_ROWS, drop) == 0, "copy");
    ASSERT(soa_storage_copy_kept(c, s, 0, SEG_ROWS + 1, drop) != 0, "no rows past the end");
    ASSERT(c->count == SEG_ROWS - (SEG_ROWS + 2) / 3, "live rows kept");
    ASSERT(c->deleted_count == 0, "no tombstones in copy");
    size_t next = 0;
    for (size_t i = 0; i < SEG_ROWS; i++) {
        ASSERT(drop[i] == (i % 3 == 0), "tombstones");
        if (drop[i]) continue;
        ASSERT(seg_row_ok(soa_storage_get_data(c, next), i), "copied vector");
        ASSERT(seg_meta_ok(c, next, i), "copied metadata");
        next++;
    }
    ASSERT(soa_storage_create_version(c, 0) == 7, "mvcc version carried");
    ASSERT(seg_row_ok(soa_storage_get_data(s, 1), 1), "source untouched");
    free(drop);
    soa_storage_destroy(c);
    soa_storage_destroy(s);
    return 0;
}

static int test_soa_segment_save_load(void) {
    GV_SoAStorage *s = seg_build(SEG_ROWS);
    ASSERT(s != NULL, "build");
    for (size_t i = 5; i < SEG_ROWS; i += 7919) soa_storage_mark_deleted(s, i);
    FILE *f = tmpfile();
    ASSERT(f != NULL, "tmpfile");
    ASSERT(soa_storage_save(s, f, 0) == 0, "save");
    long bytes = ftell(f);
    rewind(f);
    GV_SoAStorage *l = soa_storage_create(SEG_DIM, 0);
    ASSERT(l != NULL, "create target");
    float junk[SEG_DIM] = {0};
    soa_storage_add(l, junk, NULL);
    ASSERT(soa_storage_load(l, f, 0) == 0, "load");
    ASSERT(ftell(f) == bytes, "load consumed the whole stream");
    ASSERT(l->count == s->count && l->deleted_count == s->deleted_count, "counts round-trip");
    for (size_t i = 0; i < SEG_ROWS; i++) {
        ASSERT(seg_row_ok(soa_storage_get_data(l, i), i), "vector round-trip");
        ASSERT(soa_storage_is_deleted(l, i) == soa_storage_is_deleted(s, i), "tombstone round-trip");
        ASSERT(seg_meta_ok(l, i, i), "metadata round-trip");
    }
    fclose(f);

    GV_SoAStorage *t = seg_build(3);
    ASSERT(t != NULL, "small build");
    f = tmpfile();
    ASSERT(f != NULL && soa_storage_save(t, f, 0) == 0, "save small");
    rewind(f);
    unsigned char hdr[16];
    ASSERT(fread(hdr, 1, 16, f) == 16, "header");
    uint32_t del = 1;
    float row[SEG_DIM];
    ASSERT(fread(&del, sizeof(del), 1, f) == 1 && del == 0, "row0 deleted flag");
    ASSERT(fread(row, sizeof(float), SEG_DIM, f) == SEG_DIM && seg_row_ok(row, 0), "row0 floats inline");
    fclose(f);
    soa_storage_destroy(t);
    soa_storage_destroy(l);
    soa_storage_destroy(s);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

/** @brief Rows in a file read back through pointers, copies and a saved stream; without a directory the heap is used. */
static int test_soa_row_file(void) {
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_soa_file") == 0, "dir");
    GV_SoAStorage *s = soa_storage_create(8, 0), *t = soa_storage_create(8, 0);
    ASSERT(s && t, "create");
    ASSERT(soa_storage_use_file(s, "/nonexistent/gv") != 0 && !soa_storage_file_backed(s), "no directory, no file");
#ifndef _WIN32
    ASSERT(soa_storage_use_file(s, dir) == 0 && soa_storage_file_backed(s), "row file");
    ASSERT(soa_storage_use_file(t, dir) == 0, "a second store in the same directory");
#endif
    float x[8], y[3 * 8];
    for (size_t i = 0; i < 5000; ++i) {
        for (size_t d = 0; d < 8; ++d) x[d] = (float)(i * 8 + d);
        ASSERT(soa_storage_add(s, x, NULL) == i, "add");
    }
    const float *held = soa_storage_get_data(s, 1023);
    ASSERT(held && held[0] == 1023.0f * 8, "mapped row");
    for (size_t d = 0; d < 8; ++d) x[d] = -1.0f;
    ASSERT(soa_storage_update_data(s, 1023, x) == 0 && held[7] == -1.0f, "update shows through a held pointer");
    ASSERT(soa_storage_use_file(s, dir) != 0, "a filled store keeps its place");
    ASSERT(soa_storage_read_rows(s, 1022, 3, y) == 0, "read across segments");
    ASSERT(y[0] == 1022.0f * 8 && y[8] == -1.0f && y[16] == 1024.0f * 8, "rows in order");
    ASSERT(soa_storage_read_rows(s, 4999, 2, y) != 0, "past the end");
    FILE *f = tmpfile();
    ASSERT(f && soa_storage_save(s, f, 8) == 0 && fseek(f, 0, SEEK_SET) == 0, "save");
    ASSERT(soa_storage_load(t, f, 8) == 0 && t->count == 5000, "load");
    fclose(f);
    ASSERT(soa_storage_get_data(t, 1023)[3] == -1.0f && soa_storage_get_data(t, 4999)[1] == 4999.0f * 8 + 1, "same rows");
    soa_storage_destroy(s);
    soa_storage_destroy(t);
    gv_test_rmrf(dir);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"soa_storage_create", test_soa_storage_create},
        {"soa_storage_create_zero_dim", test_soa_storage_create_zero_dim},
        {"soa_storage_add", test_soa_storage_add},
        {"soa_storage_add_null", test_soa_storage_add_null},
        {"soa_storage_get_data", test_soa_storage_get_data},
        {"soa_storage_get_data_oob", test_soa_storage_get_data_oob},
        {"soa_storage_dimension", test_soa_storage_dimension},
        {"soa_storage_count", test_soa_storage_count},
        {"soa_storage_mark_deleted", test_soa_storage_mark_deleted},
        {"soa_storage_update_data", test_soa_storage_update_data},
        {"soa_segment_growth_and_stability", test_soa_segment_growth_and_stability},
        {"soa_segment_compact_copy", test_soa_segment_compact_copy},
        {"soa_segment_save_load", test_soa_segment_save_load},
        {"soa_row_file", test_soa_row_file},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) passed++;
    }
    printf("%d/%d tests passed\n", passed, n);
    return (passed == n) ? 0 : 1;
}