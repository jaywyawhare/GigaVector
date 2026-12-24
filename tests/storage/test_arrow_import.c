#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "core/log.h"
#include "core/utils.h"
#include "storage/arrow_import.h"

#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #c, gv_last_error()); return -1; } } while (0)
#define ROWS 4

/** @brief 1 when row @p slot carries metadata @p key == @p want (NULL: absent). */
static int meta_is(GV_Database *db, size_t slot, const char *key, const char *want) {
    const char *got = db_get_metadata_value(db, slot, key);
    if (want == NULL ? got == NULL : got != NULL && strcmp(got, want) == 0) return 1;
    printf("  %s: got %s, want %s\n", key, got ? got : "(null)", want ? want : "(null)");
    return 0;
}

typedef struct {
    struct ArrowSchema s, *sp[8], kid[8], item, dict;
    struct ArrowArray a, *ap[8], col[8], val, dval;
    const void *bufs[8][4], *vbuf[2], *dbuf[3], *none[1];
    struct ArrowSchema *itemp[1];
    struct ArrowArray *valp[1];
} Batch;

/** @brief Add a column of @p fmt named @p name over @p b0 (validity), @p b1 and @p b2. */
static struct ArrowArray *col(Batch *b, const char *name, const char *fmt, const void *b0, const void *b1,
                              const void *b2, int64_t n_buffers) {
    int i = (int)b->s.n_children++;
    b->a.n_children++;
    b->kid[i].name = name;
    b->kid[i].format = fmt;
    b->bufs[i][0] = b0;
    b->bufs[i][1] = b1;
    b->bufs[i][2] = b2;
    b->col[i].length = b->a.length + b->a.offset;
    b->col[i].null_count = b0 ? -1 : 0;
    b->col[i].n_buffers = n_buffers;
    b->col[i].buffers = b->bufs[i];
    b->sp[i] = &b->kid[i];
    b->ap[i] = &b->col[i];
    return &b->col[i];
}

/** @brief Start a batch of @p rows with a vector column of @p list_fmt over @p item_fmt values. */
static void start(Batch *b, int64_t rows, const char *list_fmt, const char *item_fmt, const void *offsets,
                  const void *values, int64_t n_values) {
    memset(b, 0, sizeof(*b));
    b->s.format = "+s";
    b->s.children = b->sp;
    b->a.children = b->ap;
    b->a.length = rows;
    b->a.n_buffers = 1;
    b->a.buffers = b->none;
    struct ArrowArray *v = col(b, "vec", list_fmt, NULL, offsets, NULL, offsets ? 2 : 1);
    b->item.format = item_fmt;
    b->vbuf[1] = values;
    b->val.length = n_values;
    b->val.n_buffers = 2;
    b->val.buffers = b->vbuf;
    b->itemp[0] = &b->item;
    b->valp[0] = &b->val;
    b->kid[0].n_children = 1;
    b->kid[0].children = b->itemp;
    v->n_children = 1;
    v->children = b->valp;
}

static const float vecs[ROWS * 2] = { 1, 2, 3, 4, 5, 6, 7, 8 };

static int test_types(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    Batch b;
    start(&b, ROWS, "+w:2", "f", NULL, vecs, ROWS * 2);
    const int32_t ido[] = { 0, 1, 2, 2, 5 };
    const uint8_t id_valid = 0x0b, int_valid = 0x0d, bits = 0x05;
    const int64_t big[] = { INT64_MIN, 0, 3, INT64_MAX };
    const double dbl[] = { 0.1, 7.0, 1e300, -2.5 };
    const int8_t codes[] = { 1, 0, 1, 0 };
    const int64_t dico[] = { 0, 3, 7 };
    uint8_t views[ROWS * 16];
    memset(views, 0, sizeof(views));
    const char *words[ROWS] = { "tiny", "a string of more than twelve", "", "another long enough string" };
    char farthest[64];
    int32_t at = 0;
    for (int i = 0; i < ROWS; i++) {
        int32_t len = (int32_t)strlen(words[i]), zero = 0;
        memcpy(views + i * 16, &len, 4);
        if (len <= 12) {
            memcpy(views + i * 16 + 4, words[i], (size_t)len);
        } else {
            memcpy(farthest + at, words[i], (size_t)len);
            memcpy(views + i * 16 + 8, &zero, 4);
            memcpy(views + i * 16 + 12, &at, 4);
            at += len;
        }
    }
    const int64_t lens[1] = { at };
    col(&b, "key", "u", &id_valid, ido, "abxyz", 3);
    col(&b, "n", "l", &int_valid, big, NULL, 2);
    col(&b, "d", "g", NULL, dbl, NULL, 2);
    col(&b, "on", "b", NULL, &bits, NULL, 2);
    struct ArrowArray *cat = col(&b, "cat", "c", NULL, codes, NULL, 2);
    b.dict.format = "U";
    b.dbuf[1] = dico;
    b.dbuf[2] = "redblue";
    b.dval.length = 2;
    b.dval.n_buffers = 3;
    b.dval.buffers = b.dbuf;
    b.kid[5].dictionary = &b.dict;
    cat->dictionary = &b.dval;
    struct ArrowArray *view = col(&b, "w", "vu", NULL, views, farthest, 4);
    b.bufs[6][3] = lens;
    CHECK(view->n_buffers == 4);

    size_t slot[ROWS];
    int st[ROWS];
    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", "key", GV_ID_INSERT, slot, st) == ROWS);
    float v[2];
    size_t s = 0;
    CHECK(db_get_by_id(db, "a", v, 2, NULL, &s) == 0 && s == slot[0] && v[0] == 1 && v[1] == 2);
    CHECK(db_get_by_id(db, "xyz", v, 2, NULL, &s) == 0 && s == slot[3] && v[1] == 8);
    CHECK(meta_is(db, slot[2], "chunk_id", NULL));
    CHECK(meta_is(db, slot[0], "n", "-9223372036854775808") && meta_is(db, slot[1], "n", NULL) &&
          meta_is(db, slot[3], "n", "9223372036854775807"));
    CHECK(meta_is(db, slot[0], "d", "0.1") && meta_is(db, slot[1], "d", "7.0") && meta_is(db, slot[2], "d", "1e+300"));
    CHECK(meta_is(db, slot[0], "on", "true") && meta_is(db, slot[1], "on", "false"));
    CHECK(meta_is(db, slot[0], "cat", "blue") && meta_is(db, slot[1], "cat", "red"));
    for (int i = 0; i < ROWS; i++) CHECK(meta_is(db, slot[i], "w", words[i]));

    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", "key", GV_ID_INSERT, slot, st) == 1);
    CHECK(st[0] == GV_BATCH_EEXISTS && st[2] == GV_BATCH_OK);
    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", "key", GV_ID_UPSERT, NULL, NULL) == ROWS);

    gv_last_error_clear();
    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", "nope", GV_ID_INSERT, NULL, NULL) == -1 && strstr(gv_last_error(), "nope"));
    b.kid[2].format = "tsu:";
    gv_last_error_clear();
    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", "key", GV_ID_UPSERT, NULL, NULL) == -1 && strstr(gv_last_error(), "'n'"));
    db_close(db);
    return 0;
}

/** @brief float64 lists with 32- and 64-bit offsets, a sliced batch, a short row, a null vector and an embedded NUL. */
static int test_lists_and_slices(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_HNSW);
    const double d[] = { 9, 9, 1, 2, 3, 5, 6, 7, 8 };
    const int32_t o32[] = { 0, 2, 4, 5, 7, 9 };
    const int64_t o64[] = { 0, 2, 4, 5, 7, 9 };
    const int32_t so[] = { 0, 1, 2, 3, 5, 6 };
    for (int wide = 0; wide < 2; wide++) {
        Batch b;
        start(&b, ROWS, wide ? "+L" : "+l", "g", wide ? (const void *)o64 : (const void *)o32, d, 9);
        b.a.offset = 1;
        b.col[0].length = 5;
        col(&b, "s", "u", NULL, so, "0ab\0cd", 3);
        size_t slot[ROWS];
        int st[ROWS];
        CHECK(db_add_arrow(db, &b.s, &b.a, "vec", NULL, GV_ID_ANY, slot, st) == 2);
        CHECK(st[0] == GV_BATCH_OK && st[1] == GV_BATCH_EINVAL && st[2] == GV_BATCH_EINVAL && st[3] == GV_BATCH_OK);
        float v[2];
        CHECK(db_get_vector_copy(db, slot[0], v, 2, NULL) == 0 && v[0] == 1 && v[1] == 2);
        CHECK(db_get_vector_copy(db, slot[3], v, 2, NULL) == 0 && v[0] == 7 && v[1] == 8);
        CHECK(meta_is(db, slot[0], "s", "a") && meta_is(db, slot[3], "s", "d"));
        const uint8_t valid = 0x1d;
        b.bufs[0][0] = &valid;
        b.col[0].null_count = 1;
        CHECK(db_add_arrow(db, &b.s, &b.a, "vec", NULL, GV_ID_ANY, slot, st) == 1 && st[0] == GV_BATCH_EINVAL);
    }
    Batch b;
    start(&b, ROWS, "+w:3", "f", NULL, vecs, 12);
    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", NULL, GV_ID_ANY, NULL, NULL) == -1);
    start(&b, 0, "+w:2", "f", NULL, NULL, 0);
    CHECK(db_add_arrow(db, &b.s, &b.a, "vec", NULL, GV_ID_ANY, NULL, NULL) == 0);
    db_close(db);
    return 0;
}

int main(void) {
    int bad = test_types() != 0;
    bad |= test_lists_and_slices() != 0;
    printf(bad ? "FAILED\n" : "all arrow import tests passed\n");
    return bad;
}
