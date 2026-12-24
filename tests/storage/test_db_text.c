#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/id_bitmap.h"
#include "core/utils.h"
#include "schema/metadata.h"
#include "storage/backup.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "storage/soa_storage.h"
#include "storage/transaction.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, msg, #cond); return -1; } } while (0)

#define DIM 16
#define K 40
#define WORDS 40

static char g_path[600];
static uint32_t g_rng = 99;

static uint32_t rnd(uint32_t n) { return gv_xorshift32(&g_rng) % n; }

static int fresh(const char *stem) {
    char dir[512];
    if (gv_test_mkdtemp(dir, sizeof(dir), stem) != 0) return -1;
    return snprintf(g_path, sizeof(g_path), "%s/t.db", dir) < (int)sizeof(g_path) ? 0 : -1;
}

static const char *side(const char *suffix) {
    static char p[4][700];
    static int at;
    at = (at + 1) % 4;
    snprintf(p[at], sizeof(p[at]), "%s%s", g_path, suffix);
    return p[at];
}

static void vec(float *v) {
    for (int d = 0; d < DIM; d++) v[d] = (float)rnd(1000) / 100.0f + 0.01f;
}

static void word(char *out, int w) { sprintf(out, "%c%c%c", 'a' + w % 26, 'a' + (w * 7) % 26, 'a' + (w * 11 + w / 26) % 26); }

static const char *text(char *buf) {
    char *p = buf;
    int n = 1 + (int)rnd(12);
    for (int i = 0; i < n; i++) {
        uint32_t a = rnd(WORDS), b = rnd(WORDS);
        word(p, (int)(a < b ? a : b));
        p += 3;
        *p++ = ' ';
    }
    p[-1] = '\0';
    return buf;
}

static GV_FTConfig config(void) {
    GV_FTConfig c;
    ft_config_init(&c);
    c.enable_stemming = 0;
    return c;
}

static GV_Database *open_db(GV_IndexType type) {
    if (type != GV_INDEX_TYPE_IVFDISK) return db_open(g_path, DIM, type);
    GV_IVFDiskConfig c;
    ivfdisk_config_init(&c);
    c.nlist = c.nprobe = 4;
    c.train_iters = 2;
    c.cache_size_mb = 1;
    return db_open_with_ivfdisk_config(g_path, DIM, type, &c);
}

static int train(GV_Database *db, GV_IndexType type) {
    float t[64 * DIM];
    if (type != GV_INDEX_TYPE_IVFDISK) return 0;
    for (int i = 0; i < 64; i++) vec(t + i * DIM);
    return db_ivfdisk_train(db, t, 64, DIM);
}

static int add(GV_Database *db) {
    static unsigned serial;
    float v[DIM];
    char buf[128], id[32], tag[2] = {(char)('a' + rnd(3)), 0};
    const char *keys[] = {"tag", "body"}, *vals[] = {tag, text(buf)};
    vec(v);
    if (rnd(6) == 0) return db_add_vector_with_rich_metadata(db, v, DIM, keys, vals, 1);
    if (rnd(3) != 0) return db_add_vector_with_rich_metadata(db, v, DIM, keys, vals, 2);
    snprintf(id, sizeof(id), "doc%u", serial++);
    return db_add_vector_with_id_meta(db, id, v, DIM, keys, vals, 2);
}

static size_t rows_of(const GV_Database *db) { return db_row_store(db)->count; }

static size_t live_row(const GV_Database *db) {
    const GV_SoAStorage *rows = db_row_store(db);
    for (int i = 0; i < 1000; i++) {
        size_t r = rnd((uint32_t)rows->count);
        if (soa_storage_is_deleted(rows, r) == 0) return r;
    }
    return 0;
}

static int step(GV_Database *db) {
    char buf[128];
    const char *key = "body", *other = "tag", *b = "b", *val;
    uint32_t what = rnd(10);
    size_t r = live_row(db);
    if (what < 5) return add(db);
    if (what < 7) return db_delete_vector_by_index(db, r);
    if (what == 7) return db_update_vector_metadata(db, r, &other, &b, 1);
    if (what == 8) {
        float v[DIM];
        vec(v);
        return db_update_vector(db, r, v, DIM);
    }
    val = text(buf);
    return db_update_vector_metadata(db, r, &key, &val, 1);
}

/** Compare every kind of search with an index built now over the live rows. */
static int check(GV_Database *db) {
    const GV_SoAStorage *rows = db_row_store(db);
    GV_FTConfig c = config();
    GV_FTIndex *ref = ft_create(&c);
    GV_IdBitmap *tagged = gv_id_bitmap_create();
    GV_FTResult got[K], want[K];
    GV_TextSearchOptions in;
    size_t docs = 0;
    ASSERT(ref && tagged, "reference");
    for (size_t i = 0; i < rows->count; i++) {
        if (soa_storage_is_deleted(rows, i) != 0) continue;
        const GV_Metadata *m = soa_storage_get_metadata(rows, i);
        const char *body = metadata_find(m, "body"), *tag = metadata_find(m, "tag");
        if (body) {
            docs++;
            ASSERT(ft_add_document(ref, i, body) == 0, "reference row");
        }
        if (tag && *tag == 'b') gv_id_bitmap_add(tagged, i);
    }
    text_search_options_init(&in);
    in.allow = tagged;
    for (int q = 0; q < 24; q++) {
        char query[64];
        char *p = query;
        for (int i = 0, n = 1 + q % 4; i < n; i++, p += 4) {
            word(p, (int)rnd(q < 12 ? 6 : WORDS));
            p[3] = ' ';
        }
        p[-1] = '\0';
        int filter = q & 1, phrase = q % 6 == 5;
        int w = phrase ? ft_search_phrase_opts(ref, query, K, filter ? &in : NULL, want)
                       : ft_search_opts(ref, query, K, filter ? &in : NULL, want);
        int n = phrase ? db_text_search_phrase(db, query, K, NULL, filter ? "tag == \"b\"" : NULL, got)
                       : db_text_search(db, query, K, NULL, filter ? "tag == \"b\"" : NULL, got);
        if (n != w) fprintf(stderr, "'%s' filter %d phrase %d: %d rows, want %d (%zu docs)\n", query, filter, phrase, n, w, docs);
        ASSERT(n == w, "result count");
        for (int i = 0; i < n; i++)
            ASSERT(got[i].doc_id == want[i].doc_id && got[i].score == want[i].score &&
                   got[i].match_count == want[i].match_count, "same answer as a fresh index");
        if (n > 0) ft_free_results(got, (size_t)n);
        if (w > 0) ft_free_results(want, (size_t)w);
    }
    gv_id_bitmap_free(tagged);
    ft_destroy(ref);
    return 0;
}

static int follow(GV_IndexType type) {
    ASSERT(fresh("dbtext_follow") == 0, "dir");
    GV_FTConfig c = config();
    char field[16];
    GV_Database *db = open_db(type);
    ASSERT(db && train(db, type) == 0, "open");
    for (int i = 0; i < 60; i++) ASSERT(add(db) == 0, "add");
    ASSERT(db_text_search(db, "abc", 5, NULL, NULL, (GV_FTResult[5]){{0}}) == -1, "no text index yet");
    ASSERT(db_text_enable(db, "body", &c) == 0, "enable");
    ASSERT(db_text_field(db, field, sizeof(field)) == 4 && strcmp(field, "body") == 0, "field");
    ASSERT(check(db) == 0, "existing rows");
    for (int round = 0; round < 14; round++) {
        for (int i = 0; i < 45; i++) ASSERT(step(db) == 0, "write");
        ASSERT(check(db) == 0, "after writes");
        if (round % 3 == 1 && db_compact_supported(db)) {
            size_t before = rows_of(db);
            db->deleted_ratio_threshold = 0.0;
            ASSERT(db_compact(db) == 0 && rows_of(db) < before, "compact renumbers");
            ASSERT(check(db) == 0, "after compaction");
            for (int i = 0; i < 20; i++) ASSERT(step(db) == 0, "write after compaction");
            ASSERT(check(db) == 0, "writes after compaction");
        }
        if (round % 4 == 2) ASSERT(db_save(db, NULL) == 0, "save");
        if (round % 2 == 0) {
            db_close(db);
            db = open_db(type);
            ASSERT(db != NULL && check(db) == 0, "after reopening");
        }
    }
    db_close(db);
    return 0;
}

static int test_kdtree(void) { return follow(GV_INDEX_TYPE_KDTREE); }
static int test_hnsw(void) { return follow(GV_INDEX_TYPE_HNSW); }
static int test_flat(void) { return follow(GV_INDEX_TYPE_FLAT); }
static int test_lsh(void) { return follow(GV_INDEX_TYPE_LSH); }
static int test_rabitq(void) { return follow(GV_INDEX_TYPE_RABITQ); }
static int test_ivfdisk(void) { return follow(GV_INDEX_TYPE_IVFDISK); }
static int test_diskann(void) { return follow(GV_INDEX_TYPE_DISKANN); }

static GV_Database *filled(int n) {
    GV_FTConfig c = config();
    GV_Database *db = open_db(GV_INDEX_TYPE_HNSW);
    if (!db || db_text_enable(db, "body", &c) != 0) return NULL;
    for (int i = 0; i < n; i++)
        if (add(db) != 0) return NULL;
    return db;
}

static int test_stale_file(void) {
    ASSERT(fresh("dbtext_stale") == 0, "dir");
    GV_Database *db = filled(80);
    ASSERT(db && gv_test_file_exists(side(".text")) && db_save(db, NULL) == 0, "settings are stored at once");
    ASSERT(gv_test_copy_file(side(".text"), side(".old")) == 0, "keep");
    for (int i = 0; i < 60; i++) ASSERT(step(db) == 0, "write");
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);
    ASSERT(gv_test_copy_file(side(".old"), side(".text")) == 0, "crash between the snapshot and its text file");
    db = open_db(GV_INDEX_TYPE_HNSW);
    ASSERT(db && check(db) == 0, "stale text file");
    size_t r = live_row(db);
    ASSERT(db_delete_vector_by_index(db, r) == 0 && db_compact(db) == 0 && check(db) == 0, "compaction saves");
    db_close(db);
    db = db_open_mmap(g_path, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db && check(db) == 0, "mapped database");
    db_close(db);

    ASSERT(remove(side(".text")) == 0, "drop");
    db = open_db(GV_INDEX_TYPE_HNSW);
    ASSERT(db && db_text_field(db, (char[8]){0}, 8) == -1, "a database without a text file has no text index");
    GV_FTConfig c = config();
    ASSERT(db_text_enable(db, "body", &c) == 0, "enable");
    db_close(db);
    db = open_db(GV_INDEX_TYPE_HNSW);
    ASSERT(db && check(db) == 0, "settings without documents");
    ASSERT(db_text_disable(db) == 0 && !gv_test_file_exists(side(".text")) && db_text_disable(db) == -1, "disable");
    ASSERT(db_save(db, NULL) == 0 && !gv_test_file_exists(side(".text")), "stays off");
    db_close(db);
    return 0;
}

static int test_damage(void) {
    ASSERT(fresh("dbtext_damage") == 0, "dir");
    GV_Database *db = filled(120);
    ASSERT(db && db_save(db, NULL) == 0, "save");
    db_close(db);
    ASSERT(gv_test_copy_file(side(".text"), side(".good")) == 0, "keep");
    long size = gv_test_file_size(side(".text"));
    int refused = 0;
    for (int i = 0; i < 60; i++) {
        ASSERT(gv_test_copy_file(side(".good"), side(".text")) == 0, "reset");
        int bad = i == 0 ? gv_test_write_file(side(".text"), NULL, 0)
                         : gv_test_flip_byte(side(".text"), (long)rnd((uint32_t)size), 0x10);
        ASSERT(bad == 0, "damage");
        db = open_db(GV_INDEX_TYPE_HNSW);
        ASSERT(db != NULL, "the rows are fine");
        GV_FTResult r[4];
        int n = db_text_search(db, "aaa", 4, NULL, NULL, r);
        if (n < 0) {
            refused++;
            ASSERT(add(db) == 0 && db_save(db, NULL) == 0, "writes go on");
            ASSERT(db_text_search(db, "aaa", 4, NULL, NULL, r) == -1, "still refused");
            GV_FTConfig c = config();
            ASSERT(db_text_enable(db, "body", &c) == 0, "enable again");
        } else {
            ft_free_results(r, (size_t)n);
        }
        ASSERT(check(db) == 0, "right answers");
        db_close(db);
        if (n < 0) {
            db = open_db(GV_INDEX_TYPE_HNSW);
            ASSERT(db && db_save(db, NULL) == 0, "save");
            db_close(db);
            ASSERT(gv_test_copy_file(side(".text"), side(".good")) == 0, "keep");
        }
    }
    ASSERT(refused > 0, "damage was seen");
    return 0;
}

static int test_transactions(void) {
    ASSERT(fresh("dbtext_txn") == 0, "dir");
    float v[DIM];
    GV_Database *db = filled(60);
    ASSERT(db, "open");
    GV_FTResult r[K];
    for (int i = 0; i < 8; i++) {
        size_t row = live_row(db);
        GV_DBTxn *old = db_begin(db), *t = db_begin(db);
        vec(v);
        ASSERT(old && t && db_txn_add_vector(t, v, DIM) == 0 && db_txn_delete(t, row) == 0, "transaction");
        ASSERT(i % 3 == 2 ? db_rollback(t) == 0 : db_commit(t) == 0, "end");
        char q[8];
        for (int w = 0; w < 8 && i % 3 != 2; w++) {
            word(q, w);
            int n = db_text_search(db, q, K, NULL, NULL, r);
            ASSERT(n >= 0, "search");
            for (int j = 0; j < n; j++) ASSERT(r[j].doc_id != row, "a deleted row is not returned");
            ft_free_results(r, (size_t)n);
        }
        if (i == 4) ASSERT(db_save(db, NULL) == 0, "save with a delete not yet collected");
        if (i == 5) {
            (void)db_rollback(old);
            db_close(db);
            db = open_db(GV_INDEX_TYPE_HNSW);
            ASSERT(db && check(db) == 0, "reopen");
            continue;
        }
        (void)db_rollback(old);
    }
    (void)db_txn_gc_auto(db);
    ASSERT(check(db) == 0, "after collection");
    ASSERT(db_compact(db) == 0 && check(db) == 0, "compact");
    db_close(db);
    return 0;
}

static int test_arguments(void) {
    ASSERT(fresh("dbtext_args") == 0, "dir");
    GV_FTResult r[K];
    GV_Database *db = filled(200);
    ASSERT(db, "open");
    ASSERT(db_text_enable(NULL, "body", NULL) == -1 && db_text_enable(db, NULL, NULL) == -1 &&
           db_text_enable(db, "", NULL) == -1, "enable");
    ASSERT(db_text_search(db, NULL, 3, NULL, NULL, r) == -1 && db_text_search(db, "aaa", 0, NULL, NULL, r) == -1 &&
           db_text_search(db, "aaa", 3, NULL, NULL, NULL) == -1 && db_text_search(NULL, "aaa", 3, NULL, NULL, r) == -1, "search");
    ASSERT(db_text_search(db, "aaa", 3, NULL, "tag == ", r) == -1, "bad filter");
    ASSERT(db_text_search(db, "aaa", 3, NULL, "tag == \"none\"", r) == 0, "nothing matches");
    ASSERT(db_text_field(db, (char[4]){0}, 4) == -1, "short buffer");

    GV_TextSearchOptions o;
    text_search_options_init(&o);
    o.prefix = GV_TEXT_PREFIX_LAST;
    int n = db_text_search(db, "aa", K, &o, NULL, r);
    ASSERT(n > 0, "prefix");
    char *h = db_text_highlight(db, r[0].doc_id, "aa", &o, NULL);
    ASSERT(h && strstr(h, "<em>") != NULL, "highlight");
    text_highlight_free(h);
    ft_free_results(r, (size_t)n);
    ASSERT(db_text_highlight(db, 1u << 20, "a", NULL, NULL) == NULL, "no such row");

    GV_IdBitmap *allow = gv_id_bitmap_create();
    for (size_t i = 0; i < 200; i += 2) gv_id_bitmap_add(allow, i);
    o.allow = allow;
    n = db_text_search(db, "aa", K, &o, "tag == \"b\" OR tag == \"c\"", r);
    ASSERT(n > 0, "bitmap and filter");
    for (int i = 0; i < n; i++) {
        const char *tag = metadata_find(soa_storage_get_metadata(db_row_store(db), r[i].doc_id), "tag");
        ASSERT(r[i].doc_id % 2 == 0 && tag && *tag != 'a', "both apply");
    }
    ft_free_results(r, (size_t)n);
    gv_id_bitmap_free(allow);

    ASSERT(db_text_enable(db, "tag", NULL) == 0 && db_text_search(db, "b", K, NULL, NULL, r) > 0, "another field");
    ASSERT(db_text_enable(db, "body", &(GV_FTConfig){.language = GV_LANG_ENGLISH, .enable_phrase_match = 1, .block_size = 128}) == 0, "back");

    char copy[640], ctext[660];
    snprintf(copy, sizeof(copy), "%s.copy", g_path);
    snprintf(ctext, sizeof(ctext), "%s.text", copy);
    ASSERT(db_save(db, copy) == 0, "save elsewhere");
    GV_Database *other = db_open(copy, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(other && check(other) == 0, "the copy has the text index");
    ASSERT(db_text_disable(other) == 0, "disable");
    ASSERT(gv_test_copy_file(side(".text"), ctext) == 0 && db_save(other, NULL) == 0 && !gv_test_file_exists(ctext),
           "a leftover text file is not adopted");
    db_close(other);
    db_close(db);

    db = db_open(NULL, DIM, GV_INDEX_TYPE_IVFFLAT);
    ASSERT(db && db_text_enable(db, "body", NULL) == -1, "index without rows");
    db_close(db);
    db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    GV_FTConfig c = config();
    ASSERT(db && db_text_enable(db, "body", &c) == 0, "in memory");
    for (int i = 0; i < 100; i++) ASSERT(add(db) == 0, "add");
    ASSERT(db_delete_vector_by_index(db, 3) == 0 && db_compact(db) == 0 && check(db) == 0, "in memory");
    db_close(db);
    return 0;
}

static int test_sparse_rows(void) {
    float v[DIM];
    const char *key = "body", *val = "needle";
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    GV_FTConfig c = config();
    ASSERT(db && db_text_enable(db, "body", &c) == 0, "open");
    for (int i = 0; i < 30000; i++) {
        vec(v);
        ASSERT((i % 7000 == 6999 ? db_add_vector_with_rich_metadata(db, v, DIM, &key, &val, 1) : db_add_vector(db, v, DIM)) == 0, "add");
    }
    GV_FTResult r[K];
    ASSERT(db_text_search(db, "needle", K, NULL, NULL, r) == 4 && r[0].doc_id == 6999 && r[3].doc_id == 27999, "rows");
    for (size_t i = 0; i < 5000; i++) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
    ASSERT(db_compact(db) == 0, "compact");
    ASSERT(db_text_search(db, "needle", K, NULL, NULL, r) == 4 && r[0].doc_id == 1999 && r[3].doc_id == 22999, "moved");
    db_close(db);
    return 0;
}

typedef struct {
    GV_Database *db;
    int stop, bad;
    uint32_t seed;
} Shared;

static void *reader(void *arg) {
    Shared *s = arg;
    uint32_t seed = __atomic_add_fetch(&s->seed, 77, __ATOMIC_RELAXED);
    while (!__atomic_load_n(&s->stop, __ATOMIC_ACQUIRE)) {
        GV_FTResult r[10];
        char q[8];
        word(q, (int)(gv_xorshift32(&seed) % 10));
        int n = db_text_search(s->db, q, 10, NULL, seed & 1 ? "tag == \"a\"" : NULL, r);
        if (n < 0) __atomic_store_n(&s->bad, 1, __ATOMIC_RELEASE);
        else ft_free_results(r, (size_t)n);
    }
    return NULL;
}

static int test_threads(void) {
    ASSERT(fresh("dbtext_threads") == 0, "dir");
    Shared s = {.db = filled(100), .seed = 5};
    pthread_t t[3];
    ASSERT(s.db, "open");
    for (int i = 0; i < 3; i++) ASSERT(pthread_create(&t[i], NULL, reader, &s) == 0, "thread");
    int rc = 0;
    for (int i = 0; i < 400 && rc == 0; i++) {
        rc = step(s.db);
        if (i % 100 == 50) rc |= db_compact(s.db);
        if (i % 100 == 80) rc |= db_save(s.db, NULL);
    }
    __atomic_store_n(&s.stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 3; i++) pthread_join(t[i], NULL);
    ASSERT(rc == 0 && !s.bad && check(s.db) == 0, "concurrent use");
    db_close(s.db);
    return 0;
}

int main(int argc, char **argv) {
    struct { const char *name; int (*fn)(void); } tests[] = {
        {"kdtree", test_kdtree}, {"hnsw", test_hnsw}, {"flat", test_flat}, {"lsh", test_lsh}, {"rabitq", test_rabitq},
        {"ivfdisk", test_ivfdisk}, {"diskann", test_diskann}, {"stale_file", test_stale_file}, {"damage", test_damage},
        {"transactions", test_transactions}, {"arguments", test_arguments}, {"sparse_rows", test_sparse_rows},
        {"threads", test_threads},
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        if (argc > 1 && strcmp(argv[1], tests[i].name) != 0) continue;
        int rc = tests[i].fn();
        printf("%-14s %s\n", tests[i].name, rc == 0 ? "ok" : "FAILED");
        fflush(stdout);
        bad |= rc != 0;
    }
    return bad;
}
