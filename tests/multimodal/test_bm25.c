#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "multimodal/bm25.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_config_defaults(void) {
    GV_BM25Config config;
    bm25_config_init(&config);
    ASSERT(config.k1 > 1.19 && config.k1 < 1.21, "k1 should default to ~1.2");
    ASSERT(config.b > 0.74 && config.b < 0.76, "b should default to ~0.75");
    return 0;
}

static int test_create_destroy(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "bm25_create(NULL) should succeed");
    bm25_destroy(idx);
    bm25_destroy(NULL);
    return 0;
}

static int test_add_and_search(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    int rc = bm25_add_document(idx, 0, "the quick brown fox jumps over the lazy dog");
    ASSERT(rc == 0, "add doc 0 should succeed");
    rc = bm25_add_document(idx, 1, "a fast brown fox leaps over a sleepy hound");
    ASSERT(rc == 0, "add doc 1 should succeed");
    rc = bm25_add_document(idx, 2, "the cat sat on the mat");
    ASSERT(rc == 0, "add doc 2 should succeed");

    GV_BM25Result results[3];
    int n = bm25_search(idx, "brown fox", 3, results);
    ASSERT(n >= 1, "search for 'brown fox' should find at least 1 result");
    /* The top result should be doc 0 or 1 (both contain "brown fox") */
    ASSERT(results[0].doc_id == 0 || results[0].doc_id == 1,
           "top result should be doc 0 or 1");
    ASSERT(results[0].score > 0.0, "top result score should be positive");

    bm25_destroy(idx);
    return 0;
}

static int test_remove_document(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    bm25_add_document(idx, 0, "alpha beta gamma");
    bm25_add_document(idx, 1, "delta epsilon zeta");

    ASSERT(bm25_has_document(idx, 0) == 1, "doc 0 should exist");
    int rc = bm25_remove_document(idx, 0);
    ASSERT(rc == 0, "remove doc 0 should succeed");
    ASSERT(bm25_has_document(idx, 0) == 0, "doc 0 should be gone");

    rc = bm25_remove_document(idx, 99);
    ASSERT(rc == -1, "removing non-existent doc should return -1");

    bm25_destroy(idx);
    return 0;
}

static int test_update_document(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    bm25_add_document(idx, 0, "hello world");
    int rc = bm25_update_document(idx, 0, "goodbye universe");
    ASSERT(rc == 0, "update should succeed");

    GV_BM25Result results[1];
    int n = bm25_search(idx, "goodbye", 1, results);
    ASSERT(n >= 1, "search for 'goodbye' should find updated doc");
    ASSERT(results[0].doc_id == 0, "updated doc should be doc 0");

    bm25_destroy(idx);
    return 0;
}

static int test_stats(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    bm25_add_document(idx, 0, "one two three");
    bm25_add_document(idx, 1, "four five six");

    GV_BM25Stats stats;
    int rc = bm25_get_stats(idx, &stats);
    ASSERT(rc == 0, "get_stats should succeed");
    ASSERT(stats.total_documents == 2, "should have 2 documents");
    ASSERT(stats.total_terms > 0, "should have some terms");
    ASSERT(stats.avg_document_length > 0.0, "avg doc length should be positive");

    bm25_destroy(idx);
    return 0;
}

static int test_doc_freq_and_has_document(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    bm25_add_document(idx, 0, "apple banana cherry");
    bm25_add_document(idx, 1, "banana cherry date");
    bm25_add_document(idx, 2, "cherry date elderberry");

    size_t freq = bm25_get_doc_freq(idx, "cherry");
    ASSERT(freq == 3, "cherry should appear in 3 docs");

    freq = bm25_get_doc_freq(idx, "apple");
    ASSERT(freq == 1, "apple should appear in 1 doc");

    freq = bm25_get_doc_freq(idx, "zzzzz");
    ASSERT(freq == 0, "non-existent term should have freq 0");

    ASSERT(bm25_has_document(idx, 2) == 1, "doc 2 should exist");
    ASSERT(bm25_has_document(idx, 99) == 0, "doc 99 should not exist");

    bm25_destroy(idx);
    return 0;
}

static int test_score_document(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    bm25_add_document(idx, 0, "machine learning deep neural network");
    bm25_add_document(idx, 1, "cooking recipes for dinner");

    double score0 = 0.0, score1 = 0.0;
    int rc = bm25_score_document(idx, 0, "machine learning", &score0);
    ASSERT(rc == 0, "score_document for doc 0 should succeed");
    rc = bm25_score_document(idx, 1, "machine learning", &score1);
    ASSERT(rc == 0, "score_document for doc 1 should succeed");

    ASSERT(score0 > score1, "doc 0 should score higher for 'machine learning'");

    bm25_destroy(idx);
    return 0;
}

static int test_save_load_roundtrip(void) {
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create");
    ASSERT(bm25_add_document(idx, 3, "red apple pie") == 0, "add 3");
    ASSERT(bm25_add_document(idx, 9, "green apple tart apple") == 0, "add 9");
    ASSERT(bm25_add_document(idx, 5, "blue sky") == 0, "add 5");
    ASSERT(bm25_remove_document(idx, 5) == 0, "remove 5");
    ASSERT(bm25_get_doc_freq(idx, "sky") == 0, "removed-only term has no postings");

    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_bm25_v2", ".bm25") == 0, "temp path");
    ASSERT(bm25_save(idx, path) == 0, "save");
    GV_BM25Index *loaded = bm25_load(path);
    remove(path);
    ASSERT(loaded != NULL, "load v2");

    GV_BM25Result a[4], b[4];
    int na = bm25_search(idx, "apple", 4, a);
    int nb = bm25_search(loaded, "apple", 4, b);
    ASSERT(na == 2 && nb == 2, "both find two apple docs");
    for (int i = 0; i < na; i++) {
        ASSERT(a[i].doc_id == b[i].doc_id, "same ranking after load");
        ASSERT(a[i].score - b[i].score < 1e-9 && b[i].score - a[i].score < 1e-9, "same scores after load");
    }
    ASSERT(bm25_has_document(loaded, 5) == 0, "removed doc stays removed");

    bm25_destroy(loaded);
    bm25_destroy(idx);
    return 0;
}

static int test_load_native_v1(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_bm25_v1", ".bm25") == 0, "temp path");
    FILE *fp = fopen(path, "wb");
    ASSERT(fp != NULL, "open v1 file");
    uint32_t version = 1;
    double k1 = 1.2, b = 0.75;
    size_t hdr[3] = { 2, 1, 5 };
    size_t docs[5] = { 7, 2, 8, 3, SIZE_MAX };
    size_t term_len = 4, pcount = 2, postings[4] = { 8, 1, 7, 1 }, end = 0;
    fwrite("GV_BM25", 1, 7, fp);
    fwrite(&version, sizeof(version), 1, fp);
    fwrite(&k1, sizeof(k1), 1, fp);
    fwrite(&b, sizeof(b), 1, fp);
    fwrite(hdr, sizeof(size_t), 3, fp);
    fwrite(docs, sizeof(size_t), 5, fp);
    fwrite(&term_len, sizeof(term_len), 1, fp);
    fwrite("kiwi", 1, 4, fp);
    fwrite(&pcount, sizeof(pcount), 1, fp);
    fwrite(postings, sizeof(size_t), 4, fp);
    fwrite(&end, sizeof(end), 1, fp);
    fclose(fp);

    GV_BM25Index *idx = bm25_load(path);
    remove(path);
    ASSERT(idx != NULL, "v1 native file still loads");
    ASSERT(bm25_has_document(idx, 7) && bm25_has_document(idx, 8), "v1 docs present");
    ASSERT(bm25_get_doc_freq(idx, "kiwi") == 2, "v1 postings present");
    GV_BM25Result r[2];
    ASSERT(bm25_search(idx, "kiwi", 2, r) == 2 && r[0].doc_id == 7, "shorter doc ranks first");
    bm25_destroy(idx);
    return 0;
}

static int test_save_load_dense_ids(void) {
    static const char *words[] = {"alpha", "beta", "gamma", "delta", "omega"};
    GV_BM25Index *idx = bm25_create(NULL);
    ASSERT(idx != NULL, "create");
    char text[128];
    for (size_t d = 0; d < 64; d++) {
        snprintf(text, sizeof(text), "%s %s %s", words[d % 5], words[(d * 3) % 5], d % 2 ? "odd" : "even");
        ASSERT(bm25_add_document(idx, d, text) == 0, "add");
    }
    ASSERT(bm25_remove_document(idx, 10) == 0, "remove 10");

    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_bm25_dense", ".bm25") == 0, "temp path");
    ASSERT(bm25_save(idx, path) == 0, "save");
    GV_BM25Index *loaded = bm25_load(path);
    remove(path);
    ASSERT(loaded != NULL, "load");

    static const char *queries[] = {"alpha", "beta odd", "omega even", "gamma delta"};
    for (size_t q = 0; q < 4; q++) {
        GV_BM25Result a[8], b[8];
        int na = bm25_search(idx, queries[q], 8, a);
        int nb = bm25_search(loaded, queries[q], 8, b);
        ASSERT(na > 0 && na == nb, "same hit count after load");
        for (int i = 0; i < na; i++) {
            ASSERT(a[i].doc_id == b[i].doc_id, "same ranking after load");
            ASSERT(a[i].score - b[i].score < 1e-9 && b[i].score - a[i].score < 1e-9, "same scores after load");
        }
    }
    ASSERT(bm25_remove_document(loaded, 20) == 0, "remove after load");
    ASSERT(bm25_get_doc_freq(loaded, "even") == bm25_get_doc_freq(idx, "even") - 1, "postings unlinked");
    ASSERT(bm25_has_document(loaded, 10) == 0, "removed doc stays removed");

    bm25_destroy(loaded);
    bm25_destroy(idx);
    return 0;
}

static int test_load_rejects_duplicate_posting(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_bm25_dup", ".bm25") == 0, "temp path");
    FILE *fp = fopen(path, "wb");
    ASSERT(fp != NULL, "open v1 file");
    uint32_t version = 1;
    double k1 = 1.2, b = 0.75;
    size_t hdr[3] = { 2, 1, 4 };
    size_t docs[5] = { 0, 2, 1, 2, SIZE_MAX };
    size_t term_len = 4, pcount = 2, postings[4] = { 1, 1, 1, 1 }, end = 0;
    fwrite("GV_BM25", 1, 7, fp);
    fwrite(&version, sizeof(version), 1, fp);
    fwrite(&k1, sizeof(k1), 1, fp);
    fwrite(&b, sizeof(b), 1, fp);
    fwrite(hdr, sizeof(size_t), 3, fp);
    fwrite(docs, sizeof(size_t), 5, fp);
    fwrite(&term_len, sizeof(term_len), 1, fp);
    fwrite("kiwi", 1, 4, fp);
    fwrite(&pcount, sizeof(pcount), 1, fp);
    fwrite(postings, sizeof(size_t), 4, fp);
    fwrite(&end, sizeof(end), 1, fp);
    fclose(fp);

    GV_BM25Index *idx = bm25_load(path);
    remove(path);
    ASSERT(idx == NULL, "duplicate posting is rejected");
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing BM25 config defaults...",            test_config_defaults},
        {"Testing BM25 create/destroy...",             test_create_destroy},
        {"Testing BM25 add and search...",             test_add_and_search},
        {"Testing BM25 remove document...",            test_remove_document},
        {"Testing BM25 update document...",            test_update_document},
        {"Testing BM25 stats...",                      test_stats},
        {"Testing BM25 doc freq and has_document...",  test_doc_freq_and_has_document},
        {"Testing BM25 score_document...",             test_score_document},
        {"Testing BM25 save/load v2...",               test_save_load_roundtrip},
        {"Testing BM25 load native v1...",             test_load_native_v1},
        {"Testing BM25 save/load dense ids...",        test_save_load_dense_ids},
        {"Testing BM25 load rejects duplicates...",    test_load_rejects_duplicate_posting},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
