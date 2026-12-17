#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "multimodal/fulltext.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_config_init(void) {
    GV_FTConfig config;
    memset(&config, 0xFF, sizeof(config));
    ft_config_init(&config);

    ASSERT(config.language == GV_LANG_ENGLISH, "default language should be ENGLISH");
    ASSERT(config.enable_stemming == 1, "stemming should be enabled by default");
    ASSERT(config.enable_phrase_match == 1, "phrase match should be enabled by default");
    ASSERT(config.use_blockmax_wand == 1, "blockmax WAND should be enabled by default");
    ASSERT(config.block_size == 128, "default block size should be 128");

    return 0;
}

static int test_create_destroy(void) {
    GV_FTConfig config;
    ft_config_init(&config);

    GV_FTIndex *idx = ft_create(&config);
    ASSERT(idx != NULL, "ft_create should return non-NULL");
    ASSERT(ft_doc_count(idx) == 0, "new index should have doc count 0");

    ft_destroy(idx);
    ft_destroy(NULL);

    GV_FTIndex *idx2 = ft_create(NULL);
    ASSERT(idx2 != NULL, "ft_create(NULL) should use defaults and succeed");
    ft_destroy(idx2);

    return 0;
}

static int test_add_and_search(void) {
    GV_FTConfig config;
    ft_config_init(&config);

    GV_FTIndex *idx = ft_create(&config);
    ASSERT(idx != NULL, "create should succeed");

    int rc;
    rc = ft_add_document(idx, 0, "The quick brown fox jumps over the lazy dog");
    ASSERT(rc == 0, "add document 0 should succeed");

    rc = ft_add_document(idx, 1, "A fast brown fox leaps over a sleepy canine");
    ASSERT(rc == 0, "add document 1 should succeed");

    rc = ft_add_document(idx, 2, "The weather forecast predicts rain tomorrow");
    ASSERT(rc == 0, "add document 2 should succeed");

    ASSERT(ft_doc_count(idx) == 3, "doc count should be 3");

    GV_FTResult results[10];
    int n = ft_search(idx, "brown fox", 10, results);
    ASSERT(n >= 1, "search for 'brown fox' should return at least 1 result");
    ASSERT(n <= 3, "search should return at most 3 results");

    if (n > 0) {
        ft_free_results(results, (size_t)n);
    }

    ft_destroy(idx);
    return 0;
}

static int test_phrase_search(void) {
    GV_FTConfig config;
    ft_config_init(&config);
    config.enable_phrase_match = 1;

    GV_FTIndex *idx = ft_create(&config);
    ASSERT(idx != NULL, "create should succeed");

    ft_add_document(idx, 0, "The quick brown fox jumps over the lazy dog");
    ft_add_document(idx, 1, "Brown quick fox is not the same phrase order");

    GV_FTResult results[10];
    int n = ft_search_phrase(idx, "quick brown fox", 10, results);
    ASSERT(n == 1 && results[0].doc_id == 0, "only the in-order document matches");
    ft_free_results(results, (size_t)n);

    ft_add_document(idx, 2, "bank of england");
    ft_add_document(idx, 3, "bank england of");
    n = ft_search_phrase(idx, "bank of england", 10, results);
    ASSERT(n == 1 && results[0].doc_id == 2, "a stopword inside the phrase keeps its slot");
    ft_free_results(results, (size_t)n);

    ft_destroy(idx);
    return 0;
}

static int test_remove_document(void) {
    GV_FTConfig config;
    ft_config_init(&config);

    GV_FTIndex *idx = ft_create(&config);
    ASSERT(idx != NULL, "create should succeed");

    ft_add_document(idx, 0, "Hello world");
    ft_add_document(idx, 1, "Goodbye world");
    ASSERT(ft_doc_count(idx) == 2, "doc count should be 2");

    int rc = ft_remove_document(idx, 0);
    ASSERT(rc == 0, "remove document 0 should succeed");
    ASSERT(ft_doc_count(idx) == 1, "doc count should be 1 after remove");

    rc = ft_remove_document(idx, 99);
    ASSERT(rc == -1, "remove non-existent document should return -1");

    ft_destroy(idx);
    return 0;
}

static int test_stem(void) {
    char output[128];

    int rc = ft_stem("running", GV_LANG_ENGLISH, output, sizeof(output));
    ASSERT(rc == 0, "stem 'running' should succeed");
    /* Porter stemmer: "running" -> "run" */
    ASSERT(strlen(output) > 0, "stemmed word should not be empty");

    rc = ft_stem("jumps", GV_LANG_ENGLISH, output, sizeof(output));
    ASSERT(rc == 0, "stem 'jumps' should succeed");
    ASSERT(strlen(output) > 0, "stemmed word should not be empty");

    rc = ft_stem("internationalization", GV_LANG_ENGLISH, output, 2);
    ASSERT(rc == -1, "stem with tiny buffer should return -1");

    return 0;
}

static int test_search_empty(void) {
    GV_FTIndex *idx = ft_create(NULL);
    ASSERT(idx != NULL, "create should succeed");

    GV_FTResult results[5];
    int n = ft_search(idx, "anything", 5, results);
    ASSERT(n == 0, "search on empty index should return 0 results");

    ft_destroy(idx);
    return 0;
}

static int test_language_config(void) {
    GV_FTConfig config;
    ft_config_init(&config);
    config.language = GV_LANG_GERMAN;

    GV_FTIndex *idx = ft_create(&config);
    ASSERT(idx != NULL, "create with GERMAN language should succeed");

    int rc = ft_add_document(idx, 0, "Der schnelle braune Fuchs springt ueber den faulen Hund");
    ASSERT(rc == 0, "add German document should succeed");
    ASSERT(ft_doc_count(idx) == 1, "doc count should be 1");

    ft_destroy(idx);
    return 0;
}

static unsigned ft_test_rng(unsigned *state) {
    *state = *state * 1103515245u + 12345u;
    return (*state >> 16) & 0x7fff;
}

/** @brief Fill @p buf with a random document of skewed terms drawn from a 40-word vocabulary. */
static void ft_test_random_text(unsigned *state, char *buf, size_t size) {
    size_t len = 1 + ft_test_rng(state) % 40, off = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < len && off + 8 < size; i++) {
        unsigned r = ft_test_rng(state) % 40;
        unsigned w = (r * r) / 40;
        off += (size_t)snprintf(buf + off, size - off, "zq%c%c ", 'a' + (int)(w / 26), 'a' + (int)(w % 26));
    }
}

/** @brief Whether two result lists hold the same scores rank by rank. */
static int ft_test_same_scores(const GV_FTResult *a, int na, const GV_FTResult *b, int nb) {
    if (na != nb) return 0;
    for (int i = 0; i < na; i++) {
        float tol = 1e-4f * (fabsf(a[i].score) + 1.0f);
        if (fabsf(a[i].score - b[i].score) > tol) return 0;
    }
    return 1;
}

static int test_blockmax_wand_matches_exhaustive(void) {
    GV_FTConfig cw, cn;
    ft_config_init(&cw);
    cw.enable_stemming = 0;
    cw.enable_phrase_match = 0;
    cw.block_size = 4;
    cn = cw;
    cn.use_blockmax_wand = 0;
    GV_FTIndex *wand = ft_create(&cw);
    GV_FTIndex *naive = ft_create(&cn);
    ASSERT(wand && naive, "create both indexes");

    unsigned state = 12345u;
    char text[512];
    for (size_t d = 0; d < 800; d++) {
        ft_test_random_text(&state, text, sizeof(text));
        size_t id = (d * 7919u) % 100003u;
        ASSERT(ft_add_document(wand, id, text) == 0, "add to wand index");
        ASSERT(ft_add_document(naive, id, text) == 0, "add to naive index");
    }
    for (size_t d = 0; d < 800; d += 7) {
        size_t id = (d * 7919u) % 100003u;
        ft_remove_document(wand, id);
        ft_remove_document(naive, id);
    }

    GV_FTResult rw[20], rn[20];
    for (int q = 0; q < 200; q++) {
        char query[128];
        size_t nt = 1 + ft_test_rng(&state) % 4, off = 0;
        for (size_t t = 0; t < nt; t++) {
            unsigned r = ft_test_rng(&state) % 40;
            unsigned w = (r * r) / 40;
            off += (size_t)snprintf(query + off, sizeof(query) - off, "zq%c%c ",
                                    'a' + (int)(w / 26), 'a' + (int)(w % 26));
        }
        size_t k = 1 + ft_test_rng(&state) % 20;
        int nw = ft_search(wand, query, k, rw);
        int nn = ft_search(naive, query, k, rn);
        ASSERT(nw >= 0 && nn >= 0, "searches succeed");
        ASSERT(ft_test_same_scores(rw, nw, rn, nn), "BlockMax WAND top-k must equal exhaustive top-k");
    }

    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_ft_wand", ".ft") == 0, "temp path");
    ASSERT(ft_save(wand, path) == 0, "save");
    GV_FTIndex *loaded = ft_load(path);
    remove(path);
    ASSERT(loaded != NULL, "load");
    ASSERT(ft_doc_count(loaded) == ft_doc_count(wand), "loaded doc count");
    int nw = ft_search(wand, "zqaa zqab zqbc", 10, rw);
    int nl = ft_search(loaded, "zqaa zqab zqbc", 10, rn);
    ASSERT(ft_test_same_scores(rw, nw, rn, nl), "loaded index returns the same top-k");

    ft_destroy(loaded);
    ft_destroy(wand);
    ft_destroy(naive);
    return 0;
}

static int test_remove_frees_terms(void) {
    GV_FTIndex *idx = ft_create(NULL);
    ASSERT(idx != NULL, "create");
    ASSERT(ft_add_document(idx, 1, "unicorn rainbow") == 0, "add");
    ASSERT(ft_remove_document(idx, 1) == 0, "remove");
    GV_FTResult r[2];
    ASSERT(ft_search(idx, "unicorn", 2, r) == 0, "removed term finds nothing");
    ASSERT(ft_add_document(idx, 2, "unicorn") == 0, "re-add after term list was freed");
    ASSERT(ft_search(idx, "unicorn", 2, r) == 1 && r[0].doc_id == 2, "re-added term is searchable");
    ft_destroy(idx);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing fulltext config init...", test_config_init},
        {"Testing fulltext create/destroy...", test_create_destroy},
        {"Testing fulltext add and search...", test_add_and_search},
        {"Testing fulltext phrase search...", test_phrase_search},
        {"Testing fulltext remove document...", test_remove_document},
        {"Testing fulltext stemming...", test_stem},
        {"Testing fulltext search empty...", test_search_empty},
        {"Testing fulltext language config...", test_language_config},
        {"Testing fulltext BlockMax WAND vs exhaustive...", test_blockmax_wand_matches_exhaustive},
        {"Testing fulltext remove frees terms...", test_remove_frees_terms},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
