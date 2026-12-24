/**
 * @file bm25.c
 * @brief BM25 full-text search implementation.
 */

#include "multimodal/bm25.h"
#include "core/atomic_file.h"
#include "core/bufread.h"
#include "core/memory.h"
#include "core/utils.h"
#include "multimodal/text_index.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BM25_MAGIC "GV_BM25"
#define BM25_VERSION_NATIVE 1
#define BM25_VERSION_STREAM 2
#define BM25_VERSION_PAGED 3
#define BM25_VERSION 4

void bm25_config_init(GV_BM25Config *config) {
    if (!config) return;
    config->k1 = 1.2;
    config->b = 0.75;
    tokenizer_config_init(&config->tokenizer);
}

GV_BM25Index *bm25_create(const GV_BM25Config *config) { return gv_text_create(config, 0); }

/** @brief tokenizer_analyze sink appending to a GV_TextTokens. */
static int bm25_token(void *ctx, const char *word, size_t len, size_t position, size_t start, size_t end) {
    (void)len;
    return gv_text_tokens_add(ctx, word, word, position, start, end);
}

/** @brief Split @p text into the words of index @p owner; 0 or -1. */
static int bm25_analyze(const void *owner, const char *text, GV_TextTokens *out) {
    const GV_BM25Index *index = owner;
    return tokenizer_analyze(&index->config.tokenizer, text, 0, NULL, NULL, bm25_token, out);
}

int bm25_add_document(GV_BM25Index *index, size_t doc_id, const char *text) {
    if (!index || !text) return -1;
    GV_TextTokens tokens = {0};
    int rc = bm25_analyze(index, text, &tokens) == 0 ? gv_text_put_tokens(index, doc_id, &tokens) : -1;
    gv_text_tokens_free(&tokens);
    return rc;
}

int bm25_add_document_terms(GV_BM25Index *index, size_t doc_id, const char **terms, size_t term_count) {
    if (!index || !terms || term_count == 0) return -1;
    GV_TextWord *words = gv_alloc(term_count * sizeof(*words));
    if (!words) return -1;
    int rc = 0;
    for (size_t i = 0; i < term_count; i++) {
        words[i] = (GV_TextWord){terms[i], i};
        if (!terms[i]) rc = -1;
    }
    if (rc == 0) rc = gv_text_put(index, doc_id, words, term_count);
    gv_free(words);
    return rc;
}

int bm25_update_document(GV_BM25Index *index, size_t doc_id, const char *text) {
    return bm25_add_document(index, doc_id, text);
}

/** @brief Clauses of @p query; the caller frees @p tokens and *@p clauses in any case. 0 or -1. */
static int bm25_parse(const GV_BM25Index *index, const char *query, const GV_TextSearchOptions *opts, GV_TextTokens *tokens,
                      GV_TextClause **clauses, size_t *n) {
    *tokens = (GV_TextTokens){0};
    *clauses = NULL;
    return bm25_analyze(index, query, tokens) == 0 ? gv_text_clauses(tokens, query, opts, clauses, n) : -1;
}

int bm25_search_opts(GV_BM25Index *index, const char *query, size_t k, const GV_TextSearchOptions *opts,
                     GV_BM25Result *results) {
    if (!index || !query || !results || k == 0) return -1;
    GV_TextTokens tokens;
    GV_TextClause *clauses;
    GV_TextLimits limits = {opts ? opts->allow : NULL, opts ? opts->max_expansions : 0, 0};
    size_t n;
    int rc = bm25_parse(index, query, opts, &tokens, &clauses, &n);
    if (rc == 0) rc = n > 0 ? gv_text_search(index, clauses, n, k, &limits, results) : -1;
    gv_free(clauses);
    gv_text_tokens_free(&tokens);
    return rc;
}

int bm25_search(GV_BM25Index *index, const char *query, size_t k, GV_BM25Result *results) {
    return bm25_search_opts(index, query, k, NULL, results);
}

int bm25_search_terms(GV_BM25Index *index, const char **terms, size_t term_count, size_t k, GV_BM25Result *results) {
    if (!index || !terms || term_count == 0 || !results || k == 0) return -1;
    GV_TextClause *clauses = gv_calloc(term_count, sizeof(*clauses));
    GV_TextLimits limits = {0};
    size_t n = 0;
    if (!clauses) return -1;
    for (size_t i = 0; i < term_count; i++)
        if (terms[i]) clauses[n++].text = terms[i];
    int rc = gv_text_search(index, clauses, n, k, &limits, results);
    gv_free(clauses);
    return rc;
}

int bm25_score_document(GV_BM25Index *index, size_t doc_id, const char *query, double *score) {
    if (!index || !query || !score) return -1;
    GV_TextTokens tokens;
    GV_TextClause *clauses;
    size_t n;
    int rc = bm25_parse(index, query, NULL, &tokens, &clauses, &n);
    if (rc == 0) rc = gv_text_score(index, clauses, n, doc_id, score);
    gv_free(clauses);
    gv_text_tokens_free(&tokens);
    return rc;
}

char *bm25_highlight(const GV_BM25Index *index, const char *query, const char *text,
                     const GV_TextSearchOptions *search, const GV_TextHighlightOptions *opts) {
    return index && query && text ? gv_text_highlight(index, bm25_analyze, query, text, search, opts) : NULL;
}

int bm25_get_stats(const GV_BM25Index *index, GV_BM25Stats *stats) {
    if (!index || !stats) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    stats->total_documents = index->live_docs;
    stats->total_terms = index->live_terms;
    stats->total_postings = index->postings;
    stats->avg_document_length = index->live_docs > 0 ? (double)index->total_len / (double)index->live_docs : 0.0;
    stats->memory_bytes = gv_text_memory(index);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return 0;
}

size_t bm25_get_doc_freq(const GV_BM25Index *index, const char *term) {
    if (!index || !term) return 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    uint32_t id = gv_text_term_id(index, term);
    size_t freq = id == GV_TEXT_NO_TERM ? 0 : gv_text_term_df(index, id);
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return freq;
}

int bm25_has_document(const GV_BM25Index *index, size_t doc_id) {
    if (!index) return 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int exists = gv_text_doc(index, doc_id) != GV_TEXT_ABSENT;
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return exists;
}

int bm25_save(const GV_BM25Index *index, const char *filepath) {
    if (!index || !filepath) return -1;
    GV_AtomicFile af;
    GV_TextFileInfo info = {.magic = BM25_MAGIC, .version = BM25_VERSION};
    FILE *fp = gv_atomic_open(&af, filepath);
    if (!fp) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int ok = gv_text_write(index, fp, &info) == 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return gv_atomic_commit(&af, ok);
}

enum {
    BM25_V3_HEAD = 1,
    BM25_V3_TERMS,      /**< Per term: u32 hash, u32 0; u64 name offset, first posting, posting count. */
    BM25_V3_NAMES = 4,
    BM25_V3_DOCS,       /**< Per document: u64 id, length, unused here; one extra record ends the list. */
    BM25_V3_POSTINGS = 7 /**< u64 document id, u32 count, u32 length. */
};

/** @brief Convert the format v3 file in @p fp; NULL when damaged. */
static GV_BM25Index *bm25_load_v3(FILE *fp, const char *path) {
    GV_PageFile *pf = gv_pf_open(fp, path);
    GV_BM25Index *index = NULL;
    const void *sec;
    if (!pf || gv_pf_verify_all(pf) != 0 || gv_pf_load(pf, BM25_V3_HEAD, 59, &sec) != 0) goto fail;
    const uint8_t *head = sec, *terms, *docs, *posts;
    const char *names;
    uint64_t n_docs = gv_get_u64(head + 27), n_terms = gv_get_u64(head + 35), n_posts = gv_get_u64(head + 51), len, at = 0;
    GV_BM25Config config;
    bm25_config_init(&config);
    memcpy(&config.k1, head + 11, 8);
    memcpy(&config.b, head + 19, 8);
    if (n_docs >= UINT32_MAX || n_terms >= UINT32_MAX || n_posts > UINT64_MAX / 16 ||
        gv_pf_load(pf, BM25_V3_TERMS, n_terms * 32, &sec) != 0)
        goto fail;
    terms = sec;
    if (gv_pf_load(pf, BM25_V3_DOCS, (n_docs + 1) * 24, &sec) != 0) goto fail;
    docs = sec;
    if (gv_pf_load(pf, BM25_V3_POSTINGS, n_posts * 16, &sec) != 0) goto fail;
    posts = sec;
    names = gv_pf_section(pf, BM25_V3_NAMES, &len, NULL, 1);
    if (!names || len == 0 || names[len - 1] != '\0' || !(index = bm25_create(&config))) goto fail;
    for (uint64_t i = 0; i < n_docs; i++)
        if (gv_text_load_doc(index, gv_get_u64(docs + i * 24), gv_get_u64(docs + i * 24 + 8)) != 0) goto fail;
    if (index->total_len != gv_get_u64(head + 43)) goto fail;
    for (uint64_t i = 0; i < n_terms; i++) {
        const uint8_t *r = terms + i * 32;
        uint64_t name = gv_get_u64(r + 8), count = gv_get_u64(r + 24);
        GV_TextTerm *t = name < len && gv_get_u64(r + 16) == at && count <= n_posts - at
                       ? gv_text_term_make(index, names + name) : NULL;
        if (!t || t->pl.count != 0) goto fail;
        for (uint64_t end = at + count; at < end; at++)
            if (gv_text_load_posting(index, t, gv_get_u64(posts + at * 16), gv_get_u32(posts + at * 16 + 8), NULL, 0) != 0)
                goto fail;
    }
    if (at != n_posts || gv_text_build_forward(index) != 0) goto fail;
    gv_pf_unref(pf);
    return index;
fail:
    bm25_destroy(index);
    gv_pf_unref(pf);
    return NULL;
}

/** @brief Read one size field: native size_t in v1 files, little-endian u64 in v2. */
static int bm25_read_size(GV_BufReader *r, uint32_t version, uint64_t *out) {
    if (version == BM25_VERSION_NATIVE) {
        size_t v;
        if (gv_br_bytes(r, &v, sizeof(v)) != 0) return -1;
        *out = v == SIZE_MAX ? UINT64_MAX : (uint64_t)v;
        return 0;
    }
    return gv_br_u64(r, out);
}

/** @brief Read a double: native in v1 files, little-endian in v2. */
static int bm25_read_double(FILE *fp, uint32_t version, double *out) {
    if (version == BM25_VERSION_NATIVE) return fread(out, sizeof(*out), 1, fp) == 1 ? 0 : -1;
    return read_f64(fp, out);
}

/** @brief Read the documents of a v1 or v2 file into the empty @p index; 0, or -1 when short or corrupt. */
static int bm25_read_docs(GV_BM25Index *index, GV_BufReader *r, uint32_t version) {
    uint64_t docs, terms, total_len;
    if (bm25_read_size(r, version, &docs) != 0 || bm25_read_size(r, version, &terms) != 0 ||
        bm25_read_size(r, version, &total_len) != 0)
        return -1;
    for (uint64_t d = 0; version == BM25_VERSION_NATIVE || d < docs; d++) {
        uint64_t id, len;
        if (bm25_read_size(r, version, &id) != 0) return -1;
        if (version == BM25_VERSION_NATIVE && id == UINT64_MAX) return 0;
        if (bm25_read_size(r, version, &len) != 0 || gv_text_load_doc(index, id, len) != 0) return -1;
    }
    return 0;
}

/** @brief Read the terms and postings of a v1 or v2 file; 0, or -1 when short or corrupt. */
static int bm25_read_terms(GV_BM25Index *index, GV_BufReader *r, uint32_t version) {
    for (;;) {
        uint64_t len, count, id, tf;
        if (bm25_read_size(r, version, &len) != 0 || len > (1u << 20)) return -1;
        if (len == 0) return 0;
        char *name = gv_br_str_body(r, (uint32_t)len);
        GV_TextTerm *t = name && bm25_read_size(r, version, &count) == 0 && count <= index->live_docs
                       ? gv_text_term_make(index, name) : NULL;
        gv_free(name);
        if (!t || t->pl.count != 0) return -1;
        for (uint64_t p = 0; p < count; p++)
            if (bm25_read_size(r, version, &id) != 0 || bm25_read_size(r, version, &tf) != 0 ||
                gv_text_load_posting(index, t, id, tf, NULL, 0) != 0)
                return -1;
    }
}

/** @brief Load the format v1 or v2 file in @p fp from its configuration on; NULL when short or corrupt. */
static GV_BM25Index *bm25_load_stream(FILE *fp, uint32_t version) {
    GV_BM25Config config;
    GV_BufReader r;
    bm25_config_init(&config);
    if (bm25_read_double(fp, version, &config.k1) != 0 || bm25_read_double(fp, version, &config.b) != 0) return NULL;
    GV_BM25Index *index = bm25_create(&config);
    if (!index) return NULL;
    int rc = gv_br_open(&r, fp, (size_t)1 << 20);
    if (rc == 0) {
        rc = bm25_read_docs(index, &r, version) == 0 && bm25_read_terms(index, &r, version) == 0 &&
             gv_text_build_forward(index) == 0 ? 0 : -1;
        (void)gv_br_close(&r);
    }
    if (rc == 0) return index;
    bm25_destroy(index);
    return NULL;
}

GV_BM25Index *bm25_load(const char *filepath) {
    FILE *fp = filepath ? fopen(filepath, "rb") : NULL;
    if (!fp) return NULL;
    char magic[7];
    uint32_t version;
    GV_BM25Index *index = NULL;
    GV_TextFileInfo info = {.magic = BM25_MAGIC, .version = BM25_VERSION};
    if (fread(magic, 1, 7, fp) == 7 && memcmp(magic, BM25_MAGIC, 7) == 0 && read_u32(fp, &version) == 0) {
        if (version == BM25_VERSION) index = gv_text_open(fp, filepath, &info);
        else if (version == BM25_VERSION_PAGED) index = bm25_load_v3(fp, filepath);
        else if (version == BM25_VERSION_NATIVE || version == BM25_VERSION_STREAM) index = bm25_load_stream(fp, version);
    }
    fclose(fp);
    return index;
}
