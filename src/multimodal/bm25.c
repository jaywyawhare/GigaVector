/**
 * @file bm25.c
 * @brief BM25 full-text search implementation.
 */

#include "multimodal/bm25.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

#define INITIAL_POSTING_CAPACITY 16

typedef struct {
    size_t doc_id;
    size_t term_freq;
} GV_Posting;

typedef struct GV_PostingList {
    char *term;
    GV_Posting *postings;
    size_t count;
    size_t capacity;
} GV_PostingList;

typedef struct {
    size_t doc_id;
    size_t doc_length;
    GV_PostingList **terms;
    size_t term_count;
    size_t term_capacity;
} GV_DocInfo;

struct GV_BM25Index {
    GV_BM25Config config;
    GV_Tokenizer *tokenizer;

    GV_TermMap terms;
    size_t total_terms;

    GV_DocInfo *docs;
    size_t doc_capacity;
    GV_IdMap doc_slots;
    size_t total_documents;
    size_t total_doc_length;

    pthread_rwlock_t rwlock;
};

static const GV_BM25Config DEFAULT_CONFIG = {
    .k1 = 1.2,
    .b = 0.75,
    .tokenizer = {
        .type = GV_TOKENIZER_SIMPLE,
        .lowercase = 1,
        .remove_stopwords = 0,
        .min_token_length = 1,
        .max_token_length = 256
    }
};

void bm25_config_init(GV_BM25Config *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_BM25Index *bm25_create(const GV_BM25Config *config) {
    GV_BM25Index *index = gv_calloc(1, sizeof(GV_BM25Index));
    if (!index) return NULL;

    index->config = config ? *config : DEFAULT_CONFIG;

    index->tokenizer = tokenizer_create(&index->config.tokenizer);
    if (!index->tokenizer) {
        gv_free(index);
        return NULL;
    }

    if (pthread_rwlock_init(&index->rwlock, NULL) != 0) {
        tokenizer_destroy(index->tokenizer);
        gv_free(index);
        return NULL;
    }

    return index;
}

void bm25_destroy(GV_BM25Index *index) {
    if (!index) return;

    for (size_t i = 0; i < index->terms.cap; i++) {
        if (!index->terms.slots[i].key) continue;
        GV_PostingList *pl = index->terms.slots[i].val;
        gv_free(pl->term);
        gv_free(pl->postings);
        gv_free(pl);
    }
    gv_term_map_free(&index->terms);

    for (size_t i = 0; i < index->total_documents; i++) gv_free(index->docs[i].terms);
    gv_free(index->docs);
    gv_id_map_free(&index->doc_slots);

    pthread_rwlock_destroy(&index->rwlock);
    tokenizer_destroy(index->tokenizer);
    gv_free(index);
}

/** @brief Look up the posting list of @p term, or NULL. */
static GV_PostingList *find_posting_list(const GV_BM25Index *index, const char *term) {
    return gv_term_map_get(&index->terms, term, hash_str(term));
}

/** @brief Look up the posting list of @p term, creating an empty one when absent. */
static GV_PostingList *get_or_create_posting_list(GV_BM25Index *index, const char *term) {
    uint32_t h = hash_str(term);
    GV_PostingList *pl = gv_term_map_get(&index->terms, term, h);
    if (pl) return pl;

    pl = gv_calloc(1, sizeof(GV_PostingList));
    if (!pl) return NULL;
    pl->term = gv_dup_cstr(term);
    pl->postings = gv_alloc(INITIAL_POSTING_CAPACITY * sizeof(GV_Posting));
    if (!pl->term || !pl->postings || gv_term_map_insert(&index->terms, pl->term, h, pl) != 0) {
        gv_free(pl->term);
        gv_free(pl->postings);
        gv_free(pl);
        return NULL;
    }
    pl->capacity = INITIAL_POSTING_CAPACITY;
    index->total_terms++;
    return pl;
}

/** @brief Look up the info of @p doc_id, or NULL. */
static GV_DocInfo *find_doc_info(const GV_BM25Index *index, size_t doc_id) {
    size_t slot = gv_id_map_get(&index->doc_slots, doc_id);
    return slot == GV_ID_MAP_NONE ? NULL : &index->docs[slot];
}

/** @brief Append an empty info record for the absent @p doc_id. */
static GV_DocInfo *create_doc_info(GV_BM25Index *index, size_t doc_id) {
    if (index->total_documents == index->doc_capacity) {
        size_t ncap = index->doc_capacity ? index->doc_capacity * 2 : 64;
        GV_DocInfo *nd = gv_realloc(index->docs, ncap * sizeof(GV_DocInfo));
        if (!nd) return NULL;
        index->docs = nd;
        index->doc_capacity = ncap;
    }
    if (gv_id_map_put(&index->doc_slots, doc_id, index->total_documents) != 0) return NULL;
    GV_DocInfo *di = &index->docs[index->total_documents++];
    memset(di, 0, sizeof(*di));
    di->doc_id = doc_id;
    return di;
}

/** @brief Index of the first posting of @p pl whose doc_id is >= @p doc_id. */
static size_t posting_lower_bound(const GV_PostingList *pl, size_t doc_id) {
    size_t lo = 0, hi = pl->count;
    if (hi > 0 && pl->postings[hi - 1].doc_id < doc_id) return hi;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (pl->postings[mid].doc_id < doc_id) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Record that document @p di has a posting in @p pl; returns 0, or -1 on OOM. */
static int link_doc_term(GV_DocInfo *di, GV_PostingList *pl) {
    if (di->term_count == di->term_capacity) {
        size_t ncap = di->term_capacity ? di->term_capacity * 2 : 8;
        GV_PostingList **nt = gv_realloc(di->terms, ncap * sizeof(*nt));
        if (!nt) return -1;
        di->terms = nt;
        di->term_capacity = ncap;
    }
    di->terms[di->term_count++] = pl;
    return 0;
}

/** @brief qsort comparator ordering postings by ascending doc_id. */
static int compare_postings(const void *a, const void *b) {
    size_t da = ((const GV_Posting *)a)->doc_id, db = ((const GV_Posting *)b)->doc_id;
    return (da > db) - (da < db);
}

/** @brief Add @p term_freq occurrences of @p pl's term to document @p di, keeping postings sorted. */
static int add_posting(GV_DocInfo *di, GV_PostingList *pl, size_t term_freq) {
    size_t pos = posting_lower_bound(pl, di->doc_id);
    if (pos < pl->count && pl->postings[pos].doc_id == di->doc_id) {
        pl->postings[pos].term_freq += term_freq;
        return 0;
    }

    if (pl->count >= pl->capacity) {
        if (pl->capacity > SIZE_MAX / 2 || pl->capacity * 2 > SIZE_MAX / sizeof(GV_Posting)) return -1;
        size_t new_capacity = pl->capacity * 2;
        GV_Posting *new_postings = gv_realloc(pl->postings, new_capacity * sizeof(GV_Posting));
        if (!new_postings) return -1;
        pl->postings = new_postings;
        pl->capacity = new_capacity;
    }

    if (link_doc_term(di, pl) != 0) return -1;

    memmove(&pl->postings[pos + 1], &pl->postings[pos], (pl->count - pos) * sizeof(GV_Posting));
    pl->postings[pos].doc_id = di->doc_id;
    pl->postings[pos].term_freq = term_freq;
    pl->count++;
    return 0;
}

/** @brief Drop @p doc_id and its postings; returns -1 when it is not indexed. */
static int drop_document(GV_BM25Index *index, size_t doc_id) {
    size_t slot = gv_id_map_get(&index->doc_slots, doc_id);
    if (slot == GV_ID_MAP_NONE) return -1;
    GV_DocInfo *di = &index->docs[slot];

    for (size_t t = 0; t < di->term_count; t++) {
        GV_PostingList *pl = di->terms[t];
        size_t pos = posting_lower_bound(pl, doc_id);
        if (pos < pl->count && pl->postings[pos].doc_id == doc_id) {
            memmove(&pl->postings[pos], &pl->postings[pos + 1],
                    (pl->count - pos - 1) * sizeof(GV_Posting));
            pl->count--;
        }
    }
    gv_free(di->terms);
    index->total_doc_length -= di->doc_length;

    gv_id_map_remove(&index->doc_slots, doc_id);
    size_t last = --index->total_documents;
    if (slot != last) {
        index->docs[slot] = index->docs[last];
        gv_id_map_put(&index->doc_slots, index->docs[slot].doc_id, slot);
    }
    return 0;
}

/** @brief Replace any indexed copy of @p doc_id with a fresh record of @p doc_length terms. */
static GV_DocInfo *begin_document(GV_BM25Index *index, size_t doc_id, size_t doc_length) {
    drop_document(index, doc_id);
    GV_DocInfo *di = create_doc_info(index, doc_id);
    if (!di) return NULL;
    di->doc_length = doc_length;
    index->total_doc_length += doc_length;
    return di;
}

int bm25_add_document(GV_BM25Index *index, size_t doc_id, const char *text) {
    if (!index || !text) return -1;
    if (doc_id == SIZE_MAX) return -1;

    GV_TokenList tokens;
    if (tokenizer_tokenize(index->tokenizer, text, 0, &tokens) != 0) {
        return -1;
    }

    pthread_rwlock_wrlock(&index->rwlock);

    GV_DocInfo *di = begin_document(index, doc_id, tokens.count);
    if (!di) {
        pthread_rwlock_unlock(&index->rwlock);
        token_list_free(&tokens);
        return -1;
    }

    for (size_t i = 0; i < tokens.count; i++) {
        GV_PostingList *pl = get_or_create_posting_list(index, tokens.tokens[i].text);
        if (pl) add_posting(di, pl, 1);
    }

    pthread_rwlock_unlock(&index->rwlock);
    token_list_free(&tokens);
    return 0;
}

int bm25_add_document_terms(GV_BM25Index *index, size_t doc_id,
                                const char **terms, size_t term_count) {
    if (!index || !terms || term_count == 0) return -1;
    if (doc_id == SIZE_MAX) return -1;

    pthread_rwlock_wrlock(&index->rwlock);

    GV_DocInfo *di = begin_document(index, doc_id, term_count);
    if (!di) {
        pthread_rwlock_unlock(&index->rwlock);
        return -1;
    }

    for (size_t i = 0; i < term_count; i++) {
        GV_PostingList *pl = get_or_create_posting_list(index, terms[i]);
        if (pl) add_posting(di, pl, 1);
    }

    pthread_rwlock_unlock(&index->rwlock);
    return 0;
}

int bm25_remove_document(GV_BM25Index *index, size_t doc_id) {
    if (!index) return -1;

    pthread_rwlock_wrlock(&index->rwlock);
    int rc = drop_document(index, doc_id);
    pthread_rwlock_unlock(&index->rwlock);
    return rc;
}

int bm25_update_document(GV_BM25Index *index, size_t doc_id, const char *text) {
    return bm25_add_document(index, doc_id, text);
}

/** @brief BM25 inverse document frequency of a term found in @p doc_freq of @p n documents. */
static double bm25_idf(double n, size_t doc_freq) {
    double df = (double)doc_freq;
    return log((n - df + 0.5) / (df + 0.5) + 1.0);
}

/** @brief BM25 contribution of one posting given the term's precomputed @p idf. */
static double bm25_term_score(double idf, size_t term_freq, size_t doc_length,
                              double k1, double b, double avgdl) {
    double tf = (double)term_freq;
    double dl = (double)doc_length;
    return idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl))));
}

typedef struct {
    size_t doc_id;
    double score;
} DocScore;

static int compare_doc_scores(const void *a, const void *b) {
    const DocScore *da = (const DocScore *)a;
    const DocScore *db = (const DocScore *)b;
    if (db->score > da->score) return 1;
    if (db->score < da->score) return -1;
    return 0;
}

int bm25_search(GV_BM25Index *index, const char *query, size_t k,
                   GV_BM25Result *results) {
    if (!index || !query || !results || k == 0) return -1;

    GV_TokenList tokens;
    if (tokenizer_tokenize(index->tokenizer, query, 0, &tokens) != 0) {
        return -1;
    }

    char **unique_terms;
    size_t unique_count;
    if (token_list_unique(&tokens, &unique_terms, &unique_count) != 0) {
        token_list_free(&tokens);
        return -1;
    }

    int result = bm25_search_terms(index, (const char **)unique_terms, unique_count,
                                       k, results);

    unique_tokens_free(unique_terms, unique_count);
    token_list_free(&tokens);

    return result;
}

int bm25_search_terms(GV_BM25Index *index, const char **terms, size_t term_count,
                          size_t k, GV_BM25Result *results) {
    if (!index || !terms || term_count == 0 || !results || k == 0) return -1;

    pthread_rwlock_rdlock(&index->rwlock);

    if (index->total_documents == 0) {
        pthread_rwlock_unlock(&index->rwlock);
        return 0;
    }

    size_t total_postings = 0;
    for (size_t t = 0; t < term_count; t++) {
        GV_PostingList *pl = find_posting_list(index, terms[t]);
        if (pl) total_postings += pl->count;
    }
    if (total_postings == 0) {
        pthread_rwlock_unlock(&index->rwlock);
        return 0;
    }

    size_t cap = 16;
    while (cap < total_postings * 2) cap <<= 1;
    const size_t mask = cap - 1;
    const size_t EMPTY = (size_t)-1;
    DocScore *tab = gv_alloc(cap * sizeof(DocScore));
    if (!tab) {
        pthread_rwlock_unlock(&index->rwlock);
        return -1;
    }
    for (size_t i = 0; i < cap; i++) tab[i].doc_id = EMPTY;

    const double n = (double)index->total_documents;
    const double k1 = index->config.k1;
    const double b = index->config.b;
    const double avgdl = (double)index->total_doc_length / n;

    for (size_t t = 0; t < term_count; t++) {
        GV_PostingList *pl = find_posting_list(index, terms[t]);
        if (!pl) continue;
        double idf = bm25_idf(n, pl->count);

        for (size_t p = 0; p < pl->count; p++) {
            size_t doc_id = pl->postings[p].doc_id;
            GV_DocInfo *di = find_doc_info(index, doc_id);
            if (!di) continue;

            double term_score = bm25_term_score(idf, pl->postings[p].term_freq,
                                                di->doc_length, k1, b, avgdl);

            size_t h = doc_id & mask;
            while (tab[h].doc_id != EMPTY && tab[h].doc_id != doc_id)
                h = (h + 1) & mask;
            if (tab[h].doc_id == EMPTY) {
                tab[h].doc_id = doc_id;
                tab[h].score = term_score;
            } else {
                tab[h].score += term_score;
            }
        }
    }

    size_t matched = 0;
    for (size_t i = 0; i < cap; i++)
        if (tab[i].doc_id != EMPTY) tab[matched++] = tab[i];
    qsort(tab, matched, sizeof(DocScore), compare_doc_scores);

    size_t limit = matched < k ? matched : k;
    size_t actual_count = 0;
    for (size_t i = 0; i < limit; i++) {
        if (tab[i].score > 0.0) {
            results[actual_count].doc_id = tab[i].doc_id;
            results[actual_count].score = tab[i].score;
            actual_count++;
        }
    }

    gv_free(tab);
    pthread_rwlock_unlock(&index->rwlock);

    return (int)actual_count;
}

int bm25_score_document(GV_BM25Index *index, size_t doc_id, const char *query,
                            double *score) {
    if (!index || !query || !score) return -1;

    GV_TokenList tokens;
    if (tokenizer_tokenize(index->tokenizer, query, 0, &tokens) != 0) {
        return -1;
    }

    char **unique_terms;
    size_t unique_count;
    if (token_list_unique(&tokens, &unique_terms, &unique_count) != 0) {
        token_list_free(&tokens);
        return -1;
    }

    pthread_rwlock_rdlock(&index->rwlock);

    *score = 0.0;
    GV_DocInfo *di = find_doc_info(index, doc_id);
    if (di) {
        const double n = (double)index->total_documents;
        const double avgdl = (double)index->total_doc_length / n;
        for (size_t t = 0; t < unique_count; t++) {
            GV_PostingList *pl = find_posting_list(index, unique_terms[t]);
            if (!pl) continue;
            size_t pos = posting_lower_bound(pl, doc_id);
            if (pos < pl->count && pl->postings[pos].doc_id == doc_id) {
                *score += bm25_term_score(bm25_idf(n, pl->count), pl->postings[pos].term_freq,
                                          di->doc_length, index->config.k1, index->config.b, avgdl);
            }
        }
    }

    pthread_rwlock_unlock(&index->rwlock);
    unique_tokens_free(unique_terms, unique_count);
    token_list_free(&tokens);

    return 0;
}

int bm25_get_stats(const GV_BM25Index *index, GV_BM25Stats *stats) {
    if (!index || !stats) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);

    stats->total_documents = index->total_documents;
    stats->total_terms = index->total_terms;

    stats->total_postings = 0;
    stats->memory_bytes = sizeof(GV_BM25Index) + index->terms.cap * sizeof(GV_TermMapSlot) +
                          index->doc_slots.cap * sizeof(GV_IdMapSlot) +
                          index->doc_capacity * sizeof(GV_DocInfo);
    for (size_t i = 0; i < index->terms.cap; i++) {
        if (!index->terms.slots[i].key) continue;
        const GV_PostingList *pl = index->terms.slots[i].val;
        stats->total_postings += pl->count;
        stats->memory_bytes += sizeof(GV_PostingList) + strlen(pl->term) + 1 +
                               pl->capacity * sizeof(GV_Posting);
    }
    for (size_t i = 0; i < index->total_documents; i++)
        stats->memory_bytes += index->docs[i].term_capacity * sizeof(GV_PostingList *);

    stats->avg_document_length = index->total_documents > 0 ?
        (double)index->total_doc_length / (double)index->total_documents : 0.0;

    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    return 0;
}

size_t bm25_get_doc_freq(const GV_BM25Index *index, const char *term) {
    if (!index || !term) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    GV_PostingList *pl = find_posting_list(index, term);
    size_t freq = pl ? pl->count : 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);

    return freq;
}

int bm25_has_document(const GV_BM25Index *index, size_t doc_id) {
    if (!index) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int exists = find_doc_info(index, doc_id) != NULL ? 1 : 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);

    return exists;
}

int bm25_save(const GV_BM25Index *index, const char *filepath) {
    if (!index || !filepath) return -1;

    FILE *fp = fopen(filepath, "wb");
    if (!fp) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);

#define BM25_FWRITE(ptr, sz, n) \
    do { if (fwrite((ptr), (sz), (n), fp) != (n)) { \
        pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock); \
        fclose(fp); remove(filepath); return -1; } } while (0)

    const char magic[] = "GV_BM25";
    BM25_FWRITE(magic, 1, 7);

    uint32_t version = 1;
    BM25_FWRITE(&version, sizeof(version), 1);

    BM25_FWRITE(&index->config.k1, sizeof(index->config.k1), 1);
    BM25_FWRITE(&index->config.b, sizeof(index->config.b), 1);

    BM25_FWRITE(&index->total_documents, sizeof(index->total_documents), 1);
    BM25_FWRITE(&index->total_terms, sizeof(index->total_terms), 1);
    BM25_FWRITE(&index->total_doc_length, sizeof(index->total_doc_length), 1);

    for (size_t i = 0; i < index->total_documents; i++) {
        BM25_FWRITE(&index->docs[i].doc_id, sizeof(index->docs[i].doc_id), 1);
        BM25_FWRITE(&index->docs[i].doc_length, sizeof(index->docs[i].doc_length), 1);
    }

    size_t sentinel = (size_t)-1;
    BM25_FWRITE(&sentinel, sizeof(sentinel), 1);

    for (size_t i = 0; i < index->terms.cap; i++) {
        if (!index->terms.slots[i].key) continue;
        const GV_PostingList *pl = index->terms.slots[i].val;
        size_t term_len = strlen(pl->term);
        BM25_FWRITE(&term_len, sizeof(term_len), 1);
        BM25_FWRITE(pl->term, 1, term_len);
        BM25_FWRITE(&pl->count, sizeof(pl->count), 1);
        if (pl->count > 0) BM25_FWRITE(pl->postings, sizeof(GV_Posting), pl->count);
    }

    size_t zero = 0;
    BM25_FWRITE(&zero, sizeof(zero), 1);

#undef BM25_FWRITE

    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);
    fclose(fp);

    return 0;
}

GV_BM25Index *bm25_load(const char *filepath) {
    if (!filepath) return NULL;

    FILE *fp = fopen(filepath, "rb");
    if (!fp) return NULL;

    char magic[7];
    if (fread(magic, 1, 7, fp) != 7 || memcmp(magic, "GV_BM25", 7) != 0) {
        fclose(fp);
        return NULL;
    }

    uint32_t version;
    if (fread(&version, sizeof(version), 1, fp) != 1 || version != 1) {
        fclose(fp);
        return NULL;
    }

    GV_BM25Config config;
    bm25_config_init(&config);
    if (fread(&config.k1, sizeof(config.k1), 1, fp) != 1 ||
        fread(&config.b, sizeof(config.b), 1, fp) != 1) {
        fclose(fp);
        return NULL;
    }

    GV_BM25Index *index = bm25_create(&config);
    if (!index) {
        fclose(fp);
        return NULL;
    }

    if (fread(&index->total_documents, sizeof(index->total_documents), 1, fp) != 1 ||
        fread(&index->total_terms, sizeof(index->total_terms), 1, fp) != 1 ||
        fread(&index->total_doc_length, sizeof(index->total_doc_length), 1, fp) != 1) {
        bm25_destroy(index);
        fclose(fp);
        return NULL;
    }

    index->total_documents = 0;
    index->total_terms = 0;

    while (1) {
        size_t doc_id;
        if (fread(&doc_id, sizeof(doc_id), 1, fp) != 1) break;
        if (doc_id == (size_t)-1) break;

        size_t doc_length;
        if (fread(&doc_length, sizeof(doc_length), 1, fp) != 1) {
            bm25_destroy(index);
            fclose(fp);
            return NULL;
        }

        GV_DocInfo *di = find_doc_info(index, doc_id);
        if (!di) di = create_doc_info(index, doc_id);
        if (di) {
            di->doc_length = doc_length;
        }
    }

    while (1) {
        size_t term_len;
        if (fread(&term_len, sizeof(term_len), 1, fp) != 1) break;
        if (term_len == 0) break;
        if (term_len > (1u << 20)) {
            bm25_destroy(index);
            fclose(fp);
            return NULL;
        }

        char *term = gv_alloc(term_len + 1);
        if (!term) break;
        if (fread(term, 1, term_len, fp) != term_len) {
            gv_free(term);
            bm25_destroy(index);
            fclose(fp);
            return NULL;
        }
        term[term_len] = '\0';

        size_t posting_count;
        if (fread(&posting_count, sizeof(posting_count), 1, fp) != 1) {
            gv_free(term);
            bm25_destroy(index);
            fclose(fp);
            return NULL;
        }

        if (posting_count > SIZE_MAX / sizeof(GV_Posting)) {
            gv_free(term);
            bm25_destroy(index);
            fclose(fp);
            return NULL;
        }

        GV_PostingList *pl = get_or_create_posting_list(index, term);
        if (pl && posting_count > 0) {
            if (posting_count > pl->capacity) {
                GV_Posting *new_postings = gv_realloc(pl->postings, posting_count * sizeof(GV_Posting));
                if (new_postings) {
                    pl->postings = new_postings;
                    pl->capacity = posting_count;
                }
            }
            if (!pl || !pl->postings || pl->capacity < posting_count) {
                gv_free(term);
                bm25_destroy(index);
                fclose(fp);
                return NULL;
            }
            if (fread(pl->postings, sizeof(GV_Posting), posting_count, fp) != posting_count) {
                gv_free(term);
                bm25_destroy(index);
                fclose(fp);
                return NULL;
            }
            pl->count = posting_count;
            qsort(pl->postings, pl->count, sizeof(GV_Posting), compare_postings);
            for (size_t p = 0; p < pl->count; p++) {
                GV_DocInfo *di = find_doc_info(index, pl->postings[p].doc_id);
                if (di && link_doc_term(di, pl) != 0) {
                    gv_free(term);
                    bm25_destroy(index);
                    fclose(fp);
                    return NULL;
                }
            }
        }

        gv_free(term);
    }

    fclose(fp);
    return index;
}
