/**
 * @file bm25.c
 * @brief BM25 full-text search implementation.
 */

#include "multimodal/bm25.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/bufread.h"
#include "core/atomic_file.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

#define INITIAL_POSTING_CAPACITY 16

typedef struct {
    size_t doc_id;
    uint32_t term_freq;
    uint32_t doc_length;   /**< Copy of the document's length so scoring skips the doc lookup. */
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

/** @brief Free @p pl and everything it owns. */
static void posting_list_free(GV_PostingList *pl) {
    gv_free(pl->term);
    gv_free(pl->postings);
    gv_free(pl);
}

/** @brief Remove @p pl's term from the term map (backward-shift deletion) and free the list. */
static void posting_list_drop(GV_BM25Index *index, GV_PostingList *pl) {
    GV_TermMap *m = &index->terms;
    size_t mask = m->cap - 1;
    size_t i = hash_str(pl->term) & mask;
    while (m->slots[i].key && m->slots[i].val != pl) i = (i + 1) & mask;
    if (!m->slots[i].key) return;
    for (size_t j = (i + 1) & mask; m->slots[j].key; j = (j + 1) & mask) {
        size_t home = m->slots[j].hash & mask;
        if (((j - home) & mask) >= ((j - i) & mask)) {
            m->slots[i] = m->slots[j];
            i = j;
        }
    }
    m->slots[i].key = NULL;
    m->slots[i].val = NULL;
    m->count--;
    index->total_terms--;
    posting_list_free(pl);
}

void bm25_destroy(GV_BM25Index *index) {
    if (!index) return;

    for (size_t i = 0; i < index->terms.cap; i++) {
        if (index->terms.slots[i].key) posting_list_free(index->terms.slots[i].val);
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
        size_t sum = pl->postings[pos].term_freq + term_freq;
        pl->postings[pos].term_freq = sum > UINT32_MAX ? UINT32_MAX : (uint32_t)sum;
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
    pl->postings[pos].term_freq = term_freq > UINT32_MAX ? UINT32_MAX : (uint32_t)term_freq;
    pl->postings[pos].doc_length = di->doc_length > UINT32_MAX ? UINT32_MAX : (uint32_t)di->doc_length;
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
        if (pl->count == 0) posting_list_drop(index, pl);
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

/** @brief Index @p doc_id as the @p count terms (re-indexing replaces it); on OOM the document ends up absent. */
static int index_terms(GV_BM25Index *index, size_t doc_id, const char *const *terms, size_t count) {
    GV_DocInfo *di = begin_document(index, doc_id, count);
    if (!di) return -1;
    for (size_t i = 0; i < count; i++) {
        GV_PostingList *pl = get_or_create_posting_list(index, terms[i]);
        if (pl && add_posting(di, pl, 1) == 0) continue;
        if (pl && pl->count == 0) posting_list_drop(index, pl);
        drop_document(index, doc_id);
        return -1;
    }
    return 0;
}

int bm25_add_document(GV_BM25Index *index, size_t doc_id, const char *text) {
    if (!index || !text) return -1;
    if (doc_id == SIZE_MAX) return -1;

    GV_TokenList tokens;
    if (tokenizer_tokenize(index->tokenizer, text, 0, &tokens) != 0) {
        return -1;
    }
    const char **terms = gv_alloc((tokens.count ? tokens.count : 1) * sizeof(*terms));
    if (!terms) {
        token_list_free(&tokens);
        return -1;
    }
    for (size_t i = 0; i < tokens.count; i++) terms[i] = tokens.tokens[i].text;

    pthread_rwlock_wrlock(&index->rwlock);
    int rc = index_terms(index, doc_id, terms, tokens.count);
    pthread_rwlock_unlock(&index->rwlock);

    gv_free(terms);
    token_list_free(&tokens);
    return rc;
}

int bm25_add_document_terms(GV_BM25Index *index, size_t doc_id,
                                const char **terms, size_t term_count) {
    if (!index || !terms || term_count == 0) return -1;
    if (doc_id == SIZE_MAX) return -1;
    for (size_t i = 0; i < term_count; i++) {
        if (!terms[i]) return -1;
    }

    pthread_rwlock_wrlock(&index->rwlock);
    int rc = index_terms(index, doc_id, terms, term_count);
    pthread_rwlock_unlock(&index->rwlock);
    return rc;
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

/** @brief Ranking order: higher score first, then lower doc_id. */
static int doc_score_before(const DocScore *a, const DocScore *b) {
    if (a->score != b->score) return a->score > b->score;
    return a->doc_id < b->doc_id;
}

static int compare_doc_scores(const void *a, const void *b) {
    const DocScore *da = (const DocScore *)a;
    const DocScore *db = (const DocScore *)b;
    if (doc_score_before(da, db)) return -1;
    if (doc_score_before(db, da)) return 1;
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

typedef struct {
    const GV_PostingList *pl;
    double idf;
    double ub;   /**< Upper bound of one posting's score: idf * (k1 + 1). */
} QTerm;

static int qterm_ub_desc(const void *a, const void *b) {
    double x = ((const QTerm *)a)->ub, y = ((const QTerm *)b)->ub;
    return (x < y) - (x > y);
}

typedef struct {
    DocScore *tab;
    size_t cap;
    size_t count;
} Acc;

#define ACC_EMPTY ((size_t)-1)

static int acc_init(Acc *a, size_t want) {
    a->cap = 16;
    while (a->cap < want * 2) a->cap <<= 1;
    a->count = 0;
    a->tab = gv_alloc(a->cap * sizeof(DocScore));
    if (!a->tab) return -1;
    for (size_t i = 0; i < a->cap; i++) a->tab[i].doc_id = ACC_EMPTY;
    return 0;
}

/** @brief Slot of @p doc_id, or of the empty slot where it would go. */
static size_t acc_slot(const Acc *a, size_t doc_id) {
    size_t mask = a->cap - 1, h = doc_id & mask;
    while (a->tab[h].doc_id != ACC_EMPTY && a->tab[h].doc_id != doc_id) h = (h + 1) & mask;
    return h;
}

static int acc_grow(Acc *a) {
    Acc n;
    if (acc_init(&n, a->cap) != 0) return -1;
    for (size_t i = 0; i < a->cap; i++) {
        if (a->tab[i].doc_id == ACC_EMPTY) continue;
        n.tab[acc_slot(&n, a->tab[i].doc_id)] = a->tab[i];
    }
    n.count = a->count;
    gv_free(a->tab);
    *a = n;
    return 0;
}

/** @brief Best @p k accumulated scores into @p heap as a min-heap (heap[0] is the k-th best). */
static size_t acc_top_k(const Acc *a, size_t k, DocScore *heap) {
    size_t hn = 0;
    for (size_t i = 0; i < a->cap; i++) {
        if (a->tab[i].doc_id == ACC_EMPTY) continue;
        DocScore c = a->tab[i];
        if (hn < k) {
            size_t j = hn++;
            while (j > 0 && doc_score_before(&heap[(j - 1) / 2], &c)) {
                heap[j] = heap[(j - 1) / 2];
                j = (j - 1) / 2;
            }
            heap[j] = c;
        } else if (doc_score_before(&c, &heap[0])) {
            size_t j = 0;
            for (;;) {
                size_t l = 2 * j + 1, r = l + 1, m = j;
                const DocScore *mv = &c;
                if (l < hn && doc_score_before(mv, &heap[l])) { m = l; mv = &heap[l]; }
                if (r < hn && doc_score_before(mv, &heap[r])) m = r;
                if (m == j) break;
                heap[j] = heap[m];
                j = m;
            }
            heap[j] = c;
        }
    }
    return hn;
}

/**
 * @brief Exact top-k BM25 with MaxScore-style pruning.
 *
 * Terms run in descending score bound. Once the bounds of the remaining terms cannot lift an
 * unseen document past the current k-th score, those terms only add to documents already
 * accumulated (by binary search when cheaper than a scan), so common terms never fan out.
 */
int bm25_search_terms(GV_BM25Index *index, const char **terms, size_t term_count,
                          size_t k, GV_BM25Result *results) {
    if (!index || !terms || term_count == 0 || !results || k == 0) return -1;

    pthread_rwlock_rdlock(&index->rwlock);
    if (index->total_documents == 0) {
        pthread_rwlock_unlock(&index->rwlock);
        return 0;
    }

    const double n = (double)index->total_documents;
    const double k1 = index->config.k1;
    const double b = index->config.b;
    const double avgdl = (double)index->total_doc_length / n;
    size_t kk = k < index->total_documents ? k : index->total_documents;

    QTerm *qt = gv_alloc(term_count * sizeof(QTerm));
    double *rest = gv_alloc((term_count + 1) * sizeof(double));
    DocScore *heap = gv_alloc(kk * sizeof(DocScore));
    Acc acc = {0};
    int rc = -1;
    if (!qt || !rest || !heap) goto out;

    size_t nq = 0;
    for (size_t t = 0; t < term_count; t++) {
        const GV_PostingList *pl = find_posting_list(index, terms[t]);
        if (!pl || pl->count == 0) continue;
        double idf = bm25_idf(n, pl->count);
        qt[nq++] = (QTerm){pl, idf, idf * (k1 + 1.0)};
    }
    if (nq == 0) {
        rc = 0;
        goto out;
    }
    qsort(qt, nq, sizeof(QTerm), qterm_ub_desc);
    rest[nq] = 0.0;
    for (size_t i = nq; i-- > 0; ) rest[i] = rest[i + 1] + qt[i].ub;
    if (acc_init(&acc, qt[0].pl->count) != 0) goto out;

    int closed = 0;
    for (size_t i = 0; i < nq; i++) {
        const GV_PostingList *pl = qt[i].pl;
        double idf = qt[i].idf;
        if (!closed && acc.count >= kk) {
            size_t hn = acc_top_k(&acc, kk, heap);
            closed = hn == kk && rest[i] < heap[0].score;
        }
        if (!closed) {
            for (size_t p = 0; p < pl->count; p++) {
                if ((acc.count + 1) * 2 > acc.cap && acc_grow(&acc) != 0) goto out;
                const GV_Posting *po = &pl->postings[p];
                double sc = bm25_term_score(idf, po->term_freq, po->doc_length, k1, b, avgdl);
                size_t h = acc_slot(&acc, po->doc_id);
                if (acc.tab[h].doc_id == ACC_EMPTY) {
                    acc.tab[h].doc_id = po->doc_id;
                    acc.tab[h].score = sc;
                    acc.count++;
                } else {
                    acc.tab[h].score += sc;
                }
            }
            continue;
        }
        size_t lg = 1;
        while (((size_t)1 << lg) < pl->count) lg++;
        if (acc.count * lg < pl->count) {
            for (size_t s2 = 0; s2 < acc.cap; s2++) {
                if (acc.tab[s2].doc_id == ACC_EMPTY) continue;
                size_t pos = posting_lower_bound(pl, acc.tab[s2].doc_id);
                if (pos < pl->count && pl->postings[pos].doc_id == acc.tab[s2].doc_id) {
                    acc.tab[s2].score += bm25_term_score(idf, pl->postings[pos].term_freq,
                                                         pl->postings[pos].doc_length, k1, b, avgdl);
                }
            }
        } else {
            for (size_t p = 0; p < pl->count; p++) {
                const GV_Posting *po = &pl->postings[p];
                size_t h = acc_slot(&acc, po->doc_id);
                if (acc.tab[h].doc_id != ACC_EMPTY) {
                    acc.tab[h].score += bm25_term_score(idf, po->term_freq, po->doc_length, k1, b, avgdl);
                }
            }
        }
    }

    size_t hn = acc_top_k(&acc, kk, heap);
    qsort(heap, hn, sizeof(DocScore), compare_doc_scores);
    size_t actual = 0;
    for (size_t i = 0; i < hn; i++) {
        if (heap[i].score > 0.0) {
            results[actual].doc_id = heap[i].doc_id;
            results[actual].score = heap[i].score;
            actual++;
        }
    }
    rc = (int)actual;

out:
    gv_free(acc.tab);
    gv_free(heap);
    gv_free(rest);
    gv_free(qt);
    pthread_rwlock_unlock(&index->rwlock);
    return rc;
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

#define BM25_VERSION_NATIVE 1
#define BM25_VERSION 2

/** @brief Serialize @p index as format v2 (fixed-width little-endian); caller holds the read lock. */
static int bm25_write(const GV_BM25Index *index, FILE *fp) {
    if (fwrite("GV_BM25", 1, 7, fp) != 7 || write_u32(fp, BM25_VERSION) != 0 ||
        write_f64(fp, index->config.k1) != 0 || write_f64(fp, index->config.b) != 0 ||
        write_u64(fp, (uint64_t)index->total_documents) != 0 ||
        write_u64(fp, (uint64_t)index->total_terms) != 0 ||
        write_u64(fp, (uint64_t)index->total_doc_length) != 0) {
        return -1;
    }
    for (size_t i = 0; i < index->total_documents; i++) {
        if (write_u64(fp, (uint64_t)index->docs[i].doc_id) != 0 ||
            write_u64(fp, (uint64_t)index->docs[i].doc_length) != 0) {
            return -1;
        }
    }
    for (size_t i = 0; i < index->terms.cap; i++) {
        if (!index->terms.slots[i].key) continue;
        const GV_PostingList *pl = index->terms.slots[i].val;
        if (pl->count == 0) continue;
        uint64_t term_len = strlen(pl->term);
        if (write_u64(fp, term_len) != 0 || fwrite(pl->term, 1, (size_t)term_len, fp) != term_len ||
            write_u64(fp, (uint64_t)pl->count) != 0) {
            return -1;
        }
        for (size_t p = 0; p < pl->count; p++) {
            if (write_u64(fp, (uint64_t)pl->postings[p].doc_id) != 0 ||
                write_u64(fp, (uint64_t)pl->postings[p].term_freq) != 0) {
                return -1;
            }
        }
    }
    return write_u64(fp, 0);
}

int bm25_save(const GV_BM25Index *index, const char *filepath) {
    if (!index || !filepath) return -1;

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, filepath);
    if (!fp) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&index->rwlock);
    int ok = bm25_write(index, fp) == 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&index->rwlock);

    return gv_atomic_commit(&af, ok);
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

/** @brief Read the document and posting sections into the empty @p index; returns 0, or -1 when short or corrupt. */
static uint32_t *bm25_dense_slots(const GV_BM25Index *index, size_t *n_out);
static int bm25_read_postings(GV_BM25Index *index, GV_BufReader *fp, uint32_t version, const uint32_t *dense,
                              size_t dense_n);

static int bm25_read_body(GV_BM25Index *index, GV_BufReader *fp, uint32_t version) {
    uint64_t total_docs, total_terms, total_len;
    if (bm25_read_size(fp, version, &total_docs) != 0 || bm25_read_size(fp, version, &total_terms) != 0 ||
        bm25_read_size(fp, version, &total_len) != 0) {
        return -1;
    }

    for (uint64_t d = 0;; d++) {
        if (version == BM25_VERSION && d == total_docs) break;
        uint64_t doc_id, doc_length;
        if (bm25_read_size(fp, version, &doc_id) != 0) return -1;
        if (version == BM25_VERSION_NATIVE && doc_id == UINT64_MAX) break;
        if (bm25_read_size(fp, version, &doc_length) != 0) return -1;
        if (doc_id >= SIZE_MAX || doc_length > SIZE_MAX - index->total_doc_length ||
            find_doc_info(index, (size_t)doc_id)) {
            return -1;
        }
        GV_DocInfo *di = create_doc_info(index, (size_t)doc_id);
        if (!di) return -1;
        di->doc_length = (size_t)doc_length;
        index->total_doc_length += (size_t)doc_length;
        size_t cap = doc_length < 64 ? (size_t)doc_length : 64;
        if (cap > 0 && (di->terms = gv_alloc(cap * sizeof(*di->terms))) != NULL) di->term_capacity = cap;
    }

    size_t dense_n = 0;
    uint32_t *dense = bm25_dense_slots(index, &dense_n);
    int rc = bm25_read_postings(index, fp, version, dense, dense_n);
    gv_free(dense);
    return rc;
}

/**
 * @brief Map doc_id to slot+1 in a flat array when ids are dense (max id under 4x the doc count).
 *
 * Posting lists are read in ascending doc_id order, so a flat array turns the per-posting
 * hash probe into a sequential read. Returns NULL (callers fall back to the hash map) otherwise.
 */
static uint32_t *bm25_dense_slots(const GV_BM25Index *index, size_t *n_out) {
    *n_out = 0;
    size_t n = index->total_documents;
    if (n == 0 || n >= UINT32_MAX) return NULL;
    size_t max_id = 0;
    for (size_t i = 0; i < n; i++)
        if (index->docs[i].doc_id > max_id) max_id = index->docs[i].doc_id;
    if (max_id / 4 >= n) return NULL;
    uint32_t *slots = gv_calloc(max_id + 1, sizeof(uint32_t));
    if (!slots) return NULL;
    for (size_t i = 0; i < n; i++) slots[index->docs[i].doc_id] = (uint32_t)(i + 1);
    *n_out = max_id + 1;
    return slots;
}

/** @brief Info of @p doc_id through the dense table when present, else the hash map. */
static GV_DocInfo *bm25_load_doc(const GV_BM25Index *index, const uint32_t *dense, size_t dense_n,
                                 uint64_t doc_id) {
    if (dense) return doc_id < dense_n && dense[doc_id] ? &index->docs[dense[doc_id] - 1] : NULL;
    return doc_id < SIZE_MAX ? find_doc_info(index, (size_t)doc_id) : NULL;
}

/** @brief Read the term section: each term's postings, linked to their documents. */
static int bm25_read_postings(GV_BM25Index *index, GV_BufReader *fp, uint32_t version, const uint32_t *dense,
                              size_t dense_n) {
    for (;;) {
        uint64_t term_len, posting_count;
        if (bm25_read_size(fp, version, &term_len) != 0) return -1;
        if (term_len == 0) return 0;
        if (term_len > (1u << 20)) return -1;

        char *term = gv_alloc((size_t)term_len + 1);
        if (!term) return -1;
        if (gv_br_bytes(fp, term, (size_t)term_len) != 0 ||
            bm25_read_size(fp, version, &posting_count) != 0 ||
            posting_count > index->total_documents) {
            gv_free(term);
            return -1;
        }
        term[term_len] = '\0';
        GV_PostingList *pl = get_or_create_posting_list(index, term);
        gv_free(term);
        if (!pl || pl->count != 0) return -1;
        if (posting_count > pl->capacity) {
            GV_Posting *np = gv_realloc(pl->postings, (size_t)posting_count * sizeof(GV_Posting));
            if (!np) return -1;
            pl->postings = np;
            pl->capacity = (size_t)posting_count;
        }
        int sorted = 1;
        for (uint64_t p = 0; p < posting_count; p++) {
            uint64_t doc_id, tf;
#if GV_LITTLE_ENDIAN
            if (version == BM25_VERSION && fp->len - fp->pos >= 16) {
                memcpy(&doc_id, fp->buf + fp->pos, 8);
                memcpy(&tf, fp->buf + fp->pos + 8, 8);
                fp->pos += 16;
            } else
#endif
            if (bm25_read_size(fp, version, &doc_id) != 0 || bm25_read_size(fp, version, &tf) != 0) return -1;
            GV_DocInfo *pdi = bm25_load_doc(index, dense, dense_n, doc_id);
            if (pdi == NULL || tf > UINT32_MAX) return -1;
            if (p > 0 && pl->postings[pl->count - 1].doc_id >= doc_id) sorted = 0;
            if (sorted && link_doc_term(pdi, pl) != 0) return -1;
            pl->postings[pl->count].doc_id = (size_t)doc_id;
            pl->postings[pl->count].term_freq = (uint32_t)tf;
            pl->postings[pl->count].doc_length =
                pdi->doc_length > UINT32_MAX ? UINT32_MAX : (uint32_t)pdi->doc_length;
            pl->count++;
        }
        if (!sorted) {
            qsort(pl->postings, pl->count, sizeof(GV_Posting), compare_postings);
            for (size_t p = 0; p < pl->count; p++) {
                if (p > 0 && pl->postings[p].doc_id == pl->postings[p - 1].doc_id) return -1;
                GV_DocInfo *pdi = bm25_load_doc(index, dense, dense_n, pl->postings[p].doc_id);
                size_t linked = pdi->term_count;
                if ((linked == 0 || pdi->terms[linked - 1] != pl) && link_doc_term(pdi, pl) != 0) return -1;
            }
        }
        if (pl->count == 0) posting_list_drop(index, pl);
    }
}

GV_BM25Index *bm25_load(const char *filepath) {
    if (!filepath) return NULL;

    FILE *fp = fopen(filepath, "rb");
    if (!fp) return NULL;

    char magic[7];
    uint32_t version;
    GV_BM25Config config;
    bm25_config_init(&config);
    if (fread(magic, 1, 7, fp) != 7 || memcmp(magic, "GV_BM25", 7) != 0 ||
        read_u32(fp, &version) != 0 ||
        (version != BM25_VERSION_NATIVE && version != BM25_VERSION) ||
        bm25_read_double(fp, version, &config.k1) != 0 ||
        bm25_read_double(fp, version, &config.b) != 0) {
        fclose(fp);
        return NULL;
    }

    GV_BM25Index *index = bm25_create(&config);
    GV_BufReader br;
    if (index && gv_br_open(&br, fp, (size_t)1 << 20) != 0) {
        bm25_destroy(index);
        index = NULL;
    }
    if (index) {
        int rc = bm25_read_body(index, &br, version);
        (void)gv_br_close(&br);
        if (rc != 0) {
            bm25_destroy(index);
            index = NULL;
        }
    }
    fclose(fp);
    return index;
}
