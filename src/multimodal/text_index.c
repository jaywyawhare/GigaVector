/**
 * @file text_index.c
 * @brief Terms, documents and postings of the text indexes (see text_index.h).
 */

#include "multimodal/text_index.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>

#define TEXT_DENSE 4u
#define TEXT_DENSE_MIN 1024u

typedef struct {
    uint32_t term;
    uint32_t pos;
} TextHit;

GV_BM25Index *gv_text_create(const GV_BM25Config *config, int positions) {
    GV_BM25Index *ix = gv_calloc(1, sizeof(*ix));
    if (!ix) return NULL;
    if (config) ix->config = *config;
    else bm25_config_init(&ix->config);
    ix->positions = positions;
    ix->tokenizer = tokenizer_create(&ix->config.tokenizer);
    if (!ix->tokenizer || pthread_mutex_init(&ix->dict_mu, NULL) != 0) {
        tokenizer_destroy(ix->tokenizer);
        gv_free(ix);
        return NULL;
    }
    if (pthread_rwlock_init(&ix->rwlock, NULL) != 0) {
        pthread_mutex_destroy(&ix->dict_mu);
        tokenizer_destroy(ix->tokenizer);
        gv_free(ix);
        return NULL;
    }
    return ix;
}

void bm25_destroy(GV_BM25Index *ix) {
    if (!ix) return;
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        if (!ix->terms[i]) continue;
        gv_post_free(&ix->terms[i]->pl);
        gv_free(ix->terms[i]);
    }
    gv_free(ix->terms);
    gv_term_map_free(&ix->names);
    if (ix->cap_docs) {
        gv_free(ix->len);
        gv_free(ix->ids);
    }
    for (uint32_t d = 0; ix->fwd && d < ix->n_docs; d++) gv_free(ix->fwd[d]);
    gv_free(ix->fwd);
    gv_free(ix->spare);
    gv_id_map_free(&ix->slots);
    gv_free(ix->dict);
    gv_pf_unref(ix->base.pf);
    pthread_rwlock_destroy(&ix->rwlock);
    pthread_mutex_destroy(&ix->dict_mu);
    tokenizer_destroy(ix->tokenizer);
    gv_free(ix);
}

size_t gv_text_memory(const GV_BM25Index *ix) {
    size_t sum = sizeof(*ix) + ix->cap_terms * sizeof(*ix->terms) + ix->names.cap * sizeof(GV_TermMapSlot) +
                 (size_t)ix->cap_docs * (sizeof(*ix->len) + sizeof(*ix->fwd) + (ix->ids ? sizeof(*ix->ids) : 0)) +
                 ix->slots.cap * sizeof(GV_IdMapSlot) + ix->cap_spare * sizeof(*ix->spare);
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        const GV_TextTerm *t = __atomic_load_n(&ix->terms[i], __ATOMIC_ACQUIRE);
        if (t) sum += sizeof(*t) + (i < ix->base.n_terms ? 0 : strlen(t->name) + 1) + gv_post_bytes(&t->pl);
    }
    for (uint32_t d = 0; ix->fwd && d < ix->n_docs; d++) {
        uint32_t len = 0;
        if (ix->fwd[d]) memcpy(&len, ix->fwd[d], 4);
        sum += len ? len + 4u : 0;
    }
    return sum;
}

double gv_text_avgdl(const GV_BM25Index *ix) {
    return ix->live_docs > 0 && ix->total_len > 0 ? (double)ix->total_len / (double)ix->live_docs : 1.0;
}

float gv_text_impact(const GV_BM25Index *ix, uint32_t tf, uint32_t len, double avgdl) {
    double norm = ix->config.k1 * (1.0 - ix->config.b + ix->config.b * ((double)len / avgdl));
    return (float)((double)tf / ((double)tf + norm));
}

/** @brief Record of snapshot term @p id. */
static const uint8_t *text_base_rec(const GV_TextBase *b, uint32_t id) { return b->terms + (size_t)id * 32u; }

const char *gv_text_term_name(const GV_BM25Index *ix, uint32_t id) {
    if (id >= ix->base.n_terms) return ix->terms[id]->name;
    return ix->base.names + gv_get_u64(text_base_rec(&ix->base, id) + 8);
}

size_t gv_text_term_df(const GV_BM25Index *ix, uint32_t id) {
    const GV_TextTerm *t = __atomic_load_n(&ix->terms[id], __ATOMIC_ACQUIRE);
    return t ? t->pl.count : (size_t)gv_get_u64(text_base_rec(&ix->base, id) + 24);
}

/** @brief Id of the snapshot term called @p name, or GV_TEXT_NO_TERM. */
static uint32_t text_base_find(const GV_BM25Index *ix, const char *name, uint32_t hash) {
    const GV_TextBase *b = &ix->base;
    if (b->n_terms == 0) return GV_TEXT_NO_TERM;
    for (size_t n = 0, at = hash & b->mask; n <= b->mask; n++, at = (at + 1) & b->mask) {
        uint32_t t = gv_get_u32(b->slots + at * 4);
        if (t == 0) break;
        if (gv_get_u32(text_base_rec(b, t - 1)) == hash && strcmp(gv_text_term_name(ix, t - 1), name) == 0) return t - 1;
    }
    return GV_TEXT_NO_TERM;
}

/** @brief Fill @p t from the snapshot, checking everything queries rely on; 0 or -1. */
static int text_base_load(const GV_BM25Index *ix, uint32_t id, GV_TextTerm *t) {
    const GV_TextBase *b = &ix->base;
    const uint8_t *rec = text_base_rec(b, id);
    uint32_t n = gv_get_u32(rec + 4);
    uint64_t first = gv_get_u64(rec + 16), df = gv_get_u64(rec + 24);
    if (gv_pf_touch(b->pf, b->blocks_at + first * GV_TEXT_BLOCK_BYTES, (uint64_t)n * GV_TEXT_BLOCK_BYTES) != 0) return -1;
    t->pl.blk = gv_calloc(n, sizeof(*t->pl.blk));
    if (ix->positions) t->pl.pos = gv_calloc(n, sizeof(*t->pl.pos));
    if (!t->pl.blk || (ix->positions && !t->pl.pos)) return -1;
    t->pl.n = t->pl.cap = n;
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *r = b->blocks + (first + i) * GV_TEXT_BLOCK_BYTES;
        GV_PostBlock *k = &t->pl.blk[i];
        uint32_t shape = gv_get_u32(r + 16), pos_len = gv_get_u32(r + 20);
        uint64_t off = gv_get_u64(r + 24), at = b->blocks_at + (first + i) * GV_TEXT_BLOCK_BYTES;
        *k = (GV_PostBlock){.first = gv_get_u32(r), .last = gv_get_u32(r + 4), .hi = gv_post_float(gv_get_u32(r + 8)),
                            .lo = gv_post_float(gv_get_u32(r + 12)), .count = (uint16_t)(shape & 0xFFFF),
                            .doc_w = (uint8_t)(shape >> 16), .val_w = (uint8_t)(shape >> 24)};
        uint64_t bytes = (uint64_t)k->count * ((uint64_t)k->doc_w + k->val_w);
        if ((k->doc_w != 2 && k->doc_w != 4) || (k->val_w != 1 && k->val_w != 4) || k->count == 0 ||
            k->count > GV_POST_BLOCK || k->last >= b->n_docs || (i > 0 && k->first <= t->pl.blk[i - 1].last) ||
            off > b->data_len || bytes + pos_len > b->data_len - off || (!ix->positions && pos_len))
            return gv_pf_reject(b->pf, at);
        if (gv_pf_touch(b->pf, b->data_at + off, bytes + pos_len) != 0) return -1;
        k->data = (uint8_t *)(uintptr_t)(b->data + off);
        if (ix->positions) t->pl.pos[i] = (GV_PosBlock){k->data + bytes, pos_len, 0};
        if (!GV_LITTLE_ENDIAN && gv_text_block_native(k) != 0) return -1;
        if (!gv_post_block_valid(k)) return gv_pf_reject(b->pf, at);
        sum += k->count;
    }
    t->pl.count = (size_t)sum;
    return sum == df ? 0 : gv_pf_reject(b->pf, b->blocks_at + first * GV_TEXT_BLOCK_BYTES);
}

GV_TextTerm *gv_text_term_by_id(const GV_BM25Index *ix, uint32_t id) {
    GV_TextTerm *t = __atomic_load_n(&ix->terms[id], __ATOMIC_ACQUIRE);
    if (t) return t;
    GV_TextTerm *fresh = gv_calloc(1, sizeof(*fresh));
    if (!fresh) return NULL;
    fresh->id = id;
    fresh->name = gv_text_term_name(ix, id);
    if (text_base_load(ix, id, fresh) != 0) {
        gv_post_free(&fresh->pl);
        gv_free(fresh);
        return NULL;
    }
    if (__atomic_compare_exchange_n(&ix->terms[id], &t, fresh, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return fresh;
    gv_post_free(&fresh->pl);
    gv_free(fresh);
    return t;
}

uint32_t gv_text_term_id(const GV_BM25Index *ix, const char *name) {
    uint32_t h = hash_str(name);
    const GV_TextTerm *t = gv_term_map_get(&ix->names, name, h);
    return t ? t->id : text_base_find(ix, name, h);
}

GV_TextTerm *gv_text_term_make(GV_BM25Index *ix, const char *name) {
    uint32_t id = gv_text_term_id(ix, name);
    if (id != GV_TEXT_NO_TERM) return gv_text_term_by_id(ix, id);
    if (ix->n_terms >= UINT32_MAX / 4) return NULL;
    if (ix->n_terms == ix->cap_terms) {
        uint32_t cap = ix->cap_terms ? ix->cap_terms * 2 : 64;
        GV_TextTerm **nt = gv_realloc(ix->terms, cap * sizeof(*nt));
        if (!nt) return NULL;
        ix->terms = nt;
        ix->cap_terms = cap;
    }
    size_t len = strlen(name) + 1;
    GV_TextTerm *t = gv_calloc(1, sizeof(*t) + len);
    if (!t) return NULL;
    memcpy(t + 1, name, len);
    t->name = (const char *)(t + 1);
    t->id = ix->n_terms;
    if (gv_term_map_insert(&ix->names, t->name, hash_str(name), t) != 0) {
        gv_free(t);
        return NULL;
    }
    ix->terms[ix->n_terms++] = t;
    return t;
}

uint32_t gv_text_doc(const GV_BM25Index *ix, size_t doc_id) {
    if (ix->ids) {
        size_t d = gv_id_map_get(&ix->slots, doc_id);
        return d == GV_ID_MAP_NONE ? GV_TEXT_ABSENT : (uint32_t)d;
    }
    return doc_id < ix->n_docs && ix->len[doc_id] != GV_TEXT_ABSENT ? (uint32_t)doc_id : GV_TEXT_ABSENT;
}

/** @brief Make the document arrays writable with room for @p need entries; 0 or -1. */
static int text_docs_reserve(GV_BM25Index *ix, uint32_t need) {
    if (ix->cap_docs >= need && ix->cap_docs > 0) return 0;
    uint64_t want = (uint64_t)ix->cap_docs + ix->cap_docs / 2;
    if (want < need) want = need;
    if (want < 64) want = 64;
    if (want > UINT32_MAX - 1) want = UINT32_MAX - 1;
    uint32_t cap = (uint32_t)want;
    uint32_t *len = gv_alloc((size_t)cap * sizeof(*len));
    uint64_t *ids = ix->ids ? gv_alloc((size_t)cap * sizeof(*ids)) : NULL;
    uint32_t kept = ix->fwd ? ix->n_docs : 0;
    uint8_t **fwd = gv_realloc(ix->fwd, (size_t)cap * sizeof(*fwd));
    if (fwd) {
        memset(fwd + kept, 0, ((size_t)cap - kept) * sizeof(*fwd));
        ix->fwd = fwd;
    }
    if (!len || !fwd || (ix->ids && !ids)) {
        gv_free(len);
        gv_free(ids);
        return -1;
    }
    if (ix->n_docs) memcpy(len, ix->len, ix->n_docs * sizeof(*len));
    if (ids) memcpy(ids, ix->ids, ix->n_docs * sizeof(*ids));
    if (ix->cap_docs) {
        gv_free(ix->len);
        gv_free(ix->ids);
    }
    ix->len = len;
    ix->ids = ids;
    ix->cap_docs = cap;
    return 0;
}

/** @brief Remember the free document number @p d; when that fails it is only wasted. */
static void text_spare(GV_BM25Index *ix, uint32_t d) {
    if (gv_array_reserve(&ix->spare, sizeof(*ix->spare), ix->n_spare, &ix->cap_spare) != 0) return;
    ix->spare[ix->n_spare++] = d;
}

/** @brief Stop using public ids as document numbers; 0 or -1 with nothing changed. */
static int text_map_ids(GV_BM25Index *ix) {
    uint64_t *ids = gv_alloc((size_t)ix->cap_docs * sizeof(*ids));
    GV_IdMap map = {0};
    if (!ids || gv_id_map_reserve(&map, ix->live_docs + 1) != 0) {
        gv_free(ids);
        return -1;
    }
    for (uint32_t d = 0; d < ix->n_docs; d++) {
        ids[d] = d;
        if (ix->len[d] != GV_TEXT_ABSENT) (void)gv_id_map_put(&map, d, d);
        else text_spare(ix, d);
    }
    ix->ids = ids;
    ix->slots = map;
    return 0;
}

uint32_t gv_text_doc_make(GV_BM25Index *ix, uint64_t doc_id) {
    if (text_docs_reserve(ix, ix->n_docs + 1) != 0) return GV_TEXT_ABSENT;
    if (!ix->ids) {
        if (doc_id < ix->n_docs) return (uint32_t)doc_id;
        if ((ix->dense || doc_id < TEXT_DENSE * (uint64_t)ix->live_docs + TEXT_DENSE_MIN) && doc_id < UINT32_MAX - 1) {
            if (text_docs_reserve(ix, (uint32_t)doc_id + 1) != 0) return GV_TEXT_ABSENT;
            for (uint32_t d = ix->n_docs; d <= doc_id; d++) ix->len[d] = GV_TEXT_ABSENT;
            ix->n_docs = (uint32_t)doc_id + 1;
            return (uint32_t)doc_id;
        }
        if (ix->dense || text_map_ids(ix) != 0) return GV_TEXT_ABSENT;
    }
    uint32_t d = ix->n_spare ? ix->spare[ix->n_spare - 1] : ix->n_docs;
    if (d >= UINT32_MAX - 1 || gv_id_map_put(&ix->slots, doc_id, d) != 0) return GV_TEXT_ABSENT;
    if (ix->n_spare) ix->n_spare--;
    else ix->n_docs++;
    ix->ids[d] = doc_id;
    ix->len[d] = GV_TEXT_ABSENT;
    return d;
}

/** @brief Give document number @p d back. */
static void text_doc_release(GV_BM25Index *ix, uint32_t d) {
    gv_free(ix->fwd[d]);
    ix->fwd[d] = NULL;
    ix->len[d] = GV_TEXT_ABSENT;
    if (!ix->ids) return;
    gv_id_map_remove(&ix->slots, ix->ids[d]);
    text_spare(ix, d);
}

const uint8_t *gv_text_forward(const GV_BM25Index *ix, uint32_t d, const uint8_t **end) {
    const GV_TextBase *b = &ix->base;
    if (ix->fwd && ix->fwd[d]) {
        uint32_t len;
        memcpy(&len, ix->fwd[d], 4);
        *end = ix->fwd[d] + 4 + len;
        return ix->fwd[d] + 4;
    }
    if (d >= b->n_docs || gv_pf_touch(b->pf, b->fwd_off_at + (uint64_t)d * 8, 16) != 0) return NULL;
    uint64_t from = gv_get_u64(b->fwd_off + (size_t)d * 8), to = gv_get_u64(b->fwd_off + (size_t)d * 8 + 8);
    if (from >= to || to > b->fwd_len) {
        (void)gv_pf_reject(b->pf, b->fwd_off_at + (uint64_t)d * 8);
        return NULL;
    }
    if (gv_pf_touch(b->pf, b->fwd_at + from, to - from) != 0) return NULL;
    *end = b->fwd + to;
    return b->fwd + from;
}

/** @brief Drop document @p d and its postings; 0, or -1 when damaged or out of memory (retry is safe). */
static int text_drop(GV_BM25Index *ix, uint32_t d) {
    const uint8_t *end = NULL, *p = gv_text_forward(ix, d, &end);
    uint32_t n = 0, id = 0;
    if (!p || !(p = gv_varint_get(p, end, &n)) || text_docs_reserve(ix, ix->n_docs) != 0) return -1;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t step;
        if (!(p = gv_varint_get(p, end, &step))) return -1;
        id += step;
        if (id >= ix->n_terms) return -1;
        GV_TextTerm *t = gv_text_term_by_id(ix, id);
        int rc = t ? gv_post_remove(&t->pl, d) : -1;
        if (rc < 0) return -1;
        if (rc == 0) {
            ix->postings--;
            ix->live_terms -= t->pl.count == 0;
        }
    }
    ix->total_len -= ix->len[d];
    ix->live_docs--;
    text_doc_release(ix, d);
    return 0;
}

int bm25_remove_document(GV_BM25Index *ix, size_t doc_id) {
    if (!ix) return -1;
    pthread_rwlock_wrlock(&ix->rwlock);
    uint32_t d = gv_text_doc(ix, doc_id);
    int rc = d == GV_TEXT_ABSENT ? -1 : text_drop(ix, d);
    pthread_rwlock_unlock(&ix->rwlock);
    return rc;
}

/** @brief Order hits by term, then position. */
static int text_hit_cmp(const void *a, const void *b) {
    const TextHit *x = a, *y = b;
    if (x->term != y->term) return x->term < y->term ? -1 : 1;
    return (x->pos > y->pos) - (x->pos < y->pos);
}

/** @brief Recompute every block bound for the current average length. */
static void text_retune(GV_BM25Index *ix) {
    double avgdl = gv_text_avgdl(ix);
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        GV_TextTerm *t = gv_text_term_by_id(ix, i);
        if (!t) return;
    }
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        GV_PostList *pl = &ix->terms[i]->pl;
        for (uint32_t b = 0; b < pl->n; b++) {
            uint32_t docs[GV_POST_BLOCK], tf[GV_POST_BLOCK];
            float hi = 0.0f;
            gv_post_unpack(&pl->blk[b], docs, tf);
            for (uint32_t j = 0; j < pl->blk[b].count; j++) {
                float v = gv_text_impact(ix, tf[j], ix->len[docs[j]], avgdl);
                if (v > hi) hi = v;
            }
            pl->blk[b].hi = hi;
        }
    }
    ix->ref_avgdl = avgdl;
}

/** @brief Keep bounds tight as documents come in, at a cost proportional to the postings added. */
static void text_maybe_retune(GV_BM25Index *ix, size_t added) {
    double avgdl = gv_text_avgdl(ix);
    ix->since_tune += added;
    if (ix->ref_avgdl <= 0.0) ix->ref_avgdl = avgdl;
    if (ix->since_tune < ix->postings / 2) return;
    ix->since_tune = 0;
    if (avgdl > ix->ref_avgdl * 1.05 || avgdl < ix->ref_avgdl * 0.95) text_retune(ix);
}

/** @brief Term list blob: u32 bytes, varint count, ascending ids as varint steps. */
static uint8_t *text_forward_blob(const uint32_t *terms, uint32_t n) {
    uint8_t *blob = gv_alloc(4 + 5 + (size_t)n * 5);
    if (!blob) return NULL;
    uint8_t *p = gv_varint_put(blob + 4, n);
    for (uint32_t i = 0, prev = 0; i < n; prev = terms[i++]) p = gv_varint_put(p, terms[i] - prev);
    uint32_t len = (uint32_t)(p - blob - 4);
    memcpy(blob, &len, 4);
    uint8_t *tight = gv_realloc(blob, 4 + (size_t)len);
    return tight ? tight : blob;
}

/** @brief Add the postings of document @p d from @p hits sorted by term; the distinct terms go to @p terms. 0 or -1. */
static int text_add_postings(GV_BM25Index *ix, uint32_t d, uint32_t len, const TextHit *hits, size_t n, uint32_t *terms,
                             uint32_t *n_terms, uint8_t *enc) {
    double ref = ix->ref_avgdl > 0.0 ? ix->ref_avgdl : (len ? (double)len : 1.0);
    ix->ref_avgdl = ref;
    for (size_t i = 0, j; i < n; i = j) {
        uint8_t *p = enc;
        for (j = i; j < n && hits[j].term == hits[i].term; j++)
            if (ix->positions) p = gv_varint_put(p, hits[j].pos - (j > i ? hits[j - 1].pos : 0));
        GV_Post post = {.val = (uint32_t)(j - i), .impact = gv_text_impact(ix, (uint32_t)(j - i), len, ref),
                        .pos = ix->positions ? enc : NULL, .pos_len = (uint32_t)(p - enc)};
        GV_PostList *pl = &ix->terms[hits[i].term]->pl;
        if (gv_post_add(pl, d, &post) != 0) return -1;
        ix->live_terms += pl->count == 1;
        ix->postings++;
        terms[(*n_terms)++] = hits[i].term;
    }
    return 0;
}

int gv_text_put(GV_BM25Index *ix, size_t doc_id, const GV_TextWord *words, size_t n) {
    if (doc_id == SIZE_MAX || n >= UINT32_MAX / 8) return -1;
    TextHit *hits = gv_alloc((n + 1) * sizeof(*hits));
    uint32_t *terms = gv_alloc((n + 1) * sizeof(*terms)), n_terms = 0;
    uint8_t *enc = gv_alloc((n + 1) * 5), *blob = NULL;
    int rc = -1;
    if (!hits || !terms || !enc) goto out;

    pthread_rwlock_wrlock(&ix->rwlock);
    uint32_t d = gv_text_doc(ix, doc_id);
    if (d != GV_TEXT_ABSENT && text_drop(ix, d) != 0) goto unlock;
    for (size_t i = 0; i < n; i++) {
        GV_TextTerm *t = words[i].position < UINT32_MAX ? gv_text_term_make(ix, words[i].text) : NULL;
        if (!t) goto unlock;
        hits[i] = (TextHit){t->id, (uint32_t)words[i].position};
    }
    qsort(hits, n, sizeof(*hits), text_hit_cmp);
    if ((d = gv_text_doc_make(ix, doc_id)) == GV_TEXT_ABSENT) goto unlock;
    rc = text_add_postings(ix, d, (uint32_t)n, hits, n, terms, &n_terms, enc);
    if (rc == 0 && (blob = text_forward_blob(terms, n_terms)) == NULL) rc = -1;
    if (rc != 0) {
        for (uint32_t i = 0; i < n_terms; i++) {
            GV_PostList *pl = &ix->terms[terms[i]]->pl;
            if (gv_post_remove(pl, d) != 0) continue;
            ix->postings--;
            ix->live_terms -= pl->count == 0;
        }
        text_doc_release(ix, d);
        goto unlock;
    }
    ix->fwd[d] = blob;
    ix->len[d] = (uint32_t)n;
    ix->live_docs++;
    ix->total_len += n;
    text_maybe_retune(ix, n_terms);
unlock:
    pthread_rwlock_unlock(&ix->rwlock);
out:
    gv_free(enc);
    gv_free(terms);
    gv_free(hits);
    return rc;
}

int gv_text_tokens_add(GV_TextTokens *t, const char *word, const char *raw, size_t position, size_t start, size_t end) {
    size_t n = strlen(word) + 1, m = raw == word ? 0 : strlen(raw) + 1;
    if (t->cap - t->len < n + m) {
        size_t cap = (t->cap + n + m) * 2;
        char *nb = gv_realloc(t->buf, cap);
        if (!nb) return -1;
        t->buf = nb;
        t->cap = cap;
    }
    if (gv_array_reserve(&t->v, sizeof(*t->v), t->n, &t->cap_v) != 0) return -1;
    t->v[t->n++] = (GV_TextToken){t->len, t->len + (m ? n : 0), position, start, end};
    memcpy(t->buf + t->len, word, n);
    if (m) memcpy(t->buf + t->len + n, raw, m);
    t->len += n + m;
    return 0;
}

void gv_text_tokens_free(GV_TextTokens *t) {
    gv_free(t->buf);
    gv_free(t->v);
    memset(t, 0, sizeof(*t));
}

/** @brief Copy the term list of document @p d out of the snapshot; NULL when damaged or out of memory. */
static uint8_t *text_forward_own(const GV_BM25Index *ix, uint32_t d) {
    const uint8_t *end = NULL, *p = gv_text_forward(ix, d, &end);
    uint32_t len = p ? (uint32_t)(end - p) : 0;
    uint8_t *blob = p ? gv_alloc(4 + (size_t)len) : NULL;
    if (!blob) return NULL;
    memcpy(blob, &len, 4);
    memcpy(blob + 4, p, len);
    return blob;
}

/** @brief gv_text_renumber() under the write lock. */
static int text_renumber(GV_BM25Index *ix, const uint32_t *map, size_t n_map, uint32_t n_new) {
    uint32_t prev = 0, live = 0;
    if (ix->ids || text_docs_reserve(ix, ix->n_docs) != 0) return -1;
    for (uint32_t d = 0; d < ix->n_docs; d++) {
        if (ix->len[d] == GV_TEXT_ABSENT) continue;
        if (d >= n_map || map[d] >= n_new || map[d] > d || (live++ > 0 && map[d] <= prev)) return -1;
        prev = map[d];
        if (!ix->fwd[d] && !(ix->fwd[d] = text_forward_own(ix, d))) return -1;
    }
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        GV_TextTerm *t = gv_text_term_by_id(ix, i);
        if (!t || gv_post_renumber(&t->pl, map) != 0) return -1;
    }
    for (uint32_t d = 0; d < ix->n_docs; d++) {
        uint32_t len = ix->len[d];
        uint8_t *fwd = ix->fwd[d];
        if (len == GV_TEXT_ABSENT) continue;
        ix->len[d] = GV_TEXT_ABSENT;
        ix->fwd[d] = NULL;
        ix->len[map[d]] = len;
        ix->fwd[map[d]] = fwd;
    }
    if (n_new < ix->n_docs) ix->n_docs = n_new;
    ix->base.n_docs = 0;
    return 0;
}

int gv_text_renumber(GV_BM25Index *ix, const uint32_t *map, size_t n_map, uint32_t n_new) {
    pthread_rwlock_wrlock(&ix->rwlock);
    int rc = text_renumber(ix, map, n_map, n_new);
    pthread_rwlock_unlock(&ix->rwlock);
    return rc;
}

int gv_text_put_tokens(GV_BM25Index *ix, size_t doc_id, const GV_TextTokens *t) {
    GV_TextWord *words = gv_alloc((t->n + 1) * sizeof(*words));
    if (!words) return -1;
    for (size_t i = 0; i < t->n; i++) words[i] = (GV_TextWord){t->buf + t->v[i].text, t->v[i].position};
    int rc = gv_text_put(ix, doc_id, words, t->n);
    gv_free(words);
    return rc;
}

int gv_text_load_doc(GV_BM25Index *ix, uint64_t doc_id, uint64_t len) {
    if (doc_id >= SIZE_MAX || len >= GV_TEXT_ABSENT || gv_text_doc(ix, (size_t)doc_id) != GV_TEXT_ABSENT) return -1;
    uint32_t d = gv_text_doc_make(ix, doc_id);
    if (d == GV_TEXT_ABSENT) return -1;
    ix->len[d] = (uint32_t)len;
    ix->live_docs++;
    ix->total_len += (size_t)len;
    ix->ref_avgdl = gv_text_avgdl(ix);
    return 0;
}

int gv_text_load_posting(GV_BM25Index *ix, GV_TextTerm *t, uint64_t doc_id, uint64_t tf, const uint8_t *pos, uint32_t pos_len) {
    uint32_t d = doc_id < SIZE_MAX ? gv_text_doc(ix, (size_t)doc_id) : GV_TEXT_ABSENT;
    if (d == GV_TEXT_ABSENT || tf > UINT32_MAX) return -1;
    GV_Post p = {.val = (uint32_t)tf, .impact = gv_text_impact(ix, (uint32_t)tf, ix->len[d], ix->ref_avgdl), .pos = pos,
                 .pos_len = pos_len};
    if (gv_post_add(&t->pl, d, &p) != 0) return -1;
    ix->live_terms += t->pl.count == 1;
    ix->postings++;
    return 0;
}

int gv_text_build_forward(GV_BM25Index *ix) {
    uint64_t *at = gv_calloc((size_t)ix->n_docs + 2, sizeof(*at));
    uint32_t *flat = gv_alloc((ix->postings + 1) * sizeof(*flat));
    int rc = at && flat ? 0 : -1;
    for (int fill = 0; fill < 2 && rc == 0; fill++) {
        for (uint32_t i = 0; i < ix->n_terms; i++) {
            const GV_PostList *pl = &ix->terms[i]->pl;
            for (uint32_t b = 0; b < pl->n; b++) {
                uint32_t docs[GV_POST_BLOCK], tf[GV_POST_BLOCK];
                gv_post_unpack(&pl->blk[b], docs, tf);
                for (uint32_t j = 0; j < pl->blk[b].count; j++) {
                    if (fill) flat[at[docs[j] + 1]++] = i;
                    else at[docs[j] + 2]++;
                }
            }
        }
        for (uint32_t d = 0; !fill && d < ix->n_docs; d++) at[d + 2] += at[d + 1];
    }
    for (uint32_t d = 0; rc == 0 && d < ix->n_docs; d++) {
        if (ix->len[d] == GV_TEXT_ABSENT) continue;
        ix->fwd[d] = text_forward_blob(flat + at[d], (uint32_t)(at[d + 1] - at[d]));
        if (!ix->fwd[d]) rc = -1;
    }
    gv_free(flat);
    gv_free(at);
    return rc;
}
