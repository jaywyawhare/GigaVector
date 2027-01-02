/**
 * @file text_query.c
 * @brief Ranked and phrase queries over the text indexes (see text_index.h).
 */

#include "multimodal/text_index.h"
#include "core/memory.h"
#include "core/utils.h"
#include "multimodal/maxscore.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TEXT_FUZZY_MAX 2
#define TEXT_CHARS_MAX 64
#define TEXT_DICT_SLACK 1024u

/** A term taking part in a query. */
typedef struct {
    const GV_PostList *pl;
    const char *name;
    double idf;
    size_t clause;
} TextPart;

typedef struct {
    const GV_BM25Index *ix;
    TextPart *v;
    size_t n, cap;
    double avgdl;
} TextParts;

/** A term one clause stands for. */
typedef struct {
    uint32_t id;
    int dist;
    size_t df;
    double weight;
} TextPick;

typedef struct {
    TextPick *v;
    size_t n, max;
} TextPicks;

/** Rows of the edit distance between a fixed word and a term read one character at a time. */
typedef struct {
    uint32_t word[TEXT_CHARS_MAX];
    int len, edits;
    uint32_t term[TEXT_CHARS_MAX + 4];
    uint8_t row[TEXT_CHARS_MAX + 4][TEXT_CHARS_MAX + 1];
} TextEdits;

void text_search_options_init(GV_TextSearchOptions *opts) {
    if (opts) *opts = (GV_TextSearchOptions){.max_expansions = 64};
}

/** @brief Decode the character at @p s into @p c, malformed bytes standing for themselves; returns its length. */
static size_t text_char(const unsigned char *s, uint32_t *c) {
    size_t n = s[0] >= 0xF0 ? 4 : s[0] >= 0xE0 ? 3 : s[0] >= 0xC0 ? 2 : 1;
    uint32_t v = n == 1 ? s[0] : s[0] & (0x7Fu >> n);
    for (size_t i = 1; i < n; i++) {
        if ((s[i] & 0xC0) != 0x80) {
            *c = s[0];
            return 1;
        }
        v = v << 6 | (s[i] & 0x3F);
    }
    *c = v;
    return n;
}

/** @brief Prepare @p e for @p word; -1 when it is too long to be misspelled usefully. */
static int text_edits_init(TextEdits *e, const char *word, int edits) {
    const unsigned char *s = (const unsigned char *)word;
    for (e->len = 0; *s; e->len++) {
        if (e->len == TEXT_CHARS_MAX) return -1;
        s += text_char(s, &e->word[e->len]);
    }
    e->edits = edits;
    for (int i = 0; i <= e->len; i++) e->row[0][i] = (uint8_t)i;
    return 0;
}

/** @brief Fill row @p j (1-based) for character @p c; returns 1 when some longer term may still be close enough. */
static int text_edits_step(TextEdits *e, int j, uint32_t c) {
    uint8_t *r = e->row[j];
    const uint8_t *up = e->row[j - 1];
    int low = j;
    e->term[j - 1] = c;
    r[0] = (uint8_t)j;
    for (int i = 1; i <= e->len; i++) {
        int v = up[i - 1] + (e->word[i - 1] != c);
        if (up[i] + 1 < v) v = up[i] + 1;
        if (r[i - 1] + 1 < v) v = r[i - 1] + 1;
        if (j > 1 && i > 1 && e->word[i - 1] == e->term[j - 2] && e->word[i - 2] == c && e->row[j - 2][i - 2] + 1 < v)
            v = e->row[j - 2][i - 2] + 1;
        r[i] = (uint8_t)v;
        if (v < low) low = v;
    }
    if (low <= e->edits) return 1;
    for (int i = 0; i <= e->len; i++)
        if (up[i] < e->edits) return 1;
    return 0;
}

/** @brief Edits between the word of @p e and @p term, -1 when too many; *@p chars gets the shorter length. */
static int text_edits_to(TextEdits *e, const char *term, int *chars) {
    const unsigned char *s = (const unsigned char *)term;
    int j = 0;
    while (*s) {
        uint32_t c;
        s += text_char(s, &c);
        if (++j > e->len + e->edits || !text_edits_step(e, j, c)) return -1;
    }
    *chars = j < e->len ? j : e->len;
    return e->row[j][e->len] <= e->edits ? e->row[j][e->len] : -1;
}

int gv_text_clause_matches(const GV_TextClause *c, const char *word) {
    if (strcmp(c->text, word) == 0 || (c->also && strcmp(c->also, word) == 0)) return 1;
    if (c->match == GV_TEXT_PREFIX) return strncmp(c->text, word, strlen(c->text)) == 0;
    TextEdits e;
    int chars;
    return c->match == GV_TEXT_FUZZY && text_edits_init(&e, c->text, c->edits) == 0 &&
           text_edits_to(&e, word, &chars) >= 0 && chars > c->edits;
}

/** @brief Edits allowed for @p word under option @p fuzzy. */
static int text_fuzzy_edits(const char *word, int fuzzy) {
    if (fuzzy >= 0) return fuzzy < TEXT_FUZZY_MAX ? fuzzy : TEXT_FUZZY_MAX;
    size_t chars = 0;
    for (const unsigned char *s = (const unsigned char *)word; *s; chars++) {
        uint32_t c;
        s += text_char(s, &c);
    }
    return chars < 3 ? 0 : chars <= 5 ? 1 : 2;
}

int gv_text_clauses(const GV_TextTokens *t, const char *query, const GV_TextSearchOptions *opts, GV_TextClause **out,
                    size_t *n) {
    size_t cap = 16, cnt = 0;
    while (cap < t->n * 2) cap *= 2;
    GV_TextClause *c = gv_alloc((t->n + 1) * sizeof(*c));
    size_t *seen = gv_calloc(cap, sizeof(*seen));
    if (!c || !seen) {
        gv_free(c);
        gv_free(seen);
        return -1;
    }
    for (size_t i = 0; i < t->n; i++) {
        const char *text = t->buf + t->v[i].text, *raw = t->buf + t->v[i].raw;
        GV_TextClause q = {text, NULL, GV_TEXT_EXACT, 0};
        if (opts && ((opts->prefix == GV_TEXT_PREFIX_LAST && i + 1 == t->n) ||
                     (opts->prefix == GV_TEXT_PREFIX_STAR && query[t->v[i].end] == '*'))) {
            q = (GV_TextClause){raw, text, GV_TEXT_PREFIX, 0};
        } else if (opts && (q.edits = text_fuzzy_edits(text, opts->fuzzy)) > 0) {
            q.match = GV_TEXT_FUZZY;
        }
        size_t at = hash_str(q.text) & (cap - 1);
        while (seen[at] && (c[seen[at] - 1].match != q.match || strcmp(c[seen[at] - 1].text, q.text) != 0))
            at = (at + 1) & (cap - 1);
        if (seen[at]) continue;
        c[cnt++] = q;
        seen[at] = cnt;
    }
    gv_free(seen);
    *out = c;
    *n = cnt;
    return 0;
}

/** @brief qsort order of dictionary entries by name. */
static int text_dict_cmp(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/** @brief Drop a reference to @p d. */
static void text_dict_unref(GV_TextDict *d) {
    if (d && __atomic_sub_fetch(&d->refs, 1, __ATOMIC_ACQ_REL) == 0) gv_free(d);
}

/** @brief The sorted dictionary of @p ix, rebuilt once too many terms are missing; NULL when out of memory. */
static GV_TextDict *text_dict(GV_BM25Index *ix) {
    pthread_mutex_lock(&ix->dict_mu);
    GV_TextDict *d = ix->dict;
    if (!d || ix->n_terms - d->covered > TEXT_DICT_SLACK + d->covered / 8) {
        GV_TextDict *fresh = gv_alloc(sizeof(*fresh) + (size_t)ix->n_terms * sizeof(fresh->e[0]));
        if (fresh) {
            fresh->refs = 1;
            fresh->covered = ix->n_terms;
            fresh->n = 0;
            for (uint32_t i = 0; i < ix->n_terms; i++) {
                if (gv_text_term_df(ix, i) == 0) continue;
                fresh->e[fresh->n].name = gv_text_term_name(ix, i);
                fresh->e[fresh->n++].id = i;
            }
            qsort(fresh->e, fresh->n, sizeof(fresh->e[0]), text_dict_cmp);
            text_dict_unref(d);
            ix->dict = fresh;
        }
        d = fresh;
    }
    if (d) __atomic_add_fetch(&d->refs, 1, __ATOMIC_ACQ_REL);
    pthread_mutex_unlock(&ix->dict_mu);
    return d;
}

/** @brief First entry at or after @p from whose first @p len bytes sort at or after (@p past: after) those of @p s. */
static size_t text_dict_seek(const GV_TextDict *d, size_t from, const char *s, size_t len, int past) {
    size_t lo = from, hi = d->n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int c = strncmp(d->e[mid].name, s, len);
        if (c < 0 || (past && c == 0)) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Whether @p a is a better expansion than @p b: closer, then more frequent, then older. */
static int text_pick_before(const void *ctx, const TextPick *a, const TextPick *b) {
    (void)ctx;
    if (a->dist != b->dist) return a->dist < b->dist;
    if (a->df != b->df) return a->df > b->df;
    return a->id < b->id;
}

GV_RANK_HEAP_DEFINE(text_pick_heap, TextPick, text_pick_before)

/** @brief Offer a term to the best expansions @p p, kept as a heap with the worst first. */
static void text_pick(TextPicks *p, const GV_BM25Index *ix, uint32_t id, int dist, double weight) {
    TextPick t = {id, dist, gv_text_term_df(ix, id), weight};
    if (t.df > 0) text_pick_heap_offer(NULL, p->v, &p->n, p->max, t);
}

/** @brief Pick the terms that begin with @p c->text, and @p c->also. */
static void text_expand_prefix(const GV_BM25Index *ix, const GV_TextDict *d, const GV_TextClause *c, TextPicks *p) {
    size_t len = strlen(c->text), end = text_dict_seek(d, 0, c->text, len, 1);
    uint32_t exact = gv_text_term_id(ix, c->text), also = c->also ? gv_text_term_id(ix, c->also) : GV_TEXT_NO_TERM;
    if (exact != GV_TEXT_NO_TERM) text_pick(p, ix, exact, 0, 1.0);
    if (also != GV_TEXT_NO_TERM && also != exact) text_pick(p, ix, also, 0, 1.0);
    for (size_t i = text_dict_seek(d, 0, c->text, len, 0); i < end; i++)
        if (d->e[i].id != exact && d->e[i].id != also) text_pick(p, ix, d->e[i].id, 1, 1.0);
    for (uint32_t id = d->covered; id < ix->n_terms; id++)
        if (id != exact && id != also && strncmp(gv_text_term_name(ix, id), c->text, len) == 0) text_pick(p, ix, id, 1, 1.0);
}

/** @brief Offer @p id when it is @p dist edits away and shares at least one character with the word. */
static void text_pick_edits(const GV_BM25Index *ix, uint32_t id, int dist, int chars, TextPicks *p) {
    if (dist == 0) text_pick(p, ix, id, 0, 1.0);
    else if (dist > 0 && chars > dist) text_pick(p, ix, id, dist, 1.0 - (double)dist / (double)chars);
}

/** @brief Pick the terms within @p c->edits of @p c->text, reusing the rows of the prefix shared with the term before. */
static void text_expand_fuzzy(const GV_BM25Index *ix, const GV_TextDict *d, const GV_TextClause *c, TextPicks *p) {
    TextEdits e;
    size_t at[TEXT_CHARS_MAX + 4] = {0};
    const char *prev = "";
    int depth = 0, chars;
    if (text_edits_init(&e, c->text, c->edits) != 0) {
        uint32_t id = gv_text_term_id(ix, c->text);
        if (id != GV_TEXT_NO_TERM) text_pick(p, ix, id, 0, 1.0);
        return;
    }
    for (size_t i = 0; i < d->n;) {
        const char *name = d->e[i].name;
        size_t same = 0;
        while (name[same] && name[same] == prev[same]) same++;
        while (depth > 0 && at[depth] > same) depth--;
        int alive = 1;
        while (name[at[depth]] && alive) {
            uint32_t ch;
            size_t step = text_char((const unsigned char *)name + at[depth], &ch);
            alive = depth < e.len + e.edits && text_edits_step(&e, depth + 1, ch);
            at[depth + 1] = at[depth] + step;
            if (alive) depth++;
            else i = text_dict_seek(d, i + 1, name, at[depth + 1], 1);
        }
        prev = name;
        if (!alive) continue;
        int dist = e.row[depth][e.len];
        if (dist <= e.edits) text_pick_edits(ix, d->e[i].id, dist, depth < e.len ? depth : e.len, p);
        i++;
    }
    for (uint32_t id = d->covered; id < ix->n_terms; id++) {
        int dist = text_edits_to(&e, gv_text_term_name(ix, id), &chars);
        if (dist >= 0) text_pick_edits(ix, id, dist, chars, p);
    }
}

/** @brief Load term @p id and add it for clause @p clause with inverse document frequency @p idf; 0 or -1. */
static int text_part_add(TextParts *q, uint32_t id, size_t clause, double idf) {
    const GV_TextTerm *t = gv_text_term_by_id(q->ix, id);
    if (!t) return -1;
    if (gv_array_reserve(&q->v, sizeof(*q->v), q->n, &q->cap) != 0) return -1;
    q->v[q->n++] = (TextPart){&t->pl, t->name, idf, clause};
    return 0;
}

/** @brief Order parts by weight, heaviest first; the order never depends on how the index was built, nor do rounded sums. */
static int text_part_cmp(const void *a, const void *b) {
    const TextPart *x = a, *y = b;
    if (x->idf != y->idf) return x->idf < y->idf ? 1 : -1;
    if (x->clause != y->clause) return x->clause < y->clause ? -1 : 1;
    return strcmp(x->name, y->name);
}

/** @brief Resolve the clauses into terms; 0, or -1 when damaged or out of memory. Read lock held. */
static int text_parts(GV_BM25Index *ix, const GV_TextClause *c, size_t n, size_t max_expansions, TextParts *q) {
    double docs = (double)ix->live_docs;
    GV_TextDict *dict = NULL;
    TextPicks p = {.max = max_expansions ? max_expansions : 64};
    int rc = 0;
    *q = (TextParts){.ix = ix, .avgdl = gv_text_avgdl(ix)};
    for (size_t i = 0; i < n && rc == 0; i++) {
        if (c[i].match == GV_TEXT_EXACT) {
            uint32_t id = gv_text_term_id(ix, c[i].text);
            size_t df = id == GV_TEXT_NO_TERM ? 0 : gv_text_term_df(ix, id);
            if (df > 0) rc = text_part_add(q, id, i, gv_bm25_idf(docs, df));
            continue;
        }
        if (!dict && (dict = text_dict(ix)) == NULL) rc = -1;
        if (p.max > ix->n_terms) p.max = ix->n_terms;
        if (!p.v && rc == 0 && (p.v = gv_alloc((p.max + 1) * sizeof(*p.v))) == NULL) rc = -1;
        if (rc != 0) break;
        p.n = 0;
        if (c[i].match == GV_TEXT_PREFIX) text_expand_prefix(ix, dict, &c[i], &p);
        else text_expand_fuzzy(ix, dict, &c[i], &p);
        size_t df = 0;
        for (size_t j = 0; j < p.n; j++) df = p.v[j].df > df ? p.v[j].df : df;
        for (size_t j = 0; j < p.n && rc == 0; j++)
            rc = text_part_add(q, p.v[j].id, i, p.v[j].weight * gv_bm25_idf(docs, df));
    }
    gv_free(p.v);
    text_dict_unref(dict);
    if (rc == 0 && q->n > 1) qsort(q->v, q->n, sizeof(*q->v), text_part_cmp);
    if (rc != 0) gv_free(q->v);
    return rc;
}

/** @brief Score of document @p doc: its terms added in the order of @p ctx. */
static double text_exact(const void *ctx, uint32_t doc) {
    const TextParts *q = ctx;
    double sum = 0.0;
    uint32_t bi, at;
    for (size_t i = 0; i < q->n; i++) {
        if (!gv_post_find(q->v[i].pl, doc, &bi, &at)) continue;
        sum += gv_bm25_term_score(q->v[i].idf, gv_post_val(&q->v[i].pl->blk[bi], at), q->ix->len[doc], q->ix->config.k1,
                                  q->ix->config.b, q->avgdl);
    }
    return sum;
}

typedef struct {
    const GV_BM25Index *ix;
    GV_IdBitmap *docs;
} TextAllow;

/** @brief gv_id_bitmap_iterate callback: add the document number of @p id. */
static int text_allow_add(uint64_t id, void *ctx) {
    TextAllow *a = ctx;
    uint32_t d = id < SIZE_MAX ? gv_text_doc(a->ix, (size_t)id) : GV_TEXT_ABSENT;
    return d == GV_TEXT_ABSENT ? 0 : gv_id_bitmap_add(a->docs, d);
}

/** @brief The filter @p allow in document numbers; *@p own is set when the caller must free it. 0 or -1. */
static int text_allow(const GV_BM25Index *ix, const GV_IdBitmap *allow, GV_IdBitmap **own, const GV_IdBitmap **out) {
    *own = NULL;
    *out = allow;
    if (!allow || !ix->ids) return 0;
    if (gv_id_bitmap_cardinality(allow) > ix->live_docs) {
        int same = 1;
        for (uint32_t d = 0; same && d < ix->n_docs; d++)
            if (ix->len[d] != GV_TEXT_ABSENT && ix->ids[d] != d) same = 0;
        if (same) return 0;
    }
    TextAllow a = {ix, gv_id_bitmap_create()};
    int rc = a.docs ? 0 : -1;
    if (rc == 0 && gv_id_bitmap_cardinality(allow) <= ix->live_docs) {
        rc = gv_id_bitmap_iterate(allow, text_allow_add, &a);
    } else {
        for (uint32_t d = 0; rc == 0 && d < ix->n_docs; d++)
            if (ix->len[d] != GV_TEXT_ABSENT && gv_id_bitmap_contains(allow, ix->ids[d])) rc = gv_id_bitmap_add(a.docs, d);
    }
    if (rc != 0) {
        gv_id_bitmap_free(a.docs);
        return -1;
    }
    *own = a.docs;
    *out = a.docs;
    return 0;
}

/** @brief Best documents for the resolved terms @p q; count or -1. Read lock held. */
static int text_rank(const GV_BM25Index *ix, const TextParts *q, size_t k, const GV_TextLimits *lim, GV_BM25Result *out) {
    double k1 = ix->config.k1, b = ix->config.b;
    double drift = ix->ref_avgdl > 0.0 ? q->avgdl / ix->ref_avgdl : 1.0;
    size_t docs = ix->live_docs, n = k < docs ? k : docs;
    GV_IdBitmap *own;
    GV_MsQuery m = {.n = q->n, .k = n, .kind = GV_MS_TEXT, .norm0 = (float)(k1 * (1.0 - b)),
                    .norm1 = (float)(k1 * b / q->avgdl), .bound_scale = (float)((drift > 1.0 ? drift : 1.0) * 1.0001),
                    .len = ix->len, .ids = ix->ids, .exact = text_exact, .ctx = q};
    m.exhaustive = lim->exhaustive || !(k1 >= 0.0 && k1 < 1e6 && b >= 0.0 && b <= 1.0);
    if (text_allow(ix, lim->allow, &own, &m.allow) != 0) return -1;
    GV_MsTerm *terms = gv_alloc((q->n + 1) * sizeof(*terms));
    GV_MsHit *hits = gv_alloc((n + 1) * sizeof(*hits));
    int got = -1;
    if (terms && hits) {
        for (size_t i = 0; i < q->n; i++) terms[i] = (GV_MsTerm){q->v[i].pl, (float)(q->v[i].idf * (k1 + 1.0))};
        m.terms = terms;
        got = gv_ms_search(&m, hits);
        while (got > 0 && !(hits[got - 1].score > 0.0)) got--;
        for (int i = 0; i < got; i++)
            out[i] = (GV_BM25Result){ix->ids ? (size_t)ix->ids[hits[i].doc] : hits[i].doc, hits[i].score};
    }
    gv_free(hits);
    gv_free(terms);
    gv_id_bitmap_free(own);
    return got;
}

int gv_text_search(GV_BM25Index *ix, const GV_TextClause *clauses, size_t n, size_t k, const GV_TextLimits *limits,
                   GV_BM25Result *out) {
    TextParts q;
    int got = 0;
    pthread_rwlock_rdlock(&ix->rwlock);
    if (ix->live_docs > 0) {
        got = text_parts(ix, clauses, n, limits->max_expansions, &q);
        if (got == 0) {
            if (q.n > 0) got = text_rank(ix, &q, k, limits, out);
            gv_free(q.v);
        }
    }
    if (gv_pf_damaged(ix->base.pf)) got = -1;
    pthread_rwlock_unlock(&ix->rwlock);
    return got;
}

int gv_text_score(GV_BM25Index *ix, const GV_TextClause *clauses, size_t n, size_t doc_id, double *score) {
    TextParts q;
    int rc = 0;
    *score = 0.0;
    pthread_rwlock_rdlock(&ix->rwlock);
    uint32_t d = gv_text_doc(ix, doc_id);
    if (d != GV_TEXT_ABSENT && (rc = text_parts(ix, clauses, n, 0, &q)) == 0) {
        *score = text_exact(&q, d);
        gv_free(q.v);
    }
    if (gv_pf_damaged(ix->base.pf)) rc = -1;
    pthread_rwlock_unlock(&ix->rwlock);
    return rc;
}

/** A word of a phrase while it is being matched. */
typedef struct {
    const GV_PostList *pl;
    size_t offset;          /**< Distance from the first word. */
    uint32_t bi, at;        /**< Posting of the current document. */
    uint32_t *pos;
    size_t n_pos, cap_pos;
} TextPhraseWord;

/** @brief Decode the positions of the current posting of @p w; 0 or -1. */
static int text_phrase_positions(TextPhraseWord *w) {
    size_t n = gv_post_val(&w->pl->blk[w->bi], w->at);
    uint32_t len = 0, at = 0, step;
    const uint8_t *p = gv_post_positions(w->pl, w->bi, w->at, &len), *end = p + (p ? len : 0);
    if (!p || n > len) return -1;
    if (n > w->cap_pos) {
        uint32_t *np = gv_realloc(w->pos, n * 2 * sizeof(*np));
        if (!np) return -1;
        w->pos = np;
        w->cap_pos = n * 2;
    }
    for (size_t i = 0; i < n; i++) {
        if (!(p = gv_varint_get(p, end, &step))) return -1;
        w->pos[i] = at += step;
    }
    w->n_pos = n;
    return 0;
}

/** @brief Count the places where all words stand in order, listing them in @p starts when given; -1 on error. */
static long text_phrase_match(TextPhraseWord *w, size_t n, size_t *starts) {
    long found = 0;
    for (size_t t = 0; t < n; t++)
        if (text_phrase_positions(&w[t]) != 0) return -1;
    for (size_t i = 0; i < w[0].n_pos; i++) {
        size_t t = 1;
        for (; t < n; t++) {
            uint64_t want = (uint64_t)w[0].pos[i] + w[t].offset;
            size_t lo = 0, hi = w[t].n_pos;
            while (lo < hi) {
                size_t mid = lo + (hi - lo) / 2;
                if (w[t].pos[mid] < want) lo = mid + 1;
                else hi = mid;
            }
            if (lo == w[t].n_pos || w[t].pos[lo] != want) break;
        }
        if (t < n) continue;
        if (starts) starts[found] = w[0].pos[i];
        else return 1;
        found++;
    }
    return found;
}

/** @brief Move every word to document @p doc; 1 when all contain it. */
static int text_phrase_seek(TextPhraseWord *w, size_t n, uint32_t doc) {
    for (size_t t = 0; t < n; t++) {
        w[t].bi = gv_post_block(w[t].pl, w[t].bi, doc);
        if (w[t].bi == w[t].pl->n) return 0;
        int at = gv_post_in_block(&w[t].pl->blk[w[t].bi], doc);
        if (at < 0) return 0;
        w[t].at = (uint32_t)at;
    }
    return 1;
}

/** @brief Whether @p a ranks before @p b. */
static int text_result_before(const void *ctx, const GV_BM25Result *a, const GV_BM25Result *b) {
    (void)ctx;
    return a->score != b->score ? a->score > b->score : a->doc_id < b->doc_id;
}

/** @brief qsort order of results, best first. */
static int text_result_cmp(const void *a, const void *b) {
    return text_result_before(NULL, a, b) ? -1 : text_result_before(NULL, b, a);
}

GV_RANK_HEAP_DEFINE(text_result_heap, GV_BM25Result, text_result_before)

/** @brief Walk the rarest word and keep the best documents that hold the phrase; count or -1. Read lock held. */
static int text_phrase_run(const GV_BM25Index *ix, const TextParts *q, TextPhraseWord *w, size_t n, size_t k,
                           const GV_IdBitmap *allow, GV_BM25Result *out) {
    size_t got = 0, rare = 0;
    for (size_t t = 1; t < n; t++)
        if (w[t].pl->count < w[rare].pl->count) rare = t;
    const GV_PostList *pl = w[rare].pl;
    for (uint32_t b = 0; b < pl->n; b++) {
        if (allow) {
            uint64_t next = gv_id_bitmap_next(allow, pl->blk[b].first);
            if (next > pl->blk[b].last) continue;
        }
        for (uint32_t i = 0; i < pl->blk[b].count; i++) {
            uint32_t d = gv_post_doc(&pl->blk[b], i);
            if ((allow && !gv_id_bitmap_contains(allow, d)) || !text_phrase_seek(w, n, d)) continue;
            GV_BM25Result r = {ix->ids ? (size_t)ix->ids[d] : d, text_exact(q, d)};
            if (got == k && !text_result_before(NULL, &r, &out[0])) continue;
            long hit = text_phrase_match(w, n, NULL);
            if (hit < 0) return -1;
            if (hit > 0) text_result_heap_offer(NULL, out, &got, k, r);
        }
    }
    qsort(out, got, sizeof(*out), text_result_cmp);
    return (int)got;
}

/** @brief List every occurrence of the phrase in the results; 0, or -1 with nothing allocated. */
static int text_phrase_starts(const GV_BM25Index *ix, TextPhraseWord *w, size_t n, const GV_BM25Result *r, int got,
                              size_t **starts, size_t *n_starts) {
    for (int i = 0; i < got; i++) {
        for (size_t t = 0; t < n; t++) w[t].bi = 0;
        long hits = -1;
        starts[i] = NULL;
        if (text_phrase_seek(w, n, gv_text_doc(ix, r[i].doc_id)) &&
            (starts[i] = gv_alloc((gv_post_val(&w[0].pl->blk[w[0].bi], w[0].at) + (size_t)1) * sizeof(**starts))) != NULL)
            hits = text_phrase_match(w, n, starts[i]);
        if (hits < 0) {
            for (; i >= 0; i--) gv_free(starts[i]);
            return -1;
        }
        n_starts[i] = (size_t)hits;
    }
    return 0;
}

int gv_text_phrase(GV_BM25Index *ix, const GV_TextWord *words, size_t n, size_t k, const GV_TextLimits *limits,
                   GV_BM25Result *out, size_t **starts, size_t *n_starts) {
    if (n == 0) return 0;
    TextPhraseWord *w = gv_calloc(n, sizeof(*w));
    if (!w) return -1;
    pthread_rwlock_rdlock(&ix->rwlock);
    TextParts q = {.ix = ix, .avgdl = gv_text_avgdl(ix)};
    GV_IdBitmap *own = NULL;
    const GV_IdBitmap *allow = NULL;
    int got = 0, all = 1;
    for (size_t t = 0; t < n && all && got == 0; t++) {
        uint32_t id = gv_text_term_id(ix, words[t].text);
        size_t df = id == GV_TEXT_NO_TERM ? 0 : gv_text_term_df(ix, id);
        all = df > 0;
        if (all) got = text_part_add(&q, id, t, gv_bm25_idf((double)ix->live_docs, df));
        if (all && got == 0) {
            w[t].pl = q.v[q.n - 1].pl;
            w[t].offset = words[t].position - words[0].position;
        }
    }
    if (got == 0 && all) got = text_allow(ix, limits->allow, &own, &allow);
    if (got == 0 && all) {
        qsort(q.v, q.n, sizeof(*q.v), text_part_cmp);
        got = text_phrase_run(ix, &q, w, n, k, allow, out);
        if (got > 0 && starts && text_phrase_starts(ix, w, n, out, got, starts, n_starts) != 0) got = -1;
    }
    if (got > 0 && gv_pf_damaged(ix->base.pf)) {
        for (int i = 0; starts && i < got; i++) gv_free(starts[i]);
        got = -1;
    }
    if (gv_pf_damaged(ix->base.pf)) got = -1;
    pthread_rwlock_unlock(&ix->rwlock);
    gv_id_bitmap_free(own);
    for (size_t t = 0; t < n; t++) gv_free(w[t].pos);
    gv_free(w);
    gv_free(q.v);
    return got;
}
