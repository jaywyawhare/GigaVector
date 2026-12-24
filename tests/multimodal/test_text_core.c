#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/id_bitmap.h"
#include "core/utils.h"
#include "multimodal/bm25.h"
#include "multimodal/fulltext.h"
#include "storage/page_file.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); return -1; } } while (0)

#define VOCAB 240
#define DOCS 9000
#define MAXW 40
#define KM 300

typedef struct {
    int n;
    uint16_t w[MAXW];
} Doc;

typedef struct {
    Doc d[DOCS];
    size_t id[DOCS];
    double k1, b;
} Model;

static char g_words[VOCAB][10];
static double g_cdf[VOCAB];
static uint32_t g_rng = 12345;

static uint32_t rnd(uint32_t n) { return gv_xorshift32(&g_rng) % n; }

static void make_words(void) {
    for (int i = 0; i < VOCAB; i++) {
        int dup = 1;
        while (dup) {
            int len = 2 + (int)rnd(7);
            for (int j = 0; j < len; j++) g_words[i][j] = "qzkvxw"[rnd(6)];
            g_words[i][len] = '\0';
            dup = 0;
            for (int j = 0; j < i; j++) dup |= strcmp(g_words[i], g_words[j]) == 0;
        }
        g_cdf[i] = (i ? g_cdf[i - 1] : 0) + 1.0 / (i + 1.5);
    }
}

static uint16_t pick(void) {
    double u = (double)rnd(1u << 30) / (1u << 30) * g_cdf[VOCAB - 1];
    int i = 0;
    while (g_cdf[i] < u) i++;
    return (uint16_t)i;
}

static void doc_make(Doc *d, int max) {
    d->n = (int)rnd((uint32_t)max + 1);
    for (int i = 0; i < d->n; i++) d->w[i] = pick();
}

static const char *doc_text(const Doc *d, char *buf) {
    char *p = buf;
    *p = '\0';
    for (int i = 0; i < d->n; i++) p += sprintf(p, "%s%s", i ? " " : "", g_words[d->w[i]]);
    return buf;
}

static int tf_of(const Doc *d, int w) {
    int c = 0;
    for (int i = 0; i < d->n; i++) c += d->w[i] == w;
    return c;
}

typedef struct {
    int word;
    double weight;
    int group;
} QTerm;

typedef struct {
    size_t id;
    double score;
} Hit;

static int hit_cmp(const void *a, const void *b) {
    const Hit *x = a, *y = b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return (x->id > y->id) - (x->id < y->id);
}

typedef struct {
    double idf;
    int word, group;
} Weighted;

static int phrase_at(const Doc *d, const int *ph, int n) {
    for (int i = 0; i + n <= d->n; i++) {
        int j = 0;
        while (j < n && d->w[i + j] == ph[j]) j++;
        if (j == n) return 1;
    }
    return 0;
}

static int model_search(const Model *m, const QTerm *q, int nq, const int *ph, int nph, const GV_IdBitmap *allow, Hit *out) {
    static int df[VOCAB];
    double total = 0, live = 0;
    memset(df, 0, sizeof(df));
    for (int i = 0; i < DOCS; i++) {
        if (m->d[i].n < 0) continue;
        live++;
        total += m->d[i].n;
        uint8_t seen[VOCAB] = {0};
        for (int j = 0; j < m->d[i].n; j++) {
            df[m->d[i].w[j]] += !seen[m->d[i].w[j]];
            seen[m->d[i].w[j]] = 1;
        }
    }
    double avgdl = total > 0 ? total / live : 1.0;
    Weighted *w = calloc((size_t)nq + 1, sizeof(*w));
    int nw = 0;
    for (int i = 0; i < nq; i++) {
        int big = 0;
        for (int j = 0; j < nq; j++)
            if (q[j].group == q[i].group && df[q[j].word] > big) big = df[q[j].word];
        if (df[q[i].word] == 0) continue;
        double v = q[i].weight * gv_bm25_idf(live, (size_t)big);
        int at = nw++;
        for (; at > 0 && (w[at - 1].idf < v || (w[at - 1].idf == v && w[at - 1].group == q[i].group &&
                                                strcmp(g_words[w[at - 1].word], g_words[q[i].word]) > 0)); at--)
            w[at] = w[at - 1];
        w[at] = (Weighted){v, q[i].word, q[i].group};
    }
    int n = 0;
    for (int i = 0; i < DOCS; i++) {
        const Doc *d = &m->d[i];
        if (d->n < 0 || (allow && !gv_id_bitmap_contains(allow, m->id[i])) || (nph && !phrase_at(d, ph, nph))) continue;
        double s = 0;
        for (int j = 0; j < nw; j++) {
            int tf = tf_of(d, w[j].word);
            if (tf) s += gv_bm25_term_score(w[j].idf, (size_t)tf, (size_t)d->n, m->k1, m->b, avgdl);
        }
        if (s > 0) out[n++] = (Hit){m->id[i], s};
    }
    free(w);
    qsort(out, (size_t)n, sizeof(*out), hit_cmp);
    return n;
}

static int same_bm(const GV_BM25Result *r, int n, const Hit *want, int nw, int k) {
    if (n != (nw < k ? nw : k)) return 0;
    for (int i = 0; i < n; i++)
        if (r[i].doc_id != want[i].id || fabs(r[i].score - want[i].score) > 1e-9 * want[i].score) return 0;
    return 1;
}

static int same_ft(const GV_FTResult *r, int n, const Hit *want, int nw, int k) {
    if (n != (nw < k ? nw : k)) return 0;
    for (int i = 0; i < n; i++)
        if (r[i].doc_id != want[i].id || fabsf(r[i].score - (float)want[i].score) > 1e-5f * r[i].score) return 0;
    return 1;
}

static GV_IdBitmap *random_filter(const Model *m, uint32_t one_in) {
    GV_IdBitmap *b = gv_id_bitmap_create();
    for (int i = 0; b && i < DOCS; i++)
        if (rnd(one_in) == 0) (void)gv_id_bitmap_add(b, m->id[i]);
    if (b) (void)gv_id_bitmap_add(b, 77777777);
    return b;
}

static int check(Model *m, GV_BM25Index *bm, GV_FTIndex *ft, int rounds) {
    static Hit want[DOCS];
    static GV_BM25Result br[KM];
    static GV_FTResult fr[KM];
    static const uint32_t density[] = {0, 2, 30, 1000};
    for (int r = 0; r < rounds; r++) {
        int nq = 1 + (int)rnd(r % 5 == 0 ? 10 : 4), k = r % 3 == 0 ? KM : r % 3 == 1 ? 10 : 1;
        QTerm q[10];
        const char *terms[10];
        char text[200] = "";
        int uniq = 0;
        for (int i = 0; i < nq; i++) {
            int w = r % 4 == 0 ? (int)rnd(6) : r % 4 == 1 ? (int)rnd(VOCAB) : pick(), dup = 0;
            for (int j = 0; j < uniq; j++) dup |= q[j].word == w;
            strcat(strcat(text, g_words[w]), " ");
            if (dup) continue;
            terms[uniq] = g_words[w];
            q[uniq] = (QTerm){w, 1.0, uniq};
            uniq++;
        }
        GV_TextSearchOptions o;
        text_search_options_init(&o);
        uint32_t one_in = density[r % 4];
        GV_IdBitmap *f = one_in ? random_filter(m, one_in) : NULL;
        o.allow = f;
        int nw = model_search(m, q, uniq, NULL, 0, f, want);
        int n = bm25_search_opts(bm, text, (size_t)k, &o, br);
        ASSERT(same_bm(br, n, want, nw, k), "bm25 answer equals the model's");
        if (!f) ASSERT(same_bm(br, bm25_search_terms(bm, terms, (size_t)uniq, (size_t)k, br), want, nw, k), "term list answer");
        if (ft) {
            double k1 = m->k1, b = m->b;
            m->k1 = (double)1.2f;
            m->b = (double)0.75f;
            nw = model_search(m, q, uniq, NULL, 0, f, want);
            n = ft_search_opts(ft, text, (size_t)k, &o, fr);
            ASSERT(same_ft(fr, n, want, nw, k), "full-text answer equals the model's");
            int src = (int)rnd(DOCS), len = 2 + (int)rnd(2), ph[3];
            if (m->d[src].n >= len) {
                int at = (int)rnd((uint32_t)(m->d[src].n - len + 1)), distinct = 0;
                QTerm pq[3];
                text[0] = '\0';
                for (int i = 0; i < len; i++) {
                    ph[i] = m->d[src].w[at + i];
                    strcat(strcat(text, g_words[ph[i]]), " ");
                    pq[distinct] = (QTerm){ph[i], 1.0, i};
                    distinct++;
                }
                nw = model_search(m, pq, distinct, ph, len, f, want);
                n = ft_search_phrase_opts(ft, text, (size_t)k, &o, fr);
                ASSERT(same_ft(fr, n, want, nw, k), "phrase answer equals the model's");
                for (int i = 0; i < n; i++) ASSERT(fr[i].match_count > 0 && fr[i].match_positions, "phrase positions");
                ft_free_results(fr, (size_t)n);
            }
            m->k1 = k1;
            m->b = b;
        }
        gv_id_bitmap_free(f);
    }
    return 0;
}

static GV_FTIndex *ft_plain(void) {
    GV_FTConfig c;
    ft_config_init(&c);
    c.enable_stemming = 0;
    return ft_create(&c);
}

static int run_model(size_t id_step, int max_len, double k1, double b, int identical) {
    static Model m;
    char text[MAXW * 10], pb[256], pf[256];
    GV_BM25Config c;
    bm25_config_init(&c);
    c.k1 = m.k1 = k1;
    c.b = m.b = b;
    GV_BM25Index *bm = bm25_create(&c);
    GV_FTIndex *ft = ft_plain();
    ASSERT(bm && ft, "create");
    gv_test_make_temp_path(pb, sizeof(pb), "gv_txb", ".bm25");
    gv_test_make_temp_path(pf, sizeof(pf), "gv_txf", ".ft");
    for (int i = 0; i < DOCS; i++) {
        m.id[i] = (size_t)i * id_step + (id_step > 1 ? 5 : 0);
        doc_make(&m.d[i], max_len);
        if (identical && i > 0 && i % 50 != 0) m.d[i] = m.d[i - 1];
        doc_text(&m.d[i], text);
        ASSERT(bm25_add_document(bm, m.id[i], text) == 0 && ft_add_document(ft, m.id[i], text) == 0, "add");
    }
    ASSERT(check(&m, bm, ft, 60) == 0, "after building");
    for (int stage = 0; stage < 2; stage++) {
        for (int e = 0; e < 2500; e++) {
            int i = (int)rnd(DOCS);
            if (rnd(3) == 0) {
                int gone = m.d[i].n < 0;
                ASSERT((bm25_remove_document(bm, m.id[i]) != 0) == gone && (ft_remove_document(ft, m.id[i]) != 0) == gone,
                       "remove");
                m.d[i].n = -1;
                continue;
            }
            doc_make(&m.d[i], stage ? MAXW : max_len);
            doc_text(&m.d[i], text);
            ASSERT(bm25_update_document(bm, m.id[i], text) == 0 && ft_add_document(ft, m.id[i], text) == 0, "replace");
        }
        ASSERT(check(&m, bm, ft, 40) == 0, "after edits");
        ASSERT(bm25_save(bm, pb) == 0 && ft_save(ft, pf) == 0, "save");
        ASSERT(check(&m, bm, ft, 4) == 0, "after saving");
        bm25_destroy(bm);
        ft_destroy(ft);
        bm = bm25_load(pb);
        ft = ft_load(pf);
        ASSERT(bm && ft, "load");
        ASSERT(check(&m, bm, ft, 40) == 0, "after loading");
    }
    GV_BM25Stats st;
    size_t live = 0, posts = 0;
    for (int i = 0; i < DOCS; i++) {
        live += m.d[i].n >= 0;
        for (int w = 0; w < VOCAB && m.d[i].n > 0; w++) posts += tf_of(&m.d[i], w) > 0;
    }
    ASSERT(bm25_get_stats(bm, &st) == 0 && st.total_documents == live && st.total_postings == posts, "statistics");
    ASSERT(ft_doc_count(ft) == live, "document count");
    bm25_destroy(bm);
    ft_destroy(ft);
    remove(pb);
    remove(pf);
    return 0;
}

static int test_model_dense(void) { return run_model(1, 20, 1.2, 0.75, 0); }
static int test_model_mapped(void) { return run_model(100003, 12, 0.9, 0.4, 0); }
static int test_model_ties(void) { return run_model(1, 3, 1.2, 0.75, 1) || run_model(1, 6, 0.0, 0.5, 0); }
static int test_model_odd_config(void) { return run_model(3, 12, -0.3, 0.2, 0) || run_model(1, 12, 1.2, 1.0, 0); }

static int distance(const char *a, const char *b) {
    int n = (int)strlen(a), m = (int)strlen(b), d[20][20];
    for (int i = 0; i <= n; i++) d[i][0] = i;
    for (int j = 0; j <= m; j++) d[0][j] = j;
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= m; j++) {
            int v = d[i - 1][j - 1] + (a[i - 1] != b[j - 1]);
            if (d[i - 1][j] + 1 < v) v = d[i - 1][j] + 1;
            if (d[i][j - 1] + 1 < v) v = d[i][j - 1] + 1;
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] && d[i - 2][j - 2] + 1 < v)
                v = d[i - 2][j - 2] + 1;
            d[i][j] = v;
        }
    return d[n][m];
}

static int test_expansion(void) {
    static Model m;
    static Hit want[DOCS];
    static GV_BM25Result r[KM];
    char text[MAXW * 10], path[256];
    m.k1 = 1.2;
    m.b = 0.75;
    GV_BM25Index *bm = bm25_create(NULL);
    gv_test_make_temp_path(path, sizeof(path), "gv_txe", ".bm25");
    GV_TextSearchOptions o;
    text_search_options_init(&o);
    o.max_expansions = VOCAB;
    for (int i = 0; i < DOCS; i++) {
        m.id[i] = (size_t)i;
        m.d[i].n = -1;
    }
    for (int stage = 0; stage < 3; stage++) {
        for (int i = stage * 1000; i < stage * 1000 + 1000; i++) {
            doc_make(&m.d[i], 12);
            ASSERT(bm25_add_document(bm, m.id[i], doc_text(&m.d[i], text)) == 0, "add");
        }
        if (stage == 1) {
            ASSERT(bm25_save(bm, path) == 0, "save");
            bm25_destroy(bm);
            ASSERT((bm = bm25_load(path)) != NULL, "load");
        }
        for (int t = 0; t < 150; t++) {
            char word[12];
            QTerm q[VOCAB + 1];
            int nq = 0, w = (int)rnd(VOCAB), other = (int)rnd(VOCAB);
            strcpy(word, g_words[w]);
            if (t % 2 == 0) {
                word[1 + rnd((uint32_t)strlen(word))] = '\0';
                q[nq++] = (QTerm){other, 1.0, 0};
                for (int v = 0; v < VOCAB; v++)
                    if (strncmp(g_words[v], word, strlen(word)) == 0) q[nq++] = (QTerm){v, 1.0, 1};
                o.prefix = t % 4 == 0 ? GV_TEXT_PREFIX_LAST : GV_TEXT_PREFIX_STAR;
                o.fuzzy = 0;
                snprintf(text, sizeof(text), "%s %s%s", g_words[other], word, t % 4 == 0 ? "" : "*");
            } else {
                word[rnd((uint32_t)strlen(word))] = "qzkvxw"[rnd(6)];
                int chars = (int)strlen(word), e = t % 4 == 1 ? 1 + (int)rnd(2) : chars < 3 ? 0 : chars <= 5 ? 1 : 2;
                o.fuzzy = t % 4 == 1 ? e : GV_TEXT_FUZZY_AUTO;
                o.prefix = GV_TEXT_PREFIX_OFF;
                for (int v = 0; v < VOCAB; v++) {
                    int d = distance(word, g_words[v]), shorter = (int)strlen(g_words[v]) < chars ? (int)strlen(g_words[v]) : chars;
                    if (d == 0) q[nq++] = (QTerm){v, 1.0, 0};
                    else if (d <= e && shorter > d) q[nq++] = (QTerm){v, 1.0 - (double)d / shorter, 0};
                }
                strcpy(text, word);
            }
            int nw = model_search(&m, q, nq, NULL, 0, NULL, want);
            int k = t % 3 ? 10 : KM, n = bm25_search_opts(bm, text, (size_t)k, &o, r);
            ASSERT(same_bm(r, n, want, nw, k), t % 2 ? "fuzzy answer equals the model's" : "prefix answer equals the model's");
        }
    }
    bm25_destroy(bm);
    remove(path);
    return 0;
}

static int test_expansion_limits(void) {
    GV_BM25Index *bm = bm25_create(NULL);
    char text[64];
    for (int i = 0; i < 50; i++) {
        snprintf(text, sizeof(text), "pre%02d %s", i, i < 10 ? "pre07" : "zzz");
        ASSERT(bm25_add_document(bm, (size_t)i, text) == 0, "add");
    }
    GV_BM25Result r[50];
    GV_TextSearchOptions o;
    text_search_options_init(&o);
    ASSERT(o.max_expansions == 64 && o.prefix == GV_TEXT_PREFIX_OFF && o.fuzzy == 0 && !o.allow, "defaults");
    ASSERT(bm25_search_opts(bm, "pre", 50, &o, r) == 0, "no prefix matching unless asked for");
    o.prefix = GV_TEXT_PREFIX_LAST;
    ASSERT(bm25_search_opts(bm, "pre", 50, &o, r) == 50, "every document starts with it");
    o.max_expansions = 1;
    ASSERT(bm25_search_opts(bm, "pre", 50, &o, r) == 10, "the most frequent term wins");
    o.prefix = GV_TEXT_PREFIX_STAR;
    ASSERT(bm25_search_opts(bm, "pre zzz", 50, &o, r) == 40, "without a star the word is taken as it is");
    o.prefix = GV_TEXT_PREFIX_OFF;
    o.max_expansions = 0;
    o.fuzzy = GV_TEXT_FUZZY_AUTO;
    ASSERT(bm25_search_opts(bm, "zz", 50, &o, r) == 0, "short words are not corrected");
    ASSERT(bm25_search_opts(bm, "zzy", 50, &o, r) == 40, "one typo");
    ASSERT(bm25_search_opts(bm, "a-very-long-word-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                            50, &o, r) == 0, "overlong words");
    bm25_destroy(bm);

    GV_FTIndex *ft = ft_create(NULL);
    GV_FTResult f[4];
    ASSERT(ft_add_document(ft, 1, "she was running quickly") == 0 && ft_add_document(ft, 2, "a runner") == 0 &&
           ft_add_document(ft, 3, "rust") == 0, "add");
    o.fuzzy = 0;
    o.prefix = GV_TEXT_PREFIX_STAR;
    ASSERT(ft_search_opts(ft, "running*", 4, &o, f) == 1 && f[0].doc_id == 1, "a finished word matches its stem");
    ASSERT(ft_search_opts(ft, "run*", 4, &o, f) == 2, "prefix over stems");
    o.prefix = GV_TEXT_PREFIX_OFF;
    o.fuzzy = 1;
    ASSERT(ft_search_opts(ft, "runnign", 4, &o, f) == 0 && ft_search_opts(ft, "rusty", 4, &o, f) >= 1, "typos compare stems");
    ft_destroy(ft);
    return 0;
}

static int hl(const char *query, const char *text, size_t max, int fuzzy, int escape, const char *want) {
    GV_FTIndex *ft = ft_create(NULL);
    GV_TextSearchOptions s;
    GV_TextHighlightOptions o;
    text_search_options_init(&s);
    text_highlight_options_init(&o);
    s.fuzzy = fuzzy;
    s.prefix = GV_TEXT_PREFIX_STAR;
    o.pre_tag = "[";
    o.post_tag = "]";
    o.max_length = max;
    o.escape_html = escape;
    char *got = ft_highlight(ft, query, text, &s, &o);
    int ok = got && strcmp(got, want) == 0;
    if (!ok) fprintf(stderr, "highlight: got '%s', wanted '%s'\n", got ? got : "(null)", want);
    text_highlight_free(got);
    ft_destroy(ft);
    return ok;
}

static int test_highlight(void) {
    ASSERT(hl("fox runs", "The Fox was running. Foxes run!", 0, 0, 0, "The [Fox] was [running]. [Foxes] [run]!"), "stems, case");
    ASSERT(hl("foxs", "no match here", 0, 0, 0, "no match here"), "no match");
    ASSERT(hl("elefant", "an elephant", 0, 2, 0, "an [elephant]"), "typo");
    ASSERT(hl("ele*", "an elephant", 0, 0, 0, "an [elephant]"), "prefix");
    ASSERT(hl("bold", "<b>bold</b> & \"x\" 'y'", 0, 0, 1, "&lt;b&gt;[bold]&lt;/b&gt; &amp; &quot;x&quot; &#39;y&#39;"), "escaping");
    ASSERT(hl("", "text", 0, 0, 0, "text") && hl("x", "", 0, 0, 0, ""), "empty input");
    ASSERT(hl("alpha beta", "alpha one two three four five six seven alpha beta nine ten eleven", 25, 0, 0,
              "seven [alpha] [beta] nine"), "passage with most query words");
    ASSERT(hl("caf", "\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9 caf \xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9", 8, 0, 0,
              "[caf]"), "characters are not cut");
    ASSERT(hl("zebra", "one two three four five six", 12, 0, 0, "one two"), "beginning without a match");
    ASSERT(!ft_highlight(NULL, "a", "b", NULL, NULL) && !bm25_highlight(NULL, "a", "b", NULL, NULL), "bad arguments");
    GV_BM25Index *bm = bm25_create(NULL);
    char *s = bm25_highlight(bm, "fox", "a fox", NULL, NULL);
    ASSERT(s && strcmp(s, "a <em>fox</em>") == 0, "defaults");
    text_highlight_free(s);
    for (int t = 0; t < 400; t++) {
        Doc d;
        char text[MAXW * 10], pad[MAXW * 10 + 2];
        doc_make(&d, MAXW);
        doc_text(&d, text);
        GV_TextHighlightOptions o = {"", "", 10 + rnd(60), 0};
        s = bm25_highlight(bm, g_words[rnd(20)], text, NULL, &o);
        ASSERT(s && strlen(s) <= o.max_length, "passage length");
        snprintf(pad, sizeof(pad), " %s ", text);
        char *at = strstr(text, s);
        ASSERT(at, "passage is part of the text");
        text_highlight_free(s);
    }
    bm25_destroy(bm);
    return 0;
}

static int old_files(int version, const char *path, const Model *m) {
    FILE *fp = fopen(path, "wb");
    ASSERT(fp, "open");
    uint64_t total = 0, terms = 0, np = 0;
    int df[VOCAB] = {0};
    for (int i = 0; i < 1500; i++) {
        total += (uint64_t)m->d[i].n;
        for (int w = 0; w < VOCAB; w++) df[w] += tf_of(&m->d[i], w) > 0;
    }
    for (int w = 0; w < VOCAB; w++) {
        terms += df[w] > 0;
        np += (uint64_t)df[w];
    }
    if (version == 2) {
        fwrite("GV_BM25", 1, 7, fp);
        write_u32(fp, 2);
        write_f64(fp, 1.2);
        write_f64(fp, 0.75);
        write_u64(fp, 1500);
        write_u64(fp, terms);
        write_u64(fp, total);
        for (int i = 0; i < 1500; i++) write_u64(fp, m->id[i]), write_u64(fp, (uint64_t)m->d[i].n);
        for (int w = 0; w < VOCAB; w++) {
            if (!df[w]) continue;
            write_u64(fp, strlen(g_words[w]));
            fwrite(g_words[w], 1, strlen(g_words[w]), fp);
            write_u64(fp, (uint64_t)df[w]);
            for (int i = 0; i < 1500; i++)
                if (tf_of(&m->d[i], w)) write_u64(fp, m->id[i]), write_u64(fp, (uint64_t)tf_of(&m->d[i], w));
        }
        write_u64(fp, 0);
    } else if (version == 3) {
        GV_PfWriter w;
        ASSERT(gv_pfw_open(&w, fp) == 0, "writer");
        double k1 = 1.2, b = 0.75;
        gv_pfw_begin(&w, 1, 64);
        gv_pfw_write(&w, "GV_BM25", 7);
        gv_pfw_u32(&w, 3);
        gv_pfw_write(&w, &k1, 8);
        gv_pfw_write(&w, &b, 8);
        gv_pfw_u64(&w, 1500);
        gv_pfw_u64(&w, terms);
        gv_pfw_u64(&w, total);
        gv_pfw_u64(&w, np);
        gv_pfw_begin(&w, 2, 64);
        uint64_t name = 0, first = 0;
        for (int t = 0; t < VOCAB; t++) {
            if (!df[t]) continue;
            gv_pfw_u32(&w, hash_str(g_words[t]));
            gv_pfw_u32(&w, 0);
            gv_pfw_u64(&w, name);
            gv_pfw_u64(&w, first);
            gv_pfw_u64(&w, (uint64_t)df[t]);
            name += strlen(g_words[t]) + 1;
            first += (uint64_t)df[t];
        }
        gv_pfw_begin(&w, 4, 64);
        for (int t = 0; t < VOCAB; t++)
            if (df[t]) gv_pfw_write(&w, g_words[t], strlen(g_words[t]) + 1);
        gv_pfw_write(&w, "", 1);
        gv_pfw_begin(&w, 5, 64);
        for (int i = 0; i <= 1500; i++) {
            gv_pfw_u64(&w, i < 1500 ? m->id[i] : UINT64_MAX);
            gv_pfw_u64(&w, i < 1500 ? (uint64_t)m->d[i].n : 0);
            gv_pfw_u64(&w, 0);
        }
        gv_pfw_begin(&w, 7, GV_PF_MAP_ALIGN);
        for (int t = 0; t < VOCAB; t++)
            for (int i = 0; i < 1500; i++)
                if (tf_of(&m->d[i], t)) {
                    gv_pfw_u64(&w, m->id[i]);
                    gv_pfw_u32(&w, (uint32_t)tf_of(&m->d[i], t));
                    gv_pfw_u32(&w, (uint32_t)m->d[i].n);
                }
        ASSERT(gv_pfw_finish(&w) == 0, "finish");
    } else {
        fwrite("GV_FT01", 1, 7, fp);
        write_u32(fp, 0);
        write_u32(fp, 2 | 4);
        write_u64(fp, 128);
        write_u64(fp, 1500);
        write_u64(fp, terms);
        write_u64(fp, total);
        for (int i = 0; i < 1500; i++) write_u64(fp, m->id[i]), write_u64(fp, (uint64_t)m->d[i].n);
        write_u64(fp, UINT64_MAX);
        for (int w = 0; w < VOCAB; w++) {
            if (!df[w]) continue;
            write_u32(fp, (uint32_t)strlen(g_words[w]));
            fwrite(g_words[w], 1, strlen(g_words[w]), fp);
            write_u64(fp, (uint64_t)df[w]);
            for (int i = 0; i < 1500; i++) {
                int tf = tf_of(&m->d[i], w);
                if (!tf) continue;
                write_u64(fp, m->id[i]);
                write_u64(fp, (uint64_t)tf);
                write_u64(fp, (uint64_t)tf);
                for (int j = 0; j < m->d[i].n; j++)
                    if (m->d[i].w[j] == w) write_u64(fp, (uint64_t)j);
            }
        }
        write_u32(fp, 0);
    }
    return fclose(fp);
}

static int test_old_files(void) {
    static Model m;
    char path[256], text[MAXW * 10];
    m.k1 = 1.2;
    m.b = 0.75;
    for (int i = 0; i < DOCS; i++) {
        m.id[i] = (size_t)i * 7;
        if (i < 1500) doc_make(&m.d[i], 15);
        else m.d[i].n = -1;
    }
    gv_test_make_temp_path(path, sizeof(path), "gv_txo", ".old");
    ASSERT(old_files(1, path, &m) == 0, "write");
    GV_FTIndex *ft = ft_load(path);
    ASSERT(ft, "GV_FT01 loads");
    for (int version = 2; version <= 3; version++) {
        ASSERT(old_files(version, path, &m) == 0, "write");
        GV_BM25Index *bm = bm25_load(path);
        ASSERT(bm, "old version loads");
        ASSERT(check(&m, bm, version == 2 ? ft : NULL, 60) == 0, "old version answers");
        Doc keep = m.d[3], gone = m.d[4];
        doc_make(&m.d[3], 9);
        m.d[4].n = -1;
        ASSERT(bm25_update_document(bm, m.id[3], doc_text(&m.d[3], text)) == 0 && bm25_remove_document(bm, m.id[4]) == 0, "edit");
        ASSERT(bm25_save(bm, path) == 0, "convert");
        bm25_destroy(bm);
        ASSERT((bm = bm25_load(path)) != NULL && check(&m, bm, NULL, 40) == 0, "converted file answers");
        bm25_destroy(bm);
        m.d[3] = keep;
        m.d[4] = gone;
    }
    ft_destroy(ft);
    remove(path);
    return 0;
}

static int test_damage(void) {
    char path[256], text[MAXW * 10];
    GV_FTIndex *ft = ft_plain();
    for (int i = 0; i < 3000; i++) {
        Doc d;
        doc_make(&d, 20);
        ASSERT(ft_add_document(ft, (size_t)i * 9, doc_text(&d, text)) == 0, "add");
    }
    gv_test_make_temp_path(path, sizeof(path), "gv_txd", ".ft");
    ASSERT(ft_save(ft, path) == 0, "save");
    size_t size;
    uint8_t *good = gv_test_read_file(path, &size), *bad = malloc(size + 1);
    ASSERT(good && bad, "read");
    int refused = 0, opened = 0;
    for (int t = 0; t < 120; t++) {
        size_t at = t == 0 ? 0 : rnd((uint32_t)size), len = t % 10 == 9 ? at : size;
        gv_test_setenv("GV_SNAPSHOT_EAGER_MB", t % 2 ? "0" : "32");
        gv_test_setenv("GV_SNAPSHOT_BACKGROUND", t % 4 == 1 ? "0" : "1");
        memcpy(bad, good, size);
        bad[at] ^= (uint8_t)(1u << rnd(8));
        ASSERT(gv_test_write_file(path, bad, len) == 0, "write damaged copy");
        GV_FTIndex *ix = ft_load(path);
        if (!ix) {
            refused++;
            continue;
        }
        opened++;
        for (int q = 0; q < 12; q++) {
            GV_FTResult a[10], b[10];
            snprintf(text, sizeof(text), "%s %s", g_words[rnd(30)], g_words[rnd(VOCAB)]);
            int phrase = q % 3 == 0;
            int na = phrase ? ft_search_phrase(ix, text, 10, a) : ft_search(ix, text, 10, a);
            int nb = phrase ? ft_search_phrase(ft, text, 10, b) : ft_search(ft, text, 10, b);
            ASSERT(na == -1 || na == nb, "right number or an error");
            for (int i = 0; i < na; i++) ASSERT(a[i].doc_id == b[i].doc_id && a[i].score == b[i].score, "right answer or an error");
            if (na > 0) ft_free_results(a, (size_t)na);
            if (nb > 0) ft_free_results(b, (size_t)nb);
        }
        ASSERT(ft_save(ix, path) != 0, "a damaged index is not saved");
        ft_destroy(ix);
    }
    gv_test_unsetenv("GV_SNAPSHOT_EAGER_MB");
    gv_test_unsetenv("GV_SNAPSHOT_BACKGROUND");
    ASSERT(refused > 0 && (opened > 0 || !GV_TEST_MAPS_FILES), "both ways of noticing damage were seen");
    free(good);
    free(bad);
    ft_destroy(ft);
    remove(path);
    return 0;
}

typedef struct {
    GV_FTIndex *ft;
    int bad;
} Reader;

static void *reader(void *arg) {
    Reader *r = arg;
    GV_FTResult f[10];
    GV_TextSearchOptions o;
    text_search_options_init(&o);
    o.prefix = GV_TEXT_PREFIX_LAST;
    o.fuzzy = 1;
    for (int i = 0; i < 60; i++) {
        char q[32];
        snprintf(q, sizeof(q), "%s %s", g_words[i % 40], g_words[(i * 7) % VOCAB]);
        r->bad |= ft_search_opts(r->ft, q, 10, &o, f) < 0;
        int n = ft_search_phrase(r->ft, q, 10, f);
        r->bad |= n < 0;
        if (n > 0) ft_free_results(f, (size_t)n);
    }
    return NULL;
}

static int test_threads(void) {
    char path[256], text[MAXW * 10 + 32];
    GV_FTIndex *ft = ft_plain();
    Doc d;
    for (int i = 0; i < 2000; i++) {
        doc_make(&d, 15);
        ASSERT(ft_add_document(ft, (size_t)i, doc_text(&d, text)) == 0, "add");
    }
    gv_test_make_temp_path(path, sizeof(path), "gv_txt", ".ft");
    ASSERT(ft_save(ft, path) == 0, "save");
    ft_destroy(ft);
    ASSERT((ft = ft_load(path)) != NULL, "load");
    pthread_t th[4];
    Reader r[4];
    for (int i = 0; i < 4; i++) {
        r[i] = (Reader){ft, 0};
        ASSERT(pthread_create(&th[i], NULL, reader, &r[i]) == 0, "thread");
    }
    int bad = 0;
    for (int i = 0; i < 1500; i++) {
        doc_make(&d, 15);
        doc_text(&d, text);
        snprintf(text + strlen(text), 24, " new%d", i);
        bad |= ft_add_document(ft, (size_t)i * 2, text) != 0;
        if (i % 500 == 0) bad |= ft_save(ft, path) != 0;
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        bad |= r[i].bad;
    }
    ft_destroy(ft);
    remove(path);
    ASSERT(!bad, "no call failed");
    return 0;
}

/** With an argument, run only the tests whose name contains it. */
int main(int argc, char **argv) {
    struct {
        const char *name;
        int (*fn)(void);
    } tests[] = {
        {"model_dense", test_model_dense},   {"model_mapped", test_model_mapped},
        {"model_ties", test_model_ties},     {"model_odd_config", test_model_odd_config},
        {"expansion", test_expansion},       {"expansion_limits", test_expansion_limits},
        {"highlight", test_highlight},       {"old_files", test_old_files},
        {"damage", test_damage},             {"threads", test_threads},
    };
    int failures = 0;
    make_words();
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        if (argc > 1 && strstr(tests[i].name, argv[1]) == NULL) continue;
        printf("  %s ... ", tests[i].name);
        fflush(stdout);
        if (tests[i].fn() == 0) printf("OK\n");
        else {
            printf("FAILED\n");
            failures++;
        }
    }
    return failures ? 1 : 0;
}
