#define _GNU_SOURCE
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/index/cold_internal.h"
#include "core/memory.h"
#include "multimodal/bm25.h"
#include "schema/metadata.h"
#include "search/filter.h"
#include "search/fusion.h"
#include "../test_tmp.h"
#include "cold_probe.h"
#include "cold_v1_fixture.h"
#include "cold_v2_fixture.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s (line %d)\n", (m), __LINE__); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

#define DIM 16
#define K 10
#define WORDS 400

static uint64_t rng = 88172645463325252u;
static uint32_t rnd(uint32_t n) {
    return (uint32_t)((gv_test_xorshift64(&rng) >> 16) % n);
}

typedef struct {
    uint64_t id;
    float v[DIM];
    GV_Vector meta;
    GV_TypedMetadata *attrs;
    char *text;
    char **terms;
    size_t nterms;
    int live;
    int pending;
} Row;

typedef struct {
    Row *rows;
    size_t n;
    size_t cap;
    size_t fed;
    uint64_t next_id;
} Model;

static void row_free(Row *r) {
    vector_clear_metadata(&r->meta);
    typed_metadata_free_all(r->attrs);
    for (size_t i = 0; i < r->nterms; i++) free(r->terms[i]);
    free(r->terms);
    free(r->text);
}

static void add_attr(Row *r, const char *key, GV_TypedValue v, const char *text) {
    GV_TypedMetadata *m = gv_calloc(1, sizeof(*m));
    m->key = gv_strdup(key);
    m->value = v;
    m->next = r->attrs;
    r->attrs = m;
    if (text) vector_set_metadata(&r->meta, key, text);
}

static void word(char *out, uint32_t w) { sprintf(out, "w%u%c", w, 'a' + (int)(w * 7 % 26)); }

static uint32_t pick_word(void) {
    uint32_t a = rnd(WORDS), b = rnd(WORDS), c = rnd(WORDS);
    return a * b / WORDS * c / WORDS;
}

static void row_text(Row *r) {
    uint32_t n = rnd(12) == 0 ? 0 : 1 + rnd(30);
    r->text = calloc(1, n * 10 + 8);
    r->terms = calloc(n + 1, sizeof(char *));
    for (uint32_t i = 0; i < n; i++) {
        char w[32];
        word(w, pick_word());
        r->terms[r->nterms++] = strdup(w);
        if (rnd(4) == 0) w[0] = 'W';
        strcat(strcat(r->text, w), rnd(5) ? " " : ", ");
    }
}

static const char *const mixed[] = {"12abc", "", "1e3", " 7", "nan", "inf", "-0", "0", "7", "abc", "7.0", "zz top", "-12.5", "0x10", "true"};
static const char *const kinds[] = {"red", "green", "blue", "dark blue"};
#define LONG_PREFIX "a-very-long-shared-prefix-that-is-cut-from-the-block-bounds-of-values/"

static void fill_row(Row *r, uint64_t id) {
    char b[160];
    memset(r, 0, sizeof(*r));
    r->id = id;
    r->live = r->pending = 1;
    uint32_t c = rnd(12);
    for (int j = 0; j < DIM; j++) r->v[j] = (float)((c * 31 + (uint32_t)j * 17) % 13) + (float)rnd(1000) / 500.0f;
    if (rnd(40) == 0) return;
    if (rnd(5)) {
        const char *k = kinds[rnd(4)];
        add_attr(r, "kind", typed_string(k), k);
    }
    if (rnd(10)) {
        int64_t n = (int64_t)rnd(101) - 50;
        sprintf(b, "%" PRId64, n);
        add_attr(r, "n", typed_int(n), b);
    }
    if (rnd(3)) {
        double f = (double)((int)rnd(4000) - 2000) / 4.0;
        sprintf(b, "%.17g", f);
        add_attr(r, "price", typed_float(f), b);
    }
    if (rnd(2)) {
        int f = rnd(8) == 0;
        add_attr(r, "flag", typed_bool(f), f ? "true" : "false");
    }
    if (rnd(4)) {
        const char *m = mixed[rnd(sizeof(mixed) / sizeof(*mixed))];
        add_attr(r, "mix", typed_string(m), m);
    }
    sprintf(b, LONG_PREFIX "%05" PRIu64, id);
    add_attr(r, "path", typed_string(b), b);
    sprintf(b, "%.2f,%.2f", (double)rnd(18000) / 100.0 - 90.0, (double)rnd(36000) / 100.0 - 180.0);
    if (rnd(6) == 0) add_attr(r, "where", typed_string(b), b);
    sprintf(b, "%u", c);
    add_attr(r, "cluster", typed_int(c), b);
    if (rnd(20) == 0) add_attr(r, "gone", typed_null(), NULL);
    if (rnd(8)) row_text(r);
}

static Row *model_add(Model *m, uint64_t id) {
    if (m->n == m->cap) m->rows = realloc(m->rows, (m->cap = m->cap ? 2 * m->cap : 1024) * sizeof(Row));
    for (size_t i = 0; i < m->n; i++) if (m->rows[i].id == id) m->rows[i].live = 0;
    fill_row(&m->rows[m->n], id);
    return &m->rows[m->n++];
}

static void model_free(Model *m) {
    for (size_t i = 0; i < m->n; i++) row_free(&m->rows[i]);
    free(m->rows);
}

static void model_compact(Model *m, int full) {
    size_t n = 0;
    for (size_t i = 0; i < m->n; i++) {
        if (!m->rows[i].live && (full || m->rows[i].pending)) {
            row_free(&m->rows[i]);
            continue;
        }
        m->rows[n] = m->rows[i];
        m->rows[n++].pending = 0;
    }
    m->n = n;
}

static Row *model_live(Model *m) {
    for (;;) {
        Row *r = &m->rows[rnd((uint32_t)m->n)];
        if (r->live) return r;
    }
}

static GV_ColdDoc row_doc(const Row *r) { return (GV_ColdDoc){r->attrs, r->text}; }

static long feed_docs(void *arg, size_t max, uint64_t *ids, float *out, GV_ColdDoc *docs) {
    Model *m = arg;
    long n = 0;
    while (m->fed < m->n && (size_t)n < max && n < 500) {
        const Row *r = &m->rows[m->fed++];
        ids[n] = r->id;
        memcpy(out + n * DIM, r->v, sizeof(r->v));
        docs[n++] = row_doc(r);
    }
    return n;
}

static int append_rows(GV_ColdIndex *ci, Model *m, size_t n, int replace) {
    uint64_t *ids = malloc(n * sizeof(*ids));
    float *v = malloc(n * DIM * sizeof(float));
    GV_ColdDoc *docs = malloc(n * sizeof(*docs));
    size_t at = m->n;
    for (size_t i = 0; i < n; i++) model_add(m, replace ? model_live(m)->id : m->next_id++);
    for (size_t i = 0; i < n; i++) {
        ids[i] = m->rows[at + i].id;
        memcpy(v + i * DIM, m->rows[at + i].v, DIM * sizeof(float));
        docs[i] = row_doc(&m->rows[at + i]);
    }
    int rc = cold_index_append_docs(ci, ids, v, docs, n);
    free(ids);
    free(v);
    free(docs);
    return rc;
}

static int delete_rows(GV_ColdIndex *ci, Model *m, size_t n) {
    for (size_t i = 0; i < n; i++) {
        Row *r = model_live(m);
        uint64_t id = r->id;
        r->live = 0;
        if (cold_index_delete(ci, &id, 1) != 0) return -1;
    }
    return 0;
}

static void random_leaf(char *out) {
    static const char *const cmp[] = {"==", "!=", "<", "<=", ">", ">="};
    static const char *const keys[] = {"kind", "n", "price", "flag", "mix", "path", "cluster", "missing", "gone", "where"};
    const char *k = keys[rnd(10)], *op = cmp[rnd(6)];
    char s[128];
    switch (rnd(5)) {
        case 0: strcpy(s, kinds[rnd(4)]); break;
        case 1: strcpy(s, mixed[rnd(sizeof(mixed) / sizeof(*mixed))]); break;
        case 2: sprintf(s, LONG_PREFIX "%05u", rnd(3000)); break;
        case 3: strcpy(s, rnd(2) ? "true" : "false"); break;
        default: sprintf(s, "%d", (int)rnd(101) - 50);
    }
    switch (rnd(12)) {
        case 0: case 1: case 2: sprintf(out, "%s %s %d", k, op, (int)rnd(101) - 50); break;
        case 3: case 4: case 5: sprintf(out, "%s %s \"%s\"", k, op, s); break;
        case 6: sprintf(out, "%s IN [\"%s\", %d, \"%s\"]", k, s, (int)rnd(20), kinds[rnd(4)]); break;
        case 7: sprintf(out, "%s BETWEEN %d AND %d", k, (int)rnd(60) - 50, (int)rnd(60)); break;
        case 8: sprintf(out, "%s IS %sNULL", k, rnd(2) ? "NOT " : ""); break;
        case 9: sprintf(out, "%s CONTAINS \"%s\"", k, rnd(3) ? "e" : s); break;
        case 10: sprintf(out, "%s PREFIX \"%.*s\"", k, (int)rnd(75), s); break;
        default:
            if (rnd(2)) sprintf(out, "where GEORADIUS %d, %d, %d", (int)rnd(120) - 60, (int)rnd(300) - 150, 1000000 + (int)rnd(4000000));
            else sprintf(out, "where GEOBBOX %d, %d, %d, %d", -(int)rnd(80), -(int)rnd(170), (int)rnd(80), (int)rnd(170));
    }
}

static void random_filter(char *out, int depth) {
    if (depth == 0 || rnd(3) == 0) {
        random_leaf(out);
        return;
    }
    char a[2048], b[2048];
    random_filter(a, depth - 1);
    random_filter(b, depth - 1);
    if (rnd(4) == 0) sprintf(out, "NOT (%s)", a);
    else sprintf(out, "(%s) %s (%s)", a, rnd(2) ? "AND" : "OR", b);
}

static size_t expected_rows(const Model *m, const char *expr, uint8_t *want) {
    GV_Filter *f = expr ? filter_parse(expr) : NULL;
    size_t n = 0;
    for (size_t i = 0; i < m->n; i++) {
        want[i] = m->rows[i].live && (!expr || (f && filter_eval_metadata(f, m->rows[i].meta.metadata) == 1));
        n += want[i];
    }
    filter_destroy(f);
    return n;
}

static const Row *live_row(const Model *m, uint64_t id, size_t *at) {
    for (size_t i = m->n; i-- > 0;) {
        if (m->rows[i].id == id && m->rows[i].live) {
            *at = i;
            return &m->rows[i];
        }
    }
    return NULL;
}

static int hits_valid(const Model *m, const float *q, const uint8_t *want, const GV_ColdMatch *h, int n) {
    uint8_t *seen = calloc(m->n + 1, 1);
    int ok = n >= 0;
    for (int i = 0; ok && i < n; i++) {
        size_t at = 0;
        const Row *r = live_row(m, h[i].id, &at);
        ok = r && want[at] && !seen[at] && (i == 0 || h[i].score <= h[i - 1].score) &&
             fabsf(gv_distance_raw(q, r->v, DIM, GV_DISTANCE_EUCLIDEAN) - h[i].distance) < 1e-3f;
        if (ok) seen[at] = 1;
    }
    free(seen);
    return ok;
}

static size_t good_hits(const Model *m, const float *q, const uint8_t *want, const GV_ColdMatch *h, int n) {
    size_t ok = 0;
    for (int i = 0; i < n; i++) {
        size_t closer = 0;
        for (size_t r = 0; r < m->n; r++)
            closer += want[r] && gv_distance_raw(q, m->rows[r].v, DIM, GV_DISTANCE_EUCLIDEAN) < h[i].distance - 1e-4f;
        ok += closer < K;
    }
    return ok;
}

static void check_filters(GV_ColdIndex *ci, const Model *m, int rounds, const char *when) {
    uint8_t *want = malloc(m->n + 1);
    GV_ColdMatch *h = malloc((m->n + 10) * sizeof(*h));
    int sets = 0, valid = 0, parsed = 0;
    size_t good = 0, total = 0;
    for (int i = 0; i < rounds; i++) {
        char expr[8192];
        float q[DIM];
        random_filter(expr, 3);
        GV_Filter *f = filter_parse(expr);
        if (!f) continue;
        filter_destroy(f);
        parsed++;
        for (int j = 0; j < DIM; j++) q[j] = m->rows[rnd((uint32_t)m->n)].v[j];
        size_t n = expected_rows(m, expr, want);
        GV_ColdStats st;
        int got = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = expr, .k = m->n + 1}, h, &st);
        int set = got == (int)n && hits_valid(m, q, want, h, got) && (st.rows_matched >= n);
        if (!set) printf("  %s: got %d want %zu: %s\n", when, got, n, expr);
        sets += set;
        got = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = expr, .k = K}, h, NULL);
        int ok = got == (int)(n < K ? n : K) && hits_valid(m, q, want, h, got);
        if (!ok) printf("  %s: top k got %d of %zu: %s\n", when, got, n, expr);
        valid += ok;
        if (ok) good += good_hits(m, q, want, h, got);
        total += n < K ? n : K;
    }
    printf("  %s: %d filters, recall %.4f\n", when, parsed, (double)good / (double)(total ? total : 1));
    ASSERT(parsed > rounds / 2 && sets == parsed, "a filter returns exactly the rows the in-memory evaluator accepts");
    ASSERT(valid == parsed && (double)good >= 0.97 * (double)total, "filtered top k");
    free(want);
    free(h);
}

static void reference_scores(const Model *m, char q[][32], int nq, double *score) {
    GV_BM25Config c;
    bm25_config_init(&c);
    double docs = 0.0, tokens = 0.0;
    uint32_t *tf = calloc(m->n + 1, sizeof(*tf));
    for (size_t i = 0; i < m->n; i++) {
        docs += m->rows[i].text != NULL;
        tokens += (double)m->rows[i].nterms;
        score[i] = 0.0;
    }
    for (int t = 0; t < nq; t++) {
        size_t df = 0;
        for (size_t i = 0; i < m->n; i++) {
            tf[i] = 0;
            for (size_t j = 0; j < m->rows[i].nterms; j++) tf[i] += !strcmp(m->rows[i].terms[j], q[t]);
            df += tf[i] > 0;
        }
        for (size_t i = 0; i < m->n; i++)
            if (tf[i]) score[i] += gv_bm25_term_score(gv_bm25_idf(docs, df), tf[i], m->rows[i].nterms, c.k1, c.b, tokens / docs);
    }
    free(tf);
}

static int cmp_desc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

static int random_query(char *text, char words[][32], int max) {
    int n = 0;
    text[0] = 0;
    for (int i = 0; i < max; i++) {
        char w[32];
        word(w, rnd(15) == 0 ? 5000 + rnd(9) : pick_word());
        strcat(strcat(text, w), " ");
        int dup = 0;
        for (int j = 0; j < n; j++) dup |= !strcmp(words[j], w);
        if (!dup) strcpy(words[n++], w);
    }
    return n;
}

static void check_text(GV_ColdIndex *ci, const Model *m, int rounds, const char *when) {
    uint8_t *want = malloc(m->n + 1);
    double *best = malloc((m->n + 1) * sizeof(double)), *score = malloc((m->n + 1) * sizeof(double));
    GV_ColdMatch *h = malloc((m->n + 10) * sizeof(*h));
    int right = 0, fused = 0;
    for (int i = 0; i < rounds; i++) {
        char text[512], words[8][32], expr[8192];
        int nq = random_query(text, words, 1 + (int)rnd(5));
        const char *filter = NULL;
        if (i % 2) {
            GV_Filter *f;
            do random_filter(expr, 2); while (!(f = filter_parse(expr)));
            filter_destroy(f);
            filter = expr;
        }
        expected_rows(m, filter, want);
        size_t n = 0, k = i % 3 ? K : 60;
        reference_scores(m, words, nq, score);
        for (size_t r = 0; r < m->n; r++) if (want[r] && score[r] > 0.0) best[n++] = score[r];
        qsort(best, n, sizeof(double), cmp_desc);
        int got = cold_index_query(ci, &(GV_ColdQuery){.text = text, .filter = filter, .k = k}, h, NULL);
        int ok = got == (int)(n < k ? n : k);
        for (int j = 0; ok && j < got; j++) {
            size_t at = 0;
            const Row *r = live_row(m, h[j].id, &at);
            ok = r && want[at] && isnan(h[j].distance) && fabs(h[j].score - best[j]) < 1e-9 * (1.0 + best[j]) &&
                 fabs(h[j].score - score[at]) < 1e-9 * (1.0 + best[j]);
            for (int x = 0; ok && x < j; x++) ok = h[x].id != h[j].id;
        }
        if (!ok) printf("  %s: got %d want %zu: '%s' filter %s\n", when, got, n < k ? n : k, text, filter ? filter : "-");
        right += ok;

        const float *q = m->rows[rnd((uint32_t)m->n)].v;
        size_t depth = 3 * K;
        GV_ColdMatch a[3 * K], b[3 * K], both[K];
        int na = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = filter, .k = depth, .nprobe = 5000}, a, NULL);
        int nb = cold_index_query(ci, &(GV_ColdQuery){.text = text, .filter = filter, .k = depth}, b, NULL);
        double wv = i % 4 ? 0.0 : 0.25, wt = i % 4 ? 0.0 : 0.75;
        got = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .text = text, .filter = filter, .k = K, .nprobe = 5000, .vector_weight = wv,
                                                  .text_weight = wt}, both, NULL);
        GV_FuseItem items[6 * K];
        GV_FusedHit out[K];
        for (int j = 0; j < na; j++) items[j] = (GV_FuseItem){a[j].id, -a[j].distance};
        for (int j = 0; j < nb; j++) items[na + j] = (GV_FuseItem){b[j].id, (float)b[j].score};
        GV_FuseList lists[2] = {{items, (size_t)na, wv}, {items + na, (size_t)nb, wt}};
        int nf = gv_fuse(lists, 2, i % 4 ? GV_FUSE_RRF : GV_FUSE_WEIGHTED_RRF, 60.0, out, K);
        ok = got == nf;
        for (int j = 0; ok && j < got; j++) ok = fabs(both[j].score - out[j].fused) < 1e-12;
        if (!ok) printf("  %s: hybrid got %d want %d\n", when, got, nf);
        fused += ok;
    }
    ASSERT(right == rounds, "text scores equal brute-force BM25");
    ASSERT(fused == rounds, "hybrid fuses both rankings");
    printf("  (%s)\n", when);
    free(want);
    free(best);
    free(score);
    free(h);
}

static void check_all(GV_ColdIndex *ci, const Model *m, int rounds, const char *when) {
    check_filters(ci, m, rounds, when);
    check_text(ci, m, rounds, when);
}

static void check_bm25(GV_ColdIndex *ci, const Model *m) {
    GV_BM25Index *bm = bm25_create(NULL);
    for (size_t i = 0; i < m->n; i++) if (m->rows[i].text) bm25_add_document(bm, m->rows[i].id, m->rows[i].text);
    int ok = 1;
    for (int i = 0; i < 30; i++) {
        char text[512], words[8][32];
        random_query(text, words, 3);
        GV_BM25Result a[K];
        GV_ColdMatch b[K];
        int na = bm25_search(bm, text, K, a), nb = cold_index_query(ci, &(GV_ColdQuery){.text = text, .k = K}, b, NULL);
        ok &= na == nb;
        for (int j = 0; ok && j < na; j++) ok = fabs(a[j].score - b[j].score) < 1e-9;
    }
    ASSERT(ok, "scores equal bm25_search after a full compaction");
    bm25_destroy(bm);
}

static void test_random(void) {
    char root[512], cache[600];
    gv_test_mkdtemp(root, sizeof(root), "coldq");
    snprintf(cache, sizeof(cache), "%s_cache", root);
    GV_ObjectStore *os = object_store_open_fs(root);
    cold_index_create(os, "q", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 3}, cached = cfg;
    cached.cache_dir = cache;
    GV_ColdIndex *ci = cold_index_open(os, "q", &cfg, NULL);
    Model m = {0};
    ASSERT(append_rows(ci, &m, 150, 0) == 0 && append_rows(ci, &m, 60, 0) == 0 && append_rows(ci, &m, 30, 1) == 0 &&
               delete_rows(ci, &m, 10) == 0, "append rows with documents");
    check_all(ci, &m, 30, "pending only");
    size_t at = m.n;
    for (int i = 0; i < 1800; i++) model_add(&m, m.next_id++);
    m.fed = at;
    ASSERT(cold_index_build_docs(ci, feed_docs, &m) == 0, "build from documents");
    model_compact(&m, 0);
    check_all(ci, &m, 40, "one segment");
    ASSERT(append_rows(ci, &m, 700, 0) == 0 && append_rows(ci, &m, 100, 1) == 0 && delete_rows(ci, &m, 40) == 0 &&
               cold_index_compact(ci, 0) == 0, "second segment");
    model_compact(&m, 0);
    ASSERT(append_rows(ci, &m, 90, 1) == 0 && append_rows(ci, &m, 80, 0) == 0 && append_rows(ci, &m, 25, 1) == 0 &&
               delete_rows(ci, &m, 30) == 0, "pending writes on top");
    check_all(ci, &m, 60, "two segments and pending writes");
    GV_ColdIndex *warm = cold_index_open(os, "q", &cached, NULL);
    ASSERT(warm && cold_index_warm(warm, 0) == 0, "warm");
    GV_ColdStats st;
    GV_ColdMatch h[K];
    ASSERT(cold_index_query(warm, &(GV_ColdQuery){.vector = m.rows[0].v, .text = "w0a w1h", .filter = "n > 0", .k = K}, h, &st) == K &&
               st.gets == 0 && st.bytes_cached > 0, "a warmed index answers from its cache");
    check_all(warm, &m, 20, "from the cache");
    cold_index_close(warm);
    ASSERT(cold_index_compact(ci, 1) == 0, "full compaction");
    model_compact(&m, 1);
    check_all(ci, &m, 40, "full compaction");
    check_bm25(ci, &m);
    cold_index_close(ci);
    object_store_destroy(os);
    model_free(&m);
    gv_test_rmrf(cache);
    gv_test_rmrf(root);
}

static void test_rules(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldr");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    cold_index_create(os, "r", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "r", &cfg, NULL);
    Model m = {0};
    for (int i = 0; i < 3000; i++) model_add(&m, m.next_id++);
    ASSERT(cold_index_build_docs(ci, feed_docs, &m) == 0, "build");
    model_compact(&m, 0);
    GV_ColdMatch h[K];
    GV_ColdStats st;
    const float *q = m.rows[5].v;
    static const struct { const char *text, *filter; int vector; uint32_t trips; const char *what; } cost[] = {
        {NULL, NULL, 1, 3, "a plain vector query still takes three batches"},
        {NULL, "n > 0", 1, 4, "a common filter takes four batches after opening"},
        {NULL, "path == \"" LONG_PREFIX "00007\"", 1, 3, "a filter matching one row reads it directly"},
        {NULL, "kind == \"none\"", 1, 2, "a filter matching nothing stops early"},
        {NULL, "nokey == 1", 1, 1, "an unknown key needs no reads past the directory"},
        {"w0a w9l", NULL, 0, 4, "a text query takes four batches"},
        {"w0a w9l", "n > 0", 0, 4, "a filtered text query takes four batches"},
        {"w0a w9l", "n > 0", 1, 4, "a filtered hybrid query takes four batches"},
        {"zzz", NULL, 0, 2, "an unknown word stops at the dictionary"},
    };
    for (size_t i = 0; i < sizeof(cost) / sizeof(*cost); i++) {
        GV_ColdIndex *cold = cold_index_open(os, "r", &cfg, NULL);
        atomic_store(&p.batches, 0);
        int n = cold_index_query(cold, &(GV_ColdQuery){.vector = cost[i].vector ? q : NULL, .text = cost[i].text,
                                                       .filter = cost[i].filter, .k = K}, h, &st);
        printf("  %d hits, %u trips, %" PRIu64 " bytes\n", n, st.round_trips, st.bytes_fetched);
        ASSERT(n >= 0 && st.round_trips <= cost[i].trips && atomic_load(&p.batches) == (int)st.round_trips, cost[i].what);
        cold_index_close(cold);
    }
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.k = K}, h, NULL) == GV_COLD_ERROR, "a query needs a vector or text");
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "n >", .k = K}, h, NULL) == GV_COLD_ERROR, "a bad filter is refused");
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.vector = q, .text = "w0a", .text_weight = -1.0, .k = K}, h, NULL) == GV_COLD_ERROR,
           "a negative weight is refused");
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "n > 0", .nprobe = SIZE_MAX, .k = K}, h, NULL) == K,
           "nprobe is capped at the number of lists");
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.text = " ,;", .k = K}, h, NULL) == 0, "text without words finds nothing");
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.vector = q, .text = "", .k = K}, h, NULL) == K, "hybrid without words ranks by vector");

    GV_TypedValue tags = typed_array(GV_META_TYPE_STRING), empty = typed_array(GV_META_TYPE_STRING);
    GV_TypedValue x = typed_string("x"), y = typed_string("12");
    typed_array_push(&tags, &x);
    typed_array_push(&tags, &y);
    GV_TypedMetadata big = {.key = "big", .value = typed_int(INT64_MIN)}, none = {.key = "tags", .value = empty},
                     third = {.key = "third", .value = typed_float(0.1), .next = &big}, a = {.key = "tags", .value = tags, .next = &third};
    GV_ColdDoc docs[3] = {{&a, NULL}, {&none, "only text"}, {NULL, NULL}};
    uint64_t ids[3] = {9001, 9002, 9003};
    float v[3 * DIM] = {0};
    ASSERT(cold_index_append_docs(ci, ids, v, docs, 3) == 0, "append arrays");
    static const struct { const char *filter; int first, second, third; } arrays[] = {
        {"tags == \"x\"", 1, 0, 0}, {"tags == 12", 1, 0, 0}, {"tags > 11", 1, 0, 0}, {"tags != \"x\"", 0, 0, 0},
        {"tags != \"q\"", 1, 0, 0}, {"tags IN [\"q\", \"x\"]", 1, 0, 0}, {"tags IS NULL", 0, 1, 1}, {"NOT tags == \"x\"", 0, 1, 1},
        {"big == \"-9223372036854775808\"", 1, 0, 0}, {"third == \"0.1\"", 1, 0, 0}, {"third < 0.2", 1, 0, 0},
    };
    for (int pass = 0; pass < 2; pass++) {
        int ok = 1;
        for (size_t i = 0; i < sizeof(arrays) / sizeof(*arrays); i++) {
            GV_ColdMatch *all = malloc((m.n + 10) * sizeof(*all));
            int seen[3] = {0}, n = cold_index_query(ci, &(GV_ColdQuery){.vector = v, .filter = arrays[i].filter, .k = m.n + 5}, all, NULL);
            for (int j = 0; j < n; j++) if (all[j].id > 9000) seen[all[j].id - 9001] = 1;
            int same = seen[0] == arrays[i].first && seen[1] == arrays[i].second && seen[2] == arrays[i].third;
            if (!same) printf("  %s: %d %d %d\n", arrays[i].filter, seen[0], seen[1], seen[2]);
            ok &= same;
            free(all);
        }
        ASSERT(ok, pass ? "array rules hold in a segment" : "array rules hold for pending rows");
        ASSERT(cold_index_query(ci, &(GV_ColdQuery){.text = "ONLY", .k = K}, h, NULL) == 1 && h[0].id == 9002, "text without attributes");
        if (!pass) ASSERT(cold_index_compact(ci, 0) == 0, "compact");
    }
    GV_TypedMetadata twin = {.key = "tags", .value = y, .next = &a}, object = {.key = "o", .value = typed_object()}, unnamed = {.key = "", .value = y};
    GV_ColdDoc bad[] = {{&twin, NULL}, {&object, NULL}, {&unnamed, NULL}};
    ASSERT(cold_index_append_docs(ci, ids, v, &bad[0], 1) == GV_COLD_ERROR && cold_index_append_docs(ci, ids, v, &bad[1], 1) == GV_COLD_ERROR &&
               cold_index_append_docs(ci, ids, v, &bad[2], 1) == GV_COLD_ERROR, "duplicate keys, objects and empty keys are refused");
    typed_value_free(&tags);
    typed_value_free(&empty);
    typed_value_free(&x);
    typed_value_free(&y);
    typed_value_free(&object.value);

    ASSERT(cold_index_append(ci, ids, v, 1) == 0 && cold_index_query(ci, &(GV_ColdQuery){.vector = v, .filter = "tags == \"x\"", .k = K}, h, NULL) == 0,
           "replacing a row without a document drops its attributes");
    cold_index_close(ci);
    probe_close(&p, os);
    model_free(&m);
    gv_test_rmrf(root);
}

static void test_faults(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldqf");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    cold_index_create(os, "f", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "f", &cfg, NULL), *rival = cold_index_open(os, "f", &cfg, NULL);
    Model m = {0};
    atomic_store(&p.lose_reply, 1);
    ASSERT(append_rows(ci, &m, 200, 0) == 0, "an append whose reply is lost");
    atomic_store(&p.false_conflict, 1);
    ASSERT(append_rows(ci, &m, 100, 1) == 0, "an append told it conflicted");
    ASSERT(append_rows(rival, &m, 100, 0) == 0 && append_rows(ci, &m, 50, 1) == 0, "a real conflict");
    check_all(ci, &m, 10, "after faults");
    atomic_store(&p.lose_reply, 1);
    ASSERT(cold_index_compact(ci, 0) == 0, "a compaction whose reply is lost");
    model_compact(&m, 0);
    check_all(ci, &m, 10, "after a lost compaction reply");
    atomic_store(&p.fail_puts, 1);
    uint64_t before = m.n;
    ASSERT(cold_index_append(ci, &before, m.rows[0].v, 1) == GV_COLD_ERROR, "a failed upload is reported");
    int ok = 1;
    for (int i = 0; i < 12; i++) {
        GV_ColdIndex *cold = cold_index_open(os, "f", &cfg, NULL);
        GV_ColdMatch a[K], b[K];
        GV_ColdQuery q = {.vector = i % 3 == 1 ? NULL : m.rows[9].v, .text = i % 3 ? "w0a w2o" : NULL, .filter = "n > -20", .k = K};
        int n = cold_index_query(ci, &q, a, NULL);
        atomic_store(&p.corrupt_next, 1);
        int g = cold_index_query(cold, &q, b, NULL);
        atomic_store(&p.corrupt_next, 0);
        ok &= n > 0 && n == g;
        for (int j = 0; ok && j < n; j++) ok = a[j].id == b[j].id && a[j].score == b[j].score;
        cold_index_close(cold);
    }
    ASSERT(ok, "blocks damaged in transit are read again");
    cold_index_close(ci);
    cold_index_close(rival);
    probe_close(&p, os);
    model_free(&m);
    gv_test_rmrf(root);
}

typedef struct {
    char keys[16][256];
    int n;
} Keys;

static int list_docs(void *arg, const char *key, uint64_t size, int64_t modified) {
    Keys *k = arg;
    (void)size;
    (void)modified;
    if (k->n < 16 && (strstr(key, ".d0") || strstr(key, ".log"))) snprintf(k->keys[k->n++], 256, "%s", key);
    return 0;
}

static void test_damage(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldd");
    GV_ObjectStore *os = object_store_open_fs(root);
    cold_index_create(os, "d", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "d", &cfg, NULL);
    Model m = {0};
    for (int i = 0; i < 600; i++) model_add(&m, m.next_id++);
    ASSERT(cold_index_build_docs(ci, feed_docs, &m) == 0 && append_rows(ci, &m, 40, 0) == 0 && append_rows(ci, &m, 20, 0) == 0, "build");
    Keys k = {0};
    object_store_list(os, "d/", list_docs, &k);
    ASSERT(k.n == 3, "one document part and two logs");
    GV_ColdQuery q[3] = {{.vector = m.rows[1].v, .filter = "n > -20 AND NOT kind == \"red\"", .k = K}, {.text = "w0a w3v w20k", .k = K},
                         {.vector = m.rows[2].v, .text = "w1h", .filter = "mix != \"7\"", .k = K}};
    GV_ColdMatch want[3][K], h[K];
    int n[3], ok = 1, refused = 0;
    for (int i = 0; i < 3; i++) n[i] = cold_index_query(ci, &q[i], want[i], NULL);
    for (int i = 0; i < 240; i++) {
        void *data;
        size_t len;
        const char *key = k.keys[i % k.n];
        if (object_store_get(os, key, &data, &len) != 0) {
            ok = 0;
            break;
        }
        unsigned char *copy = malloc(len);
        memcpy(copy, data, len);
        if (i % 10 == 9) object_store_put(os, key, copy, rnd((uint32_t)len));
        else {
            copy[rnd((uint32_t)len)] ^= (unsigned char)(1u << rnd(8));
            object_store_put(os, key, copy, len);
        }
        GV_ColdIndex *cold = cold_index_open(os, "d", &cfg, NULL);
        for (int j = 0; j < 3; j++) {
            int got = cold_index_query(cold, &q[j], h, NULL);
            refused += got < 0;
            if (got < 0) continue;
            int same = got == n[j];
            for (int x = 0; same && x < got; x++) same = h[x].id == want[j][x].id && h[x].score == want[j][x].score;
            ok &= same;
        }
        cold_index_close(cold);
        object_store_put(os, key, data, len);
        gv_free(data);
        free(copy);
    }
    printf("  %d queries refused\n", refused);
    ASSERT(ok && refused > 100, "damaged objects are refused, never misread");
    cold_index_close(ci);
    object_store_destroy(os);
    model_free(&m);
    gv_test_rmrf(root);
}

typedef struct {
    ColdOut out;
} Image;

static int image_put(void *arg, const void *data, size_t len, ColdAddr *at) {
    Image *im = arg;
    *at = (ColdAddr){0, (uint32_t)im->out.len, (uint32_t)len};
    cold_out_bytes(&im->out, data, len);
    return im->out.failed ? -1 : 0;
}

static void make_records(ColdOut *rec, uint32_t *at, uint32_t rows) {
    for (uint32_t i = 0; i < rows; i++) {
        Row r;
        fill_row(&r, i);
        GV_ColdDoc d = row_doc(&r);
        at[i] = (uint32_t)rec->len;
        gv_cold_record_encode(rec, &d);
        row_free(&r);
    }
    at[rows] = (uint32_t)rec->len;
}

static void test_spill(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "colds");
    enum { ROWS = 9000 };
    ColdOut rec = {0};
    uint32_t *at = malloc((ROWS + 1) * sizeof(*at));
    make_records(&rec, at, ROWS);
    Image im[2] = {0};
    ColdOut dir[2] = {0};
    int rc = 0;
    for (int i = 0; i < 2; i++) {
        ColdInverter *v = gv_cold_inverter_new(root, i ? (size_t)200 << 10 : (size_t)256 << 20);
        for (uint32_t r = 0; v && r < ROWS && rc == 0; r++) rc = gv_cold_inverter_add(v, r, rec.buf + at[r], at[r + 1] - at[r]);
        rc |= v ? gv_cold_inverter_finish(v, ROWS, image_put, &im[i], NULL, &dir[i]) : -1;
        gv_cold_inverter_free(v);
    }
    ASSERT(rc == 0 && im[0].out.len > 100000, "index documents");
    ASSERT(im[0].out.len == im[1].out.len && !memcmp(im[0].out.buf, im[1].out.buf, im[0].out.len) && dir[0].len == dir[1].len &&
               !memcmp(dir[0].buf, dir[1].buf, dir[0].len), "spilling to disk changes nothing");
    for (int i = 0; i < 2; i++) {
        gv_free(im[i].out.buf);
        gv_free(dir[i].buf);
    }
    gv_free(rec.buf);
    free(at);
    gv_test_rmrf(root);
}

static int any_value(const void *arg, const char *value) { return *(const char *)arg != value[0]; }

static void test_hostile(void) {
    enum { ROWS = 700 };
    ColdOut extra = {0}, rec = {0};
    uint32_t at[ROWS + 1];
    make_records(&rec, at, ROWS);
    for (uint32_t r = 0; r < ROWS; r++) {
        cold_out_varint(&extra, at[r + 1] - at[r]);
        cold_out_bytes(&extra, rec.buf + at[r], at[r + 1] - at[r]);
    }
    ColdAux *good = gv_cold_aux_from_log(extra.buf, extra.len, ROWS);
    ASSERT(good && good->nkeys == 8 && good->ndict > 0, "index a log");
    uint64_t *bits = calloc(ROWS / 64 + 1, 8);
    int refused = 0;
    for (int i = 0; good && i < 6000; i++) {
        const ColdKey *k = &good->keys[rnd(good->nkeys)];
        ColdAddr a = i % 2 && k->nblocks ? k->blocks[rnd(k->nblocks)].addr : good->dict[rnd(good->ndict)].addr;
        size_t len = a.len - 4 - (rnd(3) ? 0 : rnd(a.len - 4));
        uint8_t *b = malloc(len ? len : 1);
        memcpy(b, good->image + a.off, len);
        for (uint32_t f = rnd(4); f-- > 0 && len;) b[rnd((uint32_t)len)] = (uint8_t)rnd(256);
        if (i % 2) refused += gv_cold_values_scan(b, len, &(ColdAux){.rows = ROWS, .format = 2}, any_value, "7", bits) != 0;
        else {
            char w[32];
            ColdTerm t;
            word(w, pick_word());
            int found = gv_cold_dict_find(b, len, w, &t);
            refused += found < 0;
            if (found > 0 && t.df <= ROWS) {
                ColdPost posts[ROWS];
                ColdPostBlock blocks[ROWS / COLD_POSTINGS + 1];
                refused += t.is_inline ? gv_cold_posts_decode(t.data.p, (size_t)(t.data.end - t.data.p), (uint32_t)t.df, UINT32_MAX, ROWS, posts) != 0
                                       : gv_cold_post_blocks(&t, ROWS, blocks) != 0;
            }
        }
        free(b);
        if (i % 6 == 0) {
            uint8_t *e = malloc(extra.len);
            memcpy(e, extra.buf, extra.len);
            e[rnd((uint32_t)extra.len)] = (uint8_t)rnd(256);
            ColdAux *x = gv_cold_aux_from_log(e, extra.len - (rnd(4) ? 0 : rnd(100)), ROWS);
            refused += !x;
            gv_cold_aux_free(x);
            free(e);
        }
    }
    printf("  %d refused\n", refused);
    ASSERT(refused > 1000, "malformed blocks are refused");
    free(bits);
    gv_cold_aux_free(good);
    gv_free(extra.buf);
    gv_free(rec.buf);
}

static float v1_val(uint64_t id, int j) { return (float)((id * 37 + (uint64_t)j * 11) % 23) + (float)(id % 5) * 30.0f; }

static void check_version1(GV_ColdIndex *ci, const char *what) {
    int ok = 1;
    for (uint64_t id = 0; id < 102; id++) {
        if (id >= 60 && id < 100) continue;
        float q[8];
        GV_ColdHit h[64];
        for (int j = 0; j < 8; j++) q[j] = v1_val(id == 7 || id > 59 ? id + 500 : id, j);
        int n = cold_index_search(ci, q, 64, h, NULL), at = -1;
        for (int i = 0; i < n; i++) if (h[i].id == id) at = i;
        ok &= n == 59 && (id >= 3 && id <= 5 ? at < 0 : at >= 0 && h[at].distance < 1e-3f);
    }
    ASSERT(ok, what);
}

static void test_version1(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "cold1");
    GV_ObjectStore *os = object_store_open_fs(root);
    for (size_t i = 0; i < sizeof(v1_objects) / sizeof(*v1_objects); i++)
        object_store_put(os, v1_objects[i].key, v1_objects[i].data, v1_objects[i].len);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 10, .build_threads = 1};
    GV_ColdIndex *ci = cold_index_open(os, "v1", &cfg, NULL);
    ASSERT(ci != NULL, "open a version 1 index");
    if (!ci) return;
    check_version1(ci, "a version 1 index searches");
    float q[8] = {0};
    GV_ColdMatch h[64];
    ASSERT(cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "kind == \"new\"", .k = 64}, h, NULL) == 0 &&
               cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "kind IS NULL", .k = 64}, h, NULL) == 59 &&
               cold_index_query(ci, &(GV_ColdQuery){.text = "hello", .k = 5}, h, NULL) == 0, "its rows have no attributes or text");
    GV_TypedMetadata kind = {.key = "kind", .value = typed_string("new")};
    GV_ColdDoc doc = {&kind, "hello world"};
    uint64_t id = 200;
    float v[8] = {500.0f};
    ASSERT(cold_index_append_docs(ci, &id, v, &doc, 1) == 0, "append a document to it");
    typed_value_free(&kind.value);
    for (int pass = 0; pass < 3; pass++) {
        ASSERT(cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "kind == \"new\"", .k = 64}, h, NULL) == 1 && h[0].id == 200 &&
                   cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "kind IS NULL", .k = 64}, h, NULL) == 59 &&
                   cold_index_query(ci, &(GV_ColdQuery){.text = "hello", .k = 5}, h, NULL) == 1 && h[0].id == 200, "old and new rows together");
        if (pass < 2) ASSERT(cold_index_compact(ci, pass) == 0, pass ? "full compaction" : "compaction");
    }
    ASSERT(cold_index_delete(ci, &id, 1) == 0 && cold_index_compact(ci, 1) == 0, "back to the old rows");
    check_version1(ci, "version 1 rows survive a rewrite");
    cold_index_close(ci);
    object_store_destroy(os);
    gv_test_rmrf(root);
}

static float v2_dist(uint64_t id, const float *q) {
    float v[8];
    for (int j = 0; j < 8; j++) v[j] = v1_val(id, j);
    return gv_distance_raw(q, v, 8, GV_DISTANCE_EUCLIDEAN);
}

static void check_version2(GV_ColdIndex *ci, const char *what) {
    int ok = 1;
    for (uint64_t id = 0; id < 61; id++) {
        float q[8];
        GV_ColdMatch h[64];
        char expr[64], text[16];
        for (int j = 0; j < 8; j++) q[j] = v1_val(id, j);
        snprintf(expr, sizeof(expr), "kind == \"k%d\" AND n >= 10", (int)(id % 4));
        snprintf(text, sizeof(text), "word%d", (int)(id % 7));
        int n = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .k = 64}, h, NULL), at = -1, want = 0;
        for (int i = 0; i < n; i++) if (h[i].id == id) at = i;
        ok &= n == 59 && (id == 3 || id == 4 ? at < 0 : at >= 0 && h[at].distance < 1e-3f);
        n = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = expr, .k = 64}, h, NULL);
        for (uint64_t r = 10; r < 61; r++) want += r % 4 == id % 4;
        ok &= n == want;
        for (int i = 0; i < n; i++) ok &= h[i].id >= 10 && h[i].id % 4 == id % 4 && fabsf(h[i].distance - v2_dist(h[i].id, q)) < 1e-3f;
        n = cold_index_query(ci, &(GV_ColdQuery){.text = text, .k = 64}, h, NULL);
        for (uint64_t r = want = 0; r < 61; r++) want += r % 7 == id % 7 && r != 3 && r != 4;
        ok &= n == want;
        for (int i = 0; i < n; i++) ok &= h[i].id % 7 == id % 7 && h[i].score > 0;
    }
    ASSERT(ok, what);
}

static void test_version2(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "cold2");
    GV_ObjectStore *os = object_store_open_fs(root);
    for (size_t i = 0; i < sizeof(v2_objects) / sizeof(*v2_objects); i++)
        object_store_put(os, v2_objects[i].key, v2_objects[i].data, v2_objects[i].len);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 10, .build_threads = 1};
    GV_ColdIndex *ci = cold_index_open(os, "v2", &cfg, NULL);
    ASSERT(ci != NULL, "open a version 2 index");
    if (!ci) return;
    check_version2(ci, "a version 2 index answers vector, filter and text queries");
    uint64_t id = 7;
    float v[8];
    for (int j = 0; j < 8; j++) v[j] = v1_val(id, j);
    GV_TypedMetadata n = {.key = "n", .value = typed_int(7)}, kind = {.key = "kind", .value = typed_string("k3"), .next = &n};
    ASSERT(cold_index_append_docs(ci, &id, v, &(GV_ColdDoc){&kind, "all word0"}, 1) == 0, "replace one of its rows");
    typed_value_free(&kind.value);
    check_version2(ci, "after a write to it");
    ASSERT(cold_index_compact(ci, 0) == 0, "compaction");
    check_version2(ci, "after a compaction");
    ASSERT(cold_index_compact(ci, 1) == 0, "full compaction");
    check_version2(ci, "after a full compaction");
    cold_index_close(ci);
    const unsigned char *old = NULL;
    size_t len = 0;
    for (size_t i = 0; i < sizeof(v2_objects) / sizeof(*v2_objects); i++) {
        if (strcmp(v2_objects[i].key, "v2/manifest") != 0) continue;
        old = v2_objects[i].data;
        len = v2_objects[i].len;
    }
    uint8_t *clean = malloc(len);
    size_t head = 48 + 16 * (size_t)gv_get_u32(old + 20), logs = 32 * (size_t)gv_get_u32(old + 36);
    memcpy(clean, old, head);
    gv_put_u32(clean + 36, 0);
    memcpy(clean + head, old + head + logs, len - head - logs);
    gv_put_u32(clean + len - logs - 4, gv_cold_crc(clean, len - logs - 4));
    object_store_put(os, "v2/manifest", clean, len - logs);
    free(clean);
    ci = cold_index_open(os, "v2", &cfg, NULL);
    GV_ColdInfo before, after, again;
    ASSERT(ci && cold_index_info(ci, &before) == 0 && before.pending_rows == 0 && before.segments == 1, "one clean version 2 segment");
    ASSERT(cold_index_compact(ci, 1) == 0 && cold_index_info(ci, &after) == 0 && after.version == before.version + 1 &&
               after.segment_rows == before.segment_rows, "a full compaction rewrites it");
    ASSERT(cold_index_compact(ci, 1) == 0 && cold_index_info(ci, &again) == 0 && again.version == after.version, "but only once");
    cold_index_close(ci);
    object_store_destroy(os);
    gv_test_rmrf(root);
}

#define SLOT_N 6000

static void slot_values(uint64_t id, int *a, int *b) {
    *a = (int)(id * 2654435761u % 6007 % 12);
    *b = (int)(id * 40503u % 6011 % 10);
}

static float slot_val(uint64_t id, int j) {
    uint32_t h = (uint32_t)(id * 7919 + (uint64_t)j * 104729) * 2654435761u;
    return (float)((id * 13 % 25 * 31 + (uint64_t)j * 17) % 13) - 6.0f + (float)(h >> 16) / 32768.0f;
}

static long slot_feed(void *arg, size_t max, uint64_t *ids, float *v, GV_ColdDoc *docs) {
    static GV_TypedMetadata meta[256][3];
    static char tag[256][2][16];
    static GV_TypedValue tags[256][2];
    uint64_t *next = arg;
    long n = 0;
    for (; *next < SLOT_N && (size_t)n < max && n < 256; n++, (*next)++) {
        int a, b;
        slot_values(ids[n] = *next, &a, &b);
        for (int j = 0; j < DIM; j++) v[n * DIM + j] = slot_val(*next, j);
        snprintf(tag[n][0], 16, "a%d", a);
        snprintf(tag[n][1], 16, "b%d", b);
        for (int i = 0; i < 2; i++) tags[n][i] = (GV_TypedValue){.type = GV_META_TYPE_STRING, .data.string_val = tag[n][i]};
        meta[n][0] = (GV_TypedMetadata){.key = "a", .value = typed_int(a), .next = &meta[n][1]};
        meta[n][1] = (GV_TypedMetadata){.key = "b", .value = typed_int(b), .next = &meta[n][2]};
        meta[n][2] = (GV_TypedMetadata){.key = "tags", .value = {.type = GV_META_TYPE_ARRAY}};
        meta[n][2].value.data.array_val.items = tags[n];
        meta[n][2].value.data.array_val.count = 2;
        meta[n][2].value.data.array_val.element_type = GV_META_TYPE_STRING;
        docs[n].attributes = meta[n];
    }
    return n;
}

static int slot_match(uint64_t id, int kind, int x) {
    int a, b;
    slot_values(id, &a, &b);
    switch (kind) {
        case 0: return a == x;
        case 1: return a >= x && a < x + 2;
        case 2: return a == x || b == x;
        case 3: return a >= x && a < x + 4 && b >= x && b < x + 2;
        default: return a == x || b == x + 1;
    }
}

static void slot_filter(char *out, size_t len, int kind, int x) {
    static const char *const form[] = {"a == %d", "a >= %d AND a < %d", "a == %d OR b == %d", "a >= %d AND a < %d AND b >= %d AND b < %d",
                                       "tags == \"a%d\" OR tags == \"b%d\""};
    int second = kind == 0 ? 0 : kind == 1 ? x + 2 : kind == 2 ? x : kind == 3 ? x + 4 : x + 1;
    snprintf(out, len, form[kind], x, second, x, x + 2);
}

static uint64_t check_slots(GV_ColdIndex *ci, GV_DistanceType metric, uint64_t dead, const char *what) {
    static float nearby[SLOT_N];
    size_t good = 0, total = 0;
    uint64_t bytes = 0, lists = 0;
    int ok = 1;
    for (int i = 0; i < 100; i++) {
        float q[DIM], v[DIM];
        char expr[128];
        GV_ColdMatch h[K];
        GV_ColdStats st;
        int kind = i % 5, x = i * 7 % 8;
        size_t n = 0;
        slot_filter(expr, sizeof(expr), kind, x);
        for (int j = 0; j < DIM; j++) q[j] = slot_val((uint64_t)i * 59, j) + 0.1f;
        for (uint64_t id = dead; id < SLOT_N; id++) {
            if (!slot_match(id, kind, x)) continue;
            for (int j = 0; j < DIM; j++) v[j] = slot_val(id, j);
            nearby[n++] = gv_distance_raw(q, v, DIM, metric);
        }
        int got = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = expr, .k = K}, h, &st);
        ok &= got == (int)(n < K ? n : K) && st.round_trips <= GV_COLD_TRIPS_FILTER;
        bytes += st.bytes_fetched;
        lists += st.lists;
        total += n < K ? n : K;
        for (int j = 0; j < got; j++) {
            size_t closer = 0;
            for (int d = 0; d < DIM; d++) v[d] = slot_val(h[j].id, d);
            float d = gv_distance_raw(q, v, DIM, metric);
            for (size_t r = 0; r < n; r++) closer += nearby[r] < d - 1e-4f;
            good += closer < K;
            ok &= h[j].id >= dead && slot_match(h[j].id, kind, x) && fabsf(d - h[j].distance) < 1e-3f && (j == 0 || h[j].id != h[j - 1].id);
        }
    }
    printf("  %s: recall %.4f, %.0f KB and %.1f lists a query\n", what, (double)good / (double)total, (double)bytes / 1024.0 / 100.0, (double)lists / 100.0);
    ASSERT(ok, "only live matching rows, at exact distances");
    ASSERT((double)good >= 0.97 * (double)total, what);
    return lists;
}

static void damage_slots(GV_ObjectStore *os, const char *prefix, const char *tmp) {
    GV_ColdConfig cfg = {.tmp_dir = tmp, .nprobe = 4};
    Keys k = {0};
    object_store_list(os, prefix, list_docs, &k);
    float v[DIM];
    for (int j = 0; j < DIM; j++) v[j] = slot_val(1000, j);
    GV_ColdQuery q = {.vector = v, .filter = "a == 3", .k = K};
    GV_ColdMatch want[K], h[K];
    int ok = 1, refused = 0;
    for (int i = -1; i < 150; i++) {
        void *data;
        size_t len;
        const char *key = k.keys[i < 0 ? 0 : i % k.n];
        if (object_store_get(os, key, &data, &len) != 0) {
            ok = 0;
            break;
        }
        size_t at = (size_t)rnd(30000);
        for (size_t b = at; b < len; b += 30000) ((unsigned char *)data)[b] ^= i < 0 ? 0 : 0x10;
        object_store_put(os, key, data, len);
        GV_ColdIndex *cold = cold_index_open(os, prefix, &cfg, NULL);
        int n = cold_index_query(cold, &q, i < 0 ? want : h, NULL);
        for (int j = 0; j < n && i >= 0; j++) ok &= n == K && h[j].id == want[j].id && h[j].distance == want[j].distance;
        refused += n < 0;
        cold_index_close(cold);
        for (size_t b = at; b < len; b += 30000) ((unsigned char *)data)[b] ^= i < 0 ? 0 : 0x10;
        object_store_put(os, key, data, len);
        gv_free(data);
    }
    printf("  %d queries refused\n", refused);
    ASSERT(k.n > 0 && ok && refused > 5, "damaged copies are refused");
}

static void test_slots(void) {
    static const GV_DistanceType metric[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT};
    static const char *const name[] = {"L2", "cosine", "dot"};
    for (int m = 0; m < 3; m++) {
        char root[512];
        gv_test_mkdtemp(root, sizeof(root), "colds");
        GV_ObjectStore *os = object_store_open_fs(root);
        uint64_t lists[2], ids[900];
        for (int i = 0; i < 900; i++) ids[i] = (uint64_t)i;
        for (int copies = 0; copies < 2; copies++) {
            const char *at = copies ? "with" : "without";
            GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 25, .build_threads = 3, .nprobe = 4,
                                 .filter_copies = copies ? 0 : GV_COLD_NO_COPIES};
            cold_index_create(os, at, DIM, metric[m]);
            GV_ColdIndex *ci = cold_index_open(os, at, &cfg, NULL);
            uint64_t next = 0;
            ASSERT(cold_index_build_docs(ci, slot_feed, &next) == 0, "build");
            cold_index_close(ci);
            ci = cold_index_open(os, at, &cfg, NULL);
            lists[copies] = check_slots(ci, metric[m], 0, name[m]);
            ASSERT(cold_index_delete(ci, ids, 900) == 0, "delete");
            check_slots(ci, metric[m], 900, "rows deleted");
            if (copies && m == 0) {
                ASSERT(cold_index_compact(ci, 1) == 0, "compaction");
                check_slots(ci, metric[m], 900, "after a compaction");
            }
            cold_index_close(ci);
        }
        ASSERT(lists[1] > 10 * lists[0], "copies in value order reach the matches of every list");
        if (m == 0) damage_slots(os, "with", root);
        object_store_destroy(os);
        gv_test_rmrf(root);
    }
}

typedef struct {
    GV_ColdIndex *ci;
    const Model *m;
    atomic_int stop;
    atomic_int errors;
    atomic_int queries;
} Readers;

static void *query_main(void *arg) {
    Readers *r = arg;
    for (int i = 0; !atomic_load(&r->stop) || i < 6; i++) {
        GV_ColdMatch h[K];
        GV_ColdQuery q = {.vector = i % 3 == 1 ? NULL : r->m->rows[i % 300].v, .text = i % 3 ? "w0a w4c w11z" : NULL,
                          .filter = i % 2 ? "n >= 0 AND kind != \"red\"" : NULL, .k = K};
        if (cold_index_query(r->ci, &q, h, NULL) != K) atomic_fetch_add(&r->errors, 1);
        atomic_fetch_add(&r->queries, 1);
    }
    return NULL;
}

static void test_concurrent(void) {
    char root[512], cache[600];
    gv_test_mkdtemp(root, sizeof(root), "coldqc");
    snprintf(cache, sizeof(cache), "%s_cache", root);
    GV_ObjectStore *os = object_store_open_fs(root);
    cold_index_create(os, "c", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.cache_dir = cache, .rows_per_list = 40, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "c", &cfg, NULL);
    Model m = {0}, more = {.next_id = 10000};
    for (int i = 0; i < 1500; i++) model_add(&m, m.next_id++);
    ASSERT(cold_index_build_docs(ci, feed_docs, &m) == 0, "build");
    Readers r = {.ci = ci, .m = &m};
    pthread_t t[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, query_main, &r);
    int ok = 1;
    for (int i = 0; i < 6; i++) ok &= append_rows(ci, &more, 40, 0) == 0 && (i % 3 != 2 || cold_index_compact(ci, i == 5) == 0);
    atomic_store(&r.stop, 1);
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    printf("  %d queries\n", atomic_load(&r.queries));
    ASSERT(ok && atomic_load(&r.errors) == 0, "queries run while rows arrive and segments change");
    cold_index_close(ci);
    object_store_destroy(os);
    model_free(&m);
    model_free(&more);
    gv_test_rmrf(cache);
    gv_test_rmrf(root);
}

int main(void) {
    test_random();
    test_rules();
    test_faults();
    test_damage();
    test_spill();
    test_hostile();
    test_version1();
    test_version2();
    test_slots();
    test_concurrent();
    printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
    return failures != 0;
}
