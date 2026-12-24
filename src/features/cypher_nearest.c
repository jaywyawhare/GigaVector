/**
 * @file cypher_nearest.c
 * @brief Cypher and vector indexes: the nearest nodes of a pattern, and vector hits as rows.
 */
#include "features/cypher_internal.h"
#include "features/cypher_vector.h"
#include "features/knowledge_graph_internal.h"
#include "core/memory.h"
#include "core/numfmt.h"
#include "core/utils.h"

#include <stdio.h>
#include <string.h>
#include <strings.h>

/** Matches read before asking whether the pattern admits a large part of the index. */
#define NEAR_FIRST_MATCHES 4096u
/** Indexed nodes tried against the pattern to estimate that part, and the least that must fit. */
#define NEAR_SAMPLE 64u
#define NEAR_SAMPLE_FIT 8u
/** Walk beam of a search. */
#define NEAR_BEAM 200u

/** `vector_distance(var.prop, query)` over an index. */
typedef struct {
    const KG_VecIndex *ix;
    KG_VecIndexInfo info;
    const char *var;
    float *q; size_t dim;
    size_t k;
    const CyMatch *m;
    const RowSet *in;
} Near;

/** The index rows of the nodes a pattern binds. */
typedef struct {
    const Near *nearby;
    GV_IdBits rows;
    size_t matches, stop_at;
    int missing, oom;
} Fits;

/** @brief Metric of a distance function call, or -1 when no index can serve it. */
static int near_metric(const Opd *f, const Row *row) {
    static const struct { const char *fn; int metric; } fns[] = {
        {"vector_distance_l2", GV_DISTANCE_EUCLIDEAN}, {"vector_distance_cosine", GV_DISTANCE_COSINE},
        {"vector_distance_dot", GV_DISTANCE_DOT_PRODUCT}};
    if (f->k != OPD_FUNC || !f->fname || f->nargs < 2) return -1;
    for (size_t i = 0; i < sizeof(fns) / sizeof(fns[0]); i++)
        if (strcasecmp(f->fname, fns[i].fn) == 0) return fns[i].metric;
    if (strcasecmp(f->fname, "vector_distance") != 0) return -1;
    if (f->nargs == 2) return GV_DISTANCE_EUCLIDEAN;
    if (cy_opd_bound(f->args[2], row) != 1) return -1;
    char *name = cy_val_of(f->args[2], row);
    GV_CypherVecDistType t = cypher_parse_vecdist_type(name);
    gv_free(name);
    return t == GV_VECDIST_L2 ? GV_DISTANCE_EUCLIDEAN : t == GV_VECDIST_COSINE ? GV_DISTANCE_COSINE
         : t == GV_VECDIST_DOT ? GV_DISTANCE_DOT_PRODUCT : -1;
}

/** @brief Fill @p n for the order expression @p by; 1, or 0 when no index serves it. */
static int near_open(Near *n, const Opd *by, size_t k, const CyMatch *m, const RowSet *in) {
    const GV_KnowledgeGraph *kg = cy_query()->kg;
    static const Row none = {0};
    const Row *row = in->n == 1 ? &in->r[0] : &none;
    memset(n, 0, sizeof(*n));
    if (m->optional || in->n == 0 || by->k != OPD_FUNC || by->nargs < 2 || by->args[0]->k != OPD_PROP) return 0;
    int metric = near_metric(by, row);
    if (metric < 0 || cy_opd_bound(by->args[1], row) != 1 || cy_row_find(&in->r[0], by->args[0]->var)) return 0;
    n->var = cy_intern(by->args[0]->var);
    for (size_t p = 0; p < m->npat && !n->ix; p++)
        for (size_t i = 0; i < m->pats[p].nn && !n->ix; i++) {
            const Node *node = &m->pats[p].node[i];
            if (!node->var || !n->var || strcmp(node->var, n->var) != 0) continue;
            for (size_t l = 0; l < node->nlabels && !n->ix; l++)
                n->ix = kg_vindex_find_locked(kg, node->labels[l], by->args[0]->prop, (GV_DistanceType)metric);
        }
    if (!n->ix) return 0;
    char *text = cy_val_of(by->args[1], row);
    n->dim = cypher_parse_vector(text, &n->q);
    gv_free(text);
    kg_vindex_info(n->ix, &n->info);
    n->k = k;
    n->m = m;
    n->in = in;
    return n->dim > 0 && n->dim == n->info.dim && !n->info.stale && k <= n->info.count;
}

static int fits_add(void *ctx, const Row *row) {
    Fits *f = (Fits *)ctx;
    const Bind *b = cy_row_find(row, f->nearby->var);
    size_t at = b ? kg_vindex_row(f->nearby->ix, b->id) : SIZE_MAX;
    if (at == SIZE_MAX) f->missing = 1;
    else if (gv_id_bits_add(&f->rows, at) != 0) f->oom = 1;
    return ++f->matches == f->stop_at || f->oom;
}

/** @brief Match the pattern and gather the index rows of its nodes, up to @p stop_at matches (0 for all); NULL on error. */
static GV_IdBitmap *near_fits(const Near *n, size_t stop_at, Fits *f) {
    CyMatch m = *n->m;
    *f = (Fits){.nearby = n, .stop_at = stop_at};
    m.fn = fits_add;
    m.ctx = f;
    m.count = NULL;
    int rc = cy_match(&m, n->in->r, n->in->n);
    return gv_id_bits_finish(&f->rows, rc == 0 && !f->oom);
}

/** @brief Whether the pattern has a match with the ordered variable bound to @p id. */
static int near_one(const Near *n, uint64_t id) {
    int found = 0;
    CyMatch m = *n->m;
    m.fn = cy_match_found;
    m.ctx = &found;
    m.count = NULL;
    Row row = cy_row_copy(&n->in->r[0]);
    if (cy_row_push(&row, (Bind){.var = n->var, .id = id}) == 0) (void)cy_match(&m, &row, 1);
    cy_row_free(&row);
    return found;
}

/** @brief Take index hits in order and keep those the pattern fits: 1 with k of them in @p ids, else 0. */
static int near_walk(const Near *n, uint64_t *ids) {
    uint64_t sample[NEAR_SAMPLE];
    size_t ns = kg_vindex_spread(n->ix, sample, NEAR_SAMPLE), fit = 0;
    for (size_t i = 0; i < ns; i++) fit += (size_t)near_one(n, sample[i]);
    if (fit < NEAR_SAMPLE_FIT) return 0;
    double part = (double)fit / (double)ns;
    if (kg_vindex_scan_wins(n->ix, n->k, (uint64_t)(part * (double)n->info.count / 2))) return 0;
    for (int spread = 2; spread <= 8; spread *= 4) {
        double want = (double)n->k / part * spread + 32;
        if (want > (double)n->info.count / 4) return 0;
        size_t w = (size_t)want, got = 0;
        uint64_t *hit = (uint64_t *)gv_alloc(w * sizeof(uint64_t));
        int nh = hit ? kg_vindex_search_locked(n->ix, n->q, n->dim, w, w * 2 > NEAR_BEAM ? w * 2 : NEAR_BEAM, NULL, hit, NULL) : -1;
        for (int i = 0; i < nh && got < n->k; i++)
            if (near_one(n, hit[i])) ids[got++] = hit[i];
        gv_free(hit);
        if (got == n->k) return 1;
        if (nh < 0) return 0;
    }
    return 0;
}

/** @brief Whether the pattern is only `(n:Label)`, so every indexed node fits. */
static int near_whole(const CyMatch *m) {
    const Pattern *p = &m->pats[0];
    return m->npat == 1 && p->nn == 1 && p->node[0].nlabels == 1 && p->node[0].props.np == 0 && !m->where;
}

int cy_nearest(const Opd *by, size_t k, const CyMatch *m, const RowSet *in, RowSet *out) {
    Near n;
    GV_IdBitmap *rows = NULL;
    uint64_t *ids = NULL;
    int found = 0;
    if (!near_open(&n, by, k, m, in) || !(ids = (uint64_t *)gv_alloc(k * sizeof(uint64_t)))) goto done;
    size_t beam = k * 4 > NEAR_BEAM ? k * 4 : NEAR_BEAM, want = k;
    if (near_whole(m)) {
        found = kg_vindex_search_locked(n.ix, n.q, n.dim, k, beam, NULL, ids, NULL);
    } else {
        Fits f;
        int large = n.info.count > NEAR_FIRST_MATCHES && in->n == 1;
        rows = near_fits(&n, large ? NEAR_FIRST_MATCHES : 0, &f);
        if (rows && large && f.matches == NEAR_FIRST_MATCHES) {
            if (near_walk(&n, ids)) found = (int)k;
            else {
                gv_id_bitmap_free(rows);
                rows = near_fits(&n, 0, &f);
            }
        }
        if (!found && rows) {
            uint64_t card = gv_id_bitmap_cardinality(rows);
            if (card < k) want = f.missing ? k : (size_t)card;
            if (card > 0) found = kg_vindex_search_locked(n.ix, n.q, n.dim, want, beam, rows, ids, NULL);
        }
    }
    if (cy_failed() || found < 0 || (size_t)found < want) { found = 0; goto done; }
    for (int i = 0; i < found; i++)
        for (size_t r = 0; r < in->n; r++) {
            Row row = cy_row_copy(&in->r[r]);
            if (cy_row_push(&row, (Bind){.var = n.var, .id = ids[i]}) == 0) (void)cy_rs_push(out, &row);
            cy_row_free(&row);
        }
done:
    gv_id_bitmap_free(rows);
    gv_free(ids);
    gv_free(n.q);
    return found > 0;
}

/** @brief A distance as a similarity, larger being nearer, on the scale Neo4j reports. */
static double near_score(GV_DistanceType metric, float d) {
    if (metric == GV_DISTANCE_COSINE) return 1.0 - (double)d / 2.0;
    if (metric == GV_DISTANCE_EUCLIDEAN) return 1.0 / (1.0 + (double)d * (double)d);
    return -(double)d;
}

/** @brief A score or distance to the six digits that a float distance is good for. */
static char *near_text(double v) {
    char b[48];
    gv_snprintf_c(b, sizeof(b), "%g", v);
    return gv_dup_cstr(b);
}

/**
 * @brief Read the arguments of queryNodes on @p row, NULL to check the constant ones only: the index in @p ix, the
 * count in @p k and the vector in @p v, owned by the caller, of @p dim values. An error is left in the query.
 */
static void call_args(CyQuery *q, const Opd args[3], const Row *row, const KG_VecIndex **ix, double *k, float **v, size_t *dim) {
    static const Row none = {0};
    int use[3];
    for (int i = 0; i < 3; i++) use[i] = row || cy_opd_bound(&args[i], &none) == 1;
    if (!row) row = &none;
    KG_VecIndexInfo info = {0};
    if (use[0]) {
        char *name = cy_val_of(&args[0], row);
        *ix = name ? kg_vindex_named_locked(q->kg, name) : NULL;
        if (*ix) kg_vindex_info(*ix, &info);
        else if (!q->err[0]) snprintf(q->err, CY_ERR, "no vector index named '%.80s'", name ? name : "");
        gv_free(name);
    }
    if (use[1]) {
        CyVal count = cy_eval_val(&args[1], row);
        if (!cy_val_num(&count, k) || *k < 1 || *k > 1e9) (void)cy_fail("queryNodes needs a count of at least 1");
        cy_val_free(&count);
    }
    if (*ix && info.stale) (void)cy_fail("the vector index could not be rebuilt");
    if (use[2]) {
        char *text = cy_val_of(&args[2], row);
        *dim = cypher_parse_vector(text, v);
        gv_free(text);
        if ((*dim == 0 || (info.dim && *dim != info.dim)) && !q->err[0])
            snprintf(q->err, CY_ERR, "the query vector has %zu values, the index %zu", *dim, info.dim);
    }
}

int cy_nearest_call(const Opd args[3], const char *const yield[3], const RowSet *in, RowSet *out) {
    CyQuery *q = cy_query();
    if (q->dry) {
        const KG_VecIndex *ix = NULL;
        double k;
        float *v = NULL;
        size_t dim;
        call_args(q, args, NULL, &ix, &k, &v, &dim);
        gv_free(v);
    }
    for (size_t r = 0; r < in->n && !cy_failed(); r++) {
        const KG_VecIndex *ix = NULL;
        double k = 0;
        float *v = NULL;
        size_t dim = 0;
        KG_VecIndexInfo info = {0};
        call_args(q, args, &in->r[r], &ix, &k, &v, &dim);
        if (ix) kg_vindex_info(ix, &info);
        size_t want = k < (double)info.count ? (size_t)k : info.count;
        if (!cy_failed() && want > 0) {
            uint64_t *ids = (uint64_t *)gv_alloc(want * sizeof(uint64_t));
            float *d = (float *)gv_alloc(want * sizeof(float));
            int n = ids && d ? kg_vindex_search_locked(ix, v, dim, want, want * 4 > NEAR_BEAM ? want * 4 : NEAR_BEAM, NULL, ids, d) : -1;
            if (n < 0) q->oom = 1;
            for (int i = 0; i < n && !q->oom; i++) {
                Row row = cy_row_copy(&in->r[r]);
                char *score = near_text(near_score(info.metric, d[i])), *dist = near_text(d[i]);
                if (yield[0]) (void)cy_row_push(&row, (Bind){.var = cy_intern(yield[0]), .id = ids[i]});
                if (yield[1]) (void)cy_row_bind_val(&row, yield[1], score);
                if (yield[2]) (void)cy_row_bind_val(&row, yield[2], dist);
                (void)cy_rs_push(out, &row);
                cy_row_free(&row);
                gv_free(score);
                gv_free(dist);
            }
            gv_free(ids);
            gv_free(d);
        }
        gv_free(v);
    }
    return cy_failed() ? -1 : 0;
}
