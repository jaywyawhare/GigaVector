/**
 * @file cypher_project.c
 * @brief Cypher WITH and RETURN: rows are projected, grouped, de-duplicated and cut to the first k as they arrive.
 */
#include "features/cypher_internal.h"
#include "core/id_bitmap.h"
#include "core/memory.h"
#include "core/numfmt.h"
#include "core/utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/** An ORDER BY key: text, and its number when it is one. */
typedef struct { const char *s; CyNum n; int num; } Key;

/** Running state of one aggregate of one group. */
typedef struct {
    size_t n;
    double sum;
    long long isum;              /**< the sum so far while every value was an integer and it fits, else inexact is set */
    int inexact;
    CyVal best;                  /**< min or max so far, owning its text */
    double *v; size_t nv, cv;    /**< values, for the spread aggregates */
    CyTexts list;                /**< collected or distinct texts */
    GV_InternSet texts;
    GV_IdBitmap *nodes, *rels;   /**< distinct ids */
} Acc;

struct CyProjRun {
    CyQuery *q;
    CyProj *p;
    int agg;
    size_t nagg, width;          /**< aggregates per group; binds per output row */
    size_t skip, limit;          /**< limit is SIZE_MAX when absent */
    int ord_col[CY_MAXORD];      /**< item that gives the key, or -1 to evaluate it */
    const char *name[CY_MAXRET + CY_MAXORD];
    Bind *out;                   /**< nout rows of width binds, in the query arena */
    Bind **rows; size_t nout, cout;
    Key *keys;                   /**< order keys of each row */
    size_t *seq, *heap;          /**< arrival number of each row; heap of the k first ones */
    size_t topk, arrived;
    GV_InternSet seen;
    Acc *acc; size_t cacc;
    Bind *cand;                  /**< the row being looked up in seen */
    Row env;
};

static Agg agg_of(const Lex *lx) {
    static const struct { const char *name; Agg a; } fns[] = {
        {"count", AG_COUNT}, {"collect", AG_COLLECT}, {"sum", AG_SUM}, {"avg", AG_AVG}, {"min", AG_MIN}, {"max", AG_MAX},
        {"stdev", AG_STDEV}, {"stdevp", AG_STDEVP}, {"percentilecont", AG_PCTCONT}, {"percentiledisc", AG_PCTDISC}};
    if (lx->pos + 1 >= lx->n || lx->v[lx->pos + 1].t != T_LP) return AG_NONE;
    for (size_t i = 0; i < sizeof(fns) / sizeof(fns[0]); i++)
        if (cy_kw(&lx->v[lx->pos], fns[i].name)) return fns[i].a;
    return AG_NONE;
}

/** @brief Parse an aggregate call or a value expression into @p it. */
static int parse_item(Lex *lx, Ret *it) {
    it->agg = agg_of(lx);
    if (it->agg == AG_NONE) return cy_parse_value(lx, &it->opd);
    cy_adv(lx);
    cy_adv(lx);
    if (it->agg == AG_COUNT && cy_pk(lx)->t == T_STAR) {
        it->agg = AG_COUNTSTAR;
        cy_adv(lx);
        return cy_eat(lx, T_RP, "')'");
    }
    if (cy_skip_kw(lx, "distinct")) it->distinct = 1;
    if (cy_parse_value(lx, &it->opd)) return -1;
    if (cy_agg_has_pct(it->agg)) {
        if (cy_eat(lx, T_COMMA, "','")) return -1;
        if (cy_pk(lx)->t != T_NUMBER) return cy_lex_fail(lx, "percentile expects a numeric fraction");
        it->aggarg = gv_strtod_c(cy_adv(lx)->s, NULL);
    }
    return cy_eat(lx, T_RP, "')'");
}

int cy_parse_projection(Lex *lx, CyProj *p, int with) {
    memset(p, 0, sizeof(*p));
    p->with = with;
    if (cy_skip_kw(lx, "distinct")) p->distinct = 1;
    int more = 1;
    if (cy_pk(lx)->t == T_STAR) {
        p->star = 1;
        cy_adv(lx);
        more = cy_skip(lx, T_COMMA);
    }
    while (more) {
        if (p->ni >= CY_MAXRET) { snprintf(lx->err, CY_ERR, "too many %s items", with ? "WITH" : "RETURN"); return -1; }
        Ret *it = &p->item[p->ni++];
        if (parse_item(lx, it)) return -1;
        if (cy_skip_kw(lx, "as")) {
            if (cy_pk(lx)->t != T_IDENT) return cy_lex_fail(lx, "expected alias");
            it->alias = gv_dup_cstr(cy_adv(lx)->s);
        }
        more = cy_skip(lx, T_COMMA);
    }
    if (cy_skip_kw(lx, "order")) {
        if (!cy_kw(cy_pk(lx), "by")) return cy_lex_fail(lx, "expected BY");
        do {
            cy_adv(lx);
            if (p->no >= CY_MAXORD) return cy_lex_fail(lx, "too many ORDER BY items");
            Ord *o = &p->ord[p->no++];
            if (parse_item(lx, &o->by)) return -1;
            o->desc = cy_kw(cy_pk(lx), "desc") || cy_kw(cy_pk(lx), "descending");
            if (o->desc || cy_kw(cy_pk(lx), "asc") || cy_kw(cy_pk(lx), "ascending")) cy_adv(lx);
        } while (cy_pk(lx)->t == T_COMMA);
    }
    if (cy_skip_kw(lx, "skip")) { p->has_skip = 1; if (cy_parse_operand(lx, &p->skip)) return -1; }
    if (cy_skip_kw(lx, "limit")) { p->has_limit = 1; if (cy_parse_operand(lx, &p->limit)) return -1; }
    if (with && cy_skip_kw(lx, "where")) {
        p->where = cy_parse_or(lx);
        if (!p->where) return -1;
    }
    return 0;
}

void cy_proj_clear(CyProj *p) {
    for (size_t i = 0; i < p->ni + p->nhide; i++) { cy_opd_clear(&p->item[i].opd); gv_free(p->item[i].alias); }
    for (size_t i = 0; i < p->no; i++) cy_opd_clear(&p->ord[i].by.opd);
    cy_opd_clear(&p->skip);
    cy_opd_clear(&p->limit);
    cy_expr_free(p->where);
    memset(p, 0, sizeof(*p));
}

int cy_proj_expand_star(CyProj *p, const char *const *scope, size_t n, char *err) {
    if (!p->star) return 0;
    if (p->ni + n > CY_MAXRET) { snprintf(err, CY_ERR, "too many variables for *"); return -1; }
    memmove(&p->item[n], &p->item[0], p->ni * sizeof(Ret));
    memset(&p->item[0], 0, n * sizeof(Ret));
    p->ni += n;
    p->star = 0;
    for (size_t i = 0; i < n; i++) {
        p->item[i].opd.k = OPD_VAR;
        p->item[i].opd.var = gv_dup_cstr(scope[i]);
        if (!p->item[i].opd.var) return -1;
    }
    return 0;
}

/** @brief Column name of item @p r. */
static char *col_name(const Ret *r) {
    static const char *const fns[] = {[AG_COUNT] = "count", [AG_COLLECT] = "collect", [AG_SUM] = "sum", [AG_AVG] = "avg",
        [AG_MIN] = "min", [AG_MAX] = "max", [AG_STDEV] = "stDev", [AG_STDEVP] = "stDevP",
        [AG_PCTCONT] = "percentileCont", [AG_PCTDISC] = "percentileDisc"};
    if (r->alias) return gv_dup_cstr(r->alias);
    if (r->agg == AG_COUNTSTAR) return gv_dup_cstr("count(*)");
    char base[128], buf[192];
    if (r->opd.k == OPD_TYPE) snprintf(base, sizeof(base), "type(%s)", r->opd.var);
    else if (r->opd.k == OPD_PROP) snprintf(base, sizeof(base), "%s.%s", r->opd.var, r->opd.prop);
    else if (r->opd.k == OPD_LIT) snprintf(base, sizeof(base), "%s", r->opd.lit ? r->opd.lit : "");
    else snprintf(base, sizeof(base), "%s", r->opd.var ? r->opd.var : "");
    if (r->agg == AG_NONE) return gv_dup_cstr(base);
    snprintf(buf, sizeof(buf), "%s(%s%s)", fns[r->agg], r->distinct ? "DISTINCT " : "", base);
    return gv_dup_cstr(buf);
}

static int opd_same(const Opd *a, const Opd *b);

/** @brief Whether two simple expressions are written the same but for their left operands; 0 when either has scopes of its own. */
static int opd_same_node(const Opd *a, const Opd *b) {
    if (a->k != b->k || a->nargs != b->nargs || a->binop != b->binop || a->littype != b->littype) return 0;
    if (a->ncase || a->celse || a->lclist || a->lcwhere || a->pcpat || a->nmk || b->ncase || b->celse || b->lclist || b->lcwhere || b->pcpat || b->nmk) return 0;
    const char *x[] = {a->var, a->prop, a->lit}, *y[] = {b->var, b->prop, b->lit};
    for (int i = 0; i < 3; i++) if (strcmp(x[i] ? x[i] : "", y[i] ? y[i] : "") != 0) return 0;
    if (strcasecmp(a->fname ? a->fname : "", b->fname ? b->fname : "") != 0) return 0;
    if (!a->r != !b->r || (a->r && !opd_same(a->r, b->r))) return 0;
    for (size_t i = 0; i < a->nargs; i++) if (!opd_same(a->args[i], b->args[i])) return 0;
    return 1;
}

/** @brief Whether two simple expressions are written the same; 0 when either has scopes of its own. */
static int opd_same(const Opd *a, const Opd *b) {
    for (; a && b; a = a->l, b = b->l) if (!opd_same_node(a, b)) return 0;
    return !a && !b;
}

static const char *item_name(const Ret *it) {
    return it->alias ? it->alias : it->opd.var ? it->opd.var : it->agg != AG_NONE ? "agg" : "expr";
}

/** @brief Variable that item @p i of a WITH binds. */
const char *cy_proj_name(const CyProj *p, size_t i) { return item_name(&p->item[i]); }

/** @brief Item that already computes order key @p o, or -1. */
static int find_item(const CyProj *p, const Ret *o) {
    for (size_t c = 0; c < p->ni; c++)
        if (o->agg == AG_NONE && o->opd.k == OPD_VAR && p->item[c].alias && strcmp(p->item[c].alias, o->opd.var) == 0) return (int)c;
    for (size_t c = 0; c < p->ni + p->nhide; c++) {
        const Ret *it = &p->item[c];
        if (it->agg == o->agg && it->distinct == o->distinct && it->aggarg == o->aggarg && opd_same(&it->opd, &o->opd)) return (int)c;
    }
    return -1;
}

int cy_proj_counts_matches(const CyProj *p, const CyMatch *req) {
    if (req->optional || p->star || p->ni == 0 || p->no > 0) return 0;
    for (size_t i = 0; i < p->ni; i++) {
        const Ret *it = &p->item[i];
        if (it->agg == AG_COUNTSTAR) continue;
        if (it->agg != AG_COUNT || it->distinct || it->opd.k != OPD_VAR) return 0;
        int bound = 0;
        for (size_t k = 0; k < req->npat; k++)
            for (size_t j = 0; j < req->pats[k].nn; j++) {
                const char *v = req->pats[k].node[j].var;
                const char *r = j + 1 < req->pats[k].nn ? req->pats[k].rel[j].var : NULL;
                bound |= (v && strcmp(v, it->opd.var) == 0) || (r && strcmp(r, it->opd.var) == 0);
            }
        if (!bound) return 0;
    }
    return 1;
}

/** @brief Evaluate SKIP or LIMIT to a count; -1 with an error unless it is a whole number of at least 0. */
static int eval_count(CyQuery *q, const Opd *o, const char *what, size_t *out) {
    Row none = {0};
    CyVal v = cy_eval_val(o, &none);
    double d = -1;
    int ok = cy_val_num(&v, &d) && d >= 0 && d == floor(d);
    cy_val_free(&v);
    if (!ok) { snprintf(q->err, CY_ERR, "%s needs a whole number of at least 0", what); return -1; }
    *out = d < 9e15 ? (size_t)d : (size_t)9e15;
    return 0;
}

CyProjRun *cy_proj_begin(CyProj *p) {
    CyQuery *q = cy_query();
    CyProjRun *r = (CyProjRun *)gv_calloc(1, sizeof(CyProjRun));
    if (!r) { q->oom = 1; return NULL; }
    r->q = q;
    r->p = p;
    r->limit = SIZE_MAX;
    if ((p->has_skip && eval_count(q, &p->skip, "SKIP", &r->skip) != 0) ||
        (p->has_limit && eval_count(q, &p->limit, "LIMIT", &r->limit) != 0)) {
        gv_free(r);
        return NULL;
    }
    for (size_t c = 0; c < p->ni; c++) r->agg |= p->item[c].agg != AG_NONE;
    for (size_t o = 0; o < p->no; o++) r->agg |= p->ord[o].by.agg != AG_NONE;
    for (size_t o = 0; o < p->no; o++) {
        r->ord_col[o] = find_item(p, &p->ord[o].by);
        if (r->ord_col[o] >= 0 || p->ord[o].by.agg == AG_NONE) continue;
        r->ord_col[o] = (int)(p->ni + p->nhide);
        p->item[p->ni + p->nhide++] = p->ord[o].by;
        memset(&p->ord[o].by, 0, sizeof(Ret));
    }
    r->width = p->ni + p->nhide;
    for (size_t c = 0; c < r->width; c++) {
        r->name[c] = cy_intern(item_name(&p->item[c]));
        r->nagg += p->item[c].agg != AG_NONE;
    }
    if (!r->agg && !p->distinct && p->no > 0 && r->limit < SIZE_MAX / 4) r->topk = r->skip + r->limit;
    r->cand = (Bind *)gv_calloc(r->width ? r->width : 1, sizeof(Bind));
    if (!r->cand) { q->oom = 1; cy_proj_free(r); return NULL; }
    return r;
}

const Opd *cy_proj_smallest(const CyProjRun *r, size_t *k) {
    if (!r->topk || r->p->no != 1 || r->p->ord[0].desc) return NULL;
    *k = r->topk;
    return r->ord_col[0] >= 0 ? &r->p->item[r->ord_col[0]].opd : &r->p->ord[0].by.opd;
}

static void acc_free(Acc *a) {
    cy_val_free(&a->best);
    gv_free(a->v);
    cy_texts_free(&a->list);
    gv_intern_free(&a->texts);
    gv_id_bitmap_free(a->nodes);
    gv_id_bitmap_free(a->rels);
}

void cy_proj_free(CyProjRun *r) {
    if (!r) return;
    for (size_t i = 0; i < r->cacc; i++) acc_free(&r->acc[i]);
    gv_free(r->acc);
    gv_free(r->rows);
    gv_free(r->keys);
    gv_free(r->seq);
    gv_free(r->heap);
    gv_free(r->cand);
    gv_intern_free(&r->seen);
    cy_row_free(&r->env);
    gv_free(r);
}

/** @brief Value of @p o on @p row as a bind; text that must be freed or copied is returned in @p own or marked tmp. */
static Bind eval_bind(const Opd *o, const Row *row, char **own) {
    Bind b = {.is_val = 1};
    *own = NULL;
    if (o->k == OPD_VAR) {
        const Bind *v = cy_row_find(row, o->var);
        if (v) b = *v;
        return b;
    }
    int found;
    b.pred = cy_ref(o, row, &found);
    b.tmp = o->k == OPD_LIT || cy_query()->writes;
    if (o->k == OPD_PROP && cy_row_find(row, o->var) && cy_row_find(row, o->var)->tmp) b.tmp = 1;
    if (!found) { b.pred = *own = cy_val_of(o, row); b.tmp = 1; }
    if (b.pred && !b.pred[0]) b.pred = NULL;
    return b;
}

/** @brief Copy scratch text of @p b into the query arena. */
static int keep_bind(CyQuery *q, Bind *b) {
    if (!b->tmp) return 0;
    b->tmp = 0;
    if (!b->pred) return 0;
    b->pred = gv_arena_strdup(&q->mem, b->pred);
    if (!b->pred) q->oom = 1;
    return b->pred ? 0 : -1;
}

static int binds_same(const CyProjRun *r, const Bind *a, const Bind *b) {
    for (size_t c = 0; c < r->width; c++) {
        if (r->p->item[c].agg != AG_NONE) continue;
        if (a[c].is_val != b[c].is_val || a[c].is_rel != b[c].is_rel) return 0;
        if (a[c].is_val ? !gv_cells_eq((char *const *)&a[c].pred, (char *const *)&b[c].pred, 1) : a[c].id != b[c].id) return 0;
    }
    return 1;
}

/** @brief gv_intern equality where the slot past the stored rows is the candidate. */
static int seen_eq(void *ctx, size_t a, size_t b) {
    const CyProjRun *r = (const CyProjRun *)ctx;
    return binds_same(r, a == r->nout ? r->cand : r->rows[a], b == r->nout ? r->cand : r->rows[b]);
}

static uint64_t binds_hash(const CyProjRun *r, const Bind *b) {
    uint64_t h = GV_HASH_SEED;
    for (size_t c = 0; c < r->width; c++) {
        if (r->p->item[c].agg != AG_NONE) continue;
        h = b[c].is_val ? gv_hash_str_fold(h, b[c].pred) : gv_mix64(h ^ b[c].id ^ ((uint64_t)b[c].is_rel << 63));
    }
    return h;
}

static Key key_of(const char *s) {
    Key k = {.s = s ? s : ""};
    k.num = cy_num_of(k.s, &k.n);
    return k;
}

/** @brief Order of two rows by their keys: text, then numbers, then missing values. */
static int keys_cmp(void *ctx, size_t a, size_t b) {
    const CyProjRun *r = (const CyProjRun *)ctx;
    size_t no = r->p->no;
    for (size_t o = 0; o < no; o++) {
        const Key *x = &r->keys[a * no + o], *y = &r->keys[b * no + o];
        int c = !x->s[0] || !y->s[0] ? !x->s[0] - !y->s[0] : x->num != y->num ? x->num - y->num
              : x->num ? cy_num_cmp(&x->n, &y->n) : strcmp(x->s, y->s);
        if (c) return r->p->ord[o].desc ? -c : c;
    }
    return 0;
}

/** @brief keys_cmp with arrival order as the tie-break. */
static int arrival_cmp(void *ctx, size_t a, size_t b) {
    const CyProjRun *r = (const CyProjRun *)ctx;
    int c = keys_cmp(ctx, a, b);
    return c ? c : (r->seq[a] > r->seq[b]) - (r->seq[a] < r->seq[b]);
}

/** @brief Room for one more output row and the order keys of a candidate past it; 0 or -1. */
static int out_reserve(CyProjRun *r) {
    if (r->nout + 1 < r->cout) return 0;
    size_t cap = r->cout ? r->cout * 2 : 64, no = r->p->no;
    Bind **rows = (Bind **)gv_realloc(r->rows, cap * sizeof(Bind *));
    if (rows) r->rows = rows;
    size_t *seq = (size_t *)gv_realloc(r->seq, cap * sizeof(size_t));
    if (seq) r->seq = seq;
    Key *keys = no ? (Key *)gv_realloc(r->keys, cap * no * sizeof(Key)) : NULL;
    if (keys) r->keys = keys;
    if (!rows || !seq || (no && !keys)) { r->q->oom = 1; return -1; }
    r->cout = cap;
    return 0;
}

/** @brief Fill the order keys of slot @p at for output row @p b; text not from the row is returned in @p own. */
static void order_keys(CyProjRun *r, size_t at, const Bind *b, const Row *in, char **own) {
    const CyProj *p = r->p;
    int env = 0;
    for (size_t o = 0; o < p->no; o++) {
        Opd var = {.k = OPD_VAR};
        const Opd *e = &p->ord[o].by.opd;
        own[o] = NULL;
        r->env.n = env ? r->env.n : 0;
        if (r->ord_col[o] >= 0) {
            const Bind *x = &b[r->ord_col[o]];
            if (x->is_val || x->is_rel) { r->keys[at * p->no + o] = key_of(x->pred); continue; }
            var.var = (char *)(uintptr_t)r->name[r->ord_col[o]];
            Bind one = *x;
            one.var = var.var;
            Row row = {&one, 1, 1};
            int found;
            r->keys[at * p->no + o] = key_of(cy_ref(&var, &row, &found));
            continue;
        }
        if (!env) {
            for (size_t i = 0; in && !r->agg && i < in->n; i++) (void)cy_row_push(&r->env, in->b[i]);
            for (size_t c = 0; c < p->ni; c++) {
                Bind x = b[c];
                x.var = r->name[c];
                if (r->agg || p->item[c].alias) (void)cy_row_push(&r->env, x);
            }
            env = 1;
        }
        int found;
        const char *s = cy_ref(e, &r->env, &found);
        if (!found) s = own[o] = cy_val_of(e, &r->env);
        r->keys[at * p->no + o] = key_of(s);
    }
}

/** @brief Keep order-key text that outlives the input row; frees @p own. */
static void keep_keys(CyProjRun *r, size_t at, char **own) {
    for (size_t o = 0; o < r->p->no; o++) {
        Key *k = &r->keys[at * r->p->no + o];
        int col = r->ord_col[o];
        const Bind *b = col >= 0 ? &r->rows[at][col] : NULL;
        if (b && (b->is_val || b->is_rel)) k->s = b->pred ? b->pred : "";
        else if (own[o] || r->q->writes || !b) {
            k->s = gv_arena_strdup(&r->q->mem, k->s);
            if (!k->s) { k->s = ""; r->q->oom = 1; }
        }
        gv_free(own[o]);
    }
}

/** @brief Store the candidate row at slot @p at. */
static int store(CyProjRun *r, size_t at) {
    Bind *b = (Bind *)gv_arena_alloc(&r->q->mem, (r->width ? r->width : 1) * sizeof(Bind), sizeof(void *));
    if (!b) { r->q->oom = 1; return -1; }
    memcpy(b, r->cand, r->width * sizeof(Bind));
    for (size_t c = 0; c < r->width; c++) if (keep_bind(r->q, &b[c]) != 0) return -1;
    r->rows[at] = b;
    r->seq[at] = r->arrived;
    return 0;
}

static int list_eq(void *ctx, size_t a, size_t b) { char **l = (char **)ctx; return strcmp(l[a], l[b]) == 0; }

/** @brief Add text @p s to the list of @p a: 1 when stored, 0 when it was there and @p distinct is set, or -1. */
static int acc_list(Acc *a, const char *s, int distinct) {
    if (cy_texts_add(&a->list, gv_dup_cstr(s)) != 0) return -1;
    if (!distinct) return 1;
    size_t last = a->list.n - 1, at = gv_intern(&a->texts, gv_hash_str_fold(GV_HASH_SEED, s), last, list_eq, a->list.v);
    if (at == last) return 1;
    gv_free(a->list.v[--a->list.n]);
    return at == SIZE_MAX ? -1 : 0;
}

/** @brief Whether distinct aggregate @p a meets the node or relationship @p b for the first time; -1 on OOM. */
static int acc_fresh_id(Acc *a, const Bind *b) {
    GV_IdBitmap **set = b->is_rel ? &a->rels : &a->nodes;
    if (!*set && !(*set = gv_id_bitmap_create())) return -1;
    if (gv_id_bitmap_contains(*set, b->id)) return 0;
    return gv_id_bitmap_add(*set, b->id) == 0 ? 1 : -1;
}

/** @brief Feed one row to aggregate @p a of item @p it; 0 or -1. */
static int acc_push(Acc *a, const Ret *it, const Row *row) {
    if (it->agg == AG_COUNTSTAR) { a->n++; return 0; }
    const Bind *b = it->opd.k == OPD_VAR ? cy_row_find(row, it->opd.var) : NULL;
    int by_id = b && !b->is_val;
    if (by_id && it->distinct) {
        int fresh = acc_fresh_id(a, b);
        if (fresh <= 0) return fresh;
    }
    if (by_id && it->agg == AG_COUNT) { a->n++; return 0; }
    CyVal v = cy_eval_val(&it->opd, row);
    if (v.t == CT_NULL) return 0;
    double d;
    int rc = 0, num = cy_val_num(&v, &d);
    if (it->agg == AG_COLLECT || (it->distinct && !by_id)) {
        char *s = v.t == CT_STR ? NULL : cy_val_render(&v);
        rc = v.t == CT_STR || s ? acc_list(a, s ? s : v.s, it->distinct && !by_id) : -1;
        gv_free(s);
        if (rc <= 0) { cy_val_free(&v); return rc; }
        rc = 0;
    }
    a->n++;
    if (it->agg == AG_MIN || it->agg == AG_MAX) {
        if (v.t == CT_BOOL) v = (CyVal){.t = CT_STR, .s = v.i ? "true" : "false"};
        int c = a->best.t == CT_NULL ? 0 : cy_val_cmp(&v, &a->best);
        if (a->best.t == CT_NULL || (it->agg == AG_MIN ? c < 0 : c > 0)) {
            cy_val_free(&a->best);
            a->best = v;
            v = (CyVal){0};
            if (a->best.t == CT_STR && !a->best.own) {
                a->best.s = a->best.own = gv_dup_cstr(a->best.s);
                if (!a->best.own) { a->best = (CyVal){0}; rc = -1; }
            }
        }
    } else if (it->agg != AG_COUNT && it->agg != AG_COLLECT) {
        if (!num) a->n--;
        else if (it->agg == AG_SUM || it->agg == AG_AVG) {
            CyNum n = {0};
            a->sum += d;
            a->inexact |= !cy_val_exact(&v, &n) || !n.exact || __builtin_add_overflow(a->isum, n.i, &a->isum);
        }
        else {
            rc = cy_reserve(&a->v, sizeof(double), a->nv, &a->cv);
            if (rc == 0) a->v[a->nv++] = d;
        }
    }
    cy_val_free(&v);
    return rc;
}

static int by_value(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/** @brief Percentile @p p of sorted values: interpolated, or with @p disc the nearest rank. */
static double percentile(const double *v, size_t n, double p, int disc) {
    p = p < 0 ? 0 : p > 1 ? 1 : p;
    if (disc) {
        size_t i = (size_t)ceil(p * (double)n);
        return v[i > 0 ? (i > n ? n : i) - 1 : 0];
    }
    double rank = p * (double)(n - 1);
    size_t lo = (size_t)floor(rank), hi = (size_t)ceil(rank);
    return v[lo] + (rank - (double)lo) * (v[hi] - v[lo]);
}

/** @brief Final text of an aggregate, or NULL for null. */
static char *acc_text(Acc *a, const Ret *it) {
    switch (it->agg) {
        case AG_COUNT: case AG_COUNTSTAR: return cy_val_render(&(CyVal){.t = CT_INT, .i = (long long)a->n});
        case AG_COLLECT: return cy_list_encode(a->list.v, a->list.n);
        case AG_SUM: {
            CyVal v = a->inexact ? (CyVal){.t = CT_FLOAT, .f = a->sum} : (CyVal){.t = CT_INT, .i = a->isum};
            return cy_val_render(&v);
        }
        case AG_AVG: return a->n ? cy_fmt_num(a->sum / (double)a->n) : NULL;
        case AG_MIN: case AG_MAX: return a->best.t == CT_NULL ? NULL : cy_val_render(&a->best);
        default: break;
    }
    if (a->nv == 0) return NULL;
    if (cy_agg_has_pct(it->agg)) {
        qsort(a->v, a->nv, sizeof(double), by_value);
        return cy_fmt_num(percentile(a->v, a->nv, it->aggarg, it->agg == AG_PCTDISC));
    }
    double mean = 0, ss = 0;
    for (size_t i = 0; i < a->nv; i++) mean += a->v[i] / (double)a->nv;
    for (size_t i = 0; i < a->nv; i++) ss += (a->v[i] - mean) * (a->v[i] - mean);
    size_t n = it->agg == AG_STDEV ? a->nv - 1 : a->nv;
    return cy_fmt_num(n ? sqrt(ss / (double)n) : 0);
}

/** @brief Aggregates of a new group @p g, all empty; 0 or -1. */
static int group_open(CyProjRun *r, size_t g) {
    if ((g + 1) * r->nagg <= r->cacc) return 0;
    size_t cap = r->cacc ? r->cacc * 2 : 16 * r->nagg;
    Acc *t = (Acc *)gv_realloc(r->acc, cap * sizeof(Acc));
    if (!t) { r->q->oom = 1; return -1; }
    memset(t + r->cacc, 0, (cap - r->cacc) * sizeof(Acc));
    r->acc = t;
    r->cacc = cap;
    return 0;
}

/** @brief Move the kept row at heap position @p i down to restore the worst-first order. */
static void heap_down(CyProjRun *r, size_t i) {
    gv_idx_sift(r->heap, r->topk, i, arrival_cmp, r);
}

/** @brief Offer the candidate to the k first rows in order. */
static int push_topk(CyProjRun *r, const Row *in) {
    char *own[CY_MAXORD];
    size_t at = r->nout;
    if (out_reserve(r) != 0) return 1;
    order_keys(r, at, r->cand, in, own);
    r->seq[at] = r->arrived;
    if (r->nout == r->topk) {
        if (arrival_cmp(r, at, r->heap[0]) >= 0) {
            for (size_t o = 0; o < r->p->no; o++) gv_free(own[o]);
            return 0;
        }
        size_t worst = r->heap[0], no = r->p->no;
        memcpy(&r->keys[worst * no], &r->keys[at * no], no * sizeof(Key));
        at = worst;
    }
    int rc = store(r, at);
    if (rc == 0) keep_keys(r, at, own);
    else for (size_t o = 0; o < r->p->no; o++) gv_free(own[o]);
    if (rc != 0) return 1;
    if (at == r->nout) {
        size_t *h = (size_t *)gv_realloc(r->heap, (r->nout + 1) * sizeof(size_t));
        if (!h) { r->q->oom = 1; return 1; }
        r->heap = h;
        h[r->nout++] = at;
        if (r->nout == r->topk)
            for (size_t i = r->topk / 2; i-- > 0;) heap_down(r, i);
    } else heap_down(r, 0);
    return 0;
}

int cy_proj_push(void *run, const Row *row) {
    CyProjRun *r = (CyProjRun *)run;
    const CyProj *p = r->p;
    char *own[CY_MAXRET + CY_MAXORD];
    size_t enough = r->limit < SIZE_MAX / 4 ? r->skip + r->limit : SIZE_MAX;
    int stop = 0;
    if (!r->agg && enough == 0) return 1;
    for (size_t c = 0; c < r->width; c++) {
        own[c] = NULL;
        if (p->item[c].agg == AG_NONE) r->cand[c] = eval_bind(&p->item[c].opd, row, &own[c]);
        else r->cand[c] = (Bind){.is_val = 1};
        r->cand[c].var = r->name[c];
    }
    if (r->topk) {
        stop = push_topk(r, row);
    } else {
        size_t at = r->nout;
        stop = out_reserve(r) != 0;
        if (!stop && (r->agg || p->distinct)) at = gv_intern(&r->seen, binds_hash(r, r->cand), at, seen_eq, r);
        if (at == SIZE_MAX) { r->q->oom = 1; stop = 1; }
        if (!stop && at == r->nout) {
            stop = store(r, at) != 0 || (r->agg && group_open(r, at) != 0);
            if (!stop && !r->agg && p->no) {
                char *kown[CY_MAXORD];
                order_keys(r, at, r->cand, row, kown);
                keep_keys(r, at, kown);
            }
            if (!stop) r->nout++;
        }
        for (size_t c = 0, i = 0; !stop && r->agg && c < r->width; c++)
            if (p->item[c].agg != AG_NONE && acc_push(&r->acc[at * r->nagg + i++], &p->item[c], row) != 0) { r->q->oom = 1; stop = 1; }
        if (!r->agg && p->no == 0 && r->nout >= enough) stop = 1;
    }
    r->arrived++;
    for (size_t c = 0; c < r->width; c++) gv_free(own[c]);
    return stop;
}

/** @brief Add the single group of a query with no grouping keys when no row opened it. */
static int only_group(CyProjRun *r) {
    if (r->nout > 0 || r->nagg < r->width) return 0;
    for (size_t c = 0; c < r->width; c++) r->cand[c] = (Bind){.var = r->name[c], .is_val = 1};
    if (out_reserve(r) != 0 || store(r, 0) != 0 || group_open(r, 0) != 0) return -1;
    r->nout = 1;
    return 0;
}

void cy_proj_count(CyProjRun *r, size_t n) {
    if (only_group(r) != 0) return;
    for (size_t i = 0; i < r->nagg; i++) r->acc[i].n += n;
}

/** @brief Turn aggregates into values and compute the order keys of every group. */
static int close_groups(CyProjRun *r) {
    if (only_group(r) != 0) return -1;
    for (size_t g = 0; g < r->nout; g++) {
        for (size_t c = 0, i = 0; c < r->width; c++) {
            if (r->p->item[c].agg == AG_NONE) continue;
            char *s = acc_text(&r->acc[g * r->nagg + i++], &r->p->item[c]);
            r->rows[g][c].pred = s;
            r->rows[g][c].tmp = 1;
            int rc = keep_bind(r->q, &r->rows[g][c]);
            gv_free(s);
            if (rc != 0) return -1;
        }
        if (r->p->no) {
            char *own[CY_MAXORD];
            order_keys(r, g, r->rows[g], NULL, own);
            keep_keys(r, g, own);
        }
    }
    return 0;
}

int cy_proj_end(CyProjRun *r, RowSet *rows, GV_CypherResult *res) {
    const CyProj *p = r->p;
    CyQuery *q = r->q;
    if (cy_failed() || (r->agg && close_groups(r) != 0) || cy_failed()) return -1;
    size_t n = r->nout;
    size_t *order = (size_t *)gv_alloc((n ? n : 1) * sizeof(size_t));
    if (!order) { q->oom = 1; return -1; }
    for (size_t i = 0; i < n; i++) order[i] = i;
    size_t end = r->limit < n && r->skip < n - r->limit ? r->skip + r->limit : n;
    if (p->no > 0) {
        int rc = r->topk ? gv_idx_sort(order, n, arrival_cmp, r) : gv_idx_topk(order, n, end, keys_cmp, r);
        if (rc != 0) { gv_free(order); q->oom = 1; return -1; }
    }
    size_t first = r->skip < end ? r->skip : end;
    if (rows) {
        cy_rs_free(rows);
        for (size_t i = first; i < end && !cy_failed(); i++) {
            Row row = {r->rows[order[i]], p->ni, p->ni};
            if (p->where && !cy_eval_expr(p->where, &row)) continue;
            if (cy_rs_push(rows, &row) != 0) break;
        }
        gv_free(order);
        return cy_failed() ? -1 : 0;
    }
    res->column_names = (char **)gv_calloc(p->ni ? p->ni : 1, sizeof(char *));
    res->column_values = (char **)gv_calloc((end - first) * p->ni + 1, sizeof(char *));
    int ok = res->column_names && res->column_values;
    if (ok) { res->column_count = p->ni; res->row_count = end - first; }
    for (size_t c = 0; ok && c < p->ni; c++) ok = (res->column_names[c] = col_name(&p->item[c])) != NULL;
    for (size_t i = first; ok && i < end; i++)
        for (size_t c = 0; ok && c < p->ni; c++) {
            Bind b = r->rows[order[i]][c];
            b.var = "x";
            Opd var = {.k = OPD_VAR, .var = (char *)(uintptr_t)b.var};
            Row row = {&b, 1, 1};
            char *s = cy_val_of(&var, &row);
            ok = s != NULL;
            res->column_values[(i - first) * p->ni + c] = ok ? cy_finalize(s) : NULL;
            ok = ok && res->column_values[(i - first) * p->ni + c];
        }
    gv_free(order);
    if (!ok) q->oom = 1;
    return ok ? 0 : -1;
}
