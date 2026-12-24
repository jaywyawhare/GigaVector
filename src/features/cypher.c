/**
 * @file cypher.c
 * @brief A broad openCypher subset executed over the knowledge-graph triple store.
 *
 * Pipeline: tokenize -> parse clauses (MATCH/OPTIONAL MATCH, WHERE, CREATE,
 * MERGE, SET, DELETE, RETURN) -> match patterns into binding rows via
 * backtracking DFS -> evaluate WHERE -> project (aggregate/distinct/order/limit)
 * or apply updates.
 *
 * A query runs under one knowledge-graph lock (read for read-only queries,
 * write when it mutates), so every KG access goes through the *_locked API and
 * interior pointers stay valid for the whole query.
 */
#include "features/cypher.h"
#include "features/cypher_vector.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/compat.h"

#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <time.h>
#include "features/cypher_internal.h"
#include "features/knowledge_graph_internal.h"
#include "core/numfmt.h"
#include <stdint.h>

#define CY_MAXPAT 16
#define CY_MAXSCOPE 64
#define CY_CHAIN_FEW 4 /**< operators of a chain held without an allocation */

struct GV_CypherEngine {
    GV_KnowledgeGraph *kg; char err[CY_ERR];
    char **pname; char **pval; size_t nparam;
    char **idx_label; char **idx_prop; size_t nidx;
};
static _Thread_local CyQuery *g_query = NULL;

CyQuery *cy_query(void) { return g_query; }

/** @brief Whether the running query has an error or an allocation has failed since it began; nothing may be written then. */
int cy_failed(void) {
    CyQuery *q = g_query;
    if (gv_alloc_failures() != q->fails) q->oom = 1;
    return q->oom || q->err[0] != 0;
}

/** @brief Stop the running query with the error @p what, unless it has one already; gives -1. */
int cy_fail(const char *what) {
    if (!g_query->err[0]) snprintf(g_query->err, CY_ERR, "%s", what);
    return -1;
}

const char *cy_intern(const char *var) {
    CyQuery *q = g_query;
    if (!var) return NULL;
    for (size_t i = 0; i < q->nnames; i++)
        if (strcmp(q->names[i], var) == 0) return q->names[i];
    if (cy_reserve(&q->names, sizeof(char *), q->nnames, &q->cnames) != 0) return NULL;
    char *d = gv_arena_strdup(&q->mem, var);
    if (!d) { q->oom = 1; return NULL; }
    q->names[q->nnames++] = d;
    return d;
}

int cy_texts_add(CyTexts *t, char *text) {
    if (!text) g_query->oom = 1;
    else if (cy_reserve(&t->v, sizeof(char *), t->n, &t->cap) == 0) { t->v[t->n++] = text; return 0; }
    gv_free(text);
    return -1;
}

void cy_texts_free(CyTexts *t) {
    for (size_t i = 0; i < t->n; i++) gv_free(t->v[i]);
    gv_free(t->v);
    memset(t, 0, sizeof(*t));
}

const char *cy_param_lookup(const char *name) {
    if (!g_query || !name) return NULL;
    const GV_CypherEngine *e = g_query->eng;
    for (size_t i = 0; i < e->nparam; i++)
        if (strcmp(e->pname[i], name) == 0) return e->pval[i];
    return NULL;
}

/** @brief Binding of @p var in @p rw; the latest one wins, so inner scopes hide outer ones. */
Bind *cy_row_find(const Row *rw, const char *var) {
    if (!var) return NULL;
    for (size_t i = rw->n; i-- > 0;)
        if (rw->b[i].var == var || (rw->b[i].var && strcmp(rw->b[i].var, var) == 0)) return &rw->b[i];
    return NULL;
}

/** @brief Append @p b, whose name is interned, to the scratch row @p rw; 0 or -1. */
int cy_row_push(Row *rw, Bind b) {
    if (cy_reserve(&rw->b, sizeof(Bind), rw->n, &rw->cap) != 0) return -1;
    rw->b[rw->n++] = b;
    return 0;
}

/** @brief Bind @p var to the borrowed text @p val (NULL is null) in a scratch row. */
int cy_row_bind_val(Row *rw, const char *var, const char *val) {
    Bind b = {.var = cy_intern(var), .pred = val, .is_val = 1, .tmp = val != NULL};
    return b.var ? cy_row_push(rw, b) : -1;
}

/** @brief Scratch copy of @p s; free it with cy_row_free. */
Row cy_row_copy(const Row *s) {
    Row d = {0};
    for (size_t i = 0; i < s->n; i++) if (cy_row_push(&d, s->b[i]) != 0) break;
    return d;
}

void cy_row_free(Row *rw) {
    gv_free(rw->b);
    memset(rw, 0, sizeof(*rw));
}

/** @brief Keep a copy of @p row in the query arena; 0 or -1. */
int cy_rs_push(RowSet *rs, const Row *row) {
    CyQuery *q = g_query;
    if (cy_reserve(&rs->r, sizeof(Row), rs->n, &rs->cap) != 0) return -1;
    Bind *b = (Bind *)gv_arena_alloc(&q->mem, (row->n ? row->n : 1) * sizeof(Bind), sizeof(void *));
    if (!b) { q->oom = 1; return -1; }
    for (size_t i = 0; i < row->n; i++) {
        b[i] = row->b[i];
        if (!b[i].tmp) continue;
        b[i].tmp = 0;
        if (b[i].pred && !(b[i].pred = gv_arena_strdup(&q->mem, b[i].pred))) { q->oom = 1; return -1; }
    }
    rs->r[rs->n++] = (Row){b, row->n, row->n};
    return 0;
}

/** @brief Match callback that stores the row. */
static int collect_row(void *rowset, const Row *row) { return cy_rs_push((RowSet *)rowset, row) != 0; }

void cy_rs_free(RowSet *rs) {
    gv_free(rs->r);
    memset(rs, 0, sizeof(*rs));
}

/** @brief Shortest text that reads back as @p v; whole numbers have no fraction. */
char *cy_fmt_num(double v) {
    char b[48];
    if (v >= -9007199254740992.0 && v <= 9007199254740992.0 && v == (double)(long long)v) snprintf(b, sizeof(b), "%lld", (long long)v);
    else gv_fmt_double_short(b, sizeof(b), v);
    return gv_dup_cstr(b);
}
static CyVal cv_null(void)      { return (CyVal){.t = CT_NULL}; }
static CyVal cv_int(long long x){ CyVal v = cv_null(); v.t = CT_INT;   v.i = x; v.f = (double)x; return v; }
static CyVal cv_float(double x) { CyVal v = cv_null(); v.t = CT_FLOAT; v.f = x; return v; }
static CyVal cv_bool(int x)     { CyVal v = cv_null(); v.t = CT_BOOL;  v.i = x ? 1 : 0; return v; }
static CyVal cv_str(char *own)  { return (CyVal){.t = CT_STR, .s = own ? own : "", .own = own}; }
static CyVal cv_ref(const char *s) { return (CyVal){.t = CT_STR, .s = s}; }
void cy_val_free(CyVal *v)      { gv_free(v->own); v->own = NULL; v->s = NULL; }

/** @brief Numeric view: 1 if @p v is a number, a boolean or numeric text. */
int cy_val_num(const CyVal *v, double *d) {
    CyNum n;
    if (!cy_val_exact(v, &n)) return 0;
    *d = n.d;
    return 1;
}

/** @brief A number with its integer when it is whole and in range. */
static CyNum num_of(double d) {
    CyNum n = {.d = d, .exact = d >= -9223372036854775808.0 && d < 9223372036854775808.0 && d == floor(d)};
    if (n.exact) n.i = (long long)d;
    return n;
}

/** @brief Numeric view of @p v that keeps every digit of an integer: 1, or 0 when it is no number. */
int cy_val_exact(const CyVal *v, CyNum *n) {
    switch (v->t) {
        case CT_INT: case CT_BOOL: *n = (CyNum){(double)v->i, v->i, 1}; return 1;
        case CT_FLOAT: *n = num_of(v->f); return !isnan(v->f);
        case CT_STR:   return cy_num_of(v->s, n);
        default:       return 0;
    }
}

/** @brief Order of two numbers; integers too large for a double are compared digit for digit. */
int cy_num_cmp(const CyNum *a, const CyNum *b) {
    if (a->d != b->d) return a->d < b->d ? -1 : 1;
    if (a->exact && b->exact) return (a->i > b->i) - (a->i < b->i);
    return b->exact - a->exact;
}

char *cy_val_render(const CyVal *v) {
    switch (v->t) {
        case CT_NULL:  return gv_dup_cstr("");
        case CT_INT:   { char b[32]; snprintf(b, sizeof(b), "%lld", v->i); return gv_dup_cstr(b); }
        case CT_FLOAT: return cy_fmt_num(v->f);
        case CT_BOOL:  return gv_dup_cstr(v->i ? "true" : "false");
        case CT_STR:   return gv_dup_cstr(v->s ? v->s : "");
    }
    return gv_dup_cstr("");
}
/** @brief Total order of two values: numbers and numeric text by value, other text by bytes and before every number. */
int cy_val_cmp(const CyVal *a, const CyVal *b) {
    CyNum x, y;
    int nx = cy_val_exact(a, &x), ny = cy_val_exact(b, &y);
    if (nx && ny) return cy_num_cmp(&x, &y);
    char *as = a->t == CT_STR ? NULL : cy_val_render(a), *bs = b->t == CT_STR ? NULL : cy_val_render(b);
    const char *s = a->t == CT_STR ? a->s : as, *t = b->t == CT_STR ? b->s : bs;
    int r = strcmp(s ? s : "", t ? t : "");
    gv_free(as);
    gv_free(bs);
    return r == 0 ? 0 : nx != ny ? nx - ny : r < 0 ? -1 : 1;
}

static int cy_is_list(const char *s) { return s && s[0] == CY_LTAG; }
char *cy_list_encode(char *const *elems, size_t n) {
    /* cppcheck-suppress uninitvar */
    size_t len = 1;
    for (size_t i = 0; i < n; i++) len += (elems[i] ? strlen(elems[i]) : 0) + 1;
    char *r = (char *)gv_alloc(len + 1);
    if (!r) return NULL;
    r[0] = CY_LTAG; size_t p = 1;
    for (size_t i = 0; i < n; i++) { if (i) r[p++] = CY_LSEP; if (!elems[i]) continue; size_t l = strlen(elems[i]); memcpy(r + p, elems[i], l); p += l; }
    r[p] = 0; return r;
}
/** @brief @p v as a count of at most @p max. */
static size_t cut_count(double v, size_t max) { return !(v > 0) ? 0 : v >= (double)max ? max : (size_t)v; }

/** @brief Elements of the list text @p s; none when it is no list or memory runs out. */
static CyTexts list_split(const char *s) {
    CyTexts e = {0};
    if (!cy_is_list(s) || s[1] == 0) return e;
    for (const char *p = s + 1;;) {
        const char *q = strchr(p, CY_LSEP);
        if (cy_texts_add(&e, cy_dupn(p, q ? (size_t)(q - p) : strlen(p))) != 0) { cy_texts_free(&e); return e; }
        if (!q) return e;
        p = q + 1;
    }
}

/** @brief Number of elements of the list text @p s. */
static size_t list_len(const char *s) {
    if (!cy_is_list(s) || s[1] == 0) return 0;
    size_t n = 1;
    while ((s = strchr(s, CY_LSEP))) { n++; s++; }
    return n;
}
static int cy_is_map(const char *s) { return s && s[0] == CY_MTAG; }
static char *cy_map_get(const char *s, const char *key) {
    if (!cy_is_map(s) || !key) return gv_dup_cstr("");
    const char *p = s + 1;
    while (*p) {
        const char *kv = strchr(p, CY_MKV); if (!kv) break;
        size_t kl = (size_t)(kv - p);
        const char *pe = strchr(kv + 1, CY_MPAIR);
        size_t vl = pe ? (size_t)(pe - (kv + 1)) : strlen(kv + 1);
        if (strlen(key) == kl && strncmp(p, key, kl) == 0) return cy_dupn(kv + 1, vl);
        if (!pe) break;
        p = pe + 1;
    }
    return gv_dup_cstr("");
}
#define CY_PTAG '\x03'
#define CY_PSEP '\x1e'
static int cy_is_path(const char *s) { return s && s[0] == CY_PTAG; }
char *cy_path_encode(char *const *nodes, size_t nn, char *const *rels, size_t nr) {
    char *nl = cy_list_encode(nodes, nn), *rl = cy_list_encode(rels, nr);
    if (!nl || !rl) { gv_free(nl); gv_free(rl); return NULL; }
    size_t a = strlen(nl), b = strlen(rl);
    char *r = (char *)gv_alloc(1 + a + 1 + b + 1);
    if (!r) { gv_free(nl); gv_free(rl); return NULL; }
    r[0] = CY_PTAG; memcpy(r + 1, nl, a); r[1 + a] = CY_PSEP; memcpy(r + 2 + a, rl, b); r[2 + a + b] = 0;
    gv_free(nl); gv_free(rl); return r;
}
static char *cy_path_part(const char *s, int want_rels) {
    if (!cy_is_path(s)) return gv_dup_cstr("");
    const char *sep = strchr(s + 1, CY_PSEP);
    if (!sep) return gv_dup_cstr("");
    if (!want_rels) return cy_dupn(s + 1, (size_t)(sep - (s + 1)));
    return gv_dup_cstr(sep + 1);
}
char *cy_finalize(char *v) {
    if (cy_is_path(v)) { char *nl = cy_path_part(v, 0); char *r = cy_finalize(nl); gv_free(v); return r; }
    if (cy_is_map(v)) {
        size_t len = 2; const char *p = v + 1;
        for (const char *c = p; *c; c++) len += 3;
        char *r = (char *)gv_alloc(len + 1);
        if (!r) return v;
        size_t w = 0; r[w++] = '{';
        int first = 1;
        while (*p) {
            const char *kv = strchr(p, CY_MKV); if (!kv) break;
            const char *pe = strchr(kv + 1, CY_MPAIR);
            size_t kl = (size_t)(kv - p), vl = pe ? (size_t)(pe - (kv + 1)) : strlen(kv + 1);
            if (!first) { r[w++] = ','; r[w++] = ' '; } first = 0;
            memcpy(r + w, p, kl); w += kl; r[w++] = ':'; r[w++] = ' ';
            memcpy(r + w, kv + 1, vl); w += vl;
            if (!pe) break;
            p = pe + 1;
        }
        r[w++] = '}'; r[w] = 0; gv_free(v); return r;
    }
    if (!cy_is_list(v)) return v;
    char *r = (char *)gv_alloc(strlen(v) + list_len(v) + 3);
    if (!r) return v;
    size_t w = 0;
    r[w++] = '[';
    for (const char *p = v + 1; *p; p++) {
        if (*p != CY_LSEP) { r[w++] = *p; continue; }
        r[w++] = ',';
        r[w++] = ' ';
    }
    r[w++] = ']';
    r[w] = 0;
    gv_free(v);
    return r;
}
/** Values collected by a pattern comprehension. */
typedef struct { const Opd *proj; CyTexts out; } PatternList;

/** @brief Append the projected value of one match. */
static int pattern_list_add(void *ctx, const Row *row) {
    PatternList *l = (PatternList *)ctx;
    return cy_texts_add(&l->out, cy_val_of(l->proj, row)) != 0;
}

int cy_match_found(void *ctx, const Row *row) {
    (void)row;
    *(int *)ctx = 1;
    return 1;
}

/**
 * @brief Text of a literal, parameter, variable or property without copying it ("" for null).
 * It stays valid while the row, the query and the graph do; @p found is 0 when the value has to be computed.
 */
const char *cy_ref(const Opd *o, const Row *row, int *found) {
    const GV_KnowledgeGraph *kg = g_query->kg;
    const char *s = NULL;
    *found = 1;
    switch (o->k) {
        case OPD_LIT: return o->littype == 4 || !o->lit ? "" : o->littype != 3 ? o->lit : o->lit[0] == '1' ? "true" : "false";
        case OPD_PARAM: s = cy_param_lookup(o->var); return s ? s : "";
        case OPD_VAR: case OPD_PROP: case OPD_TYPE: break;
        default: *found = 0; return NULL;
    }
    const Bind *b = cy_row_find(row, o->var);
    if (!b) return "";
    if (b->is_val) {
        if (o->k == OPD_PROP && cy_is_map(b->pred)) { *found = 0; return NULL; }
        s = o->k == OPD_PROP ? NULL : b->pred;
    } else if (o->k == OPD_TYPE) {
        s = b->pred;
    } else if (b->is_rel) {
        s = o->k == OPD_VAR || strcmp(o->prop, "type") == 0 ? b->pred : kg_get_relation_prop_locked(kg, b->id, o->prop);
    } else if (o->k == OPD_PROP && strcmp(o->prop, "name") != 0) {
        s = kg_get_entity_prop_locked(kg, b->id, o->prop);
    } else {
        const GV_KGEntity *e = kg_get_entity_locked(kg, b->id);
        s = e ? e->name : NULL;
    }
    return s ? s : "";
}

static int eval3(const Expr *e, const Row *row);
static CyVal int_op(const CyVal *a, const CyVal *b, char op);
static int typed_fn(const char *fn);
static int list_pred_fn(const Opd *o);

/** @brief Argument @p i of @p o as a number, or @p otherwise when it is missing or no number. */
static double num_arg(const Opd *o, size_t i, const Row *row, double otherwise) {
    if (o->nargs <= i) return otherwise;
    char *s = cy_val_of(o->args[i], row);
    cy_is_num(s, &otherwise);
    gv_free(s);
    return otherwise;
}

/** @brief Apply the one-argument numeric function @p fn to @p d; 0 when there is none of that name. */
static int math_fn(const char *fn, double d, double *out) {
    const double pi = 3.141592653589793238;
    double t;
    if      (strcasecmp(fn, "ceil") == 0)     *out = ceil(d);
    else if (strcasecmp(fn, "floor") == 0)    *out = floor(d);
    else if (strcasecmp(fn, "round") == 0)    *out = floor(d + 0.5);
    else if (strcasecmp(fn, "sqrt") == 0)     *out = d > 0 ? sqrt(d) : 0;
    else if (strcasecmp(fn, "sign") == 0)     *out = d > 0 ? 1 : d < 0 ? -1 : 0;
    else if (strcasecmp(fn, "exp") == 0)      *out = exp(d);
    else if (strcasecmp(fn, "log") == 0)      *out = d > 0 ? log(d) : 0;
    else if (strcasecmp(fn, "log10") == 0)    *out = d > 0 ? log10(d) : 0;
    else if (strcasecmp(fn, "sin") == 0)      *out = sin(d);
    else if (strcasecmp(fn, "cos") == 0)      *out = cos(d);
    else if (strcasecmp(fn, "tan") == 0)      *out = tan(d);
    else if (strcasecmp(fn, "asin") == 0)     *out = d >= -1 && d <= 1 ? asin(d) : 0;
    else if (strcasecmp(fn, "acos") == 0)     *out = d >= -1 && d <= 1 ? acos(d) : 0;
    else if (strcasecmp(fn, "atan") == 0)     *out = atan(d);
    else if (strcasecmp(fn, "cot") == 0)      { t = tan(d); *out = t != 0 ? 1.0 / t : 0; }
    else if (strcasecmp(fn, "degrees") == 0)  *out = d * (180.0 / pi);
    else if (strcasecmp(fn, "radians") == 0)  *out = d * (pi / 180.0);
    else if (strcasecmp(fn, "haversin") == 0) { t = sin(d / 2.0); *out = t * t; }
    else return 0;
    return 1;
}

/** @brief Metric in the name of the distance function @p fn, "" when an argument gives it, or NULL for another function. */
static const char *vector_fn_metric(const char *fn) {
    static const char *const names[] = {"", "_l2", "_cosine", "_dot", "_hamming"};
    if (strncasecmp(fn, "vector_distance", 15) != 0) return NULL;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        if (strcasecmp(fn + 15, names[i]) == 0) return i ? names[i] + 1 : "";
    return NULL;
}

/** @brief The current time in UTC as @p fmt, or a copy of @p given when it is not empty. */
static char *time_text(const char *given, const char *fmt) {
    if (given[0]) return gv_dup_cstr(given);
    char b[32];
    time_t now = time(NULL);
    struct tm tmv;
    gv_gmtime_utc(&now, &tmv);
    strftime(b, sizeof(b), fmt, &tmv);
    return gv_dup_cstr(b);
}

/** @brief The operators of the chain of kind @p o->k that ends in @p o, last first; from @p few when they fit, else to be freed. */
static const Opd **chain_ops(const Opd *o, const Opd *few[CY_CHAIN_FEW], size_t *n) {
    const OpdK k = o->k;
    size_t len = 0;
    for (const Opd *p = o; p->k == k; p = p->l) len++;
    const Opd **ops = len <= CY_CHAIN_FEW ? few : (const Opd **)gv_alloc(len * sizeof(*ops));
    for (*n = 0; ops && *n < len; o = o->l) ops[(*n)++] = o;
    return ops;
}

/** @brief Element @p iv of the list or map @p lv, taking both; owned, "" when there is none. */
static char *element_text(char *lv, char *iv) {
    if (cy_is_map(lv)) { char *r = cy_map_get(lv, iv); gv_free(lv); gv_free(iv); return r; }
    double di = 0; cy_is_num(iv, &di); gv_free(iv);
    CyTexts e = list_split(lv);
    if (di < 0) di += (double)e.n;
    size_t idx = di > -1 ? cut_count(di, e.n) : e.n;
    char *r = gv_dup_cstr(idx < e.n ? e.v[idx] : "");
    cy_texts_free(&e); gv_free(lv); return r;
}

/** @brief Text of @p o on @p row, owned; "" for null and NULL only when memory runs out. */
char *cy_val_of(const Opd *o, const Row *row) {
    const GV_KnowledgeGraph *kg = g_query->kg;
    int found;
    const char *ref = cy_ref(o, row, &found);
    if (found) return gv_dup_cstr(ref);
    switch (o->k) {
        case OPD_NEG: case OPD_BIN: case OPD_PRED: { CyVal v = cy_eval_val(o, row); char *s = cy_val_render(&v); cy_val_free(&v); return s; }
        case OPD_CASE: {
            for (size_t i = 0; i < o->ncase; i++)
                if (cy_eval_expr(o->cw[i], row)) return cy_val_of(o->ct[i], row);
            return o->celse ? cy_val_of(o->celse, row) : gv_dup_cstr("");
        }
        case OPD_LIST: {
            char **els = (char **)gv_alloc((o->nargs ? o->nargs : 1) * sizeof(char *));
            if (!els) return NULL;
            for (size_t i = 0; i < o->nargs; i++) els[i] = cy_val_of(o->args[i], row);
            char *r = cy_list_encode(els, o->nargs);
            for (size_t i = 0; i < o->nargs; i++) gv_free(els[i]);
            gv_free(els); return r;
        }
        case OPD_INDEX: {
            const Opd *few[CY_CHAIN_FEW], **ops;
            size_t n;
            if (!(ops = chain_ops(o, few, &n))) return NULL;
            char *v = cy_val_of(ops[n - 1]->l, row);
            while (n-- > 0) v = element_text(v, cy_val_of(ops[n]->r, row));
            if (ops != few) gv_free(ops);
            return v;
        }
        case OPD_MAP: {
            size_t len = 1;
            char **vals = (char **)gv_alloc((o->nargs ? o->nargs : 1) * sizeof(char *));
            if (!vals) return NULL;
            int whole = 1;
            for (size_t i = 0; i < o->nargs; i++) {
                vals[i] = cy_val_of(o->args[i], row);
                whole &= vals[i] != NULL;
                len += strlen(o->mk[i]) + (vals[i] ? strlen(vals[i]) : 0) + 2;
            }
            char *r = whole ? (char *)gv_alloc(len + 1) : NULL;
            size_t p = 0;
            if (r) r[p++] = CY_MTAG;
            for (size_t i = 0; r && i < o->nmk; i++) {
                if (i) r[p++] = CY_MPAIR;
                size_t kl = strlen(o->mk[i]); memcpy(r + p, o->mk[i], kl); p += kl;
                r[p++] = CY_MKV;
                size_t vl = strlen(vals[i]); memcpy(r + p, vals[i], vl); p += vl;
            }
            if (r) r[p] = 0;
            for (size_t i = 0; i < o->nargs; i++) gv_free(vals[i]);
            gv_free(vals); return r;
        }
        case OPD_PATCOMP: {
            PatternList l = {.proj = o->pcproj};
            CyMatch m = {.pats = o->pcpat, .npat = 1, .where = o->pcwhere, .fn = pattern_list_add, .ctx = &l};
            (void)cy_match(&m, row, 1);
            char *r = cy_list_encode(l.out.v, l.out.n);
            cy_texts_free(&l.out);
            return r;
        }
        case OPD_LISTCOMP: {
            char *lv = cy_val_of(o->lclist, row);
            CyTexts e = list_split(lv), out = {0};
            gv_free(lv);
            for (size_t i = 0; i < e.n; i++) {
                Row tmp = cy_row_copy(row); (void)cy_row_bind_val(&tmp, o->lcvar, e.v[i]);
                int keep = o->lcwhere ? cy_eval_expr(o->lcwhere, &tmp) : 1;
                if (keep) (void)cy_texts_add(&out, cy_val_of(o->lcproj ? o->lcproj : o->lclist, &tmp));
                cy_row_free(&tmp);
            }
            char *r = cy_list_encode(out.v, out.n);
            cy_texts_free(&e);
            cy_texts_free(&out);
            return r;
        }
        case OPD_FUNC: {
            const char *fn = o->fname, *metric;
            const Bind *arg = o->nargs ? cy_row_find(row, o->args[0]->var) : NULL;
            double x;
            char *a0 = o->nargs > 0 ? cy_val_of(o->args[0], row) : gv_dup_cstr("");
            char *res = NULL;
            if (!a0) return NULL;
            if (typed_fn(fn) || list_pred_fn(o)) {
                CyVal v = cy_eval_val(o, row);
                double d;
                res = v.t == CT_NULL && o->lclist == NULL && !cy_is_num(a0, &d) ? gv_dup_cstr("0") : cy_val_render(&v);
                cy_val_free(&v);
                gv_free(a0);
                return res;
            }
            if (o->lcproj && o->var && strcasecmp(fn, "reduce") == 0) {
                char *acc = cy_val_of(o->l, row);
                char *lv = cy_val_of(o->lclist, row);
                CyTexts e = list_split(lv);
                gv_free(lv);
                for (size_t i = 0; i < e.n; i++) {
                    Row tmp = cy_row_copy(row);
                    (void)cy_row_bind_val(&tmp, o->lcvar, e.v[i]);
                    (void)cy_row_bind_val(&tmp, o->var, acc);
                    char *na = cy_val_of(o->lcproj, &tmp);
                    gv_free(acc); acc = na;
                    cy_row_free(&tmp);
                }
                cy_texts_free(&e); gv_free(a0);
                return acc;
            }
            if (strcasecmp(fn, "toupper") == 0) { for (char *p = a0; *p; p++) *p = (char)toupper((unsigned char)*p); res = a0; a0 = NULL; }
            else if (strcasecmp(fn, "tolower") == 0) { for (char *p = a0; *p; p++) *p = (char)tolower((unsigned char)*p); res = a0; a0 = NULL; }
            else if (strcasecmp(fn, "trim") == 0) { char *s = a0; while (*s && isspace((unsigned char)*s)) s++; char *e = s + strlen(s); while (e > s && isspace((unsigned char)e[-1])) e--; res = cy_dupn(s, (size_t)(e - s)); }
            else if (strcasecmp(fn, "size") == 0 || strcasecmp(fn, "length") == 0) {
                if (cy_is_path(a0)) { char *nl = cy_path_part(a0, 0); size_t n = list_len(nl); gv_free(nl); res = cy_fmt_num(n ? (double)(n - 1) : 0); }
                else res = cy_fmt_num((double)(cy_is_list(a0) ? list_len(a0) : strlen(a0)));
            }
            else if (strcasecmp(fn, "keys") == 0) {
                if (cy_is_map(a0)) {
                    CyTexts keys = {0};
                    for (const char *p = a0 + 1; *p && keys.n < 256;) {
                        const char *kv = strchr(p, CY_MKV);
                        if (!kv || cy_texts_add(&keys, cy_dupn(p, (size_t)(kv - p))) != 0) break;
                        const char *pe = strchr(kv + 1, CY_MPAIR);
                        if (!pe) break;
                        p = pe + 1;
                    }
                    res = cy_list_encode(keys.v, keys.n);
                    cy_texts_free(&keys);
                } else res = gv_dup_cstr("");
            }
            else if (strcasecmp(fn, "nodes") == 0) res = cy_path_part(a0, 0);
            else if (strcasecmp(fn, "relationships") == 0 || strcasecmp(fn, "rels") == 0) res = cy_path_part(a0, 1);
            else if (strcasecmp(fn, "range") == 0) {
                double lo = 0, hi = num_arg(o, 1, row, -1), step = num_arg(o, 2, row, 1);
                cy_is_num(a0, &lo);
                if (step == 0) step = 1;
                CyTexts el = {0};
                for (size_t i = 0; i <= 100000; i++) {
                    double v = lo + (double)i * step;
                    if ((step > 0) ? v > hi : v < hi) break;
                    if (cy_texts_add(&el, cy_fmt_num(v)) != 0) break;
                }
                res = cy_list_encode(el.v, el.n);
                cy_texts_free(&el);
            }
            else if (strcasecmp(fn, "head") == 0 || strcasecmp(fn, "last") == 0) {
                CyTexts e = list_split(a0);
                res = gv_dup_cstr(!e.n ? "" : tolower((unsigned char)fn[0]) == 'h' ? e.v[0] : e.v[e.n - 1]);
                cy_texts_free(&e);
            }
            else if (strcasecmp(fn, "tostring") == 0) { res = a0; a0 = NULL; }
            else if (strcasecmp(fn, "abs") == 0) {
                CyNum n = {0};
                (void)cy_num_of(a0, &n);
                CyVal v = n.exact ? int_op(&(CyVal){.t = CT_INT, .i = 0}, &(CyVal){.t = CT_INT, .i = n.i}, n.i < 0 ? '-' : '+') : cv_float(fabs(n.d));
                res = cy_val_render(&v);
            }
            else if (math_fn(fn, cy_is_num(a0, &x) ? x : 0, &x)) res = cy_fmt_num(x);
            else if (strcasecmp(fn, "pow") == 0) res = cy_fmt_num(pow(cy_is_num(a0, &x) ? x : 0, num_arg(o, 1, row, 0)));
            else if (strcasecmp(fn, "atan2") == 0) res = cy_fmt_num(atan2(cy_is_num(a0, &x) ? x : 0, num_arg(o, 1, row, 0)));
            else if (strcasecmp(fn, "e") == 0) { res = cy_fmt_num(2.718281828459045235); }
            else if (strcasecmp(fn, "pi") == 0) { res = cy_fmt_num(3.141592653589793238); }
            else if (strcasecmp(fn, "rand") == 0) { res = cy_fmt_num((double)rand() / ((double)RAND_MAX + 1.0)); } /* NOLINT(cert-msc30-c,cert-msc50-cpp): non-cryptographic RNG for Cypher rand(). */
            else if (strcasecmp(fn, "toboolean") == 0) {
                res = gv_dup_cstr(strcasecmp(a0, "true") == 0 || strcmp(a0, "1") == 0 ? "true" : "false");
            }
            else if (strcasecmp(fn, "reverse") == 0) {
                size_t L = strlen(a0); res = a0; a0 = NULL;
                for (size_t i = 0; i < L / 2; i++) { char t = res[i]; res[i] = res[L - 1 - i]; res[L - 1 - i] = t; }
            }
            else if (strcasecmp(fn, "left") == 0) res = cy_dupn(a0, cut_count(num_arg(o, 1, row, 0), strlen(a0)));
            else if (strcasecmp(fn, "right") == 0) {
                size_t L = strlen(a0), k = cut_count(num_arg(o, 1, row, 0), L);
                res = cy_dupn(a0 + (L - k), k);
            }
            else if (strcasecmp(fn, "replace") == 0) {
                char *from = o->nargs > 1 ? cy_val_of(o->args[1], row) : NULL;
                char *to   = o->nargs > 2 ? cy_val_of(o->args[2], row) : NULL;
                if (!from || !*from) { res = gv_dup_cstr(a0); }
                else {
                    size_t fl = strlen(from), tl = to ? strlen(to) : 0;
                    size_t len = strlen(a0) + 1;
                    for (const char *p = a0; tl > fl && (p = strstr(p, from)); p += fl) len += tl - fl;
                    char *w = res = (char *)gv_alloc(len);
                    for (const char *p = a0; w && *p; ) {
                        if (strncmp(p, from, fl) != 0) { *w++ = *p++; continue; }
                        if (to) memcpy(w, to, tl);
                        w += tl;
                        p += fl;
                    }
                    if (w) *w = 0;
                }
                gv_free(from); gv_free(to);
            }
            else if (strcasecmp(fn, "split") == 0) {
                char *delim = o->nargs > 1 ? cy_val_of(o->args[1], row) : NULL;
                const char *d = (delim && *delim) ? delim : ",";
                size_t dl = strlen(d);
                CyTexts parts = {0};
                const char *start = a0;
                for (const char *p = a0; ; p++) {
                    if (strncmp(p, d, dl) == 0 || *p == '\0') {
                        if (cy_texts_add(&parts, cy_dupn(start, (size_t)(p - start))) != 0 || *p == '\0') break;
                        p += dl - 1; start = p + 1;
                    }
                }
                res = cy_list_encode(parts.v, parts.n);
                cy_texts_free(&parts);
                gv_free(delim);
            }
            else if (strcasecmp(fn, "timestamp") == 0) { res = cy_fmt_num((double)((long long)time(NULL) * 1000LL)); }
            else if (strcasecmp(fn, "date") == 0) res = time_text(a0, "%Y-%m-%d");
            else if (strcasecmp(fn, "datetime") == 0) res = time_text(a0, "%Y-%m-%dT%H:%M:%S");
            else if (strcasecmp(fn, "coalesce") == 0) {
                gv_free(a0); a0 = NULL; res = NULL;
                for (size_t i = 0; i < o->nargs; i++) {
                    CyVal cv = cy_eval_val(o->args[i], row);
                    if (cv.t != CT_NULL) { res = cy_val_render(&cv); cy_val_free(&cv); break; }
                    cy_val_free(&cv);
                }
                if (!res) res = gv_dup_cstr("");
                return res;
            }
            else if (strcasecmp(fn, "substring") == 0) {
                double ln = num_arg(o, 2, row, -1);
                size_t L = strlen(a0), s = cut_count(num_arg(o, 1, row, 0), L);
                res = cy_dupn(a0 + s, ln < 0 ? L - s : cut_count(ln, L - s));
            }
            else if (strcasecmp(fn, "id") == 0) res = cy_fmt_num(arg ? (double)arg->id : 0);
            else if (strcasecmp(fn, "labels") == 0) { const GV_KGEntity *e = arg ? kg_get_entity_locked(kg, arg->id) : NULL; res = gv_dup_cstr(e && e->type ? e->type : ""); }
            else if (strcasecmp(fn, "type") == 0) res = gv_dup_cstr(arg && arg->pred ? arg->pred : "");
            else if ((metric = vector_fn_metric(fn))) {
                char *query_val = o->nargs > 1 ? cy_val_of(o->args[1], row) : gv_dup_cstr("");
                char *given = !metric[0] && o->nargs > 2 ? cy_val_of(o->args[2], row) : NULL;
                res = cypher_eval_vector_distance(a0, query_val, metric[0] ? metric : given);
                gv_free(query_val);
                gv_free(given);
            }
            else res = gv_dup_cstr(a0);
            gv_free(a0);
            return res;
        }
        default: break;
    }
    const Bind *b = cy_row_find(row, o->var);
    return b ? cy_map_get(b->pred, o->prop) : gv_dup_cstr("");
}
/** @brief Whether @p s is a number written with digits, so names such as "nan" and "infinity" stay text. */
int cy_is_num(const char *s, double *d) {
    if (!s) return 0;
    const char *p = s;
    while (isspace((unsigned char)*p)) p++;
    if (*p == '-' || *p == '+') p++;
    if (!isdigit((unsigned char)*p) && *p != '.') return 0;
    char *end; double v = gv_strtod_c(s, &end);
    while (*end && isspace((unsigned char)*end)) end++;
    if (end == s || *end) return 0;
    *d = v; return 1;
}

/** @brief cy_is_num that keeps every digit of an integer. */
int cy_num_of(const char *s, CyNum *n) {
    double d;
    if (!cy_is_num(s, &d)) return 0;
    *n = num_of(d);
    if (fabs(d) < 9007199254740992.0) return 1;
    char *end;
    errno = 0;
    long long i = strtoll(s, &end, 10);
    while (isspace((unsigned char)*end)) end++;
    if (*end) return 1;
    n->exact = errno == 0;
    n->i = n->exact ? i : 0;
    return 1;
}

/** @brief Integer arithmetic on two exact numbers; an overflow stops the query. Dividing by zero gives 0. */
static CyVal int_op(const CyVal *a, const CyVal *b, char op) {
    long long r = 0;
    int over = 0;
    switch (op) {
        case '+': over = __builtin_add_overflow(a->i, b->i, &r); break;
        case '-': over = __builtin_sub_overflow(a->i, b->i, &r); break;
        case '*': over = __builtin_mul_overflow(a->i, b->i, &r); break;
        case '/':
            if (b->i == -1) over = __builtin_sub_overflow(0LL, a->i, &r);
            else r = b->i ? a->i / b->i : 0;
            break;
        default: r = b->i && b->i != -1 ? a->i % b->i : 0; break;
    }
    if (over) { (void)cy_fail("integer overflow"); return cv_null(); }
    return cv_int(r);
}

/** @brief Arithmetic on two numbers: integers stay integers, and whole numbers held as text do when the result fits. */
static CyVal num_op(const CyVal *a, const CyVal *b, CyNum x, CyNum y, char op) {
    int typed = (a->t == CT_INT || a->t == CT_BOOL) && (b->t == CT_INT || b->t == CT_BOOL);
    CyVal i = {.t = CT_INT, .i = x.i}, j = {.t = CT_INT, .i = y.i};
    if (typed) return int_op(&i, &j, op);
    long long r = 0;
    int whole = x.exact && y.exact && a->t != CT_FLOAT && b->t != CT_FLOAT && op != '/';
    if (whole && !(op == '+' ? __builtin_add_overflow(x.i, y.i, &r) : op == '-' ? __builtin_sub_overflow(x.i, y.i, &r)
                 : op == '*' ? __builtin_mul_overflow(x.i, y.i, &r) : 0)) return int_op(&i, &j, op);
    switch (op) {
        case '+': return cv_float(x.d + y.d);
        case '-': return cv_float(x.d - y.d);
        case '*': return cv_float(x.d * y.d);
        case '/': return cv_float(y.d != 0 ? x.d / y.d : 0);
        default:  return cv_float(y.d != 0 ? fmod(x.d, y.d) : 0);
    }
}

/** @brief Whether @p fn converts to a number. */
static int typed_fn(const char *fn) { return strcasecmp(fn, "tointeger") == 0 || strcasecmp(fn, "tofloat") == 0; }

/** @brief Whether @p o is any, all, none or single over a list. */
static int list_pred_fn(const Opd *o) {
    return o->lclist && !o->lcproj && cy_is_list_pred(o->fname);
}

/** @brief any, all, none or single (var IN list WHERE condition), null when the elements with a null condition decide. */
static CyVal list_pred(const Opd *o, const Row *row) {
    char *lv = cy_val_of(o->lclist, row);
    CyTexts e = list_split(lv);
    size_t yes = 0, no = 0;
    gv_free(lv);
    for (size_t i = 0; i < e.n; i++) {
        Row tmp = cy_row_copy(row);
        (void)cy_row_bind_val(&tmp, o->lcvar, e.v[i]);
        int c = o->lcwhere ? eval3(o->lcwhere, &tmp) : 1;
        yes += c > 0;
        no += c == 0;
        cy_row_free(&tmp);
    }
    int open = yes + no < e.n;
    cy_texts_free(&e);
    switch (tolower((unsigned char)o->fname[1])) {
        case 'n': return yes ? cv_bool(1) : open ? cv_null() : cv_bool(0);
        case 'l': return no ? cv_bool(0) : open ? cv_null() : cv_bool(1);
        case 'o': return yes ? cv_bool(0) : open ? cv_null() : cv_bool(1);
        default:  return yes > 1 ? cv_bool(0) : open ? cv_null() : cv_bool(yes == 1);
    }
}

/** @brief @p a @p op @p b, freeing both; null when either is. */
static CyVal bin_op(CyVal a, CyVal b, char op) {
    if (a.t == CT_NULL || b.t == CT_NULL) { cy_val_free(&a); cy_val_free(&b); return cv_null(); }
    CyNum x, y;
    int nums = cy_val_exact(&a, &x) && cy_val_exact(&b, &y);
    if (op == '+' && !nums) {
        char *as = cy_val_render(&a), *bs = cy_val_render(&b), *r = NULL;
        if (as && bs && (r = (char *)gv_alloc(strlen(as) + strlen(bs) + 1))) { strcpy(r, as); strcat(r, bs); }
        gv_free(as); gv_free(bs); cy_val_free(&a); cy_val_free(&b); return cv_str(r);
    }
    CyVal r = nums ? num_op(&a, &b, x, y, op) : cv_null();
    cy_val_free(&a); cy_val_free(&b);
    return r;
}

CyVal cy_eval_val(const Opd *o, const Row *row) {
    switch (o->k) {
        case OPD_LIT:
            switch (o->littype) {
                case 1: {
                    CyNum n = {0};
                    (void)cy_num_of(o->lit, &n);
                    return n.exact ? cv_int(n.i) : cv_float(n.d);
                }
                case 2: return cv_float(o->lit ? gv_strtod_c(o->lit, NULL) : 0);
                case 3: return cv_bool(o->lit && o->lit[0] == '1');
                case 4: return cv_null();
                default: return cv_ref(o->lit ? o->lit : "");
            }
        case OPD_PARAM: { const char *v = cy_param_lookup(o->var); return v ? cv_ref(v) : cv_null(); }
        case OPD_NEG: {
            if (o->l->k == OPD_LIT && o->l->littype == 1 && o->l->lit && strcmp(o->l->lit, "9223372036854775808") == 0) return cv_int(LLONG_MIN);
            CyVal zero = cv_int(0), a = cy_eval_val(o->l, row);
            CyNum x;
            CyVal r = cy_val_exact(&a, &x) ? num_op(&zero, &a, (CyNum){.exact = 1}, x, '-') : cv_null();
            cy_val_free(&a);
            return r;
        }
        case OPD_BIN: {
            const Opd *few[CY_CHAIN_FEW], **ops;
            size_t n;
            if (!(ops = chain_ops(o, few, &n))) return cv_null();
            CyVal v = cy_eval_val(ops[n - 1]->l, row);
            while (n-- > 0) v = bin_op(v, cy_eval_val(ops[n]->r, row), ops[n]->binop);
            if (ops != few) gv_free(ops);
            return v;
        }
        case OPD_PRED: { int c = eval3(o->lcwhere, row); return c < 0 ? cv_null() : cv_bool(c); }
        case OPD_CASE:
            for (size_t i = 0; i < o->ncase; i++)
                if (cy_eval_expr(o->cw[i], row)) return cy_eval_val(o->ct[i], row);
            return o->celse ? cy_eval_val(o->celse, row) : cv_null();
        case OPD_FUNC: {
            const char *fn = o->fname;
            if (list_pred_fn(o)) return list_pred(o, row);
            if (typed_fn(fn)) {
                CyVal a = o->nargs ? cy_eval_val(o->args[0], row) : cv_null();
                CyNum n;
                int ok = cy_val_exact(&a, &n);
                cy_val_free(&a);
                if (!ok) return cv_null();
                if (tolower((unsigned char)fn[2]) == 'f') return cv_float(n.d);
                if (!n.exact) n = num_of(trunc(n.d));
                return n.exact ? cv_int(n.i) : cv_null();
            }
            if (strcasecmp(fn, "tostring") == 0)  { CyVal a = o->nargs ? cy_eval_val(o->args[0], row) : cv_null(); char *s = cy_val_render(&a); cy_val_free(&a); return cv_str(s); }
            if (strcasecmp(fn, "toboolean") == 0) {
                CyVal a = o->nargs ? cy_eval_val(o->args[0], row) : cv_null(); CyVal r;
                if (a.t == CT_BOOL) r = cv_bool((int)a.i);
                else { char *s = cy_val_render(&a); r = !s ? cv_null() : (strcasecmp(s, "true") == 0) ? cv_bool(1) : (strcasecmp(s, "false") == 0) ? cv_bool(0) : cv_null(); gv_free(s); }
                cy_val_free(&a); return r;
            }
            break;
        }
        case OPD_VAR: case OPD_PROP: case OPD_TYPE: {
            int found;
            const char *ref = cy_ref(o, row, &found);
            if (found) return ref[0] ? cv_ref(ref) : cv_null();
            char *s = cy_val_of(o, row);
            if (!s || !s[0]) { gv_free(s); return cv_null(); }
            return cv_str(s);
        }
        default: break;
    }
    return cv_str(cy_val_of(o, row));
}
/** @brief Whether @p v is true as a condition: a true boolean, a number other than 0, or text other than "false"; -1 for null. */
static int truthy(const CyVal *v) {
    switch (v->t) {
        case CT_NULL:  return -1;
        case CT_FLOAT: return v->f != 0;
        case CT_STR:   return v->s && v->s[0] && strcmp(v->s, "false") != 0;
        default:       return v->i != 0;
    }
}

/** @brief a IN b; a null on either side, or among the elements when none matches, gives -1. */
static int eval_in(const CyVal *a, const CyVal *b) {
    const char *text = b->t == CT_STR ? b->s : NULL;
    if (b->t == CT_NULL) return -1;
    if (!cy_is_list(text)) return a->t == CT_NULL ? -1 : cy_val_cmp(a, b) == 0;
    CyTexts el = list_split(text);
    int res = el.n > 0 && a->t == CT_NULL ? -1 : 0;
    for (size_t i = 0; i < el.n && a->t != CT_NULL && res != 1; i++) {
        CyVal v = cv_ref(el.v[i]);
        res = !el.v[i][0] ? -1 : cy_val_cmp(a, &v) == 0 ? 1 : res;
    }
    cy_texts_free(&el);
    return res;
}

/** @brief CONTAINS, STARTS WITH and ENDS WITH on two values that are not null. */
static int eval_text(Cmp op, const CyVal *a, const CyVal *b) {
    char *s = cy_val_render(a), *t = cy_val_render(b);
    int res = 0;
    if (s && t) {
        size_t n = strlen(s), m = strlen(t);
        res = op == C_CONTAINS ? strstr(s, t) != NULL : n >= m && memcmp(op == C_STARTS ? s : s + n - m, t, m) == 0;
    }
    gv_free(s);
    gv_free(t);
    return res;
}

/** @brief Comparison @p e in three-valued logic: 1, 0, or -1 for null. */
static int eval_cmp(const Expr *e, const Row *row) {
    CyVal a = cy_eval_val(&e->a, row), b = cv_null();
    int res = -1;
    if (e->op == C_ISNULL) res = a.t == CT_NULL;
    else if (e->op == C_ISNOTNULL) res = a.t != CT_NULL;
    else if (e->op == C_TRUTHY) res = truthy(&a);
    else {
        b = cy_eval_val(&e->b, row);
        if (e->op == C_IN) res = eval_in(&a, &b);
        else if (a.t != CT_NULL && b.t != CT_NULL) {
            if (e->op == C_CONTAINS || e->op == C_STARTS || e->op == C_ENDS) res = eval_text(e->op, &a, &b);
            else {
                int c = cy_val_cmp(&a, &b);
                res = e->op == C_EQ ? c == 0 : e->op == C_NE ? c != 0 : e->op == C_LT ? c < 0 : e->op == C_GT ? c > 0
                    : e->op == C_LE ? c <= 0 : c >= 0;
            }
        }
    }
    cy_val_free(&a);
    cy_val_free(&b);
    return res;
}

/** @brief Condition @p e in three-valued logic: 1, 0, or -1 for null. */
static int eval3(const Expr *e, const Row *row) {
    if (!e) return 1;
    switch (e->k) {
        case EX_OR: case EX_AND: {
            int stop = e->k == EX_OR, l = eval3(e->l, row);
            if (l == stop) return stop;
            int r = eval3(e->r, row);
            return r == stop ? stop : l < 0 || r < 0 ? -1 : !stop;
        }
        case EX_XOR: {
            int l = eval3(e->l, row), r = eval3(e->r, row);
            return l < 0 || r < 0 ? -1 : l != r;
        }
        case EX_NOT: {
            int l = eval3(e->l, row);
            return l < 0 ? -1 : !l;
        }
        case EX_EXISTS: {
            int res = 0;
            CyMatch m = {.pats = e->pat, .npat = 1, .where = e->r, .fn = cy_match_found, .ctx = &res};
            (void)cy_match(&m, row, 1);
            return res;
        }
        default: return eval_cmp(e, row);
    }
}

/** @brief Whether condition @p e holds; null does not. */
int cy_eval_expr(const Expr *e, const Row *row) { return eval3(e, row) == 1; }

/** A query being run: the rows so far, starting from one empty row, and the variables in scope. */
typedef struct {
    CyQuery *q;
    Lex *lx;
    GV_CypherResult *res;
    RowSet rows;
    const char *scope[CY_MAXSCOPE];
    size_t ns;
} Exec;

static int fail(Exec *x, const char *what) { return cy_lex_fail(x->lx, what); }

static int scope_add(Exec *x, const char *var) {
    var = cy_intern(var);
    if (!var) return 0;
    for (size_t i = 0; i < x->ns; i++) if (x->scope[i] == var) return 0;
    if (x->ns == CY_MAXSCOPE) return fail(x, "too many variables");
    x->scope[x->ns++] = var;
    return 0;
}

static int scope_add_pattern(Exec *x, const Pattern *p) {
    for (size_t i = 0; i < p->nn; i++)
        if (scope_add(x, p->node[i].var) != 0 || (i + 1 < p->nn && scope_add(x, p->rel[i].var) != 0)) return -1;
    return 0;
}

/** @brief Replace the rows of @p x by @p next. */
static int take_rows(Exec *x, RowSet *next) {
    cy_rs_free(&x->rows);
    x->rows = *next;
    return cy_failed() ? -1 : 0;
}

/** @brief Evaluate the expressions among inline properties against @p row. */
void cy_props_resolve(Props *p, const Row *row) {
    for (size_t i = 0; i < p->np; i++) {
        if (!p->pe[i]) continue;
        CyVal v = cy_eval_val(p->pe[i], row);
        gv_free(p->pv[i]);
        p->pv[i] = v.t == CT_NULL ? NULL : cy_val_render(&v);
        cy_val_free(&v);
    }
}

/** @brief WITH or RETURN over the current rows, or straight over the matches of @p m without storing them. */
static int run_projection(Exec *x, int with, CyMatch *m) {
    CyProj p;
    CyProjRun *run = NULL;
    RowSet nearby = {0};
    int rc = -1;
    if (cy_parse_projection(x->lx, &p, with) != 0 || cy_proj_expand_star(&p, x->scope, x->ns, x->lx->err) != 0 || cy_failed()) goto done;
    if (!(run = cy_proj_begin(&p))) goto done;
    if (m) {
        size_t count = 0;
        int counting = cy_proj_counts_matches(&p, m);
        size_t k = 0;
        const Opd *by = cy_proj_smallest(run, &k);
        const RowSet *in = by && cy_nearest(by, k, m, &x->rows, &nearby) ? &nearby : &x->rows;
        m->fn = cy_proj_push;
        m->ctx = run;
        m->count = counting ? &count : NULL;
        if (cy_match(m, in->r, in->n) != 0) goto done;
        if (counting) cy_proj_count(run, count);
    } else {
        for (size_t i = 0; i < x->rows.n && cy_proj_push(run, &x->rows.r[i]) == 0; i++) {}
    }
    rc = cy_proj_end(run, with ? &x->rows : NULL, x->res);
    if (rc == 0 && with) {
        x->ns = 0;
        for (size_t i = 0; i < p.ni && rc == 0; i++) rc = scope_add(x, cy_proj_name(&p, i));
    }
done:
    cy_rs_free(&nearby);
    cy_proj_free(run);
    cy_proj_clear(&p);
    return rc;
}

/** @brief Parse `p = (a)-->(b)` or `p = shortestPath((a)-[*]->(b))` into @p p and @p pvar. */
static int parse_match_pattern(Lex *lx, Pattern *p, char **pvar) {
    memset(p, 0, sizeof(*p));
    *pvar = NULL;
    if (cy_pk(lx)->t == T_IDENT && lx->v[lx->pos + 1].t == T_EQ) {
        *pvar = gv_dup_cstr(cy_adv(lx)->s);
        cy_adv(lx);
    }
    int shortest = cy_skip_kw(lx, "shortestpath");
    if (shortest && cy_eat(lx, T_LP, "'('")) return -1;
    if (cy_parse_pattern(lx, p) != 0) return -1;
    if (!shortest) return 0;
    if (p->nn != 2 || !p->rel[0].varlen || p->rel[0].minh > 1) {
        return cy_lex_fail(lx, "shortestPath needs two nodes joined by one variable-length relationship");
    }
    return cy_eat(lx, T_RP, "')'");
}

static int clause_match(Exec *x, int optional) {
    Lex *lx = x->lx;
    Pattern *pats = NULL;
    char *pvars[CY_MAXPAT] = {0};
    Expr *where = NULL;
    size_t n = 0;
    int rc = 0;
    for (int more = 1; rc == 0 && more;) {
        if (n == CY_MAXPAT) { rc = fail(x, "too many patterns in MATCH"); break; }
        Pattern *grown = (Pattern *)gv_realloc(pats, (n + 1) * sizeof(Pattern));
        if (!grown) { x->q->oom = 1; rc = -1; break; }
        pats = grown;
        rc = parse_match_pattern(lx, &pats[n], &pvars[n]);
        n++;
        more = rc == 0 && cy_skip(lx, T_COMMA);
    }
    if (rc == 0) rc = cy_parse_where(lx, &where);
    for (size_t k = 0; rc == 0 && k < n; k++) {
        if (pvars[k]) rc = scope_add(x, pvars[k]);
        if (rc == 0) rc = scope_add_pattern(x, &pats[k]);
    }
    if (rc == 0 && cy_failed()) rc = -1;
    if (rc == 0) {
        CyMatch m = {.pats = pats, .pvars = pvars, .npat = n, .where = where, .optional = optional};
        int with = cy_kw(cy_pk(lx), "with");
        if (with || cy_kw(cy_pk(lx), "return")) {
            cy_adv(lx);
            rc = run_projection(x, with, &m);
            if (rc == 0 && !with) rc = 1;
        } else {
            RowSet next = {0};
            m.fn = collect_row;
            m.ctx = &next;
            rc = cy_match(&m, x->rows.r, x->rows.n);
            if (rc == 0) rc = take_rows(x, &next);
            else cy_rs_free(&next);
        }
    }
    for (size_t k = 0; k < n; k++) { cy_pattern_clear(&pats[k]); gv_free(pvars[k]); }
    gv_free(pats);
    cy_expr_free(where);
    return rc;
}

/** @brief UNWIND expr AS var: one row per list element; null gives none. */
static int clause_unwind(Exec *x) {
    Lex *lx = x->lx;
    Opd list;
    if (cy_parse_operand(lx, &list)) return -1;
    if (!cy_skip_kw(lx, "as")) { cy_opd_clear(&list); return fail(x, "expected AS in UNWIND"); }
    if (cy_pk(lx)->t != T_IDENT) { cy_opd_clear(&list); return fail(x, "expected UNWIND variable"); }
    const char *var = cy_intern(cy_adv(lx)->s);
    RowSet next = {0};
    for (size_t i = 0; i < x->rows.n && !cy_failed(); i++) {
        char *text = cy_val_of(&list, &x->rows.r[i]);
        CyTexts el = list_split(text);
        int scalar = text && text[0] && !cy_is_list(text);
        Row row = cy_row_copy(&x->rows.r[i]);
        for (size_t k = 0; k < (scalar ? 1 : el.n); k++) {
            row.n = x->rows.r[i].n;
            if (cy_row_bind_val(&row, var, scalar ? text : el.v[k]) != 0 || cy_rs_push(&next, &row) != 0) break;
        }
        cy_texts_free(&el);
        gv_free(text);
        cy_row_free(&row);
    }
    cy_opd_clear(&list);
    return take_rows(x, &next) != 0 ? -1 : scope_add(x, var);
}

/** @brief Whether the node or relationship that @p b binds still exists. */
static int bind_exists(const GV_KnowledgeGraph *kg, const Bind *b) {
    return b->is_rel ? kg_get_relation_locked(kg, b->id) != NULL : kg_get_entity_locked(kg, b->id) != NULL;
}

/** @brief Set or, with @p value NULL, remove a property of what @p b binds when that still exists; 0 or -1. */
static int write_prop(Exec *x, const Bind *b, const char *prop, const char *value) {
    GV_KnowledgeGraph *kg = x->q->kg;
    int there = bind_exists(kg, b);
    if (there && !value) there = (b->is_rel ? kg_get_relation_prop_locked(kg, b->id, prop) : kg_get_entity_prop_locked(kg, b->id, prop)) != NULL;
    if (cy_failed()) return -1;
    if (!there) return 0;
    int rc = b->is_rel ? value ? kg_set_relation_prop_locked(kg, b->id, prop, value) : kg_remove_relation_prop_locked(kg, b->id, prop)
                       : value ? kg_set_entity_prop_locked(kg, b->id, prop, value) : kg_remove_entity_prop_locked(kg, b->id, prop);
    if (cy_failed()) return -1;
    return rc < 0 ? cy_fail(value ? "could not store a property" : "could not remove a property") : 0;
}

/** @brief Store the inline properties @p p, resolved against @p row, on the new thing @p b; 0 or -1. */
static int write_props(Exec *x, const Props *p, const Bind *b) {
    for (size_t i = 0; i < p->np; i++) {
        if (!p->pv[i] || (!b->is_rel && strcmp(p->pk[i], "name") == 0)) continue;
        if (write_prop(x, b, p->pk[i], p->pv[i]) != 0) return -1;
    }
    return 0;
}

/** @brief Id of pattern node @p n for @p sym: the bound one, or a new entity that is bound; 0 on failure. */
static uint64_t ensure_node(Exec *x, Node *n, Row *sym) {
    GV_KnowledgeGraph *kg = x->q->kg;
    const Bind *b = cy_row_find(sym, n->var);
    if (b && !b->is_rel && !b->is_val) return b->id;
    const char *name = n->var ? n->var : "node";
    cy_props_resolve(&n->props, sym);
    for (size_t i = 0; i < n->props.np; i++)
        if (strcmp(n->props.pk[i], "name") == 0 && n->props.pv[i]) name = n->props.pv[i];
    if (cy_failed()) return 0;
    uint64_t id = kg_add_entity_locked(kg, name, n->label ? n->label : "Node");
    if (id == 0) return 0;
    x->res->nodes_created++;
    Bind made = {.var = n->var ? cy_intern(n->var) : NULL, .id = id};
    if (write_props(x, &n->props, &made) != 0 || (made.var && cy_row_push(sym, made) != 0)) return 0;
    return id;
}

/** @brief Create what @p p adds to the bindings of @p sym, binding its new variables. */
static int create_pattern(Exec *x, Pattern *p, Row *sym) {
    GV_KnowledgeGraph *kg = x->q->kg;
    uint64_t prev = 0;
    for (size_t i = 0; i < p->nn; i++) {
        uint64_t id = ensure_node(x, &p->node[i], sym);
        if (id == 0) return fail(x, "could not create a node");
        if (i > 0) {
            Rel *r = &p->rel[i - 1];
            const char *type = r->type ? r->type : "RELATED";
            cy_props_resolve(&r->props, sym);
            if (cy_failed()) return -1;
            uint64_t rel = kg_add_relation_locked(kg, r->dir == -1 ? id : prev, type, r->dir == -1 ? prev : id, 1.0f);
            if (rel == 0) return fail(x, "could not create a relationship");
            x->res->relationships_created++;
            if (write_props(x, &r->props, &(Bind){.id = rel, .is_rel = 1}) != 0) return -1;
            const GV_KGRelation *made = r->var ? kg_get_relation_locked(kg, rel) : NULL;
            if (made) (void)cy_row_push(sym, (Bind){.var = cy_intern(r->var), .pred = made->predicate, .id = rel, .is_rel = 1});
        }
        prev = id;
    }
    return 0;
}

static int clause_create(Exec *x) {
    Lex *lx = x->lx;
    Pattern *pats = (Pattern *)gv_calloc(CY_MAXPAT, sizeof(Pattern));
    size_t n = 0;
    int rc = pats ? 0 : -1;
    if (!pats) x->q->oom = 1;
    for (int more = 1; rc == 0 && more;) {
        if (n == CY_MAXPAT) { rc = fail(x, "too many patterns in CREATE"); break; }
        rc = cy_parse_pattern(lx, &pats[n++]);
        if (rc == 0) rc = scope_add_pattern(x, &pats[n - 1]);
        more = rc == 0 && cy_skip(lx, T_COMMA);
    }
    for (size_t k = 0; rc == 0 && k < n; k++)
        for (size_t i = 0; i + 1 < pats[k].nn && rc == 0; i++)
            if (pats[k].rel[i].varlen) rc = fail(x, "CREATE needs relationships of fixed length");
    if (rc == 0 && cy_failed()) rc = -1;
    RowSet next = {0};
    for (size_t i = 0; rc == 0 && i < x->rows.n; i++) {
        Row sym = cy_row_copy(&x->rows.r[i]);
        for (size_t k = 0; k < n && rc == 0; k++) rc = create_pattern(x, &pats[k], &sym);
        if (rc == 0) rc = cy_rs_push(&next, &sym);
        cy_row_free(&sym);
    }
    for (size_t k = 0; k < n; k++) cy_pattern_clear(&pats[k]);
    gv_free(pats);
    int took = take_rows(x, &next);
    return rc != 0 ? rc : took;
}

static int parse_setlist(Lex *lx, SetItem *out, size_t *n, size_t cap) {
    for (;;) {
        if (*n >= cap) return cy_lex_fail(lx, "too many SET items");
        const char *name = cy_eat_name(lx, "variable in SET");
        if (!name) return -1;
        SetItem *it = &out[(*n)++];
        *it = (SetItem){.var = gv_dup_cstr(name)};
        if (cy_eat(lx, T_DOT, "'.'") || !(name = cy_eat_name(lx, "property in SET"))) return -1;
        it->prop = gv_dup_cstr(name);
        if (cy_eat(lx, T_EQ, "'='")) return -1;
        it->valexpr = cy_parse_add(lx);
        if (!it->valexpr) { if (!lx->err[0]) (void)cy_lex_fail(lx, "expected value in SET"); return -1; }
        if (!cy_skip(lx, T_COMMA)) return 0;
    }
}

/** @brief Apply SET items to @p row; 0, or -1 when a value could not be computed or stored. */
static int apply_sets(Exec *x, const Row *row, const SetItem *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const Bind *b = cy_row_find(row, s[i].var);
        if (!b || b->is_val) continue;
        char *v = cy_val_of(s[i].valexpr, row);
        int rc = v && !cy_failed() ? write_prop(x, b, s[i].prop, v) : -1;
        gv_free(v);
        if (rc != 0) return -1;
    }
    return 0;
}

static void free_sets(SetItem *s, size_t n) {
    for (size_t i = 0; i < n; i++) cy_setitem_free(&s[i]);
}

static int clause_set(Exec *x) {
    SetItem sets[CY_MAXSET];
    size_t n = 0;
    int rc = parse_setlist(x->lx, sets, &n, CY_MAXSET);
    if (cy_failed()) rc = -1;
    for (size_t i = 0; rc == 0 && i < x->rows.n; i++) rc = apply_sets(x, &x->rows.r[i], sets, n);
    free_sets(sets, n);
    return rc;
}

/** @brief MERGE: for each row, the matches of the pattern, or the pattern created when there is none. */
static int clause_merge(Exec *x) {
    Lex *lx = x->lx;
    Pattern p;
    SetItem sets[2][CY_MAXSET];
    size_t n[2] = {0, 0};
    int rc = cy_parse_pattern(lx, &p);
    if (rc == 0) rc = scope_add_pattern(x, &p);
    while (rc == 0 && cy_kw(cy_pk(lx), "on")) {
        cy_adv(lx);
        int created = cy_kw(cy_pk(lx), "create");
        if (!created && !cy_kw(cy_pk(lx), "match")) { rc = fail(x, "expected CREATE or MATCH after ON"); break; }
        cy_adv(lx);
        if (!cy_skip_kw(lx, "set")) { rc = fail(x, "expected SET"); break; }
        rc = parse_setlist(lx, sets[created], &n[created], CY_MAXSET);
    }
    for (size_t i = 0; rc == 0 && i + 1 < p.nn; i++)
        if (p.rel[i].varlen) rc = fail(x, "MERGE needs relationships of fixed length");
    if (rc == 0 && cy_failed()) rc = -1;
    RowSet next = {0};
    for (size_t i = 0; rc == 0 && i < x->rows.n; i++) {
        size_t had = next.n;
        CyMatch m = {.pats = &p, .npat = 1, .fn = collect_row, .ctx = &next};
        rc = cy_match(&m, &x->rows.r[i], 1);
        for (size_t k = had; rc == 0 && k < next.n; k++) rc = apply_sets(x, &next.r[k], sets[0], n[0]);
        if (rc != 0 || next.n > had) continue;
        Row sym = cy_row_copy(&x->rows.r[i]);
        rc = create_pattern(x, &p, &sym);
        if (rc == 0) rc = apply_sets(x, &sym, sets[1], n[1]);
        if (rc == 0) rc = cy_rs_push(&next, &sym);
        cy_row_free(&sym);
    }
    free_sets(sets[0], n[0]);
    free_sets(sets[1], n[1]);
    cy_pattern_clear(&p);
    int took = take_rows(x, &next);
    return rc != 0 ? rc : took;
}

/** @brief REMOVE var.prop [, ...]: delete the property outright. */
static int clause_remove(Exec *x) {
    Lex *lx = x->lx;
    for (;;) {
        const char *var = cy_eat_name(lx, "variable in REMOVE"), *prop;
        if (!var || cy_eat(lx, T_DOT, "'.'") || !(prop = cy_eat_name(lx, "property in REMOVE"))) return -1;
        for (size_t i = 0; i < x->rows.n; i++) {
            const Bind *b = cy_row_find(&x->rows.r[i], var);
            if (b && !b->is_val && write_prop(x, b, prop, NULL) != 0) return -1;
        }
        if (!cy_skip(lx, T_COMMA)) return 0;
    }
}

/** @brief DELETE var [, ...]: remove relationships, and nodes together with their relationships. */
static int clause_delete(Exec *x) {
    Lex *lx = x->lx;
    GV_KnowledgeGraph *kg = x->q->kg;
    for (;;) {
        const char *var = cy_eat_name(lx, "variable in DELETE");
        if (!var) return -1;
        for (size_t i = 0; i < x->rows.n; i++) {
            const Bind *b = cy_row_find(&x->rows.r[i], var);
            if (!b || b->is_val) continue;
            int there = bind_exists(kg, b);
            if (cy_failed()) return -1;
            int rc = !there ? 0 : b->is_rel ? kg_remove_relation_locked(kg, b->id) : kg_remove_entity_locked(kg, b->id);
            if (cy_failed()) return -1;
            if (rc != 0) return cy_fail("could not delete a node or relationship");
        }
        if (!cy_skip(lx, T_COMMA)) return 0;
    }
}

/** @brief FOREACH (var IN list | CREATE pattern or SET items): side effects only, the rows stay as they are. */
static int clause_foreach(Exec *x) {
    Lex *lx = x->lx;
    if (cy_eat(lx, T_LP, "'('")) return -1;
    const char *var = cy_eat_name(lx, "FOREACH variable");
    if (!var) return -1;
    var = cy_intern(var);
    if (!cy_skip_kw(lx, "in")) return fail(x, "expected IN");
    Opd list;
    Pattern p = {0};
    SetItem sets[CY_MAXSET];
    size_t ns = 0;
    int rc = cy_parse_operand(lx, &list), create = 0;
    if (rc != 0) return -1;
    rc = cy_eat(lx, T_PIPE, "'|'");
    if (rc == 0) {
        create = cy_kw(cy_pk(lx), "create");
        if (!create && !cy_kw(cy_pk(lx), "set")) rc = fail(x, "FOREACH body must be CREATE or SET");
        else {
            cy_adv(lx);
            rc = create ? cy_parse_pattern(lx, &p) : parse_setlist(lx, sets, &ns, CY_MAXSET);
        }
    }
    if (rc == 0) rc = cy_eat(lx, T_RP, "')'");
    if (rc == 0 && cy_failed()) rc = -1;
    for (size_t i = 0; rc == 0 && i < x->rows.n; i++) {
        char *text = cy_val_of(&list, &x->rows.r[i]);
        CyTexts el = list_split(text);
        for (size_t k = 0; k < el.n; k++) {
            Row sym = cy_row_copy(&x->rows.r[i]);
            if (rc == 0) rc = cy_failed() || cy_row_bind_val(&sym, var, el.v[k]) != 0 ? -1 : create ? create_pattern(x, &p, &sym) : apply_sets(x, &sym, sets, ns);
            cy_row_free(&sym);
        }
        cy_texts_free(&el);
        gv_free(text);
    }
    cy_pattern_clear(&p);
    free_sets(sets, ns);
    cy_opd_clear(&list);
    return rc;
}

/** @brief Whether the tokens at @p at are the call of the vector search procedure. */
static int is_vector_call(const Lex *lx, size_t at) {
    static const char *const path[] = {"db", "index", "vector", "querynodes"};
    for (size_t i = 0; i < 4; i++) {
        if (at + 2 * i + 1 >= lx->n || !cy_kw(&lx->v[at + 2 * i], path[i])) return 0;
        if (lx->v[at + 2 * i + 1].t != (i < 3 ? T_DOT : T_LP)) return 0;
    }
    return 1;
}

/** @brief CALL db.index.vector.queryNodes(index, k, vector) YIELD node, score, distance [WHERE ...]. */
static int clause_call(Exec *x) {
    static const char *const cols[] = {"node", "score", "distance"};
    Lex *lx = x->lx;
    if (!is_vector_call(lx, lx->pos)) return fail(x, "only db.index.vector.queryNodes can be called inside a query");
    for (size_t i = 0; i < 8; i++) cy_adv(lx);
    Opd args[3];
    const char *yield[3] = {0};
    Expr *where = NULL;
    memset(args, 0, sizeof(args));
    int rc = 0;
    for (size_t i = 0; i < 3 && rc == 0; i++)
        rc = cy_parse_value(lx, &args[i]) != 0 ? -1 : cy_eat(lx, i < 2 ? T_COMMA : T_RP, i < 2 ? "','" : "')'");
    if (rc == 0 && !cy_kw(cy_pk(lx), "yield")) rc = fail(x, "expected YIELD node, score or distance");
    while (rc == 0) {
        cy_adv(lx);
        const Tok *t = cy_adv(lx);
        size_t c = 0;
        while (c < 3 && !cy_kw(t, cols[c])) c++;
        if (c == 3) { rc = fail(x, "queryNodes yields node, score and distance"); break; }
        if (cy_skip_kw(lx, "as")) {
            t = cy_adv(lx);
            if (t->t != T_IDENT) { rc = fail(x, "expected alias"); break; }
        }
        yield[c] = t->s;
        for (size_t i = 0; i < x->ns; i++) if (strcmp(x->scope[i], t->s) == 0) rc = fail(x, "a yielded name is already in use");
        if (rc == 0) rc = scope_add(x, t->s);
        if (cy_pk(lx)->t != T_COMMA) break;
    }
    if (rc == 0) rc = cy_parse_where(lx, &where);
    RowSet hits = {0};
    if (rc == 0 && cy_failed()) rc = -1;
    if (rc == 0) rc = cy_nearest_call(args, yield, &x->rows, &hits);
    size_t kept = 0;
    for (size_t i = 0; rc == 0 && i < hits.n; i++)
        if (!where || cy_eval_expr(where, &hits.r[i])) hits.r[kept++] = hits.r[i];
    hits.n = kept;
    if (rc == 0) rc = take_rows(x, &hits);
    else cy_rs_free(&hits);
    for (size_t i = 0; i < 3; i++) cy_opd_clear(&args[i]);
    cy_expr_free(where);
    return rc;
}

/** @brief Run one clause; 1 after RETURN, 0 to go on, -1 on error. */
static int run_clause(Exec *x) {
    static const struct { const char *word; int (*fn)(Exec *); } simple[] = {
        {"unwind", clause_unwind}, {"create", clause_create}, {"merge", clause_merge}, {"set", clause_set},
        {"remove", clause_remove}, {"delete", clause_delete}, {"foreach", clause_foreach}, {"call", clause_call}};
    Lex *lx = x->lx;
    const Tok *t = cy_adv(lx);
    if (cy_kw(t, "optional")) {
        if (!cy_skip_kw(lx, "match")) return fail(x, "expected MATCH after OPTIONAL");
        return clause_match(x, 1);
    }
    if (cy_kw(t, "match")) return clause_match(x, 0);
    if (cy_kw(t, "with")) return run_projection(x, 1, NULL);
    if (cy_kw(t, "return")) return run_projection(x, 0, NULL) == 0 ? 1 : -1;
    if (cy_kw(t, "detach")) {
        if (!cy_kw(cy_pk(lx), "delete")) return fail(x, "expected DELETE");
        t = cy_adv(lx);
    }
    for (size_t i = 0; i < sizeof(simple) / sizeof(simple[0]); i++)
        if (cy_kw(t, simple[i].word)) return simple[i].fn(x);
    return fail(x, "expected MATCH, WITH, UNWIND, CALL, RETURN, CREATE, MERGE, SET, REMOVE, DELETE or FOREACH");
}

/** @brief Run the clauses up to RETURN or the end of this query part. */
static int run(Lex *lx, GV_CypherResult *res) {
    memset(res, 0, sizeof(*res));
    Exec *x = (Exec *)gv_calloc(1, sizeof(Exec));
    if (!x) { g_query->oom = 1; return -1; }
    x->q = g_query;
    x->lx = lx;
    x->res = res;
    Row none = {0};
    int rc = x->q->dry ? 0 : cy_rs_push(&x->rows, &none);
    while (rc == 0 && cy_pk(lx)->t != T_EOF && cy_pk(lx)->t != T_RC && !cy_kw(cy_pk(lx), "union")) {
        rc = run_clause(x);
        if (x->q->dry) x->rows.n = 0;
        if (rc >= 0 && cy_failed()) rc = -1;
    }
    cy_rs_free(&x->rows);
    gv_free(x);
    if (rc < 0) cypher_free_result(res);
    return rc < 0 ? -1 : 0;
}

/** @brief Shape the zeroed @p res as one column @p name of @p rows cells, all NULL; 0, or -1 with @p res freed. */
static int one_column(GV_CypherResult *res, const char *name, size_t rows) {
    res->column_names = (char **)gv_calloc(1, sizeof(char *));
    res->column_values = (char **)gv_calloc(rows ? rows : 1, sizeof(char *));
    if (res->column_names) res->column_names[0] = gv_dup_cstr(name);
    res->column_count = 1;
    if (res->column_names && res->column_names[0] && res->column_values) { res->row_count = rows; return 0; }
    cypher_free_result(res);
    return -1;
}

/** @brief `label(property)` of property index @p i, or NULL. */
static char *index_text(const GV_CypherEngine *eng, size_t i) {
    size_t n = strlen(eng->idx_label[i]) + strlen(eng->idx_prop[i]) + 3;
    char *s = (char *)gv_alloc(n);
    if (s) snprintf(s, n, "%s(%s)", eng->idx_label[i], eng->idx_prop[i]);
    return s;
}

static int run_call(GV_CypherEngine *eng, Lex *lx, GV_CypherResult *res) {
    memset(res, 0, sizeof(*res));
    cy_adv(lx);
    char proc[128]; proc[0] = 0;
    while (cy_pk(lx)->t == T_IDENT) {
        strncat(proc, cy_adv(lx)->s, sizeof(proc) - strlen(proc) - 1);
        if (cy_pk(lx)->t == T_DOT) { cy_adv(lx); strncat(proc, ".", sizeof(proc) - strlen(proc) - 1); } else break;
    }
    if (cy_pk(lx)->t == T_LP) { cy_adv(lx); while (cy_pk(lx)->t != T_RP && cy_pk(lx)->t != T_EOF) cy_adv(lx); if (cy_eat(lx, T_RP, "')'")) return -1; }
    char *colname = NULL;
    if (cy_skip_kw(lx, "yield")) { if (cy_pk(lx)->t == T_IDENT) colname = gv_dup_cstr(cy_adv(lx)->s); }

    char *buf[4096]; int n = 0;
    const char *defcol = "value";
    if (strcasecmp(proc, "db.labels") == 0) { n = kg_get_entity_types_locked(eng->kg, buf, 4096); defcol = "label"; }
    else if (strcasecmp(proc, "db.relationshiptypes") == 0) { n = kg_get_predicates_locked(eng->kg, buf, 4096); defcol = "relationshipType"; }
    else if (strcasecmp(proc, "db.indexes") == 0) {
        for (size_t k = 0; k < eng->nidx && n < 4096; k++) {
            char *s = index_text(eng, k);
            if (!s) break;
            buf[n++] = s;
        }
        defcol = "index";
    }
    else { snprintf(eng->err, CY_ERR, "unknown procedure '%s'", proc); gv_free(colname); return -1; }
    if (n < 0) n = 0;

    int rc = one_column(res, colname ? colname : defcol, (size_t)n);
    gv_free(colname);
    if (rc != 0) {
        for (int i = 0; i < n; i++) gv_free(buf[i]);
        return -1;
    }
    memcpy(res->column_values, buf, (size_t)n * sizeof(char *));
    return cy_failed() ? -1 : 0;
}

typedef struct { char **cells; size_t ncols; } CyCellsCtx;

/** @brief Equality of two projected rows cell by cell. */
static int cy_cells_eq(void *ctx, size_t a, size_t b) {
    const CyCellsCtx *c = (const CyCellsCtx *)ctx;
    return gv_cells_eq(&c->cells[a * c->ncols], &c->cells[b * c->ncols], c->ncols);
}

GV_CypherEngine *cypher_create(GV_KnowledgeGraph *kg) {
    if (!kg) return NULL;
    GV_CypherEngine *e = (GV_CypherEngine *)gv_calloc(1, sizeof(GV_CypherEngine));
    if (e) e->kg = kg;
    return e;
}
void cypher_destroy(GV_CypherEngine *eng) {
    if (!eng) return;
    for (size_t i = 0; i < eng->nparam; i++) { gv_free(eng->pname[i]); gv_free(eng->pval[i]); }
    gv_free(eng->pname); gv_free(eng->pval);
    for (size_t i = 0; i < eng->nidx; i++) { gv_free(eng->idx_label[i]); gv_free(eng->idx_prop[i]); }
    gv_free(eng->idx_label); gv_free(eng->idx_prop);
    gv_free(eng);
}

int cypher_set_parameter(GV_CypherEngine *eng, const char *name, const char *value) {
    if (!eng || !name || !value) return -1;
    for (size_t i = 0; i < eng->nparam; i++)
        if (strcmp(eng->pname[i], name) == 0) {
            char *v = gv_dup_cstr(value);
            if (!v) return -1;
            gv_free(eng->pval[i]); eng->pval[i] = v;
            return 0;
        }
    char *dn = gv_dup_cstr(name);
    char *dv = gv_dup_cstr(value);
    if (!dn || !dv) { gv_free(dn); gv_free(dv); return -1; }
    char **nn = (char **)gv_realloc(eng->pname, (eng->nparam + 1) * sizeof(char *));
    if (!nn) { gv_free(dn); gv_free(dv); return -1; }
    eng->pname = nn;
    char **nv = (char **)gv_realloc(eng->pval, (eng->nparam + 1) * sizeof(char *));
    if (!nv) { gv_free(dn); gv_free(dv); return -1; }
    eng->pval = nv;
    eng->pname[eng->nparam] = dn;
    eng->pval[eng->nparam] = dv;
    eng->nparam++;
    return 0;
}

static int cypher_explain(const char *query, GV_CypherResult *result) {
    static const char *const clauses[] = {
        "MATCH", "OPTIONAL", "UNWIND", "WITH", "WHERE",
        "CREATE", "MERGE", "SET", "REMOVE", "DELETE", "FOREACH",
        "RETURN", "CALL", NULL
    };
    char plan[2048];
    size_t len = 0;
#define PLAN_APPEND(s_) do { \
        size_t n_ = strlen(s_); \
        if (len + n_ < sizeof(plan)) { memcpy(plan + len, (s_), n_); len += n_; } \
    } while (0)

    const char *p = query + 7;
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    int first_clause = 1;
    for (const char *const *cl = clauses; *cl; cl++) {
        const char *hit = strcasestr(p, *cl);
        if (!hit) continue;
        if (!first_clause) PLAN_APPEND(" -> ");
        PLAN_APPEND(*cl);
        first_clause = 0;
        if (strcmp(*cl, "MATCH") == 0 || strcmp(*cl, "OPTIONAL") == 0) {
            const char *q = hit + strlen(*cl);
            const char *lbl = strchr(q, ':');
            const char *stop = strstr(q, "RETURN");
            if (lbl && (!stop || lbl < stop)) {
                PLAN_APPEND(" [label predicate -> type_index lookup]");
            } else {
                PLAN_APPEND(" [full enumeration]");
            }
        }
    }
    if (first_clause) PLAN_APPEND("(no recognized clauses)");
#undef PLAN_APPEND
    plan[len] = '\0';

    if (one_column(result, "plan", 1) != 0) return -1;
    result->column_values[0] = gv_dup_cstr(plan);
    if (result->column_values[0]) return 0;
    cypher_free_result(result);
    return -1;
}

/** @brief Append @p src rows onto @p dst (UNION), skipping rows already present unless @p all; both have as many columns. 0, or -1 on OOM. */
static int result_union_merge(GV_CypherResult *dst, const GV_CypherResult *src, int all) {
    size_t cc = dst->column_count;
    char **nv = (char **)gv_realloc(dst->column_values,
                                    ((dst->row_count + src->row_count) * cc + 1) * sizeof(char *));
    if (!nv) return -1;
    dst->column_values = nv;
    GV_InternSet set; memset(&set, 0, sizeof(set));
    CyCellsCtx ctx = { dst->column_values, cc };
    for (size_t dr = 0; !all && dr < dst->row_count; dr++)
        gv_intern(&set, gv_hash_cells(&dst->column_values[dr * cc], cc), dr, cy_cells_eq, &ctx);
    for (size_t sr = 0; sr < src->row_count; sr++) {
        char **row = &dst->column_values[dst->row_count * cc];
        for (size_t c = 0; c < cc; c++) {
            const char *v = src->column_values[sr * cc + c];
            row[c] = gv_dup_cstr(v ? v : "");
        }
        if (cy_failed()) {
            for (size_t c = 0; c < cc; c++) gv_free(row[c]);
            break;
        }
        if (!all) {
            size_t r = gv_intern(&set, gv_hash_cells(row, cc), dst->row_count, cy_cells_eq, &ctx);
            if (r != dst->row_count && r != SIZE_MAX) {
                for (size_t c = 0; c < cc; c++) gv_free(row[c]);
                continue;
            }
        }
        dst->row_count++;
    }
    gv_intern_free(&set);
    return cy_failed() ? -1 : 0;
}

/** What an index statement names. */
typedef struct { const char *name, *label, *prop[CY_MAXPROP]; size_t np; } IndexTarget;

/** @brief Read `[name] [IF [NOT] EXISTS]`; 0 or -1. */
static int parse_index_name(Lex *lx, IndexTarget *t) {
    if (cy_pk(lx)->t == T_IDENT && !cy_kw(cy_pk(lx), "for") && !cy_kw(cy_pk(lx), "on") && !cy_kw(cy_pk(lx), "if")) t->name = cy_adv(lx)->s;
    if (!cy_skip_kw(lx, "if")) return 0;
    if (cy_kw(cy_pk(lx), "not")) cy_adv(lx);
    return cy_eat_word(lx, "exists");
}

/** @brief Read `(a.x, a.y)`, or `(x, y)` without @p dotted, into the properties of @p t; 0 or -1. */
static int parse_index_props(Lex *lx, IndexTarget *t, int dotted) {
    if (cy_eat(lx, T_LP, "'('")) return -1;
    for (;;) {
        if (t->np == CY_MAXPROP) return cy_lex_fail(lx, "too many properties");
        if (dotted && (!cy_eat_name(lx, "a variable") || cy_eat(lx, T_DOT, "'.'"))) return -1;
        if (!(t->prop[t->np++] = cy_eat_name(lx, "a property"))) return -1;
        if (!cy_skip(lx, T_COMMA)) return cy_eat(lx, T_RP, "')'");
    }
}

/** @brief Read `[v]:Label` and the closing token @p close; 0 or -1. */
static int parse_index_label(Lex *lx, IndexTarget *t, Tk close, const char *what) {
    if (cy_pk(lx)->t == T_IDENT) cy_adv(lx);
    if (cy_eat(lx, T_COLON, "':'") || !(t->label = cy_eat_name(lx, "a label"))) return -1;
    return cy_eat(lx, close, what);
}

/**
 * @brief Read `ON :Label(prop, ...)`, `FOR (n:Label) ON (n.prop, ...)` or `FOR ()-[r:TYPE]-() ON (r.prop, ...)` after
 * an optional name; 0 or -1 with an error.
 */
static int parse_index_target(Lex *lx, IndexTarget *t) {
    memset(t, 0, sizeof(*t));
    if (parse_index_name(lx, t)) return -1;
    if (cy_skip_kw(lx, "on")) {
        if (cy_eat(lx, T_COLON, "':'") || !(t->label = cy_eat_name(lx, "a label"))) return -1;
        return parse_index_props(lx, t, 0);
    }
    if (cy_eat_word(lx, "for") || cy_eat(lx, T_LP, "'('")) return -1;
    if (cy_pk(lx)->t != T_RP) {
        if (parse_index_label(lx, t, T_RP, "')'")) return -1;
    } else {
        cy_adv(lx);
        if (cy_pk(lx)->t == T_ARROW_L) cy_adv(lx);
        else if (cy_eat(lx, T_DASH, "'-'")) return -1;
        if (cy_eat(lx, T_LB, "'['") || parse_index_label(lx, t, T_RB, "']'")) return -1;
        if (cy_pk(lx)->t == T_ARROW_R) cy_adv(lx);
        else if (cy_eat(lx, T_DASH, "'-'")) return -1;
        if (cy_eat(lx, T_LP, "'('") || cy_eat(lx, T_RP, "')'")) return -1;
    }
    return cy_eat_word(lx, "on") ? -1 : parse_index_props(lx, t, 1);
}

/** @brief One column of `label(prop)` texts for the property indexes, then the vector indexes. */
static int indexes_result(GV_CypherEngine *eng, GV_CypherResult *res) {
    size_t total = eng->nidx, at = 0;
    const KG_VecIndex *ix = NULL;
    memset(res, 0, sizeof(*res));
    while ((ix = kg_vindex_next_locked(eng->kg, ix))) total++;
    if (one_column(res, "index", total) != 0) return -1;
    for (; at < eng->nidx; at++) res->column_values[at] = index_text(eng, at);
    while ((ix = kg_vindex_next_locked(eng->kg, ix))) {
        KG_VecIndexInfo info;
        kg_vindex_info(ix, &info);
        size_t n = strlen(info.name) + strlen(info.label) + strlen(info.prop) + 32;
        char *s = res->column_values[at++] = (char *)gv_alloc(n);
        if (s) snprintf(s, n, "%s: %s(%s) vector %s", info.name, info.label, info.prop,
                        info.metric == GV_DISTANCE_COSINE ? "cosine" : info.metric == GV_DISTANCE_EUCLIDEAN ? "euclidean" : "dot");
    }
    if (!cy_failed()) return 0;
    cypher_free_result(res);
    return -1;
}

/** @brief Position of the property index on @p label and @p prop, or the number of indexes. */
static size_t find_index(const GV_CypherEngine *eng, const char *label, const char *prop) {
    size_t i = 0;
    while (i < eng->nidx && (strcmp(eng->idx_label[i], label) != 0 || strcmp(eng->idx_prop[i], prop) != 0)) i++;
    return i;
}

/** @brief CREATE INDEX: index entity properties, so that {prop: value} matches start from them. */
static int run_create_index(GV_CypherEngine *eng, Lex *lx) {
    IndexTarget t;
    cy_adv(lx); cy_adv(lx);
    if (parse_index_target(lx, &t) != 0) return -1;
    for (size_t k = 0; k < t.np && !cy_query()->dry; k++) {
        if (find_index(eng, t.label, t.prop[k]) < eng->nidx) continue;
        char **nl = (char **)gv_realloc(eng->idx_label, (eng->nidx + 1) * sizeof(char *));
        if (nl) eng->idx_label = nl;
        char **np = (char **)gv_realloc(eng->idx_prop, (eng->nidx + 1) * sizeof(char *));
        if (np) eng->idx_prop = np;
        char *label = gv_dup_cstr(t.label), *prop = gv_dup_cstr(t.prop[k]);
        if (cy_failed() || (strcmp(prop, "name") != 0 && kg_create_prop_index_locked(eng->kg, prop) != 0)) {
            gv_free(label);
            gv_free(prop);
            return cy_failed() ? -1 : cy_fail("CREATE INDEX: failed to build index");
        }
        eng->idx_label[eng->nidx] = label;
        eng->idx_prop[eng->nidx++] = prop;
    }
    return 0;
}

/** @brief DROP INDEX: forget the property indexes named, and drop those no other label uses. */
static int run_drop_index(GV_CypherEngine *eng, Lex *lx) {
    IndexTarget t;
    cy_adv(lx); cy_adv(lx);
    if (parse_index_target(lx, &t) != 0) return -1;
    for (size_t k = 0; k < t.np && !cy_query()->dry; k++) {
        size_t i = find_index(eng, t.label, t.prop[k]);
        if (i < eng->nidx) {
            gv_free(eng->idx_label[i]); gv_free(eng->idx_prop[i]);
            memmove(&eng->idx_label[i], &eng->idx_label[i + 1], (eng->nidx - i - 1) * sizeof(char *));
            memmove(&eng->idx_prop[i], &eng->idx_prop[i + 1], (eng->nidx - i - 1) * sizeof(char *));
            eng->nidx--;
        }
        int used = 0;
        for (i = 0; i < eng->nidx; i++) used |= strcmp(eng->idx_prop[i], t.prop[k]) == 0;
        if (!used) kg_drop_prop_index_locked(eng->kg, t.prop[k]);
    }
    return 0;
}

/** @brief CREATE VECTOR INDEX [name] [IF NOT EXISTS] FOR (n:Label) ON (n.prop) [OPTIONS {...}]. */
static int run_create_vector_index(GV_CypherEngine *eng, Lex *lx) {
    IndexTarget t;
    size_t dim = 0;
    GV_DistanceType metric = GV_DISTANCE_COSINE;
    for (int i = 0; i < 3; i++) cy_adv(lx);
    if (parse_index_target(lx, &t) != 0) return -1;
    if (t.np != 1) return cy_lex_fail(lx, "CREATE VECTOR INDEX: expected one property");
    if (cy_kw(cy_pk(lx), "options")) {
        size_t depth = 0;
        cy_adv(lx);
        if (cy_pk(lx)->t != T_LC) return cy_eat(lx, T_LC, "'{'");
        do {
            const Tok *t = cy_adv(lx);
            if (t->t == T_EOF) return cy_lex_fail(lx, "OPTIONS: expected '}'");
            depth += t->t == T_LC;
            depth -= t->t == T_RC;
            if (t->t != T_IDENT) continue;
            int dims = strcasestr(t->s, "dimensions") != NULL, similarity = strcasestr(t->s, "similarity_function") != NULL;
            if ((!dims && !similarity) || cy_eat(lx, T_COLON, "':'")) { if (lx->err[0]) return -1; continue; }
            const Tok *v = cy_adv(lx);
            double d = 0;
            if (dims && (v->t != T_NUMBER || !cy_is_num(v->s, &d) || d < 1 || d > 65536)) {
                return cy_lex_fail(lx, "OPTIONS: vector.dimensions must be 1 to 65536");
            }
            if (dims) dim = (size_t)d;
            else if (v->s && (!strcasecmp(v->s, "euclidean") || !strcasecmp(v->s, "l2"))) metric = GV_DISTANCE_EUCLIDEAN;
            else if (v->s && !strcasecmp(v->s, "dot")) metric = GV_DISTANCE_DOT_PRODUCT;
            else if (!v->s || strcasecmp(v->s, "cosine")) {
                return cy_lex_fail(lx, "OPTIONS: vector.similarity_function must be 'cosine', 'euclidean' or 'dot'");
            }
        } while (depth > 0);
    }
    if (cy_query()->dry) return 0;
    if (kg_create_vector_index_locked(eng->kg, t.name, t.label, t.prop[0], metric, dim) != 0) {
        return cy_lex_fail(lx, "CREATE VECTOR INDEX: the index could not be built, or its name or target is taken");
    }
    return 0;
}

/** @brief DROP VECTOR INDEX name [IF EXISTS]. */
static int run_drop_vector_index(GV_CypherEngine *eng, Lex *lx) {
    int lenient = 0;
    for (int i = 0; i < 3; i++) cy_adv(lx);
    const char *name = cy_eat_name(lx, "the name of an index");
    if (!name) return -1;
    if (cy_skip_kw(lx, "if")) {
        if (cy_eat_word(lx, "exists")) return -1;
        lenient = 1;
    }
    if (cy_query()->dry ? kg_vindex_named_locked(eng->kg, name) != NULL : kg_drop_vector_index_locked(eng->kg, name) == 0) return 0;
    if (lenient) return 0;
    return cy_lex_fail(lx, "DROP VECTOR INDEX: no such index");
}

/** @brief Run one part of a query: a chain of clauses, CALL { ... }, a procedure or an index statement. */
static int run_segment(GV_CypherEngine *eng, Lex *lx, GV_CypherResult *res) {
    Tok *first = cy_pk(lx);
    if (cy_kw(first, "call") && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_LC) {
        cy_adv(lx);
        cy_adv(lx);
        int rc = run(lx, res);
        if (rc != 0) return rc;
        if (cy_pk(lx)->t != T_RC) { (void)cy_lex_fail(lx, "expected '}' to close CALL subquery"); cypher_free_result(res); return -1; }
        cy_adv(lx);
        return 0;
    }
    if (cy_kw(first, "call") && is_vector_call(lx, lx->pos + 1)) return run(lx, res);
    if (cy_kw(first, "call")) return run_call(eng, lx, res);
    if ((cy_kw(first, "create") || cy_kw(first, "drop")) && lx->pos + 2 < lx->n && cy_kw(&lx->v[lx->pos + 1], "vector") &&
        cy_kw(&lx->v[lx->pos + 2], "index")) {
        memset(res, 0, sizeof(*res));
        return cy_kw(first, "create") ? run_create_vector_index(eng, lx) : run_drop_vector_index(eng, lx);
    }
    if (cy_kw(first, "create") && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "index"))
        return memset(res, 0, sizeof(*res)), run_create_index(eng, lx);
    if (cy_kw(first, "drop") && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "index"))
        return memset(res, 0, sizeof(*res)), run_drop_index(eng, lx);
    if (cy_kw(first, "show") && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "indexes")) {
        cy_adv(lx);
        cy_adv(lx);
        return indexes_result(eng, res);
    }
    if (cy_kw(first, "match") || cy_kw(first, "optional") || cy_kw(first, "create") || cy_kw(first, "merge") || cy_kw(first, "unwind") || cy_kw(first, "foreach") ||
        cy_kw(first, "with") || cy_kw(first, "return"))
        return run(lx, res);
    return cy_lex_fail(lx, "expected MATCH, OPTIONAL, CREATE, MERGE, UNWIND, WITH, RETURN, CALL, CREATE/DROP INDEX or SHOW INDEXES");
}

/** @brief Whether the token stream contains a clause that mutates the graph. */
static int cy_query_writes(const Lex *lx) {
    static const char *const wkw[] = { "create", "merge", "set", "delete", "detach",
                                       "remove", "foreach", "drop", NULL };
    for (size_t i = 0; i < lx->n; i++) {
        if (lx->v[i].t != T_IDENT || (i > 0 && lx->v[i - 1].t == T_DOT)) continue;
        for (const char *const *k = wkw; *k; k++) if (cy_kw(&lx->v[i], *k)) return 1;
    }
    return 0;
}

/** @brief Report input left after a query; 0 when there is none. */
static int check_end(GV_CypherEngine *eng, Lex *lx) {
    const Tok *t = cy_pk(lx);
    if (t->t == T_EOF) return 0;
    snprintf(eng->err, CY_ERR, "unexpected input after the query%s%.60s", t->s ? ": " : "", t->s ? t->s : "");
    return -1;
}

/** @brief Whether rows are built up over several clauses before the last one is read. */
static int has_stages(const Lex *lx) {
    size_t n = 0;
    for (size_t i = 0; i < lx->n; i++)
        n += lx->v[i].t == T_IDENT && (cy_kw(&lx->v[i], "match") || cy_kw(&lx->v[i], "unwind") || cy_kw(&lx->v[i], "call"));
    return n > 1;
}

/** @brief Read a query to its end without running it, so a mistake late in it neither changes the graph nor costs a search. */
static int check_query(GV_CypherEngine *eng, Lex *lx, CyQuery *q) {
    int rc = 0, more = 1;
    size_t parts = 0, columns = 0;
    q->dry = 1;
    while (rc == 0 && more) {
        GV_CypherResult r = {0};
        rc = run_segment(eng, lx, &r);
        if (rc == 0 && parts++ > 0 && r.column_count != columns) rc = cy_fail("UNION column count mismatch");
        columns = r.column_count;
        cypher_free_result(&r);
        more = cy_kw(cy_pk(lx), "union");
        if (more) cy_adv(lx);
        if (more && cy_kw(cy_pk(lx), "all")) cy_adv(lx);
    }
    q->dry = 0;
    if (rc == 0) rc = check_end(eng, lx);
    if (rc == 0 && cy_failed()) rc = -1;
    if (rc == 0) lx->pos = lx->depth = lx->retries = 0;
    return rc;
}

int cypher_execute(GV_CypherEngine *eng, const char *query, GV_CypherResult *result) {
    if (!eng || !query || !result) return -1;
    memset(result, 0, sizeof(*result));
    eng->err[0] = 0;

    if (strncasecmp(query, "EXPLAIN", 7) == 0 &&
        (query[7] == ' ' || query[7] == '\n' || query[7] == '\r' || query[7] == '\t')) {
        return cypher_explain(query, result);
    }

    Lex lx; memset(&lx, 0, sizeof(lx));
    if (cy_tokenize(&lx, query)) { snprintf(eng->err, CY_ERR, "%s", lx.err); cy_lex_free(&lx); return -1; }
    int writes = cy_query_writes(&lx);
    CyQuery q = {.eng = eng, .kg = eng->kg, .writes = writes, .err = eng->err, .fails = gv_alloc_failures()}, *prev = g_query;
    if (gv_arena_init(&q.mem, 4096) != 0) {
        snprintf(eng->err, CY_ERR, "out of memory");
        cy_lex_free(&lx);
        return -1;
    }
    g_query = &q;
    if (writes) kg_lock_write(eng->kg); else kg_lock_read(eng->kg);
    int rc = writes || has_stages(&lx) ? check_query(eng, &lx, &q) : 0;
    if (rc == 0) rc = run_segment(eng, &lx, result);
    else memset(result, 0, sizeof(*result));
    while (rc == 0 && cy_kw(cy_pk(&lx), "union")) {
        cy_adv(&lx);
        int all = 0;
        if (cy_kw(cy_pk(&lx), "all")) { cy_adv(&lx); all = 1; }
        GV_CypherResult r2; memset(&r2, 0, sizeof(r2));
        if (run_segment(eng, &lx, &r2) != 0) { cypher_free_result(&r2); rc = -1; break; }
        if (result->column_count != r2.column_count) rc = cy_fail("UNION column count mismatch");
        else rc = result_union_merge(result, &r2, all);
        cypher_free_result(&r2);
    }
    if (writes) kg_unlock_write(eng->kg); else kg_unlock_read(eng->kg);
    if (rc == 0 && (check_end(eng, &lx) != 0 || cy_failed())) rc = -1;
    if (rc != 0) cypher_free_result(result);
    if (cy_failed() && q.oom && !eng->err[0]) snprintf(eng->err, CY_ERR, "out of memory");
    gv_arena_fini(&q.mem);
    gv_free(q.names);
    g_query = prev;
    if (rc != 0 && lx.err[0] && !eng->err[0]) snprintf(eng->err, CY_ERR, "%s", lx.err);
    cy_lex_free(&lx);
    return rc;
}
void cypher_free_result(GV_CypherResult *result) {
    if (!result) return;
    if (result->column_names) {
        for (size_t i = 0; i < result->column_count; i++) gv_free(result->column_names[i]);
        gv_free(result->column_names);
    }
    if (result->column_values) {
        for (size_t i = 0; i < result->row_count * result->column_count; i++) gv_free(result->column_values[i]);
        gv_free(result->column_values);
    }
    memset(result, 0, sizeof(*result));
}
const char *cypher_last_error(const GV_CypherEngine *eng) { return (eng && eng->err[0]) ? eng->err : ""; }
