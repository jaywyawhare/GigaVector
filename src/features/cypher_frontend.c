/**
  * @file cypher_frontend.c
  * @brief Cypher tokenizer and clause/expression parser (split from cypher.c).
  */
#include "features/cypher.h"
#include "features/cypher_internal.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/compat.h"
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>

int cy_agg_has_pct(Agg a) { return a == AG_PCTCONT || a == AG_PCTDISC; }

int cy_is_list_pred(const char *fn) {
    return strcasecmp(fn, "any") == 0 || strcasecmp(fn, "all") == 0 || strcasecmp(fn, "none") == 0 || strcasecmp(fn, "single") == 0;
}

char *cy_dupn(const char *s, size_t n) {
    char *r = (char *)gv_alloc(n + 1);
    if (r) { memcpy(r, s, n); r[n] = 0; }
    return r;
}

int cy_lex_fail(Lex *lx, const char *what) {
    snprintf(lx->err, CY_ERR, "%s", what);
    return -1;
}

static int cy_push(Lex *lx, Tk t, const char *s, size_t n) {
    if (lx->n >= CY_MAX_TOKENS) {
        return cy_lex_fail(lx, "query too large (token limit exceeded)");
    }
    if (gv_array_reserve(&lx->v, sizeof(Tok), lx->n, &lx->cap) != 0) return -1;
    char *dup = s ? cy_dupn(s, n) : NULL;
    if (s && !dup) return -1;
    lx->v[lx->n].t = t;
    lx->v[lx->n].s = dup;
    lx->n++;
    return 0;
}
void cy_lex_free(Lex *lx) {
    if (lx->v) { for (size_t i = 0; i < lx->n; i++) gv_free(lx->v[i].s); gv_free(lx->v); }
    lx->v = NULL;
}
int cy_tokenize(Lex *lx, const char *q) {
    size_t i = 0;
    #define PUSH(...) do { \
        if (cy_push(lx, __VA_ARGS__) != 0) { \
            if (lx->err[0] == 0) (void)cy_lex_fail(lx, "out of memory tokenizing query"); \
            return -1; \
        } \
    } while (0)
    while (q[i]) {
        char c = q[i];
        if (isspace((unsigned char)c)) { i++; continue; }
        switch (c) {
            case '(': PUSH(T_LP, 0, 0); i++; continue;
            case ')': PUSH(T_RP, 0, 0); i++; continue;
            case '[': PUSH(T_LB, 0, 0); i++; continue;
            case ']': PUSH(T_RB, 0, 0); i++; continue;
            case '{': PUSH(T_LC, 0, 0); i++; continue;
            case '}': PUSH(T_RC, 0, 0); i++; continue;
            case ':': PUSH(T_COLON, 0, 0); i++; continue;
            case ',': PUSH(T_COMMA, 0, 0); i++; continue;
            case '.': PUSH(T_DOT, 0, 0); i++; continue;
            case '|': PUSH(T_PIPE, 0, 0); i++; continue;
            case '*': PUSH(T_STAR, 0, 0); i++; continue;
            case '+': PUSH(T_PLUS, 0, 0); i++; continue;
            case '/': PUSH(T_SLASH, 0, 0); i++; continue;
            case '%': PUSH(T_PERCENT, 0, 0); i++; continue;
            case '$': { size_t s = ++i; while (q[i] && (isalnum((unsigned char)q[i]) || q[i] == '_')) i++;
                        PUSH(T_PARAM, q + s, i - s); continue; }
            case ';': i++; continue;
            case '=': PUSH(T_EQ, 0, 0); i++; continue;
            case '<':
                if (q[i+1] == '-') { PUSH(T_ARROW_L, 0, 0); i += 2; continue; }
                if (q[i+1] == '>') { PUSH(T_NE, 0, 0); i += 2; continue; }
                if (q[i+1] == '=') { PUSH(T_LE, 0, 0); i += 2; continue; }
                PUSH(T_LT, 0, 0); i++; continue;
            case '>':
                if (q[i+1] == '=') { PUSH(T_GE, 0, 0); i += 2; continue; }
                PUSH(T_GT, 0, 0); i++; continue;
            case '-':
                if (q[i+1] == '>') { PUSH(T_ARROW_R, 0, 0); i += 2; continue; }
                PUSH(T_DASH, 0, 0); i++; continue;
            case '\'': case '"': {
                char qt = c; size_t s = i + 1, j = s;
                while (q[j] && q[j] != qt) j++;
                if (!q[j]) return cy_lex_fail(lx, "unterminated string");
                PUSH(T_STRING, q + s, j - s); i = j + 1; continue;
            }
            case '`': {
                size_t s = i + 1, j = s;
                while (q[j] && q[j] != '`') j++;
                if (!q[j] || j == s) return cy_lex_fail(lx, "unterminated or empty quoted name");
                PUSH(T_IDENT, q + s, j - s); i = j + 1; continue;
            }
            default: break;
        }
        if (isdigit((unsigned char)c)) {
            size_t s = i; i++;
            while (q[i] && isdigit((unsigned char)q[i])) i++;
            if (q[i] == '.' && isdigit((unsigned char)q[i + 1])) {
                i++;
                while (q[i] && isdigit((unsigned char)q[i])) i++;
            }
            PUSH(T_NUMBER, q + s, i - s); continue;
        }
        if (isalpha((unsigned char)c) || c == '_') {
            size_t s = i;
            while (q[i] && (isalnum((unsigned char)q[i]) || q[i] == '_')) i++;
            PUSH(T_IDENT, q + s, i - s); continue;
        }
        snprintf(lx->err, CY_ERR, "unexpected character '%c'", c);
        return -1;
    }
    PUSH(T_EOF, 0, 0);
    #undef PUSH
    return 0;
}
Tok *cy_pk(Lex *lx) { return &lx->v[lx->pos]; }
Tok *cy_adv(Lex *lx) { return &lx->v[lx->pos < lx->n - 1 ? lx->pos++ : lx->pos]; }
int cy_kw(const Tok *t, const char *k) { return t->t == T_IDENT && t->s && strcasecmp(t->s, k) == 0; }
int cy_skip(Lex *lx, Tk t) {
    if (cy_pk(lx)->t != t) return 0;
    cy_adv(lx);
    return 1;
}
int cy_skip_kw(Lex *lx, const char *k) {
    if (!cy_kw(cy_pk(lx), k)) return 0;
    cy_adv(lx);
    return 1;
}
int cy_eat_word(Lex *lx, const char *word) {
    if (cy_skip_kw(lx, word)) return 0;
    snprintf(lx->err, CY_ERR, "expected %s", word);
    return -1;
}
const char *cy_eat_name(Lex *lx, const char *what) {
    if (cy_pk(lx)->t == T_IDENT) return cy_adv(lx)->s;
    snprintf(lx->err, CY_ERR, "expected %s", what);
    return NULL;
}
int cy_eat(Lex *lx, Tk t, const char *w) {
    if (cy_pk(lx)->t != t) { snprintf(lx->err, CY_ERR, "expected %s", w); return -1; }
    cy_adv(lx); return 0;
}

/** @brief Free an operand from the parser; NULL is allowed. */
static void opd_drop(Opd *o) {
    cy_opd_clear(o);
    gv_free(o);
}
static void props_clear(Props *p) {
    for (size_t i = 0; i < p->np; i++) {
        gv_free(p->pk[i]);
        gv_free(p->pv[i]);
        opd_drop(p->pe[i]);
    }
}
static void node_clear(Node *n) {
    gv_free(n->var); gv_free(n->label);
    for (size_t i = 0; i < n->nlabels; i++) gv_free(n->labels[i]);
    props_clear(&n->props);
    memset(n, 0, sizeof(*n));
}
/** @brief Clear all of @p o but its left operand. */
static void opd_clear_node(Opd *o) {
    gv_free(o->var); gv_free(o->prop); gv_free(o->lit); gv_free(o->fname);
    for (size_t i = 0; i < o->nargs; i++) opd_drop(o->args[i]);
    gv_free(o->args);
    opd_drop(o->r);
    for (size_t i = 0; i < o->ncase; i++) {
        cy_expr_free(o->cw[i]);
        opd_drop(o->ct[i]);
    }
    gv_free(o->cw); gv_free(o->ct);
    opd_drop(o->celse);
    gv_free(o->lcvar);
    opd_drop(o->lclist);
    cy_expr_free(o->lcwhere);
    opd_drop(o->lcproj);
    if (o->pcpat) { cy_pattern_clear(o->pcpat); gv_free(o->pcpat); }
    cy_expr_free(o->pcwhere);
    opd_drop(o->pcproj);
    for (size_t i = 0; i < o->nmk; i++) gv_free(o->mk[i]);
    gv_free(o->mk);
}
void cy_opd_clear(Opd *o) {
    if (!o) return;
    opd_clear_node(o);
    for (Opd *l = o->l, *next; l; l = next) {
        next = l->l;
        opd_clear_node(l);
        gv_free(l);
    }
    memset(o, 0, sizeof(*o));
}
void cy_setitem_free(SetItem *s) {
    gv_free(s->var); gv_free(s->prop);
    opd_drop(s->valexpr);
    s->var = s->prop = NULL; s->valexpr = NULL;
}
static Opd opd_copy(const Opd *s);
static Expr *expr_copy(const Expr *s);

/** Deep-copy @p s into a fresh heap operand; NULL for NULL or on OOM. */
static Opd *opd_alloc_copy(const Opd *s) {
    if (!s) return NULL;
    Opd *d = (Opd *)gv_alloc(sizeof(Opd));
    if (d) *d = opd_copy(s);
    return d;
}

/** Deep-copy inline properties, unresolved. */
static void props_copy(Props *d, const Props *s) {
    for (size_t j = 0; j < s->np; j++) {
        d->pk[j] = gv_dup_cstr(s->pk[j]);
        d->pv[j] = s->pe[j] ? NULL : gv_dup_cstr(s->pv[j]);
        d->pe[j] = opd_alloc_copy(s->pe[j]);
    }
}

/** Deep-copy a pattern (every node and relationship string). */
static Pattern *cy_pattern_copy(const Pattern *s) {
    Pattern *d = (Pattern *)gv_calloc(1, sizeof(Pattern));
    if (!d) return NULL;
    d->nn = s->nn;
    for (size_t i = 0; i < s->nn; i++) {
        Node *dn = &d->node[i];
        const Node *sn = &s->node[i];
        *dn = *sn;
        dn->var = gv_dup_cstr(sn->var);
        dn->label = gv_dup_cstr(sn->label);
        for (size_t j = 0; j < sn->nlabels; j++) dn->labels[j] = gv_dup_cstr(sn->labels[j]);
        props_copy(&dn->props, &sn->props);
        if (i + 1 < s->nn) {
            Rel *dr = &d->rel[i];
            const Rel *sr = &s->rel[i];
            *dr = *sr;
            dr->var = gv_dup_cstr(sr->var);
            dr->type = gv_dup_cstr(sr->type);
            for (size_t j = 0; j < sr->ntypes; j++) dr->types[j] = gv_dup_cstr(sr->types[j]);
            props_copy(&dr->props, &sr->props);
        }
    }
    return d;
}

/** Deep-copy a boolean expression tree (NULL for NULL or on OOM). */
static Expr *expr_copy(const Expr *s) {
    if (!s) return NULL;
    Expr *d = (Expr *)gv_calloc(1, sizeof(Expr));
    if (!d) return NULL;
    d->k = s->k;
    d->op = s->op;
    d->l = expr_copy(s->l);
    d->r = expr_copy(s->r);
    d->a = opd_copy(&s->a);
    d->b = opd_copy(&s->b);
    if (s->pat) d->pat = cy_pattern_copy(s->pat);
    return d;
}

/** Deep-copy all of an operand but its left operand, including CASE branches and both comprehension forms. */
static Opd opd_copy_node(const Opd *s) {
    Opd d; memset(&d, 0, sizeof(d));
    d.k = s->k; d.binop = s->binop; d.littype = s->littype;
    d.var = gv_dup_cstr(s->var);
    d.prop = gv_dup_cstr(s->prop);
    d.lit = gv_dup_cstr(s->lit);
    d.fname = gv_dup_cstr(s->fname);
    if (s->nargs) {
        d.args = (Opd **)gv_alloc(s->nargs * sizeof(Opd *));
        if (d.args) {
            d.nargs = s->nargs;
            for (size_t i = 0; i < s->nargs; i++) d.args[i] = opd_alloc_copy(s->args[i]);
        }
    }
    if (s->nmk) {
        d.mk = (char **)gv_alloc(s->nmk * sizeof(char *));
        if (d.mk) {
            d.nmk = s->nmk;
            for (size_t i = 0; i < s->nmk; i++) d.mk[i] = gv_dup_cstr(s->mk[i]);
        }
    }
    d.r = opd_alloc_copy(s->r);
    if (s->ncase) {
        d.cw = (Expr **)gv_alloc(s->ncase * sizeof(Expr *));
        d.ct = (Opd **)gv_alloc(s->ncase * sizeof(Opd *));
        if (d.cw && d.ct) {
            d.ncase = s->ncase;
            for (size_t i = 0; i < s->ncase; i++) {
                d.cw[i] = expr_copy(s->cw[i]);
                d.ct[i] = opd_alloc_copy(s->ct[i]);
            }
        } else {
            gv_free(d.cw); gv_free(d.ct);
            d.cw = NULL; d.ct = NULL;
        }
    }
    d.celse = opd_alloc_copy(s->celse);
    d.lcvar = gv_dup_cstr(s->lcvar);
    d.lclist = opd_alloc_copy(s->lclist);
    d.lcwhere = expr_copy(s->lcwhere);
    d.lcproj = opd_alloc_copy(s->lcproj);
    if (s->pcpat) d.pcpat = cy_pattern_copy(s->pcpat);
    d.pcwhere = expr_copy(s->pcwhere);
    d.pcproj = opd_alloc_copy(s->pcproj);
    return d;
}

/** Deep-copy an operand, walking down its left operands so that a long chain needs no stack. */
static Opd opd_copy(const Opd *s) {
    Opd d = opd_copy_node(s);
    for (Opd **at = &d.l; (s = s->l) && (*at = (Opd *)gv_alloc(sizeof(Opd))); at = &(*at)->l) **at = opd_copy_node(s);
    return d;
}
void cy_expr_free(Expr *e) {
    if (!e) return;
    cy_expr_free(e->l); cy_expr_free(e->r);
    cy_opd_clear(&e->a); cy_opd_clear(&e->b);
    if (e->pat) { cy_pattern_clear(e->pat); gv_free(e->pat); }
    gv_free(e);
}

/**
 * Parse a `{ key: value, ... }` map of a node or relationship pattern. A lone
 * literal or $param is stored as text; anything else is an expression that is
 * evaluated for every input row.
 */
static int parse_props(Lex *lx, Props *p) {
    if (!cy_skip(lx, T_LC)) return 0;
    while (cy_pk(lx)->t != T_RC) {
        if (p->np >= CY_MAXPROP) return cy_lex_fail(lx, "too many properties");
        const char *name = cy_eat_name(lx, "property key");
        if (!name) return -1;
        char *key = gv_dup_cstr(name);
        if (!key) return cy_lex_fail(lx, "out of memory");
        if (cy_eat(lx, T_COLON, "':'")) { gv_free(key); return -1; }
        Tok *v = cy_pk(lx);
        Tk after = lx->pos + 1 < lx->n ? lx->v[lx->pos + 1].t : T_EOF;
        char *val = NULL;
        Opd *expr = NULL;
        if ((after == T_COMMA || after == T_RC) && (v->t == T_STRING || v->t == T_NUMBER || v->t == T_PARAM)) {
            const char *text = v->t == T_PARAM ? cy_param_lookup(v->s) : v->s;
            val = gv_dup_cstr(text ? text : "");
            cy_adv(lx);
        } else if (!(expr = cy_parse_add(lx))) {
            gv_free(key);
            return lx->err[0] ? -1 : cy_lex_fail(lx, "expected property value");
        }
        if (!val && !expr) { gv_free(key); return cy_lex_fail(lx, "out of memory"); }
        p->pk[p->np] = key;
        p->pv[p->np] = val;
        p->pe[p->np] = expr;
        p->np++;
        if (!cy_skip(lx, T_COMMA)) break;
    }
    return cy_eat(lx, T_RC, "'}'");
}
static int parse_node(Lex *lx, Node *n) {
    memset(n, 0, sizeof(*n));
    if (cy_eat(lx, T_LP, "'('")) return -1;
    if (cy_pk(lx)->t == T_IDENT) n->var = gv_dup_cstr(cy_adv(lx)->s);
    while (cy_skip(lx, T_COLON)) {
        const char *name = cy_eat_name(lx, "label");
        if (!name) { node_clear(n); return -1; }
        char *lab = gv_dup_cstr(name);
        if (!n->label) n->label = gv_dup_cstr(lab);
        if (n->nlabels < CY_MAXLABEL) n->labels[n->nlabels++] = lab; else gv_free(lab);
    }
    if (parse_props(lx, &n->props) || cy_eat(lx, T_RP, "')'")) { node_clear(n); return -1; }
    return 0;
}
static void rel_clear(Rel *r) {
    gv_free(r->var); gv_free(r->type);
    for (size_t i = 0; i < r->ntypes; i++) gv_free(r->types[i]);
    props_clear(&r->props);
    memset(r, 0, sizeof(*r));
}
static int rel_fail(Rel *r) { rel_clear(r); return -1; }
static int parse_rel(Lex *lx, Rel *r) {
    memset(r, 0, sizeof(*r));
    Tk t = cy_pk(lx)->t;
    if (t != T_DASH && t != T_ARROW_L) return 0;
    if (t == T_ARROW_L) r->dir = -1;
    cy_adv(lx);
    if (cy_pk(lx)->t == T_DASH || (t == T_DASH && cy_pk(lx)->t == T_ARROW_R)) {
        if (cy_pk(lx)->t == T_ARROW_R) r->dir = 1;
        cy_adv(lx);
        return 1;
    }
    if (cy_eat(lx, T_LB, "'['")) return rel_fail(r);
    if (cy_pk(lx)->t == T_IDENT) r->var = gv_dup_cstr(cy_adv(lx)->s);
    if (cy_skip(lx, T_COLON)) {
        const char *type = cy_eat_name(lx, "relationship type");
        if (!type) return rel_fail(r);
        r->type = gv_dup_cstr(type);
        r->types[r->ntypes++] = gv_dup_cstr(type);
        while (cy_skip(lx, T_PIPE)) {
            (void)cy_skip(lx, T_COLON);
            if (cy_pk(lx)->t == T_IDENT) { char *tt = gv_dup_cstr(cy_adv(lx)->s); if (r->ntypes < 8) r->types[r->ntypes++] = tt; else gv_free(tt); }
        }
    }
    if (cy_skip(lx, T_STAR)) {
        r->varlen = 1; r->minh = 1; r->maxh = CY_VARLEN_MAX;
        if (cy_pk(lx)->t == T_NUMBER) { r->minh = (int)strtol(cy_adv(lx)->s, NULL, 10); r->maxh = r->minh; }
        if (cy_pk(lx)->t == T_DOT && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_DOT) {
            cy_adv(lx); cy_adv(lx);
            r->maxh = CY_VARLEN_MAX;
            if (cy_pk(lx)->t == T_NUMBER) r->maxh = (int)strtol(cy_adv(lx)->s, NULL, 10);
        }
        if (r->maxh > CY_VARLEN_MAX) r->maxh = CY_VARLEN_MAX;
        if (r->minh < 0) r->minh = 0;
    }
    if (parse_props(lx, &r->props) || cy_eat(lx, T_RB, "']'")) return rel_fail(r);
    if (r->dir == -1) { if (cy_eat(lx, T_DASH, "'-'")) return rel_fail(r); }
    else if (cy_skip(lx, T_ARROW_R)) r->dir = 1;
    else if (!cy_skip(lx, T_DASH)) { (void)cy_lex_fail(lx, "expected '->' or '-'"); return rel_fail(r); }
    return 1;
}
/** @brief Go one level deeper; 0, or -1 with the error @p what. */
static int enter(Lex *lx, const char *what) {
    if (lx->depth >= CY_MAX_RECURSION_DEPTH) return cy_lex_fail(lx, what);
    lx->depth++;
    return 0;
}
static int parse_pattern_body(Lex *lx, Pattern *p);
int cy_parse_pattern(Lex *lx, Pattern *p) {
    memset(p, 0, sizeof(*p));
    if (enter(lx, "pattern nesting too deep")) return -1;
    int rc = parse_pattern_body(lx, p);
    lx->depth--;
    return rc;
}
static int parse_pattern_body(Lex *lx, Pattern *p) {
    if (parse_node(lx, &p->node[0])) return -1;
    p->nn = 1;
    for (;;) {
        Rel r;
        int hr = parse_rel(lx, &r);
        if (hr < 0) return -1;
        if (hr == 0) break;
        if (p->nn >= CY_MAXNODE) { (void)cy_lex_fail(lx, "pattern too long"); rel_clear(&r); return -1; }
        p->rel[p->nn - 1] = r;
        if (parse_node(lx, &p->node[p->nn])) { rel_clear(&p->rel[p->nn - 1]); return -1; }
        p->nn++;
    }
    return 0;
}
void cy_pattern_clear(Pattern *p) {
    for (size_t i = 0; i < p->nn; i++) {
        node_clear(&p->node[i]);
        if (i + 1 < p->nn) rel_clear(&p->rel[i]);
    }
    memset(p, 0, sizeof(*p));
}

static int no_memory(Lex *lx) {
    return lx->err[0] ? -1 : cy_lex_fail(lx, "out of memory");
}

/** @brief A new operand of kind @p k over @p l and @p r, which it owns; on failure they are freed and NULL is returned. */
static Opd *opd_new(Lex *lx, OpdK k, Opd *l, Opd *r) {
    Opd *o = (Opd *)gv_calloc(1, sizeof(Opd));
    if (o) { o->k = k; o->l = l; o->r = r; return o; }
    (void)no_memory(lx);
    opd_drop(l);
    opd_drop(r);
    return NULL;
}

/** @brief A new condition of kind @p k over @p l and @p r, like opd_new(). */
static Expr *expr_new(Lex *lx, ExK k, Expr *l, Expr *r) {
    Expr *e = (Expr *)gv_calloc(1, sizeof(Expr));
    if (e) { e->k = k; e->l = l; e->r = r; return e; }
    (void)no_memory(lx);
    cy_expr_free(l);
    cy_expr_free(r);
    return NULL;
}

/** @brief Append @p a, which may be NULL after an error, to the arguments of @p o; 0, or -1 with @p a freed. */
static int opd_add_arg(Lex *lx, Opd *o, Opd *a) {
    Opd **t = a ? (Opd **)gv_realloc(o->args, (o->nargs + 1) * sizeof(Opd *)) : NULL;
    if (!t) { if (a) (void)no_memory(lx); opd_drop(a); return -1; }
    o->args = t;
    o->args[o->nargs++] = a;
    return 0;
}

static Opd *parse_atom(Lex *lx);
static Opd *parse_unary(Lex *lx);
static Expr *parse_cmp(Lex *lx);
static Opd *parse_primary(Lex *lx) {
    Opd *o = parse_atom(lx);
    while (o && cy_skip(lx, T_LB)) {
        Opd *idx = cy_parse_add(lx);
        if (!idx || cy_eat(lx, T_RB, "']'")) { opd_drop(o); opd_drop(idx); return NULL; }
        o = opd_new(lx, OPD_INDEX, o, idx);
    }
    return o;
}

int cy_parse_where(Lex *lx, Expr **out) {
    if (!cy_skip_kw(lx, "where")) return 0;
    *out = cy_parse_or(lx);
    return *out ? 0 : -1;
}

/** @brief Parse `a, b, ...` up to @p close into the arguments of @p o; 0 or -1. */
static int parse_args(Lex *lx, Opd *o, Tk close, const char *what) {
    while (cy_pk(lx)->t != close && cy_pk(lx)->t != T_EOF) {
        if (opd_add_arg(lx, o, cy_parse_add(lx))) return -1;
        if (!cy_skip(lx, T_COMMA)) break;
    }
    return cy_eat(lx, close, what);
}

/** @brief Whether `name IN` comes next. */
static int at_loop_var(const Lex *lx) {
    return lx->v[lx->pos].t == T_IDENT && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "in");
}

/** @brief Parse `var IN list [WHERE condition]` into @p o; 0 or -1. */
static int parse_loop(Lex *lx, Opd *o) {
    o->lcvar = gv_dup_cstr(cy_adv(lx)->s);
    cy_adv(lx);
    o->lclist = cy_parse_add(lx);
    return o->lclist ? cy_parse_where(lx, &o->lcwhere) : -1;
}

/** @brief Parse what follows '[': a list, or a list or pattern comprehension; 0 or -1. */
static int parse_bracket(Lex *lx, Opd *o) {
    if (cy_pk(lx)->t == T_LP) {
        o->k = OPD_PATCOMP;
        o->pcpat = (Pattern *)gv_calloc(1, sizeof(Pattern));
        if (!o->pcpat || cy_parse_pattern(lx, o->pcpat) || cy_parse_where(lx, &o->pcwhere) || cy_eat(lx, T_PIPE, "'|'")) return -1;
        o->pcproj = cy_parse_add(lx);
        return o->pcproj ? cy_eat(lx, T_RB, "']'") : -1;
    }
    if (at_loop_var(lx)) {
        o->k = OPD_LISTCOMP;
        if (parse_loop(lx, o) || cy_eat(lx, T_PIPE, "'|'")) return -1;
        o->lcproj = cy_parse_add(lx);
        return o->lcproj ? cy_eat(lx, T_RB, "']'") : -1;
    }
    o->k = OPD_LIST;
    return parse_args(lx, o, T_RB, "']'");
}

/** @brief Parse the entries of a map after '{'; 0 or -1. */
static int parse_map(Lex *lx, Opd *o) {
    o->k = OPD_MAP;
    while (cy_pk(lx)->t != T_RC && cy_pk(lx)->t != T_EOF) {
        if (cy_pk(lx)->t != T_IDENT && cy_pk(lx)->t != T_STRING) return cy_lex_fail(lx, "expected map key");
        char **mk = (char **)gv_realloc(o->mk, (o->nmk + 1) * sizeof(char *));
        if (!mk) return no_memory(lx);
        o->mk = mk;
        o->mk[o->nmk++] = gv_dup_cstr(cy_adv(lx)->s);
        if (cy_eat(lx, T_COLON, "':'") || opd_add_arg(lx, o, cy_parse_add(lx))) return -1;
        if (!cy_skip(lx, T_COMMA)) break;
    }
    return cy_eat(lx, T_RC, "'}'");
}

/** @brief Parse the rest of CASE [subject] WHEN ... THEN ... [ELSE ...] END; 0 or -1. */
static int parse_case(Lex *lx, Opd *o) {
    Opd *subject = NULL, *then = NULL;
    Expr *cond = NULL;
    o->k = OPD_CASE;
    if (!cy_kw(cy_pk(lx), "when") && !(subject = cy_parse_add(lx))) return -1;
    while (cy_skip_kw(lx, "when")) {
        if (subject) {
            Opd *val = cy_parse_add(lx);
            cond = val ? expr_new(lx, EX_CMP, NULL, NULL) : NULL;
            if (cond) {
                cond->op = C_EQ;
                cond->a = opd_copy(subject);
                cond->b = *val;
                gv_free(val);
            } else opd_drop(val);
        } else cond = cy_parse_or(lx);
        if (!cond || cy_eat_word(lx, "THEN") || !(then = cy_parse_add(lx))) goto fail;
        Expr **cw = (Expr **)gv_realloc(o->cw, (o->ncase + 1) * sizeof(Expr *));
        if (cw) o->cw = cw;
        Opd **ct = (Opd **)gv_realloc(o->ct, (o->ncase + 1) * sizeof(Opd *));
        if (ct) o->ct = ct;
        if (!cw || !ct) { (void)no_memory(lx); goto fail; }
        o->cw[o->ncase] = cond;
        o->ct[o->ncase++] = then;
        cond = NULL;
        then = NULL;
    }
    if (cy_skip_kw(lx, "else") && !(o->celse = cy_parse_add(lx))) goto fail;
    opd_drop(subject);
    return cy_eat_word(lx, "END");
fail:
    cy_expr_free(cond);
    opd_drop(then);
    opd_drop(subject);
    return -1;
}

/** @brief Parse a function call at its name; 0 or -1. */
static int parse_call(Lex *lx, Opd *o) {
    char *fn = gv_dup_cstr(cy_adv(lx)->s);
    cy_adv(lx);
    if (!fn) return no_memory(lx);
    o->k = OPD_FUNC;
    o->fname = fn;
    if (cy_pk(lx)->t == T_IDENT) {
        if (strcasecmp(fn, "type") == 0 && lx->v[lx->pos + 1].t == T_RP) {
            o->k = OPD_TYPE;
            o->fname = NULL;
            gv_free(fn);
            o->var = gv_dup_cstr(cy_adv(lx)->s);
            cy_adv(lx);
            return 0;
        }
        if (strcasecmp(fn, "reduce") == 0) {
            o->var = gv_dup_cstr(cy_adv(lx)->s);
            if (cy_eat(lx, T_EQ, "'=' in reduce") || !(o->l = cy_parse_add(lx)) || cy_eat(lx, T_COMMA, "',' in reduce")) return -1;
            const char *loop = cy_eat_name(lx, "loop var in reduce");
            if (!loop) return -1;
            o->lcvar = gv_dup_cstr(loop);
            if (!cy_skip_kw(lx, "in")) return cy_lex_fail(lx, "expected IN in reduce");
            if (!(o->lclist = cy_parse_add(lx)) || cy_eat(lx, T_PIPE, "'|' in reduce") || !(o->lcproj = cy_parse_add(lx))) return -1;
            return cy_eat(lx, T_RP, "')'");
        }
        if (cy_is_list_pred(fn) && at_loop_var(lx)) return parse_loop(lx, o) ? -1 : cy_eat(lx, T_RP, "')'");
    }
    (void)cy_skip(lx, T_STAR);
    return parse_args(lx, o, T_RP, "')'");
}

/** @brief Parse `var` or `var.property`; 0 or -1. */
static int parse_var(Lex *lx, Opd *o) {
    const char *name = cy_eat_name(lx, "operand");
    if (!name) return -1;
    if (!(o->var = gv_dup_cstr(name))) return no_memory(lx);
    if (!cy_skip(lx, T_DOT)) return 0;
    if (!(name = cy_eat_name(lx, "property"))) return -1;
    o->k = OPD_PROP;
    return (o->prop = gv_dup_cstr(name)) ? 0 : no_memory(lx);
}

static Opd *parse_atom_impl(Lex *lx) {
    const Tok *t = cy_pk(lx);
    if (cy_skip(lx, T_LP)) {
        Opd *inner = cy_parse_add(lx);
        if (inner && cy_eat(lx, T_RP, "')'") == 0) return inner;
        opd_drop(inner);
        return NULL;
    }
    Opd *o = opd_new(lx, OPD_VAR, NULL, NULL);
    if (!o) return NULL;
    int rc = 0;
    if (t->t == T_STRING || t->t == T_NUMBER) {
        o->k = OPD_LIT;
        o->littype = t->t == T_STRING ? 0 : strchr(t->s, '.') ? 2 : 1;
        o->lit = gv_dup_cstr(cy_adv(lx)->s);
    } else if (cy_kw(t, "true") || cy_kw(t, "false") || cy_kw(t, "null")) {
        o->k = OPD_LIT;
        o->littype = cy_kw(t, "null") ? 4 : 3;
        o->lit = gv_dup_cstr(o->littype == 4 ? "" : cy_kw(t, "true") ? "1" : "0");
        cy_adv(lx);
    } else if (t->t == T_PARAM) {
        o->k = OPD_PARAM;
        o->var = gv_dup_cstr(cy_adv(lx)->s);
    } else if (cy_skip(lx, T_LB)) rc = parse_bracket(lx, o);
    else if (cy_skip(lx, T_LC)) rc = parse_map(lx, o);
    else if (cy_skip_kw(lx, "case")) rc = parse_case(lx, o);
    else if (t->t == T_IDENT && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_LP) rc = parse_call(lx, o);
    else rc = parse_var(lx, o);
    if (rc == 0) return o;
    opd_drop(o);
    return NULL;
}
static Opd *parse_atom(Lex *lx) {
    if (enter(lx, "expression nesting too deep")) return NULL;
    Opd *o = parse_atom_impl(lx);
    lx->depth--;
    return o;
}
static Opd *parse_unary_impl(Lex *lx) {
    if (cy_skip(lx, T_DASH)) {
        Opd *inner = parse_unary(lx);
        return inner ? opd_new(lx, OPD_NEG, inner, NULL) : NULL;
    }
    return parse_primary(lx);
}
static Opd *parse_unary(Lex *lx) {
    if (enter(lx, "expression nesting too deep")) return NULL;
    Opd *o = parse_unary_impl(lx);
    lx->depth--;
    return o;
}
static Opd *parse_mul(Lex *lx) {
    Opd *l = parse_unary(lx);
    while (l && (cy_pk(lx)->t == T_STAR || cy_pk(lx)->t == T_SLASH || cy_pk(lx)->t == T_PERCENT)) {
        char op = cy_pk(lx)->t == T_STAR ? '*' : cy_pk(lx)->t == T_SLASH ? '/' : '%';
        cy_adv(lx);
        Opd *r = parse_unary(lx);
        if (!r) { opd_drop(l); return NULL; }
        l = opd_new(lx, OPD_BIN, l, r);
        if (l) l->binop = op;
    }
    return l;
}
Opd *cy_parse_add(Lex *lx) {
    Opd *l = parse_mul(lx);
    while (l && (cy_pk(lx)->t == T_PLUS || cy_pk(lx)->t == T_DASH)) {
        char op = cy_pk(lx)->t == T_PLUS ? '+' : '-';
        cy_adv(lx);
        Opd *r = parse_mul(lx);
        if (!r) { opd_drop(l); return NULL; }
        l = opd_new(lx, OPD_BIN, l, r);
        if (l) l->binop = op;
    }
    return l;
}
int cy_parse_operand(Lex *lx, Opd *o) {
    memset(o, 0, sizeof(*o));
    Opd *e = cy_parse_add(lx);
    if (!e) return -1;
    *o = *e; gv_free(e);
    return 0;
}

/** Whether a relationship pattern, not arithmetic, follows the parenthesis that opens at the current token. */
static int starts_pattern(const Lex *lx) {
    size_t i = lx->pos, depth = 0;
    do {
        if (lx->v[i].t == T_LP) depth++;
        else if (lx->v[i].t == T_RP) depth--;
        else if (lx->v[i].t == T_EOF) return 0;
        i++;
    } while (depth > 0);
    Tk a = lx->v[i].t, b = a == T_EOF ? T_EOF : lx->v[i + 1].t;
    return (a == T_DASH || a == T_ARROW_L) && (b == T_LB || b == T_DASH || (a == T_DASH && b == T_ARROW_R));
}

/** Whether token @p t continues a value expression or comparison after a closing parenthesis. */
static int continues_value(const Tok *t) {
    switch (t->t) {
        case T_PLUS: case T_DASH: case T_STAR: case T_SLASH: case T_PERCENT: case T_LB:
        case T_EQ: case T_NE: case T_LT: case T_GT: case T_LE: case T_GE: return 1;
        default: return cy_kw(t, "in") || cy_kw(t, "is") || cy_kw(t, "contains") || cy_kw(t, "starts") || cy_kw(t, "ends");
    }
}

/** EXISTS over the pattern at the current token, which @p close ends unless it is T_EOF. */
static Expr *parse_exists(Lex *lx, Tk close) {
    Expr *e = expr_new(lx, EX_EXISTS, NULL, NULL);
    if (!e) return NULL;
    e->pat = (Pattern *)gv_calloc(1, sizeof(Pattern));
    if (!e->pat || cy_parse_pattern(lx, e->pat) || (close == T_RC && cy_parse_where(lx, &e->r)) || (close != T_EOF && cy_eat(lx, close, "end of EXISTS"))) { cy_expr_free(e); return NULL; }
    return e;
}

static Expr *parse_cmp_impl(Lex *lx) {
    if (cy_pk(lx)->t == T_LP) {
        if (starts_pattern(lx)) return parse_exists(lx, T_EOF);
        size_t from = lx->pos;
        cy_adv(lx);
        Expr *e = cy_parse_or(lx);
        if (e && cy_pk(lx)->t == T_RP && !continues_value(&lx->v[lx->pos + 1])) { cy_adv(lx); return e; }
        cy_expr_free(e);
        if (++lx->retries > CY_MAX_RETRIES) {
            if (!lx->err[0]) (void)cy_lex_fail(lx, "too many parenthesised values");
            return NULL;
        }
        lx->pos = from;
        lx->err[0] = 0;
    }
    if (cy_skip_kw(lx, "not")) {
        Expr *c = parse_cmp(lx);
        return c ? expr_new(lx, EX_NOT, c, NULL) : NULL;
    }
    if (cy_kw(cy_pk(lx), "exists") && (lx->v[lx->pos + 1].t == T_LC || lx->v[lx->pos + 1].t == T_LP)) {
        Tk close = lx->v[lx->pos + 1].t == T_LC ? T_RC : T_RP;
        cy_adv(lx);
        cy_adv(lx);
        if (close == T_RP && cy_pk(lx)->t != T_LP) {
            Expr *has = expr_new(lx, EX_CMP, NULL, NULL);
            if (!has) return NULL;
            has->op = C_ISNOTNULL;
            if (cy_parse_operand(lx, &has->a) || cy_eat(lx, T_RP, "')'")) { cy_expr_free(has); return NULL; }
            return has;
        }
        if (close == T_RC) (void)cy_skip_kw(lx, "match");
        return parse_exists(lx, close);
    }
    Expr *e = expr_new(lx, EX_CMP, NULL, NULL);
    if (!e) return NULL;
    if (cy_parse_operand(lx, &e->a)) goto fail;
    const Tok *op = cy_pk(lx);
    if (op->t == T_COLON && e->a.k == OPD_VAR) {
        cy_adv(lx);
        const char *label = cy_eat_name(lx, "label");
        if (!label) goto fail;
        Opd *var = (Opd *)gv_alloc(sizeof(Opd));
        Opd **args = (Opd **)gv_alloc(sizeof(Opd *));
        if (!var || !args) { gv_free(var); gv_free(args); goto fail; }
        *var = e->a;
        args[0] = var;
        e->a = (Opd){.k = OPD_FUNC, .fname = gv_dup_cstr("labels"), .args = args, .nargs = 1};
        e->b = (Opd){.k = OPD_LIT, .lit = gv_dup_cstr(label)};
        e->op = C_EQ;
        if (!e->a.fname || !e->b.lit) goto fail;
        return e;
    }
    if (cy_skip_kw(lx, "is")) {
        e->op = cy_skip_kw(lx, "not") ? C_ISNOTNULL : C_ISNULL;
        if (cy_eat_word(lx, "NULL")) goto fail;
        return e;
    }
    if      (cy_skip(lx, T_EQ)) e->op = C_EQ;
    else if (cy_skip(lx, T_NE)) e->op = C_NE;
    else if (cy_skip(lx, T_LT)) e->op = C_LT;
    else if (cy_skip(lx, T_GT)) e->op = C_GT;
    else if (cy_skip(lx, T_LE)) e->op = C_LE;
    else if (cy_skip(lx, T_GE)) e->op = C_GE;
    else if (cy_skip_kw(lx, "in")) e->op = C_IN;
    else if (cy_skip_kw(lx, "contains")) e->op = C_CONTAINS;
    else if (cy_kw(op, "starts") || cy_kw(op, "ends")) {
        e->op = cy_kw(op, "starts") ? C_STARTS : C_ENDS;
        cy_adv(lx);
        if (cy_eat_word(lx, "WITH")) goto fail;
    } else { e->op = C_TRUTHY; return e; }
    if (cy_parse_operand(lx, &e->b)) goto fail;
    return e;
fail:
    cy_expr_free(e);
    return NULL;
}
static Expr *parse_cmp(Lex *lx) {
    if (enter(lx, "expression nesting too deep")) return NULL;
    Expr *e = parse_cmp_impl(lx);
    lx->depth--;
    return e;
}
/** Chain of @p next joined by keyword @p word into nodes of the associative kind @p k, as a tree no deeper than its length needs. */
static Expr *parse_chain(Lex *lx, const char *word, ExK k, Expr *(*next)(Lex *)) {
    Expr *part[CY_CHAIN_PARTS], *e;
    size_t n = 0, count = 0;
    for (;;) {
        e = next(lx);
        for (size_t c = ++count; e && c % 2 == 0; c /= 2) e = expr_new(lx, k, part[--n], e);
        if (!e || !cy_skip_kw(lx, word)) break;
        part[n++] = e;
    }
    while (n > 0) {
        if (e) e = expr_new(lx, k, part[--n], e);
        else cy_expr_free(part[--n]);
    }
    return e;
}
static Expr *parse_and(Lex *lx) { return parse_chain(lx, "and", EX_AND, parse_cmp); }
static Expr *parse_xor(Lex *lx) { return parse_chain(lx, "xor", EX_XOR, parse_and); }
Expr *cy_parse_or(Lex *lx) { return parse_chain(lx, "or", EX_OR, parse_xor); }

/** Fill @p o from a value or a boolean expression such as `a.age > 5`. */
int cy_parse_value(Lex *lx, Opd *o) {
    size_t from = lx->pos;
    if (!cy_kw(cy_pk(lx), "not") && cy_parse_operand(lx, o) == 0) {
        const Tok *t = cy_pk(lx);
        if (!continues_value(t) && t->t != T_COLON && !cy_kw(t, "and") && !cy_kw(t, "or") && !cy_kw(t, "xor") &&
            t->t != T_ARROW_L && t->t != T_ARROW_R) return 0;
        cy_opd_clear(o);
    }
    char err[CY_ERR];
    memcpy(err, lx->err, CY_ERR);
    size_t reached = lx->pos;
    lx->pos = from;
    lx->err[0] = 0;
    Expr *e = cy_parse_or(lx);
    if (!e) {
        if (err[0] && reached >= lx->pos) memcpy(lx->err, err, CY_ERR);
        return -1;
    }
    *o = (Opd){.k = OPD_PRED, .lcwhere = e};
    return 0;
}
