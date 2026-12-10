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
#include <math.h>



int cy_agg_has_pct(Agg a) { return a == AG_PCTCONT || a == AG_PCTDISC; }

static char *sdup(const char *s, size_t n) {
    char *r = (char *)gv_alloc(n + 1);
    if (r) { memcpy(r, s, n); r[n] = 0; }
    return r;
}
int cy_push(Lex *lx, Tk t, const char *s, size_t n) {
    if (lx->n >= CY_MAX_TOKENS) {
        snprintf(lx->err, CY_ERR, "query too large (token limit exceeded)");
        return -1;
    }
    if (lx->n == lx->cap) {
        size_t nc = lx->cap ? lx->cap * 2 : 64;
        Tok *nv = (Tok *)gv_realloc(lx->v, nc * sizeof(Tok));
        if (!nv) return -1;
        lx->v = nv; lx->cap = nc;
    }
    char *dup = (s && n) ? sdup(s, n) : NULL;
    if (s && n && !dup) return -1;  /* OOM building token text - abort tokenize */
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
            if (lx->err[0] == 0) snprintf(lx->err, CY_ERR, "out of memory tokenizing query"); \
            return -1; \
        } \
    } while (0)
    while (q[i]) {
        char c = q[i];
        if (isspace((unsigned char)c)) { i++; continue; }
        if (lx->n >= CY_MAX_TOKENS) { snprintf(lx->err, CY_ERR, "query too large (token limit exceeded)"); return -1; }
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
                if (!q[j]) { snprintf(lx->err, CY_ERR, "unterminated string"); return -1; }
                PUSH(T_STRING, q + s, j - s); i = j + 1; continue;
            }
            default: break;
        }
        if (isdigit((unsigned char)c)) {
            size_t s = i; i++;
            while (q[i] && isdigit((unsigned char)q[i])) i++;
            if (q[i] == '.' && isdigit((unsigned char)q[i + 1])) { /* decimal, not ".." */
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
int cy_eat(Lex *lx, Tk t, const char *w) {
    if (cy_pk(lx)->t != t) { snprintf(lx->err, CY_ERR, "expected %s", w); return -1; }
    cy_adv(lx); return 0;
}

/* parser */

static void node_clear(Node *n) {
    gv_free(n->var); gv_free(n->label);
    for (size_t i = 0; i < n->nlabels; i++) gv_free(n->labels[i]);
    for (size_t i = 0; i < n->np; i++) { gv_free(n->pk[i]); gv_free(n->pv[i]); }
    memset(n, 0, sizeof(*n));
}
void cy_expr_free(Expr *e);
void cy_opd_clear(Opd *o) {
    if (!o) return;
    gv_free(o->var); gv_free(o->prop); gv_free(o->lit); gv_free(o->fname);
    for (size_t i = 0; i < o->nargs; i++) { cy_opd_clear(o->args[i]); gv_free(o->args[i]); }
    gv_free(o->args);
    if (o->l) { cy_opd_clear(o->l); gv_free(o->l); }
    if (o->r) { cy_opd_clear(o->r); gv_free(o->r); }
    for (size_t i = 0; i < o->ncase; i++) {
        cy_expr_free(o->cw[i]);
        cy_opd_clear(o->ct[i]); gv_free(o->ct[i]);
    }
    gv_free(o->cw); gv_free(o->ct);
    if (o->celse) { cy_opd_clear(o->celse); gv_free(o->celse); }
    gv_free(o->lcvar);
    if (o->lclist) { cy_opd_clear(o->lclist); gv_free(o->lclist); }
    if (o->lcwhere) cy_expr_free(o->lcwhere);
    if (o->lcproj) { cy_opd_clear(o->lcproj); gv_free(o->lcproj); }
    if (o->pcpat) { cy_pattern_clear(o->pcpat); gv_free(o->pcpat); }
    if (o->pcwhere) cy_expr_free(o->pcwhere);
    if (o->pcproj) { cy_opd_clear(o->pcproj); gv_free(o->pcproj); }
    for (size_t i = 0; i < o->nmk; i++) gv_free(o->mk[i]);
    gv_free(o->mk);
    memset(o, 0, sizeof(*o));
}
void cy_setitem_free(SetItem *s) {
    gv_free(s->var); gv_free(s->prop);
    if (s->valexpr) { cy_opd_clear(s->valexpr); gv_free(s->valexpr); }
    s->var = s->prop = NULL; s->valexpr = NULL;
}
static Opd opd_copy(const Opd *s);
static Expr *expr_copy(const Expr *s);

/** Duplicate @p s, or return NULL for NULL. */
static char *dup_or_null(const char *s) { return s ? gv_dup_cstr(s) : NULL; }

/** Deep-copy @p s into a fresh heap operand (NULL on OOM). */
static Opd *opd_alloc_copy(const Opd *s) {
    Opd *d = (Opd *)gv_alloc(sizeof(Opd));
    if (d) *d = opd_copy(s);
    return d;
}

/** Deep-copy a pattern (every node and relationship string). */
static Pattern *pattern_copy(const Pattern *s) {
    Pattern *d = (Pattern *)gv_calloc(1, sizeof(Pattern));
    if (!d) return NULL;
    d->nn = s->nn;
    for (size_t i = 0; i < s->nn; i++) {
        Node *dn = &d->node[i];
        const Node *sn = &s->node[i];
        *dn = *sn;
        dn->var = dup_or_null(sn->var);
        dn->label = dup_or_null(sn->label);
        for (size_t j = 0; j < sn->nlabels; j++) dn->labels[j] = dup_or_null(sn->labels[j]);
        for (size_t j = 0; j < sn->np; j++) { dn->pk[j] = dup_or_null(sn->pk[j]); dn->pv[j] = dup_or_null(sn->pv[j]); }
        if (i + 1 < s->nn) {
            Rel *dr = &d->rel[i];
            const Rel *sr = &s->rel[i];
            *dr = *sr;
            dr->var = dup_or_null(sr->var);
            dr->type = dup_or_null(sr->type);
            for (size_t j = 0; j < sr->ntypes; j++) dr->types[j] = dup_or_null(sr->types[j]);
            for (size_t j = 0; j < sr->np; j++) { dr->pk[j] = dup_or_null(sr->pk[j]); dr->pv[j] = dup_or_null(sr->pv[j]); }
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
    if (s->nin) {
        d->inlist = (char **)gv_alloc(s->nin * sizeof(char *));
        if (d->inlist) {
            d->nin = s->nin;
            for (size_t i = 0; i < s->nin; i++) d->inlist[i] = dup_or_null(s->inlist[i]);
        }
    }
    if (s->pat) d->pat = pattern_copy(s->pat);
    return d;
}

/** Deep-copy an operand, including CASE branches and both comprehension forms. */
static Opd opd_copy(const Opd *s) {
    Opd d; memset(&d, 0, sizeof(d));
    d.k = s->k; d.binop = s->binop; d.littype = s->littype;
    d.var = dup_or_null(s->var);
    d.prop = dup_or_null(s->prop);
    d.lit = dup_or_null(s->lit);
    d.fname = dup_or_null(s->fname);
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
            for (size_t i = 0; i < s->nmk; i++) d.mk[i] = dup_or_null(s->mk[i]);
        }
    }
    if (s->l) d.l = opd_alloc_copy(s->l);
    if (s->r) d.r = opd_alloc_copy(s->r);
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
    if (s->celse) d.celse = opd_alloc_copy(s->celse);
    d.lcvar = dup_or_null(s->lcvar);
    if (s->lclist) d.lclist = opd_alloc_copy(s->lclist);
    if (s->lcwhere) d.lcwhere = expr_copy(s->lcwhere);
    if (s->lcproj) d.lcproj = opd_alloc_copy(s->lcproj);
    if (s->pcpat) d.pcpat = pattern_copy(s->pcpat);
    if (s->pcwhere) d.pcwhere = expr_copy(s->pcwhere);
    if (s->pcproj) d.pcproj = opd_alloc_copy(s->pcproj);
    return d;
}
void cy_expr_free(Expr *e) {
    if (!e) return;
    cy_expr_free(e->l); cy_expr_free(e->r);
    cy_opd_clear(&e->a); cy_opd_clear(&e->b);
    for (size_t i = 0; i < e->nin; i++) gv_free(e->inlist[i]);
    gv_free(e->inlist);
    if (e->pat) { cy_pattern_clear(e->pat); gv_free(e->pat); }
    gv_free(e);
}

/* Parse a `{ key: value, ... }` map into parallel key/value arrays. Shared by
 * node and relationship patterns. Values may be string/number literals, $params
 * (substituted now), or bare identifiers (a '\x04'-tagged variable reference
 * resolved at CREATE time, e.g. a FOREACH loop var). */
static int parse_kv_props(Lex *lx, char **keys, char **vals, size_t *np, size_t cap) {
    if (cy_pk(lx)->t != T_LC) return 0;
    cy_adv(lx);
    while (cy_pk(lx)->t != T_RC) {
        if (*np >= cap) { snprintf(lx->err, CY_ERR, "too many properties"); return -1; }
        if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected property key"); return -1; }
        char *key = gv_dup_cstr(cy_adv(lx)->s);
        if (!key) { snprintf(lx->err, CY_ERR, "out of memory"); return -1; }
        if (cy_eat(lx, T_COLON, "':'")) { gv_free(key); return -1; }
        Tok *v = cy_pk(lx);
        char *val = NULL;
        if (v->t == T_STRING || v->t == T_NUMBER) val = gv_dup_cstr(cy_adv(lx)->s);
        else if (v->t == T_PARAM) { const char *pv = cy_param_lookup(v->s); val = gv_dup_cstr(pv ? pv : ""); cy_adv(lx); }
        else if (v->t == T_IDENT) { /* variable reference (resolved at CREATE time), e.g. FOREACH loop var */
            char *nm = cy_adv(lx)->s; size_t l = strlen(nm);
            val = (char *)gv_alloc(l + 2);
            if (val) { val[0] = '\x04'; memcpy(val + 1, nm, l + 1); }
        }
        else { gv_free(key); snprintf(lx->err, CY_ERR, "expected property value"); return -1; }
        if (!val) { gv_free(key); snprintf(lx->err, CY_ERR, "out of memory"); return -1; }
        /* Commit key+value together only once both allocations succeed. */
        keys[*np] = key;
        vals[*np] = val;
        (*np)++;
        if (cy_pk(lx)->t == T_COMMA) cy_adv(lx); else break;
    }
    return cy_eat(lx, T_RC, "'}'");
}
static int parse_props(Lex *lx, Node *n) {
    return parse_kv_props(lx, n->pk, n->pv, &n->np, CY_MAXPROP);
}
static int parse_node(Lex *lx, Node *n) {
    memset(n, 0, sizeof(*n));
    if (cy_eat(lx, T_LP, "'('")) return -1;
    if (cy_pk(lx)->t == T_IDENT) n->var = gv_dup_cstr(cy_adv(lx)->s);
    while (cy_pk(lx)->t == T_COLON) { cy_adv(lx);
        if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected label"); node_clear(n); return -1; }
        /* first label -> n->label (fast type index); all labels -> n->labels[]
         * so a node with multiple labels must match ALL of them. */
        char *lab = gv_dup_cstr(cy_adv(lx)->s);
        if (!n->label) n->label = gv_dup_cstr(lab);
        if (n->nlabels < CY_MAXLABEL) n->labels[n->nlabels++] = lab; else gv_free(lab);
    }
    if (parse_props(lx, n)) { node_clear(n); return -1; }
    if (cy_eat(lx, T_RP, "')'")) { node_clear(n); return -1; }
    return 0;
}
static void rel_clear(Rel *r) {
    gv_free(r->var); gv_free(r->type);
    for (size_t i = 0; i < r->ntypes; i++) gv_free(r->types[i]);
    for (size_t i = 0; i < r->np; i++) { gv_free(r->pk[i]); gv_free(r->pv[i]); }
    memset(r, 0, sizeof(*r));
}
static int rel_fail(Rel *r) { rel_clear(r); return -1; }
static int parse_rel(Lex *lx, Rel *r) {
    memset(r, 0, sizeof(*r));
    Tk t = cy_pk(lx)->t;
    if (t != T_DASH && t != T_ARROW_L) return 0;
    if (t == T_ARROW_L) { r->dir = -1; cy_adv(lx); } else cy_adv(lx);
    if (cy_eat(lx, T_LB, "'['")) return rel_fail(r);
    if (cy_pk(lx)->t == T_IDENT) r->var = gv_dup_cstr(cy_adv(lx)->s);
    if (cy_pk(lx)->t == T_COLON) { cy_adv(lx);
        if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected relationship type"); return rel_fail(r); }
        r->type = gv_dup_cstr(cy_adv(lx)->s);
        r->types[r->ntypes++] = gv_dup_cstr(r->type);
        /* rel type alternation :A|B|... - match ANY listed type */
        while (cy_pk(lx)->t == T_PIPE) { cy_adv(lx);
            if (cy_pk(lx)->t == T_COLON) cy_adv(lx);
            if (cy_pk(lx)->t == T_IDENT) { char *tt = gv_dup_cstr(cy_adv(lx)->s); if (r->ntypes < 8) r->types[r->ntypes++] = tt; else gv_free(tt); }
        }
    }
    if (cy_pk(lx)->t == T_STAR) {
        cy_adv(lx);
        r->varlen = 1; r->minh = 1; r->maxh = CY_VARLEN_MAX;
        if (cy_pk(lx)->t == T_NUMBER) { r->minh = (int)strtol(cy_adv(lx)->s, NULL, 10); r->maxh = r->minh; }
        /* range ".." tokenizes as two T_DOT */
        if (cy_pk(lx)->t == T_DOT && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_DOT) {
            cy_adv(lx); cy_adv(lx);
            r->maxh = CY_VARLEN_MAX;
            if (cy_pk(lx)->t == T_NUMBER) r->maxh = (int)strtol(cy_adv(lx)->s, NULL, 10);
        }
        if (r->maxh > CY_VARLEN_MAX) r->maxh = CY_VARLEN_MAX;
        if (r->minh < 1) r->minh = 1;
    }
    if (parse_kv_props(lx, r->pk, r->pv, &r->np, CY_MAXPROP)) return rel_fail(r);
    if (cy_eat(lx, T_RB, "']'")) return rel_fail(r);
    if (r->dir == -1) { if (cy_eat(lx, T_DASH, "'-'")) return rel_fail(r); }
    else if (cy_pk(lx)->t == T_ARROW_R) { r->dir = 1; cy_adv(lx); }
    else if (cy_pk(lx)->t == T_DASH) { r->dir = 0; cy_adv(lx); }
    else { snprintf(lx->err, CY_ERR, "expected '->' or '-'"); return rel_fail(r); }
    return 1;
}
static int parse_pattern_body(Lex *lx, Pattern *p);
int cy_parse_pattern(Lex *lx, Pattern *p) {
    memset(p, 0, sizeof(*p));
    if (lx->depth >= CY_MAX_RECURSION_DEPTH) { snprintf(lx->err, CY_ERR, "pattern nesting too deep"); return -1; }
    lx->depth++;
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
        if (p->nn >= CY_MAXNODE) { snprintf(lx->err, CY_ERR, "pattern too long"); rel_clear(&r); return -1; }
        p->rel[p->nn - 1] = r;
        if (parse_node(lx, &p->node[p->nn])) return -1;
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

/* operand: var[.prop] | type(var) | 'string' | number | [list] | comprehension */
Expr *cy_parse_or(Lex *lx);
Opd *cy_parse_add(Lex *lx);
static Opd *parse_atom(Lex *lx);
static Opd *parse_unary(Lex *lx);     /* recursion-depth-guarded wrapper */
static Expr *parse_cmp(Lex *lx);      /* recursion-depth-guarded wrapper */
/* primary = atom with postfix list indexing atom[expr] */
static Opd *parse_primary(Lex *lx) {
    Opd *o = parse_atom(lx);
    while (o && cy_pk(lx)->t == T_LB) {
        cy_adv(lx);
        Opd *idx = cy_parse_add(lx);
        if (!idx || cy_eat(lx, T_RB, "']'")) { cy_opd_clear(o); gv_free(o); if (idx) { cy_opd_clear(idx); gv_free(idx); } return NULL; }
        /* cppcheck-suppress nullPointerRedundantCheck */
        Opd *w = (Opd *)gv_calloc(1, sizeof(Opd));
        w->k = OPD_INDEX; w->l = o; w->r = idx; o = w;
    }
    return o;
}

/* atom: literal | [list]|[comprehension] | func(args) | type(v) | CASE..END | var[.prop] | ( expr ) */
static Opd *parse_atom_impl(Lex *lx) {
    Opd *o = (Opd *)gv_calloc(1, sizeof(Opd));
    Tok *t = cy_pk(lx);
    if (t->t == T_STRING || t->t == T_NUMBER) {
        o->k = OPD_LIT;
        if (t->t == T_NUMBER) o->littype = strchr(t->s, '.') ? 2 : 1; /* float vs integer */
        else o->littype = 0; /* string */
        o->lit = gv_dup_cstr(cy_adv(lx)->s);
        return o;
    }
    if (t->t == T_IDENT && (cy_kw(t, "true") || cy_kw(t, "false") || cy_kw(t, "null"))) {
        o->k = OPD_LIT;
        if (cy_kw(t, "null")) { o->littype = 4; o->lit = gv_dup_cstr(""); }
        else { o->littype = 3; o->lit = gv_dup_cstr(cy_kw(t, "true") ? "1" : "0"); }
        cy_adv(lx);
        return o;
    }
    if (t->t == T_PARAM) { o->k = OPD_PARAM; o->var = gv_dup_cstr(cy_adv(lx)->s); return o; }
    if (t->t == T_LB) {
        cy_adv(lx);
        /* pattern comprehension: [ (pattern) [WHERE cond] | proj ] */
        if (cy_pk(lx)->t == T_LP) {
            o->k = OPD_PATCOMP;
            o->pcpat = (Pattern *)gv_calloc(1, sizeof(Pattern));
            if (cy_parse_pattern(lx, o->pcpat)) { cy_opd_clear(o); gv_free(o); return NULL; }
            if (cy_kw(cy_pk(lx), "where")) { cy_adv(lx); o->pcwhere = cy_parse_or(lx); if (!o->pcwhere) { cy_opd_clear(o); gv_free(o); return NULL; } }
            if (cy_eat(lx, T_PIPE, "'|'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->pcproj = cy_parse_add(lx);
            if (!o->pcproj || cy_eat(lx, T_RB, "']'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            return o;
        }
        /* comprehension: [ var IN listExpr [WHERE cond] | proj ] */
        if (cy_pk(lx)->t == T_IDENT && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "in")) {
            o->k = OPD_LISTCOMP;
            o->lcvar = gv_dup_cstr(cy_adv(lx)->s);
            cy_adv(lx);
            o->lclist = cy_parse_add(lx);
            if (!o->lclist) { cy_opd_clear(o); gv_free(o); return NULL; }
            if (cy_kw(cy_pk(lx), "where")) { cy_adv(lx); o->lcwhere = cy_parse_or(lx); if (!o->lcwhere) { cy_opd_clear(o); gv_free(o); return NULL; } }
            if (cy_eat(lx, T_PIPE, "'|'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->lcproj = cy_parse_add(lx);
            if (!o->lcproj || cy_eat(lx, T_RB, "']'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            return o;
        }
        /* list literal: [ e, e, ... ] */
        o->k = OPD_LIST;
        while (cy_pk(lx)->t != T_RB && cy_pk(lx)->t != T_EOF) {
            Opd *el = cy_parse_add(lx);
            if (!el) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->args = (Opd **)gv_realloc(o->args, (o->nargs + 1) * sizeof(Opd *));
            o->args[o->nargs++] = el;
            if (cy_pk(lx)->t == T_COMMA) cy_adv(lx); else break;
        }
        if (cy_eat(lx, T_RB, "']'")) { cy_opd_clear(o); gv_free(o); return NULL; }
        return o;
    }
    if (t->t == T_LC) { /* map literal: { key: expr, ... } */
        cy_adv(lx);
        o->k = OPD_MAP;
        while (cy_pk(lx)->t != T_RC && cy_pk(lx)->t != T_EOF) {
            if (cy_pk(lx)->t != T_IDENT && cy_pk(lx)->t != T_STRING) { snprintf(lx->err, CY_ERR, "expected map key"); cy_opd_clear(o); gv_free(o); return NULL; }
            o->mk = (char **)gv_realloc(o->mk, (o->nmk + 1) * sizeof(char *));
            o->mk[o->nmk++] = gv_dup_cstr(cy_adv(lx)->s);
            if (cy_eat(lx, T_COLON, "':'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            Opd *v = cy_parse_add(lx);
            if (!v) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->args = (Opd **)gv_realloc(o->args, (o->nargs + 1) * sizeof(Opd *));
            o->args[o->nargs++] = v;
            if (cy_pk(lx)->t == T_COMMA) cy_adv(lx); else break;
        }
        if (cy_eat(lx, T_RC, "'}'")) { cy_opd_clear(o); gv_free(o); return NULL; }
        return o;
    }
    if (t->t == T_LP) { /* grouping */
        cy_adv(lx);
        Opd *inner = cy_parse_add(lx);
        if (!inner || cy_eat(lx, T_RP, "')'")) { cy_opd_clear(o); gv_free(o); if (inner) { cy_opd_clear(inner); gv_free(inner); } return NULL; }
        cy_opd_clear(o); gv_free(o); return inner;
    }
    if (cy_kw(t, "case")) {
        cy_adv(lx);
        o->k = OPD_CASE;
        Opd *subject = NULL;
        if (!cy_kw(cy_pk(lx), "when")) { subject = cy_parse_add(lx); if (!subject) { cy_opd_clear(o); gv_free(o); return NULL; } }
        while (cy_kw(cy_pk(lx), "when")) {
            cy_adv(lx);
            Expr *cond;
            if (subject) { /* simple CASE: subject = value */
                Opd *val = cy_parse_add(lx);
                if (!val) { if (subject){cy_opd_clear(subject);gv_free(subject);} cy_opd_clear(o); gv_free(o); return NULL; }
                cond = (Expr *)gv_calloc(1, sizeof(Expr));
                cond->k = EX_CMP; cond->op = C_EQ;
                cond->a = opd_copy(subject);   /* fresh copy per WHEN */
                cond->b = *val; gv_free(val);
            } else {
                cond = cy_parse_or(lx);
                if (!cond) { cy_opd_clear(o); gv_free(o); return NULL; }
            }
            if (!cy_kw(cy_pk(lx), "then")) { snprintf(lx->err, CY_ERR, "expected THEN"); cy_expr_free(cond); if(subject){cy_opd_clear(subject);gv_free(subject);} cy_opd_clear(o); gv_free(o); return NULL; }
            cy_adv(lx);
            Opd *thenv = cy_parse_add(lx);
            if (!thenv) { cy_expr_free(cond); if(subject){cy_opd_clear(subject);gv_free(subject);} cy_opd_clear(o); gv_free(o); return NULL; }
            o->cw = (Expr **)gv_realloc(o->cw, (o->ncase + 1) * sizeof(Expr *));
            o->ct = (Opd **)gv_realloc(o->ct, (o->ncase + 1) * sizeof(Opd *));
            o->cw[o->ncase] = cond; o->ct[o->ncase] = thenv; o->ncase++;
        }
        if (cy_kw(cy_pk(lx), "else")) { cy_adv(lx); o->celse = cy_parse_add(lx); if (!o->celse) { if(subject){cy_opd_clear(subject);gv_free(subject);} cy_opd_clear(o); gv_free(o); return NULL; } }
        if (subject) { cy_opd_clear(subject); gv_free(subject); }
        if (!cy_kw(cy_pk(lx), "end")) { snprintf(lx->err, CY_ERR, "expected END"); cy_opd_clear(o); gv_free(o); return NULL; }
        cy_adv(lx);
        return o;
    }
    if (t->t == T_IDENT && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_LP) {
        /* function call: fname ( args ) ; type() maps to OPD_TYPE for a bare var */
        char *fn = gv_dup_cstr(cy_adv(lx)->s);
        cy_adv(lx);
        if (strcasecmp(fn, "type") == 0 && cy_pk(lx)->t == T_IDENT && lx->v[lx->pos + 1].t == T_RP) {
            o->k = OPD_TYPE; o->var = gv_dup_cstr(cy_adv(lx)->s); cy_adv(lx); gv_free(fn); return o;
        }
        o->k = OPD_FUNC; o->fname = fn;
        /* reduce( acc = init, var IN listExpr | expr ) - fold a list into one
         * value. Stored as: var=acc name, l=init, lcvar=loop var, lclist=list,
         * lcproj=body expr. */
        if (strcasecmp(fn, "reduce") == 0 && cy_pk(lx)->t == T_IDENT) {
            o->var = gv_dup_cstr(cy_adv(lx)->s);
            if (cy_eat(lx, T_EQ, "'=' in reduce")) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->l = cy_parse_add(lx);
            if (!o->l) { cy_opd_clear(o); gv_free(o); return NULL; }
            if (cy_eat(lx, T_COMMA, "',' in reduce")) { cy_opd_clear(o); gv_free(o); return NULL; }
            if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected loop var in reduce"); cy_opd_clear(o); gv_free(o); return NULL; }
            o->lcvar = gv_dup_cstr(cy_adv(lx)->s);
            if (!cy_kw(cy_pk(lx), "in")) { snprintf(lx->err, CY_ERR, "expected IN in reduce"); cy_opd_clear(o); gv_free(o); return NULL; }
            cy_adv(lx);
            o->lclist = cy_parse_add(lx);
            if (!o->lclist) { cy_opd_clear(o); gv_free(o); return NULL; }
            if (cy_eat(lx, T_PIPE, "'|' in reduce")) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->lcproj = cy_parse_add(lx);
            if (!o->lcproj || cy_eat(lx, T_RP, "')'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            return o;
        }
        /* list predicate: any/all/none/single ( var IN listExpr WHERE pred ) -
         * reuses the list-comprehension fields (lcvar/lclist/lcwhere). */
        if ((strcasecmp(fn, "any") == 0 || strcasecmp(fn, "all") == 0 ||
             strcasecmp(fn, "none") == 0 || strcasecmp(fn, "single") == 0) &&
            cy_pk(lx)->t == T_IDENT && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "in")) {
            o->lcvar = gv_dup_cstr(cy_adv(lx)->s);
            cy_adv(lx);
            o->lclist = cy_parse_add(lx);
            if (!o->lclist) { cy_opd_clear(o); gv_free(o); return NULL; }
            if (cy_kw(cy_pk(lx), "where")) { cy_adv(lx); o->lcwhere = cy_parse_or(lx); if (!o->lcwhere) { cy_opd_clear(o); gv_free(o); return NULL; } }
            if (cy_eat(lx, T_RP, "')'")) { cy_opd_clear(o); gv_free(o); return NULL; }
            return o;
        }
        if (cy_pk(lx)->t == T_STAR) cy_adv(lx);
        while (cy_pk(lx)->t != T_RP && cy_pk(lx)->t != T_EOF) {
            Opd *a = cy_parse_add(lx);
            if (!a) { cy_opd_clear(o); gv_free(o); return NULL; }
            o->args = (Opd **)gv_realloc(o->args, (o->nargs + 1) * sizeof(Opd *));
            o->args[o->nargs++] = a;
            if (cy_pk(lx)->t == T_COMMA) cy_adv(lx); else break;
        }
        if (cy_eat(lx, T_RP, "')'")) { cy_opd_clear(o); gv_free(o); return NULL; }
        return o;
    }
    if (t->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected operand"); cy_opd_clear(o); gv_free(o); return NULL; }
    o->var = gv_dup_cstr(cy_adv(lx)->s);
    if (!o->var) { snprintf(lx->err, CY_ERR, "out of memory"); cy_opd_clear(o); gv_free(o); return NULL; }
    if (cy_pk(lx)->t == T_DOT) { cy_adv(lx);
        if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected property"); cy_opd_clear(o); gv_free(o); return NULL; }
        o->k = OPD_PROP; o->prop = gv_dup_cstr(cy_adv(lx)->s);
        if (!o->prop) { snprintf(lx->err, CY_ERR, "out of memory"); cy_opd_clear(o); gv_free(o); return NULL; }
    } else o->k = OPD_VAR;
    return o;
}
/* Depth-guarded wrapper around the atom production. Every recursive value-expr
 * cycle (grouping '(', lists/maps '[' '{', comprehensions, CASE) re-enters here. */
static Opd *parse_atom(Lex *lx) {
    if (lx->depth >= CY_MAX_RECURSION_DEPTH) { snprintf(lx->err, CY_ERR, "expression nesting too deep"); return NULL; }
    lx->depth++;
    Opd *o = parse_atom_impl(lx);
    lx->depth--;
    return o;
}
static Opd *parse_unary_impl(Lex *lx) {
    if (cy_pk(lx)->t == T_DASH) {
        cy_adv(lx);
        Opd *inner = parse_unary(lx);
        if (!inner) return NULL;
        Opd *o = (Opd *)gv_calloc(1, sizeof(Opd));
        o->k = OPD_NEG; o->l = inner; return o;
    }
    return parse_primary(lx);
}
/* Depth-guarded wrapper: unary minus chains ('- - - ...') recurse through here. */
static Opd *parse_unary(Lex *lx) {
    if (lx->depth >= CY_MAX_RECURSION_DEPTH) { snprintf(lx->err, CY_ERR, "expression nesting too deep"); return NULL; }
    lx->depth++;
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
        if (!r) { cy_opd_clear(l); gv_free(l); return NULL; }
        /* cppcheck-suppress nullPointerRedundantCheck */
        Opd *o = (Opd *)gv_calloc(1, sizeof(Opd));
        o->k = OPD_BIN; o->binop = op; o->l = l; o->r = r; l = o;
    }
    return l;
}
Opd *cy_parse_add(Lex *lx) {
    Opd *l = parse_mul(lx);
    while (l && (cy_pk(lx)->t == T_PLUS || cy_pk(lx)->t == T_DASH)) {
        char op = cy_pk(lx)->t == T_PLUS ? '+' : '-';
        cy_adv(lx);
        Opd *r = parse_mul(lx);
        if (!r) { cy_opd_clear(l); gv_free(l); return NULL; }
        /* cppcheck-suppress nullPointerRedundantCheck */
        Opd *o = (Opd *)gv_calloc(1, sizeof(Opd));
        o->k = OPD_BIN; o->binop = op; o->l = l; o->r = r; l = o;
    }
    return l;
}
/* Fill a by-value operand from the value-expression parser. */
int cy_parse_operand(Lex *lx, Opd *o) {
    memset(o, 0, sizeof(*o));
    Opd *e = cy_parse_add(lx);
    if (!e) return -1;
    *o = *e; gv_free(e); /* move: children ownership transfers */
    return 0;
}

static Expr *parse_cmp_impl(Lex *lx) {
    if (cy_pk(lx)->t == T_LP) {
        cy_adv(lx);
        Expr *e = cy_parse_or(lx);
        if (!e || cy_eat(lx, T_RP, "')'")) { cy_expr_free(e); return NULL; }
        return e;
    }
    if (cy_kw(cy_pk(lx), "not")) {
        cy_adv(lx);
        Expr *c = parse_cmp(lx);
        if (!c) return NULL;
        Expr *e = (Expr *)gv_calloc(1, sizeof(Expr));
        e->k = EX_NOT; e->l = c; return e;
    }
    if (cy_kw(cy_pk(lx), "exists")) {
        cy_adv(lx);
        if (cy_eat(lx, T_LP, "'('")) return NULL;
        Pattern *p = (Pattern *)gv_calloc(1, sizeof(Pattern));
        if (cy_parse_pattern(lx, p)) { cy_pattern_clear(p); gv_free(p); return NULL; }
        if (cy_eat(lx, T_RP, "')'")) { cy_pattern_clear(p); gv_free(p); return NULL; }
        Expr *e = (Expr *)gv_calloc(1, sizeof(Expr));
        e->k = EX_EXISTS; e->pat = p; return e;
    }
    Expr *e = (Expr *)gv_calloc(1, sizeof(Expr));
    e->k = EX_CMP;
    if (cy_parse_operand(lx, &e->a)) { cy_expr_free(e); return NULL; }
    Tok *op = cy_pk(lx);
    /* IS [NOT] NULL */
    if (cy_kw(op, "is")) {
        cy_adv(lx);
        int notnull = 0;
        if (cy_kw(cy_pk(lx), "not")) { notnull = 1; cy_adv(lx); }
        if (!cy_kw(cy_pk(lx), "null")) { snprintf(lx->err, CY_ERR, "expected NULL"); cy_expr_free(e); return NULL; }
        cy_adv(lx);
        e->op = notnull ? C_ISNOTNULL : C_ISNULL;
        return e;
    }
    /* operand IN <listExpr>  (list literal, range(), variable, comprehension) */
    if (cy_kw(op, "in")) {
        cy_adv(lx);
        e->op = C_IN;
        if (cy_parse_operand(lx, &e->b)) { cy_expr_free(e); return NULL; }
        return e;
    }
    if      (op->t == T_EQ) { e->op = C_EQ; cy_adv(lx); }
    else if (op->t == T_NE) { e->op = C_NE; cy_adv(lx); }
    else if (op->t == T_LT) { e->op = C_LT; cy_adv(lx); }
    else if (op->t == T_GT) { e->op = C_GT; cy_adv(lx); }
    else if (op->t == T_LE) { e->op = C_LE; cy_adv(lx); }
    else if (op->t == T_GE) { e->op = C_GE; cy_adv(lx); }
    else if (cy_kw(op, "contains")) { e->op = C_CONTAINS; cy_adv(lx); }
    else if (cy_kw(op, "starts")) { cy_adv(lx); if (!cy_kw(cy_pk(lx), "with")) { snprintf(lx->err, CY_ERR, "expected WITH"); cy_expr_free(e); return NULL; } cy_adv(lx); e->op = C_STARTS; }
    else if (cy_kw(op, "ends")) { cy_adv(lx); if (!cy_kw(cy_pk(lx), "with")) { snprintf(lx->err, CY_ERR, "expected WITH"); cy_expr_free(e); return NULL; } cy_adv(lx); e->op = C_ENDS; }
    else { e->op = C_TRUTHY; return e; }  /* bare operand in boolean context: truthiness test */
    if (cy_parse_operand(lx, &e->b)) { cy_expr_free(e); return NULL; }
    return e;
}
/* Depth-guarded wrapper: boolean grouping '(', 'NOT ...', and nested WHERE all
 * re-enter the recursive-descent boolean cycle here. */
static Expr *parse_cmp(Lex *lx) {
    if (lx->depth >= CY_MAX_RECURSION_DEPTH) { snprintf(lx->err, CY_ERR, "expression nesting too deep"); return NULL; }
    lx->depth++;
    Expr *e = parse_cmp_impl(lx);
    lx->depth--;
    return e;
}
static Expr *parse_and(Lex *lx) {
    Expr *l = parse_cmp(lx);
    while (l && cy_kw(cy_pk(lx), "and")) {
        cy_adv(lx);
        Expr *r = parse_cmp(lx);
        if (!r) { cy_expr_free(l); return NULL; }
        /* cppcheck-suppress nullPointerRedundantCheck */
        Expr *e = (Expr *)gv_calloc(1, sizeof(Expr));
        e->k = EX_AND; e->l = l; e->r = r; l = e;
    }
    return l;
}
Expr *cy_parse_or(Lex *lx) {
    Expr *l = parse_and(lx);
    while (l && cy_kw(cy_pk(lx), "or")) {
        cy_adv(lx);
        Expr *r = parse_and(lx);
        if (!r) { cy_expr_free(l); return NULL; }
        /* cppcheck-suppress nullPointerRedundantCheck */
        Expr *e = (Expr *)gv_calloc(1, sizeof(Expr));
        e->k = EX_OR; e->l = l; e->r = r; l = e;
    }
    return l;
}

