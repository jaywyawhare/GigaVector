/**
 * @file cypher_match.c
 * @brief Cypher pattern matching: every match is handed to a callback as one reused row, so nothing is stored per match.
 */
#include "features/cypher_internal.h"
#include "features/knowledge_graph_internal.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CY_MAXCOND 32
#define CY_LATER 255
#define CY_TRAIL_EXTRA 8
#define CY_TRAIL_STEPS 20000000u
#define CY_MAXSPAN 4
#define CY_SPAN_SHARE 16 /**< a range is looked up when it holds at most this part of the candidates */
#define CY_MANY_HOPS 64 /**< relationships of a node above which the other end of a hop is looked at first */

typedef struct { uint64_t id, rel; const char *pred; } Hop;
typedef struct { Hop *v; size_t n, cap; } Hops;

/** A node reached over relationship @c rel from the step @c parent. */
typedef struct { uint64_t id, rel; const char *pred; size_t parent; } Step;

/** Nodes reached by a variable-length hop, the start first; @c end holds the steps that end a match. */
typedef struct {
    Step *step; size_t n, cap;
    size_t *end, nend, cend;
} Reach;

/** Candidate entities, ascending; @c known is 0 when nothing narrows them. */
typedef struct { uint64_t *v; size_t n; int known; } Ids;

/** The bounds that conditions set on a property of a variable, NULL for an open one. */
typedef struct { const char *var, *prop, *lo, *hi; } Span;

/** One pattern of the clause being matched. */
typedef struct {
    Pattern *p;
    const char *pathvar, *nvar[CY_MAXNODE], *rvar[CY_MAXNODE];
    Row row;
    size_t order[CY_MAXNODE], start, planned_n;
    uint64_t nid[CY_MAXNODE], rid[CY_MAXNODE];
    const char *rpred[CY_MAXNODE];
    size_t vend[CY_MAXNODE];
    Hops hops[CY_MAXNODE];
    Reach reach[CY_MAXNODE];
    const char *seed_key[CY_MAXNODE], *seed_val[CY_MAXNODE];
    Ids seed[CY_MAXNODE];
    char *list[CY_MAXNODE], *path;
} Level;

typedef struct {
    CyQuery *q;
    GV_KnowledgeGraph *kg;
    const CyMatch *req;
    Level *lv;
    const Expr *cond[CY_MAXCOND];
    unsigned char cond_level[CY_MAXCOND], cond_step[CY_MAXCOND];
    Span span[CY_MAXSPAN];
    size_t ncond, nspan, trail_steps;
    uint64_t ban;                /**< relationship that the trail being looked for must avoid; 0 for none */
    int found, stop;
} Run;

typedef enum { CS_BOUND, CS_IDS, CS_NAME, CS_PROP, CS_TYPE, CS_ALL } Source;

static void match_level(Run *m, size_t k, const Row *in);

/** @brief Split the AND chain @p e into conditions; what does not fit stays joined. */
static void split_conds(Run *m, const Expr *e) {
    if (!e) return;
    if (e->k == EX_AND && m->ncond + 2 <= CY_MAXCOND) {
        split_conds(m, e->l);
        if (m->ncond < CY_MAXCOND) { split_conds(m, e->r); return; }
        m->cond[CY_MAXCOND - 1] = e;
        return;
    }
    m->cond[m->ncond++] = e;
}

/** @brief Whether every variable of @p o is in @p row; -1 when it has scopes of its own. */
int cy_opd_bound(const Opd *o, const Row *row) {
    switch (o->k) {
        case OPD_LIT: case OPD_PARAM: return 1;
        case OPD_VAR: case OPD_PROP: case OPD_TYPE: return cy_row_find(row, o->var) != NULL;
        case OPD_NEG: return cy_opd_bound(o->l, row);
        case OPD_BIN: case OPD_INDEX: {
            int all = 1;
            for (; o->k == OPD_BIN || o->k == OPD_INDEX; o = o->l) {
                int r = cy_opd_bound(o->r, row);
                if (r < 0) return -1;
                all &= r;
            }
            int l = cy_opd_bound(o, row);
            return l < 0 ? -1 : l && all;
        }
        case OPD_FUNC: case OPD_LIST: case OPD_MAP: {
            if (o->lclist || o->l) return -1;
            int all = 1;
            for (size_t i = 0; i < o->nargs; i++) {
                int b = cy_opd_bound(o->args[i], row);
                if (b < 0) return -1;
                all &= b;
            }
            return all;
        }
        default: return -1;
    }
}

/** @brief Whether every variable of @p e is in @p row; -1 when it has scopes of its own. */
static int expr_bound(const Expr *e, const Row *row) {
    if (e->k == EX_EXISTS) return -1;
    if (e->k == EX_CMP) {
        int a = cy_opd_bound(&e->a, row);
        int b = e->op == C_ISNULL || e->op == C_ISNOTNULL || e->op == C_TRUTHY ? 1 : cy_opd_bound(&e->b, row);
        return a < 0 || b < 0 ? -1 : a && b;
    }
    int l = expr_bound(e->l, row), r = e->r ? expr_bound(e->r, row) : 1;
    return l < 0 || r < 0 ? -1 : l && r;
}

/** @brief The one text under @p prop that equals the number @p d, or NULL when the index may hold several, as 1 and 1.0. */
static const char *number_text(const Run *m, const char *prop, double d) {
    char buf[24];
    if (!(d > -1e15 && d < 1e15) || d != (double)(long long)d || strcmp(prop, KG_NAME_KEY) == 0 ||
        !kg_prop_index_plain_locked(m->kg, prop)) return NULL;
    snprintf(buf, sizeof(buf), "%lld", (long long)d);
    return cy_intern(buf);
}

/** @brief Candidates for `key = value`, or SIZE_MAX when no index covers @p key. */
static size_t probe_count(const GV_KnowledgeGraph *kg, const char *key, const char *value, Source *src) {
    if (strcmp(key, KG_NAME_KEY) == 0) { *src = CS_NAME; return kg_name_count_locked(kg, value); }
    long c = kg_prop_index_count_locked(kg, key, value);
    *src = CS_PROP;
    return c < 0 ? SIZE_MAX : (size_t)c;
}

/** @brief Note the most selective `var.prop = constant` condition of each pattern node as an index probe. */
static void find_seeds(Run *m) {
    for (size_t c = 0; c < m->ncond; c++) {
        const Expr *e = m->cond[c];
        if (e->k != EX_CMP || e->op != C_EQ) continue;
        for (int side = 0; side < 2; side++) {
            const Opd *p = side ? &e->b : &e->a, *v = side ? &e->a : &e->b;
            if (p->k != OPD_PROP || !p->prop) continue;
            const char *text = v->k == OPD_PARAM ? cy_param_lookup(v->var) : v->k == OPD_LIT && v->littype < 3 ? v->lit : NULL;
            double d;
            if (!text || !text[0]) continue;
            if (cy_is_num(text, &d) && !(text = number_text(m, p->prop, d))) continue;
            Source s;
            size_t n = probe_count(m->kg, p->prop, text, &s);
            if (n == SIZE_MAX) continue;
            for (size_t k = 0; k < m->req->npat; k++) {
                Level *l = &m->lv[k];
                for (size_t i = 0; i < l->p->nn; i++)
                    if (l->nvar[i] && strcmp(l->nvar[i], p->var) == 0 &&
                        (!l->seed_key[i] || n < probe_count(m->kg, l->seed_key[i], l->seed_val[i], &s))) {
                        l->seed_key[i] = p->prop;
                        l->seed_val[i] = text;
                    }
            }
        }
    }
}

/** @brief Variable of `id(var)` or `var.prop`, with the property in @p prop, NULL for an id; NULL for anything else. */
static const char *seed_var(const Opd *o, const char **prop) {
    *prop = o->k == OPD_PROP ? o->prop : NULL;
    if (o->k == OPD_PROP) return o->prop ? o->var : NULL;
    if (o->k != OPD_FUNC || !o->fname || strcasecmp(o->fname, "id") != 0 || o->nargs != 1 || o->lclist) return NULL;
    return o->args[0]->k == OPD_VAR ? o->args[0]->var : NULL;
}

/** @brief Add the entities whose @p prop, or id when that is NULL, may equal @p text; 0 when no index tells them. */
static int seed_add(const Run *m, const char *prop, const char *text, Ids *out) {
    double d;
    size_t n = 1;
    int num = cy_is_num(text, &d);
    if (!prop && (!num || d < 0 || d >= 9e15 || d != (double)(uint64_t)d)) return 1;
    if (prop) {
        Source s;
        if (num) text = number_text(m, prop, d);
        if (!text || !text[0]) return 0;
        n = probe_count(m->kg, prop, text, &s);
        if (n > kg_entity_count_locked(m->kg)) return 0;
    }
    uint64_t *v = (uint64_t *)gv_realloc(out->v, (out->n + n + 1) * sizeof(uint64_t));
    if (!v) return 0;
    out->v = v;
    if (!prop) out->v[out->n++] = (uint64_t)d;
    else if (strcmp(prop, KG_NAME_KEY) == 0) out->n += kg_find_entities_by_name_locked(m->kg, text, out->v + out->n, n);
    else out->n += kg_find_entities_by_prop_locked(m->kg, prop, text, out->v + out->n, n);
    return 1;
}

/** @brief Whether @p o has the same value for every row. */
static int seed_const(const Opd *o) {
    for (size_t i = 0; o->k == OPD_LIST && i < o->nargs; i++)
        if (o->args[i]->k != OPD_LIT && o->args[i]->k != OPD_PARAM) return 0;
    return o->k == OPD_LIT || o->k == OPD_PARAM || (o->k == OPD_LIST && !o->lclist && !o->l);
}

/** @brief Add to @p out every entity that @p var, which it sets when NULL, may be for @p e to hold; 0 when no index tells them. */
static int seed_ids(const Run *m, const Expr *e, const char **var, Ids *out) {
    if (e->k == EX_OR) return seed_ids(m, e->l, var, out) && seed_ids(m, e->r, var, out);
    if (e->k == EX_AND) {
        size_t n = out->n;
        const char *was = *var;
        if (seed_ids(m, e->l, var, out)) return 1;
        out->n = n;
        *var = was;
        return seed_ids(m, e->r, var, out);
    }
    if (e->k != EX_CMP || (e->op != C_EQ && e->op != C_IN)) return 0;
    const char *prop, *of = seed_var(&e->a, &prop);
    const Opd *v = &e->b;
    if (!of && e->op == C_EQ) {
        of = seed_var(&e->b, &prop);
        v = &e->a;
    }
    if (!of || (*var && strcmp(*var, of) != 0) || !seed_const(v)) return 0;
    *var = of;
    const Row none = {0};
    CyVal val = cy_eval_val(v, &none);
    if (val.t == CT_BOOL) return 0;
    char *text = val.t == CT_NULL ? NULL : cy_val_render(&val);
    int ok = val.t == CT_NULL || (text && (e->op == C_IN || !cy_is_list(text)));
    if (ok && cy_is_list(text)) {
        CyTexts el = cy_list_split(text);
        for (size_t i = 0; i < el.n && ok; i++) ok = !el.v[i][0] || seed_add(m, prop, el.v[i], out);
        cy_texts_free(&el);
    } else if (ok && text) {
        ok = seed_add(m, prop, text, out);
    }
    gv_free(text);
    cy_val_free(&val);
    return ok;
}

/** @brief Look up the entities that an id, a list or alternatives in a condition leave for a pattern node. */
static void find_seed_ids(Run *m) {
    for (size_t c = 0; c < m->ncond; c++) {
        const Expr *e = m->cond[c];
        const char *var = NULL, *prop;
        if (e->k == EX_CMP && e->op == C_EQ && seed_var(&e->a, &prop) && prop) continue;
        Ids ids = {0};
        ids.known = seed_ids(m, e, &var, &ids) && !cy_failed();
        if (ids.known && ids.n > 1) {
            size_t n = 1;
            qsort(ids.v, ids.n, sizeof(*ids.v), gdb_u64_cmp);
            for (size_t i = 1; i < ids.n; i++) if (ids.v[i] != ids.v[n - 1]) ids.v[n++] = ids.v[i];
            ids.n = n;
        }
        for (size_t k = 0; k < m->req->npat && ids.known; k++) {
            Level *l = &m->lv[k];
            for (size_t i = 0; i < l->p->nn; i++) {
                Ids *s = &l->seed[i];
                if (!l->nvar[i] || strcmp(l->nvar[i], var) != 0 || (s->known && s->n <= ids.n)) continue;
                uint64_t *v = (uint64_t *)gv_realloc(s->v, (ids.n + 1) * sizeof(uint64_t));
                if (!v) continue;
                if (ids.n) memcpy(v, ids.v, ids.n * sizeof(uint64_t));
                *s = (Ids){v, ids.n, 1};
            }
        }
        gv_free(ids.v);
    }
}

/** @brief Whether evaluating @p o can neither stop the query nor start another match. */
static int opd_plain(const Opd *o) {
    return o->k == OPD_LIT || o->k == OPD_PARAM || o->k == OPD_PROP || o->k == OPD_VAR || o->k == OPD_TYPE ||
           (o->k == OPD_NEG && o->l->k == OPD_LIT);
}

static int expr_plain(const Expr *e) {
    if (e->k == EX_EXISTS) return 0;
    if (e->k != EX_CMP) return expr_plain(e->l) && (!e->r || expr_plain(e->r));
    return opd_plain(&e->a) && (e->op == C_ISNULL || e->op == C_ISNOTNULL || e->op == C_TRUTHY || opd_plain(&e->b));
}

/** @brief Text with the place of the constant @p o among property values, or NULL when it has none. */
static const char *span_bound(const Run *m, const Opd *o) {
    if (o->k != OPD_LIT && o->k != OPD_PARAM && !(o->k == OPD_NEG && o->l->k == OPD_LIT)) return NULL;
    const Row none = {0};
    CyVal v = cy_eval_val(o, &none);
    int placed = v.t == CT_INT || v.t == CT_STR || (v.t == CT_FLOAT && isfinite(v.f));
    char *text = placed ? cy_val_render(&v) : NULL;
    const char *kept = text ? gv_arena_strdup(&m->q->mem, text) : NULL;
    if (text && !kept) m->q->oom = 1;
    gv_free(text);
    cy_val_free(&v);
    return kept;
}

/** @brief Note the constant bounds on properties, up to the first condition that might fail on an entity outside them. */
static void find_spans(Run *m) {
    for (size_t c = 0; c < m->ncond && expr_plain(m->cond[c]); c++) {
        const Expr *e = m->cond[c];
        if (e->k != EX_CMP || (e->op != C_LT && e->op != C_LE && e->op != C_GT && e->op != C_GE)) continue;
        int flip = e->a.k != OPD_PROP;
        const Opd *p = flip ? &e->b : &e->a;
        const char *text = p->k == OPD_PROP && p->prop ? span_bound(m, flip ? &e->a : &e->b) : NULL;
        if (!text) continue;
        size_t i = 0;
        while (i < m->nspan && (strcmp(m->span[i].var, p->var) != 0 || strcmp(m->span[i].prop, p->prop) != 0)) i++;
        if (i == CY_MAXSPAN) continue;
        if (i == m->nspan) m->span[m->nspan++] = (Span){.var = p->var, .prop = p->prop};
        const char **side = (e->op == C_GT || e->op == C_GE) != flip ? &m->span[i].lo : &m->span[i].hi;
        if (!*side) *side = text;
    }
}

/** @brief The bounds on pattern node @p i that leave the fewest of @p best candidates, with their number in @p hits; NULL when a scan is as good. */
static const Span *pick_span(const Run *m, const Level *l, size_t i, size_t best, size_t *hits) {
    const Span *pick = NULL;
    *hits = best / CY_SPAN_SHARE;
    for (size_t s = 0; s < m->nspan && l->nvar[i]; s++) {
        const Span *x = &m->span[s];
        long n = strcmp(x->var, l->nvar[i]) == 0 ? kg_prop_range_locked(m->kg, x->prop, x->lo, x->hi, NULL, *hits) : -1;
        if (n < 0 || (size_t)n > *hits) continue;
        *hits = (size_t)n;
        pick = x;
    }
    return pick;
}

/** An entity and where the scan that it is found without would meet it. */
typedef struct { uint64_t place, id; } Placed;

static int placed_cmp(const void *a, const void *b) { return gdb_u64_cmp(&((const Placed *)a)->place, &((const Placed *)b)->place); }

/**
 * @brief The at most @p hits entities within @p x that a scan of @p label, or of everything for NULL, meets after entity
 * @p last, in its order; the caller frees *@p out. How many, or SIZE_MAX without memory.
 */
static size_t span_ids(const Run *m, const Span *x, size_t hits, const char *label, uint64_t last, uint64_t **out) {
    uint64_t *ids = (uint64_t *)gv_alloc((hits + 1) * 2 * sizeof(uint64_t)), *places = ids ? ids + hits + 1 : NULL;
    Placed *v = (Placed *)gv_alloc((hits + 1) * sizeof(Placed));
    long n = ids && v ? kg_prop_range_locked(m->kg, x->prop, x->lo, x->hi, ids, hits) : -1;
    size_t kept = SIZE_MAX;
    if (n >= 0 && (size_t)n <= hits) {
        ids[n] = last;
        if (gdb_places(m->kg->g, label, ids, (size_t)n + 1, places) == 0) kept = 0;
    }
    for (long i = 0; kept != SIZE_MAX && i < n; i++)
        if (places[i] != UINT64_MAX && places[i] > places[n]) v[kept++] = (Placed){places[i], ids[i]};
    if (kept != SIZE_MAX && kept > 1) qsort(v, kept, sizeof(*v), placed_cmp);
    for (size_t i = 0; kept != SIZE_MAX && i < kept; i++) ids[i] = v[i].id;
    gv_free(v);
    *out = ids;
    return kept;
}

/** @brief Cheapest source of candidates for pattern node @p i given @p in, with an upper bound on their number. */
static size_t node_plan(const Run *m, const Level *l, size_t i, const Row *in, Source *src, const char **key, const char **val) {
    const Node *n = &l->p->node[i];
    if (cy_row_find(in, l->nvar[i])) { *src = CS_BOUND; return 1; }
    size_t best = kg_entity_count_locked(m->kg);
    *src = CS_ALL;
    if (n->label) {
        *src = CS_TYPE;
        best = kg_type_count_locked(m->kg, n->label);
    }
    if (l->seed[i].known && l->seed[i].n <= best) {
        *src = CS_IDS;
        best = l->seed[i].n;
    }
    for (size_t j = 0; j <= n->props.np; j++) {
        const char *k = j < n->props.np ? n->props.pk[j] : l->seed_key[i], *v = j < n->props.np ? n->props.pv[j] : l->seed_val[i];
        if (!k) continue;
        Source s;
        size_t c = v ? probe_count(m->kg, k, v, &s) : 0;
        if (!v) return 0;
        if (c > best || c == SIZE_MAX) continue;
        best = c;
        *src = s;
        *key = k;
        *val = v;
    }
    for (size_t c = 0; c < 2 * m->ncond && l->nvar[i]; c++) {
        const Expr *e = m->cond[c / 2];
        const Opd *p = c % 2 ? &e->b : &e->a, *o = c % 2 ? &e->a : &e->b;
        if (e->k != EX_CMP || e->op != C_EQ || p->k != OPD_PROP || !p->prop || strcmp(p->var, l->nvar[i]) != 0 ||
            o->k != OPD_PROP || !o->prop || !cy_row_find(in, o->var)) continue;
        int found;
        const char *text = cy_ref(o, in, &found);
        double d;
        if (!found) continue;
        if (!text[0]) return 0;
        if (cy_is_num(text, &d) && !(text = number_text(m, p->prop, d))) continue;
        Source s;
        size_t n_ids = probe_count(m->kg, p->prop, text, &s);
        if (n_ids > best || n_ids == SIZE_MAX) continue;
        best = n_ids;
        *src = s;
        *key = p->prop;
        *val = text;
    }
    return best;
}

/** @brief Up to @p max candidates of pattern node @p i from the index @p src that node_plan() chose; how many. */
static size_t source_ids(const Run *m, const Level *l, size_t i, Source src, const char *key, const char *val, uint64_t *ids, size_t max) {
    if (src == CS_NAME) return kg_find_entities_by_name_locked(m->kg, val, ids, max);
    if (src == CS_PROP) return kg_find_entities_by_prop_locked(m->kg, key, val, ids, max);
    if (src == CS_TYPE) return kg_find_entities_by_type_locked(m->kg, l->p->node[i].label, ids, max);
    return kg_all_entity_ids_locked(m->kg, ids, max);
}

/** @brief Whether the row or an index leaves a single entity for pattern node @p i, which goes to @p id. */
static int only_candidate(const Run *m, const Level *l, size_t i, uint64_t *id) {
    Source src;
    const char *key = NULL, *val = NULL;
    if (node_plan(m, l, i, &l->row, &src, &key, &val) != 1) return 0;
    if (src == CS_BOUND) {
        const Bind *b = cy_row_find(&l->row, l->nvar[i]);
        *id = b->id;
        return !b->is_rel && !b->is_val;
    }
    if (src == CS_IDS) { *id = l->seed[i].v[0]; return 1; }
    return source_ids(m, l, i, src, key, val, id, 1) == 1;
}

/** @brief Note after which step of level @p k each open condition has all its variables. */
static void plan_conds(Run *m, size_t k) {
    Level *l = &m->lv[k];
    size_t n = l->row.n;
    for (size_t c = 0; c < m->ncond; c++)
        if (m->cond_level[c] == k) m->cond_level[c] = CY_LATER;
    for (size_t s = 0; s <= l->p->nn; s++) {
        if (s > 0) {
            size_t i = l->order[s - 1];
            Bind b = {.var = l->nvar[i]};
            if (b.var && !cy_row_find(&l->row, b.var)) (void)cy_row_push(&l->row, b);
            size_t ri = s == 1 ? CY_MAXNODE : i > l->order[0] ? i - 1 : i;
            b.var = ri < CY_MAXNODE ? l->rvar[ri] : NULL;
            if (b.var && !cy_row_find(&l->row, b.var)) (void)cy_row_push(&l->row, b);
        }
        if (s == l->p->nn && l->pathvar) (void)cy_row_push(&l->row, (Bind){.var = l->pathvar});
        for (size_t c = 0; c < m->ncond; c++) {
            if (m->cond_level[c] <= k) continue;
            if (expr_bound(m->cond[c], &l->row) != 1) continue;
            m->cond_level[c] = (unsigned char)k;
            m->cond_step[c] = (unsigned char)s;
        }
    }
    l->row.n = n;
}

/** @brief Whether the conditions first decidable at step @p s of level @p k hold. */
static int conds_hold(const Run *m, size_t k, size_t s, const Row *row) {
    for (size_t c = 0; c < m->ncond; c++)
        if (m->cond_level[c] == k && (k == CY_LATER || m->cond_step[c] == s) && !cy_eval_expr(m->cond[c], row)) return 0;
    return 1;
}

/** @brief Whether entity @p id satisfies the label and inline properties of @p n. */
static int node_ok(const GV_KnowledgeGraph *kg, const Node *n, uint64_t id) {
    const NodeEntry *e = gdb_find_node_entry(kg->g, id);
    const KG_EntityExt *x = e ? (const KG_EntityExt *)e->ext : NULL;
    if (!x) return 0;
    for (size_t i = 0; i < n->nlabels; i++)
        if (!graph_node_has_label(&e->node, n->labels[i])) return 0;
    for (size_t i = 0; i < n->props.np; i++) {
        const char *key = n->props.pk[i];
        const char *have = strcmp(key, KG_NAME_KEY) == 0 ? x->view.name : kg_get_entity_prop_locked(kg, id, key);
        if (!have || !n->props.pv[i] || strcmp(have, n->props.pv[i]) != 0) return 0;
    }
    return 1;
}

/** @brief Whether relation @p id of type @p pred satisfies the types and inline properties of @p r. */
static int rel_ok(const GV_KnowledgeGraph *kg, const Rel *r, uint64_t id, const char *pred) {
    if (r->ntypes > 1) {
        size_t i = 0;
        while (i < r->ntypes && strcmp(r->types[i], pred) != 0) i++;
        if (i == r->ntypes) return 0;
    }
    for (size_t i = 0; i < r->props.np; i++) {
        const char *have = kg_get_relation_prop_locked(kg, id, r->props.pk[i]);
        if (!have || !r->props.pv[i] || strcmp(have, r->props.pv[i]) != 0) return 0;
    }
    return 1;
}

/** @brief Whether the trail in use for variable-length hop @p i of @p l passes over relation @p id. */
static int on_trail(const Level *l, size_t i, uint64_t id) {
    const Reach *r = &l->reach[i];
    for (size_t at = l->vend[i]; at != 0; at = r->step[at].parent) if (r->step[at].rel == id) return 1;
    return 0;
}

/** @brief Whether this clause already uses relation @p id: a match passes over a relationship once. */
static int rel_used(const Run *m, size_t k, uint64_t id) {
    if (id == m->ban) return 1;
    for (size_t j = 0; j <= k; j++)
        for (size_t i = 0; i + 1 < m->lv[j].p->nn; i++)
            if (m->lv[j].rid[i] == id || on_trail(&m->lv[j], i, id)) return 1;
    return 0;
}

/** Hops of a node; a relationship from node @c self to itself is taken once, 0 to take it both ways. */
typedef struct { Hops *out; uint64_t self; } HopsOf;

static int collect_hop(const GV_KGHop *h, void *ctx) {
    const HopsOf *of = (const HopsOf *)ctx;
    Hops *v = of->out;
    if (h->neighbor_id == of->self && !h->outgoing) return 0;
    if (cy_reserve(&v->v, sizeof(Hop), v->n, &v->cap) != 0) return 1;
    v->v[v->n++] = (Hop){h->neighbor_id, h->relation_id, h->predicate};
    return 0;
}

/** @brief Relationships of @p id that fit @p r walked in direction @p dir. */
static void expand(const Run *m, const Rel *r, int dir, uint64_t id, Hops *out) {
    out->n = 0;
    kg_for_each_hop_locked(m->kg, id, dir, r->ntypes == 1 ? r->type : NULL, collect_hop, &(HopsOf){out, dir == 0 ? id : 0});
}

/** @brief Number of relationships of @p id in direction @p dir, of any type. */
static size_t hop_count(const Run *m, int dir, uint64_t id) {
    GV_GdbAdj a;
    if (gdb_node_adj(m->kg->g, id, &a) != 0) return 0;
    return (dir >= 0 ? a.out_count : 0) + (dir <= 0 ? a.in_count : 0);
}

/** @brief expand() from @p from to pattern node @p i, read from the other end when that is one entity with fewer relationships. */
static void expand_to(const Run *m, const Level *l, size_t i, const Rel *r, int dir, uint64_t from, Hops *out) {
    uint64_t end;
    size_t many = hop_count(m, dir, from), n = 0;
    if (many > CY_MANY_HOPS && only_candidate(m, l, i, &end) && end != from && hop_count(m, -dir, end) < many) {
        expand(m, r, -dir, end, out);
        for (size_t j = 0; j < out->n; j++)
            if (out->v[j].id == from) out->v[n++] = (Hop){end, out->v[j].rel, out->v[j].pred};
        out->n = n;
        if (n <= 1) return;
    }
    expand(m, r, dir, from, out);
}

/** @brief Append an entry to @p r; its slot, or SIZE_MAX on OOM. */
static size_t reach_add(Reach *r, uint64_t id, uint64_t rel, const char *pred, size_t parent) {
    if (cy_reserve(&r->step, sizeof(Step), r->n, &r->cap) != 0) return SIZE_MAX;
    r->step[r->n] = (Step){id, rel, pred, parent};
    return r->n++;
}

static void reach_end(Reach *r, size_t slot) {
    if (slot == SIZE_MAX || cy_reserve(&r->end, sizeof(size_t), r->nend, &r->cend) != 0) return;
    r->end[r->nend++] = slot;
}

static void reach_free(Reach *r) {
    gv_free(r->step);
    gv_free(r->end);
}

/** Nodes at the end of some walk of each length, found level by level. */
typedef struct { GV_GdbSeen has; uint64_t *id; size_t n, cap; } Layer;

typedef struct { Run *m; const Rel *r; int back; Layer *layer; Hops *hops; uint64_t *rel, *id; const char **pred; } Trail;

/** @brief Extend a trail back from @p id at distance @p d towards the start, never using a relationship twice. */
static int trail_back(Trail *t, size_t k, uint64_t id, size_t d, size_t len) {
    t->id[d] = id;
    if (d == 0) return 1;
    Hops *h = &t->hops[d];
    expand(t->m, t->r, t->back, id, h);
    for (size_t i = 0; i < h->n; i++) {
        if (++t->m->trail_steps > CY_TRAIL_STEPS) return 0;
        if (!gdb_seen_has(&t->layer[d - 1].has, h->v[i].id) || !rel_ok(t->m->kg, t->r, h->v[i].rel, h->v[i].pred) ||
            rel_used(t->m, k, h->v[i].rel)) continue;
        size_t u = d;
        while (u < len && t->rel[u] != h->v[i].rel) u++;
        if (u < len) continue;
        t->rel[d - 1] = h->v[i].rel;
        t->pred[d - 1] = h->v[i].pred;
        if (trail_back(t, k, h->v[i].id, d - 1, len)) return 1;
    }
    return 0;
}

/** @brief Add ends nearer than the minimum length that a longer trail still reaches, e.g. both ways round a triangle. */
static void reach_long(Run *m, size_t k, const Rel *r, int dir, Hops *hops, Reach *out, const GV_GdbSeen *farthest) {
    size_t minh = (size_t)r->minh, maxh = (size_t)r->maxh < minh + CY_TRAIL_EXTRA ? (size_t)r->maxh : minh + CY_TRAIL_EXTRA;
    if (minh > CY_MAX_TOKENS) { snprintf(m->q->err, CY_ERR, "minimum path length too large"); m->stop = 1; return; }
    uint64_t limit = m->kg->g->next_node_id, start = out->step[0].id;
    Layer *layer = (Layer *)gv_calloc(maxh + 1, sizeof(Layer));
    Trail t = {.m = m, .r = r, .back = -dir, .layer = layer};
    t.hops = (Hops *)gv_calloc(maxh + 1, sizeof(Hops));
    t.rel = (uint64_t *)gv_calloc(maxh + 1, sizeof(uint64_t));
    t.id = (uint64_t *)gv_calloc(maxh + 1, sizeof(uint64_t));
    t.pred = (const char **)gv_calloc(maxh + 1, sizeof(char *));
    GV_GdbSeen done;
    int ok = layer && t.hops && t.rel && t.id && t.pred, have_done = gdb_seen_init(&done, limit, 0) == 0;
    ok = ok && have_done;
    for (size_t d = 0; ok && d <= maxh; d++) {
        Layer *y = &layer[d];
        ok = gdb_seen_init(&y->has, limit, 0) == 0;
        const Layer *x = d ? &layer[d - 1] : NULL;
        for (size_t i = 0; ok && i < (x ? x->n : 1); i++) {
            hops->n = 0;
            if (x) expand(m, r, dir, x->id[i], hops);
            else ok = collect_hop(&(GV_KGHop){.neighbor_id = start, .predicate = ""}, &(HopsOf){hops, 0}) == 0;
            for (size_t j = 0; ok && j < hops->n; j++) {
                if (x && (!rel_ok(m->kg, r, hops->v[j].rel, hops->v[j].pred) || rel_used(m, k, hops->v[j].rel))) continue;
                int fresh = gdb_seen_add(&y->has, hops->v[j].id);
                ok = fresh >= 0 && cy_reserve(&y->id, sizeof(uint64_t), y->n, &y->cap) == 0;
                if (ok && fresh) y->id[y->n++] = hops->v[j].id;
            }
        }
        for (size_t i = 0; ok && d >= minh && i < y->n; i++) {
            uint64_t id = y->id[i];
            if (gdb_seen_has(farthest, id) || gdb_seen_has(&done, id) || !trail_back(&t, k, id, d, d)) continue;
            ok = gdb_seen_add(&done, id) >= 0;
            size_t at = 0;
            for (size_t s = 1; s <= d && at != SIZE_MAX; s++) at = reach_add(out, t.id[s], t.rel[s - 1], t.pred[s - 1], at);
            reach_end(out, at);
        }
    }
    if (!ok) m->q->oom = 1;
    if (m->trail_steps > CY_TRAIL_STEPS && !m->q->err[0]) {
        snprintf(m->q->err, CY_ERR, "variable-length pattern has too many paths; lower its minimum length");
        m->stop = 1;
    }
    for (size_t d = 0; d <= maxh; d++) {
        if (layer) { if (layer[d].has.slots) gdb_seen_free(&layer[d].has); gv_free(layer[d].id); }
        if (t.hops) gv_free(t.hops[d].v);
    }
    if (have_done) gdb_seen_free(&done);
    gv_free(layer); gv_free(t.hops); gv_free(t.rel); gv_free(t.id); gv_free(t.pred);
}

/**
 * @brief Add the start as an end when a cycle of undirected relationships leads back to it: the shortest one is
 * closed by a relationship between nodes that the search reached over different first relationships.
 */
static void reach_cycle(Run *m, size_t k, const Rel *r, Hops *hops, Reach *out) {
    size_t n = out->n, best = (size_t)r->maxh + 1, from = 0, to = 0;
    uint64_t via = 0;
    const char *pred = NULL;
    size_t *root = (size_t *)gv_alloc(2 * n * sizeof(size_t)), *len = root ? root + n : NULL;
    GV_IdMap slot;
    memset(&slot, 0, sizeof(slot));
    int ok = root != NULL;
    for (size_t i = 0; ok && i < n; i++) {
        root[i] = i == 0 || out->step[i].parent == 0 ? i : root[out->step[i].parent];
        len[i] = i ? len[out->step[i].parent] + 1 : 0;
        ok = gv_id_map_put(&slot, out->step[i].id, i) == 0;
    }
    for (size_t i = 1; ok && i < n && 2 * len[i] < best; i++) {
        expand(m, r, 0, out->step[i].id, hops);
        for (size_t j = 0; j < hops->n; j++) {
            size_t v = gv_id_map_get(&slot, hops->v[j].id);
            if (v == GV_ID_MAP_NONE || v == 0 || root[v] == root[i] || len[i] + len[v] + 1 >= best) continue;
            if (!rel_ok(m->kg, r, hops->v[j].rel, hops->v[j].pred) || rel_used(m, k, hops->v[j].rel)) continue;
            best = len[i] + len[v] + 1;
            from = i;
            to = v;
            via = hops->v[j].rel;
            pred = hops->v[j].pred;
        }
    }
    if (ok && pred) {
        size_t at = reach_add(out, out->step[to].id, via, pred, from);
        for (size_t v = to; v != 0 && at != SIZE_MAX; v = out->step[v].parent)
            at = reach_add(out, out->step[out->step[v].parent].id, out->step[v].rel, out->step[v].pred, at);
        reach_end(out, at);
    }
    if (!ok) m->q->oom = 1;
    gv_id_map_free(&slot);
    gv_free(root);
}

/**
 * @brief Ends of variable-length hop @p r from @p start: each node once, by its shortest trail of an allowed length.
 * With @p goal the search may stop once that node is reached.
 */
static void reach_run(Run *m, size_t k, const Rel *r, int dir, uint64_t start, const uint64_t *goal, Hops *hops, Reach *out) {
    out->n = out->nend = 0;
    GV_GdbSeen seen, farthest;
    if (gdb_seen_init(&seen, m->kg->g->next_node_id, 0) != 0) { m->q->oom = 1; return; }
    if (gdb_seen_init(&farthest, m->kg->g->next_node_id, 0) != 0) { gdb_seen_free(&seen); m->q->oom = 1; return; }
    int closed = 0, nearby = r->minh <= 1, hit = 0;
    size_t lo = 0;
    if (reach_add(out, start, 0, "", 0) == 0) (void)gdb_seen_add(&seen, start);
    if (r->minh == 0) { reach_end(out, 0); closed = 1; hit = goal && *goal == start; }
    for (int depth = 1; !hit && depth <= r->maxh && lo < out->n && !m->q->oom; depth++) {
        size_t hi = out->n;
        for (size_t i = lo; i < hi && !hit; i++) {
            if (i > 0 && out->step[i].id == start) continue;
            expand(m, r, dir, out->step[i].id, hops);
            for (size_t j = 0; j < hops->n && !hit; j++) {
                const Hop *h = &hops->v[j];
                int back = h->id == start;
                if (back ? closed || !nearby || (depth == 2 && h->rel == out->step[i].rel) : gdb_seen_has(&seen, h->id)) continue;
                if (!rel_ok(m->kg, r, h->rel, h->pred) || rel_used(m, k, h->rel)) continue;
                if (back) closed = 1;
                else if (gdb_seen_add(&seen, h->id) < 0) m->q->oom = 1;
                size_t at = reach_add(out, h->id, h->rel, h->pred, i);
                if (depth < r->minh) continue;
                reach_end(out, at);
                if (!nearby && gdb_seen_add(&farthest, h->id) < 0) m->q->oom = 1;
                hit = goal && *goal == h->id;
            }
        }
        lo = hi;
    }
    if (nearby && dir == 0 && !closed && r->maxh > 2 && (!goal || *goal == start) && !m->q->oom) reach_cycle(m, k, r, hops, out);
    if (!nearby && !hit && !m->q->oom) reach_long(m, k, r, dir, hops, out, &farthest);
    gdb_seen_free(&seen);
    gdb_seen_free(&farthest);
}

/** One side of a search from both ends: nodes with the slot each was entered from. */
typedef struct { Reach r; GV_IdMap at; size_t lo; int dir; } Side;

/** @brief Take one more level on side @p a; the slots where it meets @p b, or 0 with *@p hit at SIZE_MAX. */
static int side_step(Run *m, size_t k, const Rel *r, Side *a, const Side *b, Hops *hops, size_t *from, size_t *hit) {
    size_t hi = a->r.n;
    for (size_t i = a->lo; i < hi; i++) {
        expand(m, r, a->dir, a->r.step[i].id, hops);
        for (size_t j = 0; j < hops->n; j++) {
            const Hop *h = &hops->v[j];
            if (gv_id_map_get(&a->at, h->id) != GV_ID_MAP_NONE || !rel_ok(m->kg, r, h->rel, h->pred) || rel_used(m, k, h->rel)) continue;
            size_t at = reach_add(&a->r, h->id, h->rel, h->pred, i), other = gv_id_map_get(&b->at, h->id);
            if (at == SIZE_MAX || gv_id_map_put(&a->at, h->id, at) != 0) { m->q->oom = 1; return -1; }
            if (other == GV_ID_MAP_NONE) continue;
            *from = at;
            *hit = other;
            return 1;
        }
    }
    a->lo = hi;
    return 0;
}

/**
 * @brief Fill @p out with a shortest trail for hop @p r from @p start to another node @p end over unused
 * relationships. Both ends are searched, the smaller side first, so a node that is cut off ends it early.
 */
static void reach_detour(Run *m, size_t k, const Rel *r, int dir, uint64_t start, uint64_t end, Hops *hops, Reach *out) {
    Side side[2] = {{.dir = dir}, {.dir = -dir}};
    size_t slot[2] = {0, 0};
    int hit = 0;
    out->n = out->nend = 0;
    for (int s = 0; s < 2; s++)
        if (reach_add(&side[s].r, s ? end : start, 0, "", 0) != 0 || gv_id_map_put(&side[s].at, s ? end : start, 0) != 0) m->q->oom = 1;
    for (int depth = 1; !hit && depth <= r->maxh && !m->q->oom; depth++) {
        size_t w0 = side[0].r.n - side[0].lo, w1 = side[1].r.n - side[1].lo;
        if (w0 == 0 || w1 == 0) break;
        int s = w1 < w0;
        hit = side_step(m, k, r, &side[s], &side[!s], hops, &slot[s], &slot[!s]);
    }
    if (hit > 0 && reach_add(out, start, 0, "", 0) == 0) {
        const Reach *x = &side[0].r;
        size_t at = 0;
        for (size_t v = slot[0]; v != 0; v = x->step[v].parent) reach_end(&side[0].r, v);
        for (size_t d = x->nend; d-- > 0 && at != SIZE_MAX;) at = reach_add(out, x->step[x->end[d]].id, x->step[x->end[d]].rel, x->step[x->end[d]].pred, at);
        for (size_t v = slot[1]; v != 0 && at != SIZE_MAX; v = side[1].r.step[v].parent)
            at = reach_add(out, side[1].r.step[side[1].r.step[v].parent].id, side[1].r.step[v].rel, side[1].r.step[v].pred, at);
        reach_end(out, at);
    }
    for (int s = 0; s < 2; s++) {
        reach_free(&side[s].r);
        gv_id_map_free(&side[s].at);
    }
}

/** @brief Add the next level, @p depth, to side @p a; the slot of its first node that @p stop (may be NULL) holds, else SIZE_MAX. */
static size_t side_level(Run *m, size_t k, const Rel *r, Side *a, size_t depth, const Side *stop, Hops *hops) {
    size_t hi = a->r.n;
    for (size_t i = a->lo; i < hi; i++) {
        expand(m, r, a->dir, a->r.step[i].id, hops);
        for (size_t j = 0; j < hops->n; j++) {
            const Hop *h = &hops->v[j];
            if (gv_id_map_get(&a->at, h->id) != GV_ID_MAP_NONE || !rel_ok(m->kg, r, h->rel, h->pred) || rel_used(m, k, h->rel)) continue;
            size_t at = reach_add(&a->r, h->id, h->rel, h->pred, i);
            if (at == SIZE_MAX || gv_id_map_put(&a->at, h->id, depth) != 0) { m->q->oom = 1; return SIZE_MAX; }
            if (stop && gv_id_map_get(&stop->at, h->id) != GV_ID_MAP_NONE) return at;
        }
    }
    a->lo = hi;
    return SIZE_MAX;
}

/** @brief Relationships to read for the next level of side @p a. */
static size_t side_cost(const Run *m, const Side *a) {
    size_t n = 0;
    for (size_t i = a->lo; i < a->r.n; i++) n += hop_count(m, a->dir, a->r.step[i].id);
    return n;
}

/**
 * @brief Fill @p out with the trail reach_run() finds from @p start to another node @p end, searching whole levels from
 * both ends, the cheaper one first. That trail takes the earliest relationship at every node that still leads to the end
 * in time: up to the meeting point it is the first search's own, from there it follows the distances of the second.
 */
static void reach_between(Run *m, size_t k, const Rel *r, int dir, uint64_t start, uint64_t end, Hops *hops, Reach *out) {
    Side side[2] = {{.dir = dir}, {.dir = -dir}};
    size_t cost[2], far = 0, meet = SIZE_MAX;
    out->n = out->nend = 0;
    for (int s = 0; s < 2; s++) {
        if (reach_add(&side[s].r, s ? end : start, 0, "", 0) != 0 || gv_id_map_put(&side[s].at, s ? end : start, 0) != 0) m->q->oom = 1;
        cost[s] = side_cost(m, &side[s]);
    }
    for (size_t depth = 1; meet == SIZE_MAX && depth <= (size_t)r->maxh && cost[0] && cost[1] && !m->q->oom; depth++) {
        int s = cost[1] < cost[0];
        if (s) far++;
        meet = side_level(m, k, r, &side[s], s ? far : depth - far, s ? NULL : &side[1], hops);
        int met = 0;
        for (size_t i = side[1].lo; s && i < side[1].r.n && !met; i++) met = gv_id_map_get(&side[0].at, side[1].r.step[i].id) != GV_ID_MAP_NONE;
        for (size_t i = side[0].lo; met && i < side[0].r.n && meet == SIZE_MAX; i++)
            if (gv_id_map_get(&side[1].at, side[0].r.step[i].id) != GV_ID_MAP_NONE) meet = i;
        if (meet == SIZE_MAX) cost[s] = side_cost(m, &side[s]);
    }
    if (meet != SIZE_MAX && !m->q->oom && reach_add(out, start, 0, "", 0) == 0) {
        Reach *x = &side[0].r;
        size_t at = 0;
        for (size_t v = meet; v != 0; v = x->step[v].parent) reach_end(x, v);
        for (size_t d = x->nend; d-- > 0 && at != SIZE_MAX;) at = reach_add(out, x->step[x->end[d]].id, x->step[x->end[d]].rel, x->step[x->end[d]].pred, at);
        for (; far > 0 && at != SIZE_MAX; far--) {
            size_t j = 0;
            expand(m, r, dir, out->step[at].id, hops);
            while (j < hops->n && (gv_id_map_get(&side[1].at, hops->v[j].id) != far - 1 ||
                                   !rel_ok(m->kg, r, hops->v[j].rel, hops->v[j].pred) || rel_used(m, k, hops->v[j].rel))) j++;
            at = j < hops->n ? reach_add(out, hops->v[j].id, hops->v[j].rel, hops->v[j].pred, at) : SIZE_MAX;
        }
        reach_end(out, at);
    }
    for (int s = 0; s < 2; s++) {
        reach_free(&side[s].r);
        gv_id_map_free(&side[s].at);
    }
}

/** @brief Append a copy of @p name, "" for NULL. */
static void names_add(CyTexts *t, const char *name) { (void)cy_texts_add(t, gv_dup_cstr(name ? name : "")); }

/** @brief Append the types, and with @p nodes the inner node names, of the variable-length hop @p ri in pattern order. */
static void hop_names(const Run *m, const Level *l, size_t ri, CyTexts *rels, CyTexts *nodes) {
    const Reach *r = &l->reach[ri];
    size_t first = rels->n, nfirst = nodes ? nodes->n : 0;
    for (size_t at = l->vend[ri]; at != 0; at = r->step[at].parent) {
        names_add(rels, r->step[at].pred);
        if (nodes && r->step[at].parent != 0) {
            const GV_KGEntity *e = kg_get_entity_locked(m->kg, r->step[r->step[at].parent].id);
            names_add(nodes, e ? e->name : NULL);
        }
    }
    if (ri < l->start) return;
    for (size_t i = first, j = rels->n; i + 1 < j; i++) { char *t = rels->v[i]; rels->v[i] = rels->v[--j]; rels->v[j] = t; }
    for (size_t i = nfirst, j = nodes ? nodes->n : 0; i + 1 < j; i++) { char *t = nodes->v[i]; nodes->v[i] = nodes->v[--j]; nodes->v[j] = t; }
}

/** @brief Push the path variable of a complete pattern: its node names and relationship types in order. */
static void bind_path(const Run *m, Level *l) {
    CyTexts nodes = {0}, rels = {0};
    for (size_t i = 0; i < l->p->nn; i++) {
        const GV_KGEntity *e = kg_get_entity_locked(m->kg, l->nid[i]);
        names_add(&nodes, e ? e->name : NULL);
        if (i + 1 == l->p->nn) break;
        if (l->p->rel[i].varlen) hop_names(m, l, i, &rels, &nodes);
        else names_add(&rels, l->rpred[i]);
    }
    gv_free(l->path);
    l->path = cy_path_encode(nodes.v, nodes.n, rels.v, rels.n);
    cy_texts_free(&nodes);
    cy_texts_free(&rels);
    (void)cy_row_push(&l->row, (Bind){.var = l->pathvar, .pred = l->path, .is_val = 1, .tmp = 1});
}

/** @brief Report a match of the whole clause. */
static void match_done(Run *m, const Row *row) {
    if (!conds_hold(m, CY_LATER, 0, row) || cy_failed()) return;
    m->found = 1;
    if (m->req->count) ++*m->req->count;
    else if (m->req->fn(m->req->ctx, row) != 0) m->stop = 1;
}

/** @brief Bind entity @p id to pattern node @p i when it fits: 1, or 0. */
static int bind_node(Run *m, Level *l, size_t i, uint64_t id, int check) {
    const Bind *b = l->nvar[i] ? cy_row_find(&l->row, l->nvar[i]) : NULL;
    if (b && (b->is_rel || b->is_val || b->id != id)) return 0;
    if (check && !node_ok(m->kg, &l->p->node[i], id)) return 0;
    l->nid[i] = id;
    if (l->nvar[i] && !b) (void)cy_row_push(&l->row, (Bind){.var = l->nvar[i], .id = id});
    return 1;
}

/** A variable-length hop that took another trail for a while, and the trail to go back to. */
typedef struct { Level *l; size_t i, vend; Reach was; } Moved;

/** @brief Give a variable-length hop back the trail it had before trail_move(). */
static void trail_restore(Moved *v) {
    if (!v->l) return;
    reach_free(&v->l->reach[v->i]);
    v->l->reach[v->i] = v->was;
    v->l->vend[v->i] = v->vend;
}

/**
 * @brief Free relation @p id for the hop being matched by moving the variable-length hop that passes over it to
 * another trail between the same nodes. 1 when done, or 0 when there is none, @p id is taken by a fixed hop, or the
 * trail is visible in the row through a variable.
 */
static int trail_move(Run *m, size_t k, uint64_t id, Moved *v) {
    Level *l = NULL;
    size_t i = 0;
    for (size_t j = 0; j <= k && !l; j++)
        for (i = 0; i + 1 < m->lv[j].p->nn; i++)
            if (on_trail(&m->lv[j], i, id)) { l = &m->lv[j]; break; }
    if (!l || l->rvar[i] || l->pathvar) return 0;
    const Rel *r = &l->p->rel[i];
    int dir = i >= l->start ? r->dir : -r->dir;
    *v = (Moved){l, i, l->vend[i], l->reach[i]};
    uint64_t start = v->was.step[0].id, end = v->was.step[v->vend].id;
    memset(&l->reach[i], 0, sizeof(Reach));
    l->vend[i] = 0;
    m->ban = id;
    if (r->minh <= 1 && start != end) reach_detour(m, k, r, dir, start, end, &l->hops[i], &l->reach[i]);
    else reach_run(m, k, r, dir, start, &end, &l->hops[i], &l->reach[i]);
    m->ban = 0;
    const Reach *got = &l->reach[i];
    for (size_t e = 0; e < got->nend && !m->q->oom; e++)
        if (got->step[got->end[e]].id == end) { l->vend[i] = got->end[e]; return 1; }
    trail_restore(v);
    v->l = NULL;
    return 0;
}

/** @brief Bind the pattern position that comes @p s-th in the match order, given the ones before it. */
static void match_step(Run *m, size_t k, size_t s) {
    Level *l = &m->lv[k];
    size_t mark = l->row.n;
    if (m->stop || cy_failed()) return;
    if (s == l->p->nn) {
        if (l->pathvar) bind_path(m, l);
        if (!l->pathvar || conds_hold(m, k, s, &l->row)) match_level(m, k + 1, &l->row);
        l->row.n = mark;
        return;
    }
    size_t i = l->order[s];
    int right = i > l->order[0];
    size_t from = right ? i - 1 : i + 1, ri = right ? i - 1 : i;
    const Rel *r = &l->p->rel[ri];
    int dir = right ? r->dir : -r->dir;
    int last = s + 1 == l->p->nn && l->pathvar;

    if (r->varlen) {
        Reach *e = &l->reach[ri];
        l->vend[ri] = 0;
        const Bind *goal = l->nvar[i] ? cy_row_find(&l->row, l->nvar[i]) : NULL;
        uint64_t end;
        if (r->minh <= 1 && only_candidate(m, l, i, &end) && end != l->nid[from]) reach_between(m, k, r, dir, l->nid[from], end, &l->hops[ri], e);
        else reach_run(m, k, r, dir, l->nid[from], goal ? &goal->id : NULL, &l->hops[ri], e);
        for (size_t j = 0; j < e->nend && !m->stop; j++) {
            l->vend[ri] = e->end[j];
            if (l->rvar[ri]) {
                CyTexts rels = {0};
                hop_names(m, l, ri, &rels, NULL);
                gv_free(l->list[ri]);
                l->list[ri] = cy_list_encode(rels.v, rels.n);
                cy_texts_free(&rels);
                (void)cy_row_push(&l->row, (Bind){.var = l->rvar[ri], .pred = l->list[ri], .is_val = 1, .tmp = 1});
            }
            if (bind_node(m, l, i, e->step[e->end[j]].id, 1) && (last || conds_hold(m, k, s + 1, &l->row))) match_step(m, k, s + 1);
            l->row.n = mark;
        }
        l->vend[ri] = 0;
        return;
    }

    Hops *h = &l->hops[ri];
    const Bind *same = l->rvar[ri] ? cy_row_find(&l->row, l->rvar[ri]) : NULL;
    uint64_t want = same ? same->id : 0;
    int fixed = same != NULL, usable = !same || same->is_rel;
    expand_to(m, l, i, r, dir, l->nid[from], h);
    for (size_t j = 0; j < h->n && usable && !m->stop; j++) {
        const Hop *hop = &h->v[j];
        if ((fixed && hop->rel != want) || !rel_ok(m->kg, r, hop->rel, hop->pred)) continue;
        Moved moved = {0};
        if (!fixed && rel_used(m, k, hop->rel) && !trail_move(m, k, hop->rel, &moved)) continue;
        if (l->rvar[ri] && !fixed) (void)cy_row_push(&l->row, (Bind){.var = l->rvar[ri], .pred = hop->pred, .id = hop->rel, .is_rel = 1});
        if (bind_node(m, l, i, hop->id, 1)) {
            l->rid[ri] = hop->rel;
            l->rpred[ri] = hop->pred;
            if (last || conds_hold(m, k, s + 1, &l->row)) match_step(m, k, s + 1);
            l->rid[ri] = 0;
        }
        trail_restore(&moved);
        l->row.n = mark;
    }
}

/** @brief Set @p n to the matches of the last pattern @p k when the counts the graph keeps tell; 1, or 0 to match. */
static int pattern_count(const Run *m, size_t k, const Row *in, size_t *n) {
    const Level *l = &m->lv[k];
    const Node *a = &l->p->node[0], *b = &l->p->node[1];
    const Rel *r = &l->p->rel[0];
    if (!m->req->count || k + 1 != m->req->npat || l->p->nn > 2 || a->props.np || a->nlabels > 1 || cy_row_find(in, l->nvar[0])) return 0;
    for (size_t c = 0; c < m->ncond; c++) if (m->cond_level[c] >= k) return 0;
    if (l->p->nn == 1) {
        *n = a->label ? kg_type_count_locked(m->kg, a->label) : kg_entity_count_locked(m->kg);
        return 1;
    }
    if (k > 0 || a->label || b->label || b->props.np || r->props.np || r->varlen || r->dir == 0 || r->ntypes > 1 ||
        cy_row_find(in, l->nvar[1]) || cy_row_find(in, l->rvar[0]) || (l->nvar[0] && l->nvar[0] == l->nvar[1]) ||
        (l->rvar[0] && (l->rvar[0] == l->nvar[0] || l->rvar[0] == l->nvar[1]))) return 0;
    *n = kg_predicate_count_locked(m->kg, r->ntypes ? r->type : NULL);
    return 1;
}

/** @brief Match pattern @p k with its first node bound to each of the @p n entities @p ids in turn. */
static void match_from(Run *m, size_t k, const uint64_t *ids, size_t n, int check) {
    Level *l = &m->lv[k];
    size_t mark = l->row.n;
    int last = l->p->nn == 1 && l->pathvar;
    for (size_t c = 0; c < n && !m->stop && !m->q->oom; c++) {
        if (bind_node(m, l, l->start, ids[c], check) && (last || conds_hold(m, k, 1, &l->row))) match_step(m, k, 1);
        l->row.n = mark;
    }
}

/** @brief Match pattern @p k and those after it for the row @p in. */
static void match_level(Run *m, size_t k, const Row *in) {
    if (k == m->req->npat) { match_done(m, in); return; }
    Level *l = &m->lv[k];
    Pattern *p = l->p;
    size_t all;
    if (pattern_count(m, k, in, &all)) {
        *m->req->count += all;
        if (all) m->found = 1;
        return;
    }
    l->row.n = 0;
    for (size_t i = 0; i < in->n; i++) if (cy_row_push(&l->row, in->b[i]) != 0) return;
    for (size_t i = 0; i < p->nn; i++) {
        cy_props_resolve(&p->node[i].props, in);
        if (i + 1 < p->nn) cy_props_resolve(&p->rel[i].props, in);
    }
    Source src = CS_ALL;
    size_t start = 0, best = SIZE_MAX;
    const char *key = NULL, *val = NULL;
    for (size_t i = 0; i < p->nn; i++) {
        Source s;
        const char *kk = NULL, *vv = NULL;
        size_t est = node_plan(m, l, i, in, &s, &kk, &vv);
        if (est < best) { best = est; start = i; src = s; key = kk; val = vv; }
    }
    if (best == 0) return;
    if (l->start != start || l->planned_n != in->n + 1) {
        size_t n = 0;
        l->order[n++] = start;
        for (size_t i = start + 1; i < p->nn; i++) l->order[n++] = i;
        for (size_t i = start; i-- > 0;) l->order[n++] = i;
        l->start = start;
        l->planned_n = in->n + 1;
        plan_conds(m, k);
    }
    if (!conds_hold(m, k, 0, &l->row)) return;

    const Node *n = &p->node[start];
    uint64_t one, *ids = &one;
    size_t got = 1, most = best;
    const Span *span = src == CS_TYPE || src == CS_ALL ? pick_span(m, l, start, best, &most) : NULL;
    if (!span) most = best;
    if (most == 0) return;
    if (src == CS_BOUND) {
        const Bind *b = cy_row_find(in, l->nvar[start]);
        if (b->is_rel || b->is_val) return;
        one = b->id;
    } else if (src == CS_IDS) {
        ids = l->seed[start].v;
        got = best;
    } else {
        ids = (uint64_t *)gv_alloc(most * sizeof(uint64_t));
        if (!ids) { m->q->oom = 1; return; }
        got = source_ids(m, l, start, src, key, val, ids, most);
    }
    int check = src == CS_ALL ? 0 : src != CS_TYPE || n->props.np > 0 || n->nlabels > 1;
    if (n->props.np > 0) check = 1;
    match_from(m, k, ids, got, check);
    if (span && got == most && !m->stop && !cy_failed()) {
        uint64_t *rest = NULL;
        size_t n_rest = span_ids(m, span, most, src == CS_TYPE ? n->label : NULL, ids[got - 1], &rest);
        if (n_rest == SIZE_MAX) m->q->oom = 1;
        else match_from(m, k, rest, n_rest, 1);
        gv_free(rest);
    }
    if (ids != &one && src != CS_IDS) gv_free(ids);
}

/** @brief Bind every variable of the clause that is not in @p row to null. */
static void bind_nulls(Row *row, const CyMatch *req) {
    for (size_t k = 0; k < req->npat; k++) {
        const Pattern *p = &req->pats[k];
        for (size_t i = 0; i < p->nn; i++) {
            if (p->node[i].var && !cy_row_find(row, p->node[i].var)) (void)cy_row_bind_val(row, p->node[i].var, NULL);
            if (i + 1 < p->nn && p->rel[i].var && !cy_row_find(row, p->rel[i].var)) (void)cy_row_bind_val(row, p->rel[i].var, NULL);
        }
        if (req->pvars && req->pvars[k]) (void)cy_row_bind_val(row, req->pvars[k], NULL);
    }
}

int cy_match(const CyMatch *req, const Row *rows, size_t n) {
    CyQuery *q = cy_query();
    Run m = {.q = q, .kg = q->kg, .req = req};
    m.lv = (Level *)gv_calloc(req->npat ? req->npat : 1, sizeof(Level));
    if (!m.lv) { q->oom = 1; return -1; }
    for (size_t k = 0; k < req->npat; k++) {
        Level *l = &m.lv[k];
        l->p = &req->pats[k];
        l->pathvar = req->pvars && req->pvars[k] ? cy_intern(req->pvars[k]) : NULL;
        for (size_t i = 0; i < l->p->nn; i++) {
            l->nvar[i] = cy_intern(l->p->node[i].var);
            if (i + 1 < l->p->nn) l->rvar[i] = cy_intern(l->p->rel[i].var);
        }
    }
    split_conds(&m, req->where);
    memset(m.cond_level, CY_LATER, sizeof(m.cond_level));
    find_seeds(&m);
    find_seed_ids(&m);
    if (q->kg->prop_index) find_spans(&m);
    for (size_t r = 0; r < n && !m.stop && !cy_failed(); r++) {
        m.found = 0;
        match_level(&m, 0, &rows[r]);
        if (m.found || !req->optional || cy_failed()) continue;
        Row none = cy_row_copy(&rows[r]);
        bind_nulls(&none, req);
        if (req->fn(req->ctx, &none) != 0) m.stop = 1;
        cy_row_free(&none);
    }
    for (size_t k = 0; k < req->npat; k++) {
        Level *l = &m.lv[k];
        for (size_t i = 0; i < CY_MAXNODE; i++) {
            gv_free(l->hops[i].v); gv_free(l->list[i]); gv_free(l->seed[i].v);
            reach_free(&l->reach[i]);
        }
        gv_free(l->path);
        cy_row_free(&l->row);
    }
    gv_free(m.lv);
    return cy_failed() ? -1 : 0;
}
