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
#include "core/compat.h"   /* strcasestr shim on MinGW/MSVC */

#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include "features/cypher_internal.h"
#include "features/knowledge_graph_internal.h"
#include "features/query_rows.h"
#include "core/id_bitmap.h"
#include "core/numfmt.h"
#include <stdint.h>

#define CY_MAXPAT 16

/* engine */

struct GV_CypherEngine {
    GV_KnowledgeGraph *kg; char err[CY_ERR];
    char **pname; char **pval; size_t nparam;   /* query parameters ($name) */
    char **idx_label; char **idx_prop; size_t nidx; /* tracked CREATE INDEX declarations */
};
/* Current engine during a run() (for parameters + EXISTS pattern eval). */
static _Thread_local GV_CypherEngine *g_eng = NULL;

typedef struct { char **v; size_t n, cap; } CyNames;
static _Thread_local CyNames *g_names = NULL;

/** @brief Interned copy of @p var (NULL on OOM or outside a query). */
static const char *cy_intern(const char *var) {
    CyNames *nm = g_names;
    if (!var || !nm) return NULL;
    for (size_t i = 0; i < nm->n; i++)
        if (strcmp(nm->v[i], var) == 0) return nm->v[i];
    if (nm->n == nm->cap) {
        size_t nc = nm->cap ? nm->cap * 2 : 16;
        char **t = (char **)gv_realloc(nm->v, nc * sizeof(char *));
        if (!t) return NULL;
        nm->v = t; nm->cap = nc;
    }
    char *d = gv_dup_cstr(var);
    if (!d) return NULL;
    nm->v[nm->n++] = d;
    return d;
}

static void cy_names_free(CyNames *nm) {
    for (size_t i = 0; i < nm->n; i++) gv_free(nm->v[i]);
    gv_free(nm->v);
    nm->v = NULL; nm->n = nm->cap = 0;
}
const char *cy_param_lookup(const char *name) {
    if (!g_eng || !name) return NULL;
    for (size_t i = 0; i < g_eng->nparam; i++)
        if (strcmp(g_eng->pname[i], name) == 0) return g_eng->pval[i];
    return NULL;
}

typedef struct { const char *var; int is_rel; int is_val; uint64_t id; char *pred; } Bind;
typedef struct { Bind *b; size_t n, cap; } Row;
typedef struct { Row *r; size_t n, cap; } RowSet;

static void row_free(Row *rw) {
    for (size_t i = 0; i < rw->n; i++) gv_free(rw->b[i].pred);
    gv_free(rw->b); rw->b = NULL; rw->n = rw->cap = 0;
}
static Row row_copy(const Row *s) {
    Row d; memset(&d, 0, sizeof(d));
    size_t cap = s->n ? s->n : 1;
    d.b = (Bind *)gv_alloc(cap * sizeof(Bind));
    if (!d.b) { d.cap = 0; d.n = 0; return d; } /* OOM: degrade to empty row; cap==0 keeps binds consistent */
    d.cap = cap;
    for (size_t i = 0; i < s->n; i++) {
        d.b[i].var = s->b[i].var;
        d.b[i].is_rel = s->b[i].is_rel;
        d.b[i].is_val = s->b[i].is_val;
        d.b[i].id = s->b[i].id;
        d.b[i].pred = s->b[i].pred ? gv_dup_cstr(s->b[i].pred) : NULL;
    }
    d.n = s->n;
    return d;
}
/* Structural equality of two rows' bindings (same vars, same bound values in
 * order) - used to enforce WITH DISTINCT. */
static int row_proj_eq(const Row *a, const Row *b) {
    if (a->n != b->n) return 0;
    for (size_t i = 0; i < a->n; i++) {
        const Bind *x = &a->b[i], *y = &b->b[i];
        if ((x->var == NULL) != (y->var == NULL)) return 0;
        if (x->var && strcmp(x->var, y->var) != 0) return 0;
        if (x->is_rel != y->is_rel || x->is_val != y->is_val) return 0;
        if (x->is_val || x->is_rel) { if (strcmp(x->pred ? x->pred : "", y->pred ? y->pred : "") != 0) return 0; }
        if (!x->is_val && x->id != y->id) return 0;
    }
    return 1;
}
/** @brief Hash of a row's bindings, consistent with row_proj_eq. */
static uint64_t row_proj_hash(const Row *r) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < r->n; i++) {
        const Bind *x = &r->b[i];
        h = gv_hash_str_fold(h, x->var);
        h = (h ^ (uint64_t)(x->is_rel * 2 + x->is_val)) * 1099511628211ULL;
        if (x->is_val || x->is_rel) h = gv_hash_str_fold(h, x->pred);
        if (!x->is_val) h = (h ^ x->id) * 1099511628211ULL;
    }
    return h;
}

/** @brief row_proj_eq over two rows of a RowSet addressed by index. */
static int row_proj_eq_at(void *ctx, size_t a, size_t b) {
    const RowSet *rs = (const RowSet *)ctx;
    return row_proj_eq(&rs->r[a], &rs->r[b]);
}

static Bind *row_find(const Row *rw, const char *var) {
    if (!var) return NULL;
    for (size_t i = 0; i < rw->n; i++) if (rw->b[i].var && strcmp(rw->b[i].var, var) == 0) return &rw->b[i];
    return NULL;
}
static void row_bind_node(Row *rw, const char *var, uint64_t id) {
    if (!(var = cy_intern(var))) return;
    if (rw->n == rw->cap) {
        size_t nc = rw->cap ? rw->cap * 2 : 4;
        Bind *nb = (Bind *)gv_realloc(rw->b, nc * sizeof(Bind));
        if (!nb) return;  /* OOM: skip bind rather than deref NULL */
        rw->b = nb; rw->cap = nc;
    }
    rw->b[rw->n].var = var; rw->b[rw->n].is_rel = 0; rw->b[rw->n].is_val = 0; rw->b[rw->n].id = id; rw->b[rw->n].pred = NULL; rw->n++;
}
static void row_bind_rel(Row *rw, const char *var, const char *pred, uint64_t rel_id) {
    if (!(var = cy_intern(var))) return;
    if (rw->n == rw->cap) {
        size_t nc = rw->cap ? rw->cap * 2 : 4;
        Bind *nb = (Bind *)gv_realloc(rw->b, nc * sizeof(Bind));
        if (!nb) return;  /* OOM: skip bind rather than deref NULL */
        rw->b = nb; rw->cap = nc;
    }
    rw->b[rw->n].var = var; rw->b[rw->n].is_rel = 1; rw->b[rw->n].is_val = 0; rw->b[rw->n].id = rel_id; rw->b[rw->n].pred = gv_dup_cstr(pred); rw->n++;
}
static void row_bind_val(Row *rw, const char *var, const char *val) {
    if (!(var = cy_intern(var))) return;
    if (rw->n == rw->cap) {
        size_t nc = rw->cap ? rw->cap * 2 : 4;
        Bind *nb = (Bind *)gv_realloc(rw->b, nc * sizeof(Bind));
        if (!nb) return;  /* OOM: skip this bind rather than deref NULL */
        rw->b = nb; rw->cap = nc;
    }
    rw->b[rw->n].var = var; rw->b[rw->n].is_rel = 0; rw->b[rw->n].is_val = 1; rw->b[rw->n].id = 0; rw->b[rw->n].pred = gv_dup_cstr(val); rw->n++;
}
static void rs_add(RowSet *rs, Row rw) {
    if (rs->n == rs->cap) {
        size_t nc = rs->cap ? rs->cap * 2 : 16;
        Row *nr = (Row *)gv_realloc(rs->r, nc * sizeof(Row));
        if (!nr) { row_free(&rw); return; }  /* OOM: drop the row (freeing it) rather than deref NULL */
        rs->r = nr; rs->cap = nc;
    }
    rs->r[rs->n++] = rw;
}
static void rs_free(RowSet *rs) { for (size_t i = 0; i < rs->n; i++) row_free(&rs->r[i]); gv_free(rs->r); rs->r = NULL; rs->n = rs->cap = 0; }

static const char *cy_rel_prop(GV_KnowledgeGraph *kg, uint64_t rel_id, const char *key) {
    return kg_get_relation_prop_locked(kg, rel_id, key);
}
/** @brief Edge type for the hop scan; NULL under alternation so rel_type_match filters. */
static const char *rel_scan_type(const Rel *r) { return r->ntypes > 1 ? NULL : r->type; }
static int rel_type_match(const Rel *r, const char *pred) {
    if (r->ntypes <= 1) return 1;
    if (!pred) return 0;
    for (size_t i = 0; i < r->ntypes; i++) if (r->types[i] && strcmp(r->types[i], pred) == 0) return 1;
    return 0;
}
/** @brief 1 when edge @p rel_id satisfies the pattern's inline property constraints. */
static int rel_ok(GV_KnowledgeGraph *kg, const Rel *r, uint64_t rel_id) {
    for (size_t i = 0; i < r->np; i++) {
        const char *pv = cy_rel_prop(kg, rel_id, r->pk[i]);
        if (!pv || strcmp(pv, r->pv[i]) != 0) return 0;
    }
    return 1;
}
static int node_ok(GV_KnowledgeGraph *kg, const Node *n, uint64_t id) {
    const GV_KGEntity *e = kg_get_entity_locked(kg, id);
    if (!e) return 0;
    if (n->label && (!e->type || strcmp(e->type, n->label) != 0)) return 0;
    /* multi-label: entity type must equal every requested label (they must all
     * be identical in this single-type model, so extras beyond the first must match too). */
    for (size_t i = 0; i < n->nlabels; i++)
        if (n->labels[i] && (!e->type || strcmp(e->type, n->labels[i]) != 0)) return 0;
    for (size_t i = 0; i < n->np; i++) {
        if (strcmp(n->pk[i], "name") == 0) { if (!e->name || strcmp(e->name, n->pv[i]) != 0) return 0; }
        else { const char *pv = kg_get_entity_prop_locked(kg, id, n->pk[i]); if (!pv || strcmp(pv, n->pv[i]) != 0) return 0; }
    }
    return 1;
}

typedef enum { CS_BOUND, CS_NAME, CS_PROP, CS_TYPE, CS_ALL } CySrc;

/** @brief Pick the most selective candidate source for @p n; returns its (upper-bound) size. */
static size_t cy_node_plan(GV_KnowledgeGraph *kg, const Node *n, const Row *row,
                           CySrc *src, size_t *pi) {
    Bind *b = row_find(row, n->var);
    *pi = 0;
    if (b && !b->is_rel) { *src = CS_BOUND; return 1; }
    size_t best = kg_entity_count_locked(kg);
    *src = CS_ALL;
    for (size_t i = 0; i < n->np; i++) {
        size_t c;
        CySrc s;
        if (strcmp(n->pk[i], "name") == 0) {
            c = kg_name_count_locked(kg, n->pv[i]);
            s = CS_NAME;
        } else {
            long pc = kg_prop_index_count_locked(kg, n->pk[i], n->pv[i]);
            if (pc < 0) continue;
            c = (size_t)pc;
            s = CS_PROP;
        }
        if (c < best || *src == CS_ALL) { best = c; *src = s; *pi = i; }
    }
    if (n->label) {
        size_t c = kg_type_count_locked(kg, n->label);
        if (c < best || *src == CS_ALL) { best = c; *src = CS_TYPE; }
    }
    return best;
}

/** @brief Candidate ids for pattern node @p n from its most selective source, in a gv_alloc'd buffer; returns the count. */
static size_t node_candidates(GV_CypherEngine *eng, const Node *n, const Row *row,
                              uint64_t **out) {
    CySrc src;
    size_t pi;
    size_t cap = cy_node_plan(eng->kg, n, row, &src, &pi);
    *out = NULL;
    if (cap == 0) return 0;
    uint64_t *buf = (uint64_t *)gv_alloc(cap * sizeof(uint64_t));
    if (!buf) return 0;
    size_t got = 0;
    switch (src) {
        case CS_BOUND: buf[0] = row_find(row, n->var)->id; got = 1; break;
        case CS_NAME:  got = kg_find_entities_by_name_locked(eng->kg, n->pv[pi], buf, cap); break;
        case CS_PROP:  got = kg_find_entities_by_prop_locked(eng->kg, n->pk[pi], n->pv[pi], buf, cap); break;
        case CS_TYPE:  got = kg_find_entities_by_type_locked(eng->kg, n->label, buf, cap); break;
        case CS_ALL:   got = kg_all_entity_ids_locked(eng->kg, buf, cap); break;
    }
    *out = buf;
    return got;
}

/*
 * O(1)-per-hop edge expansion.
 *
 * Each pattern edge is expanded by walking the endpoint's pre-linked adjacency
 * arrays - a pure pointer dereference per neighbour, with no hashing, id->node
 * resolution, triple materialisation or string copies. A hop yields the
 * neighbour id and an interior pointer to the edge predicate, valid while the
 * query holds the KG lock.
 */
typedef struct { uint64_t id; uint64_t rel_id; const char *pred; } CyHop;
typedef struct {
    CyHop *buf;
    int    n;
    int    cap;
    int    oom;
} CyHopVec;

static int cy_hop_collect(const GV_KGHop *h, void *ctx) {
    CyHopVec *v = (CyHopVec *)ctx;
    if (v->n >= v->cap) {
        int nc = v->cap ? v->cap * 2 : 16;
        CyHop *tmp = (CyHop *)gv_realloc(v->buf, (size_t)nc * sizeof(CyHop));
        if (!tmp) { v->oom = 1; return 1; /* stop */ }
        v->buf = tmp;
        v->cap = nc;
    }
    v->buf[v->n].id = h->neighbor_id;
    v->buf[v->n].rel_id = h->relation_id;
    v->buf[v->n].pred = h->predicate;
    v->n++;
    return 0;
}

/* Gather the neighbours of `id` over an edge of `type`/`dir` into `vec`
 * (constant work per neighbour). Returns 0, or -1 on allocation failure. */
static int cy_expand(GV_KnowledgeGraph *kg, uint64_t id, const char *type,
                     int dir, CyHopVec *vec) {
    vec->buf = NULL; vec->n = 0; vec->cap = 0; vec->oom = 0;
    kg_for_each_hop_locked(kg, id, dir, type, cy_hop_collect, vec);
    return vec->oom ? -1 : 0;
}

/** @brief Nodes first reached from @p start at a BFS depth in [minh,maxh] over edges matching @p r walked in direction @p dir, in a gv_alloc'd buffer; returns the count. */
static size_t cy_varlen_endpoints(GV_KnowledgeGraph *kg, const Rel *r, int dir, uint64_t start,
                                  uint64_t **out) {
    *out = NULL;
    const char *scan_type = rel_scan_type(r);
    GV_IdBitmap *seen = gv_id_bitmap_create();
    size_t cap = 16, n = 0, lo = 0, first = SIZE_MAX;
    uint64_t *q = (uint64_t *)gv_alloc(cap * sizeof(uint64_t));
    if (!seen || !q || gv_id_bitmap_add(seen, start) != 0) {
        gv_id_bitmap_free(seen); gv_free(q); return 0;
    }
    q[n++] = start;
    for (int depth = 1; depth <= r->maxh && lo < n; depth++) {
        size_t hi = n;
        if (depth == (r->minh < 1 ? 1 : r->minh)) first = hi;
        for (size_t i = lo; i < hi; i++) {
            CyHopVec vec;
            if (cy_expand(kg, q[i], scan_type, dir, &vec) != 0) { gv_free(vec.buf); continue; }
            for (int ti = 0; ti < vec.n; ti++) {
                if (!rel_type_match(r, vec.buf[ti].pred)) continue;
                if (!rel_ok(kg, r, vec.buf[ti].rel_id)) continue;
                uint64_t other = vec.buf[ti].id;
                if (gv_id_bitmap_contains(seen, other)) continue;
                if (n == cap) {
                    uint64_t *nq = (uint64_t *)gv_realloc(q, cap * 2 * sizeof(uint64_t));
                    if (!nq) continue;
                    q = nq;
                    cap *= 2;
                }
                if (gv_id_bitmap_add(seen, other) != 0) continue;
                q[n++] = other;
            }
            gv_free(vec.buf);
        }
        lo = hi;
    }
    gv_id_bitmap_free(seen);
    if (first >= n) { gv_free(q); return 0; }
    memmove(q, q + first, (n - first) * sizeof(uint64_t));
    *out = q;
    return n - first;
}

static int eval_expr(GV_KnowledgeGraph *kg, const Expr *e, const Row *row);
static char *cy_path_encode(char **nodes, size_t nn, char **rels, size_t nr);

/** @brief Bind path variable @p pvar on @p row to the encoded path of pattern @p p's named elements. */
static void cy_bind_path(Row *row, const Pattern *p, GV_KnowledgeGraph *kg, const char *pvar) {
    char *nodes[CY_MAXNODE]; size_t nn = 0; char *rels[CY_MAXNODE]; size_t nr = 0;
    for (size_t i = 0; i < p->nn; i++) {
        if (p->node[i].var) { Bind *b = row_find(row, p->node[i].var);
            if (b && !b->is_rel && !b->is_val) { const GV_KGEntity *e = kg_get_entity_locked(kg, b->id); nodes[nn++] = gv_dup_cstr(e && e->name ? e->name : ""); } }
        if (i + 1 < p->nn && p->rel[i].var) { Bind *b = row_find(row, p->rel[i].var); if (b) rels[nr++] = gv_dup_cstr(b->pred ? b->pred : ""); }
    }
    char *enc = cy_path_encode(nodes, nn, rels, nr);
    row_bind_val(row, pvar, enc); gv_free(enc);
    for (size_t i = 0; i < nn; i++) gv_free(nodes[i]);
    for (size_t i = 0; i < nr; i++) gv_free(rels[i]);
}

typedef struct {
    GV_CypherEngine *eng;
    const Pattern   *p;
    const Row       *in;
    size_t           order[CY_MAXNODE];
    uint64_t         nid[CY_MAXNODE];
    uint64_t         rid[CY_MAXNODE];
    const char      *rpred[CY_MAXNODE];
    unsigned char    bound[CY_MAXNODE];
    RowSet          *out;
    const char      *pathvar;
    const Expr      *where;
    size_t           cap;
    int              stop;
} CyMatch;

/** @brief Whether entity @p id may bind pattern position @p pos given earlier bindings. */
static int cy_node_accept(const CyMatch *m, size_t pos, uint64_t id) {
    const Node *n = &m->p->node[pos];
    if (n->var) {
        Bind *b = row_find(m->in, n->var);
        if (b && !b->is_rel && b->id != id) return 0;
        for (size_t j = 0; j < m->p->nn; j++)
            if (j != pos && m->bound[j] && m->p->node[j].var &&
                strcmp(m->p->node[j].var, n->var) == 0 && m->nid[j] != id) return 0;
    }
    return node_ok(m->eng->kg, n, id);
}

/** @brief Whether relation @p rel_id may bind pattern edge @p ri given earlier bindings. */
static int cy_rel_accept(const CyMatch *m, size_t ri, uint64_t rel_id) {
    const Rel *r = &m->p->rel[ri];
    if (!r->var) return 1;
    Bind *b = row_find(m->in, r->var);
    if (b && b->is_rel && b->id != rel_id) return 0;
    for (size_t j = 0; j + 1 < m->p->nn; j++)
        if (j != ri && m->rid[j] && m->p->rel[j].var &&
            strcmp(m->p->rel[j].var, r->var) == 0 && m->rid[j] != rel_id) return 0;
    return 1;
}

/** @brief Materialise the current complete match as a row (pattern order), filter it and append it. */
static void cy_match_emit(CyMatch *m) {
    const Pattern *p = m->p;
    Row row = row_copy(m->in);
    for (size_t i = 0; i < p->nn; i++) {
        if (p->node[i].var && !row_find(&row, p->node[i].var)) row_bind_node(&row, p->node[i].var, m->nid[i]);
        if (i + 1 < p->nn && p->rel[i].var && m->rid[i] && !row_find(&row, p->rel[i].var))
            row_bind_rel(&row, p->rel[i].var, m->rpred[i], m->rid[i]);
    }
    if (m->pathvar) cy_bind_path(&row, p, m->eng->kg, m->pathvar);
    if (m->where && !eval_expr(m->eng->kg, m->where, &row)) { row_free(&row); return; }
    rs_add(m->out, row);
    if (m->cap && m->out->n >= m->cap) m->stop = 1;
}

/** @brief Bind the k-th position of the match order by expanding from its already-bound neighbour. */
static void cy_match_step(CyMatch *m, size_t k) {
    if (m->stop) return;
    if (k == m->p->nn) { cy_match_emit(m); return; }
    GV_KnowledgeGraph *kg = m->eng->kg;
    size_t i = m->order[k];
    int right = i > m->order[0];
    size_t a = right ? i - 1 : i + 1;
    size_t ri = right ? i - 1 : i;
    const Rel *r = &m->p->rel[ri];
    int dir = right ? r->dir : -r->dir;

    if (r->varlen) {
        uint64_t *ends = NULL;
        size_t nends = cy_varlen_endpoints(kg, r, dir, m->nid[a], &ends);
        for (size_t ei = 0; ei < nends && !m->stop; ei++) {
            if (!cy_node_accept(m, i, ends[ei])) continue;
            m->nid[i] = ends[ei]; m->bound[i] = 1;
            cy_match_step(m, k + 1);
            m->bound[i] = 0;
        }
        gv_free(ends);
        return;
    }

    CyHopVec vec;
    if (cy_expand(kg, m->nid[a], rel_scan_type(r), dir, &vec) != 0) { gv_free(vec.buf); return; }
    for (int ti = 0; ti < vec.n && !m->stop; ti++) {
        const CyHop *h = &vec.buf[ti];
        if (!rel_type_match(r, h->pred) || !rel_ok(kg, r, h->rel_id)) continue;
        if (!cy_rel_accept(m, ri, h->rel_id) || !cy_node_accept(m, i, h->id)) continue;
        m->nid[i] = h->id; m->bound[i] = 1;
        m->rid[ri] = h->rel_id; m->rpred[ri] = h->pred;
        cy_match_step(m, k + 1);
        m->bound[i] = 0; m->rid[ri] = 0; m->rpred[ri] = NULL;
    }
    gv_free(vec.buf);
}

/** @brief Match @p p extending each input row, filtered by @p where and stopping after @p cap rows (0 = no limit). */
static RowSet cy_match_pattern(GV_CypherEngine *eng, const Pattern *p, RowSet *in, int optional,
                               const char *pathvar, const Expr *where, size_t cap) {
    RowSet out; memset(&out, 0, sizeof(out));
    RowSet seed; memset(&seed, 0, sizeof(seed));
    int own_seed = 0;
    if (in->n == 0) { Row empty; memset(&empty, 0, sizeof(empty)); rs_add(&seed, empty); in = &seed; own_seed = 1; }
    CyMatch m; memset(&m, 0, sizeof(m));
    m.eng = eng; m.p = p; m.out = &out; m.pathvar = pathvar; m.where = where; m.cap = cap;
    for (size_t r = 0; r < in->n && !m.stop && p->nn > 0; r++) {
        size_t before = out.n;
        m.in = &in->r[r];
        size_t s = 0, best = SIZE_MAX;
        for (size_t i = 0; i < p->nn; i++) {
            CySrc src; size_t pi;
            size_t est = cy_node_plan(eng->kg, &p->node[i], m.in, &src, &pi);
            if (est < best) { best = est; s = i; }
        }
        size_t k = 0;
        m.order[k++] = s;
        for (size_t i = s + 1; i < p->nn; i++) m.order[k++] = i;
        for (size_t i = s; i-- > 0;) m.order[k++] = i;

        uint64_t *cbuf = NULL;
        size_t cnt = node_candidates(eng, &p->node[s], m.in, &cbuf);
        for (size_t ci = 0; ci < cnt && !m.stop; ci++) {
            if (!cy_node_accept(&m, s, cbuf[ci])) continue;
            m.nid[s] = cbuf[ci]; m.bound[s] = 1;
            cy_match_step(&m, 1);
            m.bound[s] = 0;
        }
        gv_free(cbuf);
        if (optional && out.n == before) {
            Row keep = row_copy(m.in);
            if (pathvar) cy_bind_path(&keep, p, eng->kg, pathvar);
            rs_add(&out, keep);
        }
    }
    if (own_seed) rs_free(&seed);
    return out;
}

static RowSet match_pattern(GV_CypherEngine *eng, const Pattern *p, RowSet *in, int optional) {
    return cy_match_pattern(eng, p, in, optional, NULL, NULL, 0);
}

/* value eval */

static int is_num(const char *s, double *d);
static char *fmt_num(double v) {
    char b[48];
    if (v == (double)(long long)v && v < 1e15 && v > -1e15) snprintf(b, sizeof(b), "%lld", (long long)v);
    else gv_snprintf_c(b, sizeof(b), "%g", v);
    return gv_dup_cstr(b);
}
/* ---- Typed value layer (Cypher scalar type system) ----
 * The engine renders values to strings for output/lists/grouping, but predicate
 * evaluation and arithmetic use a tagged CyVal so that NULL is distinct from the
 * empty string (three-valued logic), integers divide as integers, and booleans
 * are a first-class type. KG properties are schemaless strings that still coerce
 * to numbers in numeric contexts (preserving existing behaviour). */
typedef enum { CT_NULL, CT_INT, CT_FLOAT, CT_BOOL, CT_STR } CyType;
typedef struct { CyType t; long long i; double f; char *s; } CyVal;
static CyVal eval_val(GV_KnowledgeGraph *kg, const Opd *o, const Row *row);

static CyVal cv_null(void)      { CyVal v; v.t = CT_NULL; v.i = 0; v.f = 0; v.s = NULL; return v; }
static CyVal cv_int(long long x){ CyVal v = cv_null(); v.t = CT_INT;   v.i = x; v.f = (double)x; return v; }
static CyVal cv_float(double x) { CyVal v = cv_null(); v.t = CT_FLOAT; v.f = x; return v; }
static CyVal cv_bool(int x)     { CyVal v = cv_null(); v.t = CT_BOOL;  v.i = x ? 1 : 0; return v; }
static CyVal cv_str(char *own)  { CyVal v = cv_null(); v.t = CT_STR;   v.s = own; return v; } /* takes ownership */
static void  cv_free(CyVal *v)  { if (v->t == CT_STR) { gv_free(v->s); v->s = NULL; } }

/* Numeric view: 1 if v is a number (int/float/bool, or numeric string). */
static int cv_num(const CyVal *v, double *d) {
    switch (v->t) {
        case CT_INT:   *d = (double)v->i; return 1;
        case CT_FLOAT: *d = v->f; return 1;
        case CT_BOOL:  *d = (double)v->i; return 1;
        case CT_STR:   return is_num(v->s, d);
        default:       return 0;
    }
}
/* Render to display string (untagged); caller owns the result. */
static char *cv_render(const CyVal *v) {
    switch (v->t) {
        case CT_NULL:  return gv_dup_cstr("");
        case CT_INT:   { char b[32]; snprintf(b, sizeof(b), "%lld", v->i); return gv_dup_cstr(b); }
        case CT_FLOAT: return fmt_num(v->f);
        case CT_BOOL:  return gv_dup_cstr(v->i ? "true" : "false");
        case CT_STR:   return gv_dup_cstr(v->s ? v->s : "");
    }
    return gv_dup_cstr("");
}
/* Type-aware three-way comparison mirroring cmp_vals (numeric coercion else strcmp). */
static int cv_cmp(const CyVal *a, const CyVal *b) {
    double da, db;
    if (cv_num(a, &da) && cv_num(b, &db)) return (da < db) ? -1 : (da > db) ? 1 : 0;
    char *as = cv_render(a), *bs = cv_render(b);
    int r = strcmp(as, bs);
    gv_free(as); gv_free(bs);
    return (r < 0) ? -1 : (r > 0) ? 1 : 0;
}

static int cy_is_list(const char *s) { return s && s[0] == CY_LTAG; }
static char *cy_list_encode(char **elems, size_t n) {
    /* cppcheck-suppress uninitvar */
    size_t len = 1;
    for (size_t i = 0; i < n; i++) len += strlen(elems[i]) + 1;
    char *r = (char *)gv_alloc(len + 1);
    if (!r) return NULL;
    r[0] = CY_LTAG; size_t p = 1;
    for (size_t i = 0; i < n; i++) { if (i) r[p++] = CY_LSEP; size_t l = strlen(elems[i]); memcpy(r + p, elems[i], l); p += l; }
    r[p] = 0; return r;
}
/* Split an encoded list into heap element strings. Returns count. */
static size_t cy_list_split(const char *s, char ***out) {
    *out = NULL;
    if (!cy_is_list(s) || s[1] == 0) return 0;
    size_t cap = 8, n = 0; char **e = (char **)gv_alloc(cap * sizeof(char *));
    if (!e) return 0;
    const char *p = s + 1;
    for (;;) {
        const char *q = strchr(p, CY_LSEP);
        size_t l = q ? (size_t)(q - p) : strlen(p);
        if (n == cap) {
            char **ne = (char **)gv_realloc(e, cap * 2 * sizeof(char *));
            if (!ne) { for (size_t i = 0; i < n; i++) gv_free(e[i]); gv_free(e); return 0; }
            e = ne; cap *= 2;
        }
        e[n] = (char *)gv_alloc(l + 1);
        if (!e[n]) { for (size_t i = 0; i < n; i++) gv_free(e[i]); gv_free(e); return 0; }
        memcpy(e[n], p, l); e[n][l] = 0; n++;
        if (!q) break;
        p = q + 1;
    }
    *out = e; return n;
}
static int cy_is_map(const char *s) { return s && s[0] == CY_MTAG; }
/* Look up a key in an encoded map; returns value (owned) or "". */
static char *cy_map_get(const char *s, const char *key) {
    if (!cy_is_map(s)) return gv_dup_cstr("");
    const char *p = s + 1;
    while (*p) {
        const char *kv = strchr(p, CY_MKV); if (!kv) break;
        size_t kl = (size_t)(kv - p);
        const char *pe = strchr(kv + 1, CY_MPAIR);
        size_t vl = pe ? (size_t)(pe - (kv + 1)) : strlen(kv + 1);
        if (strlen(key) == kl && strncmp(p, key, kl) == 0) { char *r = gv_alloc(vl + 1); memcpy(r, kv + 1, vl); r[vl] = 0; return r; }
        if (!pe) break;
        p = pe + 1;
    }
    return gv_dup_cstr("");
}
/* Path encoding: '\x03' + <nodes list> + '\x1e' + <rels list>. */
#define CY_PTAG '\x03'
#define CY_PSEP '\x1e'
static int cy_is_path(const char *s) { return s && s[0] == CY_PTAG; }
static char *cy_path_encode(char **nodes, size_t nn, char **rels, size_t nr) {
    char *nl = cy_list_encode(nodes, nn), *rl = cy_list_encode(rels, nr);
    if (!nl || !rl) { gv_free(nl); gv_free(rl); return NULL; }
    size_t a = strlen(nl), b = strlen(rl);
    char *r = (char *)gv_alloc(1 + a + 1 + b + 1);
    if (!r) { gv_free(nl); gv_free(rl); return NULL; }
    r[0] = CY_PTAG; memcpy(r + 1, nl, a); r[1 + a] = CY_PSEP; memcpy(r + 2 + a, rl, b); r[2 + a + b] = 0;
    gv_free(nl); gv_free(rl); return r;
}
/* Extract the nodes-list (want_rels=0) or rels-list (want_rels=1) from a path. */
static char *cy_path_part(const char *s, int want_rels) {
    if (!cy_is_path(s)) return gv_dup_cstr("");
    const char *sep = strchr(s + 1, CY_PSEP);
    if (!sep) return gv_dup_cstr("");
    if (!want_rels) { size_t l = (size_t)(sep - (s + 1)); char *r = gv_alloc(l + 1); memcpy(r, s + 1, l); r[l] = 0; return r; }
    return gv_dup_cstr(sep + 1);
}
/* Render an (encoded) list/map to display form; passes scalars through. */
static char *cy_finalize(char *v) {
    if (cy_is_path(v)) { char *nl = cy_path_part(v, 0); char *r = cy_finalize(nl); gv_free(v); return r; }
    if (cy_is_map(v)) { /* render {k: val, ...} */
        size_t len = 2; const char *p = v + 1;
        for (const char *c = p; *c; c++) len += 3;
        char *r = (char *)gv_alloc(len + 1);
        if (!r) return v;   /* OOM: pass encoded value through unchanged */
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
    char **e; size_t n = cy_list_split(v, &e);
    size_t len = 2; for (size_t i = 0; i < n; i++) len += strlen(e[i]) + 2;
    char *r = (char *)gv_alloc(len + 1);
    if (!r) {   /* OOM: free split elems and pass encoded value through */
        for (size_t i = 0; i < n; i++) gv_free(e[i]);
        gv_free(e); return v;
    }
    size_t p = 0;
    r[p++] = '[';
    for (size_t i = 0; i < n; i++) { if (i) { r[p++] = ','; r[p++] = ' '; } size_t l = strlen(e[i]); memcpy(r + p, e[i], l); p += l; gv_free(e[i]); }
    r[p++] = ']'; r[p] = 0;
    gv_free(e); gv_free(v); return r;
}
static char *val_of(GV_KnowledgeGraph *kg, const Opd *o, const Row *row) {
    switch (o->k) {
        case OPD_LIT:
            if (o->littype == 4) return gv_dup_cstr("");                                  /* null -> empty display */
            if (o->littype == 3) return gv_dup_cstr(o->lit && o->lit[0] == '1' ? "true" : "false");
            return gv_dup_cstr(o->lit ? o->lit : "");
        case OPD_PARAM: { const char *v = cy_param_lookup(o->var); return gv_dup_cstr(v ? v : ""); }
        case OPD_NEG: case OPD_BIN: { CyVal v = eval_val(kg, o, row); char *s = cv_render(&v); cv_free(&v); return s; }
        case OPD_CASE: {
            for (size_t i = 0; i < o->ncase; i++)
                if (eval_expr(kg, o->cw[i], row)) return val_of(kg, o->ct[i], row);
            return o->celse ? val_of(kg, o->celse, row) : gv_dup_cstr("");
        }
        case OPD_LIST: {
            char **els = (char **)gv_alloc((o->nargs ? o->nargs : 1) * sizeof(char *));
            if (!els) return gv_dup_cstr("");
            for (size_t i = 0; i < o->nargs; i++) els[i] = val_of(kg, o->args[i], row);
            char *r = cy_list_encode(els, o->nargs);
            for (size_t i = 0; i < o->nargs; i++) gv_free(els[i]);
            gv_free(els); return r ? r : gv_dup_cstr("");
        }
        case OPD_INDEX: {
            char *lv = val_of(kg, o->l, row), *iv = val_of(kg, o->r, row);
            if (cy_is_map(lv)) { char *r = cy_map_get(lv, iv); gv_free(lv); gv_free(iv); return r; }
            double di = 0; is_num(iv, &di); gv_free(iv);
            char **e; size_t n = cy_list_split(lv, &e);
            char *r = gv_dup_cstr("");
            long idx = (long)di; if (idx < 0) idx += (long)n;
            if (idx >= 0 && (size_t)idx < n) { gv_free(r); r = gv_dup_cstr(e[idx]); }
            for (size_t i = 0; i < n; i++) gv_free(e[i]);
            gv_free(e); gv_free(lv); return r;
        }
        case OPD_MAP: {
            /* encode: tag + key\x06value\x07... */
            size_t len = 1;
            char **vals = (char **)gv_alloc((o->nargs ? o->nargs : 1) * sizeof(char *));
            for (size_t i = 0; i < o->nargs; i++) { vals[i] = val_of(kg, o->args[i], row); len += strlen(o->mk[i]) + strlen(vals[i]) + 2; }
            char *r = (char *)gv_alloc(len + 1); r[0] = CY_MTAG; size_t p = 1;
            for (size_t i = 0; i < o->nmk; i++) {
                if (i) r[p++] = CY_MPAIR;
                size_t kl = strlen(o->mk[i]); memcpy(r + p, o->mk[i], kl); p += kl;
                r[p++] = CY_MKV;
                size_t vl = strlen(vals[i]); memcpy(r + p, vals[i], vl); p += vl;
            }
            r[p] = 0;
            for (size_t i = 0; i < o->nargs; i++) gv_free(vals[i]);
            gv_free(vals); return r;
        }
        case OPD_PATCOMP: {
            if (!g_eng || !o->pcpat) return gv_dup_cstr("");
            RowSet seed; memset(&seed, 0, sizeof(seed));
            rs_add(&seed, row_copy(row));
            RowSet m = match_pattern(g_eng, o->pcpat, &seed, 0);
            char **outp = (char **)gv_alloc((m.n ? m.n : 1) * sizeof(char *)); size_t no = 0;
            for (size_t i = 0; i < m.n; i++) {
                if (o->pcwhere && !eval_expr(kg, o->pcwhere, &m.r[i])) continue;
                outp[no++] = val_of(kg, o->pcproj, &m.r[i]);
            }
            char *r = cy_list_encode(outp, no);
            for (size_t i = 0; i < no; i++) gv_free(outp[i]);
            gv_free(outp); rs_free(&m); rs_free(&seed);
            return r;
        }
        case OPD_LISTCOMP: {
            char *lv = val_of(kg, o->lclist, row);
            char **e; size_t n = cy_list_split(lv, &e); gv_free(lv);
            char **outp = (char **)gv_alloc((n ? n : 1) * sizeof(char *)); size_t no = 0;
            for (size_t i = 0; i < n; i++) {
                Row tmp = row_copy(row); row_bind_val(&tmp, o->lcvar, e[i]);
                int keep = o->lcwhere ? eval_expr(kg, o->lcwhere, &tmp) : 1;
                if (keep) outp[no++] = val_of(kg, o->lcproj ? o->lcproj : o->lclist, &tmp);
                row_free(&tmp); gv_free(e[i]);
            }
            gv_free(e);
            char *r = cy_list_encode(outp, no);
            for (size_t i = 0; i < no; i++) gv_free(outp[i]);
            gv_free(outp); return r;
        }
        case OPD_FUNC: {
            const char *fn = o->fname;
            char *a0 = o->nargs > 0 ? val_of(kg, o->args[0], row) : gv_dup_cstr("");
            char *res = NULL;
            /* reduce(acc = init, var IN list | expr): left fold over the list */
            if (o->lcproj && o->var && strcasecmp(fn, "reduce") == 0) {
                char *acc = val_of(kg, o->l, row);
                char *lv = val_of(kg, o->lclist, row);
                char **e; size_t n = cy_list_split(lv, &e); gv_free(lv);
                for (size_t i = 0; i < n; i++) {
                    Row tmp = row_copy(row);
                    row_bind_val(&tmp, o->lcvar, e[i]);
                    row_bind_val(&tmp, o->var, acc);
                    char *na = val_of(kg, o->lcproj, &tmp);
                    gv_free(acc); acc = na;
                    row_free(&tmp); gv_free(e[i]);
                }
                gv_free(e); gv_free(a0);
                return acc ? acc : gv_dup_cstr("");
            }
            /* list predicates any/all/none/single (var IN list WHERE pred) */
            if (o->lclist && (strcasecmp(fn, "any") == 0 || strcasecmp(fn, "all") == 0 ||
                              strcasecmp(fn, "none") == 0 || strcasecmp(fn, "single") == 0)) {
                char *lv = val_of(kg, o->lclist, row);
                char **e; size_t n = cy_list_split(lv, &e); gv_free(lv);
                size_t matches = 0;
                for (size_t i = 0; i < n; i++) {
                    Row tmp = row_copy(row); row_bind_val(&tmp, o->lcvar, e[i]);
                    if (o->lcwhere ? eval_expr(kg, o->lcwhere, &tmp) : 1) matches++;
                    row_free(&tmp); gv_free(e[i]);
                }
                gv_free(e);
                int r = strcasecmp(fn, "any") == 0 ? (matches > 0)
                      : strcasecmp(fn, "all") == 0 ? (matches == n)
                      : strcasecmp(fn, "none") == 0 ? (matches == 0)
                      : (matches == 1); /* single */
                gv_free(a0);
                return gv_dup_cstr(r ? "true" : "false");
            }
            if (strcasecmp(fn, "toupper") == 0) { for (char *p = a0; *p; p++) *p = (char)toupper((unsigned char)*p); res = a0; a0 = NULL; }
            else if (strcasecmp(fn, "tolower") == 0) { for (char *p = a0; *p; p++) *p = (char)tolower((unsigned char)*p); res = a0; a0 = NULL; }
            else if (strcasecmp(fn, "trim") == 0) { char *s = a0; while (*s && isspace((unsigned char)*s)) s++; char *e = s + strlen(s); while (e > s && isspace((unsigned char)e[-1])) e--; res = gv_alloc((size_t)(e - s) + 1); memcpy(res, s, (size_t)(e - s)); res[e - s] = 0; }
            else if (strcasecmp(fn, "size") == 0 || strcasecmp(fn, "length") == 0) {
                if (cy_is_path(a0)) { char *nl = cy_path_part(a0, 0); char **e; size_t n = cy_list_split(nl, &e); for (size_t i=0;i<n;i++) gv_free(e[i]); gv_free(e); gv_free(nl); res = fmt_num(n ? (double)(n - 1) : 0); }
                else if (cy_is_list(a0)) { char **e; size_t n = cy_list_split(a0, &e); for (size_t i=0;i<n;i++) gv_free(e[i]); gv_free(e); res = fmt_num((double)n); }
                else res = fmt_num((double)strlen(a0));
            }
            else if (strcasecmp(fn, "keys") == 0) {
                if (cy_is_map(a0)) { char *keys[256]; size_t nk = 0; const char *p = a0 + 1;
                    while (*p && nk < 256) { const char *kv = strchr(p, CY_MKV); if (!kv) break; size_t kl = (size_t)(kv - p);
                        keys[nk] = gv_alloc(kl + 1); memcpy(keys[nk], p, kl); keys[nk][kl] = 0; nk++;
                        const char *pe = strchr(kv + 1, CY_MPAIR); if (!pe) break; p = pe + 1; }
                    res = cy_list_encode(keys, nk); for (size_t i=0;i<nk;i++) gv_free(keys[i]); }
                else res = gv_dup_cstr("");
            }
            else if (strcasecmp(fn, "nodes") == 0) res = cy_path_part(a0, 0);
            else if (strcasecmp(fn, "relationships") == 0 || strcasecmp(fn, "rels") == 0) res = cy_path_part(a0, 1);
            else if (strcasecmp(fn, "range") == 0) {
                double lo = 0, hi = -1, step = 1;
                is_num(a0, &lo);
                if (o->nargs > 1) { char *s = val_of(kg, o->args[1], row); is_num(s, &hi); gv_free(s); }
                if (o->nargs > 2) { char *s = val_of(kg, o->args[2], row); is_num(s, &step); gv_free(s); }
                if (step == 0) step = 1;
                char **el = NULL; size_t n = 0, cap = 0;
                /* Index by an integer and compute each value as lo + i*step so the
                 * loop counter is not a float (avoids accumulation drift). */
                for (size_t i = 0;; i++) {
                    double v = lo + (double)i * step;
                    if ((step > 0) ? v > hi : v < hi) break;
                    if (n == cap) { cap = cap ? cap * 2 : 8; el = (char **)gv_realloc(el, cap * sizeof(char *)); }
                    el[n++] = fmt_num(v);
                    if (n > 100000) break;
                }
                res = cy_list_encode(el ? el : (char **)&el, n);
                for (size_t i = 0; i < n; i++) gv_free(el[i]);
                gv_free(el);
            }
            else if (strcasecmp(fn, "head") == 0) { char **e; size_t n = cy_list_split(a0, &e); res = gv_dup_cstr(n ? e[0] : ""); for (size_t i=0;i<n;i++) gv_free(e[i]); gv_free(e); }
            else if (strcasecmp(fn, "last") == 0) { char **e; size_t n = cy_list_split(a0, &e); res = gv_dup_cstr(n ? e[n-1] : ""); for (size_t i=0;i<n;i++) gv_free(e[i]); gv_free(e); }
            else if (strcasecmp(fn, "tostring") == 0) { res = a0; a0 = NULL; }
            else if (strcasecmp(fn, "tointeger") == 0) { double d = 0; is_num(a0, &d); res = fmt_num((double)(long long)d); }
            else if (strcasecmp(fn, "tofloat") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d); }
            else if (strcasecmp(fn, "abs") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d < 0 ? -d : d); }
            else if (strcasecmp(fn, "ceil") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(ceil(d)); }
            else if (strcasecmp(fn, "floor") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(floor(d)); }
            else if (strcasecmp(fn, "round") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(floor(d + 0.5)); }
            else if (strcasecmp(fn, "sqrt") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d > 0 ? sqrt(d) : 0); }
            else if (strcasecmp(fn, "sign") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d > 0 ? 1 : d < 0 ? -1 : 0); }
            else if (strcasecmp(fn, "exp") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(exp(d)); }
            else if (strcasecmp(fn, "log") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d > 0 ? log(d) : 0); }
            else if (strcasecmp(fn, "log10") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d > 0 ? log10(d) : 0); }
            else if (strcasecmp(fn, "pow") == 0) {
                double base = 0, ex = 0; is_num(a0, &base);
                if (o->nargs > 1) { char *s = val_of(kg, o->args[1], row); is_num(s, &ex); gv_free(s); }
                res = fmt_num(pow(base, ex));
            }
            else if (strcasecmp(fn, "e") == 0) { res = fmt_num(2.718281828459045235); }
            else if (strcasecmp(fn, "pi") == 0) { res = fmt_num(3.141592653589793238); }
            else if (strcasecmp(fn, "sin") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(sin(d)); }
            else if (strcasecmp(fn, "cos") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(cos(d)); }
            else if (strcasecmp(fn, "tan") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(tan(d)); }
            else if (strcasecmp(fn, "asin") == 0) { double d = 0; is_num(a0, &d); res = fmt_num((d >= -1 && d <= 1) ? asin(d) : 0); }
            else if (strcasecmp(fn, "acos") == 0) { double d = 0; is_num(a0, &d); res = fmt_num((d >= -1 && d <= 1) ? acos(d) : 0); }
            else if (strcasecmp(fn, "atan") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(atan(d)); }
            else if (strcasecmp(fn, "atan2") == 0) {
                double y = 0, x = 0; is_num(a0, &y);
                if (o->nargs > 1) { char *s = val_of(kg, o->args[1], row); is_num(s, &x); gv_free(s); }
                res = fmt_num(atan2(y, x));
            }
            else if (strcasecmp(fn, "cot") == 0) { double d = 0; is_num(a0, &d); double t = tan(d); res = fmt_num(t != 0 ? 1.0 / t : 0); }
            else if (strcasecmp(fn, "degrees") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d * (180.0 / 3.141592653589793238)); }
            else if (strcasecmp(fn, "radians") == 0) { double d = 0; is_num(a0, &d); res = fmt_num(d * (3.141592653589793238 / 180.0)); }
            else if (strcasecmp(fn, "haversin") == 0) { double d = 0; is_num(a0, &d); double s = sin(d / 2.0); res = fmt_num(s * s); }
            else if (strcasecmp(fn, "rand") == 0) { res = fmt_num((double)rand() / ((double)RAND_MAX + 1.0)); } /* NOLINT(cert-msc30-c,cert-msc50-cpp): non-cryptographic RNG for Cypher rand(). */
            else if (strcasecmp(fn, "toboolean") == 0) {
                res = gv_dup_cstr((a0 && (strcasecmp(a0, "true") == 0 || strcmp(a0, "1") == 0)) ? "true" : "false");
            }
            else if (strcasecmp(fn, "reverse") == 0) {
                size_t L = strlen(a0); res = gv_alloc(L + 1);
                for (size_t i = 0; i < L; i++) res[i] = a0[L - 1 - i];
                res[L] = 0;
            }
            else if (strcasecmp(fn, "left") == 0) {
                double n = 0; if (o->nargs > 1) { char *s = val_of(kg, o->args[1], row); is_num(s, &n); gv_free(s); }
                size_t L = strlen(a0), k = (size_t)(n < 0 ? 0 : n); if (k > L) k = L;
                res = gv_alloc(k + 1); memcpy(res, a0, k); res[k] = 0;
            }
            else if (strcasecmp(fn, "right") == 0) {
                double n = 0; if (o->nargs > 1) { char *s = val_of(kg, o->args[1], row); is_num(s, &n); gv_free(s); }
                size_t L = strlen(a0), k = (size_t)(n < 0 ? 0 : n); if (k > L) k = L;
                res = gv_alloc(k + 1); memcpy(res, a0 + (L - k), k); res[k] = 0;
            }
            else if (strcasecmp(fn, "replace") == 0) {
                char *from = o->nargs > 1 ? val_of(kg, o->args[1], row) : NULL;
                char *to   = o->nargs > 2 ? val_of(kg, o->args[2], row) : NULL;
                if (!from || !*from) { res = gv_dup_cstr(a0); }
                else {
                    size_t fl = strlen(from), tl = to ? strlen(to) : 0;
                    size_t cap = strlen(a0) + 1, len = 0; res = gv_alloc(cap);
                    for (const char *p = a0; *p; ) {
                        if (strncmp(p, from, fl) == 0) {
                            if (len + tl + 1 > cap) { cap = (len + tl + 1) * 2; res = gv_realloc(res, cap); }
                            if (to) { memcpy(res + len, to, tl); }
                            len += tl; p += fl;
                        } else {
                            if (len + 2 > cap) { cap = (len + 2) * 2; res = gv_realloc(res, cap); }
                            res[len++] = *p++;
                        }
                    }
                    res[len] = 0;
                }
                gv_free(from); gv_free(to);
            }
            else if (strcasecmp(fn, "split") == 0) {
                char *delim = o->nargs > 1 ? val_of(kg, o->args[1], row) : NULL;
                const char *d = (delim && *delim) ? delim : ",";
                size_t dl = strlen(d);
                char **parts = NULL; size_t np = 0, cap = 0;
                const char *start = a0;
                for (const char *p = a0; ; p++) {
                    if (strncmp(p, d, dl) == 0 || *p == '\0') {
                        size_t seg = (size_t)(p - start);
                        if (np == cap) { cap = cap ? cap * 2 : 8; parts = gv_realloc(parts, cap * sizeof(char *)); }
                        parts[np] = gv_alloc(seg + 1); memcpy(parts[np], start, seg); parts[np][seg] = 0; np++;
                        if (*p == '\0') break;
                        p += dl - 1; start = p + 1;
                    }
                }
                res = cy_list_encode(parts, np);
                for (size_t i = 0; i < np; i++) gv_free(parts[i]);
                gv_free(parts); gv_free(delim);
            }
            /* Temporal scalars. With an argument the ISO string is echoed (parsed);
             * with no argument the current wall-clock value is returned. */
            else if (strcasecmp(fn, "timestamp") == 0) { res = fmt_num((double)((long long)time(NULL) * 1000LL)); }
            else if (strcasecmp(fn, "date") == 0) {
                if (a0 && a0[0]) { res = gv_dup_cstr(a0); }
                else { char b[16]; time_t now = time(NULL); struct tm tmv; gv_gmtime_utc(&now, &tmv); strftime(b, sizeof(b), "%Y-%m-%d", &tmv); res = gv_dup_cstr(b); }
            }
            else if (strcasecmp(fn, "datetime") == 0) {
                if (a0 && a0[0]) { res = gv_dup_cstr(a0); }
                else { char b[32]; time_t now = time(NULL); struct tm tmv; gv_gmtime_utc(&now, &tmv); strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%S", &tmv); res = gv_dup_cstr(b); }
            }
            else if (strcasecmp(fn, "coalesce") == 0) {
                gv_free(a0); a0 = NULL; res = NULL;
                for (size_t i = 0; i < o->nargs; i++) {
                    CyVal cv = eval_val(kg, o->args[i], row);
                    if (cv.t != CT_NULL) { res = cv_render(&cv); cv_free(&cv); break; }
                    cv_free(&cv);
                }
                if (!res) res = gv_dup_cstr("");
            }
            else if (strcasecmp(fn, "substring") == 0) {
                double st = 0, ln = -1; if (o->nargs > 1) { char *s1 = val_of(kg, o->args[1], row); is_num(s1, &st); gv_free(s1); }
                if (o->nargs > 2) { char *s2 = val_of(kg, o->args[2], row); is_num(s2, &ln); gv_free(s2); }
                size_t L = strlen(a0); size_t s = (size_t)(st < 0 ? 0 : st); if (s > L) s = L;
                size_t n = (ln < 0) ? (L - s) : (size_t)ln; if (s + n > L) n = L - s;
                res = gv_alloc(n + 1); memcpy(res, a0 + s, n); res[n] = 0;
            }
            else if (strcasecmp(fn, "id") == 0) { Bind *b = o->nargs ? row_find(row, o->args[0]->var) : NULL; res = fmt_num(b ? (double)b->id : 0); }
            else if (strcasecmp(fn, "labels") == 0) { Bind *b = o->nargs ? row_find(row, o->args[0]->var) : NULL; const GV_KGEntity *e = b ? kg_get_entity_locked(kg, b->id) : NULL; res = gv_dup_cstr(e && e->type ? e->type : ""); }
            else if (strcasecmp(fn, "type") == 0) { Bind *b = o->nargs ? row_find(row, o->args[0]->var) : NULL; res = gv_dup_cstr(b && b->pred ? b->pred : ""); }
            /* vector_distance(prop, $query) / vector_distance(prop, $query, 'cosine') */
            else if (strcasecmp(fn, "vector_distance") == 0 ||
                     strcasecmp(fn, "vector_distance_l2") == 0 ||
                     strcasecmp(fn, "vector_distance_cosine") == 0 ||
                     strcasecmp(fn, "vector_distance_dot") == 0 ||
                     strcasecmp(fn, "vector_distance_hamming") == 0) {
                char *query_val = o->nargs > 1 ? val_of(kg, o->args[1], row) : gv_dup_cstr("");
                const char *metric = NULL;
                if (strcasecmp(fn, "vector_distance_l2") == 0) metric = "l2";
                else if (strcasecmp(fn, "vector_distance_cosine") == 0) metric = "cosine";
                else if (strcasecmp(fn, "vector_distance_dot") == 0) metric = "dot";
                else if (strcasecmp(fn, "vector_distance_hamming") == 0) metric = "hamming";
                char *metric_buf = NULL;
                if (!metric && o->nargs > 2) {
                    metric_buf = val_of(kg, o->args[2], row);
                    metric = metric_buf;
                }
                res = cypher_eval_vector_distance(a0, query_val, metric);
                gv_free(query_val);
                gv_free(metric_buf);
            }
            else res = a0 ? gv_dup_cstr(a0) : gv_dup_cstr("");
            gv_free(a0);
            return res ? res : gv_dup_cstr("");
        }
        default: break;
    }
    /* VAR / PROP / TYPE */
    Bind *b = row_find(row, o->var);
    if (!b) return gv_dup_cstr("");
    if (b->is_val) {
        if (o->k == OPD_PROP && o->prop && cy_is_map(b->pred)) return cy_map_get(b->pred, o->prop); /* map.key */
        return gv_dup_cstr(o->k == OPD_PROP ? "" : (b->pred ? b->pred : ""));
    }
    if (b->is_rel) {
        /* r.prop -> relationship property; r / type(r) -> the type label */
        if (o->k == OPD_PROP && o->prop) {
            if (strcmp(o->prop, "type") == 0) return gv_dup_cstr(b->pred ? b->pred : "");
            const char *rv = cy_rel_prop(kg, b->id, o->prop);
            return gv_dup_cstr(rv ? rv : "");
        }
        return gv_dup_cstr(b->pred ? b->pred : "");
    }
    if (o->k == OPD_TYPE) return gv_dup_cstr(b->pred ? b->pred : "");
    const GV_KGEntity *e = kg_get_entity_locked(kg, b->id);
    if (o->k == OPD_VAR) return gv_dup_cstr(e && e->name ? e->name : "");
    if (o->prop && strcmp(o->prop, "name") == 0) return gv_dup_cstr(e && e->name ? e->name : "");
    const char *pv = o->prop ? kg_get_entity_prop_locked(kg, b->id, o->prop) : NULL;
    return gv_dup_cstr(pv ? pv : "");
}
static int is_num(const char *s, double *d) {
    if (!s || !*s) return 0;
    char *end; double v = gv_strtod_c(s, &end);
    while (*end && isspace((unsigned char)*end)) end++;
    if (*end) return 0;
    *d = v; return 1;
}
static int cmp_vals(const char *a, const char *b) {
    double da, db;
    if (is_num(a, &da) && is_num(b, &db)) return (da < db) ? -1 : (da > db) ? 1 : 0;
    return strcmp(a, b);
}
/* Typed scalar evaluation. Handles literals, arithmetic, type-conversion
 * functions, CASE and VAR/PROP resolution with NULL-on-absence. Compound values
 * (lists/maps/paths) and untyped functions fall back to the string renderer. */
static CyVal eval_val(GV_KnowledgeGraph *kg, const Opd *o, const Row *row) {
    switch (o->k) {
        case OPD_LIT:
            switch (o->littype) {
                case 1: return cv_int(strtoll(o->lit ? o->lit : "0", NULL, 10));
                case 2: return cv_float(o->lit ? gv_strtod_c(o->lit, NULL) : 0);
                case 3: return cv_bool(o->lit && o->lit[0] == '1');
                case 4: return cv_null();
                default: return cv_str(gv_dup_cstr(o->lit ? o->lit : ""));
            }
        case OPD_PARAM: { const char *v = cy_param_lookup(o->var); return v ? cv_str(gv_dup_cstr(v)) : cv_null(); }
        case OPD_NEG: {
            CyVal a = eval_val(kg, o->l, row); double d = 0; int isn = cv_num(&a, &d);
            CyType t = a.t; cv_free(&a);
            if (!isn) return cv_null();
            return (t == CT_INT || t == CT_BOOL) ? cv_int(-(long long)d) : cv_float(-d);
        }
        case OPD_BIN: {
            CyVal a = eval_val(kg, o->l, row), b = eval_val(kg, o->r, row);
            if (a.t == CT_NULL || b.t == CT_NULL) { cv_free(&a); cv_free(&b); return cv_null(); }
            double da = 0, db = 0; int na = cv_num(&a, &da), nb = cv_num(&b, &db);
            if (o->binop == '+' && !(na && nb)) { /* string concatenation */
                char *as = cv_render(&a), *bs = cv_render(&b);
                size_t la = strlen(as), lb = strlen(bs);
                char *r = (char *)gv_alloc(la + lb + 1); memcpy(r, as, la); memcpy(r + la, bs, lb + 1);
                gv_free(as); gv_free(bs); cv_free(&a); cv_free(&b); return cv_str(r);
            }
            int bothint = (a.t == CT_INT || a.t == CT_BOOL) && (b.t == CT_INT || b.t == CT_BOOL);
            cv_free(&a); cv_free(&b);
            if (!(na && nb)) return cv_null();
            switch (o->binop) {
                case '+': return bothint ? cv_int((long long)da + (long long)db) : cv_float(da + db);
                case '-': return bothint ? cv_int((long long)da - (long long)db) : cv_float(da - db);
                case '*': return bothint ? cv_int((long long)da * (long long)db) : cv_float(da * db);
                case '/': if (bothint) { long long dd = (long long)db; return cv_int(dd ? (long long)da / dd : 0); }
                          return cv_float(db != 0 ? da / db : 0);
                case '%': { long long dd = (long long)db; return cv_int(dd ? (long long)da % dd : 0); }
            }
            return cv_null();
        }
        case OPD_CASE:
            for (size_t i = 0; i < o->ncase; i++)
                if (eval_expr(kg, o->cw[i], row)) return eval_val(kg, o->ct[i], row);
            return o->celse ? eval_val(kg, o->celse, row) : cv_null();
        case OPD_FUNC: {
            const char *fn = o->fname;
            if (strcasecmp(fn, "tointeger") == 0) { CyVal a = o->nargs ? eval_val(kg, o->args[0], row) : cv_null(); double d = 0; int n = cv_num(&a, &d); cv_free(&a); return n ? cv_int((long long)d) : cv_null(); }
            if (strcasecmp(fn, "tofloat") == 0)   { CyVal a = o->nargs ? eval_val(kg, o->args[0], row) : cv_null(); double d = 0; int n = cv_num(&a, &d); cv_free(&a); return n ? cv_float(d) : cv_null(); }
            if (strcasecmp(fn, "tostring") == 0)  { CyVal a = o->nargs ? eval_val(kg, o->args[0], row) : cv_null(); char *s = cv_render(&a); cv_free(&a); return cv_str(s); }
            if (strcasecmp(fn, "toboolean") == 0) {
                CyVal a = o->nargs ? eval_val(kg, o->args[0], row) : cv_null(); CyVal r;
                if (a.t == CT_BOOL) r = cv_bool((int)a.i);
                else { char *s = cv_render(&a); r = (strcasecmp(s, "true") == 0) ? cv_bool(1) : (strcasecmp(s, "false") == 0) ? cv_bool(0) : cv_null(); gv_free(s); }
                cv_free(&a); return r;
            }
            break; /* other functions: render via string path below */
        }
        case OPD_VAR: case OPD_PROP: case OPD_TYPE: {
            /* Resolve via the string renderer; an empty render means absent/NULL.
             * The KG stores "missing" as "" (REMOVE has no delete API), so an empty
             * string and an absent property are one and the same here. */
            char *s = val_of(kg, o, row);
            if (!s || !s[0]) { gv_free(s); return cv_null(); }
            return cv_str(s);
        }
        default: break;
    }
    /* Compound values and untyped functions: evaluate as a rendered string. */
    return cv_str(val_of(kg, o, row));
}
static int eval_expr(GV_KnowledgeGraph *kg, const Expr *e, const Row *row) {
    if (!e) return 1;
    switch (e->k) {
        case EX_OR:  return eval_expr(kg, e->l, row) || eval_expr(kg, e->r, row);
        case EX_AND: return eval_expr(kg, e->l, row) && eval_expr(kg, e->r, row);
        case EX_NOT: return !eval_expr(kg, e->l, row);
        case EX_EXISTS: {
            if (!g_eng || !e->pat) return 0;
            RowSet seed; memset(&seed, 0, sizeof(seed));
            rs_add(&seed, row_copy(row));
            RowSet m = match_pattern(g_eng, e->pat, &seed, 0);
            int res = m.n > 0;
            rs_free(&m); rs_free(&seed);
            return res;
        }
        case EX_CMP: {
            CyVal a = eval_val(kg, &e->a, row);
            int res = 0;
            if (e->op == C_ISNULL)    { res = (a.t == CT_NULL); cv_free(&a); return res; }
            if (e->op == C_ISNOTNULL) { res = (a.t != CT_NULL); cv_free(&a); return res; }
            if (e->op == C_TRUTHY) {
                /* Bare operand: true boolean, non-zero number, or non-empty string. */
                switch (a.t) {
                    case CT_NULL:  res = 0; break;
                    case CT_BOOL:  res = (a.i != 0); break;
                    case CT_INT:   res = (a.i != 0); break;
                    case CT_FLOAT: res = (a.f != 0); break;
                    default:       res = (a.s && a.s[0]); break;
                }
                cv_free(&a); return res;
            }
            if (e->op == C_IN) {
                CyVal b = eval_val(kg, &e->b, row);
                char *bv = cv_render(&b);
                if (cy_is_list(bv)) {
                    char **el; size_t n = cy_list_split(bv, &el);
                    for (size_t i = 0; i < n && !res; i++) {
                        CyVal ev; ev.t = CT_STR; ev.i = 0; ev.f = 0; ev.s = el[i]; /* borrowed */
                        if (a.t != CT_NULL && cv_cmp(&a, &ev) == 0) res = 1;
                    }
                    for (size_t i = 0; i < n; i++) gv_free(el[i]);
                    gv_free(el);
                } else res = (a.t != CT_NULL && b.t != CT_NULL && cv_cmp(&a, &b) == 0);
                gv_free(bv); cv_free(&b); cv_free(&a); return res;
            }
            CyVal b = eval_val(kg, &e->b, row);
            if (e->op == C_CONTAINS || e->op == C_STARTS || e->op == C_ENDS) {
                if (a.t != CT_NULL && b.t != CT_NULL) {
                    char *as = cv_render(&a), *bs = cv_render(&b);
                    if (e->op == C_CONTAINS) res = strstr(as, bs) != NULL;
                    else if (e->op == C_STARTS) res = strncmp(as, bs, strlen(bs)) == 0;
                    else { size_t la = strlen(as), lb = strlen(bs); res = la >= lb && strcmp(as + la - lb, bs) == 0; }
                    gv_free(as); gv_free(bs);
                }
                cv_free(&a); cv_free(&b); return res;
            }
            /* Three-valued logic: a comparison with NULL is never true. */
            if (a.t == CT_NULL || b.t == CT_NULL) { cv_free(&a); cv_free(&b); return 0; }
            int c = cv_cmp(&a, &b);
            cv_free(&a); cv_free(&b);
            switch (e->op) {
                case C_EQ: return c == 0;
                case C_NE: return c != 0;
                case C_LT: return c < 0;
                case C_GT: return c > 0;
                case C_LE: return c <= 0;
                case C_GE: return c >= 0;
                default: return 0;
            }
        }
    }
    return 0;
}

/* projection */

typedef struct { char **cells; size_t n, cap; } Cells;
static void cells_add(Cells *c, char *v) {
    if (c->n == c->cap) { c->cap = c->cap ? c->cap * 2 : 64; c->cells = (char **)gv_realloc(c->cells, c->cap * sizeof(char *)); }
    c->cells[c->n++] = v;
}

static int cy_dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}
/* percentileCont (linear interpolation) / percentileDisc (nearest-rank) over a
 * mutable value array; sorts in place. Matches Neo4j semantics. */
static double cy_percentile(double *vals, size_t n, double p, int cont) {
    if (n == 0) return 0;
    if (p < 0) p = 0;
    if (p > 1) p = 1;
    qsort(vals, n, sizeof(double), cy_dcmp);
    if (cont) {
        double rank = p * (double)(n - 1);
        size_t lo = (size_t)floor(rank), hi = (size_t)ceil(rank);
        if (lo == hi) return vals[lo];
        return vals[lo] + (rank - (double)lo) * (vals[hi] - vals[lo]);
    }
    size_t idx = (size_t)ceil(p * (double)n);
    if (idx > 0) idx--;
    if (idx >= n) idx = n - 1;
    return vals[idx];
}

static char *col_name(const Ret *r) {
    char buf[160];
    if (r->alias) return gv_dup_cstr(r->alias);
    const char *fn = NULL;
    switch (r->agg) {
        case AG_COUNTSTAR: return gv_dup_cstr("count(*)");
        case AG_COUNT: fn = "count"; break;
        case AG_COLLECT: fn = "collect"; break;
        case AG_SUM: fn = "sum"; break; case AG_AVG: fn = "avg"; break;
        case AG_MIN: fn = "min"; break; case AG_MAX: fn = "max"; break;
        case AG_STDEV: fn = "stDev"; break; case AG_STDEVP: fn = "stDevP"; break;
        case AG_PCTCONT: fn = "percentileCont"; break; case AG_PCTDISC: fn = "percentileDisc"; break;
        case AG_NONE: default: fn = NULL; break;
    }
    char base[128];
    if (r->opd.k == OPD_TYPE) snprintf(base, sizeof(base), "type(%s)", r->opd.var);
    else if (r->opd.k == OPD_PROP) snprintf(base, sizeof(base), "%s.%s", r->opd.var, r->opd.prop);
    else if (r->opd.k == OPD_LIT) snprintf(base, sizeof(base), "%s", r->opd.lit ? r->opd.lit : "");
    else snprintf(base, sizeof(base), "%s", r->opd.var ? r->opd.var : "");
    if (fn) snprintf(buf, sizeof(buf), "%s(%s)", fn, base);
    else snprintf(buf, sizeof(buf), "%s", base);
    return gv_dup_cstr(buf);
}

static int has_agg(const Ret *items, size_t ni) {
    for (size_t i = 0; i < ni; i++) if (items[i].agg != AG_NONE) return 1;
    return 0;
}

/** @brief Join the values of @p keyopd evaluated on @p row into a 0x1f-separated group key. */
static char *cy_group_key(GV_KnowledgeGraph *kg, const Opd *const *keyopd, size_t nk, const Row *row) {
    size_t len = 0, cap = 64;
    char *k = (char *)gv_alloc(cap);
    if (!k) return NULL;
    k[0] = 0;
    for (size_t i = 0; i < nk; i++) {
        char *v = val_of(kg, keyopd[i], row);
        size_t vl = v ? strlen(v) : 0;
        if (len + vl + 2 > cap) {
            size_t nc = cap * 2 > len + vl + 2 ? cap * 2 : len + vl + 2;
            char *nk2 = (char *)gv_realloc(k, nc);
            if (!nk2) { gv_free(v); gv_free(k); return NULL; }
            k = nk2;
            cap = nc;
        }
        if (vl) memcpy(k + len, v, vl);
        len += vl;
        k[len++] = '\x1f';
        k[len] = 0;
        gv_free(v);
    }
    return k;
}

/** @brief Equality of two interned key strings. */
static int cy_key_eq(void *ctx, size_t a, size_t b) {
    char **keys = (char **)ctx;
    return strcmp(keys[a], keys[b]) == 0;
}

/** @brief Group rows by key in first-appearance order; members of group g are mem[off[g]..off[g+1]). Returns the group count or SIZE_MAX on OOM. */
static size_t cy_group_rows(GV_KnowledgeGraph *kg, const RowSet *rows, const Opd *const *keyopd,
                            size_t nk, size_t **off_out, size_t **mem_out) {
    size_t n = rows->n, ng = 0;
    char **keys = (char **)gv_calloc(n ? n : 1, sizeof(char *));
    size_t *gid = (size_t *)gv_alloc((n ? n : 1) * sizeof(size_t));
    size_t *mem = (size_t *)gv_alloc((n ? n : 1) * sizeof(size_t));
    size_t *off = NULL;
    GV_InternSet set; memset(&set, 0, sizeof(set));
    int ok = keys && gid && mem;
    for (size_t i = 0; ok && i < n; i++) {
        keys[i] = cy_group_key(kg, keyopd, nk, &rows->r[i]);
        if (!keys[i]) { ok = 0; break; }
        size_t r = gv_intern(&set, gv_hash_str_fold(14695981039346656037ULL, keys[i]), i, cy_key_eq, keys);
        if (r == SIZE_MAX) { ok = 0; break; }
        gid[i] = r == i ? ng++ : gid[r];
    }
    if (ok) ok = (off = (size_t *)gv_calloc(ng + 1, sizeof(size_t))) != NULL;
    if (ok) {
        for (size_t i = 0; i < n; i++) off[gid[i] + 1]++;
        for (size_t g = 0; g < ng; g++) off[g + 1] += off[g];
        for (size_t i = 0; i < n; i++) mem[off[gid[i]]++] = i;
        for (size_t g = ng; g > 0; g--) off[g] = off[g - 1];
        off[0] = 0;
    }
    for (size_t i = 0; keys && i < n; i++) gv_free(keys[i]);
    gv_free(keys); gv_free(gid);
    gv_intern_free(&set);
    if (!ok) { gv_free(off); gv_free(mem); return SIZE_MAX; }
    *off_out = off;
    *mem_out = mem;
    return ng;
}

typedef struct { char **cells; size_t ncols; } CyCellsCtx;

/** @brief Equality of two projected rows cell by cell. */
static int cy_cells_eq(void *ctx, size_t a, size_t b) {
    const CyCellsCtx *c = (const CyCellsCtx *)ctx;
    return gv_cells_eq(&c->cells[a * c->ncols], &c->cells[b * c->ncols], c->ncols);
}

typedef struct { char **keys; size_t nk; const Ord *ords; } CySortCtx;

/** @brief Compare two projected rows by their precomputed ORDER BY keys. */
static int cy_sort_cmp(void *ctx, size_t a, size_t b) {
    const CySortCtx *s = (const CySortCtx *)ctx;
    for (size_t oi = 0; oi < s->nk; oi++) {
        const char *ka = s->keys[a * s->nk + oi], *kb = s->keys[b * s->nk + oi];
        int c = (ka && kb) ? cmp_vals(ka, kb) : 0;
        if (c) return s->ords[oi].desc ? -c : c;
    }
    return 0;
}

/** @brief Project, aggregate, order, de-duplicate and page @p rows into @p res. */
static int build_projection(GV_CypherEngine *eng, RowSet *rows, Ret *items, size_t ni,
                            Ord *ords, size_t no, int distinct, long skip, long limit,
                            GV_CypherResult *res) {
    GV_KnowledgeGraph *kg = eng->kg;
    int agg = has_agg(items, ni);

    Cells out; memset(&out, 0, sizeof(out));
    size_t out_rows = 0;

    if (!agg) {
        for (size_t r = 0; r < rows->n; r++) {
            for (size_t c = 0; c < ni; c++) cells_add(&out, val_of(kg, &items[c].opd, &rows->r[r]));
            out_rows++;
        }
    } else {
        const Opd *keyopd[CY_MAXRET]; size_t nk = 0;
        for (size_t c = 0; c < ni; c++) if (items[c].agg == AG_NONE) keyopd[nk++] = &items[c].opd;
        size_t *off = NULL, *mem = NULL;
        size_t ng = cy_group_rows(kg, rows, keyopd, nk, &off, &mem);
        if (ng == SIZE_MAX) return -1;
        for (size_t gi = 0; gi < ng; gi++) {
            const size_t *gm = mem + off[gi];
            size_t nr = off[gi + 1] - off[gi];
            for (size_t c = 0; c < ni; c++) {
                if (items[c].agg == AG_NONE) {
                    cells_add(&out, val_of(kg, &items[c].opd, &rows->r[gm[0]]));
                } else if (items[c].agg == AG_COUNTSTAR || items[c].agg == AG_COUNT) {
                    char b[32]; snprintf(b, sizeof(b), "%zu", nr); cells_add(&out, gv_dup_cstr(b));
                } else if (items[c].agg == AG_COLLECT) {
                    char **el = (char **)gv_alloc((nr ? nr : 1) * sizeof(char *));
                    for (size_t k = 0; k < nr; k++) el[k] = val_of(kg, &items[c].opd, &rows->r[gm[k]]);
                    cells_add(&out, cy_list_encode(el, nr));
                    for (size_t k = 0; k < nr; k++) gv_free(el[k]);
                    gv_free(el);
                } else {
                    double acc = 0, mn = 0, mx = 0; size_t cntn = 0;
                    double *vals = (double *)gv_alloc((nr ? nr : 1) * sizeof(double));
                    for (size_t k = 0; k < nr; k++) {
                        char *v = val_of(kg, &items[c].opd, &rows->r[gm[k]]);
                        double d;
                        if (is_num(v, &d)) {
                            if (cntn == 0) { mn = mx = d; } else { if (d < mn) mn = d; if (d > mx) mx = d; }
                            acc += d;
                            if (vals) vals[cntn] = d;
                            cntn++;
                        }
                        gv_free(v);
                    }
                    double outv = 0;
                    if (items[c].agg == AG_SUM) outv = acc;
                    else if (items[c].agg == AG_AVG) outv = cntn ? acc / cntn : 0;
                    else if (items[c].agg == AG_MIN) outv = mn;
                    else if (items[c].agg == AG_MAX) outv = mx;
                    else if (items[c].agg == AG_STDEV || items[c].agg == AG_STDEVP) {
                        double mean = cntn ? acc / cntn : 0, ss = 0;
                        for (size_t k = 0; vals && k < cntn; k++) { double dv = vals[k] - mean; ss += dv * dv; }
                        if (items[c].agg == AG_STDEV) outv = cntn > 1 ? sqrt(ss / (cntn - 1)) : 0;
                        else outv = cntn > 0 ? sqrt(ss / cntn) : 0;
                    } else if (vals) {
                        outv = cy_percentile(vals, cntn, items[c].aggarg, items[c].agg == AG_PCTCONT);
                    }
                    gv_free(vals);
                    char b[48]; gv_snprintf_c(b, sizeof(b), "%g", outv); cells_add(&out, gv_dup_cstr(b));
                }
            }
            out_rows++;
        }
        gv_free(off);
        gv_free(mem);
    }

    char **colnames = (char **)gv_alloc(ni * sizeof(char *));
    for (size_t c = 0; c < ni; c++) colnames[c] = col_name(&items[c]);

    long start = skip > 0 ? skip : 0;
    size_t *perm = (size_t *)gv_alloc((out_rows ? out_rows : 1) * sizeof(size_t));
    if (!perm) {
        for (size_t i = 0; i < out.n; i++) gv_free(out.cells[i]);
        gv_free(out.cells);
        for (size_t c = 0; c < ni; c++) gv_free(colnames[c]);
        gv_free(colnames);
        return -1;
    }
    for (size_t i = 0; i < out_rows; i++) perm[i] = i;
    size_t sorted_rows = out_rows;

    if (no > 0 && out_rows > 1) {
        int ocol[CY_MAXORD];
        for (size_t oi = 0; oi < no; oi++) {
            char key[160];
            if (ords[oi].opd.k == OPD_TYPE) snprintf(key, sizeof(key), "type(%s)", ords[oi].opd.var);
            else if (ords[oi].opd.k == OPD_PROP) snprintf(key, sizeof(key), "%s.%s", ords[oi].opd.var, ords[oi].opd.prop);
            else snprintf(key, sizeof(key), "%s", ords[oi].opd.var ? ords[oi].opd.var : "");
            ocol[oi] = -1;
            for (size_t c = 0; c < ni; c++) {
                if (items[c].alias && ords[oi].opd.k == OPD_VAR && strcmp(items[c].alias, ords[oi].opd.var) == 0) { ocol[oi] = (int)c; break; }
                if (strcmp(colnames[c], key) == 0) { ocol[oi] = (int)c; break; }
            }
        }
        char **keys = (char **)gv_calloc(out_rows * no, sizeof(char *));
        if (keys) {
            for (size_t i = 0; i < out_rows; i++)
                for (size_t oi = 0; oi < no; oi++)
                    keys[i * no + oi] = ocol[oi] >= 0 ? out.cells[i * ni + (size_t)ocol[oi]]
                                      : !agg ? val_of(kg, &ords[oi].opd, &rows->r[i]) : NULL;
            CySortCtx sc = { keys, no, ords };
            if (!distinct && limit >= 0 && (size_t)start + (size_t)limit < out_rows) {
                sorted_rows = (size_t)start + (size_t)limit;
                gv_idx_topk(perm, out_rows, sorted_rows, cy_sort_cmp, &sc);
            } else {
                gv_idx_sort(perm, out_rows, cy_sort_cmp, &sc);
            }
            for (size_t i = 0; i < out_rows; i++)
                for (size_t oi = 0; oi < no; oi++)
                    if (ocol[oi] < 0) gv_free(keys[i * no + oi]);
            gv_free(keys);
        }
    }

    char **ordered = (char **)gv_alloc((sorted_rows ? sorted_rows : 1) * ni * sizeof(char *));
    unsigned char *used = (unsigned char *)gv_calloc(out_rows ? out_rows : 1, 1);
    if (!ordered || !used) {
        gv_free(ordered); gv_free(used); gv_free(perm);
        for (size_t i = 0; i < out.n; i++) gv_free(out.cells[i]);
        gv_free(out.cells);
        for (size_t c = 0; c < ni; c++) gv_free(colnames[c]);
        gv_free(colnames);
        return -1;
    }
    for (size_t i = 0; i < sorted_rows; i++) {
        used[perm[i]] = 1;
        memcpy(&ordered[i * ni], &out.cells[perm[i] * ni], ni * sizeof(char *));
    }
    for (size_t i = 0; i < out_rows; i++)
        if (!used[i]) for (size_t c = 0; c < ni; c++) gv_free(out.cells[i * ni + c]);
    gv_free(used);
    gv_free(perm);
    gv_free(out.cells);
    out.cells = ordered;
    out_rows = sorted_rows;

    if (distinct && out_rows > 1) {
        GV_InternSet set; memset(&set, 0, sizeof(set));
        CyCellsCtx cc = { out.cells, ni };
        size_t w = 0;
        for (size_t i = 0; i < out_rows; i++) {
            if (w != i) memmove(&out.cells[w * ni], &out.cells[i * ni], ni * sizeof(char *));
            size_t r = gv_intern(&set, gv_hash_cells(&out.cells[w * ni], ni), w, cy_cells_eq, &cc);
            if (r != w && r != SIZE_MAX) {
                for (size_t c = 0; c < ni; c++) gv_free(out.cells[w * ni + c]);
                continue;
            }
            w++;
        }
        gv_intern_free(&set);
        out_rows = w;
    }

    long end = (limit >= 0) ? (start + limit) : (long)out_rows;
    if (start > (long)out_rows) start = out_rows;
    if (end > (long)out_rows) end = out_rows;
    long kept = end - start; if (kept < 0) kept = 0;

    res->column_count = ni;
    res->column_names = colnames;
    res->row_count = (size_t)kept;
    res->column_values = (char **)gv_alloc((kept ? (size_t)kept : 1) * ni * sizeof(char *));
    for (long r = 0; r < kept; r++)
        for (size_t c = 0; c < ni; c++)
            res->column_values[r * ni + c] = cy_finalize(out.cells[(start + r) * ni + c]);
    for (long r = 0; r < (long)out_rows; r++)
        if (r < start || r >= end)
            for (size_t c = 0; c < ni; c++) gv_free(out.cells[r * ni + c]);
    gv_free(out.cells);
    return 0;
}

/* RETURN parse */

static Agg agg_of(const Tok *t) {
    if (cy_kw(t, "count")) return AG_COUNT;
    if (cy_kw(t, "collect")) return AG_COLLECT;
    if (cy_kw(t, "sum")) return AG_SUM;
    if (cy_kw(t, "avg")) return AG_AVG;
    if (cy_kw(t, "min")) return AG_MIN;
    if (cy_kw(t, "max")) return AG_MAX;
    if (cy_kw(t, "stdev")) return AG_STDEV;
    if (cy_kw(t, "stdevp")) return AG_STDEVP;
    if (cy_kw(t, "percentilecont")) return AG_PCTCONT;
    if (cy_kw(t, "percentiledisc")) return AG_PCTDISC;
    return AG_NONE;
}
static int parse_return(Lex *lx, Ret *items, size_t *ni, int *distinct, int *star) {
    *ni = 0; *distinct = 0; *star = 0;
    if (cy_kw(cy_pk(lx), "distinct")) { *distinct = 1; cy_adv(lx); }
    if (cy_pk(lx)->t == T_STAR) { *star = 1; cy_adv(lx); return 0; }
    for (;;) {
        if (*ni >= CY_MAXRET) { snprintf(lx->err, CY_ERR, "too many RETURN items"); return -1; }
        Ret *it = &items[*ni]; memset(it, 0, sizeof(*it));
        Agg a = agg_of(cy_pk(lx));
        if (a != AG_NONE) {
            cy_adv(lx);
            if (cy_eat(lx, T_LP, "'('")) return -1;
            if (a == AG_COUNT && cy_pk(lx)->t == T_STAR) { it->agg = AG_COUNTSTAR; cy_adv(lx); }
            else {
                if (cy_kw(cy_pk(lx), "distinct")) cy_adv(lx);
                it->agg = a;
                if (cy_parse_operand(lx, &it->opd)) return -1;
                if (cy_agg_has_pct(a)) {
                    if (cy_eat(lx, T_COMMA, "','")) return -1;
                    if (cy_pk(lx)->t != T_NUMBER) { snprintf(lx->err, CY_ERR, "percentile expects a numeric fraction"); return -1; }
                    it->aggarg = gv_strtod_c(cy_adv(lx)->s, NULL);
                }
            }
            if (cy_eat(lx, T_RP, "')'")) return -1;
        } else {
            if (cy_parse_operand(lx, &it->opd)) return -1;
        }
        if (cy_kw(cy_pk(lx), "as")) { cy_adv(lx);
            if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected alias"); return -1; }
            it->alias = gv_dup_cstr(cy_adv(lx)->s);
        }
        (*ni)++;
        if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
        break;
    }
    return 0;
}

/* CREATE/MERGE */

/* Resolve a prop value: a '\x04'-prefixed value is a variable reference into sym. */
static char *resolve_pv(GV_CypherEngine *eng, Row *sym, const char *pv) {
    if (pv && pv[0] == '\x04') {
        Bind *b = row_find(sym, pv + 1);
        if (!b) return gv_dup_cstr("");
        if (b->is_rel || b->is_val) return gv_dup_cstr(b->pred ? b->pred : "");
        const GV_KGEntity *e = kg_get_entity_locked(eng->kg, b->id);
        return gv_dup_cstr(e && e->name ? e->name : "");
    }
    return gv_dup_cstr(pv ? pv : "");
}
static uint64_t ensure_node(GV_CypherEngine *eng, const Node *n, Row *sym, int *created) {
    if (created) *created = 0;
    Bind *b = row_find(sym, n->var);
    if (b && !b->is_rel && !b->is_val) return b->id;
    char *nm = NULL;
    for (size_t i = 0; i < n->np; i++) if (strcmp(n->pk[i], "name") == 0) nm = resolve_pv(eng, sym, n->pv[i]);
    uint64_t id = kg_add_entity_locked(eng->kg, nm ? nm : (n->var ? n->var : "node"), n->label ? n->label : "Node");
    gv_free(nm);
    if (id == 0) return 0;
    if (created) *created = 1;
    for (size_t i = 0; i < n->np; i++)
        if (strcmp(n->pk[i], "name") != 0) { char *v = resolve_pv(eng, sym, n->pv[i]); kg_set_entity_prop_locked(eng->kg, id, n->pk[i], v); gv_free(v); }
    if (n->var) row_bind_node(sym, n->var, id);
    return id;
}
/* Create a whole pattern (chain) into the graph; sym seeds/collects var bindings. */
static void create_pattern(GV_CypherEngine *eng, const Pattern *p, Row *sym, GV_CypherResult *res) {
    uint64_t prev = 0; int c;
    for (size_t i = 0; i < p->nn; i++) {
        uint64_t id = ensure_node(eng, &p->node[i], sym, &c);
        if (id && c) res->nodes_created++;
        if (i > 0 && id && prev) {
            const Rel *r = &p->rel[i - 1];
            uint64_t s = (r->dir == -1) ? id : prev;
            uint64_t o = (r->dir == -1) ? prev : id;
            const char *rtype = r->type ? r->type : "RELATED";
            uint64_t rid = kg_add_relation_locked(eng->kg, s, rtype, o, 1.0f);
            if (rid != 0) {
                res->relationships_created++;
                for (size_t k = 0; k < r->np; k++) {   /* inline relationship properties */
                    char *v = resolve_pv(eng, sym, r->pv[k]);
                    kg_set_relation_prop_locked(eng->kg, rid, r->pk[k], v);
                    gv_free(v);
                }
                if (r->var && !row_find(sym, r->var)) row_bind_rel(sym, r->var, rtype, rid);
            }
        }
        prev = id;
    }
}

/* executor */

/* Parse `var.prop = expr [, ...]` into a SetItem list. The value is a full value
 * expression (arithmetic, property refs, functions), evaluated per-row at apply. */
static int parse_setlist(Lex *lx, SetItem *out, size_t *n, size_t cap) {
    for (;;) {
        if (*n >= cap) { snprintf(lx->err, CY_ERR, "too many SET items"); return -1; }
        if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected variable in SET"); return -1; }
        out[*n].var = gv_dup_cstr(cy_adv(lx)->s); out[*n].prop = NULL; out[*n].valexpr = NULL;
        if (cy_eat(lx, T_DOT, "'.'")) { cy_setitem_free(&out[*n]); return -1; }
        out[*n].prop = (cy_pk(lx)->t == T_IDENT) ? gv_dup_cstr(cy_adv(lx)->s) : NULL;
        if (cy_eat(lx, T_EQ, "'='")) { cy_setitem_free(&out[*n]); return -1; }
        out[*n].valexpr = cy_parse_add(lx);
        if (!out[*n].valexpr) { snprintf(lx->err, CY_ERR, "expected value in SET"); cy_setitem_free(&out[*n]); return -1; }
        (*n)++;
        if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
        break;
    }
    return 0;
}
static void apply_sets(GV_CypherEngine *eng, Row *row, SetItem *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        Bind *b = row_find(row, s[i].var);
        if (!b || !s[i].prop || !s[i].valexpr) continue;
        char *v = val_of(eng->kg, s[i].valexpr, row);
        if (b->is_rel)        kg_set_relation_prop_locked(eng->kg, b->id, s[i].prop, v ? v : "");
        else if (!b->is_val)  kg_set_entity_prop_locked(eng->kg, b->id, s[i].prop, v ? v : "");
        gv_free(v);
    }
}
static long parse_int(Lex *lx) {
    if (cy_pk(lx)->t == T_NUMBER) return strtol(cy_adv(lx)->s, NULL, 10);
    return -1;
}

/* CALL db.labels() | db.relationshipTypes() [YIELD col] - built-in procedures. */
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
    if (cy_kw(cy_pk(lx), "yield")) { cy_adv(lx); if (cy_pk(lx)->t == T_IDENT) colname = gv_dup_cstr(cy_adv(lx)->s); }

    char *buf[4096]; int n = 0;
    const char *defcol = "value";
    if (strcasecmp(proc, "db.labels") == 0) { n = kg_get_entity_types_locked(eng->kg, buf, 4096); defcol = "label"; }
    else if (strcasecmp(proc, "db.relationshiptypes") == 0) { n = kg_get_predicates_locked(eng->kg, buf, 4096); defcol = "relationshipType"; }
    else if (strcasecmp(proc, "db.indexes") == 0) {
        for (size_t k = 0; k < eng->nidx && n < 4096; k++) {
            size_t ln = strlen(eng->idx_label[k]) + strlen(eng->idx_prop[k]) + 4;
            char *s = (char *)gv_alloc(ln); snprintf(s, ln, "%s(%s)", eng->idx_label[k], eng->idx_prop[k]);
            buf[n++] = s;
        }
        defcol = "index";
    }
    else { snprintf(eng->err, CY_ERR, "unknown procedure '%s'", proc); gv_free(colname); return -1; }
    if (n < 0) n = 0;

    res->column_count = 1;
    res->column_names = (char **)gv_alloc(sizeof(char *));
    res->column_names[0] = colname ? colname : gv_dup_cstr(defcol);
    res->row_count = (size_t)n;
    res->column_values = (char **)gv_alloc((n ? (size_t)n : 1) * sizeof(char *));
    for (int i = 0; i < n; i++) { res->column_values[i] = buf[i]; } /* transfer ownership */
    return 0;
}

/** @brief Row cap SKIP+LIMIT for a MATCH feeding a plain RETURN, or 0 when no cap applies. */
static size_t cy_limit_pushdown(const Lex *lx) {
    size_t i = lx->pos;
    if (i >= lx->n || !cy_kw(&lx->v[i], "return")) return 0;
    long skip = 0, limit = -1;
    int depth = 0;
    for (i++; i < lx->n && lx->v[i].t != T_EOF; i++) {
        const Tok *t = &lx->v[i];
        if (t->t == T_LP || t->t == T_LB || t->t == T_LC) { depth++; continue; }
        if (t->t == T_RP || t->t == T_RB || t->t == T_RC) { if (depth == 0) return 0; depth--; continue; }
        if (t->t != T_IDENT) continue;
        if (cy_kw(t, "distinct") || cy_kw(t, "order") || cy_kw(t, "union")) return 0;
        if (agg_of(t) != AG_NONE && i + 1 < lx->n && lx->v[i + 1].t == T_LP) return 0;
        if (depth == 0 && i + 1 < lx->n && lx->v[i + 1].t == T_NUMBER) {
            if (cy_kw(t, "skip")) skip = strtol(lx->v[i + 1].s, NULL, 10);
            else if (cy_kw(t, "limit")) limit = strtol(lx->v[i + 1].s, NULL, 10);
        }
    }
    if (limit <= 0 || skip < 0) return 0;
    return (size_t)skip + (size_t)limit;
}

/* GCC -O3 emits a false-positive maybe-uninitialized for `no` here (it is
 * initialised to 0 at its declaration); the strict build already whitelists it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
static int run(GV_CypherEngine *eng, Lex *lx, GV_CypherResult *res) {
    memset(res, 0, sizeof(*res));
    RowSet rows; memset(&rows, 0, sizeof(rows));
    Expr *pending_where = NULL;
    int rc = -1;

    /* Reading clauses: (OPTIONAL)? MATCH pattern (WHERE expr)? , repeatable */
    for (;;) {
        int optional = 0;
        if (cy_kw(cy_pk(lx), "optional")) { optional = 1; cy_adv(lx); }
        if (cy_kw(cy_pk(lx), "match")) {
            cy_adv(lx);
            Pattern pats[CY_MAXPAT]; char *pvars[CY_MAXPAT]; size_t npat = 0;
            int perr = 0;
            for (;;) {
                if (npat >= CY_MAXPAT) { snprintf(lx->err, CY_ERR, "too many patterns in MATCH"); perr = 1; break; }
                /* optional path variable:  p = (pattern) */
                pvars[npat] = NULL;
                if (cy_pk(lx)->t == T_IDENT && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_EQ) {
                    pvars[npat] = gv_dup_cstr(cy_adv(lx)->s); cy_adv(lx);
                }
                if (cy_parse_pattern(lx, &pats[npat])) { cy_pattern_clear(&pats[npat]); gv_free(pvars[npat]); perr = 1; break; }
                npat++;
                if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
                break;
            }
            if (!perr && cy_kw(cy_pk(lx), "where")) {
                cy_adv(lx);
                pending_where = cy_parse_or(lx);
                if (!pending_where) perr = 1;
            }
            if (!perr) {
                size_t cap = optional ? 0 : cy_limit_pushdown(lx);
                for (size_t k = 0; k < npat; k++) {
                    int last = k + 1 == npat;
                    RowSet nr = cy_match_pattern(eng, &pats[k], &rows, optional, pvars[k],
                                                 (last && !optional) ? pending_where : NULL,
                                                 last ? cap : 0);
                    rs_free(&rows); rows = nr;
                }
                if (pending_where && optional) {
                    RowSet f; memset(&f, 0, sizeof(f));
                    for (size_t i = 0; i < rows.n; i++) {
                        if (eval_expr(eng->kg, pending_where, &rows.r[i])) rs_add(&f, rows.r[i]);
                        else row_free(&rows.r[i]);
                    }
                    rows.n = 0; rs_free(&rows); rows = f;
                }
            }
            for (size_t k = 0; k < npat; k++) { cy_pattern_clear(&pats[k]); gv_free(pvars[k]); }
            cy_expr_free(pending_where); pending_where = NULL;
            if (perr) goto done;
            continue;
        }
        if (cy_kw(cy_pk(lx), "unwind")) {
            cy_adv(lx);
            /* UNWIND <expr> AS var  (expr evaluates to a list per input row) */
            Opd uexpr; if (cy_parse_operand(lx, &uexpr)) goto done;
            if (!cy_kw(cy_pk(lx), "as")) { snprintf(lx->err, CY_ERR, "expected AS in UNWIND"); cy_opd_clear(&uexpr); goto done; }
            cy_adv(lx);
            if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected UNWIND variable"); cy_opd_clear(&uexpr); goto done; }
            char *uvar = gv_dup_cstr(cy_adv(lx)->s);
            RowSet nr; memset(&nr, 0, sizeof(nr));
            RowSet seed; memset(&seed, 0, sizeof(seed)); int own = 0;
            RowSet *src = &rows;
            if (rows.n == 0) { Row e; memset(&e, 0, sizeof(e)); rs_add(&seed, e); src = &seed; own = 1; }
            for (size_t i = 0; i < src->n; i++) {
                char *lv = val_of(eng->kg, &uexpr, &src->r[i]);
                char **el; size_t ne = cy_list_split(lv, &el);
                if (!cy_is_list(lv)) { /* scalar -> single-element */
                    Row rw = row_copy(&src->r[i]); row_bind_val(&rw, uvar, lv); rs_add(&nr, rw);
                } else {
                    for (size_t k = 0; k < ne; k++) { Row rw = row_copy(&src->r[i]); row_bind_val(&rw, uvar, el[k]); rs_add(&nr, rw); }
                }
                for (size_t k = 0; k < ne; k++) gv_free(el[k]);
                gv_free(el); gv_free(lv);
            }
            if (own) rs_free(&seed);
            rs_free(&rows); rows = nr;
            cy_opd_clear(&uexpr); gv_free(uvar);
            continue;
        }
        if (cy_kw(cy_pk(lx), "with")) {
            cy_adv(lx);
            int wdistinct = 0;
            if (cy_kw(cy_pk(lx), "distinct")) { wdistinct = 1; cy_adv(lx); }
            /* WITH item [AS alias] , ... [WHERE expr] - supports aggregation. */
            Opd wopd[CY_MAXRET]; char *walias[CY_MAXRET]; Agg wagg[CY_MAXRET]; double wpct[CY_MAXRET]; size_t nw2 = 0;
            int werr = 0, anyagg = 0;
            for (;;) {
                if (nw2 >= CY_MAXRET) { werr = 1; break; }
                memset(&wopd[nw2], 0, sizeof(wopd[nw2]));
                Agg a = agg_of(cy_pk(lx));
                if (a != AG_NONE) {
                    cy_adv(lx);
                    if (cy_eat(lx, T_LP, "'('")) { werr = 1; break; }
                    if (a == AG_COUNT && cy_pk(lx)->t == T_STAR) { wagg[nw2] = AG_COUNTSTAR; cy_adv(lx); }
                    else { if (cy_kw(cy_pk(lx), "distinct")) cy_adv(lx); wagg[nw2] = a; if (cy_parse_operand(lx, &wopd[nw2])) { werr = 1; break; }
                           if (cy_agg_has_pct(a)) { if (cy_eat(lx, T_COMMA, "','")) { werr = 1; break; } if (cy_pk(lx)->t != T_NUMBER) { werr = 1; break; } wpct[nw2] = gv_strtod_c(cy_adv(lx)->s, NULL); } }
                    if (cy_eat(lx, T_RP, "')'")) { werr = 1; break; }
                    anyagg = 1;
                } else { wagg[nw2] = AG_NONE; if (cy_parse_operand(lx, &wopd[nw2])) { werr = 1; break; } }
                walias[nw2] = NULL;
                if (cy_kw(cy_pk(lx), "as")) { cy_adv(lx); if (cy_pk(lx)->t == T_IDENT) walias[nw2] = gv_dup_cstr(cy_adv(lx)->s); }
                nw2++;
                if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
                break;
            }
            if (werr) { for (size_t i=0;i<=nw2 && i<CY_MAXRET;i++){ cy_opd_clear(&wopd[i]); if(i<nw2) gv_free(walias[i]); } snprintf(lx->err, CY_ERR, "invalid WITH"); goto done; }
            RowSet nr; memset(&nr, 0, sizeof(nr));
            if (!anyagg) {
                GV_InternSet wset; memset(&wset, 0, sizeof(wset));
                for (size_t i = 0; i < rows.n; i++) {
                    Row nwr; memset(&nwr, 0, sizeof(nwr));
                    for (size_t c = 0; c < nw2; c++) {
                        if (wopd[c].k == OPD_VAR && !walias[c]) {
                            Bind *b = row_find(&rows.r[i], wopd[c].var);
                            if (b) { if (b->is_rel) row_bind_rel(&nwr, b->var, b->pred, b->id);
                                     else if (b->is_val) row_bind_val(&nwr, b->var, b->pred);
                                     else row_bind_node(&nwr, b->var, b->id);
                                     continue; }
                        }
                        char *v = val_of(eng->kg, &wopd[c], &rows.r[i]);
                        const char *nm = walias[c] ? walias[c] : wopd[c].var ? wopd[c].var : "expr";
                        row_bind_val(&nwr, nm, v); gv_free(v);
                    }
                    size_t before = nr.n;
                    rs_add(&nr, nwr);
                    if (wdistinct && nr.n > before) {
                        size_t r = gv_intern(&wset, row_proj_hash(&nr.r[before]), before, row_proj_eq_at, &nr);
                        if (r != before && r != SIZE_MAX) row_free(&nr.r[--nr.n]);
                    }
                }
                gv_intern_free(&wset);
            } else {
                const Opd *keyopd[CY_MAXRET]; size_t nk = 0;
                for (size_t c = 0; c < nw2; c++) if (wagg[c] == AG_NONE) keyopd[nk++] = &wopd[c];
                size_t *off = NULL, *mem = NULL;
                size_t ng = cy_group_rows(eng->kg, &rows, keyopd, nk, &off, &mem);
                if (ng == SIZE_MAX) {
                    for (size_t i = 0; i < nw2; i++) { cy_opd_clear(&wopd[i]); gv_free(walias[i]); }
                    snprintf(lx->err, CY_ERR, "out of memory");
                    goto done;
                }
                for (size_t gi = 0; gi < ng; gi++) {
                    const size_t *gm = mem + off[gi];
                    size_t gn = off[gi + 1] - off[gi];
                    size_t first = gm[0];
                    Row nwr; memset(&nwr, 0, sizeof(nwr));
                    for (size_t c = 0; c < nw2; c++) {
                        const char *nm = walias[c] ? walias[c] : wopd[c].var ? wopd[c].var : "agg";
                        if (wagg[c] == AG_NONE) {
                            if (wopd[c].k == OPD_VAR && !walias[c]) { Bind *b = row_find(&rows.r[first], wopd[c].var);
                                if (b) { if (b->is_rel) row_bind_rel(&nwr,b->var,b->pred,b->id); else if (b->is_val) row_bind_val(&nwr,b->var,b->pred); else row_bind_node(&nwr,b->var,b->id); continue; } }
                            char *v = val_of(eng->kg, &wopd[c], &rows.r[first]); row_bind_val(&nwr, nm, v); gv_free(v);
                        } else if (wagg[c] == AG_COUNTSTAR || wagg[c] == AG_COUNT) {
                            char b[32]; snprintf(b, sizeof(b), "%zu", gn); row_bind_val(&nwr, nm, b);
                        } else if (wagg[c] == AG_COLLECT) {
                            char **el = (char **)gv_alloc(gn * sizeof(char *));
                            size_t ne = 0;
                            for (size_t k = 0; el && k < gn; k++) el[ne++] = val_of(eng->kg, &wopd[c], &rows.r[gm[k]]);
                            char *enc = cy_list_encode(el, ne); row_bind_val(&nwr, nm, enc); gv_free(enc);
                            for (size_t i = 0; i < ne; i++) gv_free(el[i]);
                            gv_free(el);
                        } else {
                            double acc = 0, mn = 0, mx = 0; size_t cn = 0;
                            double *pv = (double *)gv_alloc(gn * sizeof(double));
                            for (size_t k = 0; k < gn; k++) {
                                char *v = val_of(eng->kg, &wopd[c], &rows.r[gm[k]]);
                                double d;
                                if (is_num(v, &d)) {
                                    if (!cn) { mn = mx = d; } else { if (d < mn) mn = d; if (d > mx) mx = d; }
                                    acc += d;
                                    if (pv) pv[cn] = d;
                                    cn++;
                                }
                                gv_free(v);
                            }
                            double ov = 0;
                            if (wagg[c] == AG_STDEV || wagg[c] == AG_STDEVP) {
                                double mean = cn ? acc / cn : 0, ss = 0;
                                for (size_t k = 0; pv && k < cn; k++) { double dv = pv[k] - mean; ss += dv * dv; }
                                ov = wagg[c] == AG_STDEV ? (cn > 1 ? sqrt(ss / (cn - 1)) : 0) : (cn > 0 ? sqrt(ss / cn) : 0);
                            } else if (cy_agg_has_pct(wagg[c])) {
                                if (pv) ov = cy_percentile(pv, cn, wpct[c], wagg[c] == AG_PCTCONT);
                            } else {
                                ov = wagg[c] == AG_SUM ? acc : wagg[c] == AG_AVG ? (cn ? acc / cn : 0) : wagg[c] == AG_MIN ? mn : mx;
                            }
                            gv_free(pv);
                            char *v = fmt_num(ov); row_bind_val(&nwr, nm, v); gv_free(v);
                        }
                    }
                    rs_add(&nr, nwr);
                }
                gv_free(off);
                gv_free(mem);
            }
            rs_free(&rows); rows = nr;
            for (size_t i = 0; i < nw2; i++) { cy_opd_clear(&wopd[i]); gv_free(walias[i]); }
            if (cy_kw(cy_pk(lx), "where")) {
                cy_adv(lx);
                Expr *we = cy_parse_or(lx);
                if (!we) goto done;
                RowSet f; memset(&f, 0, sizeof(f));
                for (size_t i = 0; i < rows.n; i++) {
                    if (eval_expr(eng->kg, we, &rows.r[i])) rs_add(&f, rows.r[i]);
                    else row_free(&rows.r[i]);
                }
                rows.n = 0; rs_free(&rows); rows = f;
                cy_expr_free(we);
            }
            continue;
        }
        if (cy_kw(cy_pk(lx), "foreach")) {
            cy_adv(lx);
            /* FOREACH ( var IN listExpr | CREATE pattern | SET ... ) */
            if (cy_eat(lx, T_LP, "'('")) goto done;
            if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected FOREACH variable"); goto done; }
            char *fvar = gv_dup_cstr(cy_adv(lx)->s);
            if (!cy_kw(cy_pk(lx), "in")) { snprintf(lx->err, CY_ERR, "expected IN"); gv_free(fvar); goto done; }
            cy_adv(lx);
            Opd flist; if (cy_parse_operand(lx, &flist)) { gv_free(fvar); goto done; }
            if (cy_eat(lx, T_PIPE, "'|'")) { gv_free(fvar); cy_opd_clear(&flist); goto done; }
            /* inner clause: CREATE pattern  OR  SET items */
            int inner_create = 0; Pattern fp; memset(&fp, 0, sizeof(fp));
            SetItem fsets[CY_MAXSET]; size_t fns = 0;
            if (cy_kw(cy_pk(lx), "create")) { cy_adv(lx); inner_create = 1; if (cy_parse_pattern(lx, &fp)) { cy_pattern_clear(&fp); gv_free(fvar); cy_opd_clear(&flist); goto done; } }
            else if (cy_kw(cy_pk(lx), "set")) { cy_adv(lx); if (parse_setlist(lx, fsets, &fns, CY_MAXSET)) { for (size_t i=0;i<fns;i++) cy_setitem_free(&fsets[i]); gv_free(fvar); cy_opd_clear(&flist); goto done; } }
            else { snprintf(lx->err, CY_ERR, "FOREACH body must be CREATE or SET"); gv_free(fvar); cy_opd_clear(&flist); goto done; }
            if (cy_eat(lx, T_RP, "')'")) { if (inner_create) cy_pattern_clear(&fp); for (size_t i=0;i<fns;i++) cy_setitem_free(&fsets[i]); gv_free(fvar); cy_opd_clear(&flist); goto done; }
            /* execute side effects per input row per list element (rows pass through unchanged) */
            RowSet seed; memset(&seed, 0, sizeof(seed)); int own = 0; RowSet *src = &rows;
            if (rows.n == 0) { Row e; memset(&e, 0, sizeof(e)); rs_add(&seed, e); src = &seed; own = 1; }
            for (size_t i = 0; i < src->n; i++) {
                char *lv = val_of(eng->kg, &flist, &src->r[i]);
                char **el; size_t ne = cy_list_split(lv, &el);
                for (size_t k = 0; k < ne; k++) {
                    Row sym = row_copy(&src->r[i]); row_bind_val(&sym, fvar, el[k]);
                    if (inner_create) create_pattern(eng, &fp, &sym, res);
                    else apply_sets(eng, &sym, fsets, fns);
                    row_free(&sym); gv_free(el[k]);
                }
                gv_free(el); gv_free(lv);
            }
            if (own) rs_free(&seed);
            if (inner_create) cy_pattern_clear(&fp);
            for (size_t i = 0; i < fns; i++) cy_setitem_free(&fsets[i]);
            gv_free(fvar); cy_opd_clear(&flist);
            continue;
        }
        break;
    }

    /* Terminal clause */
    if (cy_kw(cy_pk(lx), "remove")) {
        cy_adv(lx);
        /* REMOVE var.prop [, ...] - deletes the property outright. */
        for (;;) {
            if (cy_pk(lx)->t != T_IDENT) { snprintf(lx->err, CY_ERR, "expected variable in REMOVE"); goto done; }
            char *rv = gv_dup_cstr(cy_adv(lx)->s);
            char *rp = NULL;
            if (cy_pk(lx)->t == T_DOT) { cy_adv(lx); if (cy_pk(lx)->t == T_IDENT) rp = gv_dup_cstr(cy_adv(lx)->s); }
            for (size_t i = 0; i < rows.n; i++) {
                Bind *b = row_find(&rows.r[i], rv);
                if (b && rp && !b->is_val) {
                    if (b->is_rel) kg_remove_relation_prop_locked(eng->kg, b->id, rp);
                    else           kg_remove_entity_prop_locked(eng->kg, b->id, rp);
                }
            }
            gv_free(rv); gv_free(rp);
            if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
            break;
        }
        rc = 0; goto done;
    }
    if (cy_kw(cy_pk(lx), "create")) {
        cy_adv(lx);
        for (;;) {
            Pattern p;
            if (cy_parse_pattern(lx, &p)) { cy_pattern_clear(&p); goto done; }
            if (rows.n == 0) { Row sym; memset(&sym, 0, sizeof(sym)); create_pattern(eng, &p, &sym, res); row_free(&sym); }
            else for (size_t i = 0; i < rows.n; i++) { Row sym = row_copy(&rows.r[i]); create_pattern(eng, &p, &sym, res); row_free(&sym); }
            cy_pattern_clear(&p);
            if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
            break;
        }
        rc = 0; goto done;
    }
    if (cy_kw(cy_pk(lx), "merge")) {
        cy_adv(lx);
        Pattern p;
        if (cy_parse_pattern(lx, &p)) { cy_pattern_clear(&p); goto done; }
        /* optional ON CREATE SET / ON MATCH SET */
        SetItem oc[8] = {0}; size_t noc = 0; SetItem om[8] = {0}; size_t nom = 0; int perr = 0;
        while (cy_kw(cy_pk(lx), "on")) {
            cy_adv(lx);
            int cr = cy_kw(cy_pk(lx), "create"), mt = cy_kw(cy_pk(lx), "match");
            if (!cr && !mt) { snprintf(lx->err, CY_ERR, "expected CREATE or MATCH after ON"); perr = 1; break; }
            cy_adv(lx);
            if (!cy_kw(cy_pk(lx), "set")) { snprintf(lx->err, CY_ERR, "expected SET"); perr = 1; break; }
            /* cppcheck-suppress legacyUninitvar */
            cy_adv(lx);
            if (parse_setlist(lx, cr ? oc : om, cr ? &noc : &nom, 8)) { perr = 1; break; }
        }
        if (!perr) {
            RowSet m = match_pattern(eng, &p, &rows, 0);
            if (m.n == 0) {
                Row sym; memset(&sym, 0, sizeof(sym));
                create_pattern(eng, &p, &sym, res);
                apply_sets(eng, &sym, oc, noc);
                row_free(&sym);
            } else {
                for (size_t i = 0; i < m.n; i++) apply_sets(eng, &m.r[i], om, nom);
            }
            rs_free(&m);
            rc = 0;
        }
        for (size_t i = 0; i < noc; i++) cy_setitem_free(&oc[i]);
        for (size_t i = 0; i < nom; i++) cy_setitem_free(&om[i]);
        cy_pattern_clear(&p);
        goto done;
    }
    if (cy_kw(cy_pk(lx), "set")) {
        cy_adv(lx);
        SetItem sets[CY_MAXSET]; size_t ns = 0;
        if (parse_setlist(lx, sets, &ns, CY_MAXSET)) { for (size_t s = 0; s < ns; s++) cy_setitem_free(&sets[s]); goto done; }
        for (size_t i = 0; i < rows.n; i++) apply_sets(eng, &rows.r[i], sets, ns);
        for (size_t s = 0; s < ns; s++) cy_setitem_free(&sets[s]);
        rc = 0; goto done;
    }
    if (cy_kw(cy_pk(lx), "detach")) { cy_adv(lx); if (!cy_kw(cy_pk(lx), "delete")) { snprintf(lx->err, CY_ERR, "expected DELETE"); goto done; } }
    if (cy_kw(cy_pk(lx), "delete")) {
        cy_adv(lx);
        char *vars[CY_MAXDEL]; size_t nv = 0;
        for (;;) {
            if (nv >= CY_MAXDEL || cy_pk(lx)->t != T_IDENT) break;
            vars[nv++] = gv_dup_cstr(cy_adv(lx)->s);
            if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
            break;
        }
        /* collect unique ids to delete (kg_remove_entity cascades relations = DETACH) */
        for (size_t i = 0; i < rows.n; i++)
            for (size_t v = 0; v < nv; v++) {
                Bind *b = row_find(&rows.r[i], vars[v]);
                if (b && !b->is_rel && !b->is_val) kg_remove_entity_locked(eng->kg, b->id);
            }
        for (size_t v = 0; v < nv; v++) gv_free(vars[v]);
        rc = 0; goto done;
    }
    if (cy_kw(cy_pk(lx), "return")) {
        cy_adv(lx);
        Ret items[CY_MAXRET]; size_t ni = 0; int distinct = 0; int star = 0;
        Ord ords[CY_MAXORD]; size_t no = 0; long skip = -1, limit = -1;
        if (parse_return(lx, items, &ni, &distinct, &star)) goto done_ret;
        if (star && rows.n > 0) { /* RETURN * -> all bound variables */
            for (size_t bi = 0; bi < rows.r[0].n && ni < CY_MAXRET; bi++) {
                memset(&items[ni], 0, sizeof(items[ni]));
                items[ni].opd.k = OPD_VAR;
                items[ni].opd.var = gv_dup_cstr(rows.r[0].b[bi].var);
                ni++;
            }
        }
        if (cy_kw(cy_pk(lx), "order")) { cy_adv(lx);
            if (!cy_kw(cy_pk(lx), "by")) { snprintf(lx->err, CY_ERR, "expected BY"); goto done_ret; }
            cy_adv(lx);
            for (;;) {
                if (no >= CY_MAXORD) break;
                if (cy_parse_operand(lx, &ords[no].opd)) goto done_ret;
                ords[no].desc = 0;
                if (cy_kw(cy_pk(lx), "desc")) { ords[no].desc = 1; cy_adv(lx); }
                else if (cy_kw(cy_pk(lx), "asc")) cy_adv(lx);
                no++;
                if (cy_pk(lx)->t == T_COMMA) { cy_adv(lx); continue; }
                break;
            }
        }
        if (cy_kw(cy_pk(lx), "skip")) { cy_adv(lx); skip = parse_int(lx); }
        if (cy_kw(cy_pk(lx), "limit")) { cy_adv(lx); limit = parse_int(lx); }

        rc = build_projection(eng, &rows, items, ni, ords, no, distinct, skip, limit, res);
    done_ret:
        for (size_t i = 0; i < ni; i++) { cy_opd_clear(&items[i].opd); gv_free(items[i].alias); }
        for (size_t i = 0; i < no; i++) cy_opd_clear(&ords[i].opd);
        goto done;
    }

    if (cy_pk(lx)->t == T_EOF) { rc = 0; goto done; }
    snprintf(lx->err, CY_ERR, "expected RETURN, CREATE, MERGE, SET or DELETE");

done:
    cy_expr_free(pending_where);
    rs_free(&rows);
    if (rc != 0 && lx->err[0] && !eng->err[0]) snprintf(eng->err, CY_ERR, "%s", lx->err);
    return rc;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

/* public API */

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

/* Build a one-row plan description for "EXPLAIN <query>": the clause pipeline
 * plus, per MATCH pattern, whether label/name predicates resolve through the
 * KG's type/name hash indexes or fall back to scans. */
static int cypher_explain(GV_CypherEngine *eng, const char *query,
                          GV_CypherResult *result) {
    (void)eng;
    memset(result, 0, sizeof(*result));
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

    const char *p = query + 7;   /* skip "EXPLAIN" */
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    int first_clause = 1;
    for (const char *const *cl = clauses; *cl; cl++) {
        const char *hit = strcasestr(p, *cl);
        if (!hit) continue;
        if (!first_clause) PLAN_APPEND(" -> ");
        PLAN_APPEND(*cl);
        first_clause = 0;
        /* MATCH patterns with a :Label resolve via the type index. */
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

    result->column_count = 1;
    result->column_names = (char **)gv_calloc(1, sizeof(char *));
    result->column_values = (char **)gv_calloc(1, sizeof(char *));
    if (!result->column_names || !result->column_values) {
        gv_free(result->column_names); gv_free(result->column_values);
        memset(result, 0, sizeof(*result));
        return -1;
    }
    result->column_names[0] = gv_dup_cstr("plan");
    result->column_values[0] = gv_dup_cstr(plan);
    if (!result->column_names[0] || !result->column_values[0]) {
        cypher_free_result(result);
        return -1;
    }
    result->row_count = 1;
    return 0;
}

/** @brief Append @p src rows onto @p dst (UNION), skipping rows already present unless @p all; -1 on column mismatch or OOM. */
static int result_union_merge(GV_CypherResult *dst, const GV_CypherResult *src, int all) {
    if (dst->column_count != src->column_count) return -1;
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
    return 0;
}

/* Execute one top-level query segment (no UNION handling). Dispatches the
 * leading clause, including the CALL { subquery } brace form. */
/* Extract (label, property) from an index DDL statement, tolerating both the
 * legacy form  CREATE INDEX ON :Label(prop)  and the modern descriptor form
 * CREATE INDEX FOR (n:Label) ON (n.prop).  Returns 0 and heap-dups *label and
 * *prop on success; -1 otherwise. Leftover tokens (to end of statement) are
 * consumed either way. */
static int parse_index_target(Lex *lx, char **label, char **prop) {
    *label = NULL; *prop = NULL;
    char *dot_prop = NULL, *lp_prop = NULL; /* n.prop form vs legacy :Label(prop) form */
    Tk prev = T_EOF;
    while (cy_pk(lx)->t != T_EOF && cy_pk(lx)->t != T_RC) {
        Tok *t = cy_pk(lx);
        if (cy_kw(t, "union")) break;
        if (t->t == T_IDENT) {
            if (prev == T_COLON && !*label) *label = gv_dup_cstr(t->s);
            else if (prev == T_DOT && !dot_prop) dot_prop = gv_dup_cstr(t->s);
            else if (prev == T_LP && !lp_prop && *label) lp_prop = gv_dup_cstr(t->s);
        }
        prev = t->t;
        cy_adv(lx);
    }
    /* A dotted property (descriptor form `ON (n.prop)`) wins over the bare
     * ident inside parens, which for that form is just the pattern variable. */
    *prop = dot_prop ? dot_prop : lp_prop;
    if (dot_prop && lp_prop) gv_free(lp_prop);
    if (!*label || !*prop) { gv_free(*label); gv_free(*prop); *label = *prop = NULL; return -1; }
    return 0;
}

/* Build a single-column result with `label(prop)` rows describing tracked indexes. */
static int indexes_result(GV_CypherEngine *eng, GV_CypherResult *res) {
    memset(res, 0, sizeof(*res));
    res->column_count = 1;
    res->column_names = (char **)gv_alloc(sizeof(char *));
    res->column_names[0] = gv_dup_cstr("index");
    res->row_count = eng->nidx;
    res->column_values = (char **)gv_alloc((eng->nidx ? eng->nidx : 1) * sizeof(char *));
    for (size_t i = 0; i < eng->nidx; i++) {
        size_t n = strlen(eng->idx_label[i]) + strlen(eng->idx_prop[i]) + 4;
        char *s = (char *)gv_alloc(n);
        snprintf(s, n, "%s(%s)", eng->idx_label[i], eng->idx_prop[i]);
        res->column_values[i] = s;
    }
    return 0;
}

/** @brief CREATE INDEX: build a KG entity-property index used to seed {prop: value} matches. */
static int run_create_index(GV_CypherEngine *eng, Lex *lx, GV_CypherResult *res) {
    cy_adv(lx); cy_adv(lx);
    char *label = NULL, *prop = NULL;
    if (parse_index_target(lx, &label, &prop) != 0) {
        snprintf(lx->err, CY_ERR, "CREATE INDEX: expected :Label(property)"); return -1;
    }
    if (strcmp(prop, "name") != 0 && kg_create_prop_index_locked(eng->kg, prop) != 0) {
        gv_free(label); gv_free(prop); snprintf(lx->err, CY_ERR, "CREATE INDEX: failed to build index"); return -1;
    }
    for (size_t i = 0; i < eng->nidx; i++) /* idempotent: ignore duplicates */
        if (strcmp(eng->idx_label[i], label) == 0 && strcmp(eng->idx_prop[i], prop) == 0) {
            gv_free(label); gv_free(prop); memset(res, 0, sizeof(*res)); return 0;
        }
    char **nl = (char **)gv_realloc(eng->idx_label, (eng->nidx + 1) * sizeof(char *));
    char **np = (char **)gv_realloc(eng->idx_prop, (eng->nidx + 1) * sizeof(char *));
    if (!nl || !np) { gv_free(nl); gv_free(np); gv_free(label); gv_free(prop); snprintf(lx->err, CY_ERR, "OOM"); return -1; }
    eng->idx_label = nl; eng->idx_prop = np;
    eng->idx_label[eng->nidx] = label; eng->idx_prop[eng->nidx] = prop; eng->nidx++;
    memset(res, 0, sizeof(*res));
    return 0;
}

static int run_drop_index(GV_CypherEngine *eng, Lex *lx, GV_CypherResult *res) {
    cy_adv(lx); cy_adv(lx);
    char *label = NULL, *prop = NULL;
    if (parse_index_target(lx, &label, &prop) != 0) {
        snprintf(lx->err, CY_ERR, "DROP INDEX: expected :Label(property)"); return -1;
    }
    for (size_t i = 0; i < eng->nidx; i++)
        if (strcmp(eng->idx_label[i], label) == 0 && strcmp(eng->idx_prop[i], prop) == 0) {
            gv_free(eng->idx_label[i]); gv_free(eng->idx_prop[i]);
            memmove(&eng->idx_label[i], &eng->idx_label[i + 1], (eng->nidx - i - 1) * sizeof(char *));
            memmove(&eng->idx_prop[i], &eng->idx_prop[i + 1], (eng->nidx - i - 1) * sizeof(char *));
            eng->nidx--; break;
        }
    int still_used = 0;
    for (size_t i = 0; i < eng->nidx; i++) if (strcmp(eng->idx_prop[i], prop) == 0) still_used = 1;
    if (!still_used) kg_drop_prop_index_locked(eng->kg, prop);
    gv_free(label); gv_free(prop);
    memset(res, 0, sizeof(*res));
    return 0;
}

static int run_segment(GV_CypherEngine *eng, Lex *lx, GV_CypherResult *res) {
    Tok *first = cy_pk(lx);
    if (cy_kw(first, "call") && lx->pos + 1 < lx->n && lx->v[lx->pos + 1].t == T_LC) {
        /* CALL { <subquery> }: run the braced read-query and surface its rows as
         * this statement's result (uncorrelated form only - the subquery does not
         * see outer variables, and a trailing outer RETURN is not supported). */
        cy_adv(lx);
        cy_adv(lx);
        int rc = run(eng, lx, res);
        if (rc != 0) return rc;
        if (cy_pk(lx)->t != T_RC) { snprintf(lx->err, CY_ERR, "expected '}' to close CALL subquery"); cypher_free_result(res); return -1; }
        cy_adv(lx);
        return 0;
    }
    if (cy_kw(first, "call")) return run_call(eng, lx, res);
    /* Index DDL: CREATE INDEX .. / DROP INDEX .. (distinguished from node CREATE
     * by the INDEX keyword in the second position). */
    if (cy_kw(first, "create") && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "index"))
        return run_create_index(eng, lx, res);
    if (cy_kw(first, "drop") && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "index"))
        return run_drop_index(eng, lx, res);
    if (cy_kw(first, "show") && lx->pos + 1 < lx->n && cy_kw(&lx->v[lx->pos + 1], "indexes"))
        return indexes_result(eng, res);
    if (cy_kw(first, "match") || cy_kw(first, "optional") || cy_kw(first, "create") || cy_kw(first, "merge") || cy_kw(first, "unwind") || cy_kw(first, "foreach"))
        return run(eng, lx, res);
    snprintf(lx->err, CY_ERR, "expected MATCH, OPTIONAL, CREATE, MERGE, UNWIND, CALL, CREATE/DROP INDEX or SHOW INDEXES");
    return -1;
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

int cypher_execute(GV_CypherEngine *eng, const char *query, GV_CypherResult *result) {
    if (!eng || !query || !result) return -1;
    eng->err[0] = 0;

    /* EXPLAIN prefix: describe the plan without executing. */
    if (strncasecmp(query, "EXPLAIN", 7) == 0 &&
        (query[7] == ' ' || query[7] == '\n' || query[7] == '\r' || query[7] == '\t')) {
        return cypher_explain(eng, query, result);
    }

    Lex lx; memset(&lx, 0, sizeof(lx));
    if (cy_tokenize(&lx, query)) { snprintf(eng->err, CY_ERR, "%s", lx.err); cy_lex_free(&lx); return -1; }
    GV_CypherEngine *prev = g_eng; g_eng = eng;  /* for parameters + EXISTS */
    CyNames names; memset(&names, 0, sizeof(names));
    CyNames *prev_names = g_names; g_names = &names;
    int writes = cy_query_writes(&lx);
    if (writes) kg_lock_write(eng->kg); else kg_lock_read(eng->kg);
    int rc = run_segment(eng, &lx, result);
    /* UNION [ALL]: fold each following segment into the first result. */
    while (rc == 0 && cy_kw(cy_pk(&lx), "union")) {
        cy_adv(&lx);
        int all = 0;
        if (cy_kw(cy_pk(&lx), "all")) { cy_adv(&lx); all = 1; }
        GV_CypherResult r2; memset(&r2, 0, sizeof(r2));
        if (run_segment(eng, &lx, &r2) != 0) { cypher_free_result(&r2); rc = -1; break; }
        if (result_union_merge(result, &r2, all) != 0) {
            snprintf(eng->err, CY_ERR, "UNION column count mismatch");
            cypher_free_result(&r2); cypher_free_result(result); rc = -1; break;
        }
        cypher_free_result(&r2);
    }
    if (writes) kg_unlock_write(eng->kg); else kg_unlock_read(eng->kg);
    g_names = prev_names;
    cy_names_free(&names);
    g_eng = prev;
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
