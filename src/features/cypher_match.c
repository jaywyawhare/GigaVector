/**
 * @file cypher_match.c
 * @brief Cypher pattern matching: every match is handed to a callback as one reused row, so nothing is stored per match.
 */
#include "features/cypher_internal.h"
#include "features/knowledge_graph_internal.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/numfmt.h"
#include "core/utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CY_MAXCOND 32
#define CY_LATER 255
#define CY_TRAIL_EXTRA 8
#define CY_TRAIL_STEPS 20000000u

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
    const char *seed_key[CY_MAXNODE][CY_MAXCOND], *seed_val[CY_MAXNODE][CY_MAXCOND];
    unsigned char nseed[CY_MAXNODE], predseed[CY_MAXNODE];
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
    size_t ncond, trail_steps;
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
    char buf[48];
    if (!(d > -1e15 && d < 1e15) || !kg_prop_index_plain_locked(m->kg, prop)) return NULL;
    if (d == (double)(long long)d) snprintf(buf, sizeof(buf), "%lld", (long long)d);
    else gv_fmt_double_short(buf, sizeof(buf), d);
    return cy_intern(buf);
}

/** @brief Text of @p prop on entity @p id, including the name; NULL when missing. */
static const char *entity_text(const GV_KnowledgeGraph *kg, uint64_t id, const char *prop) {
    if (strcmp(prop, KG_NAME_KEY) == 0) {
        const GV_KGEntity *e = kg_get_entity_locked(kg, id);
        return e ? e->name : NULL;
    }
    return kg_get_entity_prop_locked(kg, id, prop);
}

/** @brief Keep a smaller candidate list on pattern node @p i of @p l. */
static void seed_keep(Level *l, size_t i, const Ids *ids) {
    Ids *s = &l->seed[i];
    if (!ids->known || (s->known && s->n <= ids->n)) return;
    uint64_t *v = (uint64_t *)gv_realloc(s->v, (ids->n + 1) * sizeof(uint64_t));
    if (!v) return;
    if (ids->n) memcpy(v, ids->v, ids->n * sizeof(uint64_t));
    *s = (Ids){v, ids->n, 1};
}

typedef struct {
    Ids *out;
    const char *want;
    Cmp op;
    size_t cap, scanned;
} PredHit;

/** @brief 2 when a capped probe's scanned prefix already looks too broad to seed. */
static int pred_scan_broad(PredHit *h) {
    h->scanned++;
    if (!h->cap || h->scanned < 64 || h->out->n * 5 < h->scanned * 3) return 0;
    h->out->n = h->cap;
    return 2;
}

/** @brief Keep @p id when its stored text @p value matches the predicate in @p ctx. */
static int pred_hit(void *ctx, GV_PropValue value, uint64_t id) {
    PredHit *h = (PredHit *)ctx;
    const char *have = value.type == GV_PROP_STRING ? value.as.s : NULL;
    int keep = 0;
    if (!have) return pred_scan_broad(h);
    if (h->op == C_EQ) {
        CyVal a = {.t = CT_STR, .s = have}, b = {.t = CT_STR, .s = h->want};
        keep = cy_val_cmp(&a, &b) == 0;
    } else {
        size_t n = strlen(have), m = strlen(h->want);
        keep = n >= m && memcmp(have, h->want, m) == 0;
    }
    if (!keep) return pred_scan_broad(h);
    if (h->cap) {
        if (h->out->n >= h->cap) return 2;
        h->out->v[h->out->n++] = id;
        if (h->out->n >= h->cap) return 2;
        return pred_scan_broad(h);
    }
    h->scanned++;
    uint64_t *v = (uint64_t *)gv_realloc(h->out->v, (h->out->n + 2) * sizeof(uint64_t));
    if (!v) return 1;
    h->out->v = v;
    h->out->v[h->out->n++] = id;
    return 0;
}

/** @brief Collect entities whose indexed @p prop matches @p op @p want, limited to @p label; 0 when no index covers @p prop. */
static int index_pred(const Run *m, const char *prop, Cmp op, const char *want, const char *label, size_t cap, Ids *out) {
    out->n = 0;
    out->known = 0;
    if (!want) return 0;
    if (cap) {
        gv_free(out->v);
        out->v = (uint64_t *)gv_alloc((cap + 1) * sizeof(uint64_t));
        if (!out->v) return 0;
    }
    if (strcmp(prop, KG_NAME_KEY) == 0) {
        if (op == C_EQ) return 0;
        PredHit hit = {out, want, op, cap, 0};
        size_t nlabel = 0;
        const uint64_t *lids = label ? gdb_label_ids(m->kg->g, label, &nlabel) : NULL;
        if (label) {
            for (size_t i = 0; i < nlabel; i++) {
                const char *name = entity_text(m->kg, lids[i], KG_NAME_KEY);
                GV_PropValue v = {.type = GV_PROP_STRING, .as.s = (char *)(name ? name : "")};
                int rc = name ? pred_hit(&hit, v, lids[i]) : pred_scan_broad(&hit);
                if (rc == 1) return 0;
                if (rc == 2) { out->known = 1; return 1; }
            }
        } else {
            for (size_t b = 0; b < m->kg->name_bucket_count; b++) {
                for (KG_IndexEntry *e = m->kg->name_index[b]; e; e = e->next) {
                    for (size_t i = 0; i < e->list.count; i++) {
                        uint64_t id = e->list.ids[i];
                        const char *name = entity_text(m->kg, id, KG_NAME_KEY);
                        GV_PropValue v = {.type = GV_PROP_STRING, .as.s = (char *)(name ? name : "")};
                        int rc = name ? pred_hit(&hit, v, id) : pred_scan_broad(&hit);
                        if (rc == 1) return 0;
                        if (rc == 2) { out->known = 1; return 1; }
                    }
                }
            }
        }
        out->known = 1;
        return 1;
    }
    if (kg_prop_index_count_locked(m->kg, prop, want) < 0 && op == C_EQ) return 0;
    if (kg_prop_index_count_locked(m->kg, prop, "") < 0) return 0;
    PredHit hit = {out, want, op, cap, 0};
    if (label) {
        size_t nlabel = 0;
        const uint64_t *lids = gdb_label_ids(m->kg->g, label, &nlabel);
        for (size_t i = 0; i < nlabel; i++) {
            const char *have = entity_text(m->kg, lids[i], prop);
            GV_PropValue v = {.type = GV_PROP_STRING, .as.s = (char *)(have ? have : "")};
            int rc = have ? pred_hit(&hit, v, lids[i]) : pred_scan_broad(&hit);
            if (rc == 1) return 0;
            if (rc == 2) { out->known = 1; return 1; }
        }
    } else {
        int rc = graph_prop_index_visit_nodes(m->kg->prop_index, prop, pred_hit, &hit);
        if (rc == 1) return 0;
    }
    out->known = 1;
    return 1;
}

/** @brief Note `var.prop = constant` conditions as index probes. */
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
            int numeric = cy_is_num(text, &d);
            const char *probe = numeric ? number_text(m, p->prop, d) : text;
            if (strcmp(p->prop, KG_NAME_KEY) != 0 && kg_prop_index_count_locked(m->kg, p->prop, text) < 0) continue;
            for (size_t k = 0; k < m->req->npat; k++) {
                Level *l = &m->lv[k];
                for (size_t i = 0; i < l->p->nn; i++) {
                    if (!l->nvar[i] || strcmp(l->nvar[i], p->var) != 0) continue;
                    if (probe && l->nseed[i] < CY_MAXCOND) {
                        l->seed_key[i][l->nseed[i]] = p->prop;
                        l->seed_val[i][l->nseed[i]++] = probe;
                    } else if (numeric) {
                        Ids ids = {0};
                        if (index_pred(m, p->prop, C_EQ, text, NULL, 0, &ids)) seed_keep(l, i, &ids);
                        gv_free(ids.v);
                    }
                }
            }
        }
    }
}

/** @brief Candidates for `key = value`, or SIZE_MAX when no index covers @p key. */
static size_t probe_count(const GV_KnowledgeGraph *kg, const char *key, const char *value, Source *src) {
    if (strcmp(key, KG_NAME_KEY) == 0) { *src = CS_NAME; return kg_name_count_locked(kg, value); }
    long c = kg_prop_index_count_locked(kg, key, value);
    *src = CS_PROP;
    return c < 0 ? SIZE_MAX : (size_t)c;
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
        if (num) {
            const char *probe = number_text(m, prop, d);
            if (probe) text = probe;
            else {
                Ids ids = {0};
                int ok = index_pred(m, prop, C_EQ, text, NULL, 0, &ids);
                if (!ok) { gv_free(ids.v); return 0; }
                n = ids.n;
                uint64_t *v = (uint64_t *)gv_realloc(out->v, (out->n + n + 1) * sizeof(uint64_t));
                if (!v) { gv_free(ids.v); return 0; }
                out->v = v;
                if (n) memcpy(out->v + out->n, ids.v, n * sizeof(uint64_t));
                out->n += n;
                gv_free(ids.v);
                return 1;
            }
        }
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
            for (size_t i = 0; i < l->p->nn; i++)
                if (l->nvar[i] && strcmp(l->nvar[i], var) == 0) seed_keep(l, i, &ids);
        }
        gv_free(ids.v);
    }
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
    for (size_t j = 0; j < n->props.np + l->nseed[i]; j++) {
        const char *k = j < n->props.np ? n->props.pk[j] : l->seed_key[i][j - n->props.np];
        const char *v = j < n->props.np ? n->props.pv[j] : l->seed_val[i][j - n->props.np];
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
    for (size_t c = 0; c < m->ncond; c++) {
        const Expr *e = m->cond[c];
        if (e->k != EX_CMP || e->op != C_EQ) continue;
        for (int side = 0; side < 2; side++) {
            const Opd *p = side ? &e->b : &e->a, *o = side ? &e->a : &e->b;
            if (p->k != OPD_PROP || !p->prop || !l->nvar[i] || strcmp(p->var, l->nvar[i]) != 0) continue;
            if (o->k != OPD_PROP || !o->prop || cy_opd_bound(o, in) != 1) continue;
            const Bind *b = cy_row_find(in, o->var);
            if (!b || b->is_rel || b->is_val) continue;
            const char *text = entity_text(m->kg, b->id, o->prop);
            double d;
            if (!text || !text[0]) return 0;
            if (cy_is_num(text, &d) && !(text = number_text(m, p->prop, d))) continue;
            if (strcmp(p->prop, KG_NAME_KEY) != 0 && kg_prop_index_count_locked(m->kg, p->prop, text) < 0) continue;
            Source s;
            size_t nprobe = probe_count(m->kg, p->prop, text, &s);
            if (nprobe > best || nprobe == SIZE_MAX) continue;
            best = nprobe;
            *src = s;
            *key = p->prop;
            *val = text;
        }
    }
    return best;
}

/** @brief Entity id at sample slot @p at; @p lids is NULL when every entity is in scope. */
static uint64_t pred_slot_id(const Run *m, const uint64_t *lids, size_t at) {
    uint64_t id, last, step;
    if (lids) return lids[at];
    last = m->kg->g->next_node_id;
    id = (uint64_t)at + 1;
    if (id < last && kg_get_entity_locked(m->kg, id)) return id;
    for (step = 1; step < last; step++) {
        uint64_t cand = id + step;
        if (cand >= last) cand -= last - 1;
        if (cand && cand < last && kg_get_entity_locked(m->kg, cand)) return cand;
    }
    return 0;
}

/** @brief Count prefix hits in @p sample slots starting at stride offset @p off. */
static size_t pred_sample_hits(const Run *m, const char *prop, const char *want, const uint64_t *lids,
                               size_t n, size_t sample, size_t off, size_t *lead, char *stem, size_t *stemlen,
                               size_t stemcap) {
    size_t hits = 0, heads = 0, mlen = strlen(want);
    for (size_t s = 0; s < sample; s++) {
        size_t at = (s * n / sample + off) % n;
        const char *have = entity_text(m->kg, pred_slot_id(m, lids, at), prop);
        size_t len = have ? strlen(have) : 0;
        if (lead && have && mlen && have[0] == want[0]) heads++;
        if (stem && stemlen && have) {
            size_t i = 0;
            if (!*stemlen) {
                while (have[i] && i < stemcap) {
                    stem[i] = have[i];
                    i++;
                }
                *stemlen = i;
            } else {
                while (i < *stemlen && have[i] && stem[i] == have[i]) i++;
                *stemlen = i;
            }
        }
        if (have && len >= mlen && memcmp(have, want, mlen) == 0 && ++hits * 4 >= sample) {
            if (lead) *lead = heads;
            return hits;
        }
    }
    if (lead) *lead = heads;
    return hits;
}

/** @brief 1 when samples look too broad to seed @p want, -1 when a sample is inconclusive. */
static int pred_broad(const Run *m, const char *prop, const char *want, const char *label, size_t scope) {
    size_t n = 0, sample = 32, hits, first, off, first_lead = 0, lead = 0, mlen, stemlen = 0, stemcap, cmp;
    const uint64_t *lids = NULL;
    char stem[64];
    int stem_on;
    if (!want || scope < sample) return 0;
    if (label) {
        lids = gdb_label_ids(m->kg->g, label, &n);
        if (!n) return 1;
    } else {
        n = kg_entity_count_locked(m->kg);
        if (!n) return 1;
    }
    mlen = strlen(want);
    stem_on = mlen > 2;
    stemcap = mlen < sizeof stem ? mlen : sizeof stem;
    first = pred_sample_hits(m, prop, want, lids, n, sample, 0, stem_on ? &first_lead : NULL,
                             stem_on ? stem : NULL, stem_on ? &stemlen : NULL, stemcap);
    if (first * 4 >= sample) return 1;
    if (mlen <= 1) return 1;
    if (!first && mlen == 2) return 1;
    if (mlen > 2 && !first && stemlen >= 2) {
        cmp = stemlen < mlen ? stemlen : mlen;
        if (cmp && memcmp(stem, want, cmp) != 0) return 1;
    }
    off = n / (sample * 2);
    if (!off) off = n > 1 ? 1 : 0;
    if (!off) return first ? -1 : 0;
    hits = pred_sample_hits(m, prop, want, lids, n, sample, off, stem_on ? &lead : NULL,
                            stem_on ? stem : NULL, stem_on ? &stemlen : NULL, stemcap);
    if (hits * 4 >= sample) return 1;
    if (mlen > 2 && !first && !hits && !first_lead && !lead) return 1;
    if (mlen > 2 && !first && !hits && stemlen >= 2) {
        cmp = stemlen < mlen ? stemlen : mlen;
        if (cmp && memcmp(stem, want, cmp) != 0) return 1;
    }
    return -1;
}

/** @brief Seed a selective `prop STARTS WITH prefix` from the name or property index. */
static void find_seed_pred(Run *m) {
    for (size_t c = 0; c < m->ncond; c++) {
        const Expr *e = m->cond[c];
        if (e->k != EX_CMP || e->op != C_STARTS || e->a.k != OPD_PROP || !e->a.prop) continue;
        const Opd *p = &e->a, *v = &e->b;
        if (v->k != OPD_LIT && v->k != OPD_PARAM) continue;
        const Row none = {0};
        CyVal val = cy_eval_val(v, &none);
        char *text = val.t == CT_NULL ? NULL : cy_val_render(&val);
        cy_val_free(&val);
        if (!text) continue;
        for (size_t k = 0; k < m->req->npat; k++) {
            Level *l = &m->lv[k];
            for (size_t i = 0; i < l->p->nn; i++) {
                const char *label;
                Ids ids = {0};
                size_t scope, was, cap = 0;
                int had, broad;
                if (!l->nvar[i] || strcmp(l->nvar[i], p->var) != 0) continue;
                label = l->p->node[i].label;
                scope = label ? kg_type_count_locked(m->kg, label) : kg_entity_count_locked(m->kg);
                broad = pred_broad(m, p->prop, text, label, scope);
                if (broad > 0) continue;
                if (broad < 0) cap = (scope + 3) / 4;
                if (!index_pred(m, p->prop, C_STARTS, text, label, cap, &ids) || cy_failed() ||
                    (cap && ids.n >= cap) || ids.n * 4 >= scope) {
                    gv_free(ids.v);
                    continue;
                }
                if (ids.n > 1) {
                    size_t n = 1;
                    qsort(ids.v, ids.n, sizeof(*ids.v), gdb_u64_cmp);
                    for (size_t j = 1; j < ids.n; j++) if (ids.v[j] != ids.v[n - 1]) ids.v[n++] = ids.v[j];
                    ids.n = n;
                }
                had = l->seed[i].known;
                was = l->seed[i].n;
                seed_keep(l, i, &ids);
                if (l->seed[i].known && l->seed[i].n == ids.n && (!had || ids.n < was)) l->predseed[i] = 1;
                gv_free(ids.v);
            }
        }
        gv_free(text);
    }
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
    const GV_KGEntity *e = kg_get_entity_locked(kg, id);
    if (!e) return 0;
    for (size_t i = 0; i < n->nlabels; i++)
        if (!e->type || strcmp(e->type, n->labels[i]) != 0) return 0;
    for (size_t i = 0; i < n->props.np; i++) {
        const char *key = n->props.pk[i];
        const char *have = strcmp(key, KG_NAME_KEY) == 0 ? e->name : kg_get_entity_prop_locked(kg, id, key);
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
        reach_run(m, k, r, dir, l->nid[from], goal ? &goal->id : NULL, &l->hops[ri], e);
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
    expand(m, r, dir, l->nid[from], h);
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
    size_t got = 1;
    if (src == CS_BOUND) {
        const Bind *b = cy_row_find(in, l->nvar[start]);
        if (b->is_rel || b->is_val) return;
        one = b->id;
    } else if (src == CS_IDS) {
        ids = l->seed[start].v;
        got = best;
    } else {
        ids = (uint64_t *)gv_alloc(best * sizeof(uint64_t));
        if (!ids) { m->q->oom = 1; return; }
        if (src == CS_NAME) got = kg_find_entities_by_name_locked(m->kg, val, ids, best);
        else if (src == CS_PROP) got = kg_find_entities_by_prop_locked(m->kg, key, val, ids, best);
        else if (src == CS_TYPE) got = kg_find_entities_by_type_locked(m->kg, n->label, ids, best);
        else got = kg_all_entity_ids_locked(m->kg, ids, best);
    }
    int check = src == CS_ALL ? 0 : src != CS_TYPE || n->props.np > 0 || n->nlabels > 1;
    if (n->props.np > 0) check = 1;
    if (src == CS_IDS && l->predseed[start] && n->props.np == 0 && n->nlabels <= 1) check = 0;
    size_t mark = l->row.n;
    int last = p->nn == 1 && l->pathvar;
    for (size_t c = 0; c < got && !m->stop && !m->q->oom; c++) {
        /* cppcheck-suppress objectIndex */
        if (bind_node(m, l, start, ids[c], check) && (last || conds_hold(m, k, 1, &l->row))) match_step(m, k, 1);
        l->row.n = mark;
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
    find_seed_pred(&m);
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
