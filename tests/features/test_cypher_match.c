/**
 * @file test_cypher_match.c
 * @brief Cypher matching, grouping and ordering against nested loops over a plain edge list, and clause semantics.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/numfmt.h"
#include "features/cypher.h"
#include "features/graph_db.h"
#include "features/knowledge_graph.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                               \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);     \
            return -1;                                                  \
        }                                                               \
    } while (0)

#define MAXN 24
#define MAXE 64
#define MAXROWS 200000

static const char *const TYPES[] = {"X", "Y"};
static const char *const LABELS[] = {"P", "Q"};

/** Expected graph: nodes are named n0, n1, ... */
typedef struct {
    int n, m;
    int label[MAXN], age[MAXN];
    int src[MAXE], dst[MAXE], type[MAXE], w[MAXE];
} Ref;

static uint64_t g_rng = 11;

static int rnd(int n) {
    return (int)((gv_test_xorshift64(&g_rng) >> 16) % (uint64_t)n);
}

static char *g_want[MAXROWS];
static size_t g_nwant;

static void want_clear(void) {
    while (g_nwant) free(g_want[--g_nwant]);
}

static void want(const char *row) {
    char *d = malloc(strlen(row) + 1);
    if (d && g_nwant < MAXROWS) { strcpy(d, row); g_want[g_nwant++] = d; }
}

static int by_text(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/** @brief Run @p q and compare its rows, cells joined by a space, with the expected ones; in order when @p ordered. */
static int check(GV_CypherEngine *cy, const char *q, int ordered) {
    GV_CypherResult r;
    if (cypher_execute(cy, q, &r) != 0) {
        fprintf(stderr, "error: %s: %s\n", q, cypher_last_error(cy));
        want_clear();
        return -1;
    }
    char **got = calloc(r.row_count + 1, sizeof(char *));
    for (size_t i = 0; got && i < r.row_count; i++) {
        got[i] = calloc(1, 4096);
        for (size_t c = 0; got[i] && c < r.column_count; c++) {
            if (c) strcat(got[i], " ");
            strncat(got[i], r.column_values[i * r.column_count + c], 1000);
        }
    }
    if (!ordered) {
        qsort(got, r.row_count, sizeof(char *), by_text);
        qsort(g_want, g_nwant, sizeof(char *), by_text);
    }
    int ok = r.row_count == g_nwant;
    size_t bad = 0;
    while (bad < r.row_count && bad < g_nwant && strcmp(got[bad], g_want[bad]) == 0) bad++;
    ok = ok && bad == g_nwant;
    if (!ok)
        fprintf(stderr, "%s\n  got %zu rows, want %zu; row %zu is '%s', want '%s'\n", q, r.row_count, g_nwant, bad,
                bad < r.row_count ? got[bad] : "(none)", bad < g_nwant ? g_want[bad] : "(none)");
    for (size_t i = 0; i < r.row_count; i++) free(got[i]);
    free(got);
    cypher_free_result(&r);
    want_clear();
    return ok ? 0 : -1;
}

/** @brief Run @p q, which must give the rows listed in @p rows, separated by '|'. */
static int gives(GV_CypherEngine *cy, const char *q, const char *rows) {
    while (rows) {
        const char *end = strchr(rows, '|');
        char one[256];
        snprintf(one, sizeof(one), "%.*s", end ? (int)(end - rows) : (int)strlen(rows), rows);
        want(one);
        rows = end ? end + 1 : NULL;
    }
    return check(cy, q, 1);
}

static int none(GV_CypherEngine *cy, const char *q) { return check(cy, q, 0); }

static int fails(GV_CypherEngine *cy, const char *q) {
    GV_CypherResult r;
    if (cypher_execute(cy, q, &r) == 0) {
        fprintf(stderr, "accepted: %s\n", q);
        cypher_free_result(&r);
        return -1;
    }
    return cypher_last_error(cy)[0] ? 0 : -1;
}

static GV_KnowledgeGraph *build(Ref *r, int n, int m) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    char text[32];
    r->n = n;
    r->m = m;
    for (int i = 0; i < n; i++) {
        r->label[i] = rnd(2);
        r->age[i] = rnd(12);
        snprintf(text, sizeof(text), "n%d", i);
        uint64_t id = kg_add_entity(kg, text, LABELS[r->label[i]], NULL, 0);
        snprintf(text, sizeof(text), "%d", r->age[i]);
        if (id != (uint64_t)i + 1 || kg_set_entity_prop(kg, id, "age", text) != 0) return NULL;
        snprintf(text, sizeof(text), "g%d", r->age[i] % 3);
        if (kg_set_entity_prop(kg, id, "grp", text) != 0) return NULL;
    }
    for (int i = 0; i < m; i++) {
        r->src[i] = rnd(n);
        r->dst[i] = rnd(n);
        r->type[i] = rnd(2);
        r->w[i] = rnd(4);
        uint64_t id = kg_add_relation(kg, (uint64_t)r->src[i] + 1, TYPES[r->type[i]], (uint64_t)r->dst[i] + 1, 1.0f);
        snprintf(text, sizeof(text), "%d", r->w[i]);
        if (!id || kg_set_relation_prop(kg, id, "w", text) != 0) return NULL;
        snprintf(text, sizeof(text), "%d", i + 1);
        if (kg_set_relation_prop(kg, id, "at", text) != 0) return NULL;
    }
    return kg;
}

/** @brief The node reached over edge @p e from @p a in direction @p dir (1, -1 or 0 for both), at orientation @p o; or -1. */
static int step(const Ref *r, int e, int a, int dir, int o) {
    if (o == 1 && dir == 0 && r->src[e] == r->dst[e]) return -1;
    if (o == 0 && dir >= 0 && r->src[e] == a) return r->dst[e];
    if (o == 1 && dir <= 0 && r->dst[e] == a) return r->src[e];
    return -1;
}

/** @brief Mark in @p end the ends of all trails of @p lo to @p hi edges that go on from @p a. */
static void trails(const Ref *r, int a, int dir, int type, int lo, int hi, int len, uint64_t used, char *end) {
    if (len >= lo) end[a] = 1;
    if (len == hi) return;
    for (int e = 0; e < r->m; e++) {
        if ((used >> e & 1) || (type >= 0 && r->type[e] != type)) continue;
        for (int o = 0; o < 2; o++) {
            int b = step(r, e, a, dir, o);
            if (b >= 0) trails(r, b, dir, type, lo, hi, len + 1, used | 1ull << e, end);
        }
    }
}

static const char *const LEFT[] = {"<-", "-", "-"}, *const RIGHT[] = {"-", "-", "->"};

static int check_chains(GV_CypherEngine *cy, const Ref *r) {
    char q[512], row[256];
    for (int round = 0; round < 40; round++) {
        int d1 = rnd(3) - 1, d2 = rnd(3) - 1, t1 = rnd(3) - 1, t2 = rnd(3) - 1, la = rnd(3) - 1, lc = rnd(3) - 1;
        int lo = rnd(12), w = rnd(4), shape = rnd(5), cyc = rnd(5) == 0;
        const char *where = shape == 0 ? "" : shape == 1 ? " WHERE a.age > %d AND c.age <= a.age" : shape == 2 ? " WHERE s.w = %d"
                          : shape == 3 ? " WHERE c.name = 'n%d' AND a.age >= 0" : " WHERE NOT b.age < %d OR a.grp = 'g1'";
        char cond[128];
        int arg = shape == 2 ? w : lo;
        snprintf(cond, sizeof(cond), where, arg);
        snprintf(q, sizeof(q), "MATCH (a%s%s)%s[r%s%s]%s(b)%s[s%s%s]%s(%s%s%s)%s RETURN a.name, b.name, %s.name, r.w, s.w",
                 la < 0 ? "" : ":", la < 0 ? "" : LABELS[la], LEFT[d1 + 1], t1 < 0 ? "" : ":", t1 < 0 ? "" : TYPES[t1], RIGHT[d1 + 1],
                 LEFT[d2 + 1], t2 < 0 ? "" : ":", t2 < 0 ? "" : TYPES[t2], RIGHT[d2 + 1], cyc ? "a" : "c", lc < 0 || cyc ? "" : ":",
                 lc < 0 || cyc ? "" : LABELS[lc], cond, cyc ? "a" : "c");
        if (cyc && (shape == 1 || shape == 3)) continue;
        for (int a = 0; a < r->n; a++)
            for (int e = 0; e < r->m; e++)
                for (int o = 0; o < 2; o++) {
                    int b = step(r, e, a, d1, o);
                    if (b < 0 || (la >= 0 && r->label[a] != la) || (t1 >= 0 && r->type[e] != t1)) continue;
                    for (int f = 0; f < r->m; f++)
                        for (int p = 0; p < 2; p++) {
                            int c = f == e ? -1 : step(r, f, b, d2, p);
                            if (c < 0 || (t2 >= 0 && r->type[f] != t2) || (cyc ? c != a : lc >= 0 && r->label[c] != lc)) continue;
                            if (shape == 1 && !(r->age[a] > lo && r->age[c] <= r->age[a])) continue;
                            if (shape == 2 && r->w[f] != w) continue;
                            if (shape == 3 && c != lo) continue;
                            if (shape == 4 && !(r->age[b] >= lo || r->age[a] % 3 == 1)) continue;
                            snprintf(row, sizeof(row), "n%d n%d n%d %d %d", a, b, c, r->w[e], r->w[f]);
                            want(row);
                        }
                }
        size_t n = g_nwant;
        ASSERT(check(cy, q, 0) == 0, "two hops");
        char *ret = strstr(q, " RETURN");
        strcpy(ret, " RETURN count(*)");
        snprintf(row, sizeof(row), "%zu", n);
        want(row);
        ASSERT(check(cy, q, 0) == 0, "count of two hops");
    }
    return 0;
}

static int check_joins(GV_CypherEngine *cy, const Ref *r) {
    char row[256];
    for (int e = 0; e < r->m; e++)
        for (int f = 0; f < r->m; f++)
            if (e != f && r->dst[e] == r->dst[f] && r->type[e] == 0) {
                snprintf(row, sizeof(row), "n%d n%d n%d", r->src[e], r->dst[e], r->src[f]);
                want(row);
            }
    ASSERT(check(cy, "MATCH (a)-[:X]->(b), (c)-->(b) RETURN a.name, b.name, c.name", 0) == 0, "patterns joined on a node");
    for (int a = 0; a < r->n; a++)
        for (int b = 0; b < r->n; b++)
            if (r->age[a] == r->age[b] && a != b) { snprintf(row, sizeof(row), "n%d n%d", a, b); want(row); }
    ASSERT(check(cy, "MATCH (a), (b) WHERE a.age = b.age AND a.name <> b.name RETURN a.name, b.name", 0) == 0, "pairs");
    for (int a = 0; a < r->n; a++) {
        int out = 0, any = 0;
        for (int e = 0; e < r->m; e++) {
            any |= r->src[e] == a && r->type[e] == 1;
            if (r->src[e] != a || r->age[r->dst[e]] <= 5) continue;
            snprintf(row, sizeof(row), "n%d n%d", a, r->dst[e]);
            want(row);
            out++;
        }
        (void)any;
        if (!out) { snprintf(row, sizeof(row), "n%d ", a); want(row); }
    }
    ASSERT(check(cy, "MATCH (a) OPTIONAL MATCH (a)-->(b) WHERE b.age > 5 RETURN a.name, b.name", 0) == 0, "optional match");
    for (int a = 0; a < r->n; a++) {
        int any = 0;
        for (int e = 0; e < r->m; e++) any |= r->src[e] == a && r->type[e] == 1;
        if (!any) { snprintf(row, sizeof(row), "n%d", a); want(row); }
    }
    ASSERT(check(cy, "MATCH (a) WHERE NOT (a)-[:Y]->() RETURN a.name", 0) == 0, "pattern predicate");
    return 0;
}

static int check_varlen(GV_CypherEngine *cy, const Ref *r) {
    char q[512], row[64];
    static const int ranges[][2] = {{1, 1}, {1, 2}, {1, 3}, {0, 2}, {2, 2}, {2, 3}, {3, 3}, {0, 0}, {3, 4}};
    for (size_t i = 0; i < sizeof(ranges) / sizeof(ranges[0]); i++)
        for (int dir = -1; dir < 2; dir++) {
            int type = rnd(3) - 1, lo = ranges[i][0], hi = ranges[i][1];
            for (int a = 0; a < r->n; a++) {
                char end[MAXN] = {0};
                trails(r, a, dir, type, lo, hi, 0, 0, end);
                for (int b = 0; b < r->n; b++) if (end[b]) { snprintf(row, sizeof(row), "n%d n%d", a, b); want(row); }
            }
            snprintf(q, sizeof(q), "MATCH (a)%s[%s%s*%d..%d]%s(b) RETURN a.name, b.name", LEFT[dir + 1], type < 0 ? "" : ":",
                     type < 0 ? "" : TYPES[type], lo, hi, RIGHT[dir + 1]);
            ASSERT(check(cy, q, 0) == 0, "ends of variable-length paths");
        }
    for (int a = 0; a < r->n; a++) {
        int dist[MAXN];
        for (int b = 0; b < r->n; b++) dist[b] = b == a ? 0 : -1;
        for (int d = 0; d < r->n; d++)
            for (int e = 0; e < r->m; e++)
                if (dist[r->src[e]] == d && dist[r->dst[e]] < 0) dist[r->dst[e]] = d + 1;
        for (int b = 0; b < r->n; b++)
            if (dist[b] > 0) { snprintf(row, sizeof(row), "n%d n%d %d %d", a, b, dist[b], dist[b]); want(row); }
    }
    ASSERT(check(cy, "MATCH (a), (b) WHERE a.name <> b.name MATCH p = shortestPath((a)-[*]->(b)) "
                     "RETURN a.name, b.name, length(p), size(relationships(p))", 0) == 0, "shortest paths");
    return 0;
}

/** @brief A relationship before or after a variable-length hop: a row stands when some trail leaves the relationship alone. */
static int check_trails(GV_CypherEngine *cy, const Ref *r) {
    static const int ranges[][2] = {{1, 1}, {1, 2}, {1, 3}, {0, 2}, {2, 2}, {2, 3}, {1, 40}};
    static const char *const forms[] = {"MATCH (a)%s[%s%s*%d..%d]%s(b)%s[s]%s(c)%s", "MATCH (a)%s[%s%s*%d..%d]%s(b), (b)%s[s]%s(c)%s",
                                        "MATCH (a)%s[%s%s*%d..%d]%s(b)%s[s]%s(c)%s"};
    char q[512], row[96];
    for (size_t i = 0; i < sizeof(ranges) / sizeof(ranges[0]); i++)
        for (int round = 0; round < 6; round++) {
            int dir = round < 3 ? 0 : rnd(3) - 1, d2 = rnd(3) - 1, type = rnd(3) - 1, lo = ranges[i][0], hi = ranges[i][1], form = round % 3;
            if (hi > 3 && (dir == 0 || r->m > 22)) continue;
            for (int s = 0; s < r->m; s++)
                for (int a = 0; a < r->n; a++) {
                    char end[MAXN] = {0};
                    trails(r, a, dir, type, lo, hi, 0, 1ull << s, end);
                    for (int b = 0; b < r->n; b++)
                        for (int o = 0; end[b] && o < 2; o++) {
                            int c = step(r, s, b, d2, o);
                            if (c < 0 || (form == 2 && r->age[c] <= 4)) continue;
                            snprintf(row, sizeof(row), "n%d n%d n%d %d", a, b, c, s + 1);
                            want(row);
                        }
                }
            snprintf(q, sizeof(q), forms[form], LEFT[dir + 1], type < 0 ? "" : ":", type < 0 ? "" : TYPES[type], lo, hi, RIGHT[dir + 1],
                     LEFT[d2 + 1], RIGHT[d2 + 1], form == 2 ? " WHERE c.age > 4" : "");
            size_t n = g_nwant;
            strcat(q, " RETURN a.name, b.name, c.name, s.at");
            ASSERT(check(cy, q, 0) == 0, "a relationship next to a variable-length hop");
            strcpy(strstr(q, " RETURN"), " RETURN count(*)");
            snprintf(row, sizeof(row), "%zu", n);
            want(row);
            ASSERT(check(cy, q, 0) == 0, "its count");
        }
    return 0;
}

static int g_age[MAXN];
static int by_age(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return g_age[x] != g_age[y] ? g_age[y] - g_age[x] : x - y;
}

static int check_groups(GV_CypherEngine *cy, const Ref *r) {
    char q[256], row[256];
    for (int g = 0; g < 3; g++) {
        int n = 0, sum = 0, mn = 99, mx = -1, seen[12] = {0}, distinct = 0;
        for (int i = 0; i < r->n; i++) {
            if (r->age[i] % 3 != g) continue;
            n++;
            sum += r->age[i];
            mn = r->age[i] < mn ? r->age[i] : mn;
            mx = r->age[i] > mx ? r->age[i] : mx;
            distinct += !seen[r->age[i]]++;
        }
        if (!n) continue;
        char avg[32];
        if (sum % n) gv_fmt_double_short(avg, sizeof(avg), (double)sum / n);
        else snprintf(avg, sizeof(avg), "%d", sum / n);
        snprintf(row, sizeof(row), "g%d %d %d %d %d %d %s", g, n, sum, mn, mx, distinct, avg);
        want(row);
    }
    ASSERT(check(cy, "MATCH (a) RETURN a.grp, count(*), sum(a.age), min(a.age), max(a.age), count(DISTINCT a.age), avg(a.age)", 0) == 0,
           "grouped aggregates");
    for (int a = 0; a < r->n; a++) {
        int to[MAXN] = {0}, n = 0, d = 0;
        for (int e = 0; e < r->m; e++) if (r->src[e] == a) { n++; d += !to[r->dst[e]]++; }
        snprintf(row, sizeof(row), "n%d %d %d", a, n, d);
        want(row);
    }
    ASSERT(check(cy, "MATCH (a) OPTIONAL MATCH (a)-->(b) RETURN a, count(b), count(DISTINCT b)", 0) == 0, "counts of nodes skip null");
    int order[MAXN];
    for (int i = 0; i < r->n; i++) { order[i] = i; g_age[i] = r->age[i]; }
    qsort(order, (size_t)r->n, sizeof(int), by_age);
    for (int skip = 0; skip < 4; skip++) {
        for (int i = skip; i < r->n && i < skip + 5; i++) { snprintf(row, sizeof(row), "n%d", order[i]); want(row); }
        snprintf(q, sizeof(q), "MATCH (a) RETURN a.name ORDER BY a.age DESC, id(a) SKIP %d LIMIT 5", skip);
        ASSERT(check(cy, q, 1) == 0, "top k");
        for (int i = skip; i < r->n && i < skip + 5; i++)
            for (int e = 0; e < r->m; e++)
                if (r->src[e] == order[i]) { snprintf(row, sizeof(row), "n%d n%d", order[i], r->dst[e]); want(row); }
        snprintf(q, sizeof(q), "MATCH (a) WITH a ORDER BY a.age DESC, id(a) SKIP %d LIMIT 5 MATCH (a)-->(b) RETURN a.name, b.name", skip);
        ASSERT(check(cy, q, 0) == 0, "matching from the top k");
    }
    return 0;
}

static int test_reference(void) {
    static Ref r;
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_cymatch", ".gvkg") == 0, "temp path");
    static const int shapes[][2] = {{1, 0}, {3, 4}, {8, 12}, {16, 22}, {20, 40}};
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        GV_KnowledgeGraph *kg = build(&r, shapes[i][0], shapes[i][1]);
        ASSERT(kg, "build");
        for (int pass = 0; pass < 3; pass++) {
            GV_CypherEngine *cy = cypher_create(kg);
            GV_CypherResult res;
            if (pass == 1) {
                ASSERT(cypher_execute(cy, "CREATE INDEX ON :P(grp)", &res) == 0, "index");
                cypher_free_result(&res);
            }
            int ok = check_chains(cy, &r) == 0 && check_joins(cy, &r) == 0 && check_varlen(cy, &r) == 0 && check_trails(cy, &r) == 0 && check_groups(cy, &r) == 0;
            cypher_destroy(cy);
            ASSERT(ok, pass == 2 ? "reloaded graph" : pass ? "indexed graph" : "built graph");
            if (pass != 1) continue;
            ASSERT(kg_save(kg, path) == 0, "save");
            kg_destroy(kg);
            kg = kg_load(path);
            ASSERT(kg, "load");
        }
        kg_destroy(kg);
        remove(path);
    }
    return 0;
}

static int test_clauses(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    int bad = 0;
#define GIVES(q, rows) bad += gives(cy, q, rows) != 0
#define NONE(q) bad += none(cy, q) != 0
#define FAILS(q) bad += fails(cy, q) != 0
    GIVES("RETURN 2 > 1 AS a, NOT 2 > 1, (1 + 2) * 2 AS b, 1 = 1 AND 'x' STARTS WITH 'y'", "true false 6 false");
    FAILS("CREATE (z:Never {name:'z'}) RETRUN z");
    FAILS("CREATE (z:Never) WITH count(*) AS c CREATE (y:Never) SET y.v = 1 SET y.w =");
    FAILS("UNWIND [1,2] AS i MERGE (z:Never {v: i}) RETURN z UNION RETURN (");
    FAILS("UNWIND range(1, 100000) AS a UNWIND range(1, 100000) AS b UNWIND range(1, 100000) AS c RETRUN 1");
    FAILS("FOREACH (i IN [1] | CREATE (z:Never)) DELETE");
    GIVES("MATCH (z:Never) RETURN count(*)", "0");
    GIVES("RETURN 1 + 2 AS x, 'a' AS y", "3 a");
    GIVES("WITH 3 AS n RETURN n * 2", "6");
    GIVES("CREATE (a:C {name:'a', v:1}), (b:C {name:'b', v:2}), (a)-[r:R {w:7}]->(b) RETURN a.name, b.name, r.w", "a b 7");
    GIVES("MATCH (c:C) RETURN count(*)", "2");
    GIVES("MATCH (c:C) WHERE c.v = 2 SET c.v = c.v + 1 RETURN c.v", "3");
    GIVES("MATCH (c:None) RETURN count(*), sum(c.v), max(c.v), collect(c.v)", "0 0  []");
    NONE("MATCH (c:None) RETURN c.name, count(*)");
    NONE("MATCH (c:None) CREATE (:Made)");
    NONE("MATCH (c:None) MATCH (d:C) RETURN d.name");
    NONE("MATCH (m:Made) RETURN m");
    GIVES("UNWIND [1,2,2,3] AS x MERGE (m:M {v: x}) RETURN count(DISTINCT m)", "3");
    GIVES("MATCH (m:M) RETURN count(*)", "3");
    GIVES("UNWIND [{k:'p', v:5}, {k:'q', v:6}] AS row CREATE (n:Row {name: row.k, v: row.v * 2}) RETURN n.name, n.v", "p 10|q 12");
    GIVES("UNWIND ['p','zz'] AS k OPTIONAL MATCH (n:Row {name: k}) RETURN k, n.v", "p 10|zz ");
    GIVES("OPTIONAL MATCH (x:None) WITH x OPTIONAL MATCH (x)-->(y) RETURN x IS NULL, y", "true ");
    GIVES("UNWIND [3,1,2] AS x WITH x ORDER BY x DESC LIMIT 2 RETURN collect(x)", "[3, 2]");
    GIVES("UNWIND [3,1,2] AS x WITH x ORDER BY x SKIP 1 RETURN x", "2|3");
    GIVES("UNWIND [1,1,2] AS x WITH DISTINCT x WHERE x < 2 RETURN x", "1");
    GIVES("UNWIND [1,2,3,4] AS x RETURN x % 2 AS odd, count(*) AS n, sum(x) ORDER BY sum(x) DESC", "0 2 6|1 2 4");
    GIVES("UNWIND ['b','a','c'] AS s RETURN min(s), max(s)", "a c");
    GIVES("UNWIND [2,1,2] AS x RETURN DISTINCT x ORDER BY x", "1|2");
    GIVES("UNWIND [1234567, 1] AS x RETURN sum(x)", "1234568");
    GIVES("MATCH (c:C) WITH *, c.v AS v RETURN * ORDER BY v", "a 1|b 3");
    GIVES("MATCH (a:C {name:'a'}) WITH a AS z MATCH (z)-->(b) RETURN b.name", "b");
    GIVES("WITH count(*) AS count RETURN count", "1");
    GIVES("MATCH (n:C) WHERE (n.v + 1) * 2 > 4 RETURN n.name", "b");
    GIVES("MATCH (n) WHERE n:C XOR n.v = 1 RETURN n.name, n.v ORDER BY n.name", "b 3|m 1");
    GIVES("MATCH (n:C) WHERE exists(n.v) AND EXISTS { MATCH (n)-->(m) WHERE m.v = 3 } RETURN n.name", "a");
    GIVES("MATCH p = (a:C {name:'a'})-[r*1..3]->(b) RETURN length(p), nodes(p), size(r)", "1 [a, b] 1");
    GIVES("MATCH (a:C)-[r:R]->(b) DELETE r RETURN a.name", "a");
    NONE("MATCH (:C)-[r:R]->() RETURN r");
    GIVES("MERGE (a:C {name:'a'}) ON MATCH SET a.seen = 1 ON CREATE SET a.made = 1 RETURN a.seen, a.made", "1 ");
    GIVES("CREATE (a:T {name:'same'}), (b:T {name:'same'}) RETURN a.name", "same");
    GIVES("MATCH (t:T) RETURN t, count(*)", "same 1|same 1");
    cypher_set_parameter(cy, "k", "2");
    GIVES("UNWIND [1,2,3] AS x RETURN x SKIP $k - 1 LIMIT $k", "2|3");
    FAILS("RETURN 1 LIMIT $missing");
    FAILS("RETURN 1 LIMIT 0 - 1");
    FAILS("RETURN 1 SKIP 'x'");
    FAILS("RETURN 1 nonsense");
    FAILS("MATCH (n) RETURN n LIMIT 1 2");
    FAILS("MATCH p = shortestPath((a)-[:R]->(b)) RETURN p");
    FAILS("CREATE (a)-[:R*2]->(b)");
    FAILS("MATCH (a) WHERE ((((((a.v + ) RETURN a");
    char deep[2048];
    memset(deep, '(', 300);
    snprintf(deep + 300, sizeof(deep) - 300, "1");
    char q[2200];
    snprintf(q, sizeof(q), "MATCH (a) WHERE %s RETURN a", deep);
    FAILS(q);
    GIVES("CREATE (a:L {name:'la'})-[:X {i:1}]->(b:L {name:'lb'})-[:X {i:2}]->(c:L {name:'lc'}), (a)-[:SELF {i:3}]->(a) RETURN 1", "1");
    GIVES("MATCH (a:L {name:'la'})-[:X*1..2]-(b)-[r]-(c) RETURN b.name, c.name", "lb lc");
    GIVES("MATCH (a:L {name:'la'})-[r]-(b) RETURN b.name, r.i ORDER BY r.i", "lb 1|la 3");
    GIVES("MATCH (a:L {name:'la'})-[r:SELF]-(b) RETURN count(*)", "1");
    GIVES("MATCH (a:L {name:'la'})<-[r:SELF]-(b) RETURN count(*)", "1");
#undef GIVES
#undef NONE
#undef FAILS
    cypher_destroy(cy);
    kg_destroy(kg);
    return bad ? -1 : 0;
}

/** @brief `*2..` from a node of a dense graph stays quick: ends are nodes, not paths. */
static int test_dense_varlen(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    char name[16];
    for (int i = 0; i < 60; i++) {
        snprintf(name, sizeof(name), "d%d", i);
        ASSERT(kg_add_entity(kg, name, "D", NULL, 0) != 0, "node");
    }
    for (uint64_t i = 1; i <= 60; i++)
        for (uint64_t j = 1; j <= 60; j++)
            if (i != j) ASSERT(kg_add_relation(kg, i, "E", j, 1.0f) != 0, "edge");
    GV_CypherEngine *cy = cypher_create(kg);
    ASSERT(gives(cy, "MATCH (a {name:'d0'})-[:E*2..]->(b) RETURN count(*)", "60") == 0, "every node, the start included");
    ASSERT(gives(cy, "MATCH (a {name:'d0'})-[:E*]->(b) RETURN count(*)", "60") == 0, "unbounded length");
    cypher_destroy(cy);
    kg_destroy(kg);
    return 0;
}

/** @brief Fill the expected rows with the answer to @p q; 0 or -1. */
static int want_answer(GV_CypherEngine *cy, const char *q) {
    GV_CypherResult r;
    if (cypher_execute(cy, q, &r) != 0) { fprintf(stderr, "error: %s: %s\n", q, cypher_last_error(cy)); return -1; }
    for (size_t i = 0; i < r.row_count; i++) {
        char row[256] = "";
        for (size_t c = 0; c < r.column_count; c++)
            snprintf(row + strlen(row), sizeof(row) - strlen(row), "%s%s", c ? " " : "", r.column_values[i * r.column_count + c]);
        want(row);
    }
    cypher_free_result(&r);
    return 0;
}

/** @brief Entities looked up by id, list or alternative, and counts the graph keeps, equal what a scan finds. */
static int test_lookup_matches_scan(void) {
    static const char *const conds[] = {
        "id(a) = 7", "7 = id(a)", "id(a) = 7.5", "id(a) = 9999", "id(a) = null", "id(a) = $id", "id(a) IN [3, 5, 3, 900, null]", "id(a) IN []",
        "id(a) IN $ids", "id(a) = 3 OR id(a) = 4", "id(a) = 3 OR a.age = '4'", "a.name IN ['n1', 'n4', 'nope', 'n1']", "a.name = 'n1' OR a.name = 'n9'",
        "a.name = 'n1' OR (a.grp = 'g1' AND id(a) IN [2, 6, 8])", "a.grp IN ['g0', 'g2']", "a.grp = 'g0' OR a.name IN ['n3', '7']",
        "a.name IN ['n1', 7]", "NOT id(a) = 7", "id(a) = 7 AND id(a) = 8", "id(a) IN [1, 2, 3, 4] AND a.name IN ['n2', 'n3', 'n20']",
        "a.name = 'n1' OR b.name = 'n2'", "id(a) = 5 OR id(b) = 6", "id(a) = id(b)", "id(b) = 6", "id(r) = 6", "id(a) = '7'", "a.name = ['n1']",
        "a.age = 5", "a.age = 5.0", "a.age = '5'", "a.age = 5.5", "a.age = 0", "a.age = -0.0", "a.age IN [1, 2.0, '3']", "a.age = 4 OR a.name = 'n1'",
        "a.age = $id", "a.age = b.age", "a.age = true", "true = a.age", "id(a) = true", "a.age = false OR a.name = 'n1'", "a.age IN [true, 3]"
    };
    static const char *const heads[] = { "MATCH (a)-[r]->(b)", "MATCH (a:P)-[r:X]-(b)", "MATCH (b), (a:Q)-[r]->(b)" };
    static const char *const counted[] = {
        "(a)", "(a:P)", "(a:Nope)", "()-[r]->()", "(a)<-[r]-(b)", "()-[r:X]->()", "()-[r:X|Y]->()", "()-[r:None]->()", "(a)-[r]->(a)", "(a)-[r]-(b)",
        "(a:P)-[r]->()", "(a), (b:Q)", "(a), ()-[r]->()", "(a {name:'n1'}), (b)", "()-[r]->(), ()-[s]->()", "(a)-[r]->(b)-[s]->(c)", "(a)-[a]->()", "(a)-[r]->(r)"
    };
    Ref ref;
    char q[512];
    GV_KnowledgeGraph *kg = build(&ref, MAXN, MAXE);
    ASSERT(kg != NULL, "graph");
    GV_CypherEngine *cy = cypher_create(kg);
    ASSERT(cy && cypher_set_parameter(cy, "id", "11") == 0 && cypher_set_parameter(cy, "ids", "\x02" "2\x1f" "12\x1f" "x") == 0, "engine");
    for (int round = 0; round < 4; round++) {
        for (size_t h = 0; h < sizeof(heads) / sizeof(*heads); h++)
            for (size_t c = 0; c < sizeof(conds) / sizeof(*conds); c++) {
                snprintf(q, sizeof(q), "%s WHERE (%s) OR 1 = 2 RETURN a.name, r.w, b.name", heads[h], conds[c]);
                ASSERT(want_answer(cy, q) == 0, "scan");
                snprintf(q, sizeof(q), "%s WHERE %s RETURN a.name, r.w, b.name", heads[h], conds[c]);
                ASSERT(check(cy, q, 0) == 0, "lookup");
            }
        for (size_t c = 0; c < sizeof(counted) / sizeof(*counted); c++) {
            snprintf(q, sizeof(q), "UNWIND [1, 2] AS u MATCH %s WHERE 1 = 1 RETURN count(*)", counted[c]);
            ASSERT(want_answer(cy, q) == 0, "count by scan");
            snprintf(q, sizeof(q), "UNWIND [1, 2] AS u MATCH %s RETURN count(*)", counted[c]);
            ASSERT(check(cy, q, 0) == 0, "count");
        }
        ASSERT(want_answer(cy, "MATCH ()-[r:X]->() WHERE 1 = 1 RETURN count(r)") == 0 && check(cy, "MATCH ()-[r:X]->() RETURN count(r)", 0) == 0,
               "count of a relationship");
        if (round == 0) ASSERT(kg_create_prop_index(kg, "grp") == 0 && kg_create_prop_index(kg, "age") == 0, "index");
        if (round == 1) ASSERT(kg_remove_entity(kg, 4) == 0 && kg_remove_entity(kg, 7) == 0, "remove");
        if (round == 2) ASSERT(kg_set_entity_prop(kg, 9, "age", "5.0") == 0 && kg_set_entity_prop(kg, 10, "age", " 5") == 0, "odd numbers");
    }
    cypher_destroy(cy);
    kg_destroy(kg);
    return 0;
}

/** @brief Paths and hops between two named nodes, one of them with many relationships, give the rows, in order, that a scan gives. */
static int test_both_ends(void) {
    static const char *const forms[] = {
        "p = shortestPath((a)-[:X*..6]->(b))", "p = shortestPath((a)<-[*]-(b))", "p = shortestPath((a)-[:X*0..4]-(b))",
        "p = (a)-[r*1..3]-(b)", "p = (a)-[*2..3]->(b)", "p = (a)-[:X|Y*1..5 {w:'1'}]->(b)", "p = (a)-[r:X]->(b)", "p = (a)<-[r]-(b)", "p = (a)-[r]-(b)",
        "(a)-[r]->(c), p = (a)-[*1..4]->(b)", "p = (a)-[*1..3]->(b)-[s:Y]->(c)"};
    enum { N = 40 };
    char q[512], name[16], w[16];
    for (int round = 0; round < 4; round++) {
        GV_KnowledgeGraph *kg = kg_create(NULL);
        GV_CypherEngine *cy = cypher_create(kg);
        uint64_t rel[300];
        for (int i = 0; i < N; i++) {
            snprintf(name, sizeof(name), "n%d", i);
            ASSERT(kg_add_entity(kg, name, LABELS[i % 2], NULL, 0) == (uint64_t)i + 1, "node");
        }
        for (int e = 0; e < 300; e++) {
            int hub = e < 180, a = hub ? 0 : rnd(N), b = rnd(N);
            snprintf(w, sizeof(w), "%d", rnd(3));
            rel[e] = kg_add_relation(kg, (uint64_t)(e % 2 ? a : b) + 1, TYPES[rnd(2)], (uint64_t)(e % 2 ? b : a) + 1, 1.0f);
            ASSERT(rel[e] && kg_set_relation_prop(kg, rel[e], "w", w) == 0, "relationship");
        }
        for (int e = 0; round % 2 && e < 300; e += 1 + rnd(8)) ASSERT(kg_remove_relation(kg, rel[e]) == 0, "remove");
        for (size_t f = 0; f < sizeof(forms) / sizeof(*forms); f++)
            for (int i = 0; i < 24; i++) {
                int a = i % 3 ? rnd(N) : 0, b = i % 3 == 1 ? 0 : rnd(N);
                snprintf(q, sizeof(q), "MATCH %s WHERE (a.name = 'n%d' OR 1 = 2) AND a.name = 'n%d' AND (b.name = 'n%d' OR 1 = 2) RETURN nodes(p), relationships(p), a.name, b.name",
                         forms[f], a, a, b);
                ASSERT(want_answer(cy, q) == 0, "scan");
                snprintf(q, sizeof(q), "MATCH %s WHERE a.name = 'n%d' AND b.name = 'n%d' RETURN nodes(p), relationships(p), a.name, b.name", forms[f], a, b);
                ASSERT(check(cy, q, 1) == 0, "both ends named");
            }
        cypher_destroy(cy);
        kg_destroy(kg);
    }
    return 0;
}

static const char *const ODD_VALUES[] = {"nan", "inf", "1e999", "-1e999", "05", " 5", "5.0", "-0", "", "abc", "true", "9007199254740993", "9007199254740992"};

/** @brief A value for the property v: mostly numbers close together, some text and odd numbers. */
static const char *range_value(char *buf, size_t size) {
    int k = rnd(10);
    if (k == 0) return ODD_VALUES[rnd(13)];
    snprintf(buf, size, k < 7 ? "%d" : k < 9 ? "%d.5" : "t%04d", rnd(900) - 100);
    return buf;
}

/** @brief Ranges on an indexed property give the rows, in order, that a scan gives, while nodes and values come and go. */
static int test_ranges_follow_writes(void) {
    static const char *const heads[] = {"MATCH (p:P)", "MATCH (p)", "MATCH (p:Q)", "MATCH (p:P)-[r]-(x)"};
    static const char *const conds[] = {"p.v >= %s AND p.v <= %s", "p.v > %s AND %s > p.v", "%s < p.v AND p.v < %s AND p.name <> 'n3'"};
    static const char *const ends[] = {"RETURN p.name, p.v", "RETURN p.name, p.v LIMIT 3", "RETURN count(*)", "RETURN p.v, p.name ORDER BY p.v LIMIT 4"};
    char name[32], v[32], lo[48], hi[48], where[200], q[512];
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_GraphDB *g = (GV_GraphDB *)(uintptr_t)kg_graph(kg);
    uint64_t top = 0;
    ASSERT(kg_create_prop_index(kg, "v") == 0, "index");
    for (int step = 0; step < 6000; step++) {
        uint64_t id = (uint64_t)rnd((int)top + 1) + 1;
        int k = step < 1500 ? 0 : rnd(10);
        if (k < 3) {
            snprintf(name, sizeof(name), "n%d", step);
            top = kg_add_entity(kg, name, LABELS[rnd(5) == 0], NULL, 0);
            if (rnd(8)) ASSERT(kg_set_entity_prop(kg, top, "v", range_value(v, sizeof(v))) == 0, "value");
            if (top > 1 && rnd(2)) ASSERT(kg_add_relation(kg, top, "X", top - 1, 1.0f) || !kg_get_entity(kg, top - 1), "relationship");
        } else if (k < 6) {
            const char *value = range_value(v, sizeof(v));
            for (int i = 0; i < 3; i++) (void)kg_set_entity_prop(kg, id, "v", i == 1 ? "77" : value);
        }
        else if (k == 6) (void)kg_remove_entity_prop(kg, id, "v");
        else if (k == 7) (void)kg_remove_entity(kg, id);
        else if (k == 8) (void)(rnd(2) ? graph_node_add_label(g, id, LABELS[rnd(2)]) : graph_node_remove_label(g, id, LABELS[rnd(2)]));
        else (void)(rnd(2) ? kg_merge_entities(kg, id, (uint64_t)rnd((int)top) + 1) : kg_set_entity_prop_int64(kg, id, "v", rnd(900)));
        if (step % 5) continue;
        int from = rnd(900) - 100;
        snprintf(lo, sizeof(lo), rnd(4) ? "%d" : "'t%04d'", from);
        snprintf(hi, sizeof(hi), rnd(4) ? "%d" : "'t%04d'", from + rnd(40));
        if (rnd(12) == 0) snprintf(lo, sizeof(lo), "'%s'", ODD_VALUES[rnd(13)]);
        snprintf(where, sizeof(where), conds[rnd(3)], lo, hi);
        const char *head = heads[rnd(4)], *end = ends[rnd(4)];
        snprintf(q, sizeof(q), "%s WHERE (%s) OR 1 = 2 %s", head, where, end);
        ASSERT(want_answer(cy, q) == 0, "scan");
        snprintf(q, sizeof(q), "%s WHERE %s %s", head, where, end);
        ASSERT(check(cy, q, 1) == 0, "range");
    }
    cypher_destroy(cy);
    kg_destroy(kg);
    return 0;
}

typedef struct { GV_KnowledgeGraph *kg; int id, bad; } Reader;

/** @brief Ask for ranges until the writer is done; every row has to lie in its range. */
static void *read_ranges(void *arg) {
    Reader *r = (Reader *)arg;
    GV_CypherEngine *cy = cypher_create(r->kg);
    char q[160];
    for (int i = 0; i < 400 && !r->bad; i++) {
        GV_CypherResult res;
        int from = (i * 37 + r->id * 101) % 900;
        snprintf(q, sizeof(q), "MATCH (p%s) WHERE p.v >= %d AND p.v < %d RETURN p.v", i % 3 ? ":P" : "", from, from + 20);
        if (cypher_execute(cy, q, &res) != 0) { r->bad = 1; break; }
        for (size_t k = 0; k < res.row_count; k++) {
            int v = atoi(res.column_values[k]);
            r->bad |= v < from || v >= from + 20;
        }
        cypher_free_result(&res);
    }
    cypher_destroy(cy);
    return NULL;
}

/** @brief Ranges read by several threads while another adds, changes and removes nodes. */
static int test_ranges_beside_writes(void) {
    enum { READERS = 3, NODES = 1500 };
    GV_KnowledgeGraph *kg = kg_create(NULL);
    pthread_t thread[READERS];
    Reader reader[READERS];
    char text[32];
    ASSERT(kg_create_prop_index(kg, "v") == 0, "index");
    for (int i = 0; i < NODES; i++) {
        snprintf(text, sizeof(text), "%d", rnd(900));
        uint64_t id = kg_add_entity(kg, text, "P", NULL, 0);
        ASSERT(id && kg_set_entity_prop(kg, id, "v", text) == 0, "node");
    }
    for (int i = 0; i < READERS; i++) {
        reader[i] = (Reader){kg, i, 0};
        ASSERT(pthread_create(&thread[i], NULL, read_ranges, &reader[i]) == 0, "thread");
    }
    for (int i = 0; i < 4000; i++) {
        snprintf(text, sizeof(text), "%d", rnd(900));
        uint64_t id = (uint64_t)rnd(NODES) + 1;
        if (i % 4 == 0) (void)kg_remove_entity(kg, id);
        else if (i % 4 == 1) id = kg_add_entity(kg, text, "P", NULL, 0);
        (void)kg_set_entity_prop(kg, id, "v", text);
    }
    int bad = 0;
    for (int i = 0; i < READERS; i++) { pthread_join(thread[i], NULL); bad |= reader[i].bad; }
    ASSERT(!bad, "every row lies in its range");
    kg_destroy(kg);
    return 0;
}

int main(void) {
    static const struct { const char *name; int (*fn)(void); } tests[] = {
        {"test_both_ends", test_both_ends},
        {"test_clauses", test_clauses},
        {"test_dense_varlen", test_dense_varlen},
        {"test_lookup_matches_scan", test_lookup_matches_scan},
        {"test_ranges_beside_writes", test_ranges_beside_writes},
        {"test_ranges_follow_writes", test_ranges_follow_writes},
        {"test_reference", test_reference},
    };
    size_t passed = 0, n = sizeof(tests) / sizeof(tests[0]);
    for (size_t i = 0; i < n; i++) {
        int rc = tests[i].fn();
        printf("%s %s\n", rc == 0 ? "OK  " : "FAIL", tests[i].name);
        passed += rc == 0;
    }
    printf("%zu/%zu tests passed\n", passed, n);
    return passed == n ? 0 : 1;
}
