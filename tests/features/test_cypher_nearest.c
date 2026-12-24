#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "features/cypher.h"
#include "features/knowledge_graph.h"
#include "../test_tmp.h"

#define DIM 24

static uint64_t g_rng = 88172645463325252ULL;
static void vec_text(char *out, size_t cap, size_t dim) {
    size_t n = (size_t)snprintf(out, cap, "[");
    for (size_t i = 0; i < dim; i++) n += (size_t)snprintf(out + n, cap - n, "%s%.5f", i ? "," : "", (double)(gv_test_xorshift64(&g_rng) % 200000) / 1e5 - 1.0);
    snprintf(out + n, cap - n, "]");
}

#define CHECK(c, ...) do { if (!(c)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); return 1; } } while (0)

static char *ask(GV_CypherEngine *cy, const char *q) {
    GV_CypherResult r;
    if (cypher_execute(cy, q, &r) != 0) {
        char *e = (char *)malloc(400);
        snprintf(e, 400, "error: %s", cypher_last_error(cy));
        return e;
    }
    size_t cap = 64, n = 0;
    for (size_t i = 0; i < r.row_count * r.column_count; i++) cap += strlen(r.column_values[i]) + 2;
    char *s = (char *)malloc(cap);
    s[0] = 0;
    for (size_t i = 0; i < r.row_count * r.column_count; i++)
        n += (size_t)snprintf(s + n, cap - n, "%s%s", r.column_values[i], (i + 1) % r.column_count ? " " : "|");
    cypher_free_result(&r);
    return s;
}

/** Docs with a vector, some without one or of another size; each by an author and on a few topics. */
static GV_KnowledgeGraph *docs(size_t n) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    char t[64], v[DIM * 12 + 8];
    uint64_t author[40], topic[10];
    for (size_t i = 0; i < 40; i++) { snprintf(t, sizeof t, "a%zu", i); author[i] = kg_add_entity(kg, t, "Author", NULL, 0); }
    for (size_t i = 0; i < 10; i++) { snprintf(t, sizeof t, "t%zu", i); topic[i] = kg_add_entity(kg, t, "Topic", NULL, 0); }
    for (size_t i = 0; i < n; i++) {
        snprintf(t, sizeof t, "d%zu", i);
        uint64_t d = kg_add_entity(kg, t, i % 11 == 0 ? "Note" : "Doc", NULL, 0);
        if (i % 13 != 0) {
            vec_text(v, sizeof v, i % 17 == 0 ? DIM / 2 : DIM);
            kg_set_entity_prop(kg, d, "v", v);
        }
        snprintf(t, sizeof t, "%d", (int)(gv_test_xorshift64(&g_rng) % 100));
        kg_set_entity_prop(kg, d, "year", t);
        kg_add_relation(kg, author[gv_test_xorshift64(&g_rng) % 40], "WROTE", d, 1.0f);
        for (int k = 0; k < 3; k++) kg_add_relation(kg, d, "ON", topic[gv_test_xorshift64(&g_rng) % (k + 1) * 3], 1.0f);
    }
    return kg;
}

static const char *const PATTERNS[] = {
    "MATCH (d:Doc) RETURN d.name, vector_distance%s(d.v, $q) AS s ORDER BY s LIMIT 12",
    "MATCH (d:Doc) WHERE d.year < 30 RETURN d.name, vector_distance%s(d.v, $q) AS s ORDER BY s SKIP 3 LIMIT 9",
    "MATCH (a:Author {name:'a7'})-[:WROTE]->(d:Doc) RETURN a.name, d.name ORDER BY vector_distance%s(d.v, $q) LIMIT 10",
    "MATCH (a:Author)-[:WROTE]->(d:Doc)-[:ON]->(t:Topic) WHERE t.name = 't3' RETURN a.name, d.name, t.name ORDER BY vector_distance%s(d.v, $q), a.name LIMIT 10",
    "MATCH (d:Doc)-[:ON]->(t:Topic {name:'t6'}) RETURN d.name, vector_distance%s(d.v, $q) AS s ORDER BY s LIMIT 7",
    "MATCH (d:Doc) WHERE d.name = 'd4' OR d.name = 'd13' RETURN d.name ORDER BY vector_distance%s(d.v, $q) LIMIT 5",
    "MATCH (a:Author) MATCH (a)-[:WROTE]->(d:Doc) WHERE a.name IN ['a1','a2'] RETURN d.name ORDER BY vector_distance%s(d.v, $q) LIMIT 5",
    "MATCH (d:Doc) WITH d, vector_distance%s(d.v, $q) AS s ORDER BY s LIMIT 5 MATCH (a)-[:WROTE]->(d) RETURN a.name, d.name, s",
    "MATCH (d:Doc) RETURN d.name, vector_distance%s(d.v, $q) AS s ORDER BY s DESC LIMIT 4",
    "MATCH (d:Doc)<-[:WROTE]-(a) RETURN a.name, count(*) AS c, min(vector_distance%s(d.v, $q)) AS s ORDER BY s LIMIT 4",
    "MATCH (d:Doc:Doc) RETURN DISTINCT d.name ORDER BY vector_distance%s(d.v, $q) LIMIT 4",
    "MATCH (d) RETURN d.name ORDER BY vector_distance%s(d.v, $q) LIMIT 4",
};
#define NPATTERNS (sizeof PATTERNS / sizeof *PATTERNS)

/** Every pattern gives the same rows with the indexes as by measuring each match. */
static int same_answers(GV_KnowledgeGraph *kg, const char *when) {
    static const char *const kinds[] = {"_l2", "_cosine", "_dot"};
    GV_CypherEngine *cy = cypher_create(kg);
    char *want[NPATTERNS * 3], q[512], v[DIM * 12 + 8];
    int bad = 0;
    vec_text(v, sizeof v, DIM);
    cypher_set_parameter(cy, "q", v);
    static const char *const drops[] = {"DROP VECTOR INDEX l IF EXISTS", "DROP VECTOR INDEX c IF EXISTS", "DROP VECTOR INDEX dt IF EXISTS"};
    static const char *const makes[] = {
        "CREATE VECTOR INDEX l FOR (d:Doc) ON (d.v) OPTIONS {indexConfig: {`vector.dimensions`: 24, `vector.similarity_function`: 'euclidean'}}",
        "CREATE VECTOR INDEX c IF NOT EXISTS FOR (d:Doc) ON (d.v)",
        "CREATE VECTOR INDEX dt FOR (d:Doc) ON (d.v) OPTIONS {vector.similarity_function: 'dot'}"};
    int indexed = 0;
    for (int round = 0; round < 2; round++) {
        char *shown = ask(cy, "SHOW INDEXES");
        int has = strstr(shown, "vector") != NULL;
        free(shown);
        if (round == 0) indexed = has;
        for (size_t i = 0; i < NPATTERNS; i++)
            for (int k = 0; k < 3; k++) {
                snprintf(q, sizeof q, PATTERNS[i], kinds[k]);
                char *got = ask(cy, q);
                if (round == 0) { want[i * 3 + (size_t)k] = got; continue; }
                if (strcmp(got, want[i * 3 + (size_t)k]) != 0 || strncmp(got, "error", 5) == 0) {
                    printf("FAIL %s: %s\n  %s\n  %s\n", when, q, want[i * 3 + (size_t)k], got);
                    bad = 1;
                }
                free(got);
                free(want[i * 3 + (size_t)k]);
            }
        if (round == 1) break;
        for (int k = 0; k < 3; k++) {
            char *got = ask(cy, indexed ? drops[k] : makes[k]);
            if (got[0]) { printf("FAIL %s: %s\n", when, got); bad = 1; }
            free(got);
        }
    }
    if (indexed) for (int k = 0; k < 3; k++) free(ask(cy, makes[k]));
    cypher_destroy(cy);
    return bad;
}

static int test_patterns(void) {
    GV_KnowledgeGraph *kg = docs(1500);
    char v[DIM * 12 + 8], path[256], cmd[320];
    CHECK(same_answers(kg, "built") == 0, "built");
    for (int i = 0; i < 900; i++) {
        uint64_t id = 51 + gv_test_xorshift64(&g_rng) % 1500;
        int what = (int)(gv_test_xorshift64(&g_rng) % 6);
        if (what == 0) kg_remove_entity(kg, id);
        else if (what == 1) kg_set_entity_prop(kg, id, "v", "not a vector");
        else if (what == 2) kg_set_entity_prop(kg, id, "v", "[1, nan, 1e999]");
        else { vec_text(v, sizeof v, DIM); kg_set_entity_prop(kg, id, "v", v); }
    }
    for (int i = 0; i < 100; i++) {
        snprintf(path, sizeof path, "n%d", i);
        uint64_t id = kg_add_entity(kg, path, "Doc", NULL, 0);
        vec_text(v, sizeof v, DIM);
        kg_set_entity_prop(kg, id, "v", v);
        kg_add_relation(kg, 1 + (uint64_t)i % 40, "WROTE", id, 1.0f);
    }
    CHECK(same_answers(kg, "edited") == 0, "edited");
    gv_test_make_temp_path(path, sizeof path, "gv_near", ".kg");
    CHECK(kg_save(kg, path) == 0, "save");
    kg_destroy(kg);
    kg = kg_load(path);
    snprintf(cmd, sizeof cmd, "%s.wal", path);
    remove(path);
    remove(cmd);
    CHECK(kg != NULL, "load");
    CHECK(same_answers(kg, "loaded") == 0, "loaded");
    kg_destroy(kg);
    return 0;
}

/** Enough replaced vectors to rebuild the index, and removal of all of them. */
static int test_churn(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    float q[4] = {0.5f, 0, 0, 0}, d[5];
    uint64_t id[50], hit[60];
    char v[64], name[16];
    CHECK(kg_create_vector_index(kg, NULL, "P", "v", GV_DISTANCE_EUCLIDEAN, 0) == 0, "empty index");
    CHECK(kg_vector_search(kg, "P_v_l2", q, 4, 5, NULL, 0, hit, d) == 0, "empty search");
    for (int i = 0; i < 50; i++) { snprintf(name, sizeof name, "p%d", i); id[i] = kg_add_entity(kg, name, "P", NULL, 0); }
    for (int round = 0; round < 60; round++)
        for (int i = 0; i < 50; i++) {
            snprintf(v, sizeof v, "%d, 0, 0, %d", (i + round) % 50, round);
            CHECK(kg_set_entity_prop(kg, id[i], "v", v) == 0, "set");
        }
    q[3] = 59;
    CHECK(kg_vector_search(kg, "P_v_l2", q, 4, 5, NULL, 0, hit, d) == 5, "five hits");
    for (int k = 0; k < 5; k++) {
        int x = -1;
        for (int i = 0; i < 50; i++) if (id[i] == hit[k]) x = (i + 59) % 50;
        CHECK(fabsf(fabsf((float)x - 0.5f) - d[k]) < 1e-5f && (k == 0 || d[k] >= d[k - 1]), "hit %d at %d, distance %g", k, x, d[k]);
    }
    CHECK(kg_vector_search(kg, "P_v_l2", q, 4, 5, &id[7], 1, hit, NULL) == 1 && hit[0] == id[7], "within one");
    CHECK(kg_vector_search(kg, "P_v_l2", q, 4, 60, NULL, 0, hit, NULL) == 50, "more than there are");
    CHECK(kg_vector_search(kg, "P_v_l2", q, 3, 5, NULL, 0, hit, NULL) == -1, "wrong dimension");
    CHECK(kg_vector_search(kg, "nope", q, 4, 5, NULL, 0, hit, NULL) == -1, "unknown index");
    CHECK(kg_create_vector_index(kg, "x", "P", "v", GV_DISTANCE_MANHATTAN, 0) == -1, "metric without an index");
    CHECK(kg_create_vector_index(kg, "P_v_l2", "Q", "v", GV_DISTANCE_COSINE, 0) == -1, "name in use");
    for (int i = 0; i < 50; i++) CHECK(kg_remove_entity(kg, id[i]) == 0, "remove");
    CHECK(kg_vector_search(kg, "P_v_l2", q, 4, 5, NULL, 0, hit, d) == 0, "nothing left");
    CHECK(kg_drop_vector_index(kg, "P_v_l2") == 0 && kg_drop_vector_index(kg, "P_v_l2") == -1, "drop once");
    kg_destroy(kg);
    return 0;
}

static int test_call(void) {
    static const struct { const char *q, *want; } cases[] = {
        {"CREATE (a:P {name:'a', v:'1,0'}), (b:P {name:'b', v:'0,1'}), (c:P {name:'c', v:'3,4'}), (a)-[:TO]->(b), (b)-[:TO]->(c)", ""},
        {"CREATE VECTOR INDEX near FOR (p:P) ON (p.v) OPTIONS {indexConfig: {`vector.similarity_function`: 'l2'}}", ""},
        {"SHOW INDEXES", "near: P(v) vector euclidean|"},
        {"CALL db.index.vector.queryNodes('near', 2, '1,0') YIELD node, score RETURN node.name, score", "a 1|b 0.333333|"},
        {"CALL db.index.vector.queryNodes('near', 3, [0, 1]) YIELD node AS p, distance WHERE distance > 0 MATCH (p)-[:TO]->(x) RETURN p.name, x.name", "a b|"},
        {"UNWIND ['1,0', '3,4'] AS q CALL db.index.vector.queryNodes('near', 1, q) YIELD node RETURN q, node.name", "1,0 a|3,4 c|"},
        {"MATCH (s:P {name:'c'}) MATCH (p:P) WHERE p.name <> 'c' RETURN p.name ORDER BY vector_distance(p.v, s.v) LIMIT 1", "b|"},
        {"MATCH (p:P) RETURN * ORDER BY vector_distance(p.v, '3,4') LIMIT 1", "c|"},
        {"CREATE (x:P {name:'x'}) WITH x MATCH (p:P) RETURN p.name ORDER BY vector_distance(p.v, '3,4') LIMIT 4", "c|b|a|x|"},
        {"MATCH (p:P {name:'a'}) SET p.v = '3,3' RETURN p.name", "a|"},
        {"CALL db.index.vector.queryNodes('near', 2, '3,4') YIELD distance, node RETURN node.name, distance", "c 0|a 1|"},
        {"CALL db.index.vector.queryNodes('far', 2, '3,4') YIELD node RETURN node", "error"},
        {"CALL db.index.vector.queryNodes('near', 0, '3,4') YIELD node RETURN node", "error"},
        {"CALL db.index.vector.queryNodes('near', 2, '3,4,5') YIELD node RETURN node", "error"},
        {"CALL db.index.vector.queryNodes('near', 2, '3,4') YIELD other RETURN other", "error"},
        {"CALL db.index.vector.queryNodes('near', 2, '3,4') RETURN 1", "error"},
        {"CREATE VECTOR INDEX near FOR (p:Q) ON (p.v)", "error"},
        {"CREATE VECTOR INDEX z FOR (p:Q) ON (p.v) OPTIONS {`vector.dimensions`: 0}", "error"},
        {"CREATE VECTOR INDEX z FOR (p:Q) ON (p.v) OPTIONS {`vector.similarity_function`: 'odd'}", "error"},
        {"CREATE VECTOR INDEX z FOR (p:Q) ON (p.v) OPTIONS {", "error"},
        {"CREATE VECTOR INDEX z FOR (p) ON (p.v)", "error"},
        {"CREATE VECTOR INDEX", "error"},
        {"DROP VECTOR INDEX far", "error"},
        {"DROP VECTOR INDEX near", ""},
        {"SHOW INDEXES", ""},
    };
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    int bad = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        char *got = ask(cy, cases[i].q);
        int err = strncmp(got, "error", 5) == 0;
        if (strcmp(cases[i].want, "error") == 0 ? !err : strcmp(got, cases[i].want) != 0) {
            printf("FAIL %s\n  want %s\n  got  %s\n", cases[i].q, cases[i].want, got);
            bad = 1;
        }
        free(got);
    }
    cypher_destroy(cy);
    kg_destroy(kg);
    return bad;
}

typedef struct { GV_KnowledgeGraph *kg; int bad; } Job;

static void *reader(void *arg) {
    Job *j = (Job *)arg;
    GV_CypherEngine *cy = cypher_create(j->kg);
    cypher_set_parameter(cy, "q", "0.1,0.2,0.3");
    for (int i = 0; i < 300; i++) {
        char *s = ask(cy, i % 2 ? "MATCH (p:P) WHERE p.name <> 'p3' RETURN p.name, vector_distance_cosine(p.v, $q) AS d ORDER BY d LIMIT 5"
                                : "CALL db.index.vector.queryNodes('i', 5, $q) YIELD node, score RETURN node.name, score");
        size_t rows = 0;
        for (const char *c = s; *c; c++) rows += *c == '|';
        if (rows != 5) j->bad = 1;
        free(s);
    }
    cypher_destroy(cy);
    return NULL;
}

/** Vectors are replaced while other threads search. */
static int test_threads(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t id[200];
    char s[64];
    for (int i = 0; i < 200; i++) {
        snprintf(s, sizeof s, "p%d", i);
        id[i] = kg_add_entity(kg, s, "P", NULL, 0);
        snprintf(s, sizeof s, "%d,%d,1", i % 7, i % 5);
        kg_set_entity_prop(kg, id[i], "v", s);
    }
    CHECK(kg_create_vector_index(kg, "i", "P", "v", GV_DISTANCE_COSINE, 3) == 0, "index");
    pthread_t t[4];
    Job job[4];
    for (int i = 0; i < 4; i++) { job[i] = (Job){kg, 0}; pthread_create(&t[i], NULL, reader, &job[i]); }
    for (int i = 0; i < 3000; i++) {
        snprintf(s, sizeof s, "%d,%d,%d", i % 9, i % 4, i % 3 + 1);
        kg_set_entity_prop(kg, id[i % 200], "v", s);
    }
    int bad = 0;
    for (int i = 0; i < 4; i++) { pthread_join(t[i], NULL); bad |= job[i].bad; }
    CHECK(!bad, "a reader saw the wrong number of rows");
    kg_destroy(kg);
    return 0;
}

int main(void) {
    int bad = 0;
    bad += test_call() != 0;
    printf("test_call %s\n", bad ? "FAIL" : "ok");
    int r = test_churn(); bad += r != 0; printf("test_churn %s\n", r ? "FAIL" : "ok");
    r = test_patterns(); bad += r != 0; printf("test_patterns %s\n", r ? "FAIL" : "ok");
    r = test_threads(); bad += r != 0; printf("test_threads %s\n", r ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
