/**
 * @file test_cypher_errors.c
 * @brief Cypher when something goes wrong: failed allocations, numbers out of range, mistakes found before any write, nulls and mixed values.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "features/cypher.h"
#include "features/knowledge_graph.h"

#define ASSERT(cond, msg)                                               \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);     \
            return -1;                                                  \
        }                                                               \
    } while (0)

/** @brief Run @p q and write its rows to @p out, cells joined by ';' and rows by '|'; the result of cypher_execute. */
static int run(GV_CypherEngine *cy, const char *q, char *out, size_t cap) {
    GV_CypherResult r;
    out[0] = 0;
    if (cypher_execute(cy, q, &r) != 0) return -1;
    size_t n = 0;
    for (size_t i = 0; i < r.row_count * r.column_count && n < cap; i++)
        n += (size_t)snprintf(out + n, cap - n, "%s%s", i == 0 ? "" : i % r.column_count ? ";" : "|", r.column_values[i] ? r.column_values[i] : "NULL");
    cypher_free_result(&r);
    return 0;
}

static int gives(GV_CypherEngine *cy, const char *q, const char *rows) {
    char got[2048];
    if (run(cy, q, got, sizeof(got)) == 0 && strcmp(got, rows) == 0) return 0;
    fprintf(stderr, "%s\n  got  '%s' %s\n  want '%s'\n", q, got, cypher_last_error(cy), rows);
    return 1;
}

/** @brief Whether @p q fails with an error that contains @p why. */
static int fails(GV_CypherEngine *cy, const char *q, const char *why) {
    char got[2048];
    if (run(cy, q, got, sizeof(got)) != 0 && strstr(cypher_last_error(cy), why)) return 0;
    fprintf(stderr, "%s\n  got '%s', error '%s', want error '%s'\n", q, got, cypher_last_error(cy), why);
    return 1;
}

static const char *const SETUP[] = {
    "CREATE (a:P {name:'a',age:'1',e:'[1,1]'})-[:X]->(b:P {name:'b',age:'2',e:'[2,2]'})-[:X]->(c:P {name:'c',age:'3',e:'[5,5]'})-[:X]->(a)",
    "CREATE VECTOR INDEX ix FOR (n:P) ON (n.e) OPTIONS {`vector.similarity_function`:'euclidean'}"};

static const char *const QUERIES[] = {
    "MATCH (n:P) RETURN n.name, count(*) ORDER BY n.name",
    "MATCH (n:P) RETURN n.name ORDER BY n.age DESC LIMIT 2",
    "MATCH (n:P) RETURN DISTINCT n.age, collect(n.name), min(n.age), stdev(n.age)",
    "MATCH p=(a:P {name:'a'})-[r*1..3]->(b) WHERE b.name <> 'q' RETURN b.name, size(r), nodes(p), relationships(p), length(p)",
    "MATCH (a:P)-[*2..4]-(b) RETURN a.name, b.name",
    "MATCH (a:P)-[*1..2]-(b)-[r]-(c) RETURN a.name, b.name, c.name",
    "MATCH (a:P)-[r:X]->(b), (b)-[s]->(c) WHERE a.age < c.age OR a.name = 'a' RETURN a.name, c.name",
    "MATCH (a:P) OPTIONAL MATCH (a)-[r:X]->(b) WITH a, count(b) AS k WHERE k > 0 RETURN a.name, k ORDER BY k",
    "MATCH (n:P) WHERE EXISTS { MATCH (n)-[:X]->(m) WHERE m.age = '2' } RETURN n.name + '-' + n.age AS t",
    "MATCH (n:P) RETURN [(n)-[:X]->(m) WHERE m.age > 1 | m.name], n.age IN ['1','2'], NOT n.none = 1",
    "UNWIND range(1,20) AS x WITH x WHERE x % 3 = 0 RETURN collect(x), sum(x)",
    "MATCH (n:P) RETURN [x IN [1,2,3] WHERE x > 1 | x * 2], keys({a: n.name, b: 2}), CASE WHEN n.age = '1' THEN 'one' ELSE 'other' END, "
    "CASE n.age WHEN '2' THEN 'two' END",
    "MATCH (n:P) RETURN n.name, vector_distance_l2(n.e, '[1,2]') AS d ORDER BY d LIMIT 2",
    "CALL db.index.vector.queryNodes('ix', 2, '[1,2]') YIELD node, score WHERE score > 0 RETURN node.name, score",
    "MATCH (n:P) RETURN n.name UNION MATCH (n:P) RETURN n.age",
    "MATCH (n:P) RETURN n.name UNION ALL MATCH (n:P) RETURN n.name",
    "MATCH (n:P) RETURN toUpper(n.name), split('a,b',','), replace('aa','a','bb'), substring('hello',1,2), reduce(s=0, x IN [1,2]| s+x), "
    "trim(' a '), reverse('abc'), left('abc',2), right('abc',2), keys({k: 1, l: 2}), any(x IN [1,2] WHERE x = 2), coalesce(n.none, 'z'), "
    "head([1,2]), last([1,2]), [4,5,6][1], toInteger('7'), toString(1.5), toBoolean('true'), abs(0 - 3), size('abc'), labels(n)",
    "CALL db.labels()",
    "SHOW INDEXES",
    "CREATE INDEX some IF NOT EXISTS FOR (n:P) ON (n.age, n.e)",
    "DROP INDEX ON :P(age)",
    "CREATE VECTOR INDEX two FOR (n:P) ON (n.f)",
    "MERGE (n:P {name:'new'}) ON CREATE SET n.age = '7', n.e = '[3,3]' RETURN n.name",
    "MERGE (n:P {name:'a'}) ON MATCH SET n.age = n.age + 6 RETURN n.name, n.age",
    "MATCH (n:P) SET n.age = n.age + 1, n.e = '[0,1]' RETURN n.age",
    "MATCH (n:P) SET n.tag = n.name + '-' + n.age",
    "MATCH (n:P) REMOVE n.age",
    "MATCH (a:P),(b:P) CREATE (a)-[:Y {w: a.name + b.name}]->(b) RETURN count(*)",
    "UNWIND ['x','y'] AS k CREATE (n:Q {name: k + '1', v: k})",
    "FOREACH (k IN ['x','y'] | CREATE (n:Q {name: k + '1', v: k}))",
    "MATCH (n:P) WHERE n.name = 'a' DELETE n RETURN count(*)",
};

static GV_CypherEngine *setup(GV_KnowledgeGraph **kg) {
    GV_CypherResult r;
    *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(*kg);
    for (size_t i = 0; cy && i < 2; i++) {
        if (cypher_execute(cy, SETUP[i], &r) != 0) return NULL;
        cypher_free_result(&r);
    }
    return cy;
}

static const char DUMP[] = "MATCH (n) OPTIONAL MATCH (n)-[r]->(m) RETURN n.name, n.age, n.e, n.tag, n.v, m.name, r.w ORDER BY n.name, m.name, r.w";
static const char TEXTS[] = "MATCH (n) UNWIND [n.name, n.age, n.e, n.tag, n.v] AS t RETURN DISTINCT t";

/** @brief Whether every '|'-separated row of @p some is a row of @p a or @p b. */
static int rows_known(const char *some, const char *a, const char *b) {
    char row[512], from[2][4200];
    snprintf(from[0], sizeof(from[0]), "|%s|", a);
    snprintf(from[1], sizeof(from[1]), "|%s|", b);
    while (some) {
        const char *end = strchr(some, '|');
        snprintf(row, sizeof(row), "|%.*s|", end ? (int)(end - some) : (int)strlen(some), some);
        if (!strstr(from[0], row) && !strstr(from[1], row)) return 0;
        some = end ? end + 1 : NULL;
    }
    return 1;
}

/** Whichever allocation fails, a query gives its full answer or an error, and stores no value it would not store otherwise. */
static int test_out_of_memory(void) {
    static char want[4096], after[4096], before_t[4096], after_t[4096], got[4096], now[4096];
    size_t from = 0, to = sizeof(QUERIES) / sizeof(QUERIES[0]);
    for (size_t q = from; q < to; q++) {
        GV_KnowledgeGraph *kg;
        GV_CypherEngine *cy = setup(&kg);
        ASSERT(cy && run(cy, TEXTS, before_t, sizeof(before_t)) == 0, "setup");
        if (run(cy, QUERIES[q], want, sizeof(want)) != 0) { fprintf(stderr, "%s: %s\n", QUERIES[q], cypher_last_error(cy)); return -1; }
        ASSERT(run(cy, DUMP, after, sizeof(after)) == 0 && run(cy, TEXTS, after_t, sizeof(after_t)) == 0, "dump");
        cypher_destroy(cy);
        kg_destroy(kg);
        long f = 0, bad = 0;
        for (int fired = 1; fired; f++) {
            cy = setup(&kg);
            ASSERT(cy, "setup");
            uint64_t failures = gv_alloc_failures();
            gv_alloc_set_fail_after(f);
            GV_CypherResult r;
            int rc = cypher_execute(cy, QUERIES[q], &r);
            gv_alloc_reset_fail();
            fired = gv_alloc_failures() != failures;
            got[0] = 0;
            size_t n = 0;
            for (size_t i = 0; rc == 0 && i < r.row_count * r.column_count && n < sizeof(got); i++)
                n += (size_t)snprintf(got + n, sizeof(got) - n, "%s%s", i == 0 ? "" : i % r.column_count ? ";" : "|",
                                      r.column_values[i] ? r.column_values[i] : "NULL");
            if (rc == 0) cypher_free_result(&r);
            if (rc == 0 ? strcmp(got, want) != 0 : !cypher_last_error(cy)[0]) bad++;
            ASSERT(run(cy, rc == 0 ? DUMP : TEXTS, now, sizeof(now)) == 0, "the graph still answers");
            if (rc == 0 ? strcmp(now, after) != 0 : !rows_known(now, before_t, after_t)) bad++;
            if (bad) {
                fprintf(stderr, "%s\n  allocation %ld: rc %d, rows '%s', graph '%s'\n", QUERIES[q], f, rc, got, now);
                return -1;
            }
            cypher_destroy(cy);
            kg_destroy(kg);
        }
        ASSERT(f > 5, "allocations were made to fail");
    }
    return 0;
}

static int test_numbers(void) {
    GV_KnowledgeGraph *kg;
    GV_CypherEngine *cy = setup(&kg);
    ASSERT(cy, "setup");
    int bad = 0;
#define GIVES(q, rows) bad += gives(cy, q, rows)
#define FAILS(q, why) bad += fails(cy, q, why)
    GIVES("RETURN -9223372036854775808, 9223372036854775807", "-9223372036854775808;9223372036854775807");
    FAILS("RETURN -9223372036854775808 / -1", "overflow");
    GIVES("RETURN -9223372036854775808 % -1, 7 % -1, 7 / -1, -7 / 2, -7 % 2, 7 / 0, 7 % 0", "0;0;-7;-3;-1;0;0");
    FAILS("RETURN 9223372036854775807 + 1", "overflow");
    FAILS("RETURN -9223372036854775808 - 1", "overflow");
    FAILS("RETURN 9223372036854775807 * 2", "overflow");
    FAILS("RETURN -(-9223372036854775808)", "overflow");
    FAILS("RETURN abs(-9223372036854775808)", "overflow");
    GIVES("RETURN 9007199254740993 + 0, 9007199254740993 * 3, 9007199254740993 - 2", "9007199254740993;27021597764222979;9007199254740991");
    GIVES("RETURN 9007199254740993 = 9007199254740992, 9007199254740993 > 9007199254740992", "false;true");
    GIVES("RETURN toInteger('9223372036854775807'), toInteger('-3.9'), toInteger('1e300'), toInteger('1e0')", "9223372036854775807;-3;;1");
    GIVES("RETURN 5.5 % 2, 1.0 / 3, 123456789.5 * 1, 2.0 * 3", "1.5;0.3333333333333333;123456789.5;6");
    GIVES("UNWIND [9007199254740993, 2] AS x RETURN sum(x), max(x), min(x)", "9007199254740995;9007199254740993;2");
    GIVES("CREATE (n:Big {name:'big', v:'9007199254740993', f:'0.1'}) SET n.v = n.v + 1, n.f = n.f + 0.2 RETURN n.v, n.f", "9007199254740994;0.30000000000000004");
    GIVES("RETURN 'nan' = 'NAN', 'infinity' = 'inf', left('abc', '1e30'), substring('abc', 1, '9e18'), right('abc', -5)", "false;false;abc;bc;");
    FAILS("MATCH (n:P) SET n.age = 9223372036854775807 + 1", "overflow");
    GIVES("MATCH (n:P) RETURN collect(n.age)", "[1, 2, 3]");
    cypher_destroy(cy);
    kg_destroy(kg);
    return bad ? -1 : 0;
}

/** Mistakes that can be seen without running a query are reported before its first write. */
static int test_nothing_written(void) {
    GV_KnowledgeGraph *kg;
    GV_CypherEngine *cy = setup(&kg);
    ASSERT(cy, "setup");
    int bad = 0;
    FAILS("CREATE (w:W {name:'w'}) RETURN w.name UNION MATCH (n:P) RETURN n.name, n.age", "UNION column count mismatch");
    FAILS("CREATE (w:W) RETURN w.name UNION ALL MATCH (n:P) RETURN n.name UNION MATCH (n:P) RETURN *, 1, 2", "UNION column count mismatch");
    FAILS("CREATE (w:W) WITH w CALL db.index.vector.queryNodes('nope', 3, '[1,2]') YIELD node RETURN node", "no vector index named 'nope'");
    FAILS("CREATE (w:W) WITH w CALL db.index.vector.queryNodes('ix', 0, '[1,2]') YIELD node RETURN node", "count of at least 1");
    FAILS("CREATE (w:W) WITH w CALL db.index.vector.queryNodes('ix', 3, '[1,2,3]') YIELD node RETURN node", "3 values, the index 2");
    FAILS("CREATE (w:W) RETURN w LIMIT 'x'", "LIMIT needs");
    FAILS("CREATE (w:W) RETURN w UNION DROP VECTOR INDEX nope", "no such index");
    GIVES("MATCH (w:W) RETURN count(*)", "0");
    FAILS("CREATE INDEX FOR (n:P) ON (n.age) junk", "unexpected input");
    FAILS("CREATE INDEX ON :P(age) RETURN 1", "unexpected input");
    FAILS("CREATE INDEX ON :P(age", "expected ')'");
    FAILS("CREATE INDEX FOR (n) ON (n.age)", "expected ':'");
    FAILS("CREATE VECTOR INDEX two FOR (n:P) ON (n.f) junk", "unexpected input");
    FAILS("CREATE VECTOR INDEX two FOR (n:P) ON (n.f, n.g)", "expected one property");
    FAILS("DROP VECTOR INDEX ix junk", "unexpected input");
    FAILS("MATCH (n:P)-[r:X {w: 1}]->n RETURN n", "expected '('");
    GIVES("SHOW INDEXES", "ix: P(e) vector euclidean");
    GIVES("CREATE INDEX some IF NOT EXISTS FOR (n:P) ON (n.age, n.name)", "");
    GIVES("CREATE INDEX FOR ()-[r:X]-() ON (r.w)", "");
    GIVES("CALL db.indexes()", "P(age)|P(name)|X(w)");
    FAILS("DROP INDEX ON :P(age) junk", "unexpected input");
    GIVES("DROP INDEX ON :P(age, name)", "");
    GIVES("DROP INDEX FOR ()<-[r:X]-() ON (r.w)", "");
    GIVES("CALL db.indexes()", "");
    GIVES("MATCH (n:P) RETURN n.name UNION MATCH (n:P) RETURN n.name", "a|b|c");
    FAILS("MATCH (n:P) RETURN n.name UNION MATCH (n:P) RETURN n.name LIMIT 0 - 1", "LIMIT needs");
    cypher_destroy(cy);
    kg_destroy(kg);
    return bad ? -1 : 0;
}

static int test_nulls_and_order(void) {
    GV_KnowledgeGraph *kg;
    GV_CypherEngine *cy = setup(&kg);
    ASSERT(cy, "setup");
    int bad = 0;
    GIVES("MATCH (n:P) WHERE NOT n.missing = 'x' RETURN n.name", "");
    GIVES("MATCH (n:P) WHERE NOT (n.missing = 'x' AND n.name = 'a') RETURN n.name ORDER BY n.name", "b|c");
    GIVES("MATCH (n:P) WHERE NOT (n.missing = 'x' OR n.name = 'a') RETURN n.name", "");
    GIVES("RETURN null = 1, NOT null = 1, null IS NULL, 1 = 1 OR null = 1, 1 = 2 AND null = 1, 1 = 1 XOR null = 1", ";;true;true;false;");
    GIVES("RETURN 1 IN [2, null], 1 IN [1, null], NOT 1 IN [2], null IN [], NOT null STARTS WITH 'a'", ";true;true;false;");
    GIVES("RETURN any(x IN [null, 2] WHERE x = 2), all(x IN [null, 2] WHERE x = 2), none(x IN [1, 2] WHERE x = 3), single(x IN [1, 2] WHERE x = 1)",
          "true;;true;true");
    GIVES("MATCH (n:P) WHERE none(x IN [1, 2] WHERE x = 1) RETURN n.name", "");
    GIVES("CREATE (n:F {name:'f'}) SET n.on = false WITH n MATCH (m:F) WHERE NOT m.on RETURN m.name", "f");
    static const char *const lists[] = {"['b','10','9','a','2','1x']", "['1x','2','a','9','10','b']", "['9','1x','b','2','10','a']"};
    char q[256];
    for (int i = 0; i < 3; i++) {
        snprintf(q, sizeof(q), "UNWIND %s AS x RETURN x ORDER BY x", lists[i]);
        GIVES(q, "1x|a|b|2|9|10");
        snprintf(q, sizeof(q), "UNWIND %s AS x RETURN x ORDER BY x DESC LIMIT 4", lists[i]);
        GIVES(q, "10|9|2|b");
        snprintf(q, sizeof(q), "UNWIND %s AS x RETURN min(x), max(x)", lists[i]);
        GIVES(q, "1x;10");
    }
    GIVES("UNWIND [9007199254740993, 9007199254740992, 9007199254740994] AS x RETURN x ORDER BY x", "9007199254740992|9007199254740993|9007199254740994");
#undef GIVES
#undef FAILS
    cypher_destroy(cy);
    kg_destroy(kg);
    return bad ? -1 : 0;
}

/** @brief @p head, then @p n copies of @p term, then @p tail; the caller frees it. */
static char *repeated(const char *head, const char *term, size_t n, const char *tail) {
    size_t h = strlen(head), t = strlen(term);
    char *q = malloc(h + n * t + strlen(tail) + 1);
    if (!q) return NULL;
    memcpy(q, head, h);
    for (size_t i = 0; i < n; i++) memcpy(q + h + i * t, term, t);
    strcpy(q + h + n * t, tail);
    return q;
}

/** @brief Chains near the token limit; gives NULL when every one of them has the right rows. */
static void *long_chains(void *arg) {
    static const struct { const char *head, *term; size_t n; const char *tail, *rows; } chains[] = {
        {"RETURN 1", "+1", 1900, " AS x", "1901"},
        {"RETURN 2000", "-1", 1900, " AS x", "100"},
        {"RETURN 7", "*1", 1900, " AS x", "7"},
        {"RETURN [[1,2],3]", "[0]", 1200, " AS x", ""},
        {"RETURN CASE 1", "+1", 900, " WHEN 901 THEN 'y' ELSE 'n' END AS x", "y"},
        {"MATCH (n:P) RETURN n.name AS x ORDER BY 1", "+1", 900, "", "a"},
        {"MATCH (n:P) WHERE n.age = 1", "+0", 1900, " RETURN n.name", "a"},
        {"MATCH (n:P) WHERE n.name = 'a'", " AND n.name = 'a'", 600, " RETURN n.name", "a"},
        {"MATCH (n:P) WHERE n.name = 'a'", " OR n.name = 'q'", 600, " RETURN n.name", "a"},
        {"RETURN true", " AND true", 2000, " AND null AS x", ""},
        {"RETURN true", " AND true", 2000, " AND null AND false AS x", "false"},
        {"RETURN false", " OR false", 2000, " OR null OR true AS x", "true"},
        {"RETURN true", " XOR true", 2000, " AS x", "true"}};
    int bad = 0;
    for (size_t i = 0; i < sizeof(chains) / sizeof(chains[0]); i++) {
        char *q = repeated(chains[i].head, chains[i].term, chains[i].n, chains[i].tail);
        bad |= !q || gives(arg, q, chains[i].rows);
        free(q);
    }
    return bad ? arg : NULL;
}

static int test_long_chains(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    ASSERT(cy, "engine");
    ASSERT(gives(cy, "CREATE (:P {name:'a',age:1})", "") == 0, "node");
    pthread_attr_t small;
    pthread_t t;
    void *bad = cy;
    ASSERT(pthread_attr_init(&small) == 0 && pthread_attr_setstacksize(&small, 512 * 1024) == 0, "stack size");
    ASSERT(pthread_create(&t, &small, long_chains, cy) == 0 && pthread_join(t, &bad) == 0, "thread");
    pthread_attr_destroy(&small);
    cypher_destroy(cy);
    kg_destroy(kg);
    return bad ? -1 : 0;
}

int main(void) {
    static const struct { const char *name; int (*fn)(void); } tests[] = {
        {"test_numbers", test_numbers},
        {"test_nothing_written", test_nothing_written},
        {"test_nulls_and_order", test_nulls_and_order},
        {"test_out_of_memory", test_out_of_memory},
        {"test_long_chains", test_long_chains},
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
