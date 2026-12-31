#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "features/knowledge_graph.h"
#include "features/cypher.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

static const char *cell(const GV_CypherResult *r, size_t row, size_t col) {
    return r->column_values[row * r->column_count + col];
}
static int row_with(const GV_CypherResult *r, size_t col, const char *v) {
    for (size_t i = 0; i < r->row_count; i++) if (strcmp(cell(r, i, col), v) == 0) return (int)i;
    return -1;
}
static int q(GV_CypherEngine *cy, const char *s, GV_CypherResult *r) {
    return cypher_execute(cy, s, r);
}


static void test_planner(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char qs[256];
    for (int i = 0; i < 50; i++) {
        snprintf(qs, sizeof(qs),
                 "CREATE (a:Emp {name:'e%d', code:'c%d'})-[:REPORTS]->(m:Mgr {name:'m%d', code:'k%d'})"
                 "-[:IN]->(d:Dept {name:'d%d'})", i, i, i, i % 5, i % 3);
        ASSERT(q(cy, qs, &r) == 0, "planner setup CREATE");
        cypher_free_result(&r);
    }
    ASSERT(q(cy, "CREATE INDEX FOR (e:Emp) ON (e.code)", &r) == 0, "planner CREATE INDEX code");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Emp {code:'c17'}) RETURN a.name", &r) == 0 && r.row_count == 1
           && strcmp(cell(&r,0,0),"e17")==0, "index-backed equality match");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Mgr)<-[:REPORTS]-(a:Emp {code:'c23'}) RETURN m.name", &r) == 0 && r.row_count == 1
           && strcmp(cell(&r,0,0),"m23")==0, "plan starts at indexed last node");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp)-[:REPORTS]->(m:Mgr {code:'k2'})-[:IN]->(d:Dept) RETURN a.name, d.name", &r) == 0
           && r.row_count == 10, "plan starts at indexed middle node, expands both ways");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {code:'nope'}) RETURN a.name", &r) == 0 && r.row_count == 0, "index miss -> 0 rows");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Emp {name:'e5'}) SET a.code = 'moved'", &r) == 0, "SET indexed prop");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {code:'c5'}) RETURN a.name", &r) == 0 && r.row_count == 0, "old value left the index");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {code:'moved'}) RETURN a.name", &r) == 0 && r.row_count == 1
           && strcmp(cell(&r,0,0),"e5")==0, "new value found via index");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {name:'e6'}) REMOVE a.code", &r) == 0, "REMOVE indexed prop");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {code:'c6'}) RETURN a.name", &r) == 0 && r.row_count == 0, "removed prop left the index");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {name:'e7'}) DETACH DELETE a", &r) == 0, "DELETE indexed node");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp {code:'c7'}) RETURN a.name", &r) == 0 && r.row_count == 0, "deleted node left the index");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Emp) RETURN a.name LIMIT 4", &r) == 0 && r.row_count == 4, "LIMIT pushdown row count");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp) WHERE a.name STARTS WITH 'e1' RETURN a.name LIMIT 3", &r) == 0 && r.row_count == 3
           && strncmp(cell(&r,0,0),"e1",2)==0 && strncmp(cell(&r,2,0),"e1",2)==0, "LIMIT pushdown keeps WHERE");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp) RETURN a.name SKIP 45 LIMIT 10", &r) == 0 && r.row_count == 4,
           "SKIP+LIMIT past the end (49 Emps after delete)");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp)-[:REPORTS]->(m) RETURN count(*) LIMIT 1", &r) == 0 && r.row_count == 1
           && strcmp(cell(&r,0,0),"49")==0, "aggregate is not capped by LIMIT");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Emp)-[:REPORTS]->(m)-[:IN]->(d) RETURN DISTINCT d.name LIMIT 5", &r) == 0
           && r.row_count == 3, "DISTINCT is not capped by LIMIT");
    cypher_free_result(&r);

    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_render(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char qs[160];
    const char *names[] = {"1abc", "1.0zz", "1.5xx", "2abc", "2.0aa", "1.00yy", "0zero", "-1neg"};
    for (int i = 0; i < 20; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:Fill {name:'f%d'})", i);
        ASSERT(q(cy, qs, &r) == 0, "starts filler CREATE");
        cypher_free_result(&r);
    }
    for (int i = 0; i < 8; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:P {name:'%s'})", names[i]);
        ASSERT(q(cy, qs, &r) == 0, "starts name CREATE");
        cypher_free_result(&r);
    }
    ASSERT(q(cy, "CREATE (:Person {name:'Alice', age:'1'})", &r) == 0, "starts Alice CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE (:Person {name:'Bob', age:'1.0'})", &r) == 0, "starts Bob CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE (:Person {name:'Cara', age:'10'})", &r) == 0, "starts Cara CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE INDEX FOR (p:Person) ON (p.age)", &r) == 0, "starts CREATE INDEX age");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH 1.0 RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 4 && strcmp(cell(&r,0,0),"1.00yy")==0 && strcmp(cell(&r,1,0),"1.0zz")==0
           && strcmp(cell(&r,2,0),"1.5xx")==0 && strcmp(cell(&r,3,0),"1abc")==0,
           "STARTS WITH 1.0 uses rendered prefix 1");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH 1.50 RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"1.5xx")==0, "STARTS WITH 1.50 uses rendered prefix 1.5");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH 2.0 RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"2.0aa")==0 && strcmp(cell(&r,1,0),"2abc")==0,
           "STARTS WITH 2.0 uses rendered prefix 2");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH '1.0' RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"1.00yy")==0 && strcmp(cell(&r,1,0),"1.0zz")==0,
           "STARTS WITH '1.0' keeps the string prefix");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) WHERE p.age STARTS WITH 1.0 RETURN p.name, p.age ORDER BY p.name", &r) == 0
           && r.row_count == 3 && strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,0,1),"1")==0
           && strcmp(cell(&r,1,0),"Bob")==0 && strcmp(cell(&r,1,1),"1.0")==0
           && strcmp(cell(&r,2,0),"Cara")==0 && strcmp(cell(&r,2,1),"10")==0,
           "indexed age STARTS WITH 1.0 matches 1, 1.0 and 10");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH '1' RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 4, "string STARTS WITH '1'");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH 1.00 RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 4 && strcmp(cell(&r,0,0),"1.00yy")==0 && strcmp(cell(&r,3,0),"1abc")==0,
           "STARTS WITH 1.00 uses rendered prefix 1");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH '1.00' RETURN p.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"1.00yy")==0, "STARTS WITH '1.00' keeps the string prefix");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH 0.0 RETURN p.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"0zero")==0, "STARTS WITH 0.0 uses rendered prefix 0");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH -1.0 RETURN p.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"-1neg")==0, "STARTS WITH -1.0 uses rendered prefix -1");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH 1.0 AND p.name CONTAINS 'z' RETURN p.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"1.0zz")==0, "AND keeps rendered STARTS WITH");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Person), (b:P) WHERE a.age STARTS WITH 1.0 AND b.name = '1.0zz' RETURN a.name ORDER BY a.name", &r) == 0
           && r.row_count == 3 && strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,2,0),"Cara")==0,
           "join keeps rendered STARTS WITH");
    cypher_free_result(&r);
    cypher_set_parameter(cy, "pre", "1.0");
    ASSERT(q(cy, "MATCH (p:P) WHERE p.name STARTS WITH $pre RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"1.00yy")==0 && strcmp(cell(&r,1,0),"1.0zz")==0,
           "STARTS WITH $pre keeps param text 1.0");
    cypher_free_result(&r);

    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_label(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char qs[160];
    for (int i = 0; i < 200; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:P {name:'%dabc'})", i);
        ASSERT(q(cy, qs, &r) == 0, "starts labeled P CREATE");
        cypher_free_result(&r);
    }
    for (int i = 0; i < 20; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:T {name:'%dxyz'})", i);
        ASSERT(q(cy, qs, &r) == 0, "starts labeled T CREATE");
        cypher_free_result(&r);
    }
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH '1' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"11")==0, "labeled name STARTS WITH '1' counts T only");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 1.0 RETURN t.name ORDER BY t.name", &r) == 0
           && r.row_count == 11 && strcmp(cell(&r,0,0),"10xyz")==0 && strcmp(cell(&r,10,0),"1xyz")==0,
           "labeled name STARTS WITH 1.0 uses rendered prefix 1");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_extra_label(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    GV_GraphDB *g;
    uint64_t extra, moved;
    char qs[160];
    for (int i = 0; i < 80; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:Fill {name:'f%d'})", i);
        ASSERT(q(cy, qs, &r) == 0, "starts extra-label filler CREATE");
        cypher_free_result(&r);
    }
    ASSERT(q(cy, "CREATE (:T {name:'1keep'})", &r) == 0, "starts extra-label keep CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE (:T {name:'1extra'})", &r) == 0, "starts extra-label extra CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE (:P {name:'1pmove'})", &r) == 0, "starts extra-label pmove CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE (:Hub {name:'hub'})", &r) == 0, "starts extra-label hub CREATE");
    cypher_free_result(&r);
    extra = moved = 0;
    ASSERT(q(cy, "MATCH (t:T {name:'1extra'}) RETURN id(t)", &r) == 0 && r.row_count == 1, "starts extra-label extra id");
    if (r.row_count == 1) extra = (uint64_t)strtoull(cell(&r, 0, 0), NULL, 10);
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:P {name:'1pmove'}) RETURN id(p)", &r) == 0 && r.row_count == 1, "starts extra-label pmove id");
    if (r.row_count == 1) moved = (uint64_t)strtoull(cell(&r, 0, 0), NULL, 10);
    cypher_free_result(&r);
    g = (GV_GraphDB *)kg_graph(kg);
    ASSERT(extra && graph_node_add_label(g, extra, "X") == 0, "starts extra-label add X");
    ASSERT(extra && graph_node_add_label(g, extra, "Y") == 0, "starts extra-label add Y");
    ASSERT(moved && graph_node_add_label(g, moved, "T") == 0, "starts extra-label add T");
    ASSERT(q(cy, "MATCH (t:T {name:'1extra'}) SET t.age = '1.0'", &r) == 0, "starts extra-label SET age");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE INDEX FOR (t:T) ON (t.age)", &r) == 0, "starts extra-label CREATE INDEX age");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (h:Hub {name:'hub'}), (t {name:'1extra'}) CREATE (h)-[:R]->(t)", &r) == 0,
           "starts extra-label hub relation");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (t:X) RETURN t.name", &r) == 0 && r.row_count == 1 && strcmp(cell(&r,0,0),"1extra")==0,
           "MATCH extra label X");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:X {name:'1extra'}) RETURN t.name", &r) == 0 && r.row_count == 0,
           "checked extra-label inline name drops");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:X) WHERE t.name = '1extra' RETURN t.name", &r) == 0 && r.row_count == 0,
           "checked extra-label equality drops");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:T:X) RETURN t.name", &r) == 0 && r.row_count == 0, "checked T:X drops extra label");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:X:Y) RETURN t.name", &r) == 0 && r.row_count == 0, "checked X:Y drops extra labels");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (:Hub)-[:R]->(t:X) RETURN t.name", &r) == 0 && r.row_count == 0,
           "checked hop onto extra label drops");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (h:Hub) WHERE EXISTS { MATCH (h)-[:R]->(t:X) } RETURN h.name", &r) == 0 && r.row_count == 0,
           "EXISTS hop onto extra label drops");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t {name:'1extra'}) WITH t MATCH (t:X) RETURN t.name", &r) == 0 && r.row_count == 0,
           "WITH then checked extra label drops");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:X) WHERE t.name STARTS WITH '1' RETURN t.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"1extra")==0, "extra-label name STARTS WITH");
    cypher_free_result(&r);
    ASSERT(q(cy, "OPTIONAL MATCH (t:X) WHERE t.name STARTS WITH '1' RETURN t.name", &r) == 0
           && r.row_count == 1 && cell(&r,0,0) && strcmp(cell(&r,0,0),"1extra")==0,
           "OPTIONAL MATCH extra-label name STARTS WITH");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH '1' RETURN t.name ORDER BY t.name", &r) == 0
           && r.row_count == 3 && strcmp(cell(&r,0,0),"1extra")==0 && strcmp(cell(&r,1,0),"1keep")==0
           && strcmp(cell(&r,2,0),"1pmove")==0, "added-label name STARTS WITH keeps pmove");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:X) WHERE t.age STARTS WITH '1' RETURN t.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"1extra")==0, "extra-label age STARTS WITH '1'");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:X) WHERE t.age STARTS WITH 1.0 RETURN t.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"1extra")==0, "extra-label age STARTS WITH 1.0");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_label_nonsel(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char qs[160];
    for (int i = 0; i < 40; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:P {name:'p%d'})", i);
        ASSERT(q(cy, qs, &r) == 0, "starts nonsel P CREATE");
        cypher_free_result(&r);
    }
    for (int i = 0; i < 30; i++) {
        snprintf(qs, sizeof(qs), "CREATE (:T {name:'t%d'})", i);
        ASSERT(q(cy, qs, &r) == 0, "starts nonsel T CREATE");
        cypher_free_result(&r);
    }
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"30")==0, "non-selective labeled STARTS WITH 't'");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't1' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"11")==0, "selective labeled STARTS WITH 't1'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_stride_miss(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char sample[1000];
    memset(sample, 0, sizeof sample);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) sample[s * 1000 / 32] = 1;
    for (int i = 0; i < 1000; i++) {
        snprintf(name, sizeof(name), sample[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
    }
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"968")==0, "stride-miss labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_dual32_miss(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[1000];
    int kept = 0, off = 1000 / 64;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) hide[s * 1000 / 32] = 1;
    for (int s = 0; s < 32; s++) hide[(s * 1000 / 32 + off) % 1000] = 1;
    for (int i = 0; i < 1000; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "dual 32-slot miss labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_fewhits_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[1000];
    int kept = 0, keep_hits = 6, seen = 0;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) {
        int at = s * 1000 / 32;
        if (seen++ >= keep_hits) hide[at] = 1;
    }
    for (int i = 0; i < 1000; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "few-hit broad labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_secondfew_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, keep_hits = 6, off = 2000 / 64, nT = 2000;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) hide[s * nT / 32] = 1;
    for (int s = keep_hits; s < 32; s++) hide[(s * nT / 32 + off) % nT] = 1;
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "second-sample few-hit broad labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_seqhidden_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, keep_hits = 6, off = 2000 / 64, nT = 2000;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) hide[s * nT / 32] = 1;
    for (int i = 0; i < 32; i++) hide[i] = 1;
    for (int s = keep_hits; s < 32; s++) hide[(s * nT / 32 + off) % nT] = 1;
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "sequential-hidden broad labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_seqhidden64_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, keep_hits = 6, off = 2000 / 64, nT = 2000;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) hide[s * nT / 32] = 1;
    for (int i = 0; i < 64; i++) hide[i] = 1;
    for (int s = keep_hits; s < 32; s++) hide[(s * nT / 32 + off) % nT] = 1;
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "64-slot sequential-hidden broad labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static int starts_slot_of(int i, int n, int sample, int off) {
    for (int s = 0; s < sample; s++)
        if (i == (s * n / sample + off) % n) return s;
    return -1;
}

static void test_starts_hideall_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, keep_second = 6, nT = 2000;
    int off32 = nT / 64, off96 = nT / 192;
    if (!off32) off32 = 1;
    if (!off96) off96 = 1;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int i = 0; i < nT; i++) {
        int first = starts_slot_of(i, nT, 32, 0);
        int second = starts_slot_of(i, nT, 32, off32);
        int wide = starts_slot_of(i, nT, 96, off96);
        if (i < 64 || first >= 0 || wide >= 0 || (second >= 0 && second >= keep_second))
            hide[i] = 1;
    }
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "hide-all sampled broad labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_twochar_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, keep_second = 6, nT = 2000;
    int off = nT / 64;
    if (!off) off = 1;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int i = 0; i < nT; i++) {
        int first = starts_slot_of(i, nT, 32, 0);
        int second = starts_slot_of(i, nT, 32, off);
        if (first >= 0 || (second >= 0 && second >= keep_second))
            hide[i] = 1;
    }
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "za%d" : "ta%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 'ta' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "two-character broad labeled STARTS WITH 'ta'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_threechar_broad(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, nT = 2000;
    int off = nT / 64;
    if (!off) off = 1;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int i = 0; i < nT; i++) {
        int first = starts_slot_of(i, nT, 32, 0);
        int second = starts_slot_of(i, nT, 32, off);
        if (first >= 0 || second >= 0)
            hide[i] = 1;
    }
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "ztaa%d" : "taa%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 'taa' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "three-character broad labeled STARTS WITH 'taa'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_taa_head(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[2000];
    int kept = 0, nT = 2000;
    int off = nT / 64;
    if (!off) off = 1;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int i = 0; i < nT; i++) {
        int first = starts_slot_of(i, nT, 32, 0);
        int second = starts_slot_of(i, nT, 32, off);
        if (first >= 0 || second >= 0)
            hide[i] = 1;
    }
    for (int i = 0; i < nT; i++) {
        snprintf(name, sizeof(name), hide[i] ? "tzz%d" : "taa%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 'taa' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "taa-head broad labeled STARTS WITH 'taa'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_t99(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int i = 0; i < 1000; i++) {
        snprintf(name, sizeof(name), "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
    }
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't99' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"11")==0, "selective labeled STARTS WITH 't99'");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't1' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"111")==0, "selective labeled STARTS WITH 't1'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_dual_miss(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    unsigned char hide[1000];
    int kept = 0, off = 1000 / 64;
    memset(hide, 0, sizeof hide);
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int s = 0; s < 32; s++) hide[s * 1000 / 32] = 1;
    for (int s = 0; s < 8; s++) hide[(s * 1000 / 8 + off) % 1000] = 1;
    for (int i = 0; i < 1000; i++) {
        snprintf(name, sizeof(name), hide[i] ? "z%d" : "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
        if (!hide[i]) kept++;
    }
    snprintf(name, sizeof(name), "%d", kept);
    ASSERT(q(cy, "MATCH (t:T) WHERE t.name STARTS WITH 't' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0), name)==0, "dual-sample miss labeled STARTS WITH 't'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

static void test_starts_unlabeled(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;
    char name[32];
    for (int i = 0; i < 20000; i++) {
        snprintf(name, sizeof(name), "p%d", i);
        kg_add_entity(kg, name, "P", NULL, 0);
    }
    for (int i = 0; i < 1000; i++) {
        snprintf(name, sizeof(name), "t%d", i);
        kg_add_entity(kg, name, "T", NULL, 0);
    }
    ASSERT(q(cy, "MATCH (n) WHERE n.name STARTS WITH 'p' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"20000")==0, "unlabeled STARTS WITH 'p'");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (n) WHERE n.name STARTS WITH '' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"21000")==0, "unlabeled STARTS WITH ''");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (n:P) WHERE n.name STARTS WITH 'p' RETURN count(*)", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"20000")==0, "labeled STARTS WITH 'p'");
    cypher_free_result(&r);
    cypher_destroy(cy);
    kg_destroy(kg);
}

int main(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    GV_CypherEngine *cy = cypher_create(kg);
    GV_CypherResult r;

    ASSERT(q(cy, "CREATE (a:Person {name:'Alice', age:'30'})-[:KNOWS]->(b:Person {name:'Bob', age:'25'})"
               "-[:KNOWS]->(c:Person {name:'Carol', age:'35'})", &r) == 0, "multi-hop CREATE");
    ASSERT(r.nodes_created == 3 && r.relationships_created == 2, "3 nodes + 2 rels created");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a {name:'Alice'}) CREATE (a)-[:WORKS_AT]->(acme:Company {name:'Acme'})", &r) == 0,
           "CREATE after MATCH");
    ASSERT(r.nodes_created == 1 && r.relationships_created == 1, "reused Alice, created Acme+rel");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN a.name, b.name, c.name", &r) == 0, "multi-hop MATCH");
    ASSERT(r.row_count == 1 && strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,0,1),"Bob")==0
           && strcmp(cell(&r,0,2),"Carol")==0, "A-KNOWS->B-KNOWS->C");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) WHERE p.age > '28' RETURN p.name ORDER BY p.name", &r) == 0, "WHERE numeric");
    ASSERT(r.row_count == 2 && strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,1,0),"Carol")==0,
           "age>28 -> Alice,Carol (numeric-aware)");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) WHERE p.age > 28 RETURN p.name ORDER BY p.name", &r) == 0, "WHERE numeric literal");
    ASSERT(r.row_count == 2 && strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,1,0),"Carol")==0,
           "age>28 (unquoted literal) -> Alice,Carol");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Bob'}) WHERE p.age > 9 RETURN p.name", &r) == 0, "numeric trap setup");
    ASSERT(r.row_count == 1, "25 > 9 numerically (would fail lexically)");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) WHERE p.name = 'Alice' OR p.name = 'Bob' RETURN p.name", &r) == 0, "WHERE OR");
    ASSERT(r.row_count == 2, "OR -> 2 rows");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) WHERE p.name CONTAINS 'o' RETURN p.name ORDER BY p.name", &r) == 0, "WHERE CONTAINS");
    ASSERT(r.row_count == 2 && row_with(&r,0,"Bob")>=0 && row_with(&r,0,"Carol")>=0, "CONTAINS 'o' -> Bob,Carol");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) RETURN count(*)", &r) == 0, "count(*)");
    ASSERT(r.row_count == 1 && strcmp(cell(&r,0,0),"3")==0, "3 persons");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a)-[:KNOWS]->(b) RETURN a.name, count(*) ORDER BY a.name", &r) == 0, "grouped count");
    ASSERT(r.column_count==2 && r.row_count == 2, "2 groups (Alice, Bob)");
    ASSERT(strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,0,1),"1")==0, "Alice:1");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a)-[:KNOWS]->(b) RETURN collect(b.name)", &r) == 0, "collect");
    ASSERT(r.row_count == 1 && strstr(cell(&r,0,0),"Bob") && strstr(cell(&r,0,0),"Carol"), "collect has Bob,Carol");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a)-[r]->(b) RETURN a.name", &r) == 0, "all outgoing");
    ASSERT(r.row_count == 3, "3 outgoing edges (Alice x2, Bob x1)");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a)-[r]->(b) RETURN DISTINCT a.name", &r) == 0, "DISTINCT");
    ASSERT(r.row_count == 2, "DISTINCT a.name -> 2");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name ORDER BY p.age DESC LIMIT 1", &r) == 0, "order desc limit");
    ASSERT(r.row_count == 1 && strcmp(cell(&r,0,0),"Carol")==0, "oldest = Carol");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name ORDER BY p.age SKIP 1 LIMIT 1", &r) == 0, "order skip limit");
    ASSERT(r.row_count == 1 && strcmp(cell(&r,0,0),"Alice")==0, "skip Bob(25) -> Alice(30)");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a)-[r:KNOWS]->(b) RETURN type(r) AS rel, b.name AS who ORDER BY who", &r) == 0, "alias + type");
    ASSERT(r.column_count==2 && strcmp(r.column_names[0],"rel")==0 && strcmp(r.column_names[1],"who")==0, "aliases named");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p {name:'Bob'}) SET p.age = '26'", &r) == 0, "SET"); cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p {name:'Bob'}) RETURN p.age", &r) == 0, "read after SET");
    ASSERT(r.row_count == 1 && strcmp(cell(&r,0,0),"26")==0, "Bob.age = 26 after SET");
    cypher_free_result(&r);

    ASSERT(q(cy, "MERGE (x:Person {name:'Alice'})", &r) == 0 && r.nodes_created == 0, "MERGE existing -> no create");
    cypher_free_result(&r);
    ASSERT(q(cy, "MERGE (z:Person {name:'Zed'})", &r) == 0 && r.nodes_created == 1, "MERGE new -> create");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p {name:'Zed'}) DELETE p", &r) == 0, "DELETE"); cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p {name:'Zed'}) RETURN p.name", &r) == 0 && r.row_count == 0, "Zed gone after DELETE");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Carol'}) OPTIONAL MATCH (p)-[:KNOWS]->(x) RETURN p.name, x.name", &r) == 0,
           "OPTIONAL MATCH");
    ASSERT(r.row_count == 1 && strcmp(cell(&r,0,0),"Carol")==0 && strcmp(cell(&r,0,1),"")==0,
           "Carol kept, x unbound (empty)");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (n) RETURN n.name", &r) == 0, "unlabeled MATCH");
    ASSERT(r.row_count == 4, "4 nodes total (Alice,Bob,Carol,Acme)");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (c:Person {name:'Carol'})<-[:KNOWS]-(x) RETURN x.name ORDER BY x.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"Bob")==0, "reverse <-[:KNOWS]- Carol -> Bob");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (b:Person {name:'Bob'})-[:KNOWS]-(x) RETURN x.name ORDER BY x.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"Alice")==0 && strcmp(cell(&r,1,0),"Carol")==0,
           "undirected -[:KNOWS]- Bob -> Alice,Carol");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (c {name:'Carol'})<-[:KNOWS]-(b)<-[:KNOWS]-(a) RETURN a.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"Alice")==0, "reverse 2-hop -> Alice");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a {name:'Alice'})-[:KNOWS*1..2]->(x) RETURN x.name ORDER BY x.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"Bob")==0 && strcmp(cell(&r,1,0),"Carol")==0,
           "varlen *1..2 Alice -> Bob,Carol");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a {name:'Alice'})-[:KNOWS*2]->(x) RETURN x.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"Carol")==0, "varlen *2 -> Carol");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'})-[:KNOWS]->(b) RETURN *", &r) == 0 && r.column_count >= 2,
           "RETURN * returns bound vars");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) WHERE p.name IN ['Alice','Carol'] RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 2, "IN list -> 2");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) WHERE p.age IS NOT NULL RETURN count(*)", &r) == 0
           && strcmp(cell(&r,0,0),"3")==0, "IS NOT NULL age -> 3 persons");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) WHERE p.city IS NULL RETURN count(*)", &r) == 0
           && strcmp(cell(&r,0,0),"3")==0, "IS NULL city -> all 3 (none have city)");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN toUpper(p.name)", &r) == 0
           && strcmp(cell(&r,0,0),"ALICE")==0, "toUpper");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN p.age + 5 AS a", &r) == 0
           && strcmp(cell(&r,0,0),"35")==0, "arithmetic p.age+5");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN 2 + 3 * 4", &r) == 0
           && strcmp(cell(&r,0,0),"14")==0, "arithmetic precedence");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) WHERE p.name='Alice' RETURN CASE WHEN p.age > '28' THEN 'old' ELSE 'young' END", &r) == 0
           && strcmp(cell(&r,0,0),"old")==0, "generic CASE");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN CASE p.name WHEN 'Alice' THEN 'A' ELSE '?' END", &r) == 0
           && strcmp(cell(&r,0,0),"A")==0, "simple CASE");
    cypher_free_result(&r);

    ASSERT(q(cy, "UNWIND ['x','y','z'] AS v RETURN v ORDER BY v", &r) == 0 && r.row_count == 3
           && strcmp(cell(&r,0,0),"x")==0, "UNWIND list -> 3 rows");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['1','2','3'] AS n RETURN sum(n)", &r) == 0 && strcmp(cell(&r,0,0),"6")==0,
           "UNWIND + sum -> 6");
    cypher_free_result(&r);

    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN replace('hello','l','L')", &r) == 0
           && strcmp(cell(&r,0,0),"heLLo")==0, "replace");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN reverse('abc')", &r) == 0
           && strcmp(cell(&r,0,0),"cba")==0, "reverse");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN left('hello',2)", &r) == 0
           && strcmp(cell(&r,0,0),"he")==0, "left");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN right('hello',2)", &r) == 0
           && strcmp(cell(&r,0,0),"lo")==0, "right");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN toBoolean('true')", &r) == 0
           && strcmp(cell(&r,0,0),"true")==0, "toBoolean");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN pow(2,10)", &r) == 0
           && strncmp(cell(&r,0,0),"1024",4)==0, "pow");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN size(split('a,b,c',','))", &r) == 0
           && strcmp(cell(&r,0,0),"3")==0, "split+size");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN sin(0)", &r) == 0
           && strncmp(cell(&r,0,0),"0",1)==0, "sin(0)=0");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN cos(0)", &r) == 0
           && strncmp(cell(&r,0,0),"1",1)==0, "cos(0)=1");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN degrees(pi())", &r) == 0
           && strncmp(cell(&r,0,0),"180",3)==0, "degrees(pi)=180");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND ['x'] AS v RETURN atan2(1,1)", &r) == 0
           && strncmp(cell(&r,0,0),"0.785",5)==0, "atan2(1,1)=pi/4");
    cypher_free_result(&r);

    ASSERT(q(cy, "CREATE (:Measure {v:'10'}),(:Measure {v:'20'}),(:Measure {v:'30'})", &r) == 0, "create Measure nodes");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) RETURN stDevP(m.v)", &r) == 0
           && r.row_count == 1 && strncmp(cell(&r,0,0),"8.16",4)==0, "stDevP({10,20,30}) ~= 8.16");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) RETURN stDev(m.v)", &r) == 0
           && r.row_count == 1 && strncmp(cell(&r,0,0),"10",2)==0, "stDev({10,20,30}) = 10");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) WITH stDevP(m.v) AS s RETURN s", &r) == 0
           && r.row_count == 1 && strncmp(cell(&r,0,0),"8.16",4)==0, "WITH stDevP ~= 8.16");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) RETURN percentileCont(m.v, 0.5)", &r) == 0
           && r.row_count == 1 && strncmp(cell(&r,0,0),"20",2)==0, "percentileCont(0.5)=20");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) RETURN percentileDisc(m.v, 0)", &r) == 0
           && strncmp(cell(&r,0,0),"10",2)==0, "percentileDisc(0)=10");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) RETURN percentileDisc(m.v, 1)", &r) == 0
           && strncmp(cell(&r,0,0),"30",2)==0, "percentileDisc(1)=30");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Measure) WITH percentileCont(m.v, 0.5) AS p RETURN p", &r) == 0
           && r.row_count == 1 && strncmp(cell(&r,0,0),"20",2)==0, "WITH percentileCont(0.5)=20");
    cypher_free_result(&r);

    ASSERT(q(cy, "UNWIND [1] AS z RETURN any(x IN [1,2,3] WHERE x > 2)", &r) == 0
           && strcmp(cell(&r,0,0),"true")==0, "any(x>2)=true");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND [1] AS z RETURN all(x IN [1,2,3] WHERE x > 1)", &r) == 0
           && strcmp(cell(&r,0,0),"false")==0, "all(x>1)=false");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND [1] AS z RETURN none(x IN [1,2,3] WHERE x > 5)", &r) == 0
           && strcmp(cell(&r,0,0),"true")==0, "none(x>5)=true");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND [1] AS z RETURN single(x IN [1,2,3] WHERE x = 2)", &r) == 0
           && strcmp(cell(&r,0,0),"true")==0, "single(x=2)=true");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND [1] AS z RETURN single(x IN [1,2,3] WHERE x > 1)", &r) == 0
           && strcmp(cell(&r,0,0),"false")==0, "single(x>1)=false (two match)");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND [1] AS z RETURN reduce(s = 0, x IN [1,2,3,4] | s + x)", &r) == 0
           && strncmp(cell(&r,0,0),"10",2)==0, "reduce sum = 10");
    cypher_free_result(&r);
    ASSERT(q(cy, "UNWIND [1] AS z RETURN reduce(p = 1, x IN [1,2,3,4] | p * x)", &r) == 0
           && strncmp(cell(&r,0,0),"24",2)==0, "reduce product = 24");
    cypher_free_result(&r);

    ASSERT(q(cy, "CREATE (va:Vec {name:'va', emb:'[1,0,0]'})-[:LINK]->(vb:Vec {name:'vb', emb:'[0,1,0]'})"
                 "-[:LINK]->(vc:Vec {name:'vc', emb:'[0.9,0.1,0]'})", &r) == 0, "create vec chain");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (v:Vec {name:'va'}) RETURN vector_distance(v.emb, '[1,0,0]')", &r) == 0
           && strncmp(cell(&r,0,0),"0",1)==0, "vector_distance(self)=0");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (v:Vec) WHERE vector_distance(v.emb, '[1,0,0]') < 0.5 RETURN v.name ORDER BY v.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"va")==0 && strcmp(cell(&r,1,0),"vc")==0,
           "WHERE vector_distance < 0.5 -> va,vc (not vb)");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (v:Vec {name:'va'}) RETURN vector_distance_cosine(v.emb, '[2,0,0]')", &r) == 0
           && strncmp(cell(&r,0,0),"0",1)==0, "cosine of parallel vectors = 0");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Vec {name:'va'})-[:LINK*1..2]->(x) WHERE vector_distance(x.emb, '[1,0,0]') < 0.5 "
                 "RETURN x.name ORDER BY x.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"vc")==0,
           "varlen path + vector predicate -> only vc");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'}) WITH a MATCH (a)-[:KNOWS]->(b) RETURN b.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"Bob")==0, "WITH pass-through var");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) WITH toUpper(p.name) AS u RETURN u", &r) == 0
           && strcmp(cell(&r,0,0),"ALICE")==0, "WITH computed alias carried to RETURN");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Carol'}) REMOVE p.age", &r) == 0, "REMOVE p.age");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Carol'}) WHERE p.age IS NULL RETURN p.name", &r) == 0
           && r.row_count == 1, "Carol.age removed -> IS NULL");
    cypher_free_result(&r);

    ASSERT(q(cy, "MERGE (m:Marker {name:'M'}) ON CREATE SET m.state = 'new'", &r) == 0, "MERGE ON CREATE");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Marker {name:'M'}) RETURN m.state", &r) == 0 && strcmp(cell(&r,0,0),"new")==0,
           "ON CREATE SET applied");
    cypher_free_result(&r);
    ASSERT(q(cy, "MERGE (m:Marker {name:'M'}) ON MATCH SET m.state = 'seen'", &r) == 0, "MERGE ON MATCH");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (m:Marker {name:'M'}) RETURN m.state", &r) == 0 && strcmp(cell(&r,0,0),"seen")==0,
           "ON MATCH SET applied");
    cypher_free_result(&r);

    cypher_set_parameter(cy, "who", "Alice");
    ASSERT(q(cy, "MATCH (p:Person {name:$who}) RETURN p.name", &r) == 0 && r.row_count == 1
           && strcmp(cell(&r,0,0),"Alice")==0, "$param in pattern");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person) WHERE EXISTS((p)-[:KNOWS]->()) RETURN p.name ORDER BY p.name", &r) == 0
           && r.row_count == 2 && strcmp(cell(&r,0,0),"Alice")==0, "EXISTS -> Alice,Bob");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN range(1,3)", &r) == 0
           && strcmp(cell(&r,0,0),"[1, 2, 3]")==0, "range()");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN [x IN range(1,5) WHERE x > '3' | x * 2]", &r) == 0
           && strcmp(cell(&r,0,0),"[8, 10]")==0, "list comprehension");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN [1,2,3][2]", &r) == 0
           && strcmp(cell(&r,0,0),"3")==0, "list index");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN {a:'1', b:'2'}['b']", &r) == 0
           && strcmp(cell(&r,0,0),"2")==0, "map index");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'}) RETURN [(a)-[:KNOWS]->(x) | x.name] AS f", &r) == 0
           && strstr(cell(&r,0,0),"Bob"), "pattern comprehension");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a)-[:KNOWS]->(b) WITH a, count(*) AS c WHERE c > '0' RETURN count(*)", &r) == 0,
           "aggregating WITH + post-filter");
    cypher_free_result(&r);

    ASSERT(q(cy, "CALL db.labels()", &r) == 0 && r.column_count == 1
           && strcmp(r.column_names[0],"label")==0, "CALL db.labels()");
    cypher_free_result(&r);

    ASSERT(q(cy, "FOREACH (x IN ['a','b'] | CREATE (:Tag {name: x}))", &r) == 0, "FOREACH create");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (t:Tag) RETURN count(*)", &r) == 0 && strcmp(cell(&r,0,0),"2")==0, "FOREACH made 2 Tags");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH pth = (a:Person {name:'Alice'})-[:KNOWS]->(b) RETURN length(pth)", &r) == 0
           && strcmp(cell(&r,0,0),"1")==0, "path variable length");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'}), (b:Person {name:'Bob'}) "
                 "CREATE (a)-[:RATED {score:'5', note:'great'}]->(b)", &r) == 0, "CREATE rel with props");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'})-[r:RATED]->(b) RETURN r.score, r.note", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"5")==0 && strcmp(cell(&r,0,1),"great")==0,
           "read rel props r.score, r.note");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a)-[r:RATED {score:'5'}]->(b) RETURN a.name, b.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"Alice")==0, "inline rel-prop filter matches");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a)-[r:RATED {score:'1'}]->(b) RETURN a.name", &r) == 0 && r.row_count == 0,
           "inline rel-prop filter excludes");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'})-[r:RATED]->(b) SET r.score = '9'", &r) == 0, "SET rel prop");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH ()-[r:RATED]->() RETURN r.score", &r) == 0 && strcmp(cell(&r,0,0),"9")==0,
           "rel prop updated to 9");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH ()-[r:RATED]->() RETURN type(r)", &r) == 0 && strcmp(cell(&r,0,0),"RATED")==0,
           "type(r) still works");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Bob'}) SET p.age = '25'", &r) == 0, "reset Bob age");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Bob'}) SET p.age = p.age + '10'", &r) == 0, "computed SET p.age+10");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Bob'}) RETURN p.age", &r) == 0 && strcmp(cell(&r,0,0),"35")==0,
           "Bob age 25 -> 35 via expression");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Bob'}) SET p.label = toUpper(p.name)", &r) == 0, "computed SET with function");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Bob'}) RETURN p.label", &r) == 0 && strcmp(cell(&r,0,0),"BOB")==0,
           "SET p.label = toUpper(name)");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (a:Person {name:'Alice'})-[r:KNOWS|RATED]->(b) RETURN b.name ORDER BY b.name", &r) == 0
           && r.row_count == 2, "alternation KNOWS|RATED -> 2 edges");
    cypher_free_result(&r);

    ASSERT(q(cy, "CREATE (:Person:Person {name:'Zed'})", &r) == 0, "create multi-label node");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (n:Person:Person {name:'Zed'}) RETURN n.name", &r) == 0
           && r.row_count == 1 && strcmp(cell(&r,0,0),"Zed")==0, "multi-label match (all labels)");
    cypher_free_result(&r);

    {
        GV_CypherResult r2;
        ASSERT(q(cy, "MATCH (p:Person) WITH labels(p) AS l RETURN count(*)", &r2) == 0, "count persons");
        long persons = atol(cell(&r2, 0, 0));
        cypher_free_result(&r2);
        ASSERT(persons > 1, "more than one Person exists");
        ASSERT(q(cy, "MATCH (p:Person) WITH DISTINCT labels(p) AS l RETURN count(*)", &r2) == 0,
               "WITH DISTINCT label");
        ASSERT(r2.row_count == 1 && strcmp(cell(&r2,0,0),"1")==0, "DISTINCT label collapses to 1 group");
        cypher_free_result(&r2);
    }

    #define A "MATCH (p:Person {name:'Alice'}) RETURN "
    ASSERT(q(cy, A "7/2 AS x", &r) == 0 && strcmp(cell(&r,0,0),"3")==0, "integer division 7/2 -> 3");
    cypher_free_result(&r);
    ASSERT(q(cy, A "7.0/2 AS x", &r) == 0 && strcmp(cell(&r,0,0),"3.5")==0, "float division 7.0/2 -> 3.5");
    cypher_free_result(&r);
    ASSERT(q(cy, A "7 % 3 AS x", &r) == 0 && strcmp(cell(&r,0,0),"1")==0, "modulo 7 % 3 -> 1");
    cypher_free_result(&r);
    ASSERT(q(cy, A "2 + 3 * 4 AS x", &r) == 0 && strcmp(cell(&r,0,0),"14")==0, "integer 2+3*4 -> 14");
    cypher_free_result(&r);
    ASSERT(q(cy, A "true AS x", &r) == 0 && strcmp(cell(&r,0,0),"true")==0, "boolean literal true");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) WHERE null IS NULL RETURN p.name", &r) == 0
           && r.row_count == 1, "null literal IS NULL");
    cypher_free_result(&r);
    ASSERT(q(cy, A "coalesce(null, 'fallback') AS x", &r) == 0 && strcmp(cell(&r,0,0),"fallback")==0, "coalesce skips null");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) WHERE p.age > null RETURN p.name", &r) == 0
           && r.row_count == 0, "comparison with null -> no rows");
    cypher_free_result(&r);
    ASSERT(q(cy, A "toInteger('3.7') AS x", &r) == 0 && strcmp(cell(&r,0,0),"3")==0, "toInteger('3.7') -> 3");
    cypher_free_result(&r);
    ASSERT(q(cy, A "toString(42) AS x", &r) == 0 && strcmp(cell(&r,0,0),"42")==0, "toString(42) -> '42'");
    cypher_free_result(&r);
    ASSERT(q(cy, A "toFloat('3') / 2 AS x", &r) == 0 && strcmp(cell(&r,0,0),"1.5")==0, "toFloat('3')/2 -> 1.5");
    cypher_free_result(&r);
    ASSERT(q(cy, A "(CASE WHEN true THEN 10 ELSE 0 END) / 4 AS x", &r) == 0
           && strcmp(cell(&r,0,0),"2")==0, "typed CASE integer division");
    cypher_free_result(&r);
    ASSERT(q(cy, A "CASE size([x IN [1,2,3] WHERE x > 1 | x]) WHEN 2 THEN 'filtered' ELSE 'unfiltered' END AS x", &r) == 0
           && strcmp(cell(&r,0,0),"filtered")==0, "simple CASE keeps list-comprehension WHERE");
    cypher_free_result(&r);
    ASSERT(q(cy, A "CASE (CASE WHEN true THEN 'a' ELSE 'b' END) WHEN 'a' THEN 'nested' ELSE 'lost' END AS x", &r) == 0
           && strcmp(cell(&r,0,0),"nested")==0, "simple CASE keeps nested CASE subject");
    cypher_free_result(&r);
    #undef A
    GV_CypherResult rall;
    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name", &rall) == 0 && rall.row_count > 0, "person rows exist");
    ASSERT(q(cy, "MATCH (p:Person) WHERE true RETURN p.name", &r) == 0
           && r.row_count == rall.row_count, "WHERE true keeps all rows");
    cypher_free_result(&r);
    cypher_free_result(&rall);
    ASSERT(q(cy, "MATCH (p:Person) WHERE false RETURN p.name", &r) == 0
           && r.row_count == 0, "WHERE false drops all rows");
    cypher_free_result(&r);

    GV_CypherResult rbase;
    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name", &rbase) == 0 && rbase.row_count > 0, "person baseline rows exist");
    size_t np = rbase.row_count;
    cypher_free_result(&rbase);

    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name UNION MATCH (p:Person) RETURN p.name", &r) == 0
           && r.row_count == np, "UNION dedups to baseline persons");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name UNION ALL MATCH (p:Person) RETURN p.name", &r) == 0
           && r.row_count == 2 * np, "UNION ALL keeps all rows");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person) RETURN p.name UNION MATCH (p:Person) RETURN p.name, p.age", &r) == -1
           && strlen(cypher_last_error(cy)) > 0, "UNION column count mismatch errors");

    ASSERT(q(cy, "CALL { MATCH (p:Person) RETURN p.name }", &r) == 0
           && r.row_count == np && r.column_count == 1, "CALL { subquery } returns baseline rows");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN timestamp() AS t", &r) == 0
           && atoll(cell(&r,0,0)) > 0, "timestamp() > 0");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN date('2020-01-02') AS d", &r) == 0
           && strcmp(cell(&r,0,0),"2020-01-02")==0, "date('2020-01-02') echoes ISO date");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN datetime('2020-01-02T03:04:05') AS d", &r) == 0
           && strcmp(cell(&r,0,0),"2020-01-02T03:04:05")==0, "datetime(iso) echoes ISO datetime");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (p:Person {name:'Alice'}) RETURN date() AS d", &r) == 0
           && strlen(cell(&r,0,0))==10, "date() -> YYYY-MM-DD (10 chars)");
    cypher_free_result(&r);

    ASSERT(q(cy, "CREATE INDEX ON :Person(name)", &r) == 0, "CREATE INDEX legacy form");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE INDEX FOR (p:Person) ON (p.age)", &r) == 0, "CREATE INDEX descriptor form");
    cypher_free_result(&r);
    ASSERT(q(cy, "CREATE INDEX ON :Person(name)", &r) == 0, "CREATE INDEX idempotent");
    cypher_free_result(&r);
    ASSERT(q(cy, "SHOW INDEXES", &r) == 0 && r.row_count == 2, "SHOW INDEXES lists 2");
    ASSERT(row_with(&r,0,"Person(name)") >= 0 && row_with(&r,0,"Person(age)") >= 0, "both indexes present");
    cypher_free_result(&r);
    ASSERT(q(cy, "CALL db.indexes()", &r) == 0 && r.row_count == 2, "CALL db.indexes -> 2");
    cypher_free_result(&r);
    ASSERT(q(cy, "DROP INDEX ON :Person(name)", &r) == 0, "DROP INDEX");
    cypher_free_result(&r);
    ASSERT(q(cy, "SHOW INDEXES", &r) == 0 && r.row_count == 1 && row_with(&r,0,"Person(age)") >= 0, "1 index after drop");
    cypher_free_result(&r);

    {
        char name[32];
        for (int i = 0; i < 300; i++) {
            snprintf(name, sizeof(name), "bulk%03d", i);
            kg_add_entity(kg, name, "Bulk", NULL, 0);
        }
        char longa[1200], longb[1200];
        memset(longa, 'x', sizeof(longa) - 2); longa[sizeof(longa) - 2] = 'a'; longa[sizeof(longa) - 1] = 0;
        memset(longb, 'x', sizeof(longb) - 2); longb[sizeof(longb) - 2] = 'b'; longb[sizeof(longb) - 1] = 0;
        kg_add_entity(kg, longa, "Long", NULL, 0);
        kg_add_entity(kg, longb, "Long", NULL, 0);
    }
    ASSERT(q(cy, "MATCH (n:Bulk) RETURN n.name", &r) == 0 && r.row_count == 300, "MATCH returns all 300 nodes");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (n:Bulk) RETURN n.name ORDER BY n.name DESC LIMIT 3", &r) == 0 && r.row_count == 3
           && strcmp(cell(&r,0,0),"bulk299")==0 && strcmp(cell(&r,2,0),"bulk297")==0, "ORDER BY DESC LIMIT top-k");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (n:Long) RETURN n.name, count(*)", &r) == 0 && r.row_count == 2,
           "GROUP BY keys longer than 1024 bytes stay distinct");
    cypher_free_result(&r);
    ASSERT(q(cy, "MATCH (n:Long) WITH n.name AS k, count(*) AS c RETURN k, c", &r) == 0 && r.row_count == 2,
           "WITH grouping keys longer than 1024 bytes stay distinct");
    cypher_free_result(&r);

    ASSERT(q(cy, "MATCH (n:Person RETURN n.name", &r) == -1 && strlen(cypher_last_error(cy)) > 0, "syntax error");

    cypher_destroy(cy);
    kg_destroy(kg);
    test_planner();
    test_starts_render();
    test_starts_label();
    test_starts_extra_label();
    test_starts_label_nonsel();
    test_starts_stride_miss();
    test_starts_dual_miss();
    test_starts_dual32_miss();
    test_starts_fewhits_broad();
    test_starts_secondfew_broad();
    test_starts_seqhidden_broad();
    test_starts_seqhidden64_broad();
    test_starts_hideall_broad();
    test_starts_twochar_broad();
    test_starts_threechar_broad();
    test_starts_taa_head();
    test_starts_t99();
    test_starts_unlabeled();
    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL CYPHER TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
