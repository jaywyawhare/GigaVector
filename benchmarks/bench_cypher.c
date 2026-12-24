/**
 * @file bench_cypher.c
 * @brief Cypher latency on a random graph of people: bench_cypher [PEOPLE] [KNOWS_PER_PERSON].
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "features/cypher.h"
#include "features/knowledge_graph.h"
#include "bench_util.h"

static uint64_t g_seed = 88172645463325252ULL;

static uint64_t rnd(void) { return bench_xorshift64(&g_seed) >> 8; }

/** @brief FNV hash of all cells, summed over rows so that row order does not matter. */
static uint64_t digest(const GV_CypherResult *r) {
    uint64_t sum = 0;
    for (size_t i = 0; i < r->row_count; i++) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t c = 0; c < r->column_count; c++)
            for (const char *p = r->column_values[i * r->column_count + c]; *p; p++) h = (h ^ (uint8_t)*p) * 1099511628211ULL;
        sum += h;
    }
    return sum;
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? strtoull(argv[1], NULL, 10) : 100000, deg = argc > 2 ? strtoull(argv[2], NULL, 10) : 5;
    static const struct { const char *name, *text; } queries[] = {
        {"count label", "MATCH (p:Person) RETURN count(*)"},
        {"filter count", "MATCH (p:Person) WHERE p.age > 60 RETURN count(*)"},
        {"filter project", "MATCH (p:Person) WHERE p.age > 60 AND p.city = 'c7' RETURN p.name, p.age"},
        {"group count", "MATCH (p:Person) RETURN p.city, count(*)"},
        {"group avg", "MATCH (p:Person) RETURN p.city, avg(p.age)"},
        {"top 10", "MATCH (p:Person) RETURN p.name, p.age ORDER BY p.age DESC, p.name LIMIT 10"},
        {"expand count", "MATCH (p:Person)-[:KNOWS]->(q) RETURN count(*)"},
        {"expand filter", "MATCH (p:Person)-[:KNOWS]->(q) WHERE p.age > 60 AND q.age < 30 RETURN count(*)"},
        {"point 1 hop", "MATCH (p:Person {name:'p77'})-[:KNOWS]->(q) RETURN q.name"},
        {"point 3 hop", "MATCH (p:Person {name:'p77'})-[:KNOWS]->(a)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN count(*)"},
        {"var length 4", "MATCH (p:Person {name:'p77'})-[:KNOWS*1..4]->(q) RETURN count(*)"},
        {"limit 10", "MATCH (p:Person)-[:KNOWS]->(q) RETURN p.name, q.name LIMIT 10"},
    };
    GV_KnowledgeGraph *kg = kg_create(NULL);
    char a[32], b[32];
    double t0 = now_ms();
    for (size_t i = 0; i < n; i++) {
        snprintf(a, sizeof a, "p%zu", i);
        uint64_t id = kg_add_entity(kg, a, "Person", NULL, 0);
        snprintf(a, sizeof a, "%d", (int)(rnd() % 80));
        snprintf(b, sizeof b, "c%d", (int)(rnd() % 100));
        if (!id || kg_set_entity_prop(kg, id, "age", a) != 0 || kg_set_entity_prop(kg, id, "city", b) != 0) return 1;
    }
    for (size_t i = 0; i < n * deg; i++)
        if (!kg_add_relation(kg, i / deg + 1, i % 5 == 4 ? "LIKES" : "KNOWS", rnd() % n + 1, 1.0f)) return 1;
    printf("build %zu people, %zu relations: %.0f ms\n", n, n * deg, now_ms() - t0);

    GV_CypherEngine *cy = cypher_create(kg);
    for (size_t q = 0; q < sizeof queries / sizeof *queries; q++) {
        double lat[1000], first = 0;
        size_t runs = 0, rows = 0;
        uint64_t check = 0;
        double begin = now_ms();
        while (runs < 5 || (runs < 1000 && now_ms() - begin < 1000)) {
            GV_CypherResult r;
            double t = now_ms();
            if (cypher_execute(cy, queries[q].text, &r) != 0) {
                printf("%s: %s\n", queries[q].name, cypher_last_error(cy));
                return 1;
            }
            lat[runs++] = now_ms() - t;
            if (runs == 1) first = lat[0];
            rows = r.row_count;
            check = digest(&r);
            cypher_free_result(&r);
        }
        qsort(lat, runs, sizeof *lat, cmp_double);
        printf("%-15s p50 %10.3f ms  p99 %10.3f ms  first %10.3f ms  rows %7zu  check %016llx\n", queries[q].name,
               lat[runs / 2], lat[runs * 99 / 100], first, rows, (unsigned long long)check);
    }
    cypher_destroy(cy);
    kg_destroy(kg);
    return 0;
}
