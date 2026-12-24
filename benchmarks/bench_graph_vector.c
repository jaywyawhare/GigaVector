/**
 * Nearest matches of a graph pattern: with a vector index, and by measuring every match.
 * bench_graph_vector [docs=100000] [dim=128]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "features/cypher.h"
#include "features/knowledge_graph.h"
#include "bench_util.h"

static uint64_t g_rng = 88172645463325252ULL;
static uint64_t rnd(void) { return bench_xorshift64(&g_rng); }
static double unit(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
#define CENTRES 200
static float *g_centre;

/** A point near one of the centres, as text. */
static void vec_text(char *out, size_t cap, size_t dim) {
    const float *c = g_centre + rnd() % CENTRES * dim;
    size_t n = 0;
    for (size_t i = 0; i < dim; i++) n += (size_t)snprintf(out + n, cap - n, "%s%.4f", i ? "," : "", (double)c[i] + (unit() + unit() - 1) * 0.8);
}

/** Runs the pattern for a set of query vectors; the k distances of each go to @p dist. */
static double run(GV_CypherEngine *cy, const char *q, char **vec, size_t nq, double *dist, size_t k, double *p99) {
    double lat[256];
    for (size_t i = 0; i < nq; i++) {
        GV_CypherResult r;
        cypher_set_parameter(cy, "q", vec[i]);
        double t = now_ms();
        if (cypher_execute(cy, q, &r) != 0) { printf("%s\n", cypher_last_error(cy)); exit(1); }
        lat[i] = now_ms() - t;
        for (size_t j = 0; j < k; j++) dist[i * k + j] = j < r.row_count ? atof(r.column_values[j * r.column_count + 1]) : -1;
        cypher_free_result(&r);
    }
    qsort(lat, nq, sizeof *lat, cmp_double);
    *p99 = lat[nq * 99 / 100];
    return lat[nq / 2];
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? (size_t)atol(argv[1]) : 100000, dim = argc > 2 ? (size_t)atol(argv[2]) : 128, k = 10, nq = 100, few = 20;
    static const struct { const char *name, *text; } queries[] = {
        {"label", "MATCH (d:Doc) RETURN d.name, vector_distance(d.v, $q) AS s ORDER BY s LIMIT 10"},
        {"one author", "MATCH (a:Author {name:'a7'})-[:WROTE]->(d:Doc) RETURN d.name, vector_distance(d.v, $q) AS s ORDER BY s LIMIT 10"},
        {"topic, 1%", "MATCH (d:Doc)-[:ON]->(t:Topic {name:'t1'}) RETURN d.name, vector_distance(d.v, $q) AS s ORDER BY s LIMIT 10"},
        {"topic, 10%", "MATCH (d:Doc)-[:ON]->(t:Topic {name:'t10'}) RETURN d.name, vector_distance(d.v, $q) AS s ORDER BY s LIMIT 10"},
        {"topic, 50%", "MATCH (d:Doc)-[:ON]->(t:Topic {name:'t50'}) RETURN d.name, vector_distance(d.v, $q) AS s ORDER BY s LIMIT 10"},
        {"year, 5%", "MATCH (d:Doc) WHERE d.year < 5 RETURN d.name, vector_distance(d.v, $q) AS s ORDER BY s LIMIT 10"},
        {"hits, then hop", "CALL db.index.vector.queryNodes('i', 10, $q) YIELD node, distance MATCH (a:Author)-[:WROTE]->(node) RETURN a.name, distance"},
    };
    GV_KnowledgeGraph *kg = kg_create(NULL);
    char t[64], *v = (char *)malloc(dim * 16 + 16), *vec[100];
    g_centre = (float *)malloc(CENTRES * dim * sizeof(float));
    for (size_t i = 0; i < CENTRES * dim; i++) g_centre[i] = (float)(unit() * 2 - 1);
    static uint64_t author[1000];
    uint64_t topic[3];
    static const int share[] = {1, 10, 50};
    for (size_t i = 0; i < 1000; i++) { snprintf(t, sizeof t, "a%zu", i); author[i] = kg_add_entity(kg, t, "Author", NULL, 0); }
    for (size_t i = 0; i < 3; i++) { snprintf(t, sizeof t, "t%d", share[i]); topic[i] = kg_add_entity(kg, t, "Topic", NULL, 0); }
    for (size_t i = 0; i < n; i++) {
        snprintf(t, sizeof t, "d%zu", i);
        uint64_t d = kg_add_entity(kg, t, "Doc", NULL, 0);
        vec_text(v, dim * 16 + 16, dim);
        snprintf(t, sizeof t, "%d", (int)(rnd() % 100));
        if (!d || kg_set_entity_prop(kg, d, "v", v) != 0 || kg_set_entity_prop(kg, d, "year", t) != 0) return 1;
        kg_add_relation(kg, author[rnd() % 1000], "WROTE", d, 1.0f);
        for (int s = 0; s < 3; s++) if ((int)(rnd() % 100) < share[s]) kg_add_relation(kg, d, "ON", topic[s], 1.0f);
    }
    for (size_t i = 0; i < nq; i++) { vec_text(v, dim * 16 + 16, dim); vec[i] = strdup(v); }

    GV_CypherEngine *cy = cypher_create(kg);
    size_t nqs = sizeof queries / sizeof *queries;
    double p99, exact[8] = {0}, *truth = (double *)malloc(nqs * few * k * sizeof(double)), *got = (double *)malloc(nq * k * sizeof(double));
    for (size_t q = 0; q + 1 < nqs; q++) exact[q] = run(cy, queries[q].text, vec, few, truth + q * few * k, k, &p99);
    double t0 = now_ms();
    if (kg_create_vector_index(kg, "i", "Doc", "v", GV_DISTANCE_EUCLIDEAN, dim) != 0) return 1;
    printf("%zu docs, dim %zu, index built in %.0f ms\n", n, dim, now_ms() - t0);
    for (size_t q = 0; q < nqs; q++) {
        double p50 = run(cy, queries[q].text, vec, nq, got, k, &p99);
        const double *want = truth + (q + 1 < nqs ? q : 0) * few * k;
        size_t hit = 0, all = 0;
        for (size_t i = 0; i < few; i++)
            for (size_t j = 0; j < k; j++) {
                if (want[i * k + j] < 0) continue;
                all++;
                hit += got[i * k + j] >= 0 && got[i * k + j] <= want[i * k + k - 1] * (1 + 1e-5);
            }
        printf("%-15s every match %9.3f ms  index p50 %8.3f ms  p99 %8.3f ms  recall %.3f\n", queries[q].name, exact[q], p50, p99,
               (double)hit / (double)all);
    }
    t0 = now_ms();
    for (size_t i = 0; i < 1000; i++) if (kg_set_entity_prop(kg, 1004 + rnd() % n, "v", vec[i % nq]) != 0) return 1;
    printf("replace a vector %.3f ms\n", (now_ms() - t0) / 1000);
    cypher_destroy(cy);
    kg_destroy(kg);
    return 0;
}
