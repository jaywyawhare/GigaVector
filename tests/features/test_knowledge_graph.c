#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#include "features/knowledge_graph.h"
#include "search/distance.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

#define DIM 4

static void make_embedding(float *out, float base) {
    for (int i = 0; i < DIM; i++)
        out[i] = base + (float)i * 0.1f;
}

static int test_create_destroy(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    ASSERT(kg != NULL, "create with NULL config");
    kg_destroy(kg);

    GV_KGConfig cfg;
    kg_config_init(&cfg);
    ASSERT(cfg.entity_bucket_count == 4096, "default entity buckets");
    ASSERT(cfg.embedding_dimension == 128, "default embedding dim");

    cfg.embedding_dimension = DIM;
    cfg.entity_bucket_count = 64;
    kg = kg_create(&cfg);
    ASSERT(kg != NULL, "create with custom config");
    kg_destroy(kg);

    kg_destroy(NULL);
    return 0;
}

static int test_add_get_entities(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb1[DIM]; make_embedding(emb1, 1.0f);
    float emb2[DIM]; make_embedding(emb2, 2.0f);

    uint64_t e1 = kg_add_entity(kg, "Alice", "Person", emb1, DIM);
    ASSERT(e1 > 0, "add entity Alice");
    uint64_t e2 = kg_add_entity(kg, "Bob", "Person", emb2, DIM);
    ASSERT(e2 > 0, "add entity Bob");
    uint64_t e3 = kg_add_entity(kg, "Anthropic", "Company", NULL, 0);
    ASSERT(e3 > 0, "add entity without embedding");

    const GV_KGEntity *ent = kg_get_entity(kg, e1);
    ASSERT(ent != NULL, "get entity Alice");
    ASSERT(strcmp(ent->name, "Alice") == 0, "entity name");
    ASSERT(strcmp(ent->type, "Person") == 0, "entity type");
    ASSERT(ent->dimension == DIM, "entity dimension");

    ASSERT(kg_get_entity(kg, 99999) == NULL, "get nonexistent");

    kg_destroy(kg);
    return 0;
}

static int test_entity_properties(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t e = kg_add_entity(kg, "Alice", "Person", NULL, 0);

    ASSERT(kg_set_entity_prop(kg, e, "email", "alice@test.com") == 0, "set prop");
    const char *val = kg_get_entity_prop(kg, e, "email");
    ASSERT(val != NULL && strcmp(val, "alice@test.com") == 0, "get prop");
    ASSERT(kg_get_entity_prop(kg, e, "missing") == NULL, "missing prop");

    kg_destroy(kg);
    return 0;
}

static int test_find_entities(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    kg_add_entity(kg, "Alice", "Person", NULL, 0);
    kg_add_entity(kg, "Bob", "Person", NULL, 0);
    kg_add_entity(kg, "Anthropic", "Company", NULL, 0);
    kg_add_entity(kg, "Alice", "Duplicate", NULL, 0);

    uint64_t ids[10];
    int n = kg_find_entities_by_type(kg, "Person", ids, 10);
    ASSERT(n == 2, "2 Person entities");

    n = kg_find_entities_by_name(kg, "Alice", ids, 10);
    ASSERT(n == 2, "2 entities named Alice");

    n = kg_find_entities_by_type(kg, "Unknown", ids, 10);
    ASSERT(n == 0, "0 Unknown type");

    kg_destroy(kg);
    return 0;
}

static int test_remove_entity(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t e1 = kg_add_entity(kg, "Alice", "Person", NULL, 0);
    uint64_t e2 = kg_add_entity(kg, "Bob", "Person", NULL, 0);
    kg_add_relation(kg, e1, "knows", e2, 1.0f);

    GV_KGStats stats;
    kg_get_stats(kg, &stats);
    ASSERT(stats.entity_count == 2, "2 entities before remove");
    ASSERT(stats.relation_count == 1, "1 relation before remove");

    ASSERT(kg_remove_entity(kg, e1) == 0, "remove entity");
    kg_get_stats(kg, &stats);
    ASSERT(stats.entity_count == 1, "1 entity after remove");
    ASSERT(stats.relation_count == 0, "0 relations after cascade");

    kg_destroy(kg);
    return 0;
}

static int test_relations(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t e1 = kg_add_entity(kg, "Alice", "Person", NULL, 0);
    uint64_t e2 = kg_add_entity(kg, "Bob", "Person", NULL, 0);
    uint64_t e3 = kg_add_entity(kg, "Anthropic", "Company", NULL, 0);

    uint64_t r1 = kg_add_relation(kg, e1, "works_at", e3, 1.0f);
    ASSERT(r1 > 0, "add relation 1");
    uint64_t r2 = kg_add_relation(kg, e2, "works_at", e3, 0.9f);
    ASSERT(r2 > 0, "add relation 2");
    uint64_t r3 = kg_add_relation(kg, e1, "knows", e2, 0.8f);
    ASSERT(r3 > 0, "add relation 3");

    const GV_KGRelation *rel = kg_get_relation(kg, r1);
    ASSERT(rel != NULL, "get relation");
    ASSERT(rel->subject_id == e1, "relation subject");
    ASSERT(rel->object_id == e3, "relation object");
    ASSERT(strcmp(rel->predicate, "works_at") == 0, "relation predicate");

    ASSERT(kg_remove_relation(kg, r3) == 0, "remove relation");
    ASSERT(kg_get_relation(kg, r3) == NULL, "removed relation gone");

    kg_destroy(kg);
    return 0;
}

static int test_relation_with_props(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t alice = kg_add_entity(kg, "Alice", "Person", NULL, 0);
    uint64_t company = kg_add_entity(kg, "Anthropic", "Company", NULL, 0);

    GV_KGPropKV props[] = {
        {"chunk_id", "doc_abc:0042"},
        {"source",   "wiki"},
        {NULL,       "skipped"},
    };
    uint64_t rid = kg_add_relation_with_props(kg, alice, "works_at", company,
                                              1.0f, props, 3);
    ASSERT(rid > 0, "add relation with props");

    GV_KGTriple tri[4];
    int n = kg_query_triples_by_chunk(kg, "doc_abc:0042", tri, 4);
    ASSERT(n >= 1, "relation findable by chunk_id facet");
    kg_free_triples(tri, (size_t)n);

    const GV_KGRelation *rel = kg_get_relation(kg, rid);
    ASSERT(rel != NULL, "get relation");
    int seen_chunk = 0, seen_source = 0, count = 0;
    for (GV_KGProp *p = rel->properties; p; p = p->next) {
        count++;
        if (strcmp(p->key, "chunk_id") == 0) {
            char *v = gv_prop_to_string(p->value);
            seen_chunk = v && strcmp(v, "doc_abc:0042") == 0;
            gv_free(v);
        } else if (strcmp(p->key, "source") == 0) {
            char *v = gv_prop_to_string(p->value);
            seen_source = v && strcmp(v, "wiki") == 0;
            gv_free(v);
        }
    }
    ASSERT(seen_chunk, "chunk_id prop stored");
    ASSERT(seen_source, "source prop stored");
    ASSERT(count == 2, "NULL-key prop was skipped");

    uint64_t rid2 = kg_add_relation_with_props(kg, alice, "knows", company,
                                               0.5f, NULL, 0);
    ASSERT(rid2 > 0, "add relation with no props");

    kg_destroy(kg);
    return 0;
}

static int test_triple_queries(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t alice = kg_add_entity(kg, "Alice", "Person", NULL, 0);
    uint64_t bob = kg_add_entity(kg, "Bob", "Person", NULL, 0);
    uint64_t company = kg_add_entity(kg, "Anthropic", "Company", NULL, 0);

    kg_add_relation(kg, alice, "works_at", company, 1.0f);
    kg_add_relation(kg, bob, "works_at", company, 0.9f);
    kg_add_relation(kg, alice, "knows", bob, 0.8f);

    GV_KGTriple triples[10];

    int n = kg_query_triples(kg, NULL, "works_at", NULL, triples, 10);
    ASSERT(n == 2, "2 works_at triples");
    kg_free_triples(triples, n);

    n = kg_query_triples(kg, &alice, NULL, NULL, triples, 10);
    ASSERT(n == 2, "Alice has 2 outgoing triples");
    kg_free_triples(triples, n);

    n = kg_query_triples(kg, NULL, NULL, &company, triples, 10);
    ASSERT(n == 2, "Company has 2 incoming triples");
    kg_free_triples(triples, n);

    n = kg_query_triples(kg, &alice, "knows", NULL, triples, 10);
    ASSERT(n == 1, "Alice knows 1 entity");
    ASSERT(strcmp(triples[0].object_name, "Bob") == 0, "Alice knows Bob");
    kg_free_triples(triples, n);

    n = kg_query_triples(kg, NULL, NULL, NULL, triples, 10);
    ASSERT(n == 3, "3 total triples");
    kg_free_triples(triples, n);

    kg_destroy(kg);
    return 0;
}

static int test_semantic_search(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.9f, 0.1f, 0.0f, 0.0f};
    float emb3[DIM] = {0.0f, 0.0f, 1.0f, 0.0f};

    kg_add_entity(kg, "Alice", "Person", emb1, DIM);
    kg_add_entity(kg, "Bob", "Person", emb2, DIM);
    kg_add_entity(kg, "Anthropic", "Company", emb3, DIM);

    float query[DIM] = {0.95f, 0.05f, 0.0f, 0.0f};
    GV_KGSearchResult results[3];
    int n = kg_search_similar(kg, query, DIM, 3, results);
    ASSERT(n >= 2, "search returns at least 2 results");
    ASSERT(results[0].similarity > 0.9f, "top result high similarity");
    kg_free_search_results(results, n);

    kg_destroy(kg);
    return 0;
}

static int test_hybrid_search(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.9f, 0.1f, 0.0f, 0.0f};
    float emb3[DIM] = {0.8f, 0.2f, 0.0f, 0.0f};

    uint64_t alice = kg_add_entity(kg, "Alice", "Person", emb1, DIM);
    uint64_t bob = kg_add_entity(kg, "Bob", "Person", emb2, DIM);
    uint64_t company = kg_add_entity(kg, "Acme", "Company", emb3, DIM);

    kg_add_relation(kg, alice, "works_at", company, 1.0f);
    kg_add_relation(kg, bob, "works_at", company, 1.0f);

    float query[DIM] = {0.95f, 0.05f, 0.0f, 0.0f};
    GV_KGSearchResult results[5];

    int n = kg_hybrid_search(kg, query, DIM, "Person", NULL, 5, results);
    ASSERT(n == 2, "hybrid: 2 Person results");
    for (int i = 0; i < n; i++) {
        ASSERT(strcmp(results[i].type, "Person") == 0, "hybrid result is Person");
    }
    kg_free_search_results(results, n);

    n = kg_hybrid_search(kg, query, DIM, NULL, "works_at", 5, results);
    ASSERT(n >= 2, "hybrid: entities with works_at predicate");
    kg_free_search_results(results, n);

    kg_destroy(kg);
    return 0;
}

static int test_entity_resolution(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    cfg.similarity_threshold = 0.9f;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    uint64_t alice = kg_add_entity(kg, "Alice", "Person", emb, DIM);

    int resolved = kg_resolve_entity(kg, "Alice", "Person", emb, DIM);
    ASSERT((uint64_t)resolved == alice, "resolved to existing Alice");

    float emb2[DIM] = {0.0f, 1.0f, 0.0f, 0.0f};
    int resolved2 = kg_resolve_entity(kg, "Bob", "Person", emb2, DIM);
    ASSERT(resolved2 > 0 && (uint64_t)resolved2 != alice, "resolved to new entity");

    kg_destroy(kg);
    return 0;
}

static int test_merge_entities(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t e1 = kg_add_entity(kg, "Alice", "Person", NULL, 0);
    uint64_t e2 = kg_add_entity(kg, "Alice Smith", "Person", NULL, 0);
    uint64_t e3 = kg_add_entity(kg, "Bob", "Person", NULL, 0);

    kg_add_relation(kg, e2, "knows", e3, 1.0f);
    kg_set_entity_prop(kg, e2, "email", "alice@test.com");

    ASSERT(kg_merge_entities(kg, e1, e2) == 0, "merge entities");

    ASSERT(kg_get_entity(kg, e2) == NULL, "merged entity removed");

    const char *email = kg_get_entity_prop(kg, e1, "email");
    ASSERT(email != NULL && strcmp(email, "alice@test.com") == 0, "merged prop transferred");

    kg_destroy(kg);
    return 0;
}

static int test_link_prediction(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float emb2[DIM] = {0.9f, 0.1f, 0.0f, 0.0f};
    float emb3[DIM] = {0.0f, 0.0f, 1.0f, 0.0f};

    uint64_t e1 = kg_add_entity(kg, "Alice", "Person", emb1, DIM);
    uint64_t e2 = kg_add_entity(kg, "Bob", "Person", emb2, DIM);
    kg_add_entity(kg, "Charlie", "Person", emb3, DIM);

    kg_add_relation(kg, e1, "knows", e2, 1.0f);

    GV_KGLinkPrediction preds[5];
    int n = kg_predict_links(kg, e1, 5, preds);
    ASSERT(n >= 0, "link prediction returns >= 0");

    kg_destroy(kg);
    return 0;
}

static int test_traversal(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t a = kg_add_entity(kg, "A", "Node", NULL, 0);
    uint64_t b = kg_add_entity(kg, "B", "Node", NULL, 0);
    uint64_t c = kg_add_entity(kg, "C", "Node", NULL, 0);
    uint64_t d = kg_add_entity(kg, "D", "Node", NULL, 0);

    kg_add_relation(kg, a, "link", b, 1.0f);
    kg_add_relation(kg, b, "link", c, 1.0f);
    kg_add_relation(kg, c, "link", d, 1.0f);

    uint64_t nbrs[10];
    int n = kg_get_neighbors(kg, b, nbrs, 10);
    ASSERT(n >= 2, "b has >= 2 neighbors (a and c)");

    uint64_t visited[10];
    n = kg_traverse(kg, a, 10, visited, 10);
    ASSERT(n == 4, "traverse reaches all 4 entities");

    uint64_t path[10];
    n = kg_shortest_path(kg, a, d, path, 10);
    ASSERT(n >= 3, "path a->b->c->d has >= 3 nodes");
    ASSERT(path[0] == a, "path starts at a");
    ASSERT(path[n - 1] == d, "path ends at d");

    kg_destroy(kg);
    return 0;
}

static int test_subgraph(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t a = kg_add_entity(kg, "A", "N", NULL, 0);
    uint64_t b = kg_add_entity(kg, "B", "N", NULL, 0);
    uint64_t c = kg_add_entity(kg, "C", "N", NULL, 0);
    uint64_t d = kg_add_entity(kg, "D", "N", NULL, 0);

    kg_add_relation(kg, a, "r", b, 1.0f);
    kg_add_relation(kg, b, "r", c, 1.0f);
    kg_add_relation(kg, c, "r", d, 1.0f);

    GV_KGSubgraph sg;
    ASSERT(kg_extract_subgraph(kg, a, 1, &sg) == 0, "extract subgraph radius 1");
    ASSERT(sg.entity_count == 2, "subgraph has 2 entities (a,b)");
    ASSERT(sg.relation_count >= 1, "subgraph has >= 1 relation");
    kg_free_subgraph(&sg);

    ASSERT(kg_extract_subgraph(kg, a, 3, &sg) == 0, "extract subgraph radius 3");
    ASSERT(sg.entity_count == 4, "subgraph has all 4 entities");
    kg_free_subgraph(&sg);

    kg_destroy(kg);
    return 0;
}

static int test_analytics(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    uint64_t a = kg_add_entity(kg, "A", "TypeA", emb, DIM);
    uint64_t b = kg_add_entity(kg, "B", "TypeA", NULL, 0);
    uint64_t c = kg_add_entity(kg, "C", "TypeB", NULL, 0);

    kg_add_relation(kg, a, "pred1", b, 1.0f);
    kg_add_relation(kg, a, "pred2", c, 1.0f);
    kg_add_relation(kg, b, "pred1", c, 1.0f);

    GV_KGStats stats;
    ASSERT(kg_get_stats(kg, &stats) == 0, "get stats");
    ASSERT(stats.entity_count == 3, "3 entities");
    ASSERT(stats.relation_count == 3, "3 relations");
    ASSERT(stats.type_count == 2, "2 distinct types");
    ASSERT(stats.predicate_count == 2, "2 distinct predicates");
    ASSERT(stats.embedding_count == 1, "1 entity with embedding");

    float cent = kg_entity_centrality(kg, a);
    ASSERT(cent > 0.0f, "a has positive centrality");

    char *types[5];
    int nt = kg_get_entity_types(kg, types, 5);
    ASSERT(nt == 2, "2 entity types");
    for (int i = 0; i < nt; i++) gv_free(types[i]);

    char *preds[5];
    int np = kg_get_predicates(kg, preds, 5);
    ASSERT(np == 2, "2 predicates");
    for (int i = 0; i < np; i++) gv_free(preds[i]);

    kg_destroy(kg);
    return 0;
}

static int test_save_load(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_gv_kg", ".gvkg") == 0,
           "make temp path");

    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);

    float emb[DIM] = {1.0f, 0.5f, 0.0f, 0.0f};
    uint64_t e1 = kg_add_entity(kg, "Alice", "Person", emb, DIM);
    uint64_t e2 = kg_add_entity(kg, "Bob", "Person", NULL, 0);
    kg_set_entity_prop(kg, e1, "email", "alice@test.com");
    kg_add_relation(kg, e1, "knows", e2, 0.8f);

    ASSERT(kg_save(kg, path) == 0, "save KG");
    kg_destroy(kg);

    GV_KnowledgeGraph *kg2 = kg_load(path);
    ASSERT(kg2 != NULL, "load KG");

    GV_KGStats stats;
    kg_get_stats(kg2, &stats);
    ASSERT(stats.entity_count == 2, "loaded entity count");
    ASSERT(stats.relation_count == 1, "loaded relation count");

    const GV_KGEntity *ent = kg_get_entity(kg2, e1);
    ASSERT(ent != NULL, "loaded entity exists");
    ASSERT(strcmp(ent->name, "Alice") == 0, "loaded entity name");
    ASSERT(ent->dimension == DIM, "loaded entity embedding dim");

    const char *email = kg_get_entity_prop(kg2, e1, "email");
    ASSERT(email != NULL && strcmp(email, "alice@test.com") == 0, "loaded entity prop");

    GV_KGTriple triples[5];
    int n = kg_query_triples(kg2, NULL, "knows", NULL, triples, 5);
    ASSERT(n == 1, "loaded triple query works");
    kg_free_triples(triples, n);

    kg_destroy(kg2);
    unlink(path);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestEntry;

static int test_table_growth(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = 0;
    cfg.entity_bucket_count = 8;
    cfg.relation_bucket_count = 8;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    ASSERT(kg != NULL, "create small-bucket kg");

    enum { N = 600 };
    uint64_t ids[N];
    char name[32];
    for (int i = 0; i < N; i++) {
        snprintf(name, sizeof(name), "node%d", i);
        ids[i] = kg_add_entity(kg, name, i % 2 ? "Odd" : "Even", NULL, 0);
        ASSERT(ids[i] != 0, "add entity past initial bucket count");
    }
    for (int i = 0; i + 1 < N; i++)
        ASSERT(kg_add_relation(kg, ids[i], "next", ids[i + 1], 1.0f) != 0, "chain relation");

    for (int i = 0; i < N; i++) {
        const GV_KGEntity *e = kg_get_entity(kg, ids[i]);
        snprintf(name, sizeof(name), "node%d", i);
        ASSERT(e != NULL && strcmp(e->name, name) == 0, "entity reachable after rehash");
    }
    uint64_t found[N];
    ASSERT(kg_find_entities_by_name(kg, "node599", found, N) == 1 && found[0] == ids[N - 1],
           "name index survives rehash");
    ASSERT(kg_find_entities_by_type(kg, "Odd", found, N) == N / 2, "type index survives rehash");
    ASSERT(kg_resolve_entity_id(kg, "node300", "Even", NULL, 0) == ids[300], "resolve uses name index");

    uint64_t path[N];
    ASSERT(kg_shortest_path(kg, ids[0], ids[N - 1], path, N) == N, "shortest path over long chain");
    ASSERT(path[0] == ids[0] && path[N - 1] == ids[N - 1] && path[N / 2] == ids[N / 2], "path order");
    ASSERT(kg_traverse(kg, ids[0], N, found, N) == N, "traverse visits every node once");

    GV_KGSubgraph sub;
    ASSERT(kg_extract_subgraph(kg, ids[0], 3, &sub) == 0, "subgraph");
    ASSERT(sub.entity_count == 4 && sub.relation_count == 3, "radius-3 subgraph on a chain");
    kg_free_subgraph(&sub);

    kg_destroy(kg);
    return 0;
}

static int test_copy_api(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = DIM;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    float emb[DIM]; make_embedding(emb, 1.0f);
    uint64_t a = kg_add_entity(kg, "Alice", "Person", emb, DIM);
    uint64_t b = kg_add_entity(kg, "Bob", "Person", NULL, 0);
    ASSERT(kg_set_entity_prop(kg, a, "email", "alice@test.com") == 0, "copy: set prop");
    uint64_t r = kg_add_relation(kg, a, "knows", b, 0.5f);
    ASSERT(r > 0 && kg_set_relation_prop(kg, r, "since", "2020") == 0, "copy: relation + prop");

    GV_KGEntity e;
    ASSERT(kg_get_entity_copy(kg, a, &e) == 0, "entity copy ok");
    ASSERT(kg_remove_entity(kg, a) == 0, "remove after copy");
    ASSERT(e.entity_id == a && strcmp(e.name, "Alice") == 0 && strcmp(e.type, "Person") == 0,
           "copy survives removal");
    ASSERT(e.embedding && e.dimension == DIM && fabsf(e.embedding[1] - emb[1]) < 1e-6f, "embedding copied");
    int found = 0;
    for (GV_KGProp *p = e.properties; p; p = p->next)
        if (strcmp(p->key, "email") == 0 && strcmp(p->value.as.s, "alice@test.com") == 0) found = 1;
    ASSERT(found, "properties copied");
    kg_entity_free_copy(&e);
    ASSERT(e.name == NULL && e.properties == NULL, "free_copy zeroes");
    ASSERT(kg_get_entity_copy(kg, a, &e) == -1, "removed entity copy fails");

    uint64_t c = kg_add_entity(kg, "Carol", "Person", NULL, 0);
    r = kg_add_relation(kg, b, "knows", c, 0.25f);
    ASSERT(kg_set_relation_prop(kg, r, "since", "2021") == 0, "relation prop");
    GV_KGRelation rel;
    ASSERT(kg_get_relation_copy(kg, r, &rel) == 0, "relation copy ok");
    ASSERT(kg_remove_relation(kg, r) == 0, "remove relation after copy");
    ASSERT(rel.subject_id == b && rel.object_id == c && strcmp(rel.predicate, "knows") == 0 &&
           rel.weight == 0.25f && rel.properties != NULL, "relation copy survives removal");
    kg_relation_free_copy(&rel);

    char *v = kg_get_entity_prop_copy(kg, b, "name");
    ASSERT(v && strcmp(v, "Bob") == 0, "prop copy");
    gv_free(v);
    ASSERT(kg_get_entity_prop_copy(kg, b, "missing") == NULL, "missing prop copy");
    kg_destroy(kg);
    return 0;
}

static int test_spreading_activation_cycle(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    uint64_t a = kg_add_entity(kg, "A", "T", NULL, 0);
    uint64_t b = kg_add_entity(kg, "B", "T", NULL, 0);
    uint64_t c = kg_add_entity(kg, "C", "T", NULL, 0);
    uint64_t d = kg_add_entity(kg, "D", "T", NULL, 0);
    kg_add_relation(kg, a, "rel", b, 1.0f);
    kg_add_relation(kg, b, "rel", a, 1.0f);
    kg_add_relation(kg, b, "rel", c, 1.0f);
    kg_add_relation(kg, c, "rel", d, 1.0f);

    GV_KGActivation out[4];
    int n = kg_spreading_activation(kg, &a, 1, 5, 1.0f, out, 4);
    ASSERT(n == 4, "all four entities activated despite the A<->B cycle");
    float act[4] = {0};
    for (int i = 0; i < n; i++) {
        if (out[i].entity_id == a) act[0] = out[i].activation;
        if (out[i].entity_id == b) act[1] = out[i].activation;
        if (out[i].entity_id == c) act[2] = out[i].activation;
        if (out[i].entity_id == d) act[3] = out[i].activation;
    }
    ASSERT(fabsf(act[0] - 1.0f) < 1e-5f, "seed keeps activation 1");
    ASSERT(fabsf(act[1] - 0.7f) < 1e-5f, "B = 0.7");
    ASSERT(fabsf(act[2] - 0.49f) < 1e-5f, "C = 0.49");
    ASSERT(fabsf(act[3] - 0.343f) < 1e-5f, "D = 0.343 at depth 3");

    n = kg_spreading_activation(kg, &a, 1, 1, 1.0f, out, 4);
    ASSERT(n == 2, "depth 1 reaches only B");
    kg_destroy(kg);
    return 0;
}

/** @brief Duplicate search reports the pairs and similarities that comparing every two entities gives, in that order. */
static int test_duplicates_match_all_pairs(void) {
    enum { N = 400, D = 64 };
    static float v[N][D];
    static GV_KGLinkPrediction out[N * N / 2];
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = D;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    uint64_t rng = 5;
    for (int i = 0; i < N; i++) {
        char name[16];
        float noise = (float)(i % 5) * 0.05f;
        for (int d = 0; d < D; d++) {
            float r = (float)((gv_test_xorshift64(&rng) >> 16) % 2001) / 1000.0f - 1.0f;
            v[i][d] = i == 7 ? 0.0f : i < 40 ? r : v[i % 40][d] * (float)(1 + i % 3) + noise * r;
        }
        snprintf(name, sizeof(name), "e%d", i);
        ASSERT(kg_add_entity(kg, name, "T", v[i], D) == (uint64_t)i + 1, "entity");
    }
    static const float thresholds[] = {0.0f, 0.3f, 0.8f, 0.9f, 0.99f, 1.0f};
    for (size_t t = 0; t < sizeof(thresholds) / sizeof(*thresholds); t++)
        for (int pass = 0; pass < 2; pass++) {
            size_t max = pass ? 25 : N * N / 2, want = 0;
            int got = kg_find_duplicates(kg, thresholds[t], out, max);
            for (int i = 0; i < N && want < max; i++)
                for (int j = i + 1; j < N && want < max; j++) {
                    float sim = cosine_similarity(v[i], v[j], D);
                    if (sim < thresholds[t]) continue;
                    ASSERT((int)want < got && out[want].entity_a == (uint64_t)i + 1 && out[want].entity_b == (uint64_t)j + 1 &&
                               out[want].confidence == sim, "pair");
                    want++;
                }
            ASSERT((int)want == got && (want > 0 || t == 5), "number of pairs");
            for (int i = 0; i < got; i++) gv_free(out[i].predicted_predicate);
        }
    kg_destroy(kg);
    return 0;
}

static int test_resolve_zero_threshold(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = 2;
    cfg.similarity_threshold = 0.0f;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    ASSERT(kg != NULL, "create");
    const float x[2] = {1.0f, 0.0f}, y[2] = {0.0f, 1.0f};
    char name[16];
    for (int i = 0; i < 16; i++) {
        snprintf(name, sizeof(name), "o%d", i);
        ASSERT(kg_add_entity(kg, name, "Other", x, 2) != 0, "other");
    }
    uint64_t alice = kg_add_entity(kg, "alice", "Person", x, 2);
    uint64_t bob = kg_resolve_entity_id(kg, "bob", "Person", y, 2);
    ASSERT(alice != 0 && bob != 0 && bob != alice, "orthogonal entity is a new one");
    ASSERT(kg_resolve_entity_id(kg, "al", "Person", x, 2) == alice, "same direction is merged");
    kg_destroy(kg);
    return 0;
}

/** @brief Relations listed by predicate and by chunk stay what a plain list with the same additions and removals holds. */
static int test_relation_lists_follow_removals(void) {
    enum { ENTS = 300, MOST = 6000, CHUNKS = 3 };
    GV_KnowledgeGraph *kg = kg_create(NULL);
    static uint64_t want[1 + CHUNKS][MOST], ents[ENTS];
    static GV_KGTriple got[MOST];
    size_t n[1 + CHUNKS] = {0};
    uint64_t rng = 77;
    char name[32];
    for (int i = 0; i < ENTS; i++) {
        snprintf(name, sizeof(name), "e%d", i);
        ents[i] = kg_add_entity(kg, name, "T", NULL, 0);
    }
    for (int round = 0; round < 9000; round++) {
        uint64_t r = gv_test_xorshift64(&rng) >> 8;
        int grow = round < 4000 || r % 5 == 0, chunk = (int)(r / 7 % CHUNKS);
        if (grow && n[0] < MOST) {
            snprintf(name, sizeof(name), "c%d", chunk);
            uint64_t id = kg_add_relation_with_chunk(kg, ents[r / 11 % ENTS], "rel", ents[r / 5003 % ENTS], 1.0f, name);
            ASSERT(id != 0, "add relation");
            want[0][n[0]++] = id;
            want[1 + chunk][n[1 + chunk]++] = id;
        } else if (n[0] > 0) {
            uint64_t id = want[0][r / 13 % n[0]];
            ASSERT(kg_remove_relation(kg, id) == 0, "remove relation");
            for (int l = 0; l <= CHUNKS; l++)
                for (size_t i = 0; i < n[l]; i++)
                    if (want[l][i] == id) { want[l][i] = want[l][--n[l]]; break; }
        }
        if (round % 1000 != 999) continue;
        for (int l = 0; l <= CHUNKS; l++) {
            snprintf(name, sizeof(name), "c%d", l - 1);
            int c = l ? kg_query_triples_by_chunk(kg, name, got, MOST) : kg_query_triples(kg, NULL, "rel", NULL, got, MOST);
            ASSERT(c == (int)n[l], "relations listed");
            for (int i = 0; i < c; i++) {
                const GV_KGRelation *e = kg_get_relation(kg, want[l][i]);
                ASSERT(e && e->subject_id == got[i].subject_id && e->object_id == got[i].object_id, "same relations in the same order");
            }
            kg_free_triples(got, (size_t)c);
        }
    }
    ASSERT(kg_remove_relations_by_chunk(kg, "c1") == (int)n[2], "remove a chunk");
    for (int i = 0; i < ENTS; i++) ASSERT(kg_remove_entity(kg, ents[i]) == 0, "remove entity");
    ASSERT(kg_query_triples(kg, NULL, "rel", NULL, got, MOST) == 0 && kg_query_triples_by_chunk(kg, "c0", got, MOST) == 0, "nothing left");
    kg_destroy(kg);
    return 0;
}

int main(void) {
    TestEntry tests[] = {
        {"create/destroy",          test_create_destroy},
        {"add/get entities",        test_add_get_entities},
        {"entity properties",       test_entity_properties},
        {"find entities",           test_find_entities},
        {"remove entity (cascade)", test_remove_entity},
        {"relations",               test_relations},
        {"relation with props",     test_relation_with_props},
        {"relation lists",          test_relation_lists_follow_removals},
        {"triple queries (SPO)",    test_triple_queries},
        {"semantic search",         test_semantic_search},
        {"hybrid search",           test_hybrid_search},
        {"entity resolution",       test_entity_resolution},
        {"resolve, threshold 0",    test_resolve_zero_threshold},
        {"merge entities",          test_merge_entities},
        {"link prediction",         test_link_prediction},
        {"traversal",               test_traversal},
        {"subgraph extraction",     test_subgraph},
        {"analytics",               test_analytics},
        {"save/load",               test_save_load},
        {"table growth",            test_table_growth},
        {"copy api",                test_copy_api},
        {"spreading activation",    test_spreading_activation_cycle},
        {"duplicates",              test_duplicates_match_all_pairs},
    };

    int total = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;

    for (int i = 0; i < total; i++) {
        if (tests[i].fn() == 0) {
            passed++;
        }
    }

    return (passed == total) ? 0 : 1;
}
