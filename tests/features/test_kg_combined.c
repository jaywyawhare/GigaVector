/* Phase 1 - KG combined-DB integration: chunk facet, reverse edges, db-delegated similarity. */
#include <stdio.h>
#include <string.h>
#include "features/knowledge_graph.h"
#include "core/memory.h"
#include "storage/database.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)


static void test_vdb_hybrid_and_links(void) {
    GV_KGConfig cfg; kg_config_init(&cfg); cfg.embedding_dimension = 4;
    cfg.link_prediction_threshold = 0.5f;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_HNSW);
    uint64_t ids[8];
    for (int i = 0; i < 8; i++) {
        float e[4] = {1.0f, 0.02f * (float)i, 0, 0};
        char nm[16]; snprintf(nm, sizeof(nm), "H%d", i);
        ids[i] = kg_add_entity(kg, nm, i == 7 ? "Rare" : "Common", e, 4);
    }
    kg_add_relation(kg, ids[0], "knows", ids[1], 1.0f);
    ASSERT(kg_remove_entity(kg, ids[2]) == 0, "remove before attach");
    kg_attach_vector_db(kg, db);

    float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_KGSearchResult res[8];
    int n = kg_hybrid_search(kg, q, 4, "Rare", NULL, 2, res);
    ASSERT(n == 1 && res[0].entity_id == ids[7], "vdb hybrid: type post-filter reaches the farthest entity");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);

    n = kg_hybrid_search(kg, q, 4, NULL, "knows", 4, res);
    ASSERT(n == 2, "vdb hybrid: predicate filter keeps both endpoints");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);

    n = kg_search_similar(kg, q, 4, 8, res);
    int has_removed = 0;
    for (int i = 0; i < n; i++) if (res[i].entity_id == ids[2]) has_removed = 1;
    ASSERT(n == 7 && !has_removed, "entity removed before attach is not mirrored");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);

    GV_KGLinkPrediction lp[3];
    n = kg_predict_links(kg, ids[0], 3, lp);
    int linked = 0;
    for (int i = 0; i < n; i++) {
        if (lp[i].entity_b == ids[1] || lp[i].entity_b == ids[0]) linked = 1;
        gv_free(lp[i].predicted_predicate);
    }
    ASSERT(n == 3 && !linked, "vdb link prediction skips self and connected entities");

    kg_destroy(kg);
    db_close(db);
}

static void test_vdb_similarity_lifecycle(void) {
    GV_KGConfig cfg; kg_config_init(&cfg); cfg.embedding_dimension = 4;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_HNSW);
    kg_attach_vector_db(kg, db);

    uint64_t ids[6];
    for (int i = 0; i < 6; i++) {
        float e[4] = {1.0f, 0.05f * (float)i, 0, 0};
        char nm[16]; snprintf(nm, sizeof(nm), "E%d", i);
        ids[i] = kg_add_entity(kg, nm, "T", e, 4);
    }
    for (int i = 0; i < 40; i++) {
        float c[4] = {1.0f, 0.0f, 0.001f * (float)i, 0};
        char cid[32]; snprintf(cid, sizeof(cid), "doc:%04d", i);
        db_add_vector_with_id(db, cid, c, 4);
    }
    float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_KGSearchResult res[8];

    ASSERT(kg_remove_entity(kg, ids[0]) == 0, "remove nearest entity");
    int n = kg_search_similar(kg, q, 4, 3, res);
    int has_removed = 0;
    for (int i = 0; i < n; i++) if (res[i].entity_id == ids[0]) has_removed = 1;
    ASSERT(n == 3, "k live results despite 40 closer chunk vectors");
    ASSERT(!has_removed, "removed entity not returned");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);

    ASSERT(kg_merge_entities(kg, ids[5], ids[1]) == 0, "merge E1 into E5");
    n = kg_search_similar(kg, q, 4, 8, res);
    int has_merged = 0;
    for (int i = 0; i < n; i++) if (res[i].entity_id == ids[1]) has_merged = 1;
    ASSERT(n == 4, "4 live entities after remove + merge");
    ASSERT(!has_merged, "merged-away entity not returned");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);

    kg_destroy(kg);
    db_close(db);
}

static void test_vdb_attach_resync(void) {
    GV_KGConfig cfg; kg_config_init(&cfg); cfg.embedding_dimension = 4;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    float ea[4] = {0, 0, 1, 0}, eb[4] = {0, 1, 0, 0};
    uint64_t a = kg_add_entity(kg, "A", "T", ea, 4);
    kg_add_entity(kg, "B", "T", eb, 4);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_HNSW);
    kg_attach_vector_db(kg, db);
    GV_KGSearchResult res[4];
    int n = kg_search_similar(kg, ea, 4, 2, res);
    ASSERT(n == 2 && res[0].entity_id == a, "pre-attach entities resynced into db");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);
    kg_destroy(kg);
    db_close(db);
}

static void test_private_store_remove(void) {
    GV_KGConfig cfg; kg_config_init(&cfg); cfg.embedding_dimension = 4;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    uint64_t ids[5];
    for (int i = 0; i < 5; i++) {
        float e[4] = {0, 0, 0, 0}; e[i % 4] = 1.0f; if (i == 4) e[0] = e[1] = 0.7f;
        char nm[16]; snprintf(nm, sizeof(nm), "P%d", i);
        ids[i] = kg_add_entity(kg, nm, "T", e, 4);
    }
    ASSERT(kg_remove_entity(kg, ids[0]) == 0 && kg_remove_entity(kg, ids[2]) == 0, "remove two");
    float q[4] = {0, 1, 0, 0};
    GV_KGSearchResult res[8];
    int n = kg_search_similar(kg, q, 4, 8, res);
    ASSERT(n == 3, "3 embeddings remain");
    ASSERT(n > 0 && res[0].entity_id == ids[1] && res[0].similarity > 0.99f, "nearest keeps its own vector");
    kg_free_search_results(res, n > 0 ? (size_t)n : 0);
    kg_destroy(kg);
}

static void test_merge_and_chunk_remove_replay(void) {
    char path[512];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_kgmerge", ".gvkg") != 0) {
        ASSERT(0, "temp path");
        return;
    }
    GV_KnowledgeGraph *kg = kg_create(NULL);
    ASSERT(kg_save(kg, path) == 0 && kg_wal_attach(kg, path) == 0, "snapshot + wal");
    uint64_t a = kg_add_entity(kg, "A", "T", NULL, 0);
    uint64_t b = kg_add_entity(kg, "B", "T", NULL, 0);
    uint64_t c = kg_add_entity(kg, "C", "T", NULL, 0);
    kg_set_entity_prop(kg, b, "only_b", "1");
    kg_add_relation(kg, b, "knows", c, 1.0f);
    kg_add_relation_with_chunk(kg, a, "cites", c, 1.0f, "doc:9");
    ASSERT(kg_merge_entities(kg, a, b) == 0, "merge B into A");
    ASSERT(kg_remove_relations_by_chunk(kg, "doc:9") == 1, "remove chunk relation");
    kg_destroy(kg);

    GV_KnowledgeGraph *r = kg_load(path);
    ASSERT(r != NULL, "reload");
    if (r) {
        uint64_t out[4];
        ASSERT(kg_find_entities_by_name(r, "B", out, 4) == 0, "merged entity gone after replay");
        ASSERT(kg_get_entity_prop(r, a, "only_b") != NULL, "merged props on survivor after replay");
        GV_KGTriple tr[4];
        int n = kg_query_triples(r, &a, NULL, NULL, tr, 4);
        ASSERT(n == 1 && tr[0].object_id == c && strcmp(tr[0].predicate, "knows") == 0,
               "re-pointed relation survives, chunk relation stays removed");
        if (n > 0) kg_free_triples(tr, (size_t)n);
        kg_destroy(r);
    }
    remove(path);
    char wal[600]; snprintf(wal, sizeof(wal), "%s.wal", path);
    remove(wal);
}

int main(void) {
    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = 4;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    ASSERT(kg != NULL, "kg_create");

    uint64_t turing = kg_add_entity(kg, "Alan Turing", "Person", NULL, 0);
    uint64_t machine = kg_add_entity(kg, "Turing Machine", "Concept", NULL, 0);
    uint64_t bletchley = kg_add_entity(kg, "Bletchley Park", "Place", NULL, 0);
    ASSERT(turing && machine && bletchley, "add 3 entities");

    /* 1.3 chunk facet */
    uint64_t r1 = kg_add_relation_with_chunk(kg, turing, "invented", machine, 1.0f, "doc1:0001");
    kg_add_relation_with_chunk(kg, turing, "worked_at", bletchley, 1.0f, "doc1:0000");
    ASSERT(r1 != 0, "add_relation_with_chunk");

    GV_KGTriple tr[8];
    int n = kg_query_triples_by_chunk(kg, "doc1:0001", tr, 8);
    ASSERT(n == 1 && tr[0].subject_id == turing && tr[0].object_id == machine,
           "query_triples_by_chunk returns the invented triple");
    kg_free_triples(tr, n);

    n = kg_query_triples_by_chunk(kg, "doc1:0000", tr, 8);
    ASSERT(n == 1 && strcmp(tr[0].predicate, "worked_at") == 0, "chunk doc1:0000 -> worked_at");
    kg_free_triples(tr, n);

    /* 1.2 reverse edges: who "invented" the machine? */
    GV_KGTriple rv[8];
    int rn = kg_query_reverse(kg, machine, "invented", rv, 8);
    ASSERT(rn == 1 && rv[0].subject_id == turing, "reverse: machine <-invented- Turing");
    kg_free_triples(rv, rn);

    kg_destroy(kg);

    /* 1.1 db-delegated similarity: entities mirrored into an attached DB */
    GV_KGConfig cfg2; kg_config_init(&cfg2); cfg2.embedding_dimension = 4;
    GV_KnowledgeGraph *kg2 = kg_create(&cfg2);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_HNSW);
    kg_attach_vector_db(kg2, db);

    float ea[4] = {1, 0, 0, 0};
    float eb[4] = {0, 1, 0, 0};
    uint64_t a = kg_add_entity(kg2, "A", "T", ea, 4);
    uint64_t b = kg_add_entity(kg2, "B", "T", eb, 4);
    ASSERT(a && b, "add 2 entities with embeddings (mirrored to db)");

    GV_KGSearchResult res[4];
    float q[4] = {0.9f, 0.1f, 0, 0}; /* closest to A */
    int sn = kg_search_similar(kg2, q, 4, 2, res);
    ASSERT(sn >= 1, "kg_search_similar via db returns results");
    ASSERT(res[0].entity_id == a, "top entity is A (db-delegated cosine)");
    kg_free_search_results(res, sn);

    kg_destroy(kg2);
    db_close(db);

    test_vdb_similarity_lifecycle();
    test_vdb_attach_resync();
    test_vdb_hybrid_and_links();
    test_private_store_remove();
    test_merge_and_chunk_remove_replay();

    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL KG-COMBINED TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
