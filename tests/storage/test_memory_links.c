#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>

#include "storage/database.h"
#include "storage/memory_layer.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static GV_MemoryLayer *make_layer(GV_Database **out_db) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_FLAT);
    if (db == NULL) {
        return NULL;
    }
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    if (layer == NULL) {
        db_close(db);
        return NULL;
    }
    *out_db = db;
    return layer;
}

static float *make_embedding(int seed) {
    float *embedding = (float *)gv_alloc(8 * sizeof(float));
    if (embedding == NULL) {
        return NULL;
    }
    for (int i = 0; i < 8; i++) {
        embedding[i] = (float)(seed + i) / 16.0f;
    }
    return embedding;
}

static int test_memory_get_update_delete(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    float *embedding = make_embedding(1);
    ASSERT(embedding != NULL, "embedding");

    GV_MemoryMetadata meta;
    memset(&meta, 0, sizeof(meta));
    meta.memory_type = GV_MEMORY_TYPE_FACT;
    meta.importance_score = 0.7;
    meta.timestamp = time(NULL);

    char *memory_id = memory_add(layer, "alpha fact", embedding, &meta, NULL);
    ASSERT(memory_id != NULL, "add memory");

    GV_MemoryResult got;
    ASSERT(memory_get(layer, memory_id, &got) == 0, "get after add");
    ASSERT(got.content != NULL && strcmp(got.content, "alpha fact") == 0, "content matches");
    memory_result_free(&got);

    meta.importance_score = 0.95;
    ASSERT(memory_update(layer, memory_id, NULL, &meta) == 0, "update metadata");
    ASSERT(memory_get(layer, memory_id, &got) == 0, "get after update");
    ASSERT(got.metadata != NULL, "metadata present");
    ASSERT(got.metadata->importance_score > 0.94, "importance updated");
    memory_result_free(&got);

    float stored[8];
    embedding[0] = 0.5f;
    ASSERT(memory_update(layer, memory_id, embedding, &meta) == 0, "update embedding");
    ASSERT(memory_get_embedding(layer, memory_id, stored, 8) == 0, "embedding after update");
    ASSERT(memcmp(stored, embedding, sizeof(stored)) == 0, "embedding updated");

    ASSERT(memory_delete(layer, memory_id) == 0, "delete memory");
    ASSERT(memory_get(layer, memory_id, &got) != 0, "get after delete fails");

    gv_free(embedding);
    gv_free(memory_id);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_typed_links(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    float *emb_a = make_embedding(2);
    float *emb_b = make_embedding(5);
    ASSERT(emb_a != NULL && emb_b != NULL, "embeddings");

    char *id_a = memory_add(layer, "fact a", emb_a, NULL, NULL);
    char *id_b = memory_add(layer, "fact b", emb_b, NULL, NULL);
    ASSERT(id_a != NULL && id_b != NULL, "add memories");

    ASSERT(memory_link_create(layer, id_a, id_b, GV_LINK_CONTRADICTS, 1.0f, "test") == 0,
           "create link");

    GV_MemoryLink links[8];
    int link_count = memory_link_get(layer, id_a, links, 8);
    ASSERT(link_count == 1, "one forward link");
    ASSERT(links[0].target_memory_id != NULL &&
           strcmp(links[0].target_memory_id, id_b) == 0, "forward target");
    ASSERT(links[0].link_type == GV_LINK_CONTRADICTS, "link type");
    memory_link_free(&links[0]);

    link_count = memory_link_get(layer, id_b, links, 8);
    ASSERT(link_count == 1, "reciprocal link");
    ASSERT(links[0].target_memory_id != NULL &&
           strcmp(links[0].target_memory_id, id_a) == 0, "reciprocal target");
    memory_link_free(&links[0]);

    ASSERT(memory_link_remove(layer, id_a, id_b) == 0, "remove link");
    link_count = memory_link_get(layer, id_a, links, 8);
    ASSERT(link_count == 0, "forward link removed");

    gv_free(emb_a);
    gv_free(emb_b);
    gv_free(id_a);
    gv_free(id_b);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_record_access_persists(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    float *embedding = make_embedding(9);
    ASSERT(embedding != NULL, "embedding");

    char *memory_id = memory_add(layer, "access me", embedding, NULL, NULL);
    ASSERT(memory_id != NULL, "add memory");

    ASSERT(memory_record_access(layer, memory_id, 0.8f) == 0, "record access");

    GV_MemoryResult got;
    ASSERT(memory_get(layer, memory_id, &got) == 0, "get after access");
    ASSERT(got.metadata != NULL, "metadata present");
    ASSERT(got.metadata->access_count == 1, "access count persisted");
    ASSERT(got.metadata->last_accessed > 0, "last accessed persisted");
    memory_result_free(&got);

    gv_free(embedding);
    gv_free(memory_id);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_hnsw_delete(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL, "create hnsw db");
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    ASSERT(layer != NULL, "create layer");

    float *embedding = make_embedding(3);
    ASSERT(embedding != NULL, "embedding");

    char *memory_id = memory_add(layer, "delete me on hnsw", embedding, NULL, NULL);
    ASSERT(memory_id != NULL, "add memory");

    ASSERT(memory_delete(layer, memory_id) == 0, "delete memory");

    GV_MemoryResult got;
    ASSERT(memory_get(layer, memory_id, &got) != 0, "get after hnsw delete fails");

    gv_free(embedding);
    gv_free(memory_id);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_link_reason_round_trip(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    char longest[1001];
    memset(longest, 'r', sizeof(longest) - 1);
    longest[sizeof(longest) - 1] = '\0';
    const char *reasons[] = {longest, "C:\\new\\table", "line\nbreak\x01", "a, {b}: [c]", "they said \"yes\" twice"};
    enum { REASONS = sizeof(reasons) / sizeof(reasons[0]) };
    float *embedding = make_embedding(2);
    ASSERT(embedding != NULL, "embedding");
    char *hub = memory_add(layer, "hub", embedding, NULL, NULL);
    ASSERT(hub != NULL, "add hub");
    for (int i = 0; i < REASONS; i++) {
        char *id = memory_add(layer, "spoke", embedding, NULL, NULL);
        ASSERT(id != NULL, "add spoke");
        ASSERT(memory_link_create(layer, hub, id, GV_LINK_EXTENDS, 0.5f, reasons[i]) == 0, "create link");
        gv_free(id);
    }

    GV_MemoryLink links[REASONS];
    ASSERT(memory_link_get(layer, hub, links, REASONS) == REASONS, "every link kept");
    for (int i = 0; i < REASONS; i++) {
        ASSERT(links[i].target_memory_id != NULL, "target kept");
        ASSERT(links[i].reason != NULL && strcmp(links[i].reason, reasons[i]) == 0, "reason kept");
        ASSERT(links[i].link_type == GV_LINK_EXTENDS && links[i].strength == 0.5f, "type and strength kept");
        memory_link_free(&links[i]);
    }

    gv_free(embedding);
    gv_free(hub);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_links_malformed(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    static const struct { const char *text, *target, *reason; } cases[] = {
        {"[{\"target\":\"mem_9\",\"reason\":\"D:\\data\"}]", "mem_9", "D:\\data"},
        {"[{\"target\":\"mem_9\",\"reason\":\"a\",\"reason\":\"b\"}]", "mem_9", "b"},
        {"[{\"target\":\"mem_9\",\"reason\":\"cut", "mem_9", NULL},
        {"[{\"target\":\"mem_9\",\"reason\":\"cut\\", "mem_9", NULL},
        {"[{\"target\":\"mem_9\",\"reason", "mem_9", NULL},
        {"[{\"target\":\"mem_9\",\"other\":\"cut", "mem_9", NULL},
        {"[{\"target\":\"mem_9", NULL, NULL},
        {"[{\"target\":\"mem_9\",\"type\":x}]", "mem_9", NULL},
        {"[{target:mem_9}]", NULL, NULL},
    };
    float *embedding = make_embedding(3);
    ASSERT(embedding != NULL, "embedding");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char id[16];
        snprintf(id, sizeof(id), "raw_%zu", i);
        const char *keys[] = {"memory_id", "memory_links"};
        const char *values[] = {id, cases[i].text};
        ASSERT(db_add_vector_with_rich_metadata(db, embedding, 8, keys, values, 2) == 0, "add row");
        GV_MemoryLink link;
        ASSERT(memory_link_get(layer, id, &link, 1) == 1, "one link");
        ASSERT(cases[i].target ? link.target_memory_id && strcmp(link.target_memory_id, cases[i].target) == 0
                               : link.target_memory_id == NULL, "target");
        ASSERT(cases[i].reason ? link.reason && strcmp(link.reason, cases[i].reason) == 0 : link.reason == NULL,
               "reason");
        memory_link_free(&link);
    }

    gv_free(embedding);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

/** @brief 1 when @p link has this target, type and reason (NULL for none). */
static int link_is(const GV_MemoryLink *link, const char *target, int type, const char *reason) {
    return link->target_memory_id && strcmp(link->target_memory_id, target) == 0 && (int)link->link_type == type &&
           (reason ? link->reason && strcmp(link->reason, reason) == 0 : link->reason == NULL);
}

static int test_memory_links_raw_rows(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    static const char *const rows[] = {
        "[{\"target\":\"mem_7\",\"type\":1,\"strength\":0.5000,\"created\":5,\"reason\":\"see C:\\dir\\\"},"
        "{\"target\":\"mem_8\",\"type\":2,\"strength\":0.5000,\"created\":6,\"reason\":\"second\"},"
        "{\"target\":\"mem_9\",\"type\":3,\"strength\":0.5000,\"created\":7}]",
        "[{\"target\":\"mem_7\",\"type\":1,\"strength\":0.5000,\"created\":5,\"reason\":\"C:\\new\\table\"}]",
        "[{\"target\":\"mem_7\",\"type\":1,\"strength\":0.5000,\"created\":5,\"reason\":\"C:\\dir\\\"}]",
    };
    static const char *const reasons[] = {"see C:\\dir\\", "C:\\new\\table", "C:\\dir\\"};
    static const int counts[] = {3, 1, 1};
    float *embedding = make_embedding(4);
    ASSERT(embedding != NULL, "embedding");
    for (int i = 0; i < 3; i++) {
        char id[16];
        snprintf(id, sizeof(id), "old_%d", i);
        const char *keys[] = {"memory_id", "memory_links"};
        const char *values[] = {id, rows[i]};
        ASSERT(db_add_vector_with_rich_metadata(db, embedding, 8, keys, values, 2) == 0, "add row");
        for (int rewrites = 0; rewrites < 3; rewrites++) {
            GV_MemoryLink links[4];
            ASSERT(memory_link_get(layer, id, links, 4) == counts[i], "every link of the old row");
            ASSERT(link_is(&links[0], "mem_7", 1, reasons[i]), "first link");
            ASSERT(links[0].created_at == 5 && links[0].strength == 0.5f, "time and strength");
            ASSERT(counts[i] == 1 || link_is(&links[1], "mem_8", 2, "second"), "second link");
            ASSERT(counts[i] == 1 || link_is(&links[2], "mem_9", 3, NULL), "third link");
            for (int j = 0; j < counts[i]; j++) memory_link_free(&links[j]);
            ASSERT(memory_record_access(layer, id, 1.0f) == 0, "rewrite the row");
        }
    }

    gv_free(embedding);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_link_special_target(void) {
    GV_Database *db = NULL;
    GV_MemoryLayer *layer = make_layer(&db);
    ASSERT(layer != NULL, "create layer");

    float *embedding = make_embedding(5);
    ASSERT(embedding != NULL, "embedding");
    char *hub = memory_add(layer, "hub", embedding, NULL, NULL);
    ASSERT(hub != NULL, "add hub");
    static const char *const ids[] = {"C:\\new\\", "the \"best\" one"};
    for (int i = 0; i < 2; i++) {
        GV_MemoryMetadata meta = {.memory_id = (char *)ids[i]};
        char *id = memory_add(layer, "spoke", embedding, &meta, NULL);
        ASSERT(id != NULL, "add spoke");
        gv_free(id);
        ASSERT(memory_link_create(layer, hub, ids[i], GV_LINK_EXTENDS, 0.5f, "r") == 0, "create link");
    }
    GV_MemoryLink links[2];
    ASSERT(memory_link_get(layer, hub, links, 2) == 2, "both links");
    for (int i = 0; i < 2; i++) {
        ASSERT(link_is(&links[i], ids[i], GV_LINK_EXTENDS, "r"), "target kept");
        memory_link_free(&links[i]);
    }

    gv_free(embedding);
    gv_free(hub);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"memory_get_update_delete", test_memory_get_update_delete},
        {"memory_typed_links", test_memory_typed_links},
        {"memory_record_access_persists", test_memory_record_access_persists},
        {"memory_hnsw_delete", test_memory_hnsw_delete},
        {"memory_link_reason_round_trip", test_memory_link_reason_round_trip},
        {"memory_links_malformed", test_memory_links_malformed},
        {"memory_link_special_target", test_memory_link_special_target},
        {"memory_links_raw_rows", test_memory_links_raw_rows},
    };
    int n = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;
    for (int i = 0; i < n; i++) {
        fprintf(stderr, "Running %s...\n", tests[i].name);
        if (tests[i].fn() == 0) {
            passed++;
            fprintf(stderr, "PASS: %s\n", tests[i].name);
        } else {
            fprintf(stderr, "FAILED: %s\n", tests[i].name);
            return 1;
        }
    }
    fprintf(stderr, "%d/%d tests passed\n", passed, n);
    return passed == n ? 0 : 1;
}
