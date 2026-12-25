#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "storage/memory_layer.h"
#include "storage/database.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_memory_layer_config_default(void) {
    GV_MemoryLayerConfig config = memory_layer_config_default();
    ASSERT(config.extraction_threshold > 0, "extraction_threshold is positive");
    ASSERT(config.consolidation_threshold > 0, "consolidation_threshold is positive");
    ASSERT(config.max_related_memories > 0, "max_related_memories is positive");
    return 0;
}

static int test_memory_layer_create_null_db(void) {
    GV_MemoryLayer *layer = memory_layer_create(NULL, NULL);
    ASSERT(layer == NULL, "create with null db fails");
    return 0;
}

static int test_memory_layer_create(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create db");
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    ASSERT(layer != NULL, "create memory layer");
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_layer_destroy_null(void) {
    memory_layer_destroy(NULL);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

static int test_memory_link_reciprocal(void) {
    ASSERT(memory_link_reciprocal(GV_LINK_CAUSAL) == GV_LINK_CAUSES, "CAUSAL -> CAUSES");
    ASSERT(memory_link_reciprocal(GV_LINK_CAUSES) == GV_LINK_CAUSAL, "CAUSES -> CAUSAL");
    ASSERT(memory_link_reciprocal(GV_LINK_PREREQUISITE) == GV_LINK_DEPENDENT, "PREREQUISITE -> DEPENDENT");
    ASSERT(memory_link_reciprocal(GV_LINK_DEPENDENT) == GV_LINK_PREREQUISITE, "DEPENDENT -> PREREQUISITE");
    ASSERT(memory_link_reciprocal(GV_LINK_CONTRADICTS) == GV_LINK_CONTRADICTS, "CONTRADICTS symmetric");
    ASSERT(memory_link_reciprocal(GV_LINK_SIMILAR) == GV_LINK_SIMILAR, "SIMILAR symmetric");
    ASSERT(memory_link_reciprocal(memory_link_reciprocal(GV_LINK_CAUSAL)) == GV_LINK_CAUSAL,
           "CAUSAL round-trips");
    ASSERT(memory_link_reciprocal(memory_link_reciprocal(GV_LINK_PREREQUISITE)) == GV_LINK_PREREQUISITE,
           "PREREQUISITE round-trips");
    return 0;
}

/** @brief Leave a freed block of @p size bytes holding non-zero floats for the allocator to hand out again. */
static void dirty_block(size_t size) {
    void *p = gv_alloc(size);
    if (p == NULL) return;
    memset(p, 0x3f, size);
    gv_free(p);
}

static int test_memory_extract_embeddings_zeroed(void) {
    enum { DIM = 64 };
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create db");
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    ASSERT(layer != NULL, "create memory layer");
    layer->config.extraction_threshold = 0.1;

    for (size_t n = 1; n <= 8; n++) dirty_block(n * DIM * sizeof(float));
    float *embeddings = NULL;
    size_t count = 0;
    char **ids = memory_extract_from_text(layer, "The user prefers Python over Java. They work at a technology company.",
                                          "notes", &embeddings, &count);
    ASSERT(ids != NULL && count > 0 && count <= 8, "extract memories");
    for (size_t i = 0; i < count * DIM; i++) ASSERT(embeddings[i] == 0.0f, "returned embedding is zeroed");
    for (size_t i = 0; i < count; i++) {
        float stored[DIM];
        ASSERT(ids[i] != NULL && memory_get_embedding(layer, ids[i], stored, DIM) == 0, "stored embedding");
        for (size_t d = 0; d < DIM; d++) ASSERT(stored[d] == 0.0f, "stored embedding is zeroed");
        gv_free(ids[i]);
    }
    gv_free(ids);
    gv_free(embeddings);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_source_filter(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create db");
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    ASSERT(layer != NULL, "create memory layer");

    char longest[2001];
    memset(longest, 'x', sizeof(longest) - 1);
    longest[sizeof(longest) - 1] = '\0';
    char *sources[] = {"plain", "say \"hi\"", "C:\\notes\\", "a\" OR source == \"plain", longest};
    enum { SOURCES = sizeof(sources) / sizeof(sources[0]) };
    const float embedding[4] = {1.0f, 0.5f, 0.25f, 0.125f};
    for (int i = 0; i < SOURCES; i++) {
        GV_MemoryMetadata meta = {.memory_type = GV_MEMORY_TYPE_FACT, .source = sources[i]};
        char *id = memory_add(layer, sources[i], embedding, &meta, NULL);
        ASSERT(id != NULL, "add memory");
        gv_free(id);
    }
    for (int i = 0; i < SOURCES; i++) {
        for (int type = -1; type <= GV_MEMORY_TYPE_FACT; type++) {
            GV_MemoryResult results[SOURCES] = {0};
            int n = memory_search_filtered(layer, embedding, SOURCES, results, GV_DISTANCE_EUCLIDEAN, type,
                                           sources[i], 0, 0);
            ASSERT(n == 1, "one memory has the source");
            ASSERT(strcmp(results[0].content, sources[i]) == 0, "it is the right one");
            memory_result_free(&results[0]);
        }
    }
    for (int i = 0; i < SOURCES; i++) {
        ASSERT(memory_delete_by_source(layer, sources[i]) == 1, "delete the memory of the source");
    }
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

/** @brief Rows that are no memories have metadata too; a leak checker sees when the ones left out are not freed. */
static int test_memory_search_foreign_rows(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    ASSERT(layer != NULL, "create memory layer");
    for (int i = 0; i < 6; i++) {
        const float v[4] = {1.0f, (float)i, 0.0f, 0.0f};
        ASSERT(db_add_vector_with_metadata(db, v, 4, "source", "elsewhere") == 0, "add row");
    }
    const float query[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_MemoryResult results[2];
    int n = memory_search(layer, query, 2, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 2, "two rows");
    for (int i = 0; i < n; i++) memory_result_free(&results[i]);
    n = memory_search_advanced(layer, query, 2, results, GV_DISTANCE_EUCLIDEAN, NULL);
    ASSERT(n == 2, "two rows from the advanced search");
    for (int i = 0; i < n; i++) memory_result_free(&results[i]);
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

static int test_memory_search_counts(void) {
    enum { ROWS = 150 };
    static GV_MemoryResult results[ROWS + 50];
    const float query[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    GV_MemoryLayer *layer = memory_layer_create(db, NULL);
    ASSERT(layer != NULL, "create memory layer");
    ASSERT(memory_search(layer, query, 5, results, GV_DISTANCE_EUCLIDEAN) == 0, "no memories, no results");
    ASSERT(memory_search_advanced(layer, query, 5, results, GV_DISTANCE_EUCLIDEAN, NULL) == 0,
           "no memories, no results from the advanced search");
    for (int i = 0; i < ROWS; i++) {
        const float v[4] = {1.0f, (float)i, 0.0f, 0.0f};
        char *id = memory_add(layer, "note", v, NULL, NULL);
        ASSERT(id != NULL, "add memory");
        gv_free(id);
    }
    for (int advanced = 0; advanced < 2; advanced++) {
        int n = advanced ? memory_search_advanced(layer, query, ROWS + 50, results, GV_DISTANCE_EUCLIDEAN, NULL)
                         : memory_search(layer, query, ROWS + 50, results, GV_DISTANCE_EUCLIDEAN);
        ASSERT(n == ROWS, "every memory is found");
        for (int i = 0; i < n; i++) memory_result_free(&results[i]);
    }
    memory_layer_destroy(layer);
    db_close(db);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"memory_layer_config_default", test_memory_layer_config_default},
        {"memory_layer_create_null_db", test_memory_layer_create_null_db},
        {"memory_layer_create", test_memory_layer_create},
        {"memory_layer_destroy_null", test_memory_layer_destroy_null},
        {"memory_link_reciprocal", test_memory_link_reciprocal},
        {"memory_extract_embeddings_zeroed", test_memory_extract_embeddings_zeroed},
        {"memory_source_filter", test_memory_source_filter},
        {"memory_search_foreign_rows", test_memory_search_foreign_rows},
        {"memory_search_counts", test_memory_search_counts},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) passed++;
    }
    printf("%d/%d tests passed\n", passed, n);
    return (passed == n) ? 0 : 1;
}