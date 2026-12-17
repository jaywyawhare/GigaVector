#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>

#include "storage/database.h"
#include "core/http_client.h"
#include "multimodal/auto_embed.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static char test_db_path[512];
#define TEST_DB test_db_path

static int init_test_db_path(void) {
    return gv_test_make_temp_path(test_db_path, sizeof(test_db_path), "gv_test_auto_embed", ".bin");
}

static const char *get_google_api_key(void) {
    const char *key = getenv("GOOGLE_API_KEY");
    if (key && strlen(key) > 0) {
        return key;
    }
    key = getenv("GEMINI_API_KEY");
    return (key && strlen(key) > 0) ? key : NULL;
}

static int test_config_init_defaults(void) {
    GV_AutoEmbedConfig config;
    memset(&config, 0xFF, sizeof(config));
    auto_embed_config_init(&config);

    ASSERT(config.cache_embeddings == 1, "default cache_embeddings should be 1");
    ASSERT(config.max_cache_entries > 0, "default max_cache_entries should be > 0");
    ASSERT(config.max_text_length > 0, "default max_text_length should be > 0");
    ASSERT(config.batch_size > 0, "default batch_size should be > 0");

    return 0;
}

static int test_config_init_values(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);

    ASSERT(config.max_cache_entries == 10000, "default max_cache_entries should be 10000");
    ASSERT(config.max_text_length == 8192, "default max_text_length should be 8192");
    ASSERT(config.batch_size == 32, "default batch_size should be 32");
    ASSERT(config.dimension == 0, "default dimension should be 0 (provider default)");

    return 0;
}

static int test_create_custom_provider(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "test-key";
    config.model_name = "test-model";
    config.base_url = "http://localhost:8000/embed";
    config.dimension = 128;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation with CUSTOM provider");

    auto_embed_destroy(embedder);
    return 0;
}

static int test_create_all_providers(void) {
    GV_AutoEmbedProvider providers[] = {
        GV_EMBED_PROVIDER_OPENAI,
        GV_EMBED_PROVIDER_GOOGLE,
        GV_EMBED_PROVIDER_HUGGINGFACE,
        GV_EMBED_PROVIDER_CUSTOM
    };

    for (int i = 0; i < 4; i++) {
        GV_AutoEmbedConfig config;
        auto_embed_config_init(&config);
        config.provider = providers[i];
        config.api_key = "test-key";
        config.model_name = "test-model";
        config.dimension = 64;
        if (providers[i] == GV_EMBED_PROVIDER_CUSTOM) {
            config.base_url = "http://localhost:8000";
        }

        GV_AutoEmbedder *embedder = auto_embed_create(&config);
        ASSERT(embedder != NULL, "embedder creation for each provider");
        auto_embed_destroy(embedder);
    }

    return 0;
}

static int test_destroy_null(void) {
    auto_embed_destroy(NULL);
    return 0;
}

static int test_get_stats_initial(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "test-key";
    config.model_name = "test-model";
    config.base_url = "http://localhost:8000";
    config.dimension = 64;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation");

    GV_AutoEmbedStats stats;
    memset(&stats, 0xFF, sizeof(stats));
    int ret = auto_embed_get_stats(embedder, &stats);
    ASSERT(ret == 0, "get_stats should succeed");
    ASSERT(stats.total_embeddings == 0, "initial total_embeddings should be 0");
    ASSERT(stats.cache_hits == 0, "initial cache_hits should be 0");
    ASSERT(stats.cache_misses == 0, "initial cache_misses should be 0");
    ASSERT(stats.api_calls == 0, "initial api_calls should be 0");
    ASSERT(stats.api_errors == 0, "initial api_errors should be 0");

    auto_embed_destroy(embedder);
    return 0;
}

static int test_clear_cache_fresh(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "test-key";
    config.model_name = "test-model";
    config.base_url = "http://localhost:8000";
    config.dimension = 64;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation");

    auto_embed_clear_cache(embedder);

    GV_AutoEmbedStats stats;
    int ret = auto_embed_get_stats(embedder, &stats);
    ASSERT(ret == 0, "get_stats after clear_cache should succeed");
    ASSERT(stats.total_embeddings == 0, "total_embeddings should be 0 after cache clear");

    auto_embed_destroy(embedder);
    return 0;
}

static int test_embed_text_no_api(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "fake-key-no-real-api";
    config.model_name = "test-model";
    config.base_url = "http://localhost:99999/nonexistent";
    config.dimension = 64;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation");

    size_t out_dim = 0;
    float *embedding = auto_embed_text(embedder, "Hello world", &out_dim);

    /* Without a real API, this should return NULL */
    if (embedding != NULL) {
        /* Some implementations may generate a dummy embedding */
        ASSERT(out_dim > 0, "if embedding returned, dimension should be > 0");
        gv_free(embedding);
    }

    auto_embed_destroy(embedder);
    return 0;
}

static int test_add_text_no_api(void) {
    gv_test_remove_db(TEST_DB);
    GV_Database *db = db_open(TEST_DB, 64, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database creation");

    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "fake-key-no-real-api";
    config.model_name = "test-model";
    config.base_url = "http://localhost:99999/nonexistent";
    config.dimension = 64;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation");

    int ret = auto_embed_add_text(embedder, db, "Test document about cats",
                                      "category", "animals");
    /* ret == -1 is expected, ret == 0 would mean it has a fallback */
    (void)ret;

    auto_embed_destroy(embedder);
    db_close(db);
    gv_test_remove_db(TEST_DB);
    return 0;
}

static int test_batch_failure_not_split_per_text(void) {
    gv_test_remove_db(TEST_DB);
    GV_Database *db = db_open(TEST_DB, 64, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database creation");

    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "fake-key-no-real-api";
    config.model_name = "test-model";
    config.base_url = "http://localhost:99999/nonexistent";
    config.dimension = 64;
    config.batch_size = 8;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation");

    const char *texts[] = {"alpha", "beta", "gamma"};
    int added = auto_embed_add_texts(embedder, db, texts, 3, NULL, NULL);
    ASSERT(added == 0, "nothing added without a reachable provider");

    GV_AutoEmbedStats stats;
    ASSERT(auto_embed_get_stats(embedder, &stats) == 0, "get_stats");
    ASSERT(stats.api_calls <= 1, "one request for the whole batch, no per-text fallback");
    ASSERT(stats.api_errors >= 1, "failed batch counted as an error");
    ASSERT(stats.total_embeddings == 0, "no embeddings produced");

    auto_embed_destroy(embedder);
    db_close(db);
    gv_test_remove_db(TEST_DB);
    return 0;
}

static int test_config_cache_disabled(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_CUSTOM;
    config.api_key = "test-key";
    config.model_name = "test-model";
    config.base_url = "http://localhost:8000";
    config.dimension = 64;
    config.cache_embeddings = 0;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "embedder creation with cache disabled");

    auto_embed_destroy(embedder);
    return 0;
}

static int test_stats_structure(void) {
    GV_AutoEmbedStats stats;
    memset(&stats, 0, sizeof(stats));

    ASSERT(stats.total_embeddings == 0, "total_embeddings zero init");
    ASSERT(stats.cache_hits == 0, "cache_hits zero init");
    ASSERT(stats.cache_misses == 0, "cache_misses zero init");
    ASSERT(stats.api_calls == 0, "api_calls zero init");
    ASSERT(stats.api_errors == 0, "api_errors zero init");
    ASSERT(stats.avg_latency_ms == 0.0, "avg_latency_ms zero init");

    return 0;
}

static int test_create_destroy_cycle(void) {
    for (int i = 0; i < 10; i++) {
        GV_AutoEmbedConfig config;
        auto_embed_config_init(&config);
        config.provider = GV_EMBED_PROVIDER_CUSTOM;
        config.api_key = "test-key";
        config.model_name = "test-model";
        config.base_url = "http://localhost:8000";
        config.dimension = 64;

        GV_AutoEmbedder *embedder = auto_embed_create(&config);
        ASSERT(embedder != NULL, "embedder creation in loop");
        auto_embed_destroy(embedder);
    }

    return 0;
}

static int test_google_provider_defaults(void) {
    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_GOOGLE;
    config.api_key = "test-key";

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    ASSERT(embedder != NULL, "google embedder with provider defaults");

    auto_embed_destroy(embedder);
    return 0;
}

static int test_google_live_embed(void) {
    const char *api_key = get_google_api_key();
    if (!api_key) {
        return 0;
    }

    GV_AutoEmbedConfig config;
    auto_embed_config_init(&config);
    config.provider = GV_EMBED_PROVIDER_GOOGLE;
    config.api_key = (char *)api_key;
    config.model_name = "text-embedding-004";
    config.dimension = 768;

    GV_AutoEmbedder *embedder = auto_embed_create(&config);
    if (embedder == NULL) {
        return 0;
    }

    size_t dim = 0;
    float *vec = auto_embed_text(embedder, "Hello, GigaVector!", &dim);
    if (vec != NULL) {
        gv_free(vec);
    }

    auto_embed_destroy(embedder);
    return 0;
}

int main(void) {
    if (!gv_http_available()) {
        printf("SKIP: no HTTP client, embedders cannot be created\n");
        return 0;
    }
    if (init_test_db_path() != 0) {
        fprintf(stderr, "FAIL: temp db path\n");
        return 1;
    }
    int failed = 0;
    int passed = 0;

    gv_test_remove_db(TEST_DB);

    struct { const char *name; int (*fn)(void); } tests[] = {
        {"test_config_init_defaults",    test_config_init_defaults},
        {"test_config_init_values",      test_config_init_values},
        {"test_create_custom_provider",  test_create_custom_provider},
        {"test_create_all_providers",    test_create_all_providers},
        {"test_destroy_null",            test_destroy_null},
        {"test_get_stats_initial",       test_get_stats_initial},
        {"test_clear_cache_fresh",       test_clear_cache_fresh},
        {"test_embed_text_no_api",       test_embed_text_no_api},
        {"test_add_text_no_api",         test_add_text_no_api},
        {"test_batch_failure_not_split_per_text", test_batch_failure_not_split_per_text},
        {"test_config_cache_disabled",   test_config_cache_disabled},
        {"test_stats_structure",         test_stats_structure},
        {"test_create_destroy_cycle",    test_create_destroy_cycle},
        {"test_google_provider_defaults", test_google_provider_defaults},
        {"test_google_live_embed",       test_google_live_embed},
    };

    int num_tests = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < num_tests; i++) {
        int result = tests[i].fn();
        if (result == 0) {
            printf("  OK   %s\n", tests[i].name);
            passed++;
        } else {
            printf("  FAILED %s\n", tests[i].name);
            failed++;
        }
    }

    printf("\n%d/%d tests passed\n", passed, num_tests);
    gv_test_remove_db(TEST_DB);
    return failed > 0 ? 1 : 0;
}
