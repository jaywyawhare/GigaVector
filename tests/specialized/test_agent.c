#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "storage/database.h"
#include "specialized/agent.h"
#include "../test_tmp.h"
#include "../../src/specialized/agent.c"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static char test_db[512];

static int init_test_db_path(void) {
    return gv_test_make_temp_path(test_db, sizeof(test_db), "gv_test_agent", ".bin");
}

static GV_Database *create_test_db(void) {
    if (init_test_db_path() != 0) {
        return NULL;
    }
    gv_test_remove_db(test_db);
    return db_open(test_db, 4, GV_INDEX_TYPE_FLAT);
}

static int test_agent_create_no_llm(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "database creation");

    GV_AgentConfig config = {0};
    config.agent_type = GV_AGENT_QUERY;
    config.llm_provider = "openai";
    config.api_key = "test-key-not-real";
    config.model = "test-model";
    config.temperature = 0.5f;
    config.max_retries = 3;

    GV_Agent *agent = agent_create(db, &config);
    if (agent != NULL) {
        agent_destroy(agent);
    }

    db_close(db);
    gv_test_remove_db(test_db);
    return 0;
}

static int test_agent_destroy_null(void) {
    agent_destroy(NULL);
    return 0;
}

static int test_agent_create_null_params(void) {
    GV_AgentConfig config = {0};
    config.agent_type = GV_AGENT_QUERY;
    config.llm_provider = "openai";
    config.api_key = "test-key";
    config.model = "test-model";

    GV_Agent *agent = agent_create(NULL, &config);
    ASSERT(agent == NULL, "agent creation with NULL db should fail");

    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "database creation");
    agent = agent_create(db, NULL);
    ASSERT(agent == NULL, "agent creation with NULL config should fail");

    db_close(db);
    gv_test_remove_db(test_db);
    return 0;
}

static int test_agent_create_null_api_key(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "database creation");

    GV_AgentConfig config = {0};
    config.agent_type = GV_AGENT_QUERY;
    config.llm_provider = "openai";
    config.api_key = NULL;
    config.model = "test-model";

    GV_Agent *agent = agent_create(db, &config);
    ASSERT(agent == NULL, "agent creation with NULL api_key should fail");

    db_close(db);
    gv_test_remove_db(test_db);
    return 0;
}

static int test_agent_free_result_null(void) {
    agent_free_result(NULL);
    return 0;
}

static int test_agent_config_fields(void) {
    GV_AgentConfig config;
    memset(&config, 0, sizeof(config));

    ASSERT(config.agent_type == 0, "default agent_type should be 0 (QUERY)");
    ASSERT(config.llm_provider == NULL, "default llm_provider should be NULL");
    ASSERT(config.api_key == NULL, "default api_key should be NULL");
    ASSERT(config.model == NULL, "default model should be NULL");
    ASSERT(config.temperature == 0.0f, "default temperature should be 0.0");
    ASSERT(config.max_retries == 0, "default max_retries should be 0");
    ASSERT(config.system_prompt_override == NULL, "default system_prompt_override should be NULL");

    config.agent_type = GV_AGENT_PERSONALIZE;
    config.llm_provider = "anthropic";
    config.api_key = "sk-test-key-12345";
    config.model = "claude-3";
    config.temperature = 0.7f;
    config.max_retries = 5;
    config.system_prompt_override = "You are a helpful assistant.";

    ASSERT(config.agent_type == GV_AGENT_PERSONALIZE, "agent_type should be PERSONALIZE");
    ASSERT(strcmp(config.llm_provider, "anthropic") == 0, "llm_provider check");
    ASSERT(strcmp(config.api_key, "sk-test-key-12345") == 0, "api_key check");
    ASSERT(strcmp(config.model, "claude-3") == 0, "model check");
    ASSERT(config.temperature > 0.69f && config.temperature < 0.71f, "temperature check");
    ASSERT(config.max_retries == 5, "max_retries check");
    ASSERT(strcmp(config.system_prompt_override, "You are a helpful assistant.") == 0, "system_prompt check");

    return 0;
}

static int test_agent_result_structure(void) {
    GV_AgentResult result;
    memset(&result, 0, sizeof(result));

    ASSERT(result.success == 0, "default success should be 0");
    ASSERT(result.response_text == NULL, "default response_text should be NULL");
    ASSERT(result.result_indices == NULL, "default result_indices should be NULL");
    ASSERT(result.result_distances == NULL, "default result_distances should be NULL");
    ASSERT(result.result_count == 0, "default result_count should be 0");
    ASSERT(result.generated_filter == NULL, "default generated_filter should be NULL");
    ASSERT(result.error_message == NULL, "default error_message should be NULL");

    return 0;
}

static int test_agent_type_enums(void) {
    ASSERT(GV_AGENT_QUERY == 0, "GV_AGENT_QUERY == 0");
    ASSERT(GV_AGENT_TRANSFORM == 1, "GV_AGENT_TRANSFORM == 1");
    ASSERT(GV_AGENT_PERSONALIZE == 2, "GV_AGENT_PERSONALIZE == 2");
    return 0;
}

static int test_agent_schema_hint_null(void) {
    agent_set_schema_hint(NULL, "{}");
    agent_set_schema_hint(NULL, NULL);
    return 0;
}

static int test_agent_schema_hint_keeps_override(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "database creation");

    char override[] = "Answer only about ships.";
    GV_AgentConfig config = {0};
    config.agent_type = GV_AGENT_QUERY;
    config.llm_provider = "openai";
    config.api_key = "sk-test123456789012345678901234567890";
    config.model = "test-model";
    config.system_prompt_override = override;
    GV_Agent *agent = agent_create(db, &config);
    ASSERT(agent != NULL, "agent creation");
    memset(override, 'x', sizeof(override) - 1);

    const char *hints[] = {"{\"fields\": [\"hull\"]}", "{\"fields\": [\"mast\"]}"};
    for (int i = 0; i < 2; i++) {
        agent_set_schema_hint(agent, hints[i]);
        ASSERT(strncmp(agent->system_prompt, "Answer only about ships.", 24) == 0, "override kept");
        ASSERT(strstr(agent->system_prompt, hints[i]) != NULL, "schema described");
    }
    ASSERT(strstr(agent->system_prompt, hints[0]) == NULL, "old schema dropped");

    agent_destroy(agent);
    db_close(db);
    gv_test_remove_db(test_db);
    return 0;
}

static int test_agent_all_types_no_llm(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "database creation");

    int types[] = {GV_AGENT_QUERY, GV_AGENT_TRANSFORM, GV_AGENT_PERSONALIZE};
    for (int i = 0; i < 3; i++) {
        GV_AgentConfig config = {0};
        config.agent_type = types[i];
        config.llm_provider = "openai";
        config.api_key = "fake-key";
        config.model = "test-model";
        config.temperature = 0.0f;
        config.max_retries = 1;

        GV_Agent *agent = agent_create(db, &config);
        if (agent != NULL) {
            agent_destroy(agent);
        }
    }

    db_close(db);
    gv_test_remove_db(test_db);
    return 0;
}

static int test_agent_create_google_provider(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "database creation");

    GV_AgentConfig config = {0};
    config.agent_type = GV_AGENT_QUERY;
    config.llm_provider = "google";
    config.api_key = "test-key-not-real";
    config.model = "gemini-2.5-flash";
    config.temperature = 0.0f;
    config.max_retries = 1;

    GV_Agent *agent = agent_create(db, &config);
    if (agent != NULL) {
        agent_destroy(agent);
    }

    db_close(db);
    gv_test_remove_db(test_db);
    return 0;
}

int main(void) {
    if (init_test_db_path() != 0) {
        fprintf(stderr, "FAIL: temp db path\n");
        return 1;
    }
    int failed = 0, passed = 0;
    gv_test_remove_db(test_db);

    struct { const char *name; int (*fn)(void); } tests[] = {
        {"test_agent_create_no_llm",       test_agent_create_no_llm},
        {"test_agent_destroy_null",        test_agent_destroy_null},
        {"test_agent_create_null_params",  test_agent_create_null_params},
        {"test_agent_create_null_api_key", test_agent_create_null_api_key},
        {"test_agent_free_result_null",    test_agent_free_result_null},
        {"test_agent_config_fields",       test_agent_config_fields},
        {"test_agent_result_structure",    test_agent_result_structure},
        {"test_agent_type_enums",          test_agent_type_enums},
        {"test_agent_schema_hint_null",    test_agent_schema_hint_null},
        {"test_agent_schema_hint_keeps_override", test_agent_schema_hint_keeps_override},
        {"test_agent_all_types_no_llm",    test_agent_all_types_no_llm},
        {"test_agent_create_google_provider", test_agent_create_google_provider},
    };

    int num_tests = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < num_tests; i++) {
        int result = tests[i].fn();
        if (result == 0) { printf("  OK   %s\n", tests[i].name); passed++; }
        else { printf("  FAILED %s\n", tests[i].name); failed++; }
    }

    printf("\n%d/%d tests passed\n", passed, num_tests);
    gv_test_remove_db(test_db);
    return failed > 0 ? 1 : 0;
}
