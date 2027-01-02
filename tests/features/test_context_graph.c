#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>
#include "core/utils.h"

#include "features/context_graph.h"
#include "features/knowledge_graph.h"
#include "multimodal/llm.h"
#include "core/log.h"
#include "../../src/features/context_graph.c"

static char *g_prompts[2];
static int g_prompt_count;

/** @brief Stands in for the LLM of the context graph compiled above: keeps the prompt and names 60 long entities. */
int llm_generate_response(GV_LLM *llm, const GV_LLMMessage *messages, size_t message_count,
                          const char *response_format, GV_LLMResponse *response) {
    (void)llm;
    (void)response_format;
    assert(message_count == 2 && g_prompt_count < 2);
    g_prompts[g_prompt_count++] = gv_dup_cstr(messages[1].content);
    memset(response, 0, sizeof(*response));
    char *reply = (char *)gv_alloc(16384);
    assert(reply != NULL);
    size_t n = (size_t)snprintf(reply, 16384, "{\"entities\": [");
    for (int i = 0; i < 60; i++) {
        n += (size_t)snprintf(reply + n, 16384 - n, "%s{\"entity\": \"%0150d\"}", i ? ", " : "", i);
    }
    snprintf(reply + n, 16384 - n, "]}");
    response->content = reply;
    return 0;
}

static void test_context_graph_create_destroy(void) {
    GV_ContextGraphConfig config = context_graph_config_default();
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);
    
    context_graph_destroy(graph);
}

static void test_context_graph_add_entities(void) {
    GV_ContextGraphConfig config = context_graph_config_default();
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);
    
    GV_GraphEntity entities[2];
    memset(entities, 0, sizeof(entities));
    
    entities[0].name = gv_dup_cstr("Alice");
    entities[0].entity_type = GV_ENTITY_TYPE_PERSON;
    entities[0].created = time(NULL);
    entities[0].updated = time(NULL);
    entities[0].mentions = 1;
    entities[0].embedding = NULL;
    entities[0].embedding_dim = 0;
    
    entities[1].name = gv_dup_cstr("Bob");
    entities[1].entity_type = GV_ENTITY_TYPE_PERSON;
    entities[1].created = time(NULL);
    entities[1].updated = time(NULL);
    entities[1].mentions = 1;
    entities[1].embedding = NULL;
    entities[1].embedding_dim = 0;
    
    assert(context_graph_add_entities(graph, entities, 2) == 0);
    
    gv_free(entities[0].name);
    gv_free(entities[1].name);
    context_graph_destroy(graph);
}

static void test_context_graph_add_relationships(void) {
    GV_ContextGraphConfig config = context_graph_config_default();
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);
    
    GV_GraphEntity entities[2];
    memset(entities, 0, sizeof(entities));
    
    entities[0].name = gv_dup_cstr("Alice");
    entities[0].entity_type = GV_ENTITY_TYPE_PERSON;
    entities[1].name = gv_dup_cstr("Bob");
    entities[1].entity_type = GV_ENTITY_TYPE_PERSON;
    
    context_graph_add_entities(graph, entities, 2);
    
    GV_GraphRelationship rel;
    memset(&rel, 0, sizeof(rel));
    rel.source_entity_id = gv_dup_cstr("ent_Alice");
    rel.destination_entity_id = gv_dup_cstr("ent_Bob");
    rel.relationship_type = gv_dup_cstr("knows");
    rel.created = time(NULL);
    rel.updated = time(NULL);
    rel.mentions = 1;
    
    assert(context_graph_add_relationships(graph, &rel, 1) == 0);
    
    assert(context_graph_add_relationships(graph, &rel, 1) == 0);

    GV_GraphQueryResult results[10];
    int count = context_graph_get_related(graph, "ent_Alice", 1, results, 10);
    assert(count == 1);
    assert(strcmp(results[0].source_name, "Alice") == 0);
    assert(strcmp(results[0].relationship_type, "knows") == 0);
    assert(strcmp(results[0].destination_name, "Bob") == 0);
    assert(results[0].similarity == 1.0f);
    for (int i = 0; i < count; i++) {
        graph_query_result_free(&results[i]);
    }

    count = context_graph_get_related(graph, "ent_2", 1, results, 10);
    assert(count == 1);
    assert(strcmp(results[0].source_name, "Alice") == 0);
    graph_query_result_free(&results[0]);

    const GV_KnowledgeGraph *kg = context_graph_kg(graph);
    GV_KGStats stats;
    assert(kg_get_stats(kg, &stats) == 0);
    assert(stats.entity_count == 2 && stats.relation_count == 1);
    assert(kg_get_relation_prop_int64(kg, 1, "mentions", 0) == 2);
    gv_free(entities[0].name);
    gv_free(entities[1].name);
    gv_free(rel.source_entity_id);
    gv_free(rel.destination_entity_id);
    gv_free(rel.relationship_type);
    context_graph_destroy(graph);
}

static void test_context_graph_search(void) {
    GV_ContextGraphConfig config = context_graph_config_default();
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);
    
    GV_GraphEntity entity;
    memset(&entity, 0, sizeof(entity));
    entity.name = gv_dup_cstr("TestEntity");
    entity.entity_type = GV_ENTITY_TYPE_PERSON;
    float *embedding = (float *)gv_alloc(128 * sizeof(float));
    for (int i = 0; i < 128; i++) {
        embedding[i] = 0.1f;
    }
    entity.embedding = embedding;
    entity.embedding_dim = 128;
    
    context_graph_add_entities(graph, &entity, 1);
    
    float query[128];
    for (int i = 0; i < 128; i++) {
        query[i] = 0.1f;
    }
    
    GV_GraphQueryResult results[10];
    int count = context_graph_search(graph, query, 128, NULL, NULL, NULL, results, 10);
    assert(count == 0);

    GV_GraphEntity other;
    memset(&other, 0, sizeof(other));
    other.name = "Other";
    other.entity_type = GV_ENTITY_TYPE_CONCEPT;
    assert(context_graph_add_entities(graph, &other, 1) == 0);
    GV_GraphRelationship rel;
    memset(&rel, 0, sizeof(rel));
    rel.source_entity_id = "TestEntity";
    rel.destination_entity_id = "Other";
    rel.relationship_type = "mentions";
    assert(context_graph_add_relationships(graph, &rel, 1) == 0);

    count = context_graph_search(graph, query, 128, NULL, NULL, NULL, results, 10);
    assert(count == 1);
    assert(strcmp(results[0].source_name, "TestEntity") == 0);
    assert(strcmp(results[0].relationship_type, "mentions") == 0);
    assert(strcmp(results[0].destination_name, "Other") == 0);
    assert(results[0].similarity > 0.99f);
    graph_query_result_free(&results[0]);

    assert(context_graph_search(graph, query, 128, "someone", NULL, NULL, results, 10) == 0);

    float small[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    GV_GraphEntity odd;
    memset(&odd, 0, sizeof(odd));
    odd.name = "Odd";
    odd.embedding = small;
    odd.embedding_dim = 4;
    assert(context_graph_add_entities(graph, &odd, 1) == 0);
    rel.source_entity_id = "Odd";
    assert(context_graph_add_relationships(graph, &rel, 1) == 0);
    count = context_graph_search(graph, small, 4, NULL, NULL, NULL, results, 10);
    assert(count == 1);
    assert(strcmp(results[0].source_name, "Odd") == 0);
    graph_query_result_free(&results[0]);

    gv_free(entity.name);
    gv_free(embedding);
    context_graph_destroy(graph);
}

static void add_named(GV_ContextGraph *graph, const char *name, const char *user_id) {
    GV_GraphEntity e;
    memset(&e, 0, sizeof(e));
    e.name = (char *)name;
    e.user_id = (char *)user_id;
    assert(context_graph_add_entities(graph, &e, 1) == 0);
}

static void link(GV_ContextGraph *graph, const char *src, const char *type, const char *dst) {
    GV_GraphRelationship r;
    memset(&r, 0, sizeof(r));
    r.source_entity_id = (char *)src;
    r.destination_entity_id = (char *)dst;
    r.relationship_type = (char *)type;
    assert(context_graph_add_relationships(graph, &r, 1) == 0);
}

static int related_count(GV_ContextGraph *graph, const char *id, size_t depth) {
    GV_GraphQueryResult results[16];
    int count = context_graph_get_related(graph, id, depth, results, 16);
    for (int i = 0; i < count; i++) {
        graph_query_result_free(&results[i]);
    }
    return count;
}

static void test_context_graph_dedup_traversal_delete(void) {
    GV_ContextGraph *graph = context_graph_create(NULL);
    assert(graph != NULL);
    add_named(graph, "A", "u1");
    add_named(graph, "A", "u1");
    add_named(graph, "A", NULL);
    add_named(graph, "A", "u2");
    const GV_KnowledgeGraph *kg = context_graph_kg(graph);
    GV_KGStats stats;
    assert(kg_get_stats(kg, &stats) == 0 && stats.entity_count == 2);
    assert(kg_get_entity_prop_int64(kg, 1, "mentions", 0) == 3);
    assert(kg_get_entity_prop_int64(kg, 2, "mentions", 0) == 1);

    add_named(graph, "B", NULL);
    add_named(graph, "C", NULL);
    link(graph, "ent_A", "knows", "ent_B");
    link(graph, "ent_B", "knows", "ent_C");
    link(graph, "ent_A", "knows", "ent_missing");

    assert(related_count(graph, "ent_1", 0) == 0);
    assert(related_count(graph, "ent_1", 1) == 1);
    assert(related_count(graph, "ent_1", 2) == 2);
    assert(related_count(graph, "B", 1) == 2);
    assert(related_count(graph, "ent_missing", 3) == 0);

    const char *rels[] = { "rel_2", "bogus" };
    assert(context_graph_delete_relationships(graph, rels, 2) == 0);
    assert(related_count(graph, "ent_1", 3) == 1);

    const char *ents[] = { "ent_3" };
    assert(context_graph_delete_entities(graph, ents, 1) == 0);
    assert(related_count(graph, "ent_1", 3) == 0);
    assert(kg_get_stats(kg, &stats) == 0 && stats.entity_count == 3 && stats.relation_count == 0);
    context_graph_destroy(graph);
}

static void test_context_graph_prompt_full_length(void) {
    GV_ContextGraphConfig config = context_graph_config_default();
    int llm;
    config.llm = &llm;
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);

    size_t len = 20000;
    char *text = (char *)gv_alloc(len + 1);
    assert(text != NULL);
    memset(text, 'w', len);
    memcpy(text + len - 8, "THE_TAIL", 9);

    GV_GraphEntity *entities;
    GV_GraphRelationship *relationships;
    size_t entity_count, relationship_count;
    assert(context_graph_extract(graph, text, "u1", NULL, NULL, &entities, &entity_count, &relationships,
                                 &relationship_count) == 0);
    assert(g_prompt_count == 2 && entity_count == 60 && relationship_count == 0);
    for (int i = 0; i < 2; i++) {
        assert(strstr(g_prompts[i], text) != NULL);
        assert(strstr(g_prompts[i], "use 'u1' as") != NULL);
    }
    assert(strstr(g_prompts[0], "Return a JSON object in this format:") != NULL);
    assert(strstr(g_prompts[1], "Relationship types should be concise") != NULL);
    for (size_t i = 0; i < entity_count; i++) {
        assert(strstr(g_prompts[1], entities[i].name) != NULL);
        graph_entity_free(&entities[i]);
    }
    gv_free(entities);
    gv_free(g_prompts[0]);
    gv_free(g_prompts[1]);
    gv_free(text);
    context_graph_destroy(graph);
}

static int g_warnings;

/** @brief Counts the warnings. */
static void count_warnings(int level, const char *file, int line, const char *msg, void *ctx) {
    (void)ctx;
    (void)file;
    (void)line;
    (void)msg;
    if (level == GV_LOG_WARN) g_warnings++;
}

static void test_context_graph_prompt_bounded(void) {
    GV_ContextGraphConfig config = context_graph_config_default();
    int llm;
    config.llm = &llm;
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);
    gv_log_set_level(GV_LOG_WARN);
    gv_log_set_hook(count_warnings, NULL);

    size_t len = CG_PROMPT_TEXT_MAX * 4;
    char *text = (char *)gv_alloc(len + 1);
    assert(text != NULL);
    for (size_t i = 0; i < len; i++) text[i] = "\xe2\x82\xac"[i % 3];
    text[len] = '\0';

    GV_GraphEntity *entities;
    GV_GraphRelationship *relationships;
    size_t entity_count, relationship_count;
    g_prompt_count = 0;
    assert(context_graph_extract(graph, text, "u1", NULL, NULL, &entities, &entity_count, &relationships,
                                 &relationship_count) == 0);
    assert(g_prompt_count == 2 && g_warnings == 1);
    size_t whole = CG_PROMPT_TEXT_MAX / 3 * 3;
    for (int i = 0; i < 2; i++) {
        const char *at = strstr(g_prompts[i], "\n\nText: ");
        assert(at != NULL && strncmp(at + 8, text, whole) == 0 && strncmp(at + 8 + whole, "\n\n", 2) == 0);
        gv_free(g_prompts[i]);
    }
    for (size_t i = 0; i < entity_count; i++) graph_entity_free(&entities[i]);
    gv_free(entities);

    text[CG_PROMPT_TEXT_MAX] = '\0';
    assert(cg_prompt_text_len(text) == CG_PROMPT_TEXT_MAX && g_warnings == 1);

    enum { NAMES = CG_PROMPT_ENTITIES_MAX / 100 * 2 };
    GV_GraphEntity *many = (GV_GraphEntity *)gv_calloc(NAMES, sizeof(*many));
    char *huge = (char *)gv_alloc(CG_PROMPT_ENTITIES_MAX + 2);
    assert(many != NULL && huge != NULL);
    memset(huge, 'h', CG_PROMPT_ENTITIES_MAX + 1);
    huge[CG_PROMPT_ENTITIES_MAX + 1] = '\0';
    char name[101];
    snprintf(name, sizeof(name), "%0100d", 7);
    many[0].name = huge;
    for (size_t i = 1; i < NAMES; i++) many[i].name = name;
    char *names = cg_entity_names(many, NAMES);
    assert(names != NULL && g_warnings == 2);
    size_t listed = strlen(names);
    assert(listed <= CG_PROMPT_ENTITIES_MAX && listed > CG_PROMPT_ENTITIES_MAX - 102 && (listed + 2) % 102 == 0);
    assert(strncmp(names, name, 100) == 0 && strcmp(names + listed - 100, name) == 0);
    gv_free(names);
    gv_free(huge);
    gv_free(many);
    gv_log_set_hook(NULL, NULL);
    gv_log_set_level(GV_LOG_ERROR);
    gv_free(text);
    context_graph_destroy(graph);
}

static void test_context_graph_scoped_search(void) {
    enum { USERS = 40, PER = 10, N = USERS * PER };
    GV_ContextGraphConfig config = context_graph_config_default();
    config.embedding_dimension = 2;
    config.similarity_threshold = -1.0;
    GV_ContextGraph *graph = context_graph_create(&config);
    assert(graph != NULL);
    char name[16], user[16], ref[24];
    const float query[2] = { 1.0f, 0.0f };
    for (int i = 0; i < N; i++) {
        int rank = i % PER;
        float v[2] = { 1.0f, rank >= 8 ? 8.0f : (float)rank };
        GV_GraphEntity e = { 0 };
        snprintf(name, sizeof(name), "n%d", i);
        snprintf(user, sizeof(user), "u%d", i / PER);
        e.name = name;
        e.user_id = user;
        e.embedding = v;
        e.embedding_dim = 2;
        assert(context_graph_add_entities(graph, &e, 1) == 0);
        GV_GraphRelationship r = { 0 };
        snprintf(ref, sizeof(ref), "name:n%d", i);
        r.source_entity_id = ref;
        r.destination_entity_id = "name:n0";
        r.relationship_type = "k";
        assert(context_graph_add_relationships(graph, &r, 1) == 0);
    }
    GV_GraphQueryResult all[N], got[PER];
    int n_all = context_graph_search(graph, query, 2, NULL, NULL, NULL, all, N);
    assert(n_all == N);
    for (int max = 1; max <= PER; max++) {
        int n = context_graph_search(graph, query, 2, "u7", NULL, NULL, got, (size_t)max), at = 0;
        assert(n == max);
        for (int i = 0; i < n; i++) {
            while (at < n_all && atoi(all[at].source_name + 1) / PER != 7) at++;
            assert(at < n_all && strcmp(got[i].source_name, all[at++].source_name) == 0);
            graph_query_result_free(&got[i]);
        }
    }
    for (int i = 0; i < n_all; i++) graph_query_result_free(&all[i]);
    context_graph_destroy(graph);
}

static void test_json_parsing(void) {
}

int main(void) {
    test_context_graph_create_destroy();
    test_context_graph_add_entities();
    test_context_graph_add_relationships();
    test_context_graph_search();
    test_context_graph_dedup_traversal_delete();
    test_context_graph_prompt_full_length();
    test_context_graph_prompt_bounded();
    test_context_graph_scoped_search();
    test_json_parsing();
    return 0;
}

