#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "features/graph_db.h"
#include "features/knowledge_graph.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static void put_u8(FILE *f, uint8_t v) { fputc(v, f); }
static void put_u32(FILE *f, uint32_t v) {
    for (int i = 0; i < 4; i++) fputc((int)((v >> (8 * i)) & 0xff), f);
}
static void put_u64(FILE *f, uint64_t v) {
    for (int i = 0; i < 8; i++) fputc((int)((v >> (8 * i)) & 0xff), f);
}
static void put_f32(FILE *f, float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    put_u32(f, u);
}
static void put_str(FILE *f, const char *s) {
    put_u32(f, (uint32_t)strlen(s));
    fwrite(s, 1, strlen(s), f);
}

static void wal_rec(FILE *f, uint8_t op, const uint8_t *payload, size_t len) {
    put_u8(f, op);
    put_u32(f, (uint32_t)len);
    fwrite(payload, 1, len, f);
}

static size_t enc_u64(uint8_t *b, uint64_t v) {
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i));
    return 8;
}
static size_t enc_u32(uint8_t *b, uint32_t v) {
    for (int i = 0; i < 4; i++) b[i] = (uint8_t)(v >> (8 * i));
    return 4;
}
static size_t enc_str(uint8_t *b, const char *s) {
    size_t n = strlen(s);
    enc_u32(b, (uint32_t)n);
    memcpy(b + 4, s, n);
    return 4 + n;
}

static int file_has_magic(const char *path, const char *magic) {
    char m[4];
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    int ok = fread(m, 1, 4, f) == 4 && memcmp(m, magic, 4) == 0;
    fclose(f);
    return ok;
}

static long file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static int test_legacy_snapshot_and_wal_migrate(void) {
    char path[512], wal[600];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_kg_legacy", ".gvkg") == 0, "temp path");
    snprintf(wal, sizeof(wal), "%s.wal", path);

    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "open legacy snapshot");
    fwrite("GVKG", 1, 4, f);
    put_u32(f, 1);
    put_u32(f, 2);
    put_f32(f, 0.6f);
    put_f32(f, 0.9f);
    put_u64(f, 2);
    put_u64(f, 2);
    put_u64(f, 3);
    put_u64(f, 3);
    put_u64(f, 1); put_str(f, "Alice"); put_str(f, "Person");
    put_u8(f, 1); put_f32(f, 1.0f); put_f32(f, 0.0f);
    put_f32(f, 0.5f); put_u64(f, 111);
    put_u32(f, 1); put_str(f, "role"); put_str(f, "eng");
    put_u64(f, 2); put_str(f, "ACME"); put_str(f, "Company");
    put_u8(f, 0); put_f32(f, 1.0f); put_u64(f, 112); put_u32(f, 0);
    put_u64(f, 1); put_u64(f, 1); put_u64(f, 2); put_str(f, "works_at");
    put_f32(f, 0.75f); put_u64(f, 222);
    put_u32(f, 1); put_str(f, "chunk_id"); put_str(f, "doc:1");
    put_u64(f, 2); put_u64(f, 1); put_u64(f, 99); put_str(f, "ghost");
    put_f32(f, 1.0f); put_u64(f, 223);
    put_u32(f, 1); put_str(f, "k"); put_str(f, "v");
    fclose(f);

    f = fopen(wal, "wb");
    ASSERT(f != NULL, "open legacy wal");
    uint8_t b[128];
    size_t n = enc_u64(b, 3);
    n += enc_str(b + n, "Bob");
    n += enc_str(b + n, "Person");
    b[n++] = 0;
    wal_rec(f, 1, b, n);
    n = enc_u64(b, 3);
    n += enc_u64(b + n, 3);
    n += enc_str(b + n, "knows");
    n += enc_u64(b + n, 1);
    float w = 1.0f;
    uint32_t wb;
    memcpy(&wb, &w, 4);
    n += enc_u32(b + n, wb);
    wal_rec(f, 3, b, n);
    n = enc_u64(b, 3);
    n += enc_str(b + n, "age");
    n += enc_str(b + n, "30");
    wal_rec(f, 5, b, n);
    fclose(f);

    GV_KnowledgeGraph *kg = kg_load(path);
    ASSERT(kg != NULL, "legacy load");
    GV_KGStats st;
    ASSERT(kg_get_stats(kg, &st) == 0, "stats");
    ASSERT(st.entity_count == 3 && st.relation_count == 2, "legacy WAL replayed, dangling relation dropped");
    const GV_KGEntity *a = kg_get_entity(kg, 1);
    ASSERT(a && strcmp(a->name, "Alice") == 0 && strcmp(a->type, "Person") == 0, "legacy entity");
    ASSERT(a->embedding && a->dimension == 2 && a->embedding[0] == 1.0f, "legacy embedding");
    ASSERT(fabsf(a->confidence - 0.5f) < 1e-6f && a->created_at == 111, "legacy confidence/created_at");
    ASSERT(kg_get_entity_prop(kg, 1, "role") && strcmp(kg_get_entity_prop(kg, 1, "role"), "eng") == 0,
           "legacy entity prop");
    ASSERT(kg_get_entity_prop(kg, 3, "age") && strcmp(kg_get_entity_prop(kg, 3, "age"), "30") == 0,
           "legacy WAL prop");
    const GV_KGRelation *r = kg_get_relation(kg, 1);
    ASSERT(r && fabsf(r->weight - 0.75f) < 1e-6f && r->created_at == 222, "legacy relation");
    GV_KGTriple t[4];
    int nt = kg_query_triples_by_chunk(kg, "doc:1", t, 4);
    ASSERT(nt == 1, "legacy chunk index rebuilt");
    kg_free_triples(t, (size_t)nt);
    uint64_t path_ids[4];
    ASSERT(kg_shortest_path(kg, 3, 2, path_ids, 4) == 3, "Bob-knows-Alice-works_at-ACME path");

    ASSERT(file_has_magic(path, "GVGR"), "snapshot rewritten in unified format");
    ASSERT(file_size(wal) <= 0, "legacy WAL folded into the snapshot");

    uint64_t carol = kg_add_entity(kg, "Carol", "Person", NULL, 0);
    ASSERT(carol >= 4, "new ids continue past legacy ids");
    ASSERT(kg_add_relation(kg, carol, "knows", 3, 1.0f) != 0, "new relation");
    kg_destroy(kg);

    kg = kg_load(path);
    ASSERT(kg != NULL, "reload migrated snapshot + unified WAL");
    ASSERT(kg_get_stats(kg, &st) == 0 && st.entity_count == 4 && st.relation_count == 3,
           "post-migration appends replayed");
    a = kg_get_entity(kg, 1);
    ASSERT(a && a->embedding && a->dimension == 2 && a->created_at == 111, "KG extension survives round trip");
    kg_destroy(kg);
    unlink(path);
    unlink(wal);
    return 0;
}

static int test_name_is_node_prop(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    ASSERT(kg != NULL, "create");
    uint64_t e = kg_add_entity(kg, "Alice", "Person", NULL, 0);
    ASSERT(e, "add");
    ASSERT(kg_set_entity_prop(kg, e, "name", "Alicia") == 0, "rename via prop");
    uint64_t ids[4];
    ASSERT(kg_find_entities_by_name(kg, "Alice", ids, 4) == 0, "old name gone from index");
    ASSERT(kg_find_entities_by_name(kg, "Alicia", ids, 4) == 1 && ids[0] == e, "new name indexed");
    ASSERT(strcmp(kg_get_entity(kg, e)->name, "Alicia") == 0, "entity view follows rename");
    ASSERT(kg_remove_entity_prop(kg, e, "name") != 0, "name cannot be removed");
    ASSERT(kg_set_entity_prop_int64(kg, e, "name", 5) != 0, "name cannot become non-string");
    kg_destroy(kg);
    return 0;
}

static int test_typed_props_durable(void) {
    char path[512], wal[600];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_kg_typed", ".gvkg") == 0, "temp path");
    snprintf(wal, sizeof(wal), "%s.wal", path);
    GV_KnowledgeGraph *kg = kg_create(NULL);
    ASSERT(kg && kg_save(kg, path) == 0 && kg_wal_attach(kg, path) == 0, "attach");
    uint64_t a = kg_add_entity(kg, "A", "T", NULL, 0);
    uint64_t b = kg_add_entity(kg, "B", "T", NULL, 0);
    uint64_t r = kg_add_relation(kg, a, "rel", b, 1.0f);
    ASSERT(a && b && r, "populate");
    ASSERT(kg_set_entity_prop_int64(kg, a, "age", 42) == 0, "int64");
    ASSERT(kg_set_entity_prop_bool(kg, a, "vip", 1) == 0, "bool");
    ASSERT(kg_set_relation_prop_float64(kg, r, "score", 2.5) == 0, "float64");
    kg_destroy(kg);

    kg = kg_load(path);
    ASSERT(kg != NULL, "replay");
    ASSERT(kg_get_entity_prop_int64(kg, a, "age", -1) == 42, "int64 replayed typed");
    ASSERT(kg_get_entity_prop_bool(kg, a, "vip", 0) == 1, "bool replayed typed");
    ASSERT(kg_get_relation_prop_float64(kg, r, "score", 0.0) == 2.5, "float64 replayed typed");
    ASSERT(kg_save(kg, path) == 0, "save typed snapshot");
    kg_destroy(kg);
    kg = kg_load(path);
    ASSERT(kg && kg_get_entity_prop_int64(kg, a, "age", -1) == 42, "typed prop survives snapshot");
    kg_destroy(kg);
    unlink(path);
    unlink(wal);
    return 0;
}

static int test_graph_typed_prop_wal(void) {
    char path[512], wal[600];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_gdb_typed", ".gvgr") == 0, "temp path");
    snprintf(wal, sizeof(wal), "%s.wal", path);
    GV_GraphDB *g = graph_create(NULL);
    ASSERT(g && graph_save(g, path) == 0 && graph_wal_attach(g, path) == 0, "attach");
    uint64_t n = graph_add_node(g, "X");
    ASSERT(n && graph_set_node_prop_int64(g, n, "v", 7) == 0, "typed set");
    graph_destroy(g);
    g = graph_load(path);
    ASSERT(g && graph_get_node_prop_int64(g, n, "v", -1) == 7, "typed prop replayed");
    graph_destroy(g);
    unlink(path);
    unlink(wal);
    return 0;
}

static int test_kg_graph_analytics(void) {
    GV_KnowledgeGraph *kg = kg_create(NULL);
    ASSERT(kg != NULL, "create");
    uint64_t hub = kg_add_entity(kg, "hub", "N", NULL, 0);
    uint64_t s[3];
    for (int i = 0; i < 3; i++) {
        char nm[8];
        snprintf(nm, sizeof(nm), "s%d", i);
        s[i] = kg_add_entity(kg, nm, "N", NULL, 0);
        ASSERT(s[i] && kg_add_relation(kg, s[i], "to", hub, 1.0f), "spoke");
    }
    const GV_GraphDB *g = kg_graph(kg);
    ASSERT(g != NULL, "kg_graph");
    ASSERT(graph_node_count(g) == 4, "entities are graph nodes");
    ASSERT(graph_degree(g, hub) == 3, "relations are graph edges");
    const GV_GraphNode *node = graph_get_node(g, hub);
    ASSERT(node && strcmp(node->label, "N") == 0, "type is the node label");
    ASSERT(graph_get_node_prop(g, hub, "name") && strcmp(graph_get_node_prop(g, hub, "name"), "hub") == 0,
           "name is a node property");
    ASSERT(graph_pagerank(g, hub, 20, 0.85f) > graph_pagerank(g, s[0], 20, 0.85f), "pagerank on KG");
    kg_destroy(kg);
    return 0;
}

int main(void) {
    if (test_legacy_snapshot_and_wal_migrate() != 0) return 1;
    printf("ok: legacy GVKG snapshot + WAL migration\n");
    if (test_name_is_node_prop() != 0) return 1;
    printf("ok: name is a node property\n");
    if (test_typed_props_durable() != 0) return 1;
    printf("ok: typed KG props durable\n");
    if (test_graph_typed_prop_wal() != 0) return 1;
    printf("ok: graph typed props WAL-logged\n");
    if (test_kg_graph_analytics() != 0) return 1;
    printf("ok: graph analytics on KG storage\n");
    printf("All KG-unified tests PASSED\n");
    return 0;
}
