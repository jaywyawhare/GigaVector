/**
 * @file test_openapi.c
 * @brief clients/openapi.json describes exactly the routes the server answers.
 */
#include "rest_step.h"

#include "api/api_policy.h"
#include "api/rest_internal.h"
#include "features/json.h"

static GV_JsonValue *g_spec;

/** @brief Read clients/openapi.json, looking upwards from the test binary. */
static GV_JsonValue *spec_load(const char *argv0) {
    char base[4096];
    snprintf(base, sizeof(base), "%s", argv0);
    FILE *f = fopen("clients/openapi.json", "rb");
    for (char *cut; !f && ((cut = strrchr(base, '/')) || (cut = strrchr(base, '\\')));) {
        *cut = '\0';
        char path[4200];
        snprintf(path, sizeof(path), "%s/clients/openapi.json", base);
        f = fopen(path, "rb");
    }
    if (!f) return NULL;
    size_t cap = 1u << 21;
    char *text = (char *)gv_alloc(cap);
    size_t n = text ? fread(text, 1, cap - 1, f) : 0;
    fclose(f);
    GV_JsonValue *v = NULL;
    if (text) {
        text[n] = '\0';
        v = gv_json_parse(text, NULL);
    }
    gv_free(text);
    return v;
}

static const char *method_key(GV_HttpMethod m) {
    return m == GV_HTTP_GET ? "get" : m == GV_HTTP_POST ? "post" : m == GV_HTTP_PUT ? "put" : "delete";
}

static const char *perm_key(uint32_t perm) {
    return perm == 0 ? "none" : perm == GV_API_PERM_READ ? "read" : perm == GV_API_PERM_WRITE ? "write"
         : perm == GV_API_PERM_DELETE ? "delete" : "admin";
}

/** @brief Check that @p path describes @p route; 1 when it does. */
static int described(const char *path, const GV_RestRoute *route) {
    const GV_JsonValue *item = gv_json_object_get(gv_json_object_get(g_spec, "paths"), path);
    const GV_JsonValue *op = gv_json_object_get(item, method_key(route->method));
    const char *perm = gv_json_get_string(gv_json_object_get(op, "x-permission"));
    if (perm && strcmp(perm, perm_key(route->perm)) == 0) return 1;
    fprintf(stderr, "%s %s: %s\n", method_key(route->method), path, perm ? perm : "not described");
    g_failed++;
    return 0;
}

static void test_every_route_is_described(void) {
    size_t n, want = 0, have = 0;
    const GV_RestRoute *routes = rest_routes(&n);
    for (size_t i = 0; i < n; i++) {
        want += (size_t)described(routes[i].path, &routes[i]);
        if (!(routes[i].flags & GV_ROUTE_COLLECTION)) continue;
        char path[256];
        snprintf(path, sizeof(path), "/collections/{collection}%s", routes[i].path);
        want += (size_t)described(path, &routes[i]);
    }
    const GV_JsonValue *paths = gv_json_object_get(g_spec, "paths");
    for (size_t i = 0; i < gv_json_object_length(paths); i++) {
        have += gv_json_object_length(gv_json_object_value_at(paths, i));
    }
    CHECK(want == have);
}

/** @brief Replace the {parameters} of a described path by sample values. */
static void sample_path(const char *path, char *out, size_t size) {
    size_t w = 0;
    while (*path && w + 2 < size) {
        const char *end = *path == '{' ? strchr(path, '}') : NULL;
        out[w++] = !end ? *path : '7';
        path = end ? end + 1 : path + 1;
    }
    out[w] = '\0';
}

static void test_every_description_routes(void) {
    static const struct { const char *key; GV_HttpMethod m; } methods[] = {
        {"get", GV_HTTP_GET}, {"post", GV_HTTP_POST}, {"put", GV_HTTP_PUT}, {"delete", GV_HTTP_DELETE}};
    const GV_JsonValue *paths = gv_json_object_get(g_spec, "paths");
    CHECK(gv_json_object_length(paths) > 20);
    for (size_t i = 0; i < gv_json_object_length(paths); i++) {
        char path[256];
        sample_path(gv_json_object_key_at(paths, i), path, sizeof(path));
        for (size_t m = 0; m < 4; m++) {
            GV_RestMatch match;
            rest_match(path, methods[m].m, &match);
            int in_spec = gv_json_object_get(gv_json_object_value_at(paths, i), methods[m].key) != NULL;
            if (in_spec == (match.route != NULL)) continue;
            fprintf(stderr, "%s %s: described %d, routed %d\n", methods[m].key, path, in_spec, match.route != NULL);
            g_failed++;
        }
    }
}

/** @brief Follow every "$ref" below @p v. */
static void check_refs(const GV_JsonValue *v) {
    for (size_t i = 0; gv_json_is_array(v) && i < gv_json_array_length(v); i++) check_refs(gv_json_array_get(v, i));
    for (size_t i = 0; gv_json_is_object(v) && i < gv_json_object_length(v); i++) {
        const GV_JsonValue *child = gv_json_object_value_at(v, i);
        const char *ref = strcmp(gv_json_object_key_at(v, i), "$ref") == 0 ? gv_json_get_string(child) : NULL;
        if (!ref) {
            check_refs(child);
            continue;
        }
        const GV_JsonValue *to = strncmp(ref, "#/", 2) == 0 ? g_spec : NULL;
        for (const char *p = ref + 1; to && *p;) {
            char part[128];
            size_t n = strcspn(p + 1, "/");
            snprintf(part, sizeof(part), "%.*s", (int)n, p + 1);
            to = gv_json_object_get(to, part);
            p += n + 1;
        }
        if (to) continue;
        fprintf(stderr, "%s points nowhere\n", ref);
        g_failed++;
    }
}

static void test_references_resolve(void) {
    check_refs(g_spec);
}

int main(int argc, char **argv) {
    g_spec = argc > 0 ? spec_load(argv[0]) : NULL;
    if (!g_spec) {
        fprintf(stderr, "clients/openapi.json does not load\n");
        return 1;
    }
    RUN(test_every_route_is_described);
    RUN(test_every_description_routes);
    RUN(test_references_resolve);
    gv_json_free(g_spec);
    return g_failed ? 1 : 0;
}
