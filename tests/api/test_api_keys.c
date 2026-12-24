/**
 * @file test_api_keys.c
 * @brief Keys file parsing, and what each key may do per collection through the REST router.
 */
#include "admin/collections.h"
#include "api/api_keys.h"
#include "api/api_policy.h"
#include "api/rest_internal.h"
#include "rest_step.h"
#include "security/auth.h"
#include "../test_tmp.h"

static const char KEY_R[] = "1111111111111111111111111111111111111111111111111111111111111111";
static const char KEY_W[] = "2222222222222222222222222222222222222222222222222222222222222222";
static const char KEY_A[] = "3333333333333333333333333333333333333333333333333333333333333333";
static char g_path[512];

/** @brief Write @p text to the keys file and load it. */
static int load(const char *text, GV_ApiKeys *k, char why[128]) {
    FILE *f = fopen(g_path, "wb");
    CHECK(f != NULL);
    if (!f) return -1;
    fputs(text, f);
    fclose(f);
    return api_keys_load(g_path, k, why, 128);
}

static void good_file(char *out, size_t size, const char *extra) {
    char r[65], w[65], a[65];
    CHECK(auth_hash_api_key(KEY_R, r) == 0 && auth_hash_api_key(KEY_W, w) == 0 && auth_hash_api_key(KEY_A, a) == 0);
    snprintf(out, size,
             "{\"keys\":[{\"id\":\"reader\",\"sha256\":\"%s\",\"permissions\":{\"docs\":\"read\"}},"
             "{\"id\":\"writer\",\"sha256\":\"%s\",\"permissions\":{\"docs\":\"write\",\"log-*\":\"write\"}%s},"
             "{\"id\":\"boss\",\"sha256\":\"%s\",\"permissions\":{\"*\":\"admin\"}}]}", r, w, extra, a);
}

static void test_bad_files(void) {
    static const char *const bad[] = {
        "", "{", "[]", "{}", "{\"keys\":[]}", "{\"keys\":[4]}", "{\"keys\":[{\"id\":\"a\"}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"zz\",\"permissions\":{\"*\":\"read\"}}]}",
        "{\"keys\":[{\"id\":\"a b\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{\"*\":\"read\"}}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\"}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{}}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{\"*\":\"root\"}}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{\"a*b\":\"read\"}}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{\"*\":\"read\"},\"quota\":{\"max_qps\":-1}}]}",
        "{\"keys\":[{\"id\":\"a\",\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{\"*\":\"read\"}},{\"id\":\"a\",\"sha256\":\"2111111111111111111111111111111111111111111111111111111111111111\",\"permissions\":{\"*\":\"read\"}}]}",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        GV_ApiKeys k;
        char why[128] = "";
        int rc = load(bad[i], &k, why);
        if (rc == 0) fprintf(stderr, "accepted: %s\n", bad[i]);
        CHECK(rc == -1 && why[0] && !k.auth && !k.rbac && !k.quota);
    }
    GV_ApiKeys k;
    char why[128];
    CHECK(api_keys_load("/nonexistent/keys", &k, why, sizeof(why)) == -1);
}

/** @brief What the server does before routing: authenticate, authorize, then route. Returns the status. */
static int ask(const GV_HandlerContext *ctx, const char *key, GV_HttpMethod m, const char *path, const char *body) {
    GV_ApiPrincipal who;
    if (api_policy_authenticate(ctx->policy, key, &who) != GV_API_ALLOW) return 401;
    GV_RestMatch match;
    rest_match(path, m, &match);
    int any = match.route && (match.route->flags & GV_ROUTE_ANY);
    if (!any && api_policy_authorize_ns(ctx->policy, &who, rest_match_permission(&match, m),
                                        match.resource[0] ? match.resource : ctx->config->rbac_namespace) != GV_API_ALLOW) {
        return 403;
    }
    GV_HttpRequest r;
    memset(&r, 0, sizeof(r));
    r.method = m;
    r.url = path;
    r.body = body;
    r.body_length = body ? strlen(body) : 0;
    r.identity = &who;
    r.principal = who.subject;
    GV_HttpResponse *resp = rest_route(ctx, &r);
    int status = (int)resp->status;
    if (any && strcmp(key, KEY_R) == 0) CHECK(strstr(resp->body, "\"count\":1") != NULL);
    rest_response_free(resp);
    return status;
}

static void test_permissions(void) {
    char text[2048], why[128], dir[512];
    GV_ApiKeys k;
    good_file(text, sizeof(text), ",\"quota\":{\"max_vectors\":2}");
    CHECK(load(text, &k, why) == 0 && k.count == 3);
    CHECK(gv_test_make_temp_path(dir, sizeof(dir), "gv_keys_coll", "") == 0);
    remove(dir);
    GV_ServerConfig cfg;
    server_config_init(&cfg);
    cfg.rbac_namespace = "default";
    GV_ApiPolicyConfig pc;
    memset(&pc, 0, sizeof(pc));
    pc.auth_manager = k.auth;
    pc.rbac = k.rbac;
    pc.quota = k.quota;
    pc.rbac_namespace = "default";
    GV_HandlerContext c;
    memset(&c, 0, sizeof(c));
    c.config = &cfg;
    c.policy = api_policy_create(&pc);
    c.db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    c.collections = collections_create(dir, NULL);
    CHECK(c.policy && c.db && c.collections);

    static const char row[] = "{\"data\":[1,2]}", query[] = "{\"query\":[1,2]}", make[] = "{\"dimension\":2,\"index\":\"flat\"}";
    CHECK(ask(&c, NULL, GV_HTTP_GET, "/collections", NULL) == 401);
    CHECK(ask(&c, "3333", GV_HTTP_GET, "/collections", NULL) == 401);
    CHECK(ask(&c, KEY_W, GV_HTTP_PUT, "/collections/docs", make) == 403);
    CHECK(ask(&c, KEY_A, GV_HTTP_PUT, "/collections/docs", make) == 201);
    CHECK(ask(&c, KEY_A, GV_HTTP_PUT, "/collections/log-1", make) == 201);
    CHECK(ask(&c, KEY_A, GV_HTTP_PUT, "/collections/secret", make) == 201);
    CHECK(ask(&c, KEY_A, GV_HTTP_PUT, "/collections/default", make) == 400);
    CHECK(ask(&c, KEY_R, GV_HTTP_GET, "/collections", NULL) == 200);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/collections/docs/search", query) == 200);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/collections/docs/vectors", row) == 403);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/collections/secret/search", query) == 403);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/collections/nope/search", query) == 403);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/search", query) == 403);
    CHECK(ask(&c, KEY_R, GV_HTTP_GET, "/stats", NULL) == 403);
    CHECK(ask(&c, KEY_W, GV_HTTP_POST, "/collections/docs/vectors", row) == 201);
    CHECK(ask(&c, KEY_W, GV_HTTP_POST, "/collections/log-1/vectors", row) == 201);
    CHECK(ask(&c, KEY_W, GV_HTTP_POST, "/collections/log-1/vectors", row) == 429);
    CHECK(ask(&c, KEY_W, GV_HTTP_POST, "/collections/secret/vectors", row) == 403);
    CHECK(ask(&c, KEY_W, GV_HTTP_DELETE, "/collections/docs", NULL) == 403);
    CHECK(ask(&c, KEY_W, GV_HTTP_POST, "/collections/docs/compact", NULL) == 403);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/collections/docs/sql", "{\"query\":\"SELECT * FROM t\"}") == 200);
    CHECK(ask(&c, KEY_R, GV_HTTP_POST, "/collections/docs/sql", "{\"query\":\"DELETE FROM t WHERE a = 1\"}") == 403);
    CHECK(ask(&c, KEY_W, GV_HTTP_POST, "/collections/docs/sql", "{\"query\":\"DELETE FROM t WHERE a = 1\"}") == 200);
    CHECK(ask(&c, KEY_A, GV_HTTP_POST, "/vectors", row) == 201);

    CHECK(ask(&c, "root", GV_HTTP_GET, "/stats", NULL) == 401);
    api_policy_set_admin_key(c.policy, "root");
    CHECK(ask(&c, "root", GV_HTTP_GET, "/stats", NULL) == 200);
    CHECK(ask(&c, "rooT", GV_HTTP_GET, "/stats", NULL) == 401);
    CHECK(ask(&c, "root", GV_HTTP_DELETE, "/collections/secret", NULL) == 200);
    CHECK(ask(&c, KEY_A, GV_HTTP_DELETE, "/collections/docs", NULL) == 200);
    CHECK(ask(&c, KEY_A, GV_HTTP_DELETE, "/collections/log-1", NULL) == 200);
    collections_destroy(c.collections);
    CHECK(remove(dir) == 0);
    db_close(c.db);
    api_policy_destroy(c.policy);
    api_keys_free(&k);
}

int main(void) {
    CHECK(gv_test_make_temp_path(g_path, sizeof(g_path), "gv_keys", ".json") == 0);
    RUN(test_bad_files);
    RUN(test_permissions);
    remove(g_path);
    return g_failed ? 1 : 0;
}
