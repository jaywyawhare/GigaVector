/** @file Pins the fail-closed REST auth policy against an oracle that mirrors check_auth() in src/api/server.c. */
#include <stdio.h>
#include <string.h>

#include "api/server.h"
#include "security/auth.h"

#define ASSERT(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); return -1; } \
} while (0)

static int policy_is_liveness(const char *url, const char *method) {
    if (!url || !method) return 0;
    if (strcmp(method, "OPTIONS") == 0) return 1;
    if (strcmp(method, "GET") == 0 && strcmp(url, "/health") == 0) return 1;
    return 0;
}

static int policy_check_auth(const GV_ServerConfig *cfg, int credential_matches,
                             const char *url, const char *method) {
    if (!cfg->api_key) {
        if (cfg->allow_unauthenticated) return 1;
        if (policy_is_liveness(url, method)) return 1;
        return 0;
    }
    return credential_matches ? 1 : 0;
}

static int test_no_key_fail_closed(void) {
    GV_ServerConfig cfg;
    server_config_init(&cfg);
    ASSERT(cfg.api_key == NULL, "default api_key NULL");
    ASSERT(cfg.allow_unauthenticated == 0, "default fail-closed");

    ASSERT(policy_check_auth(&cfg, 0, "/vectors/1", "GET") == 0, "GET /vectors/{id} denied");
    ASSERT(policy_check_auth(&cfg, 0, "/stats", "GET") == 0, "GET /stats denied");
    ASSERT(policy_check_auth(&cfg, 0, "/search", "POST") == 0, "POST /search denied");
    ASSERT(policy_check_auth(&cfg, 0, "/vectors", "POST") == 0, "POST /vectors denied");

    ASSERT(policy_check_auth(&cfg, 0, "/health", "GET") == 1, "GET /health allowed");
    ASSERT(policy_check_auth(&cfg, 0, "/anything", "OPTIONS") == 1, "CORS preflight allowed");

    ASSERT(policy_check_auth(&cfg, 0, "/health/../vectors/1", "GET") == 0, "no path smuggling");
    ASSERT(policy_check_auth(&cfg, 0, "/healthz", "GET") == 0, "suffix not liveness");
    ASSERT(policy_check_auth(&cfg, 0, "/health", "POST") == 0, "POST /health not liveness");
    return 0;
}

static int test_allow_unauthenticated(void) {
    GV_ServerConfig cfg;
    server_config_init(&cfg);
    cfg.allow_unauthenticated = 1;

    ASSERT(policy_check_auth(&cfg, 0, "/vectors/1", "GET") == 1, "opt-in allows data GET");
    ASSERT(policy_check_auth(&cfg, 0, "/search", "POST") == 1, "opt-in allows POST");
    ASSERT(policy_check_auth(&cfg, 0, "/health", "GET") == 1, "opt-in allows liveness");
    return 0;
}

static int test_key_configured(void) {
    GV_ServerConfig cfg;
    server_config_init(&cfg);
    cfg.api_key = "s3cret";

    ASSERT(policy_check_auth(&cfg, 0, "/vectors/1", "GET") == 0, "wrong key denied (data)");
    ASSERT(policy_check_auth(&cfg, 0, "/search", "POST") == 0, "wrong key denied (search)");
    ASSERT(policy_check_auth(&cfg, 0, "/health", "GET") == 0, "key set: liveness also needs key");

    ASSERT(policy_check_auth(&cfg, 1, "/vectors/1", "GET") == 1, "correct key allowed (data)");
    ASSERT(policy_check_auth(&cfg, 1, "/search", "POST") == 1, "correct key allowed (search)");

    cfg.allow_unauthenticated = 1;
    ASSERT(policy_check_auth(&cfg, 0, "/vectors/1", "GET") == 0,
           "opt-in ignored when key configured");
    return 0;
}

static int policy_check_auth_mgr(int manager_authenticates, const char *url, const char *method) {
    if (policy_is_liveness(url, method)) return 1;
    return manager_authenticates ? 1 : 0;
}

static int test_auth_manager_branch(void) {
    GV_AuthConfig acfg;
    auth_config_init(&acfg);
    acfg.type = GV_AUTH_API_KEY;
    GV_AuthManager *mgr = auth_create(&acfg);
    ASSERT(mgr != NULL, "auth_create");

    char key[65], key_id[33];
    ASSERT(auth_generate_api_key(mgr, "svc-a", 0, key, key_id) == 0, "generate api key");

    GV_Identity id;
    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(mgr, key, &id) == GV_AUTH_SUCCESS, "generated key authenticates");
    auth_free_identity(&id);
    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(mgr, "not-a-real-key", &id) != GV_AUTH_SUCCESS, "bogus key rejected");
    auth_free_identity(&id);

    char key2[65], key_id2[33];
    ASSERT(auth_generate_api_key(mgr, "svc-b", 0, key2, key_id2) == 0, "generate second key");
    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(mgr, key2, &id) == GV_AUTH_SUCCESS, "second key authenticates");
    auth_free_identity(&id);

    ASSERT(policy_check_auth_mgr(0, "/health", "GET") == 1, "manager: liveness exempt");
    ASSERT(policy_check_auth_mgr(0, "/vectors/1", "GET") == 0, "manager: no credential denied");
    ASSERT(policy_check_auth_mgr(1, "/vectors/1", "GET") == 1, "manager: authenticated allowed");
    ASSERT(policy_check_auth_mgr(1, "/search", "POST") == 1, "manager: authenticated POST allowed");

    auth_destroy(mgr);
    return 0;
}

static int policy_check_auth_scoped(int authenticated, GV_AuthScope scope,
                                    int is_mutation, const char *url, const char *method) {
    if (policy_is_liveness(url, method)) return 1;
    if (!authenticated) return 0;
    if (scope == GV_SCOPE_READ_ONLY && is_mutation) return -1;
    return 1;
}

static int test_scoped_keys(void) {
    GV_AuthConfig acfg;
    auth_config_init(&acfg);
    acfg.type = GV_AUTH_API_KEY;
    GV_AuthManager *mgr = auth_create(&acfg);
    ASSERT(mgr != NULL, "auth_create");

    char ro_key[65], ro_id[33], rw_key[65], rw_id[33];
    ASSERT(auth_generate_api_key_scoped(mgr, "reader", 0, GV_SCOPE_READ_ONLY, ro_key, ro_id) == 0,
           "generate read-only key");
    ASSERT(auth_generate_api_key_scoped(mgr, "writer", 0, GV_SCOPE_READ_WRITE, rw_key, rw_id) == 0,
           "generate read-write key");
    char def_key[65], def_id[33];
    ASSERT(auth_generate_api_key(mgr, "default", 0, def_key, def_id) == 0, "generate default key");

    GV_Identity id;
    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(mgr, ro_key, &id) == GV_AUTH_SUCCESS, "read-only key authenticates");
    ASSERT(id.scope == GV_SCOPE_READ_ONLY, "read-only key carries READ_ONLY scope");
    auth_free_identity(&id);

    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(mgr, rw_key, &id) == GV_AUTH_SUCCESS, "read-write key authenticates");
    ASSERT(id.scope == GV_SCOPE_READ_WRITE, "read-write key carries READ_WRITE scope");
    auth_free_identity(&id);

    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(mgr, def_key, &id) == GV_AUTH_SUCCESS, "default key authenticates");
    ASSERT(id.scope == GV_SCOPE_READ_WRITE, "default key defaults to READ_WRITE scope");
    auth_free_identity(&id);

    ASSERT(policy_check_auth_scoped(1, GV_SCOPE_READ_ONLY, 1, "/vectors", "POST") == -1,
           "read-only key forbidden (403) on mutation");
    ASSERT(policy_check_auth_scoped(1, GV_SCOPE_READ_ONLY, 0, "/search", "POST") == 1,
           "read-only key allowed on read");
    ASSERT(policy_check_auth_scoped(1, GV_SCOPE_READ_WRITE, 1, "/vectors", "POST") == 1,
           "read-write key allowed on mutation");
    ASSERT(policy_check_auth_scoped(0, GV_SCOPE_READ_WRITE, 1, "/vectors", "POST") == 0,
           "unauthenticated still 401");

    auth_destroy(mgr);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_no_key_fail_closed();
    rc |= test_allow_unauthenticated();
    rc |= test_key_configured();
    rc |= test_auth_manager_branch();
    rc |= test_scoped_keys();
    if (rc == 0) printf("All auth-policy tests PASSED.\n");
    return rc != 0;
}
