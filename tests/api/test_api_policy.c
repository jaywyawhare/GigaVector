#include <stdio.h>
#include <string.h>
#ifdef _WIN32
int main(void) {
    printf("SKIPPED (POSIX sockets)\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include "api/api_policy.h"
#include "api/rest_handlers.h"
#include "api/server.h"
#include "security/auth.h"
#include "security/rbac.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

static uint64_t key_v6(const GV_ApiPolicy *p, const char *addr, const char *xff) {
    struct sockaddr_in6 sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin6_family = AF_INET6;
    inet_pton(AF_INET6, addr, &sa.sin6_addr);
    return api_policy_client_key(p, (const struct sockaddr *)&sa, xff);
}

static uint64_t key_v4(const GV_ApiPolicy *p, const char *addr, const char *xff) {
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    inet_pton(AF_INET, addr, &sa.sin_addr);
    return api_policy_client_key(p, (const struct sockaddr *)&sa, xff);
}

static void test_fail_closed(void) {
    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    GV_ApiPolicy *p = api_policy_create(&cfg);
    GV_ApiPrincipal pr;
    ASSERT(p && !api_policy_has_credentials(p), "no credential source");
    ASSERT(api_policy_authenticate(p, NULL, &pr) == GV_API_UNAUTHENTICATED,
           "no credentials and no opt-in: fail closed");
    api_policy_destroy(p);

    cfg.allow_unauthenticated = 1;
    p = api_policy_create(&cfg);
    ASSERT(api_policy_authenticate(p, NULL, &pr) == GV_API_ALLOW, "explicit opt-in admits");
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_ADMIN) == GV_API_ALLOW, "opt-in grants all");
    api_policy_destroy(p);
}

static void test_shared_key_and_read_only(void) {
    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.api_key = "k3y";
    cfg.read_only = 1;
    GV_ApiPolicy *p = api_policy_create(&cfg);
    GV_ApiPrincipal pr;
    ASSERT(api_policy_authenticate(p, "nope", &pr) == GV_API_UNAUTHENTICATED, "wrong key rejected");
    ASSERT(api_policy_authenticate(p, "k3", &pr) == GV_API_UNAUTHENTICATED, "prefix rejected");
    ASSERT(api_policy_authenticate(p, "k3y", &pr) == GV_API_ALLOW, "shared key accepted");
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_READ) == GV_API_ALLOW, "read allowed");
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_WRITE) == GV_API_READ_ONLY,
           "read-only blocks writes even for the shared key");
    api_policy_destroy(p);
}

static void test_jwt_scopes(void) {
    GV_AuthConfig ac;
    auth_config_init(&ac);
    ac.type = GV_AUTH_JWT;
    ac.jwt.secret = "0123456789abcdef0123456789abcdef";
    ac.jwt.secret_len = strlen(ac.jwt.secret);
    GV_AuthManager *auth = auth_create(&ac);
    ASSERT(auth != NULL, "jwt auth manager");
    if (!auth) return;

    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.auth_manager = auth;
    GV_ApiPolicy *p = api_policy_create(&cfg);

    char tok[2048];
    GV_ApiPrincipal pr;
    ASSERT(auth_generate_jwt_scoped(auth, "reader", 600, GV_SCOPE_READ_ONLY, tok, sizeof(tok)) == 0,
           "mint read-only jwt");
    ASSERT(api_policy_authenticate(p, tok, &pr) == GV_API_ALLOW, "read-only jwt authenticates");
    ASSERT(strcmp(pr.subject, "reader") == 0, "subject from sub claim");
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_READ) == GV_API_ALLOW, "reader can read");
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_WRITE) == GV_API_FORBIDDEN, "reader cannot write");

    ASSERT(auth_generate_jwt_scoped(auth, "writer", 600, GV_SCOPE_READ_WRITE, tok, sizeof(tok)) == 0,
           "mint read-write jwt");
    api_policy_authenticate(p, tok, &pr);
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_DELETE) == GV_API_ALLOW, "writer can delete");
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_ADMIN) == GV_API_FORBIDDEN, "writer is not admin");

    ASSERT(auth_generate_jwt_scoped(auth, "root", 600, GV_SCOPE_ADMIN, tok, sizeof(tok)) == 0,
           "mint admin jwt");
    api_policy_authenticate(p, tok, &pr);
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_ADMIN) == GV_API_ALLOW, "admin scope claim honoured");

    ASSERT(auth_scope_from_claim("read", NULL) == GV_SCOPE_READ_ONLY, "scope=read");
    ASSERT(auth_scope_from_claim("read write admin", NULL) == GV_SCOPE_ADMIN, "scope=admin");
    ASSERT(auth_scope_from_claim(NULL, "writer") == GV_SCOPE_READ_WRITE, "role=writer");
    ASSERT(auth_scope_from_claim("bogus", NULL) == GV_SCOPE_READ_ONLY, "unknown scope is least privilege");

    api_policy_destroy(p);
    auth_destroy(auth);
}

static void test_client_keys(void) {
    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.trusted_proxies = "10.0.0.1";
    GV_ApiPolicy *p = api_policy_create(&cfg);

    ASSERT(key_v6(p, "2001:db8:1:2::1", NULL) == key_v6(p, "2001:db8:1:2:ffff::9", NULL),
           "same IPv6 /64 shares a bucket");
    ASSERT(key_v6(p, "2001:db8:1:2::1", NULL) != key_v6(p, "2001:db8:1:3::1", NULL),
           "different /64 gets its own bucket");
    ASSERT(key_v6(p, "::ffff:192.0.2.7", NULL) == key_v4(p, "192.0.2.7", NULL),
           "v4-mapped folds to IPv4");
    ASSERT(key_v4(p, "192.0.2.7", "198.51.100.9") == key_v4(p, "192.0.2.7", NULL),
           "XFF ignored from an untrusted peer");
    ASSERT(key_v4(p, "10.0.0.1", "198.51.100.9") == key_v4(p, "198.51.100.9", NULL),
           "XFF honoured from a trusted proxy");
    ASSERT(key_v4(p, "10.0.0.1", "6.6.6.6, 198.51.100.9") == key_v4(p, "198.51.100.9", NULL),
           "only the rightmost untrusted hop counts");
    api_policy_destroy(p);
}

static void test_rate_limit(void) {
    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_requests_per_second = 0.001;
    cfg.rate_limit_burst = 2;
    GV_ApiPolicy *p = api_policy_create(&cfg);
    ASSERT(api_policy_rate_limit(p, 42) == GV_API_ALLOW, "burst 1");
    ASSERT(api_policy_rate_limit(p, 42) == GV_API_ALLOW, "burst 2");
    ASSERT(api_policy_rate_limit(p, 42) == GV_API_RATE_LIMITED, "bucket exhausted");
    ASSERT(api_policy_rate_limit(p, 43) == GV_API_ALLOW, "other client unaffected");
    api_policy_destroy(p);
}

static void test_rate_limit_slot_collision(void) {
    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_requests_per_second = 0.001;
    cfg.rate_limit_burst = 1;
    GV_ApiPolicy *p = api_policy_create(&cfg);
    uint64_t a = 42, b = 42 + 4096;
    ASSERT(api_policy_rate_limit(p, a) == GV_API_ALLOW, "client a burst");
    ASSERT(api_policy_rate_limit(p, a) == GV_API_RATE_LIMITED, "client a exhausted");
    ASSERT(api_policy_rate_limit(p, b) == GV_API_ALLOW, "colliding client b gets its own bucket");
    ASSERT(api_policy_rate_limit(p, a) == GV_API_RATE_LIMITED,
           "client a stays limited after a colliding key arrives");
    ASSERT(api_policy_rate_limit(p, b) == GV_API_RATE_LIMITED, "client b exhausted independently");
    api_policy_destroy(p);
}

static void test_rbac_namespace(void) {
    GV_AuthConfig ac;
    auth_config_init(&ac);
    ac.type = GV_AUTH_JWT;
    ac.jwt.secret = "0123456789abcdef0123456789abcdef";
    ac.jwt.secret_len = strlen(ac.jwt.secret);
    GV_AuthManager *auth = auth_create(&ac);
    GV_RBACManager *rbac = rbac_create();
    ASSERT(auth && rbac, "auth + rbac managers");
    if (!auth || !rbac) {
        auth_destroy(auth);
        rbac_destroy(rbac);
        return;
    }
    ASSERT(rbac_create_role(rbac, "tenant_a_reader") == 0, "create scoped role");
    ASSERT(rbac_add_rule(rbac, "tenant_a_reader", "tenant_a", GV_API_PERM_READ) == 0,
           "rule on namespace tenant_a");
    ASSERT(rbac_assign_role(rbac, "alice", "tenant_a_reader") == 0, "assign role");

    char tok[2048];
    GV_ApiPrincipal pr;
    ASSERT(auth_generate_jwt_scoped(auth, "alice", 600, GV_SCOPE_READ_ONLY, tok, sizeof(tok)) == 0,
           "mint jwt for alice");

    GV_ApiPolicyConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.auth_manager = auth;
    cfg.rbac = rbac;
    GV_ApiPolicy *p = api_policy_create(&cfg);
    api_policy_authenticate(p, tok, &pr);
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_READ) == GV_API_FORBIDDEN,
           "namespace-scoped role does not grant the unnamed server");
    ASSERT(api_policy_authorize_ns(p, &pr, GV_API_PERM_READ, "tenant_a") == GV_API_ALLOW,
           "explicit namespace matches the scoped rule");
    ASSERT(api_policy_authorize_ns(p, &pr, GV_API_PERM_READ, "tenant_b") == GV_API_FORBIDDEN,
           "other namespace denied");
    api_policy_destroy(p);

    cfg.rbac_namespace = "tenant_a";
    p = api_policy_create(&cfg);
    api_policy_authenticate(p, tok, &pr);
    ASSERT(api_policy_authorize(p, &pr, GV_API_PERM_READ) == GV_API_ALLOW,
           "server configured for tenant_a admits the scoped reader");
    api_policy_destroy(p);

    rbac_destroy(rbac);
    auth_destroy(auth);
}

static void test_routing_and_query(void) {
    ASSERT(rest_required_permission("/health", GV_HTTP_GET) == 0, "health is public");
    ASSERT(rest_required_permission("/stats", GV_HTTP_GET) == GV_API_PERM_READ, "stats needs read");
    ASSERT(rest_required_permission("/search", GV_HTTP_POST) == GV_API_PERM_READ, "search needs read");
    ASSERT(rest_required_permission("/vectors", GV_HTTP_POST) == GV_API_PERM_WRITE, "insert needs write");
    ASSERT(rest_required_permission("/vectors/3", GV_HTTP_DELETE) == GV_API_PERM_DELETE, "delete");
    ASSERT(rest_required_permission("/compact", GV_HTTP_POST) == GV_API_PERM_ADMIN, "compact is admin");
    ASSERT(rest_required_permission("/save", GV_HTTP_POST) == GV_API_PERM_ADMIN, "save is admin");

    char v[64];
    ASSERT(rest_parse_query_param_nth("a=x%26y&b=1", "a", 0, v, sizeof(v)) == 0 &&
           strcmp(v, "x&y") == 0, "split before percent-decoding");
    ASSERT(rest_parse_query_param_nth("a=x%26b%3D2", "b", 0, v, sizeof(v)) != 0,
           "encoded separator does not inject a key");
    ASSERT(rest_parse_query_param_nth("seed=1&seed=2&seed=3", "seed", 2, v, sizeof(v)) == 0 &&
           strcmp(v, "3") == 0, "nth repeated key");
    ASSERT(rest_parse_query_param_nth("a=%00", "a", 0, v, sizeof(v)) != 0, "embedded NUL rejected");
}

int main(void) {
    test_fail_closed();
    test_shared_key_and_read_only();
    test_jwt_scopes();
    test_client_keys();
    test_rate_limit();
    test_rate_limit_slot_collision();
    test_rbac_namespace();
    test_routing_and_query();
    printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
#endif
