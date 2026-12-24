#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "security/auth.h"
#include "security/crypto.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_config_init(void) {
    GV_AuthConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    auth_config_init(&cfg);
    ASSERT(cfg.type == GV_AUTH_NONE, "default auth type should be NONE");
    return 0;
}

static int test_create_destroy_null(void) {
    GV_AuthManager *mgr = auth_create(NULL);
    ASSERT(mgr != NULL, "auth manager creation with NULL config");
    auth_destroy(mgr);
    auth_destroy(NULL);
    return 0;
}

static int test_create_api_key_config(void) {
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_API_KEY;

    GV_AuthManager *mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "auth manager creation with API key config");
    auth_destroy(mgr);
    return 0;
}

static int test_generate_verify_api_key(void) {
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_API_KEY;

    GV_AuthManager *mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "auth manager creation");

    char key_out[128] = {0};
    char key_id_out[64] = {0};
    int rc = auth_generate_api_key(mgr, "test key", 0, key_out, key_id_out);
    ASSERT(rc == 0, "generate API key");
    ASSERT(strlen(key_out) > 0, "generated key should be non-empty");
    ASSERT(strlen(key_id_out) > 0, "generated key_id should be non-empty");

    GV_Identity identity;
    memset(&identity, 0, sizeof(identity));
    GV_AuthResult result = auth_verify_api_key(mgr, key_out, &identity);
    ASSERT(result == GV_AUTH_SUCCESS, "verify generated API key should succeed");
    auth_free_identity(&identity);

    auth_destroy(mgr);
    return 0;
}

static int test_revoke_api_key(void) {
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_API_KEY;

    GV_AuthManager *mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "auth manager creation");

    char key_out[128] = {0};
    char key_id_out[64] = {0};
    int rc = auth_generate_api_key(mgr, "revoke-test", 0, key_out, key_id_out);
    ASSERT(rc == 0, "generate API key for revocation");

    rc = auth_revoke_api_key(mgr, key_id_out);
    ASSERT(rc == 0, "revoke API key");

    GV_Identity identity;
    memset(&identity, 0, sizeof(identity));
    GV_AuthResult result = auth_verify_api_key(mgr, key_out, &identity);
    ASSERT(result != GV_AUTH_SUCCESS, "revoked key should fail verification");
    auth_free_identity(&identity);

    auth_destroy(mgr);
    return 0;
}

static int test_list_api_keys(void) {
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_API_KEY;

    GV_AuthManager *mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "auth manager creation");

    char key_out[128], key_id_out[64];
    auth_generate_api_key(mgr, "key-a", 0, key_out, key_id_out);
    auth_generate_api_key(mgr, "key-b", 0, key_out, key_id_out);

    GV_APIKey *keys = NULL;
    size_t count = 0;
    int rc = auth_list_api_keys(mgr, &keys, &count);
    ASSERT(rc == 0, "list API keys");
    ASSERT(count >= 2, "should have at least 2 keys");

    auth_free_api_keys(keys, count);
    auth_destroy(mgr);
    return 0;
}

static int test_sha256_and_hex(void) {
    const char *data = "hello";
    unsigned char hash[32];
    int rc = auth_sha256(data, strlen(data), hash);
    ASSERT(rc == 0, "sha256 computation");

    char hex[65];
    auth_to_hex(hash, 32, hex);
    ASSERT(strlen(hex) == 64, "hex output should be 64 characters");

    ASSERT(strncmp(hex, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", 64) == 0,
           "sha256 of 'hello' should match known value");

    return 0;
}

static int test_auth_result_string(void) {
    const char *s;

    s = auth_result_string(GV_AUTH_SUCCESS);
    ASSERT(s != NULL, "result string for SUCCESS should not be NULL");

    s = auth_result_string(GV_AUTH_INVALID_KEY);
    ASSERT(s != NULL, "result string for INVALID_KEY should not be NULL");

    s = auth_result_string(GV_AUTH_EXPIRED);
    ASSERT(s != NULL, "result string for EXPIRED should not be NULL");

    s = auth_result_string(GV_AUTH_MISSING);
    ASSERT(s != NULL, "result string for MISSING should not be NULL");

    return 0;
}

static int test_key_table_reclaim_and_duplicates(void) {
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_API_KEY;
    GV_AuthManager *mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "create");

    char key[65], key_id[33];
    for (int i = 0; i < 300; i++) {
        ASSERT(auth_generate_api_key(mgr, "churn", 0, key, key_id) == 0, "generate after revokes");
        ASSERT(auth_revoke_api_key(mgr, key_id) == 0, "revoke");
    }
    ASSERT(auth_generate_api_key(mgr, "live", 0, key, key_id) == 0, "generate live key");
    ASSERT(auth_verify_api_key(mgr, key, NULL) == GV_AUTH_SUCCESS, "live key verifies");

    const char *hash = "0000000000000000000000000000000000000000000000000000000000000001";
    ASSERT(auth_add_api_key(mgr, "imported", hash, NULL, 0) == 0, "import key");
    ASSERT(auth_add_api_key(mgr, "imported", hash, NULL, 0) == -1, "duplicate key id rejected");
    ASSERT(auth_add_api_key(mgr, "other", hash, NULL, 0) == -1, "duplicate hash rejected");
    ASSERT(auth_add_api_key(mgr, "short", "abcd", NULL, 0) == -1, "malformed hash rejected");
    auth_destroy(mgr);
    return 0;
}

static int test_type_enforced_and_config_copied(void) {
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_API_KEY;
    GV_AuthManager *keys = auth_create(&cfg);
    ASSERT(keys != NULL, "create api-key manager");
    GV_Identity id;
    ASSERT(auth_authenticate(keys, "aaa.bbb.ccc", &id) == GV_AUTH_INVALID_FORMAT,
           "api-key manager rejects JWTs");
    auth_destroy(keys);

    char *secret = strdup("0123456789abcdef0123456789abcdef");
    char *issuer = strdup("issuer-x");
    ASSERT(secret && issuer, "alloc");
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_JWT;
    cfg.jwt.secret = secret;
    cfg.jwt.issuer = issuer;
    cfg.jwt.audience = "aud-y";
    GV_AuthManager *jwt = auth_create(&cfg);
    ASSERT(jwt != NULL, "create jwt manager");
    memset(secret, 'x', strlen(secret));
    free(secret);
    free(issuer);

    char tok[2048];
    ASSERT(auth_generate_jwt(jwt, "svc", 600, tok, sizeof(tok)) == 0, "mint jwt after config freed");
    memset(&id, 0, sizeof(id));
    ASSERT(auth_authenticate(jwt, tok, &id) == GV_AUTH_SUCCESS, "jwt verifies with copied config");
    auth_free_identity(&id);

    char key[65], key_id[33];
    ASSERT(auth_generate_api_key(jwt, "k", 0, key, key_id) == 0, "generate key");
    ASSERT(auth_authenticate(jwt, key, &id) == GV_AUTH_INVALID_FORMAT, "jwt manager rejects api keys");
    auth_destroy(jwt);
    return 0;
}

static void b64url(const void *data, size_t n, char *out) {
    static const char a[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    const unsigned char *in = (const unsigned char *)data;
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned)in[i] << 16 | (i + 1 < n ? (unsigned)in[i + 1] << 8 : 0) | (i + 2 < n ? in[i + 2] : 0);
        for (size_t k = 0; k < 4 && k <= n - i; k++) out[o++] = a[(v >> (18 - 6 * k)) & 63];
    }
    out[o] = '\0';
}

static const char JWT_SECRET[] = "0123456789abcdef0123456789abcdef";

/** @brief Sign @p header and @p payload_len bytes of @p payload, and authenticate the result. */
static GV_AuthResult check_signed(GV_AuthManager *mgr, const char *header, const char *payload, size_t payload_len,
                                  GV_AuthScope *scope, GV_Identity *id) {
    static char tok[16384];
    b64url(header, strlen(header), tok);
    strcat(tok, ".");
    b64url(payload, payload_len, tok + strlen(tok));
    unsigned char mac[32];
    crypto_hmac_sha256((const unsigned char *)JWT_SECRET, strlen(JWT_SECRET), (const unsigned char *)tok, strlen(tok), mac);
    strcat(tok, ".");
    b64url(mac, sizeof(mac), tok + strlen(tok));
    memset(id, 0, sizeof(*id));
    GV_AuthResult r = auth_authenticate_scope(mgr, tok, scope);
    return auth_authenticate(mgr, tok, id) == r ? r : (GV_AuthResult)-99;
}

static int test_jwt_claims_are_top_level(void) {
    static const char exp[] = "\"exp\":4000000000";
    static const char hs256[] = "{\"alg\":\"HS256\"}";
    static char longest[1024];
    snprintf(longest, sizeof(longest), "\"scope\":\"read %0400d\"", 0);
    const struct { const char *claims; GV_AuthResult want; GV_AuthScope scope; const char *sub; } cases[] = {
        {"\"sub\":\"a\"", GV_AUTH_SUCCESS, GV_SCOPE_READ_WRITE, "a"},
        {"\"x\":1", GV_AUTH_SUCCESS, GV_SCOPE_READ_WRITE, "unknown"},
        {"\"scope\":\"read write\"", GV_AUTH_SUCCESS, GV_SCOPE_READ_WRITE, NULL},
        {"\"scope\":\"read\",\"role\":\"admin\"", GV_AUTH_SUCCESS, GV_SCOPE_READ_ONLY, NULL},
        {"\"role\":\"admin\"", GV_AUTH_SUCCESS, GV_SCOPE_ADMIN, NULL},
        {longest, GV_AUTH_SUCCESS, GV_SCOPE_READ_ONLY, NULL},
        {"\"sub\":\"scope\",\"scope\":\"read\"", GV_AUTH_SUCCESS, GV_SCOPE_READ_ONLY, "scope"},
        {"\"ctx\":{\"scope\":\"admin\"},\"scope\":\"read\"", GV_AUTH_SUCCESS, GV_SCOPE_READ_ONLY, NULL},
        {"\"ctx\":{\"scope\":\"admin\"}", GV_AUTH_SUCCESS, GV_SCOPE_READ_WRITE, NULL},
        {"\"act\":{\"sub\":\"svc-admin\"},\"sub\":\"alice\"", GV_AUTH_SUCCESS, GV_SCOPE_READ_WRITE, "alice"},
        {"\"scope\":[\"read\"]", GV_AUTH_INVALID_FORMAT, GV_SCOPE_READ_WRITE, NULL},
        {"\"scope\":null", GV_AUTH_INVALID_FORMAT, GV_SCOPE_READ_WRITE, NULL},
        {"\"role\":[\"reader\"]", GV_AUTH_INVALID_FORMAT, GV_SCOPE_READ_WRITE, NULL},
        {"\"nbf\":4000000000", GV_AUTH_EXPIRED, GV_SCOPE_READ_WRITE, NULL},
        {"\"ctx\":{\"nbf\":1},\"nbf\":4000000000", GV_AUTH_EXPIRED, GV_SCOPE_READ_WRITE, NULL},
        {"\"nbf\":\"4000000000\"", GV_AUTH_INVALID_FORMAT, GV_SCOPE_READ_WRITE, NULL},
    };
    GV_AuthConfig cfg;
    auth_config_init(&cfg);
    cfg.type = GV_AUTH_JWT;
    cfg.jwt.secret = JWT_SECRET;
    GV_AuthManager *mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "create jwt manager");
    int bad = 0;
    GV_AuthScope scope;
    GV_Identity id;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char payload[2048];
        int n = snprintf(payload, sizeof(payload), "{%s,%s}", cases[i].claims, exp);
        GV_AuthResult r = check_signed(mgr, hs256, payload, (size_t)n, &scope, &id);
        if (r != cases[i].want || (r == GV_AUTH_SUCCESS && (scope != cases[i].scope || id.scope != scope)) ||
            (cases[i].sub && (!id.subject || strcmp(id.subject, cases[i].sub) != 0))) {
            fprintf(stderr, "FAIL: %.80s: result %d scope %d subject %s\n", payload, (int)r, (int)scope,
                    id.subject ? id.subject : "(none)");
            bad++;
        }
        auth_free_identity(&id);
    }
    static const struct { const char *header, *payload; size_t len; const char *what; } refused[] = {
        {hs256, "{\"ctx\":{\"exp\":4000000000}}", 0, "nested exp"},
        {hs256, "{\"ctx\":{\"exp\":4000000000},\"exp\":1}", 0, "nested exp before an old one"},
        {hs256, "{\"exp\":4000000000", 0, "truncated payload"},
        {hs256, "[{\"exp\":4000000000}]", 0, "payload that is no object"},
        {hs256, "{\"exp\":4000000000}\0,\"scope\":\"read\"}", 35, "payload with a NUL byte"},
        {"{\"alg\":\"none\",\"x\":{\"alg\":\"HS256\"}}", "{\"exp\":4000000000}", 0, "alg none"},
        {"{\"x\":{\"alg\":\"HS256\"},\"alg\":\"none\"}", "{\"exp\":4000000000}", 0, "alg none after a nested one"},
    };
    for (size_t i = 0; i < sizeof(refused) / sizeof(refused[0]); i++) {
        size_t n = refused[i].len ? refused[i].len : strlen(refused[i].payload);
        if (check_signed(mgr, refused[i].header, refused[i].payload, n, &scope, &id) == GV_AUTH_SUCCESS) {
            fprintf(stderr, "FAIL: accepted %s\n", refused[i].what);
            bad++;
        }
        auth_free_identity(&id);
    }
    auth_destroy(mgr);

    cfg.jwt.issuer = "good";
    cfg.jwt.audience = "me";
    mgr = auth_create(&cfg);
    ASSERT(mgr != NULL, "create jwt manager with issuer and audience");
    static const struct { const char *payload; GV_AuthResult want; } bound[] = {
        {"{\"exp\":4000000000,\"iss\":\"good\",\"aud\":\"me\"}", GV_AUTH_SUCCESS},
        {"{\"x\":{\"iss\":\"good\"},\"iss\":\"bad\",\"exp\":4000000000,\"aud\":\"me\"}", GV_AUTH_INVALID_SIGNATURE},
        {"{\"x\":{\"aud\":\"me\"},\"iss\":\"good\",\"exp\":4000000000,\"aud\":\"you\"}", GV_AUTH_INVALID_SIGNATURE},
        {"{\"x\":{\"iss\":\"good\",\"aud\":\"me\"},\"exp\":4000000000}", GV_AUTH_INVALID_SIGNATURE},
        {"{\"exp\":4000000000,\"iss\":\"good\",\"aud\":[\"you\",\"me\"]}", GV_AUTH_SUCCESS},
        {"{\"exp\":4000000000,\"iss\":\"good\",\"aud\":[\"you\",\"mee\"]}", GV_AUTH_INVALID_SIGNATURE},
        {"{\"exp\":4000000000,\"iss\":\"good\",\"aud\":[1,[\"me\"],{\"aud\":\"me\"}]}", GV_AUTH_INVALID_SIGNATURE},
        {"{\"exp\":4000000000,\"iss\":\"good\",\"aud\":[]}", GV_AUTH_INVALID_SIGNATURE},
    };
    for (size_t i = 0; i < sizeof(bound) / sizeof(bound[0]); i++) {
        if (check_signed(mgr, hs256, bound[i].payload, strlen(bound[i].payload), &scope, &id) != bound[i].want) {
            fprintf(stderr, "FAIL: iss/aud of %s\n", bound[i].payload);
            bad++;
        }
        auth_free_identity(&id);
    }
    auth_destroy(mgr);
    return bad ? -1 : 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing config init...",              test_config_init},
        {"Testing create/destroy NULL...",      test_create_destroy_null},
        {"Testing create API key config...",    test_create_api_key_config},
        {"Testing generate/verify API key...",  test_generate_verify_api_key},
        {"Testing revoke API key...",           test_revoke_api_key},
        {"Testing list API keys...",            test_list_api_keys},
        {"Testing SHA-256 and hex...",          test_sha256_and_hex},
        {"Testing auth result strings...",      test_auth_result_string},
        {"Testing key table reclaim/duplicates...", test_key_table_reclaim_and_duplicates},
        {"Testing auth type enforced + config copy...", test_type_enforced_and_config_copied},
        {"Testing JWT claims are top-level...", test_jwt_claims_are_top_level},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
