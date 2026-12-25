#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "admin/sso.h"
#include "security/crypto.h"

#ifdef GV_HAVE_OPENSSL
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/bio.h>
#endif

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static GV_SSOManager *create_oidc(void) {
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_OIDC;
    cfg.issuer_url = "https://idp.example.com";
    cfg.client_id = "test-client";
    cfg.client_secret = "secret";
    cfg.redirect_uri = "http://localhost:8080/callback";
    cfg.disable_tls_verify = 1;
    cfg.token_ttl = 3600;
    return sso_create(&cfg);
}

static int test_create_oidc(void) {
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_OIDC;
    cfg.issuer_url = "https://idp.example.com";
    cfg.client_id = "test-client-id";
    cfg.client_secret = "test-secret";
    cfg.redirect_uri = "http://localhost:8080/callback";
    cfg.disable_tls_verify = 0;
    cfg.token_ttl = 3600;

    GV_SSOManager *mgr = sso_create(&cfg);
    ASSERT(mgr != NULL, "sso_create with OIDC config should succeed");
    sso_destroy(mgr);
    return 0;
}

static int test_create_saml(void) {
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_SAML;
    cfg.saml_metadata_url = "https://idp.example.com/saml/metadata";
    cfg.saml_entity_id = "urn:gigavector:sp";
    cfg.disable_tls_verify = 1;
    cfg.token_ttl = 7200;

    GV_SSOManager *mgr = sso_create(&cfg);
    ASSERT(mgr != NULL, "sso_create with SAML config should succeed");
    sso_destroy(mgr);
    return 0;
}

static int test_create_with_groups(void) {
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_OIDC;
    cfg.issuer_url = "https://idp.example.com";
    cfg.client_id = "test-client";
    cfg.client_secret = "secret";
    cfg.redirect_uri = "http://localhost/cb";
    cfg.disable_tls_verify = 0;
    cfg.token_ttl = 1800;
    cfg.allowed_groups = "users,editors";
    cfg.admin_groups = "admins,superadmins";

    GV_SSOManager *mgr = sso_create(&cfg);
    ASSERT(mgr != NULL, "sso_create with groups should succeed");
    sso_destroy(mgr);
    return 0;
}

static int test_destroy_null(void) {
    sso_destroy(NULL);
    return 0;
}

static int test_discover_no_idp(void) {
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_OIDC;
    cfg.issuer_url = "https://nonexistent.invalid.example.com";
    cfg.client_id = "test";
    cfg.client_secret = "secret";
    cfg.redirect_uri = "http://localhost/cb";
    cfg.disable_tls_verify = 1;
    cfg.token_ttl = 3600;

    GV_SSOManager *mgr = sso_create(&cfg);
    ASSERT(mgr != NULL, "create should succeed even with bogus URL");

    int rc = sso_discover(mgr);
    ASSERT(rc != 0, "sso_discover without real IdP should fail");

    sso_destroy(mgr);
    return 0;
}

static int test_validate_token_null(void) {
    GV_SSOManager *mgr = create_oidc();
    ASSERT(mgr != NULL, "create");

    GV_SSOToken *tok = sso_validate_token(mgr, NULL);
    ASSERT(tok == NULL, "validate NULL token should return NULL");

    sso_destroy(mgr);
    return 0;
}

static int test_validate_token_invalid(void) {
    GV_SSOManager *mgr = create_oidc();
    ASSERT(mgr != NULL, "create");

    GV_SSOToken *tok = sso_validate_token(mgr, "not-a-valid-jwt-token");
    ASSERT(tok == NULL, "validate garbage token should return NULL");

    tok = sso_validate_token(mgr, "");
    ASSERT(tok == NULL, "validate empty token should return NULL");

    sso_destroy(mgr);
    return 0;
}

static int test_has_group_null_token(void) {
    int result = sso_has_group(NULL, "admins");
    ASSERT(result == 0, "has_group with NULL token should return 0");
    return 0;
}

static int test_has_group_null_group(void) {
    GV_SSOToken tok;
    memset(&tok, 0, sizeof(tok));
    tok.groups = NULL;
    tok.group_count = 0;

    int result = sso_has_group(&tok, NULL);
    ASSERT(result == 0, "has_group with NULL group should return 0");
    return 0;
}

static int test_has_group_empty_groups(void) {
    GV_SSOToken tok;
    memset(&tok, 0, sizeof(tok));
    tok.groups = NULL;
    tok.group_count = 0;

    int result = sso_has_group(&tok, "admins");
    ASSERT(result == 0, "has_group with no groups should return 0");
    return 0;
}

static int test_free_token_null(void) {
    sso_free_token(NULL);
    return 0;
}

static int test_get_auth_url(void) {
    GV_SSOManager *mgr = create_oidc();
    ASSERT(mgr != NULL, "create");

    char url[2048];
    memset(url, 0, sizeof(url));

    int rc = sso_get_auth_url(mgr, "csrf-state-123", url, sizeof(url));
    if (rc == 0) {
        ASSERT(strlen(url) > 0, "auth URL should not be empty on success");
    }

    sso_destroy(mgr);
    return 0;
}

static int test_get_auth_url_small_buffer(void) {
    GV_SSOManager *mgr = create_oidc();
    ASSERT(mgr != NULL, "create");

    char url[8];
    memset(url, 0, sizeof(url));
    int rc = sso_get_auth_url(mgr, "state", url, sizeof(url));
    (void)rc;

    sso_destroy(mgr);
    return 0;
}

static int test_exchange_code_invalid(void) {
    GV_SSOManager *mgr = create_oidc();
    ASSERT(mgr != NULL, "create");

    GV_SSOToken *tok = sso_exchange_code(mgr, "invalid-auth-code");
    ASSERT(tok == NULL, "exchange with invalid code should return NULL");

    tok = sso_exchange_code(mgr, NULL);
    ASSERT(tok == NULL, "exchange with NULL code should return NULL");

    sso_destroy(mgr);
    return 0;
}

static int test_refresh_token_invalid(void) {
    GV_SSOManager *mgr = create_oidc();
    ASSERT(mgr != NULL, "create");

    GV_SSOToken *tok = sso_refresh_token(mgr, "invalid-refresh-token");
    ASSERT(tok == NULL, "refresh with invalid token should return NULL");

    tok = sso_refresh_token(mgr, NULL);
    ASSERT(tok == NULL, "refresh with NULL token should return NULL");

    sso_destroy(mgr);
    return 0;
}

static void b64_encode(const unsigned char *in, size_t n, char *out, int url) {
    const char *std = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const char *safe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    const char *a = url ? safe : std;
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned)in[i] << 16;
        if (i + 1 < n) v |= (unsigned)in[i + 1] << 8;
        if (i + 2 < n) v |= in[i + 2];
        out[o++] = a[(v >> 18) & 63];
        out[o++] = a[(v >> 12) & 63];
        if (i + 1 < n) out[o++] = a[(v >> 6) & 63]; else if (!url) out[o++] = '=';
        if (i + 2 < n) out[o++] = a[v & 63]; else if (!url) out[o++] = '=';
    }
    out[o] = '\0';
}

static void make_hs256_jwt(const char *secret, const char *payload, char *out) {
    const char *header = "{\"alg\":\"HS256\",\"typ\":\"JWT\"}";
    char h[256], p[2048];
    b64_encode((const unsigned char *)header, strlen(header), h, 1);
    b64_encode((const unsigned char *)payload, strlen(payload), p, 1);
    sprintf(out, "%s.%s", h, p);
    unsigned char mac[32];
    crypto_hmac_sha256((const unsigned char *)secret, strlen(secret),
                       (const unsigned char *)out, strlen(out), mac);
    char sig[64];
    b64_encode(mac, sizeof(mac), sig, 1);
    strcat(out, ".");
    strcat(out, sig);
}

static GV_SSOToken *validate_claims(GV_SSOManager *mgr, const char *claims_fmt,
                                    const char *nonce) {
    char payload[1024];
    snprintf(payload, sizeof(payload), claims_fmt, (unsigned long long)time(NULL) + 600);
    char jwt[4096];
    make_hs256_jwt("oidc-secret", payload, jwt);
    return sso_validate_token_nonce(mgr, jwt, nonce);
}

static int test_oidc_binding_and_config_copy(void) {
    char *issuer = strdup("https://idp.example.com");
    char *client = strdup("my-client");
    char *secret = strdup("oidc-secret");
    char *admins = strdup("g-admin");
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_OIDC;
    cfg.issuer_url = issuer;
    cfg.client_id = client;
    cfg.client_secret = secret;
    cfg.admin_groups = admins;
    GV_SSOManager *mgr = sso_create(&cfg);
    ASSERT(mgr != NULL, "create");
    memset(issuer, 'x', strlen(issuer)); free(issuer);
    memset(client, 'x', strlen(client)); free(client);
    memset(secret, 'x', strlen(secret)); free(secret);
    memset(admins, 'x', strlen(admins)); free(admins);

    GV_SSOToken *t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\",\"sub\":\"u1\","
        "\"exp\":%llu,\"groups\":[\"g-admin\"]}", NULL);
    ASSERT(t != NULL, "valid token after caller freed config strings");
    ASSERT(t->subject && strcmp(t->subject, "u1") == 0, "subject");
    ASSERT(t->is_admin == 1, "admin group from copied config");
    sso_free_token(t);

    t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com/\",\"aud\":[\"other\",\"my-client\"],"
        "\"azp\":\"my-client\",\"sub\":\"u2\",\"exp\":%llu}", NULL);
    ASSERT(t != NULL, "aud array containing client id accepted");
    sso_free_token(t);

    t = validate_claims(mgr,
        "{\"iss\":\"https://evil.example.com\",\"aud\":\"my-client\",\"sub\":\"u\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "wrong iss rejected");
    t = validate_claims(mgr,
        "{\"aud\":\"my-client\",\"sub\":\"u\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "missing iss rejected");
    t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com\",\"aud\":\"other-client\",\"sub\":\"u\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "wrong aud rejected");
    t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com\",\"aud\":[\"a\",\"b\"],\"sub\":\"u\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "aud array without client id rejected");
    t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com\",\"aud\":[\"my-client\",\"x\"],\"azp\":\"x\",\"sub\":\"u\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "azp mismatch rejected");
    t = validate_claims(mgr,
        "{\"profile\":{\"sub\":\"admin\",\"iss\":\"https://idp.example.com\",\"x\":[{\"y\":1}]},"
        "\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\",\"sub\":\"u3\",\"exp\":%llu}", NULL);
    ASSERT(t != NULL && t->subject && strcmp(t->subject, "u3") == 0, "nested claims do not shadow top-level ones");
    sso_free_token(t);
    t = validate_claims(mgr,
        "{\"profile\":{\"iss\":\"https://idp.example.com\"},\"aud\":\"my-client\",\"sub\":\"u\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "iss only inside a nested object rejected");
    t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\",\"name\":\"sub\",\"sub\":\"groups\","
        "\"groups\":[\"a\\\\b\",\"g-admin\"],\"exp\":%llu}", NULL);
    ASSERT(t != NULL && t->subject && strcmp(t->subject, "groups") == 0, "a value equal to a claim name is no claim");
    ASSERT(t->group_count == 2 && strcmp(t->groups[0], "a\\b") == 0 && t->is_admin == 1, "escaped groups");
    sso_free_token(t);
    t = validate_claims(mgr,
        "{\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\",\"sub\":\"u\",\"nbf\":\"x\",\"exp\":%llu}", NULL);
    ASSERT(t == NULL, "unreadable nbf rejected");

    sso_destroy(mgr);
    return 0;
}

static int test_oidc_allowed_groups(void) {
    static const struct { const char *allowed, *groups; int accepted, admin; } cases[] = {
        {"users, editors", "[\"editors\"]", 1, 0},
        {"users, editors", "[\"guests\",\"users\",\"admins\"]", 1, 1},
        {"users, editors", "[\"guests\"]", 0, 0},
        {"users, editors", "[\"user\"]", 0, 0},
        {"users, editors", "[\"admins\"]", 0, 0},
        {"users, editors", "[]", 0, 0},
        {"", "[\"guests\"]", 1, 0},
        {NULL, "[]", 1, 0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        GV_SSOConfig cfg = {.provider = GV_SSO_OIDC, .issuer_url = "https://idp.example.com", .client_id = "my-client",
                            .client_secret = "oidc-secret", .allowed_groups = cases[i].allowed, .admin_groups = "admins"};
        GV_SSOManager *mgr = sso_create(&cfg);
        ASSERT(mgr != NULL, "create");
        char claims[256];
        snprintf(claims, sizeof(claims), "{\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\",\"sub\":\"u\","
                 "\"exp\":%%llu,\"groups\":%s}", cases[i].groups);
        GV_SSOToken *t = validate_claims(mgr, claims, NULL);
        ASSERT((t != NULL) == cases[i].accepted, "only allowed groups log in");
        ASSERT(t == NULL || t->is_admin == cases[i].admin, "admin flag");
        sso_free_token(t);
        sso_destroy(mgr);
    }
    return 0;
}

static int test_oidc_nonce(void) {
    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_OIDC;
    cfg.issuer_url = "https://idp.example.com";
    cfg.client_id = "my-client";
    cfg.client_secret = "oidc-secret";
    GV_SSOManager *mgr = sso_create(&cfg);
    ASSERT(mgr != NULL, "create");
    const char *claims = "{\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\","
                         "\"sub\":\"u\",\"nonce\":\"n-123\",\"exp\":%llu}";
    GV_SSOToken *t = validate_claims(mgr, claims, "n-123");
    ASSERT(t != NULL, "matching nonce accepted");
    sso_free_token(t);
    t = validate_claims(mgr, claims, "n-999");
    ASSERT(t == NULL, "nonce mismatch rejected");
    t = validate_claims(mgr, "{\"iss\":\"https://idp.example.com\",\"aud\":\"my-client\","
                             "\"sub\":\"u\",\"exp\":%llu}", "n-123");
    ASSERT(t == NULL, "missing nonce rejected when expected");
    sso_destroy(mgr);
    return 0;
}

#ifdef GV_HAVE_OPENSSL
static void xs_time(time_t t, char *out, size_t n) {
    struct tm tmv;
    gmtime_r(&t, &tmv);
    strftime(out, n, "%Y-%m-%dT%H:%M:%SZ", &tmv);
}

static const char SAML_USERS[] =
    "<saml:Attribute Name=\"groups\"><saml:AttributeValue>users</saml:AttributeValue></saml:Attribute>";

static void build_assertion(char *out, size_t n, const char *id, const char *user,
                            const char *attrs) {
    char nb[64], na[64];
    time_t now = time(NULL);
    xs_time(now - 60, nb, sizeof(nb));
    xs_time(now + 3600, na, sizeof(na));
    snprintf(out, n,
        "<saml:Assertion xmlns:saml=\"urn:oasis:names:tc:SAML:2.0:assertion\" ID=\"%s\">"
        "<saml:Issuer>idp</saml:Issuer>"
        "<saml:Subject><saml:NameID>%s</saml:NameID></saml:Subject>"
        "<saml:Conditions NotBefore=\"%s\" NotOnOrAfter=\"%s\">"
        "<saml:AudienceRestriction><saml:Audience>urn:sp</saml:Audience></saml:AudienceRestriction>"
        "</saml:Conditions><saml:AttributeStatement>%s</saml:AttributeStatement>"
        "</saml:Assertion>", id, user, nb, na, attrs);
}

/** @brief Replace every @p from in @p s, which holds @p n bytes, by @p to. */
static void replace_all(char *s, size_t n, const char *from, const char *to) {
    size_t lf = strlen(from), lt = strlen(to);
    for (char *p = s; (p = strstr(p, from)) != NULL; p += lt) {
        if (strlen(s) + lt - lf >= n) return;
        memmove(p + lt, p + lf, strlen(p + lf) + 1);
        memcpy(p, to, lt);
    }
}

/** @brief Sign the element "_a1" @p bare is and write it with the signature after its Issuer. */
static int sign_element(EVP_PKEY *key, const char *bare, char *out, size_t n) {
    unsigned char dig[32];
    unsigned int dl = 0;
    EVP_Digest(bare, strlen(bare), dig, &dl, EVP_sha256(), NULL);
    char dig_b64[64];
    b64_encode(dig, dl, dig_b64, 0);
    char si[1024];
    snprintf(si, sizeof(si),
        "<ds:SignedInfo><ds:CanonicalizationMethod Algorithm=\"http://www.w3.org/2001/10/xml-exc-c14n#\"/>"
        "<ds:SignatureMethod Algorithm=\"http://www.w3.org/2001/04/xmldsig-more#rsa-sha256\"/>"
        "<ds:Reference URI=\"#_a1\"><ds:DigestMethod Algorithm=\"http://www.w3.org/2001/04/xmlenc#sha256\"/>"
        "<ds:DigestValue>%s</ds:DigestValue></ds:Reference></ds:SignedInfo>", dig_b64);
    unsigned char sigv[512];
    size_t sl = sizeof(sigv);
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    int ok = ctx && EVP_DigestSignInit(ctx, NULL, EVP_sha256(), NULL, key) == 1 &&
             EVP_DigestSign(ctx, sigv, &sl, (const unsigned char *)si, strlen(si)) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok) return -1;
    char sig_b64[1024];
    b64_encode(sigv, sl, sig_b64, 0);
    char sig[2560];
    snprintf(sig, sizeof(sig),
        "<ds:Signature xmlns:ds=\"http://www.w3.org/2000/09/xmldsig#\">%s"
        "<ds:SignatureValue>%s</ds:SignatureValue></ds:Signature>", si, sig_b64);
    const char *at = strstr(bare, ">idp</");
    at = at ? strchr(at + 6, '>') : NULL;
    if (!at) return -1;
    snprintf(out, n, "%.*s%s%s", (int)(at + 1 - bare), bare, sig, at + 1);
    return 0;
}

/** @brief Sign an assertion for alice carrying @p attrs, with its elements in namespace prefix @p prefix. */
static int sign_assertion(EVP_PKEY *key, const char *attrs, const char *prefix, char *out, size_t n) {
    char bare[4096];
    build_assertion(bare, sizeof(bare), "_a1", "alice", attrs);
    replace_all(bare, sizeof(bare), "saml:", prefix);
    return sign_element(key, bare, out, n);
}

/** @brief Copy @p doc to @p out with its signature moved in front of the first @p mark outside it, @p skip bytes further. */
static int move_signature(const char *doc, const char *mark, size_t skip, char *out, size_t n) {
    static const char close[] = "</ds:Signature>";
    const char *from = strstr(doc, "<ds:Signature "), *end = from ? strstr(from, close) : NULL;
    if (!end || strlen(doc) >= n) return -1;
    end += sizeof(close) - 1;
    size_t len = (size_t)(end - from);
    snprintf(out, n, "%.*s%s", (int)(from - doc), doc, end);
    char *at = strstr(out, mark);
    if (!at) return -1;
    at += skip;
    memmove(at + len, at, strlen(at) + 1);
    memcpy(at, from, len);
    return 0;
}

static GV_SSOToken *saml_validate(GV_SSOManager *mgr, const char *xml) {
    size_t len = strlen(xml);
    char *b64 = malloc(len * 2 + 8);
    if (!b64) return NULL;
    b64_encode((const unsigned char *)xml, len, b64, 0);
    GV_SSOToken *t = sso_validate_token(mgr, b64);
    free(b64);
    return t;
}

static GV_SSOManager *saml_manager(EVP_PKEY *key) {
    BIO *bio = BIO_new(BIO_s_mem());
    PEM_write_bio_PUBKEY(bio, key);
    char *pem_data = NULL;
    long pem_len = BIO_get_mem_data(bio, &pem_data);
    char *pem = calloc(1, (size_t)pem_len + 1);
    memcpy(pem, pem_data, (size_t)pem_len);
    BIO_free(bio);

    GV_SSOConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.provider = GV_SSO_SAML;
    cfg.saml_entity_id = "urn:sp";
    cfg.saml_idp_cert_pem = pem;
    cfg.admin_groups = "admins";
    GV_SSOManager *mgr = sso_create(&cfg);
    free(pem);
    return mgr;
}

static int test_saml_attribute_prefixes(void) {
    static const char attrs[] =
        "<saml:Attribute Name=\"displayName\"><saml:AttributeValue>Name=\"groups\"</saml:AttributeValue></saml:Attribute>"
        "<saml:Attribute Name=\"dept\" FriendlyName=\"groups\"><saml:AttributeValue>admins</saml:AttributeValue></saml:Attribute>"
        "<saml:Attribute Name=\"email\"><saml:AttributeValue xsi:type=\"xs:string\">a@b.c</saml:AttributeValue></saml:Attribute>"
        "<saml:Attribute Name=\"groups\"><saml:AttributeValue>users</saml:AttributeValue><saml:AttributeValue/>"
        "<saml:AttributeValue>admins<!-- x -->2</saml:AttributeValue>"
        "<saml:AttributeValue>r&amp;d</saml:AttributeValue></saml:Attribute>"
        "<saml:Attribute Name=\"other\"><saml:AttributeValue>admins</saml:AttributeValue></saml:Attribute>";
    static const char *const prefixes[] = {"saml:", "saml2:", "ns0:", ""};
    EVP_PKEY *key = EVP_RSA_gen(2048);
    ASSERT(key != NULL, "rsa keygen");
    GV_SSOManager *mgr = saml_manager(key);
    ASSERT(mgr != NULL, "create saml");
    int bad = 0;
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); i++) {
        static char doc[8192];
        ASSERT(sign_assertion(key, attrs, prefixes[i], doc, sizeof(doc)) == 0, "sign");
        GV_SSOToken *t = saml_validate(mgr, doc);
        if (!t || !t->subject || strcmp(t->subject, "alice") != 0 || !t->email || strcmp(t->email, "a@b.c") != 0 ||
            !t->name || strcmp(t->name, "Name=\"groups\"") != 0 || t->group_count != 2 ||
            strcmp(t->groups[0], "users") != 0 || strcmp(t->groups[1], "r&d") != 0 || t->is_admin) {
            fprintf(stderr, "FAIL: prefix '%s': token %d, %zu groups, name %s, admin %d\n", prefixes[i], t != NULL,
                    t ? t->group_count : 0, t && t->name ? t->name : "(none)", t ? t->is_admin : 0);
            bad++;
        }
        sso_free_token(t);
        char *g = strstr(doc, ">users<");
        ASSERT(g != NULL, "group present");
        memcpy(g + 1, "admin", 5);
        if (saml_validate(mgr, doc) != NULL) {
            fprintf(stderr, "FAIL: prefix '%s': tampered group accepted\n", prefixes[i]);
            bad++;
        }
        ASSERT(sign_assertion(key, "", prefixes[i], doc, sizeof(doc)) == 0, "sign without attributes");
        char *aud = strstr(doc, ">urn:sp<");
        ASSERT(aud != NULL, "audience present");
        memcpy(aud + 1, "urn:xx", 6);
        if (saml_validate(mgr, doc) != NULL) bad++;
    }
    sso_destroy(mgr);
    EVP_PKEY_free(key);
    return bad ? -1 : 0;
}

static int test_saml_moved_signature(void) {
    static const char attrs[] =
        "<saml:Attribute FriendlyName=\"groups\" Name=\"dept\"><saml:AttributeValue>admins</saml:AttributeValue></saml:Attribute>"
        "</saml:AttributeStatement><saml:AuthnStatement SessionNotOnOrAfter=\"2100-01-01T00:00:00Z\"/><saml:AttributeStatement>";
    static const struct { const char *mark; size_t skip; int old, ok; } moves[] = {
        {"<saml:Issuer>", 0, 0, 1},
        {"</saml:Assertion>", 0, 0, 1},
        {"<saml:Issuer>", 0, 1, 0},
        {"NotOnOrAfter=", 7, 1, 0},
        {"NotOnOrAfter=", 7, 0, 0},
        {"FriendlyName=", 8, 0, 0},
        {"FriendlyName=", 0, 0, 0},
        {"<saml:NameID>", 0, 0, 0},
        {"alice", 2, 0, 0},
        {"<saml:Audience>", 0, 0, 0},
        {"<!-- note -->", 5, 0, 0},
        {"<saml:Assertion ", 0, 0, 0},
    };
    EVP_PKEY *key = EVP_RSA_gen(2048);
    ASSERT(key != NULL, "rsa keygen");
    GV_SSOManager *mgr = saml_manager(key);
    ASSERT(mgr != NULL, "create saml");
    static char bare[2][8192], fresh[2][8192], doc[8192];
    for (int old = 0; old < 2; old++) {
        build_assertion(bare[old], sizeof(bare[old]), "_a1", "alice", attrs);
        replace_all(bare[old], sizeof(bare[old]), "<saml:Subject>", "<!-- note --><saml:Subject>");
        if (old) replace_all(bare[old], sizeof(bare[old]), " NotOnOrAfter=\"", " NotOnOrAfter=\"2001-01-01T00:00:00Z\" Was=\"");
        ASSERT(sign_element(key, bare[old], fresh[old], sizeof(fresh[old])) == 0, "sign");
    }
    int bad = 0;
    for (size_t i = 0; i < sizeof(moves) / sizeof(moves[0]); i++) {
        ASSERT(move_signature(fresh[moves[i].old], moves[i].mark, moves[i].skip, doc, sizeof(doc)) == 0, "move signature");
        GV_SSOToken *t = saml_validate(mgr, doc);
        if ((t != NULL) != moves[i].ok || (t && t->is_admin)) {
            fprintf(stderr, "FAIL: signature moved to '%s'+%zu, expired %d: accepted %d, admin %d\n", moves[i].mark,
                    moves[i].skip, moves[i].old, t != NULL, t ? t->is_admin : 0);
            bad++;
        }
        sso_free_token(t);
    }

    static char inner[4096], response[8192];
    build_assertion(inner, sizeof(inner), "_a2", "alice", SAML_USERS);
    snprintf(response, sizeof(response), "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" ID=\"_a1\">"
             "<saml:Issuer>idp</saml:Issuer>%s</samlp:Response>", inner);
    ASSERT(sign_element(key, response, fresh[0], sizeof(fresh[0])) == 0, "sign response");
    GV_SSOToken *t = saml_validate(mgr, fresh[0]);
    if (!t || !t->subject || strcmp(t->subject, "alice") != 0 || t->group_count != 1) {
        fprintf(stderr, "FAIL: signed response refused\n");
        bad++;
    }
    sso_free_token(t);
    ASSERT(move_signature(fresh[0], "<saml:Subject>", 0, doc, sizeof(doc)) == 0, "move signature");
    if ((t = saml_validate(mgr, doc)) != NULL) {
        fprintf(stderr, "FAIL: signature of the response accepted inside its assertion\n");
        bad++;
    }
    sso_free_token(t);
    sso_destroy(mgr);
    EVP_PKEY_free(key);
    return bad ? -1 : 0;
}

static int test_saml_conditions(void) {
    static const char session[] =
        "<saml:AuthnStatement NotBefore=\"2001-01-01T00:00:00Z\" "
        "NotOnOrAfter=\"2100-01-01T00:00:00Z\" SessionNotOnOrAfter=\"2100-01-01T00:00:00Z\"/>";
    static const struct { const char *from, *to; int ok; } edits[] = {
        {" NotOnOrAfter=\"", " NotOnOrAfter = \"", 1},
        {" NotOnOrAfter=\"", " Was=\"", 0},
        {" NotOnOrAfter=\"", " SessionNotOnOrAfter=\"", 0},
        {" NotOnOrAfter=\"", " x:NotOnOrAfter=\"", 0},
        {" NotOnOrAfter=\"", " Note=' NotOnOrAfter=\"2100-01-01T00:00:00Z\"' Was=\"", 0},
        {" NotBefore=\"", " Was=\"", 0},
        {" NotBefore=\"", " XNotBefore=\"", 0},
        {" NotOnOrAfter=\"", " Note=\">\" NotOnOrAfter=\"", 1},
    };
    EVP_PKEY *key = EVP_RSA_gen(2048);
    ASSERT(key != NULL, "rsa keygen");
    GV_SSOManager *mgr = saml_manager(key);
    ASSERT(mgr != NULL, "create saml");
    int bad = 0;
    for (size_t i = 0; i < sizeof(edits) / sizeof(edits[0]); i++) {
        static char bare[4096], doc[8192];
        build_assertion(bare, sizeof(bare), "_a1", "alice", "");
        replace_all(bare, sizeof(bare), edits[i].from, edits[i].to);
        replace_all(bare, sizeof(bare), "<saml:AttributeStatement></saml:AttributeStatement>", session);
        ASSERT(sign_element(key, bare, doc, sizeof(doc)) == 0, "sign");
        GV_SSOToken *t = saml_validate(mgr, doc);
        if ((t != NULL) != edits[i].ok) {
            fprintf(stderr, "FAIL: conditions with%s for%s: accepted %d\n", edits[i].to, edits[i].from, t != NULL);
            bad++;
        }
        sso_free_token(t);
    }
    sso_destroy(mgr);
    EVP_PKEY_free(key);
    return bad ? -1 : 0;
}

static int test_saml_repeated_groups(void) {
    static const char *const names[] = {
        "groups", "http://schemas.microsoft.com/ws/2008/06/identity/claims/groups",
    };
    EVP_PKEY *key = EVP_RSA_gen(2048);
    ASSERT(key != NULL, "rsa keygen");
    GV_SSOManager *mgr = saml_manager(key);
    ASSERT(mgr != NULL, "create saml");
    int bad = 0;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        static char attrs[4096], doc[8192];
        snprintf(attrs, sizeof(attrs),
            "<saml:Attribute Name=\"%s\"><saml:AttributeValue>users</saml:AttributeValue></saml:Attribute>"
            "<saml:Attribute Name=\"%s\"/>"
            "<saml:Attribute Name=\"other\"><saml:AttributeValue>x</saml:AttributeValue></saml:Attribute>"
            "<saml:Attribute FriendlyName=\"g\" Name=\"%s\"><saml:AttributeValue>dev</saml:AttributeValue>"
            "<saml:AttributeValue>admins</saml:AttributeValue></saml:Attribute>", names[i], names[i], names[i]);
        ASSERT(sign_assertion(key, attrs, "saml:", doc, sizeof(doc)) == 0, "sign");
        GV_SSOToken *t = saml_validate(mgr, doc);
        if (!t || t->group_count != 3 || strcmp(t->groups[0], "users") != 0 || strcmp(t->groups[1], "dev") != 0 ||
            strcmp(t->groups[2], "admins") != 0 || !t->is_admin) {
            fprintf(stderr, "FAIL: repeated '%s': token %d, %zu groups\n", names[i], t != NULL, t ? t->group_count : 0);
            bad++;
        }
        sso_free_token(t);
    }
    sso_destroy(mgr);
    EVP_PKEY_free(key);
    return bad ? -1 : 0;
}

static int test_saml_signature_wrapping(void) {
    EVP_PKEY *key = EVP_RSA_gen(2048);
    ASSERT(key != NULL, "rsa keygen");
    GV_SSOManager *mgr = saml_manager(key);
    ASSERT(mgr != NULL, "create saml");

    static char signed_a[8192], evil[4096], doc[16384];
    ASSERT(sign_assertion(key, SAML_USERS, "saml:", signed_a, sizeof(signed_a)) == 0, "sign");

    GV_SSOToken *t = saml_validate(mgr, signed_a);
    ASSERT(t != NULL, "genuine signed assertion accepted");
    ASSERT(t->subject && strcmp(t->subject, "alice") == 0, "subject from signed assertion");
    ASSERT(t->is_admin == 0, "not admin");
    sso_free_token(t);

    build_assertion(evil, sizeof(evil), "_evil", "root",
        "<saml:Attribute Name=\"groups\"><saml:AttributeValue>admins</saml:AttributeValue></saml:Attribute>");
    snprintf(doc, sizeof(doc),
        "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" ID=\"_r\">%s%s</samlp:Response>",
        evil, signed_a);
    ASSERT(saml_validate(mgr, doc) == NULL, "unsigned assertion before signed one rejected");

    snprintf(doc, sizeof(doc),
        "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" ID=\"_r\">%s%s</samlp:Response>",
        signed_a, evil);
    ASSERT(saml_validate(mgr, doc) == NULL, "unsigned assertion after signed one rejected");

    snprintf(doc, sizeof(doc),
        "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" ID=\"_r\">%s"
        "<ds:Signature xmlns:ds=\"http://www.w3.org/2000/09/xmldsig#\"></ds:Signature></samlp:Response>",
        signed_a);
    ASSERT(saml_validate(mgr, doc) == NULL, "second Signature rejected");

    snprintf(doc, sizeof(doc),
        "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" ID=\"_r\">"
        "<samlp:Extensions Note=\"_a1\"/>%s</samlp:Response>", signed_a);
    ASSERT(saml_validate(mgr, doc) == NULL, "duplicated reference id rejected");

    char tampered[8192];
    snprintf(tampered, sizeof(tampered), "%s", signed_a);
    char *nm = strstr(tampered, ">alice<");
    ASSERT(nm != NULL, "nameid present");
    memcpy(nm + 1, "admin", 5);
    ASSERT(saml_validate(mgr, tampered) == NULL, "tampered signed assertion rejected");

    sso_destroy(mgr);
    EVP_PKEY_free(key);
    return 0;
}
#endif

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing create_oidc...",            test_create_oidc},
        {"Testing create_saml...",            test_create_saml},
        {"Testing create_with_groups...",     test_create_with_groups},
        {"Testing destroy_null...",           test_destroy_null},
        {"Testing discover_no_idp...",        test_discover_no_idp},
        {"Testing validate_token_null...",    test_validate_token_null},
        {"Testing validate_token_invalid...", test_validate_token_invalid},
        {"Testing has_group_null_token...",   test_has_group_null_token},
        {"Testing has_group_null_group...",   test_has_group_null_group},
        {"Testing has_group_empty_groups...", test_has_group_empty_groups},
        {"Testing free_token_null...",        test_free_token_null},
        {"Testing get_auth_url...",           test_get_auth_url},
        {"Testing get_auth_url_small_buf...", test_get_auth_url_small_buffer},
        {"Testing exchange_code_invalid...",  test_exchange_code_invalid},
        {"Testing refresh_token_invalid...",  test_refresh_token_invalid},
        {"Testing oidc_binding_config_copy...", test_oidc_binding_and_config_copy},
        {"Testing oidc_allowed_groups...", test_oidc_allowed_groups},
        {"Testing oidc_nonce...",             test_oidc_nonce},
#ifdef GV_HAVE_OPENSSL
        {"Testing saml_signature_wrapping...", test_saml_signature_wrapping},
        {"Testing saml_attribute_prefixes...", test_saml_attribute_prefixes},
        {"Testing saml_moved_signature...", test_saml_moved_signature},
        {"Testing saml_conditions...", test_saml_conditions},
        {"Testing saml_repeated_groups...", test_saml_repeated_groups},
#endif
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
