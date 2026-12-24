/**
 * @file sigv4.c
 * @brief AWS Signature Version 4 request signing.
 */

#include "storage/sigv4.h"

#include <stdio.h>
#include <string.h>

#include "core/memory.h"
#include "core/utils.h"
#include "security/auth.h"
#include "security/crypto.h"

#define SIGV4_ALGORITHM "AWS4-HMAC-SHA256"
#define SIGV4_DATE_LEN 8

/** @brief Absorb the NUL-terminated @p s. */
static void sha_str(GV_Sha256Ctx *ctx, const char *s) {
    auth_sha256_update(ctx, s, strlen(s));
}

/** @brief Hex digest of the canonical form of @p req. */
static void canonical_hash(const GV_SigV4Request *req, char out[65]) {
    GV_Sha256Ctx ctx;
    unsigned char digest[32];
    auth_sha256_init(&ctx);
    sha_str(&ctx, req->method);
    sha_str(&ctx, "\n");
    sha_str(&ctx, req->path);
    sha_str(&ctx, "\n");
    sha_str(&ctx, req->query ? req->query : "");
    sha_str(&ctx, "\n");
    for (size_t i = 0; i < req->num_headers; i++) {
        sha_str(&ctx, req->headers[i].name);
        sha_str(&ctx, ":");
        sha_str(&ctx, req->headers[i].value);
        sha_str(&ctx, "\n");
    }
    sha_str(&ctx, "\n");
    for (size_t i = 0; i < req->num_headers; i++) {
        if (i) sha_str(&ctx, ";");
        sha_str(&ctx, req->headers[i].name);
    }
    sha_str(&ctx, "\n");
    sha_str(&ctx, req->payload_sha256);
    auth_sha256_final(&ctx, digest);
    auth_to_hex(digest, sizeof(digest), out);
}

/** @brief One link of the key derivation chain: @p key = HMAC(@p key, @p msg). */
static int derive(unsigned char key[32], const char *msg, size_t len) {
    unsigned char next[32];
    if (crypto_hmac_sha256(key, 32, (const unsigned char *)msg, len, next) != 0) return -1;
    memcpy(key, next, 32);
    gv_secure_zero(next, sizeof(next));
    return 0;
}

int gv_sigv4_signature(const GV_SigV4Request *req, char out[65]) {
    if (!req || !out || !req->access_key_id || !req->secret_access_key || !req->region || !req->service ||
        !req->amz_date || strlen(req->amz_date) < SIGV4_DATE_LEN || !req->method || !req->path ||
        !req->payload_sha256 || (!req->headers && req->num_headers))
        return -1;
    char hash[65];
    canonical_hash(req, hash);

    size_t n = strlen(req->region) + strlen(req->service) + strlen(req->amz_date) + 160;
    char *to_sign = (char *)gv_alloc(n);
    size_t secret_len = strlen(req->secret_access_key);
    char *secret = (char *)gv_alloc(secret_len + 5);
    unsigned char key[32], sig[32];
    int rc = -1;
    if (to_sign && secret) {
        int len = snprintf(to_sign, n, SIGV4_ALGORITHM "\n%s\n%.*s/%s/%s/aws4_request\n%s", req->amz_date,
                           SIGV4_DATE_LEN, req->amz_date, req->region, req->service, hash);
        memcpy(secret, "AWS4", 4);
        memcpy(secret + 4, req->secret_access_key, secret_len + 1);
        if (len > 0 && (size_t)len < n &&
            crypto_hmac_sha256((const unsigned char *)secret, secret_len + 4,
                               (const unsigned char *)req->amz_date, SIGV4_DATE_LEN, key) == 0 &&
            derive(key, req->region, strlen(req->region)) == 0 &&
            derive(key, req->service, strlen(req->service)) == 0 && derive(key, "aws4_request", 12) == 0 &&
            crypto_hmac_sha256(key, 32, (const unsigned char *)to_sign, (size_t)len, sig) == 0) {
            auth_to_hex(sig, sizeof(sig), out);
            rc = 0;
        }
    }
    gv_secure_zero(key, sizeof(key));
    if (secret) gv_secure_zero(secret, secret_len + 5);
    gv_free(secret);
    gv_free(to_sign);
    return rc;
}

char *gv_sigv4_authorization(const GV_SigV4Request *req) {
    char sig[65];
    if (gv_sigv4_signature(req, sig) != 0) return NULL;
    size_t n = strlen(req->access_key_id) + strlen(req->region) + strlen(req->service) + 256;
    for (size_t i = 0; i < req->num_headers; i++) n += strlen(req->headers[i].name) + 1;
    char *out = (char *)gv_alloc(n);
    if (!out) return NULL;
    int at = snprintf(out, n, SIGV4_ALGORITHM " Credential=%s/%.*s/%s/%s/aws4_request,SignedHeaders=",
                      req->access_key_id, SIGV4_DATE_LEN, req->amz_date, req->region, req->service);
    for (size_t i = 0; i < req->num_headers; i++)
        at += snprintf(out + at, n - (size_t)at, "%s%s", i ? ";" : "", req->headers[i].name);
    snprintf(out + at, n - (size_t)at, ",Signature=%s", sig);
    return out;
}

char *gv_sigv4_uri_encode(const char *src, int keep_slash) {
    static const char hex[] = "0123456789ABCDEF";
    if (!src) return NULL;
    size_t n = strlen(src);
    char *out = (char *)gv_alloc(n * 3 + 1);
    if (!out) return NULL;
    char *w = out;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)src[i];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
            c == '.' || c == '~' || (c == '/' && keep_slash)) {
            *w++ = (char)c;
        } else {
            *w++ = '%';
            *w++ = hex[c >> 4];
            *w++ = hex[c & 15];
        }
    }
    *w = '\0';
    return out;
}
