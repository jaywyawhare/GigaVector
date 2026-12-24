#ifndef GIGAVECTOR_SIGV4_H
#define GIGAVECTOR_SIGV4_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file sigv4.h
 * @brief AWS Signature Version 4 request signing (internal).
 */

/** One request header; @c name is lower case, @c value has no surrounding blanks. */
typedef struct {
    const char *name;
    const char *value;
} GV_SigV4Header;

/** Everything a signature covers. */
typedef struct {
    const char *access_key_id;
    const char *secret_access_key;
    const char *region;
    const char *service;
    const char *amz_date;            /**< "YYYYMMDDTHHMMSSZ" */
    const char *method;
    const char *path;                /**< Percent-encoded absolute path. */
    const char *query;               /**< Canonical query string: encoded and sorted, "" for none. */
    const GV_SigV4Header *headers;   /**< Signed headers, sorted by name. */
    size_t num_headers;
    const char *payload_sha256;      /**< Lower-case hex digest, or "UNSIGNED-PAYLOAD". */
} GV_SigV4Request;

/** @brief Write the lower-case hex signature of @p req (64 characters plus NUL) to @p out; 0 or -1. */
int gv_sigv4_signature(const GV_SigV4Request *req, char out[65]);

/** @brief gv_alloc'd Authorization header value for @p req, or NULL. */
char *gv_sigv4_authorization(const GV_SigV4Request *req);

/** @brief Percent-encode @p src per RFC 3986, keeping '/' when @p keep_slash; gv_alloc'd, or NULL. */
char *gv_sigv4_uri_encode(const char *src, int keep_slash);

#ifdef __cplusplus
}
#endif

#endif
