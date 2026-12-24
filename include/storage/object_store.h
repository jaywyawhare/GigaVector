#ifndef GIGAVECTOR_OBJECT_STORE_H
#define GIGAVECTOR_OBJECT_STORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file object_store.h
 * @brief Object store (key to bytes): a local directory, S3, or caller-supplied hooks.
 *
 * object_store_wrap() needs the first five GV_ObjectStoreOps hooks; the others are optional.
 */

#define GV_OBJECT_ERROR       (-1) /**< I/O, transport or argument error; the outcome of a write is unknown. */
#define GV_OBJECT_NOT_FOUND   (-2) /**< The key does not exist. */
#define GV_OBJECT_CONFLICT    (-3) /**< A conditional put's precondition did not hold. */
#define GV_OBJECT_UNSUPPORTED (-4) /**< The backend does not implement this operation. */

/** Bytes an entity tag buffer must hold, terminator included. */
#define GV_OBJECT_ETAG_MAX 128

typedef struct GV_ObjectStore GV_ObjectStore;

/** One ranged read of @c len bytes at @c off of object @c key into @c buf. */
typedef struct {
    const char *key;
    uint64_t    off;
    size_t      len;
    void       *buf;
    size_t      got;    /**< Out: bytes read, short only at the end of the object. */
    int         status; /**< Out: 0 or a GV_OBJECT_* code. */
} GV_ObjectRange;

/** Called once per listed object; return non-zero to stop the listing. @p mtime is in unix seconds. */
typedef int (*GV_ObjectListFn)(void *arg, const char *key, uint64_t size, int64_t mtime);

typedef struct {
    int  (*put)(void *ctx, const char *key, const void *data, size_t len);
    int  (*get)(void *ctx, const char *key, void **data_out, size_t *len_out); /**< Caller frees *data_out with gv_free(). */
    int  (*del)(void *ctx, const char *key);
    int  (*exists)(void *ctx, const char *key); /**< 1 present, 0 absent, -1 error. */
    void (*destroy)(void *ctx);
    void *ctx;

    /** Optional: run every range, concurrently where possible, setting got and status; 0 when all succeeded. */
    int  (*get_ranges)(void *ctx, GV_ObjectRange *ranges, size_t n);
    /** Optional: get that also returns the object's entity tag. */
    int  (*get_tagged)(void *ctx, const char *key, void **data_out, size_t *len_out,
                       char etag[GV_OBJECT_ETAG_MAX]);
    /** Optional: atomic put if the key is absent (@p if_match NULL) or still has tag @p if_match. */
    int  (*put_if)(void *ctx, const char *key, const void *data, size_t len, const char *if_match,
                   char etag_out[GV_OBJECT_ETAG_MAX]);
    /** Optional: visit every key starting with @p prefix, in no particular order. */
    int  (*list)(void *ctx, const char *prefix, GV_ObjectListFn fn, void *arg);
} GV_ObjectStoreOps;

/** Wrap a custom backend (e.g. an S3 client). Takes ownership of ops.ctx via
 *  ops.destroy. Returns NULL on error. */
GV_ObjectStore *object_store_wrap(const GV_ObjectStoreOps *ops);

/** Filesystem backend: @p root_dir is created if absent and used as the store. */
GV_ObjectStore *object_store_open_fs(const char *root_dir);

/** S3 backend settings; a NULL string falls back to the environment variable named beside it. */
typedef struct {
    const char *endpoint;          /**< e.g. "https://host:9000"; AWS_ENDPOINT_URL_S3, AWS_ENDPOINT_URL, else AWS. */
    const char *region;            /**< AWS_REGION, AWS_DEFAULT_REGION, else "us-east-1". */
    const char *bucket;            /**< Required. */
    const char *prefix;            /**< Prepended to every key; NULL for none. */
    const char *access_key_id;     /**< AWS_ACCESS_KEY_ID. */
    const char *secret_access_key; /**< AWS_SECRET_ACCESS_KEY. */
    const char *session_token;     /**< AWS_SESSION_TOKEN; optional, read from the environment only with the keys. */
    int         path_style;        /**< Non-zero: endpoint/bucket/key instead of bucket.endpoint/key. */
    int         insecure_tls;      /**< Non-zero skips certificate verification. */
    long        timeout_ms;        /**< An attempt that moves no data for this long is retried; 0 = 10000. */
    size_t      max_connections;   /**< Concurrent requests per batch; 0 = 128. */
    int         max_attempts;      /**< Attempts per request including the first; 0 = 4. */
    long        retry_base_ms;     /**< Backoff base; 0 = 250. */
} GV_S3Config;

/** S3-compatible backend signing with SigV4. NULL when credentials or the bucket are missing or built without libcurl. */
GV_ObjectStore *object_store_open_s3(const GV_S3Config *config);

void object_store_destroy(GV_ObjectStore *os);

int object_store_put(GV_ObjectStore *os, const char *key, const void *data, size_t len);
/** On success sets *data_out (caller frees with gv_free()) and *len_out. */
int object_store_get(GV_ObjectStore *os, const char *key, void **data_out, size_t *len_out);
int object_store_delete(GV_ObjectStore *os, const char *key);
int object_store_exists(GV_ObjectStore *os, const char *key);

/** Read up to @p len bytes at @p off into @p buf; *got is short only at the end of the object. 0 or GV_OBJECT_*. */
int object_store_get_range(GV_ObjectStore *os, const char *key, uint64_t off, size_t len, void *buf, size_t *got);
/** Run @p n ranged reads as one batch, whole-object gets standing in when the backend has no range hook. 0 when all succeeded. */
int object_store_get_ranges(GV_ObjectStore *os, GV_ObjectRange *ranges, size_t n);
/** object_store_get plus the entity tag to pass to object_store_put_if_match. 0 or GV_OBJECT_*. */
int object_store_get_tagged(GV_ObjectStore *os, const char *key, void **data_out, size_t *len_out,
                            char etag[GV_OBJECT_ETAG_MAX]);
/** Create @p key only if it does not exist. @p etag_out may be NULL. 0, GV_OBJECT_CONFLICT or another GV_OBJECT_*. */
int object_store_put_if_absent(GV_ObjectStore *os, const char *key, const void *data, size_t len,
                               char etag_out[GV_OBJECT_ETAG_MAX]);
/** Replace @p key only while its tag is still @p etag. @p etag_out may be NULL. 0, GV_OBJECT_CONFLICT or another GV_OBJECT_*. */
int object_store_put_if_match(GV_ObjectStore *os, const char *key, const void *data, size_t len,
                              const char *etag, char etag_out[GV_OBJECT_ETAG_MAX]);
/** Visit every key starting with @p prefix. 0, or GV_OBJECT_* (UNSUPPORTED when the backend cannot list). */
int object_store_list(GV_ObjectStore *os, const char *prefix, GV_ObjectListFn fn, void *arg);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_OBJECT_STORE_H */
