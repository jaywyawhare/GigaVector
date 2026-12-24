#ifndef GIGAVECTOR_GV_AUTH_H
#define GIGAVECTOR_GV_AUTH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file auth.h
 * @brief Authentication for GigaVector.
 *
 * Provides API key and JWT-based authentication.
 */

typedef enum {
    GV_AUTH_NONE = 0,               /**< No authentication required. */
    GV_AUTH_API_KEY = 1,            /**< API key authentication. */
    GV_AUTH_JWT = 2                 /**< JWT bearer token. */
} GV_AuthType;

/** Authorization scope granted to a credential. */
typedef enum {
    GV_SCOPE_READ_WRITE = 0,        /**< Reads and data writes/deletes (default); no admin ops. */
    GV_SCOPE_READ_ONLY  = 1,        /**< Reads/search only; mutations forbidden. */
    GV_SCOPE_ADMIN      = 2         /**< Everything, including admin ops. */
} GV_AuthScope;

typedef enum {
    GV_AUTH_SUCCESS = 0,            /**< Authentication successful. */
    GV_AUTH_INVALID_KEY = 1,        /**< Invalid API key. */
    GV_AUTH_EXPIRED = 2,            /**< Token expired. */
    GV_AUTH_INVALID_SIGNATURE = 3,  /**< Invalid JWT signature. */
    GV_AUTH_INVALID_FORMAT = 4,     /**< Malformed credential. */
    GV_AUTH_MISSING = 5             /**< No credentials provided. */
} GV_AuthResult;

typedef struct {
    char *key_id;                   /**< Key identifier. */
    char *key_hash;                 /**< SHA-256 hash of key. */
    char *description;              /**< Human-readable description. */
    uint64_t created_at;            /**< Creation timestamp. */
    uint64_t expires_at;            /**< Expiration (0 = never). */
    int enabled;                    /**< Whether key is active. */
    GV_AuthScope scope;             /**< Authorization scope (read-write / read-only). */
} GV_APIKey;

typedef struct {
    const char *secret;             /**< HMAC secret (HS256). */
    size_t secret_len;              /**< Secret length. */
    const char *issuer;             /**< Expected issuer (iss claim). */
    const char *audience;           /**< Expected audience (aud claim). */
    uint64_t clock_skew_seconds;    /**< Allowed clock skew (default: 60). */
} GV_JWTConfig;

typedef struct {
    GV_AuthType type;               /**< Authentication type. */
    GV_JWTConfig jwt;               /**< JWT configuration (if type == JWT). */
} GV_AuthConfig;

typedef struct {
    char *subject;                  /**< Subject (user/service ID). */
    char *key_id;                   /**< API key ID (if API key auth). */
    uint64_t auth_time;             /**< When authentication occurred. */
    uint64_t expires_at;            /**< When auth expires (0 = session). */
    void *claims;                   /**< Additional JWT claims (opaque). */
    GV_AuthScope scope;             /**< Authorization scope of the credential. */
} GV_Identity;

typedef struct GV_AuthManager GV_AuthManager;

/**
 * @brief Initialize authentication configuration with defaults.
 *
 * @param config Configuration to initialize.
 */
void auth_config_init(GV_AuthConfig *config);

/**
 * @brief Create an authentication manager.
 *
 * @param config Authentication configuration (NULL for no auth); its strings are copied.
 * @return Auth manager instance, or NULL on error.
 */
GV_AuthManager *auth_create(const GV_AuthConfig *config);

/**
 * @brief Destroy an authentication manager.
 *
 * @param auth Auth manager instance (safe to call with NULL).
 */
void auth_destroy(GV_AuthManager *auth);

/**
 * @brief Generate a new API key.
 *
 * @param auth Auth manager.
 * @param description Human-readable description.
 * @param expires_at Expiration timestamp (0 = never).
 * @param key_out Output buffer for generated key (at least 65 bytes: 64 hex + NUL).
 * @param key_id_out Output buffer for key ID (at least 33 bytes: 32 hex + NUL).
 * @return 0 on success, -1 on error.
 */
int auth_generate_api_key(GV_AuthManager *auth, const char *description,
                              uint64_t expires_at, char *key_out, char *key_id_out);

/**
 * @brief Generate a new API key with an explicit authorization scope.
 *
 * Like auth_generate_api_key but grants @p scope (e.g. GV_SCOPE_READ_ONLY for
 * a key that may read/search but not mutate).
 */
int auth_generate_api_key_scoped(GV_AuthManager *auth, const char *description,
                                     uint64_t expires_at, GV_AuthScope scope,
                                     char *key_out, char *key_id_out);

/**
 * @brief Add an existing API key.
 *
 * @param auth Auth manager.
 * @param key_id Key identifier.
 * @param key_hash SHA-256 hash of key (64 lowercase hex chars).
 * @param description Human-readable description.
 * @param expires_at Expiration timestamp (0 = never).
 * @return 0 on success, -1 on error (malformed hash, duplicate key id or hash, or no free slot).
 */
int auth_add_api_key(GV_AuthManager *auth, const char *key_id,
                         const char *key_hash, const char *description,
                         uint64_t expires_at);

/** @brief auth_add_api_key granting @p scope. */
int auth_add_api_key_scoped(GV_AuthManager *auth, const char *key_id, const char *key_hash,
                            const char *description, uint64_t expires_at, GV_AuthScope scope);

/** @brief Write the hash auth_add_api_key takes for @p api_key (64 hex characters) to @p out; 0 or -1. */
int auth_hash_api_key(const char *api_key, char out[65]);

/**
 * @brief Revoke an API key.
 *
 * The key stays listed as disabled; revoked and expired keys are purged when the key table fills.
 * @param auth Auth manager.
 * @param key_id Key identifier to revoke.
 * @return 0 on success, -1 on error.
 */
int auth_revoke_api_key(GV_AuthManager *auth, const char *key_id);

/**
 * @brief List all API keys.
 *
 * @param auth Auth manager.
 * @param keys Output array of keys.
 * @param count Output count.
 * @return 0 on success, -1 on error.
 */
int auth_list_api_keys(GV_AuthManager *auth, GV_APIKey **keys, size_t *count);

/**
 * @brief Free API key list.
 *
 * @param keys Keys array to free.
 * @param count Number of keys.
 */
void auth_free_api_keys(GV_APIKey *keys, size_t count);

/**
 * @brief Authenticate with an API key.
 *
 * @param auth Auth manager.
 * @param api_key API key string.
 * @param identity Output identity on success.
 * @return Authentication result.
 */
GV_AuthResult auth_verify_api_key(GV_AuthManager *auth, const char *api_key,
                                      GV_Identity *identity);

/**
 * @brief Authenticate with a JWT.
 *
 * @param auth Auth manager.
 * @param token JWT token string.
 * @param identity Output identity on success.
 * @return Authentication result.
 */
GV_AuthResult auth_verify_jwt(GV_AuthManager *auth, const char *token,
                                  GV_Identity *identity);

/**
 * @brief Authenticate with any credential.
 *
 * Validates an API key when the type is GV_AUTH_API_KEY, a JWT when it is GV_AUTH_JWT;
 * the other kind is rejected with GV_AUTH_INVALID_FORMAT.
 *
 * @param auth Auth manager.
 * @param credential Credential string (API key or JWT).
 * @param identity Output identity on success.
 * @return Authentication result.
 */
GV_AuthResult auth_authenticate(GV_AuthManager *auth, const char *credential,
                                    GV_Identity *identity);

/**
 * @brief Free identity resources.
 *
 * @param identity Identity to free.
 */
void auth_free_identity(GV_Identity *identity);

/**
 * @brief Generate a JWT token.
 *
 * @param auth Auth manager.
 * @param subject Subject (user/service ID).
 * @param expires_in Seconds until expiration.
 * @param token_out Output buffer for token (must be large enough).
 * @param token_size Size of output buffer.
 * @return 0 on success, -1 on error.
 */
int auth_generate_jwt(GV_AuthManager *auth, const char *subject,
                          uint64_t expires_in, char *token_out, size_t token_size);

/**
 * @brief Get auth result description.
 *
 * @param result Auth result.
 * @return Human-readable description.
 */
const char *auth_result_string(GV_AuthResult result);

/**
 * @brief Compute SHA-256 hash.
 *
 * @param data Input data.
 * @param len Data length.
 * @param hash_out Output buffer (32 bytes).
 * @return 0 on success, -1 on error.
 */
int auth_sha256(const void *data, size_t len, unsigned char *hash_out);

/**
 * @brief Convert hash to hex string.
 *
 * @param hash Hash bytes.
 * @param hash_len Hash length.
 * @param hex_out Output buffer (2 * hash_len + 1).
 */
void auth_to_hex(const unsigned char *hash, size_t hash_len, char *hex_out);

/** @brief Incremental SHA-256 state. */
typedef struct {
    uint8_t data[64];
    uint32_t datalen;
    uint64_t bitlen;
    uint32_t state[8];
} GV_Sha256Ctx;

/** @brief HMAC-SHA256 key schedule: hash states after absorbing K^ipad and K^opad. */
typedef struct {
    GV_Sha256Ctx inner;
    GV_Sha256Ctx outer;
} GV_HmacSha256Key;

/** @brief Reset @p ctx to the SHA-256 initial state. */
void auth_sha256_init(GV_Sha256Ctx *ctx);

/** @brief Absorb @p len bytes of @p data into @p ctx. */
void auth_sha256_update(GV_Sha256Ctx *ctx, const void *data, size_t len);

/** @brief Finish @p ctx and write the 32-byte digest to @p hash_out. */
void auth_sha256_final(GV_Sha256Ctx *ctx, unsigned char *hash_out);

/** @brief Precompute the HMAC-SHA256 inner/outer states for @p key (RFC 2104). */
void auth_hmac_sha256_key(GV_HmacSha256Key *hk, const unsigned char *key, size_t key_len);

/** @brief Start an HMAC: copy the prepared inner state into @p work. */
void auth_hmac_sha256_begin(const GV_HmacSha256Key *hk, GV_Sha256Ctx *work);

/** @brief Finish an HMAC begun with auth_hmac_sha256_begin, writing 32 bytes to @p mac_out. */
void auth_hmac_sha256_end(const GV_HmacSha256Key *hk, GV_Sha256Ctx *work, unsigned char *mac_out);

/** @brief One-shot HMAC-SHA256 of @p data under a prepared key. */
void auth_hmac_sha256(const GV_HmacSha256Key *hk, const void *data, size_t len,
                      unsigned char *mac_out);

/** @brief Generate a JWT carrying a space-separated "scope" claim for @p scope. */
int auth_generate_jwt_scoped(GV_AuthManager *auth, const char *subject,
                             uint64_t expires_in, GV_AuthScope scope,
                             char *token_out, size_t token_size);

/** @brief Map a JWT "scope"/"role" claim to a GV_AuthScope; unknown values map to read-only. */
GV_AuthScope auth_scope_from_claim(const char *scope_claim, const char *role_claim);

/** @brief Decode one base64url segment of a JWT to a JSON object to free, NULL when it is not exactly one. */
struct GV_JsonValue *auth_jwt_segment(const char *b64, size_t len);

/** @brief Read the top-level time claim @p key: 1 when set, 0 when absent, -1 when it is no usable time. */
int auth_jwt_time(const struct GV_JsonValue *claims, const char *key, uint64_t *out);

/** @brief 1 when the "aud" claim is @p audience or an array with that string in it. */
int auth_jwt_has_audience(const struct GV_JsonValue *claims, const char *audience);

/** @brief auth_authenticate's decision without allocating an identity; *scope_out gets the credential scope. */
GV_AuthResult auth_authenticate_scope(GV_AuthManager *auth, const char *credential,
                                      GV_AuthScope *scope_out);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_AUTH_H */
