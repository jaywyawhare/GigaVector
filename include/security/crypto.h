#ifndef GIGAVECTOR_GV_CRYPTO_H
#define GIGAVECTOR_GV_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file crypto.h
 * @brief AES-256 encryption at rest, hashing and secure randomness.
 */

typedef enum {
    GV_CRYPTO_NONE = 0,             /**< No encryption. */
    GV_CRYPTO_AES_256_CBC = 1,      /**< AES-256 CBC, encrypt-then-MAC. Without OpenSSL the cipher is NOT constant-time:
                                     * prefer GCM for data an attacker can reach. */
    GV_CRYPTO_AES_256_GCM = 2       /**< AES-256 GCM (authenticated AEAD, preferred).
                                     *   Requires OpenSSL; fails closed otherwise. */
} GV_CryptoAlgorithm;

typedef enum {
    GV_KDF_NONE = 0,                /**< Use key directly (must be 32 bytes). */
    GV_KDF_PBKDF2 = 1,              /**< PBKDF2-HMAC-SHA256. */
    GV_KDF_SCRYPT = 2               /**< scrypt (memory-hard). */
} GV_KDFType;

typedef struct {
    GV_CryptoAlgorithm algorithm;   /**< Encryption algorithm. */
    GV_KDFType kdf;                 /**< Key derivation function. */
    uint32_t kdf_iterations;        /**< KDF iterations (PBKDF2). */
} GV_CryptoConfig;

typedef struct {
    unsigned char key[32];          /**< 256-bit key. */
    unsigned char iv[16];           /**< Initialization vector. */
} GV_CryptoKey;

typedef struct GV_CryptoContext GV_CryptoContext;

/**
 * @brief Fill @p config with the defaults: CBC, and PBKDF2 with 100000 iterations.
 * @param config Configuration to initialize.
 */
void crypto_config_init(GV_CryptoConfig *config);

/**
 * @brief Create a crypto context.
 *
 * @param config Crypto configuration (NULL for defaults).
 * @return Crypto context, or NULL on error.
 */
GV_CryptoContext *crypto_create(const GV_CryptoConfig *config);

/**
 * @brief The algorithm to use for new ciphertext: GCM with OpenSSL, else CBC.
 * Store it with the ciphertext, which may be read by a build whose provider differs.
 */
GV_CryptoAlgorithm crypto_preferred_aead(void);

/**
 * @brief Destroy a crypto context.
 *
 * Securely wipes keys from memory.
 *
 * @param ctx Crypto context (safe to call with NULL).
 */
void crypto_destroy(GV_CryptoContext *ctx);

/**
 * @brief Derive a key from a password.
 *
 * @param ctx Crypto context.
 * @param password Password string.
 * @param password_len Password length.
 * @param salt Salt bytes (16 bytes recommended).
 * @param salt_len Salt length.
 * @param key Output key structure.
 * @return 0 on success, -1 on error.
 */
int crypto_derive_key(GV_CryptoContext *ctx, const char *password,
                          size_t password_len, const unsigned char *salt,
                          size_t salt_len, GV_CryptoKey *key);

/**
 * @brief Generate a random key.
 *
 * @param key Output key structure.
 * @return 0 on success, -1 on error.
 */
int crypto_generate_key(GV_CryptoKey *key);

/**
 * @brief Generate a random IV.
 *
 * @param iv Output IV buffer (16 bytes).
 * @return 0 on success, -1 on error.
 */
int crypto_generate_iv(unsigned char *iv);

/**
 * @brief Generate random salt.
 *
 * @param salt Output salt buffer.
 * @param salt_len Salt length (16 bytes recommended).
 * @return 0 on success, -1 on error.
 */
int crypto_generate_salt(unsigned char *salt, size_t salt_len);

/**
 * @brief Fill @p buf with @p len bytes from the platform's secure random source.
 * @return 0 on success, -1 if no source of randomness was available.
 */
int gv_secure_random_bytes(unsigned char *buf, size_t len);

/**
 * @brief Securely wipe key from memory.
 *
 * @param key Key to wipe.
 */
void crypto_wipe_key(GV_CryptoKey *key);

/**
 * @brief Encrypt data.
 *
 * @param ctx Crypto context.
 * @param key Encryption key.
 * @param plaintext Input data.
 * @param plaintext_len Input length.
 * @param ciphertext Output buffer (must be at least plaintext_len + 64 bytes:
 *        a per-message nonce/IV prefix plus GCM tag, or CBC PKCS7 padding plus
 *        a 32-byte encrypt-then-MAC tag).
 * @param ciphertext_len Output length.
 * @return 0 on success, -1 on error.
 */
int crypto_encrypt(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                       const unsigned char *plaintext, size_t plaintext_len,
                       unsigned char *ciphertext, size_t *ciphertext_len);

/**
 * @brief Decrypt data.
 *
 * @param ctx Crypto context.
 * @param key Decryption key.
 * @param ciphertext Input data.
 * @param ciphertext_len Input length.
 * @param plaintext Output buffer (can be same size as ciphertext).
 * @param plaintext_len Output length.
 * @return 0 on success, -1 on error.
 */
int crypto_decrypt(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                       const unsigned char *ciphertext, size_t ciphertext_len,
                       unsigned char *plaintext, size_t *plaintext_len);

/**
 * @brief Unauthenticated AES-256-CBC decrypt, for backups written before ciphertext carried a MAC.
 * Use ONLY on trusted local files.
 */
int crypto_decrypt_cbc_legacy(const GV_CryptoKey *key,
                              const unsigned char *ciphertext, size_t ciphertext_len,
                              unsigned char *plaintext, size_t *plaintext_len);

/**
 * @brief Encrypt a file (format v2: position-bound AEAD chunks, atomic replace).
 * @return 0 on success, -1 on error.
 */
int crypto_encrypt_file(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                            const char *input_path, const char *output_path);

/**
 * @brief Decrypt a file written by crypto_encrypt_file (atomic replace once every chunk verifies).
 * @return 0 on success, -1 on error or tampering.
 */
int crypto_decrypt_file(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                            const char *input_path, const char *output_path);

/**
 * @brief Decrypt a headerless v1 file (chunks not position-bound: trusted files only).
 * @return 0 on success, -1 on error.
 */
int crypto_decrypt_file_legacy(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                               const char *input_path, const char *output_path);

/**
 * @brief Compute HMAC-SHA256.
 *
 * @param key HMAC key.
 * @param key_len Key length.
 * @param data Input data.
 * @param data_len Data length.
 * @param hmac Output buffer (32 bytes).
 * @return 0 on success, -1 on error.
 */
int crypto_hmac_sha256(const unsigned char *key, size_t key_len,
                           const unsigned char *data, size_t data_len,
                           unsigned char *hmac);

/**
 * @brief Compare two byte arrays in constant time.
 *
 * Prevents timing attacks.
 *
 * @param a First array.
 * @param b Second array.
 * @param len Length to compare.
 * @return 0 if equal, non-zero otherwise.
 */
int crypto_constant_time_compare(const unsigned char *a,
                                     const unsigned char *b, size_t len);

/**
 * @brief Get algorithm name.
 *
 * @param algorithm Algorithm enum.
 * @return Algorithm name string.
 */
const char *crypto_algorithm_string(GV_CryptoAlgorithm algorithm);

/**
 * @brief Decode a base64url string (RFC 4648 section 5; '=' padding optional); any other byte is an error.
 * @p *out_len gets the bytes written, or the capacity needed when @p out is too small.
 * @return 0 on success, -1 on bad input or insufficient buffer.
 */
int crypto_base64url_decode(const char *in, size_t in_len,
                            unsigned char *out, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
