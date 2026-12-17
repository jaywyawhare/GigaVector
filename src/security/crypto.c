/**
 * @file crypto.c
 * @brief Encryption implementation.
 *
 * This is a portable implementation. For production, consider using
 * OpenSSL or libsodium for better performance and security auditing.
 */

#include "security/crypto.h"
#include "core/memory.h"
#include "core/utils.h"
#include "security/auth.h"  /* For SHA-256 */
#include "core/atomic_file.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#ifdef __linux__
#include <sys/random.h>
#elif defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#endif

#ifdef GV_HAVE_OPENSSL
#include <openssl/evp.h>
#endif

/* AES-256-GCM authenticated tag length (bytes). */
#define GCM_TAG_LEN 16
/* Per-message GCM nonce (96-bit) and CBC IV lengths. A FRESH random value is
 * generated for every crypto_encrypt() call and prepended to the output, so the
 * (key, nonce) pair is never reused - the old code took the nonce from the fixed
 * key->iv, which is catastrophic for GCM across multiple messages. */
#define GCM_NONCE_LEN 12
#define CBC_IV_LEN    16
/* CBC is now authenticated via encrypt-then-MAC: an HMAC-SHA256 over
 * IV||ciphertext is appended and verified (constant-time) BEFORE decryption,
 * so a tampered/probed ciphertext is rejected without ever reaching the PKCS7
 * unpadding - this closes the padding oracle (not just the timing side the
 * constant-time check already covered). */
#define CBC_MAC_LEN 32
/* Max bytes crypto_encrypt adds over the plaintext: IV/nonce prefix + tag/pad
 * (+ CBC MAC). GCM: 12 nonce + 16 tag = 28; CBC: 16 IV + up-to-16 pad + 32 MAC
 * = 64. */
#define CRYPTO_MAX_OVERHEAD 64

struct GV_CryptoContext {
    GV_CryptoConfig config;
};

/* Software AES-256 (table-based) used ONLY on the AES-256-CBC path, and ONLY in
 * builds WITHOUT OpenSSL (GV_HAVE_OPENSSL undefined). SECURITY CAVEAT: these
 * S-box table lookups are indexed by key/data-dependent bytes, so this software
 * block cipher is NOT constant-time and is exposed to cache-timing key recovery.
 * It exists purely as a portability fallback for environments that lack OpenSSL.
 *   - Preferred: build with OpenSSL (CMake auto-detects it; Makefile: pass
 *     OPENSSL_FLAGS=-DGV_HAVE_OPENSSL). Then AES-256-GCM via OpenSSL's
 *     constant-time (AES-NI) implementation is selected automatically.
 *   - Do NOT use this software CBC fallback for attacker-reachable ciphertext.
 *     GCM already fails closed without OpenSSL (crypto_encrypt/decrypt).
 * AES S-box */
static const unsigned char sbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
};

/* Inverse S-box */
static const unsigned char rsbox[256] = {
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d
};

/* Rcon */
static const unsigned char Rcon[11] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36
};

/** @brief Multiply by x (0x02) in GF(2^8) with the AES polynomial. */
static unsigned char xtime(unsigned char a) {
    return (unsigned char)((a << 1) ^ ((a >> 7) * 0x1b));
}

/* Key expansion for AES-256 */
static void aes256_key_expansion(const unsigned char *key, unsigned char *roundkeys) {
    unsigned char temp[4];
    int i = 0;

    /* First 32 bytes are the key */
    memcpy(roundkeys, key, 32);
    i = 8;

    while (i < 60) {
        temp[0] = roundkeys[(i - 1) * 4 + 0];
        temp[1] = roundkeys[(i - 1) * 4 + 1];
        temp[2] = roundkeys[(i - 1) * 4 + 2];
        temp[3] = roundkeys[(i - 1) * 4 + 3];

        if (i % 8 == 0) {
            /* RotWord + SubWord + Rcon */
            unsigned char t = temp[0];
            temp[0] = sbox[temp[1]] ^ Rcon[i / 8];
            temp[1] = sbox[temp[2]];
            temp[2] = sbox[temp[3]];
            temp[3] = sbox[t];
        } else if (i % 8 == 4) {
            /* SubWord only */
            temp[0] = sbox[temp[0]];
            temp[1] = sbox[temp[1]];
            temp[2] = sbox[temp[2]];
            temp[3] = sbox[temp[3]];
        }

        roundkeys[i * 4 + 0] = roundkeys[(i - 8) * 4 + 0] ^ temp[0];
        roundkeys[i * 4 + 1] = roundkeys[(i - 8) * 4 + 1] ^ temp[1];
        roundkeys[i * 4 + 2] = roundkeys[(i - 8) * 4 + 2] ^ temp[2];
        roundkeys[i * 4 + 3] = roundkeys[(i - 8) * 4 + 3] ^ temp[3];
        i++;
    }
}

/* AES add round key */
static void add_round_key(unsigned char state[16], const unsigned char *roundkey) {
    for (int i = 0; i < 16; i++) {
        state[i] ^= roundkey[i];
    }
}

/* AES sub bytes */
static void sub_bytes(unsigned char state[16]) {
    for (int i = 0; i < 16; i++) {
        state[i] = sbox[state[i]];
    }
}

static void inv_sub_bytes(unsigned char state[16]) {
    for (int i = 0; i < 16; i++) {
        state[i] = rsbox[state[i]];
    }
}

/* AES shift rows */
static void shift_rows(unsigned char state[16]) {
    unsigned char temp;
    /* Row 1: shift left 1 */
    temp = state[1]; state[1] = state[5]; state[5] = state[9]; state[9] = state[13]; state[13] = temp;
    /* Row 2: shift left 2 */
    temp = state[2]; state[2] = state[10]; state[10] = temp;
    temp = state[6]; state[6] = state[14]; state[14] = temp;
    /* Row 3: shift left 3 (= right 1) */
    temp = state[15]; state[15] = state[11]; state[11] = state[7]; state[7] = state[3]; state[3] = temp;
}

static void inv_shift_rows(unsigned char state[16]) {
    unsigned char temp;
    /* Row 1: shift right 1 */
    temp = state[13]; state[13] = state[9]; state[9] = state[5]; state[5] = state[1]; state[1] = temp;
    /* Row 2: shift right 2 */
    temp = state[2]; state[2] = state[10]; state[10] = temp;
    temp = state[6]; state[6] = state[14]; state[14] = temp;
    /* Row 3: shift right 3 (= left 1) */
    temp = state[3]; state[3] = state[7]; state[7] = state[11]; state[11] = state[15]; state[15] = temp;
}

/* AES mix columns */
static void mix_columns(unsigned char state[16]) {
    for (int i = 0; i < 4; i++) {
        unsigned char *col = state + i * 4;
        unsigned char a = col[0], b = col[1], c = col[2], d = col[3];
        unsigned char all = a ^ b ^ c ^ d;
        col[0] = a ^ all ^ xtime(a ^ b);
        col[1] = b ^ all ^ xtime(b ^ c);
        col[2] = c ^ all ^ xtime(c ^ d);
        col[3] = d ^ all ^ xtime(d ^ a);
    }
}

static void inv_mix_columns(unsigned char state[16]) {
    for (int i = 0; i < 4; i++) {
        unsigned char *col = state + i * 4;
        unsigned char u = xtime(xtime(col[0] ^ col[2]));
        unsigned char v = xtime(xtime(col[1] ^ col[3]));
        col[0] ^= u;
        col[1] ^= v;
        col[2] ^= u;
        col[3] ^= v;
    }
    mix_columns(state);
}

/* AES-256 encrypt one block */
static void aes256_encrypt_block(const unsigned char in[16], unsigned char out[16],
                                  const unsigned char *roundkeys) {
    unsigned char state[16];
    memcpy(state, in, 16);

    add_round_key(state, roundkeys);

    for (int round = 1; round < 14; round++) {
        sub_bytes(state);
        shift_rows(state);
        mix_columns(state);
        add_round_key(state, roundkeys + round * 16);
    }

    sub_bytes(state);
    shift_rows(state);
    add_round_key(state, roundkeys + 14 * 16);

    memcpy(out, state, 16);
}

/* AES-256 decrypt one block */
static void aes256_decrypt_block(const unsigned char in[16], unsigned char out[16],
                                  const unsigned char *roundkeys) {
    unsigned char state[16];
    memcpy(state, in, 16);

    add_round_key(state, roundkeys + 14 * 16);

    for (int round = 13; round >= 1; round--) {
        inv_shift_rows(state);
        inv_sub_bytes(state);
        add_round_key(state, roundkeys + round * 16);
        inv_mix_columns(state);
    }

    inv_shift_rows(state);
    inv_sub_bytes(state);
    add_round_key(state, roundkeys);

    memcpy(out, state, 16);
}

int gv_secure_random_bytes(unsigned char *buf, size_t len) {
#if defined(_WIN32)
    NTSTATUS st = BCryptGenRandom(NULL, (PUCHAR)buf, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (BCRYPT_SUCCESS(st)) return 0;
#elif defined(__linux__)
    ssize_t r = getrandom(buf, len, 0);
    if (r >= 0 && (size_t)r == len) return 0;
#endif
#if !defined(_WIN32)
    FILE *fp = fopen("/dev/urandom", "rb");
    if (fp) {
        size_t n = fread(buf, 1, len, fp);
        fclose(fp);
        if (n == len) return 0;
    }
#endif
    fprintf(stderr, "GigaVector: FATAL: could not obtain cryptographic randomness\n");
    return -1;
}

static const GV_CryptoConfig DEFAULT_CONFIG = {
    .algorithm = GV_CRYPTO_AES_256_CBC,
    .kdf = GV_KDF_PBKDF2,
    .kdf_iterations = 100000
};

void crypto_config_init(GV_CryptoConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_CryptoAlgorithm crypto_preferred_aead(void) {
    /* AES-256-GCM is the preferred AEAD: it is authenticated in a single pass by
     * a dedicated cipher. It needs an OpenSSL provider, so when none is compiled
     * in we fall back to the (also authenticated) portable CBC encrypt-then-MAC.
     * Callers that persist ciphertext must record which one they used so a blob
     * stays decryptable regardless of the restoring build's provider. */
#ifdef GV_HAVE_OPENSSL
    return GV_CRYPTO_AES_256_GCM;
#else
    return GV_CRYPTO_AES_256_CBC;
#endif
}

GV_CryptoContext *crypto_create(const GV_CryptoConfig *config) {
    GV_CryptoContext *ctx = gv_calloc(1, sizeof(GV_CryptoContext));
    if (!ctx) return NULL;
    ctx->config = config ? *config : DEFAULT_CONFIG;
    return ctx;
}

void crypto_destroy(GV_CryptoContext *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    gv_free(ctx);
}

int crypto_derive_key(GV_CryptoContext *ctx, const char *password,
                          size_t password_len, const unsigned char *salt,
                          size_t salt_len, GV_CryptoKey *key) {
    if (!ctx || !password || !salt || !key) return -1;

    memset(key, 0, sizeof(*key));

    uint32_t iterations = ctx->config.kdf_iterations;
    if (iterations == 0) iterations = 100000;

    static const unsigned char counter[4] = {0, 0, 0, 1};
    unsigned char U[32], T[32];
    GV_HmacSha256Key hk;
    GV_Sha256Ctx work;
    auth_hmac_sha256_key(&hk, (const unsigned char *)password, password_len);

    auth_hmac_sha256_begin(&hk, &work);
    auth_sha256_update(&work, salt, salt_len);
    auth_sha256_update(&work, counter, 4);
    auth_hmac_sha256_end(&hk, &work, U);
    memcpy(T, U, 32);

    for (uint32_t i = 1; i < iterations; i++) {
        auth_hmac_sha256(&hk, U, 32, U);
        for (int j = 0; j < 32; j++) {
            T[j] ^= U[j];
        }
    }

    memcpy(key->key, T, 32);
    gv_secure_zero(&hk, sizeof(hk));
    gv_secure_zero(&work, sizeof(work));
    gv_secure_zero(U, sizeof(U));
    gv_secure_zero(T, sizeof(T));
    if (gv_secure_random_bytes(key->iv, 16) != 0) return -1;

    return 0;
}

int crypto_generate_key(GV_CryptoKey *key) {
    if (!key) return -1;
    if (gv_secure_random_bytes(key->key, 32) != 0) return -1;
    if (gv_secure_random_bytes(key->iv, 16) != 0) {
        crypto_wipe_key(key);
        return -1;
    }
    return 0;
}

int crypto_generate_iv(unsigned char *iv) {
    if (!iv) return -1;
    return gv_secure_random_bytes(iv, 16);
}

int crypto_generate_salt(unsigned char *salt, size_t salt_len) {
    if (!salt || salt_len == 0) return -1;
    return gv_secure_random_bytes(salt, salt_len);
}

void crypto_wipe_key(GV_CryptoKey *key) {
    if (!key) return;
    /*
     * Secure wipe.  Rely SOLELY on the volatile write: a plain memset() to a
     * buffer that is not read again afterwards is dead-store-eliminable and
     * may be optimized away by the compiler.  Writing through a volatile
     * pointer forces the store to actually happen.
     */
    gv_secure_zero(key, sizeof(*key));
}

#ifdef GV_HAVE_OPENSSL
/*
 * AES-256-GCM authenticated encryption using OpenSSL.
 *
 * Output layout (self-contained, since the public API has no separate nonce/tag
 * parameters): [12-byte nonce][ciphertext bytes ...][16-byte GCM tag].
 * A fresh random 96-bit nonce is generated per call (never key->iv), so the
 * (key, nonce) pair is never reused. Returns 0 on success, -1 on failure.
 */
static int gcm_encrypt_openssl(const GV_CryptoKey *key,
                               const unsigned char *plaintext, size_t plaintext_len,
                               unsigned char *ciphertext, size_t *ciphertext_len) {
    unsigned char nonce[GCM_NONCE_LEN];
    if (gv_secure_random_bytes(nonce, GCM_NONCE_LEN) != 0) return -1;

    EVP_CIPHER_CTX *c = EVP_CIPHER_CTX_new();
    if (!c) return -1;
    int rc = -1;
    int outl = 0;
    size_t total = 0;

    if (EVP_EncryptInit_ex(c, EVP_aes_256_gcm(), NULL, NULL, NULL) != 1) goto done;
    if (EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_IVLEN, GCM_NONCE_LEN, NULL) != 1) goto done;
    if (EVP_EncryptInit_ex(c, NULL, NULL, key->key, nonce) != 1) goto done;

    /* Prepend the nonce so the decryptor can recover it. */
    memcpy(ciphertext, nonce, GCM_NONCE_LEN);
    total = GCM_NONCE_LEN;

    if (plaintext_len > 0) {
        if (EVP_EncryptUpdate(c, ciphertext + total, &outl, plaintext,
                              (int)plaintext_len) != 1) goto done;
        total += (size_t)outl;
    }
    if (EVP_EncryptFinal_ex(c, ciphertext + total, &outl) != 1) goto done;
    total += (size_t)outl;

    if (EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_GET_TAG, GCM_TAG_LEN,
                            ciphertext + total) != 1) goto done;
    total += GCM_TAG_LEN;

    *ciphertext_len = total;
    rc = 0;
done:
    EVP_CIPHER_CTX_free(c);
    return rc;
}

static int gcm_decrypt_openssl(const GV_CryptoKey *key,
                               const unsigned char *ciphertext, size_t ciphertext_len,
                               unsigned char *plaintext, size_t *plaintext_len) {
    /* Layout: [12 nonce][ct][16 tag]. */
    if (ciphertext_len < GCM_NONCE_LEN + GCM_TAG_LEN) return -1;
    const unsigned char *nonce = ciphertext;
    const unsigned char *ct    = ciphertext + GCM_NONCE_LEN;
    size_t ct_len = ciphertext_len - GCM_NONCE_LEN - GCM_TAG_LEN;
    const unsigned char *tag = ct + ct_len;

    EVP_CIPHER_CTX *c = EVP_CIPHER_CTX_new();
    if (!c) return -1;
    int rc = -1;
    int outl = 0;
    size_t total = 0;

    if (EVP_DecryptInit_ex(c, EVP_aes_256_gcm(), NULL, NULL, NULL) != 1) goto done;
    if (EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_IVLEN, GCM_NONCE_LEN, NULL) != 1) goto done;
    if (EVP_DecryptInit_ex(c, NULL, NULL, key->key, nonce) != 1) goto done;

    if (ct_len > 0) {
        if (EVP_DecryptUpdate(c, plaintext, &outl, ct,
                              (int)ct_len) != 1) goto done;
        total += (size_t)outl;
    }
    /* Set expected tag, then finalize: fails if authentication is invalid. */
    if (EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_TAG, GCM_TAG_LEN,
                            (void *)tag) != 1) goto done;
    if (EVP_DecryptFinal_ex(c, plaintext + total, &outl) != 1) goto done;
    total += (size_t)outl;

    *plaintext_len = total;
    rc = 0;
done:
    EVP_CIPHER_CTX_free(c);
    return rc;
}
#endif /* GV_HAVE_OPENSSL */

int crypto_encrypt(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                       const unsigned char *plaintext, size_t plaintext_len,
                       unsigned char *ciphertext, size_t *ciphertext_len) {
    if (!ctx || !key || !plaintext || !ciphertext || !ciphertext_len) return -1;

    /*
     * Dispatch on the configured algorithm.  GCM is authenticated; CBC in this
     * portable build is unauthenticated (no MAC).  We must never silently do
     * unauthenticated CBC when the caller asked for authenticated GCM.
     */
    if (ctx->config.algorithm == GV_CRYPTO_AES_256_GCM) {
#ifdef GV_HAVE_OPENSSL
        return gcm_encrypt_openssl(key, plaintext, plaintext_len,
                                   ciphertext, ciphertext_len);
#else
        /* Authenticated GCM is unavailable without OpenSSL: fail closed
         * rather than fall back to unauthenticated CBC. */
        (void)plaintext_len;
        return -1;
#endif
    }
    if (ctx->config.algorithm != GV_CRYPTO_AES_256_CBC) {
        return -1;  /* unknown/unsupported algorithm */
    }

    /* Fresh random IV per message, prepended to the output; the old code used the
     * fixed key->iv, which leaks first-block equality across messages. */
    unsigned char iv[CBC_IV_LEN];
    if (gv_secure_random_bytes(iv, CBC_IV_LEN) != 0) return -1;

    unsigned char roundkeys[240];
    aes256_key_expansion(key->key, roundkeys);

    /* Calculate padded length (PKCS7) */
    size_t pad_len = 16 - (plaintext_len % 16);
    size_t total_len = plaintext_len + pad_len;
    *ciphertext_len = CBC_IV_LEN + total_len;   /* IV prefix + ciphertext */

    /* Prepend the IV; ciphertext blocks are written after it. */
    memcpy(ciphertext, iv, CBC_IV_LEN);
    unsigned char prev_block[16];
    memcpy(prev_block, iv, CBC_IV_LEN);

    size_t pos = 0;
    while (pos < total_len) {
        unsigned char block[16];
        size_t block_len = (pos < plaintext_len) ? (plaintext_len - pos) : 0;
        if (block_len > 16) block_len = 16;

        if (block_len > 0) memcpy(block, plaintext + pos, block_len);

        /* PKCS7 padding fills the remainder of the block (or an entire block) */
        for (size_t i = block_len; i < 16; i++) {
            block[i] = (unsigned char)pad_len;
        }

        /* XOR with previous ciphertext block */
        for (int i = 0; i < 16; i++) {
            block[i] ^= prev_block[i];
        }

        aes256_encrypt_block(block, ciphertext + CBC_IV_LEN + pos, roundkeys);
        memcpy(prev_block, ciphertext + CBC_IV_LEN + pos, 16);

        pos += 16;
    }

    /* Encrypt-then-MAC: append HMAC-SHA256(mac_key, IV||ciphertext). The MAC key
     * is derived from the encryption key so the two are independent. */
    unsigned char mac_key[32];
    crypto_hmac_sha256(key->key, 32, (const unsigned char *)"GV-CBC-EtM-v1", 13, mac_key);
    crypto_hmac_sha256(mac_key, 32, ciphertext, CBC_IV_LEN + total_len,
                       ciphertext + CBC_IV_LEN + total_len);
    *ciphertext_len = CBC_IV_LEN + total_len + CBC_MAC_LEN;
    return 0;
}

int crypto_decrypt(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                       const unsigned char *ciphertext, size_t ciphertext_len,
                       unsigned char *plaintext, size_t *plaintext_len) {
    if (!ctx || !key || !ciphertext || !plaintext || !plaintext_len) return -1;

    if (ctx->config.algorithm == GV_CRYPTO_AES_256_GCM) {
#ifdef GV_HAVE_OPENSSL
        /* Authenticated: fails if the tag does not verify. */
        return gcm_decrypt_openssl(key, ciphertext, ciphertext_len,
                                   plaintext, plaintext_len);
#else
        return -1;  /* GCM unsupported without OpenSSL: fail closed */
#endif
    }
    if (ctx->config.algorithm != GV_CRYPTO_AES_256_CBC) {
        return -1;  /* unknown/unsupported algorithm */
    }

    /* Layout: [16 IV][ciphertext][32 MAC]. */
    if (ciphertext_len < CBC_IV_LEN + CBC_MAC_LEN) return -1;

    /* Encrypt-then-MAC verify FIRST: recompute HMAC over IV||ciphertext and
     * constant-time compare the trailing tag. A mismatch rejects here, before
     * any block decryption or PKCS7 unpadding - so an attacker who tampers with
     * or probes the ciphertext learns nothing (no padding oracle). */
    size_t maced_len = ciphertext_len - CBC_MAC_LEN;
    unsigned char mac_key[32], expect_mac[32];
    crypto_hmac_sha256(key->key, 32, (const unsigned char *)"GV-CBC-EtM-v1", 13, mac_key);
    crypto_hmac_sha256(mac_key, 32, ciphertext, maced_len, expect_mac);
    if (crypto_constant_time_compare(expect_mac, ciphertext + maced_len, CBC_MAC_LEN) != 0) {
        return -1;
    }

    const unsigned char *iv = ciphertext;
    const unsigned char *ct = ciphertext + CBC_IV_LEN;
    size_t ct_len = maced_len - CBC_IV_LEN;
    if (ct_len == 0 || ct_len % 16 != 0) return -1;

    unsigned char roundkeys[240];
    aes256_key_expansion(key->key, roundkeys);

    /* CBC mode decryption, seeded with the prepended IV. */
    unsigned char prev_block[16];
    memcpy(prev_block, iv, CBC_IV_LEN);

    for (size_t pos = 0; pos < ct_len; pos += 16) {
        unsigned char block[16];
        aes256_decrypt_block(ct + pos, block, roundkeys);

        /* XOR with previous ciphertext block */
        for (int i = 0; i < 16; i++) {
            block[i] ^= prev_block[i];
        }

        memcpy(plaintext + pos, block, 16);
        memcpy(prev_block, ct + pos, 16);
    }

    /* Remove and validate PKCS7 padding in CONSTANT TIME: the old early-exit
     * loop leaked, via timing, how many trailing bytes matched - a classic
     * CBC padding-oracle lever. Check all 16 trailing bytes unconditionally and
     * fold the result into one flag. (This closes the timing channel; CBC here
     * is still unauthenticated, so the GCM/AEAD path remains the recommended
     * one for attacker-reachable ciphertext.) */
    unsigned char pad = plaintext[ct_len - 1];
    unsigned int bad = (pad == 0) | (pad > 16);
    unsigned int eff = (pad >= 1 && pad <= 16) ? pad : 1;
    for (unsigned int i = 0; i < 16; i++) {
        unsigned int in_pad = (i < eff) ? 1u : 0u;
        unsigned int mism = (plaintext[ct_len - 1 - i] != pad) ? 1u : 0u;
        bad |= (in_pad & mism);
    }
    if (bad) {
        return -1;
    }
    *plaintext_len = ct_len - pad;

    return 0;
}

/* Legacy unauthenticated AES-256-CBC decrypt ([16 IV][ciphertext], NO MAC) for
 * restoring backups written before the encrypt-then-MAC upgrade. Kept separate
 * from crypto_decrypt (which now mandates a MAC) and used ONLY on trusted local
 * backup files during restore - never on attacker-supplied ciphertext, so the
 * padding-oracle concern that motivated EtM does not apply here. The PKCS7
 * check is still constant-time. */
int crypto_decrypt_cbc_legacy(const GV_CryptoKey *key,
                              const unsigned char *ciphertext, size_t ciphertext_len,
                              unsigned char *plaintext, size_t *plaintext_len) {
    if (!key || !ciphertext || !plaintext || !plaintext_len) return -1;
    if (ciphertext_len < CBC_IV_LEN) return -1;
    const unsigned char *iv = ciphertext;
    const unsigned char *ct = ciphertext + CBC_IV_LEN;
    size_t ct_len = ciphertext_len - CBC_IV_LEN;
    if (ct_len == 0 || ct_len % 16 != 0) return -1;

    unsigned char roundkeys[240];
    aes256_key_expansion(key->key, roundkeys);
    unsigned char prev_block[16];
    memcpy(prev_block, iv, CBC_IV_LEN);
    for (size_t pos = 0; pos < ct_len; pos += 16) {
        unsigned char block[16];
        aes256_decrypt_block(ct + pos, block, roundkeys);
        for (int i = 0; i < 16; i++) block[i] ^= prev_block[i];
        memcpy(plaintext + pos, block, 16);
        memcpy(prev_block, ct + pos, 16);
    }
    unsigned char pad = plaintext[ct_len - 1];
    unsigned int bad = (pad == 0) | (pad > 16);
    unsigned int eff = (pad >= 1 && pad <= 16) ? pad : 1;
    for (unsigned int i = 0; i < 16; i++) {
        unsigned int in_pad = (i < eff) ? 1u : 0u;
        unsigned int mism = (plaintext[ct_len - 1 - i] != pad) ? 1u : 0u;
        bad |= (in_pad & mism);
    }
    if (bad) return -1;
    *plaintext_len = ct_len - pad;
    return 0;
}

#define FILE_BUFFER_SIZE (64 * 1024)
#define FILE_MAGIC "GVEF"
#define FILE_VERSION 2
#define FILE_ID_LEN 16
#define FILE_CHUNK_HDR (FILE_ID_LEN + 8 + 1)

/** @brief Write a 32-bit little-endian length prefix; 0 on success. */
static int file_write_len(FILE *fp, size_t len) {
    unsigned char b[4] = { (unsigned char)len, (unsigned char)(len >> 8),
                           (unsigned char)(len >> 16), (unsigned char)(len >> 24) };
    return fwrite(b, 1, 4, fp) == 4 ? 0 : -1;
}

/** @brief Read a 32-bit little-endian length prefix: 1 read, 0 clean EOF, -1 error. */
static int file_read_len(FILE *fp, uint32_t *len) {
    unsigned char b[4];
    size_t got = fread(b, 1, 4, fp);
    if (got == 0 && feof(fp)) return 0;
    if (got != 4) return -1;
    *len = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}

int crypto_encrypt_file(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                            const char *input_path, const char *output_path) {
    if (!ctx || !key || !input_path || !output_path) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) return -1;
    GV_AtomicFile af;
    FILE *fout = gv_atomic_open(&af, output_path);
    if (!fout) {
        fclose(fin);
        return -1;
    }

    unsigned char *cur = gv_alloc(FILE_CHUNK_HDR + FILE_BUFFER_SIZE);
    unsigned char *next = gv_alloc(FILE_BUFFER_SIZE);
    unsigned char *cipher = gv_alloc(FILE_CHUNK_HDR + FILE_BUFFER_SIZE + CRYPTO_MAX_OVERHEAD);
    unsigned char file_id[FILE_ID_LEN];
    int ok = cur && next && cipher && gv_secure_random_bytes(file_id, FILE_ID_LEN) == 0;
    if (ok) {
        unsigned char hdr[4 + 1 + FILE_ID_LEN];
        memcpy(hdr, FILE_MAGIC, 4);
        hdr[4] = FILE_VERSION;
        memcpy(hdr + 5, file_id, FILE_ID_LEN);
        ok = fwrite(hdr, 1, sizeof(hdr), fout) == sizeof(hdr);
    }

    /* Each chunk's plaintext carries [file id][chunk index LE64][final flag], so the
     * AEAD tag binds it to its file and position and the last chunk is marked. */
    size_t cur_len = ok ? fread(cur + FILE_CHUNK_HDR, 1, FILE_BUFFER_SIZE, fin) : 0;
    uint64_t index = 0;
    while (ok) {
        size_t next_len = cur_len == FILE_BUFFER_SIZE ? fread(next, 1, FILE_BUFFER_SIZE, fin) : 0;
        if (ferror(fin)) { ok = 0; break; }
        int final = next_len == 0;
        memcpy(cur, file_id, FILE_ID_LEN);
        for (int i = 0; i < 8; i++) cur[FILE_ID_LEN + i] = (unsigned char)(index >> (8 * i));
        cur[FILE_ID_LEN + 8] = (unsigned char)final;
        size_t cipher_len = 0;
        if (crypto_encrypt(ctx, key, cur, FILE_CHUNK_HDR + cur_len, cipher, &cipher_len) != 0 ||
            file_write_len(fout, cipher_len) != 0 ||
            fwrite(cipher, 1, cipher_len, fout) != cipher_len) {
            ok = 0;
            break;
        }
        if (final) break;
        memcpy(cur + FILE_CHUNK_HDR, next, next_len);
        cur_len = next_len;
        index++;
    }
    if (ferror(fin) || ferror(fout)) ok = 0;

    if (cur) gv_secure_zero(cur, FILE_CHUNK_HDR + FILE_BUFFER_SIZE);
    if (next) gv_secure_zero(next, FILE_BUFFER_SIZE);
    gv_free(cur);
    gv_free(next);
    gv_free(cipher);
    fclose(fin);
    return gv_atomic_commit(&af, ok);
}

int crypto_decrypt_file(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                            const char *input_path, const char *output_path) {
    if (!ctx || !key || !input_path || !output_path) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) return -1;
    GV_AtomicFile af;
    FILE *fout = gv_atomic_open(&af, output_path);
    if (!fout) {
        fclose(fin);
        return -1;
    }

    size_t cap = FILE_CHUNK_HDR + FILE_BUFFER_SIZE + CRYPTO_MAX_OVERHEAD;
    unsigned char *cbuf = gv_alloc(cap);
    unsigned char *plain = gv_alloc(cap);
    unsigned char hdr[4 + 1 + FILE_ID_LEN];
    int ok = cbuf && plain && fread(hdr, 1, sizeof(hdr), fin) == sizeof(hdr) &&
             memcmp(hdr, FILE_MAGIC, 4) == 0 && hdr[4] == FILE_VERSION;

    uint64_t expect = 0;
    int saw_final = 0;
    while (ok) {
        uint32_t clen = 0;
        int r = file_read_len(fin, &clen);
        if (r == 0) break;
        size_t plain_len = 0;
        if (r < 0 || saw_final || clen == 0 || clen > cap ||
            fread(cbuf, 1, clen, fin) != clen ||
            crypto_decrypt(ctx, key, cbuf, clen, plain, &plain_len) != 0 ||
            plain_len < FILE_CHUNK_HDR ||
            crypto_constant_time_compare(plain, hdr + 5, FILE_ID_LEN) != 0) {
            ok = 0;
            break;
        }
        uint64_t index = 0;
        for (int i = 0; i < 8; i++) index |= (uint64_t)plain[FILE_ID_LEN + i] << (8 * i);
        unsigned char final = plain[FILE_ID_LEN + 8];
        if (index != expect || final > 1) { ok = 0; break; }
        size_t data_len = plain_len - FILE_CHUNK_HDR;
        if (fwrite(plain + FILE_CHUNK_HDR, 1, data_len, fout) != data_len) { ok = 0; break; }
        saw_final = final;
        expect++;
    }
    if (!saw_final || ferror(fin) || ferror(fout)) ok = 0;

    if (plain) gv_secure_zero(plain, cap);
    gv_free(cbuf);
    gv_free(plain);
    fclose(fin);
    return gv_atomic_commit(&af, ok);
}

int crypto_decrypt_file_legacy(GV_CryptoContext *ctx, const GV_CryptoKey *key,
                               const char *input_path, const char *output_path) {
    if (!ctx || !key || !input_path || !output_path) return -1;

    FILE *fin = fopen(input_path, "rb");
    if (!fin) return -1;
    GV_AtomicFile af;
    FILE *fout = gv_atomic_open(&af, output_path);
    if (!fout) {
        fclose(fin);
        return -1;
    }

    size_t cap = FILE_BUFFER_SIZE + CRYPTO_MAX_OVERHEAD;
    unsigned char *cbuf = gv_alloc(cap);
    unsigned char *plain = gv_alloc(cap);
    int ok = cbuf && plain;
    while (ok) {
        uint32_t clen = 0;
        int r = file_read_len(fin, &clen);
        if (r == 0) break;
        size_t plain_len = 0;
        if (r < 0 || clen == 0 || clen > cap || fread(cbuf, 1, clen, fin) != clen ||
            crypto_decrypt(ctx, key, cbuf, clen, plain, &plain_len) != 0 ||
            fwrite(plain, 1, plain_len, fout) != plain_len) {
            ok = 0;
        }
    }
    if (ferror(fin) || ferror(fout)) ok = 0;

    if (plain) gv_secure_zero(plain, cap);
    gv_free(cbuf);
    gv_free(plain);
    fclose(fin);
    return gv_atomic_commit(&af, ok);
}

int crypto_hmac_sha256(const unsigned char *key, size_t key_len,
                           const unsigned char *data, size_t data_len,
                           unsigned char *hmac) {
    if (!key || !data || !hmac) return -1;

    GV_HmacSha256Key hk;
    auth_hmac_sha256_key(&hk, key, key_len);
    auth_hmac_sha256(&hk, data, data_len, hmac);
    gv_secure_zero(&hk, sizeof(hk));
    return 0;
}

/*
 * Constant-time byte comparison.
 *
 * Compares exactly `len` bytes of `a` and `b` in time independent of WHERE
 * they first differ (no early exit), to avoid leaking secret contents via a
 * timing side channel - important when comparing MACs/tags/tokens.
 *
 * Return semantics (unchanged): 0 iff the two buffers are equal over `len`
 * bytes; non-zero otherwise.  Note this is the OPPOSITE polarity of memcmp's
 * "0 == equal but non-zero conveys ordering"; here non-zero only means
 * "differ".  Callers must treat only 0 as a match.  Note also that `len`
 * itself is not secret: this does not hide the length being compared.
 */
int crypto_constant_time_compare(const unsigned char *a,
                                     const unsigned char *b, size_t len) {
    unsigned char result = 0;
    for (size_t i = 0; i < len; i++) {
        result |= a[i] ^ b[i];
    }
    return result;
}

const char *crypto_algorithm_string(GV_CryptoAlgorithm algorithm) {
    switch (algorithm) {
        case GV_CRYPTO_NONE: return "none";
        case GV_CRYPTO_AES_256_CBC: return "AES-256-CBC";
        case GV_CRYPTO_AES_256_GCM: return "AES-256-GCM";
        default: return "unknown";
    }
}

static int b64url_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '-') return 62;
    if (c == '_') return 63;
    return -1;
}

int crypto_base64url_decode(const char *in, size_t in_len,
                            unsigned char *out, size_t *out_len) {
    if (!in || !out || !out_len) return -1;
    while (in_len > 0 && in[in_len - 1] == '=') in_len--;

    size_t max_out = (in_len * 3) / 4 + 1;
    if (*out_len < max_out) { *out_len = max_out; return -1; }

    size_t i = 0, j = 0;
    while (i < in_len) {
        int s[4] = {0, 0, 0, 0};
        size_t n = 0;
        for (n = 0; n < 4 && i < in_len; n++, i++) {
            s[n] = b64url_val((unsigned char)in[i]);
            if (s[n] < 0) return -1;
        }
        uint32_t triple = ((uint32_t)s[0] << 18) | ((uint32_t)s[1] << 12) |
                          ((uint32_t)s[2] << 6) | (uint32_t)s[3];
        if (n >= 2) out[j++] = (unsigned char)((triple >> 16) & 0xFF);
        if (n >= 3) out[j++] = (unsigned char)((triple >> 8) & 0xFF);
        if (n >= 4) out[j++] = (unsigned char)(triple & 0xFF);
    }
    *out_len = j;
    return 0;
}
