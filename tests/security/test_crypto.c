#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdint.h>
#include "security/crypto.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static void cleanup_temp_files(void) {
    char p[512];
    if (gv_test_make_temp_path(p, sizeof(p), "gv_test_crypto_plain", ".bin") == 0) {
        unlink(p);
    }
    if (gv_test_make_temp_path(p, sizeof(p), "gv_test_crypto_enc", ".bin") == 0) {
        unlink(p);
    }
    if (gv_test_make_temp_path(p, sizeof(p), "gv_test_crypto_dec", ".bin") == 0) {
        unlink(p);
    }
}

static int test_config_init(void) {
    GV_CryptoConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    crypto_config_init(&cfg);
    ASSERT(cfg.algorithm == GV_CRYPTO_AES_256_CBC, "default algorithm should be AES-256-CBC");
    ASSERT(cfg.kdf == GV_KDF_PBKDF2, "default KDF should be PBKDF2");
    ASSERT(cfg.kdf_iterations == 100000, "default iterations should be 100000");
    return 0;
}

static int test_create_destroy(void) {
    GV_CryptoContext *ctx = crypto_create(NULL);
    ASSERT(ctx != NULL, "crypto context creation with defaults");
    crypto_destroy(ctx);
    crypto_destroy(NULL);
    return 0;
}

static int test_generate_key(void) {
    GV_CryptoKey key;
    memset(&key, 0, sizeof(key));

    int rc = crypto_generate_key(&key);
    ASSERT(rc == 0, "generate random key");

    int all_zero = 1;
    for (int i = 0; i < 32; i++) {
        if (key.key[i] != 0) { all_zero = 0; break; }
    }
    ASSERT(!all_zero, "generated key should not be all zeros");

    crypto_wipe_key(&key);

    all_zero = 1;
    for (int i = 0; i < 32; i++) {
        if (key.key[i] != 0) { all_zero = 0; break; }
    }
    ASSERT(all_zero, "wiped key should be all zeros");

    return 0;
}

static int test_derive_key(void) {
    GV_CryptoContext *ctx = crypto_create(NULL);
    ASSERT(ctx != NULL, "context creation");

    unsigned char salt[16];
    int rc = crypto_generate_salt(salt, sizeof(salt));
    ASSERT(rc == 0, "generate salt");

    GV_CryptoKey key;
    rc = crypto_derive_key(ctx, "mypassword", 10, salt, sizeof(salt), &key);
    ASSERT(rc == 0, "derive key from password");

    GV_CryptoKey key2;
    rc = crypto_derive_key(ctx, "mypassword", 10, salt, sizeof(salt), &key2);
    ASSERT(rc == 0, "derive key again");
    ASSERT(memcmp(key.key, key2.key, 32) == 0, "same password+salt should produce same key");

    crypto_wipe_key(&key);
    crypto_wipe_key(&key2);
    crypto_destroy(ctx);
    return 0;
}

static int test_encrypt_decrypt(void) {
    GV_CryptoContext *ctx = crypto_create(NULL);
    ASSERT(ctx != NULL, "context creation");

    GV_CryptoKey key;
    crypto_generate_key(&key);
    crypto_generate_iv(key.iv);

    const unsigned char plaintext[] = "Hello, GigaVector encryption!";
    size_t pt_len = sizeof(plaintext) - 1;

    unsigned char ciphertext[256];
    size_t ct_len = 0;
    int rc = crypto_encrypt(ctx, &key, plaintext, pt_len, ciphertext, &ct_len);
    ASSERT(rc == 0, "encrypt data");
    ASSERT(ct_len > 0, "ciphertext length should be > 0");
    ASSERT(memcmp(ciphertext, plaintext, pt_len) != 0, "ciphertext should differ from plaintext");

    unsigned char decrypted[256];
    size_t dec_len = 0;
    rc = crypto_decrypt(ctx, &key, ciphertext, ct_len, decrypted, &dec_len);
    ASSERT(rc == 0, "decrypt data");
    ASSERT(dec_len == pt_len, "decrypted length should match original");
    ASSERT(memcmp(decrypted, plaintext, pt_len) == 0, "decrypted data should match original");

    crypto_wipe_key(&key);
    crypto_destroy(ctx);
    return 0;
}

static int test_constant_time_compare(void) {
    unsigned char a[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    unsigned char b[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    unsigned char c[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};

    int eq = crypto_constant_time_compare(a, b, 16);
    ASSERT(eq == 0, "identical arrays should compare equal (return 0)");

    int neq = crypto_constant_time_compare(a, c, 16);
    ASSERT(neq != 0, "different arrays should compare non-equal (return non-zero)");

    return 0;
}

static int test_hmac_sha256(void) {
    const unsigned char key[] = "secret-key";
    const unsigned char data[] = "message to authenticate";
    unsigned char hmac1[32], hmac2[32];

    int rc = crypto_hmac_sha256(key, sizeof(key) - 1, data, sizeof(data) - 1, hmac1);
    ASSERT(rc == 0, "compute HMAC-SHA256");

    rc = crypto_hmac_sha256(key, sizeof(key) - 1, data, sizeof(data) - 1, hmac2);
    ASSERT(rc == 0, "compute HMAC-SHA256 again");
    ASSERT(memcmp(hmac1, hmac2, 32) == 0, "same key+data should produce same HMAC");

    const unsigned char data2[] = "different message";
    unsigned char hmac3[32];
    rc = crypto_hmac_sha256(key, sizeof(key) - 1, data2, sizeof(data2) - 1, hmac3);
    ASSERT(rc == 0, "compute HMAC-SHA256 with different data");
    ASSERT(memcmp(hmac1, hmac3, 32) != 0, "different data should produce different HMAC");

    return 0;
}

static int test_algorithm_string(void) {
    const char *s;

    s = crypto_algorithm_string(GV_CRYPTO_NONE);
    ASSERT(s != NULL, "algorithm string for NONE should not be NULL");

    s = crypto_algorithm_string(GV_CRYPTO_AES_256_CBC);
    ASSERT(s != NULL, "algorithm string for AES-256-CBC should not be NULL");

    s = crypto_algorithm_string(GV_CRYPTO_AES_256_GCM);
    ASSERT(s != NULL, "algorithm string for AES-256-GCM should not be NULL");

    return 0;
}

/** @brief Read a whole file into a malloc'd buffer. */
static unsigned char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(n > 0 ? (size_t)n : 1);
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); buf = NULL; }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

/** @brief Write @p len bytes to @p path. */
static int spew(const char *path, const unsigned char *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(buf, 1, len, f) == len;
    return (fclose(f) == 0 && ok) ? 0 : -1;
}

/** @brief Offsets of the length-framed chunks after the 21-byte v2 header. */
static size_t frame_offsets(const unsigned char *buf, size_t len, size_t *offs, size_t max) {
    size_t n = 0, pos = 21;
    while (pos + 4 <= len && n < max) {
        uint32_t clen = (uint32_t)buf[pos] | ((uint32_t)buf[pos + 1] << 8) |
                        ((uint32_t)buf[pos + 2] << 16) | ((uint32_t)buf[pos + 3] << 24);
        offs[n++] = pos;
        pos += 4 + clen;
    }
    offs[n] = pos;
    return n;
}

static int test_file_encrypt_bound_chunks(void) {
    char plain[512], enc[512], dec[512];
    gv_test_make_temp_path(plain, sizeof(plain), "gv_test_crypto_plain", ".bin");
    gv_test_make_temp_path(enc, sizeof(enc), "gv_test_crypto_enc", ".bin");
    gv_test_make_temp_path(dec, sizeof(dec), "gv_test_crypto_dec", ".bin");

    GV_CryptoContext *ctx = crypto_create(NULL);
    GV_CryptoKey key;
    ASSERT(ctx && crypto_generate_key(&key) == 0, "ctx + key");

    size_t plen = 3 * 64 * 1024 + 123;
    unsigned char *data = malloc(plen);
    ASSERT(data != NULL, "alloc");
    for (size_t i = 0; i < plen; i++) data[i] = (unsigned char)(i * 31 + 7);
    ASSERT(spew(plain, data, plen) == 0, "write plaintext");

    ASSERT(crypto_encrypt_file(ctx, &key, plain, enc) == 0, "encrypt file");
    ASSERT(crypto_decrypt_file(ctx, &key, enc, dec) == 0, "decrypt file");
    size_t dlen = 0;
    unsigned char *out = slurp(dec, &dlen);
    ASSERT(out && dlen == plen && memcmp(out, data, plen) == 0, "roundtrip matches");
    free(out);

    size_t elen = 0;
    unsigned char *e = slurp(enc, &elen);
    ASSERT(e != NULL, "read ciphertext");
    size_t offs[16];
    size_t frames = frame_offsets(e, elen, offs, 15);
    ASSERT(frames == 4 && offs[frames] == elen, "four chunks");

    ASSERT(spew(enc, e, offs[3]) == 0, "truncate final chunk");
    ASSERT(crypto_decrypt_file(ctx, &key, enc, dec) != 0, "truncation detected");

    size_t l0 = offs[1] - offs[0], l1 = offs[2] - offs[1];
    unsigned char *swapped = malloc(elen);
    ASSERT(swapped != NULL, "alloc");
    memcpy(swapped, e, offs[0]);
    memcpy(swapped + offs[0], e + offs[1], l1);
    memcpy(swapped + offs[0] + l1, e + offs[0], l0);
    memcpy(swapped + offs[2], e + offs[2], elen - offs[2]);
    ASSERT(spew(enc, swapped, elen) == 0, "write reordered");
    ASSERT(crypto_decrypt_file(ctx, &key, enc, dec) != 0, "reorder detected");
    free(swapped);

    ASSERT(spew(plain, data, 0) == 0, "empty plaintext");
    ASSERT(crypto_encrypt_file(ctx, &key, plain, enc) == 0, "encrypt empty");
    ASSERT(crypto_decrypt_file(ctx, &key, enc, dec) == 0, "decrypt empty");
    out = slurp(dec, &dlen);
    ASSERT(out && dlen == 0, "empty roundtrip");
    free(out);

    free(e);
    free(data);
    crypto_wipe_key(&key);
    crypto_destroy(ctx);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing config init...",             test_config_init},
        {"Testing create/destroy...",          test_create_destroy},
        {"Testing generate key...",            test_generate_key},
        {"Testing derive key...",              test_derive_key},
        {"Testing encrypt/decrypt...",         test_encrypt_decrypt},
        {"Testing constant time compare...",   test_constant_time_compare},
        {"Testing HMAC-SHA256...",             test_hmac_sha256},
        {"Testing algorithm string...",        test_algorithm_string},
        {"Testing file chunks bound to position...", test_file_encrypt_bound_chunks},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    cleanup_temp_files();
    return passed == n ? 0 : 1;
}
