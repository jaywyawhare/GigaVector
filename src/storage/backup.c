/**
 * @file backup.c
 * @brief Backup and restore implementation.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "storage/backup.h"
#include "core/memory.h"
#include "core/atomic_file.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/soa_storage.h"
#include "storage/compression.h"
#include "storage/object_store.h"
#include "core/utils.h"
#include "security/auth.h"
#include "security/crypto.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <time.h>
#include "core/compat.h"
#include <sys/stat.h>
#include <stdint.h>
#include <limits.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef GV_HAVE_ZLIB
#include <zlib.h>
#endif

#define BACKUP_MAGIC "GVBAK"
#define BACKUP_MAGIC_LEN 5
#define BACKUP_CHECKSUM_LEN 64
#define BACKUP_HEADER_FIXED_SIZE (BACKUP_MAGIC_LEN + sizeof(uint32_t) * 4 + sizeof(uint64_t) * 4)
#define BACKUP_HEADER_SIZE (BACKUP_HEADER_FIXED_SIZE + BACKUP_CHECKSUM_LEN)
#define BACKUP_SIZES_OFFSET (BACKUP_HEADER_FIXED_SIZE - 2 * sizeof(uint64_t))
#define BACKUP_INCR_EXT_SIZE (3 * sizeof(uint64_t) + BACKUP_CHECKSUM_LEN)

#define BACKUP_FLAG_COMPRESSED 0x01
#define BACKUP_FLAG_ENCRYPTED  0x02
#define BACKUP_FLAG_INCREMENTAL 0x04

/* Encryption is an outer wrapper around the whole (possibly compressed) plaintext backup:
 *   V4 (current): [GVBKENC4][16-byte salt][1-byte algo][ per chunk: 4-byte LE len | cipher ]
 *   V3 (legacy):  [GVBKENC3][16-byte salt][ chunks ]  (CBC EtM)
 *   V2 (legacy):  [GVBKENC2][16-byte salt][ chunks ]  (CBC, no MAC)
 *   V1 (legacy):  [GVBKENC1][ chunks ]                (zero salt, CBC, no MAC)
 * Compression is a second wrapper applied before encryption:
 *   [GVBKCMP1][1-byte algo][ per chunk: u32 raw_len | u32 comp_len | comp bytes ] */
#define BACKUP_ENC_MAGIC     "GVBKENC1"
#define BACKUP_ENC_MAGIC_V2  "GVBKENC2"
#define BACKUP_ENC_MAGIC_V3  "GVBKENC3"
#define BACKUP_ENC_MAGIC_V4  "GVBKENC4"
#define BACKUP_ENC_MAGIC_V5  "GVBKENC5"
#define BACKUP_ENC_HDR       9  /**< V5 chunk plaintext prefix: u64 LE index, u8 final */
#define BACKUP_ENC_MAGIC_LEN 8
#define BACKUP_ENC_SALT_LEN  16
#define BACKUP_ENC_CHUNK     (64 * 1024)

#define BACKUP_CMP_MAGIC     "GVBKCMP1"
#define BACKUP_CMP_MAGIC_LEN 8
#define BACKUP_CMP_CHUNK     (1024 * 1024)
#define BACKUP_CMP_LZ        1
#define BACKUP_CMP_ZLIB      2

static const GV_BackupOptions DEFAULT_BACKUP_OPTIONS = {
    .compression = GV_BACKUP_COMPRESS_NONE,
    .include_wal = 1,
    .include_metadata = 1,
    .verify_after = 1,
    .encryption_key = NULL
};

static const GV_RestoreOptions DEFAULT_RESTORE_OPTIONS = {
    .overwrite = 0,
    .verify_checksum = 1,
    .decryption_key = NULL
};

void backup_options_init(GV_BackupOptions *options) {
    if (!options) return;
    *options = DEFAULT_BACKUP_OPTIONS;
}

void restore_options_init(GV_RestoreOptions *options) {
    if (!options) return;
    *options = DEFAULT_RESTORE_OPTIONS;
}

/** @brief Allocate a result with @p success and an optional error message. */
static GV_BackupResult *create_result(int success, const char *error) {
    GV_BackupResult *result = gv_calloc(1, sizeof(GV_BackupResult));
    if (!result) return NULL;
    result->success = success;
    result->metadata_complete = 1;
    if (error) {
        result->error_message = gv_strdup(error);
    }
    return result;
}

/** @brief Monotonic clock in seconds. */
static double get_time_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

typedef struct {
    unsigned char *data;
    size_t len;
    size_t cap;
    int err;
} BakBuf;

/** @brief Grow @p b so @p extra more bytes fit; sets b->err on failure. */
static int bb_reserve(BakBuf *b, size_t extra) {
    if (b->err) return -1;
    if (extra > SIZE_MAX - b->len) { b->err = 1; return -1; }
    size_t need = b->len + extra;
    if (need <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 4096;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) { cap = need; break; }
        cap *= 2;
    }
    unsigned char *p = gv_realloc(b->data, cap);
    if (!p) { b->err = 1; return -1; }
    b->data = p;
    b->cap = cap;
    return 0;
}

/** @brief Append @p n bytes to @p b. */
static void bb_put(BakBuf *b, const void *d, size_t n) {
    if (n == 0 || bb_reserve(b, n) != 0) return;
    memcpy(b->data + b->len, d, n);
    b->len += n;
}

/** @brief Append @p n zero bytes to @p b. */
static void bb_zero(BakBuf *b, size_t n) {
    if (n == 0 || bb_reserve(b, n) != 0) return;
    memset(b->data + b->len, 0, n);
    b->len += n;
}

/** @brief Append a little-endian u32. */
static void bb_u32(BakBuf *b, uint32_t v) {
    unsigned char x[4] = { (unsigned char)v, (unsigned char)(v >> 8),
                           (unsigned char)(v >> 16), (unsigned char)(v >> 24) };
    bb_put(b, x, 4);
}

/** @brief Append a little-endian u64. */
static void bb_u64(BakBuf *b, uint64_t v) {
    unsigned char x[8];
    for (int i = 0; i < 8; i++) x[i] = (unsigned char)(v >> (8 * i));
    bb_put(b, x, 8);
}

/** @brief Append @p n floats in little-endian order. */
static void bb_floats(BakBuf *b, const float *f, size_t n) {
#if GV_LITTLE_ENDIAN
    bb_put(b, f, n * sizeof(float));
#else
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &f[i], sizeof(u));
        bb_u32(b, u);
    }
#endif
}

/** @brief Append a metadata record (u32 count, then length-prefixed key/value pairs). */
static void bb_metadata(BakBuf *b, const GV_Metadata *meta) {
    uint32_t count = 0;
    for (const GV_Metadata *c = meta; c; c = c->next) count++;
    bb_u32(b, count);
    for (const GV_Metadata *c = meta; c; c = c->next) {
        uint32_t kl = c->key ? (uint32_t)strlen(c->key) : 0;
        uint32_t vl = c->value ? (uint32_t)strlen(c->value) : 0;
        bb_u32(b, kl);
        bb_put(b, c->key, kl);
        bb_u32(b, vl);
        bb_put(b, c->value, vl);
    }
}

/** @brief Release the storage of @p b. */
static void bb_free(BakBuf *b) {
    gv_free(b->data);
    memset(b, 0, sizeof(*b));
}

/** @brief Overwrite a little-endian u64 at @p off. */
static void bb_patch_u64(BakBuf *b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; i++) b->data[off + (size_t)i] = (unsigned char)(v >> (8 * i));
}

typedef struct {
    const unsigned char *p;
    size_t len;
    size_t pos;
} BakRd;

/** @brief Consume @p n bytes, returning a pointer to them. */
static int rd_take(BakRd *r, size_t n, const unsigned char **out) {
    if (n > r->len - r->pos) return -1;
    if (out) *out = r->p + r->pos;
    r->pos += n;
    return 0;
}

/** @brief Read a little-endian u32. */
static int rd_u32(BakRd *r, uint32_t *v) {
    const unsigned char *b;
    if (rd_take(r, 4, &b) != 0) return -1;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}

/** @brief Read a little-endian u64. */
static int rd_u64(BakRd *r, uint64_t *v) {
    const unsigned char *b;
    if (rd_take(r, 8, &b) != 0) return -1;
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)b[i] << (8 * i);
    *v = x;
    return 0;
}

/** @brief Decode a little-endian u64 from raw bytes. */
static uint64_t bak_get_u64(const unsigned char *b) {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)b[i] << (8 * i);
    return x;
}

/** @brief Decode @p n little-endian floats from @p src. */
static void bak_get_floats(float *dst, const unsigned char *src, size_t n) {
#if GV_LITTLE_ENDIAN
    memcpy(dst, src, n * sizeof(float));
#else
    for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)src[4 * i] | ((uint32_t)src[4 * i + 1] << 8) |
                     ((uint32_t)src[4 * i + 2] << 16) | ((uint32_t)src[4 * i + 3] << 24);
        memcpy(&dst[i], &u, sizeof(u));
    }
#endif
}

/** @brief Skip one metadata record, returning its bytes; -1 when truncated or garbled. */
static int rd_metadata(BakRd *r, const unsigned char **start, size_t *len) {
    size_t begin = r->pos;
    uint32_t count;
    if (rd_u32(r, &count) != 0) return -1;
    for (uint64_t i = 0; i < (uint64_t)count * 2u; i++) {
        uint32_t sl;
        if (rd_u32(r, &sl) != 0 || rd_take(r, sl, NULL) != 0) return -1;
    }
    *start = r->p + begin;
    *len = r->pos - begin;
    return 0;
}

/** @brief Parse a metadata record into key/value arrays and apply it to row @p idx. */
static int bak_apply_metadata_record(GV_Database *db, size_t idx, const unsigned char *rec, size_t len) {
    BakRd r = { rec, len, 0 };
    uint32_t count;
    if (rd_u32(&r, &count) != 0) return -1;
    if (count == 0) return 0;
    char **keys = gv_calloc(count, sizeof(char *));
    char **vals = gv_calloc(count, sizeof(char *));
    int rc = (keys && vals) ? 0 : -1;
    for (uint32_t i = 0; rc == 0 && i < count; i++) {
        uint32_t kl, vl;
        const unsigned char *kp, *vp;
        if (rd_u32(&r, &kl) != 0 || rd_take(&r, kl, &kp) != 0 ||
            rd_u32(&r, &vl) != 0 || rd_take(&r, vl, &vp) != 0) {
            rc = -1;
            break;
        }
        keys[i] = gv_alloc((size_t)kl + 1);
        vals[i] = gv_alloc((size_t)vl + 1);
        if (!keys[i] || !vals[i]) { rc = -1; break; }
        memcpy(keys[i], kp, kl);
        keys[i][kl] = '\0';
        memcpy(vals[i], vp, vl);
        vals[i][vl] = '\0';
    }
    if (rc == 0 && db_update_vector_metadata(db, idx, (const char *const *)keys,
                                             (const char *const *)vals, count) != 0) {
        rc = -1;
    }
    for (uint32_t i = 0; keys && vals && i < count; i++) {
        gv_free(keys[i]);
        gv_free(vals[i]);
    }
    gv_free(keys);
    gv_free(vals);
    return rc;
}

/** @brief Derive the backup encryption key from a passphrase and salt. */
static int backup_derive_key(GV_CryptoContext *ctx, const char *pw,
                             const unsigned char *salt, size_t salt_len,
                             GV_CryptoKey *key) {
    return crypto_derive_key(ctx, pw, strlen(pw), salt, salt_len, key);
}

/** @brief Crypto context pinned to @p algo. */
static GV_CryptoContext *backup_crypto_for_algo(GV_CryptoAlgorithm algo) {
    GV_CryptoConfig cfg;
    crypto_config_init(&cfg);
    cfg.algorithm = algo;
    return crypto_create(&cfg);
}

/** @brief True if @p data starts with any encrypted-backup magic. */
static int bak_is_encrypted(const unsigned char *data, size_t len) {
    return len >= BACKUP_ENC_MAGIC_LEN &&
           (memcmp(data, BACKUP_ENC_MAGIC, BACKUP_ENC_MAGIC_LEN) == 0 ||
            memcmp(data, BACKUP_ENC_MAGIC_V2, BACKUP_ENC_MAGIC_LEN) == 0 ||
            memcmp(data, BACKUP_ENC_MAGIC_V3, BACKUP_ENC_MAGIC_LEN) == 0 ||
            memcmp(data, BACKUP_ENC_MAGIC_V4, BACKUP_ENC_MAGIC_LEN) == 0 ||
            memcmp(data, BACKUP_ENC_MAGIC_V5, BACKUP_ENC_MAGIC_LEN) == 0);
}

/** @brief Encrypt @p in into @p out using the V5 wrapper (each chunk binds its index and a final flag). */
static int bak_encrypt(const unsigned char *in, size_t n, const char *pw, BakBuf *out) {
    GV_CryptoAlgorithm algo = crypto_preferred_aead();
    GV_CryptoContext *ctx = backup_crypto_for_algo(algo);
    if (!ctx) return -1;
    unsigned char salt[BACKUP_ENC_SALT_LEN];
    GV_CryptoKey key;
    if (gv_secure_random_bytes(salt, sizeof(salt)) != 0 ||
        backup_derive_key(ctx, pw, salt, sizeof(salt), &key) != 0) {
        crypto_destroy(ctx);
        return -1;
    }
    int rc = 0;
    unsigned char *cipher = gv_alloc(BACKUP_ENC_HDR + BACKUP_ENC_CHUNK + 64);
    unsigned char *plain = gv_alloc(BACKUP_ENC_HDR + BACKUP_ENC_CHUNK);
    if (!cipher || !plain) rc = -1;
    unsigned char algo_byte = (unsigned char)algo;
    bb_put(out, BACKUP_ENC_MAGIC_V5, BACKUP_ENC_MAGIC_LEN);
    bb_put(out, salt, sizeof(salt));
    bb_put(out, &algo_byte, 1);
    uint64_t index = 0;
    for (size_t off = 0; rc == 0; off += BACKUP_ENC_CHUNK, index++) {
        size_t chunk = n - off < BACKUP_ENC_CHUNK ? n - off : BACKUP_ENC_CHUNK;
        int final = off + chunk >= n;
        for (int b = 0; b < 8; b++) plain[b] = (unsigned char)(index >> (8 * b));
        plain[8] = (unsigned char)final;
        if (chunk) memcpy(plain + BACKUP_ENC_HDR, in + off, chunk);
        size_t clen = 0;
        if (crypto_encrypt(ctx, &key, plain, BACKUP_ENC_HDR + chunk, cipher, &clen) != 0) {
            rc = -1;
            break;
        }
        bb_u32(out, (uint32_t)clen);
        bb_put(out, cipher, clen);
        if (final) break;
    }
    if (plain) gv_secure_zero(plain, BACKUP_ENC_HDR + BACKUP_ENC_CHUNK);
    gv_free(plain);
    gv_free(cipher);
    crypto_wipe_key(&key);
    crypto_destroy(ctx);
    return (rc == 0 && !out->err) ? 0 : -1;
}

/**
 * @brief Decrypt an encrypted wrapper (V1..V5) into @p out; -1 on wrong key or corruption.
 * @p bound is set to 1 only for V5, whose chunks cannot be dropped, reordered or truncated.
 */
static int bak_decrypt(const unsigned char *in, size_t n, const char *pw, BakBuf *out, int *bound) {
    BakRd r = { in, n, 0 };
    const unsigned char *m, *s;
    unsigned char salt[BACKUP_ENC_SALT_LEN];
    if (rd_take(&r, BACKUP_ENC_MAGIC_LEN, &m) != 0) return -1;
    int legacy_cbc = 0, v5 = memcmp(m, BACKUP_ENC_MAGIC_V5, BACKUP_ENC_MAGIC_LEN) == 0;
    *bound = 0;
    GV_CryptoAlgorithm algo = GV_CRYPTO_AES_256_CBC;
    if (v5 || memcmp(m, BACKUP_ENC_MAGIC_V4, BACKUP_ENC_MAGIC_LEN) == 0) {
        const unsigned char *a;
        if (rd_take(&r, sizeof(salt), &s) != 0 || rd_take(&r, 1, &a) != 0) return -1;
        if (a[0] != GV_CRYPTO_AES_256_CBC && a[0] != GV_CRYPTO_AES_256_GCM) return -1;
        memcpy(salt, s, sizeof(salt));
        algo = (GV_CryptoAlgorithm)a[0];
    } else if (memcmp(m, BACKUP_ENC_MAGIC_V3, BACKUP_ENC_MAGIC_LEN) == 0) {
        if (rd_take(&r, sizeof(salt), &s) != 0) return -1;
        memcpy(salt, s, sizeof(salt));
    } else if (memcmp(m, BACKUP_ENC_MAGIC_V2, BACKUP_ENC_MAGIC_LEN) == 0) {
        if (rd_take(&r, sizeof(salt), &s) != 0) return -1;
        memcpy(salt, s, sizeof(salt));
        legacy_cbc = 1;
    } else if (memcmp(m, BACKUP_ENC_MAGIC, BACKUP_ENC_MAGIC_LEN) == 0) {
        memset(salt, 0, sizeof(salt));
        legacy_cbc = 1;
    } else {
        return -1;
    }
    GV_CryptoContext *ctx = backup_crypto_for_algo(algo);
    if (!ctx) return -1;
    GV_CryptoKey key;
    if (backup_derive_key(ctx, pw, salt, sizeof(salt), &key) != 0) {
        crypto_destroy(ctx);
        return -1;
    }
    int rc = 0, final_seen = 0;
    uint64_t index = 0;
    size_t cap = BACKUP_ENC_HDR + BACKUP_ENC_CHUNK + 64;
    unsigned char *plain = gv_alloc(cap);
    if (!plain) rc = -1;
    while (rc == 0 && r.pos < r.len) {
        uint32_t clen;
        const unsigned char *c;
        if (rd_u32(&r, &clen) != 0 || clen == 0 || clen > cap || rd_take(&r, clen, &c) != 0) {
            rc = -1;
            break;
        }
        size_t plen = 0;
        int drc = legacy_cbc ? crypto_decrypt_cbc_legacy(&key, c, clen, plain, &plen)
                             : crypto_decrypt(ctx, &key, c, clen, plain, &plen);
        if (drc != 0) { rc = -1; break; }
        if (!v5) {
            bb_put(out, plain, plen);
            continue;
        }
        uint64_t got = 0;
        for (int b = 0; b < 8 && plen >= BACKUP_ENC_HDR; b++) got |= (uint64_t)plain[b] << (8 * b);
        if (plen < BACKUP_ENC_HDR || final_seen || got != index || plain[8] > 1) { rc = -1; break; }
        final_seen = plain[8];
        index++;
        bb_put(out, plain + BACKUP_ENC_HDR, plen - BACKUP_ENC_HDR);
    }
    if (rc == 0 && v5 && !final_seen) rc = -1;
    if (rc == 0) *bound = v5;
    if (plain) gv_secure_zero(plain, cap);
    gv_free(plain);
    crypto_wipe_key(&key);
    crypto_destroy(ctx);
    return (rc == 0 && !out->err) ? 0 : -1;
}

/** @brief Map a public compression option to a wrapper algorithm; -1 when unsupported in this build. */
static int bak_compression_algo(GV_BackupCompression c, int *algo) {
    switch (c) {
        case GV_BACKUP_COMPRESS_NONE: *algo = 0; return 0;
        case GV_BACKUP_COMPRESS_LZ4: *algo = BACKUP_CMP_LZ; return 0;
        case GV_BACKUP_COMPRESS_ZLIB:
#ifdef GV_HAVE_ZLIB
            *algo = BACKUP_CMP_ZLIB;
            return 0;
#else
            return -1;
#endif
        default: return -1;
    }
}

/** @brief Compress @p in into the chunked compression wrapper. */
static int bak_compress(const unsigned char *in, size_t n, int algo, BakBuf *out) {
    GV_Compressor *comp = NULL;
    if (algo == BACKUP_CMP_LZ) {
        GV_CompressionConfig cfg;
        compression_config_init(&cfg);
        cfg.type = GV_COMPRESS_LZ4;
        cfg.min_size = 0;
        comp = compression_create(&cfg);
        if (!comp) return -1;
    }
    size_t bound;
#ifdef GV_HAVE_ZLIB
    if (algo == BACKUP_CMP_ZLIB) bound = (size_t)compressBound(BACKUP_CMP_CHUNK);
    else
#endif
    bound = gv_compress_bound(comp, BACKUP_CMP_CHUNK) + 1;
    unsigned char *tmp = gv_alloc(bound);
    int rc = tmp ? 0 : -1;
    unsigned char algo_byte = (unsigned char)algo;
    bb_put(out, BACKUP_CMP_MAGIC, BACKUP_CMP_MAGIC_LEN);
    bb_put(out, &algo_byte, 1);
    for (size_t off = 0; rc == 0 && off < n; off += BACKUP_CMP_CHUNK) {
        size_t chunk = n - off < BACKUP_CMP_CHUNK ? n - off : BACKUP_CMP_CHUNK;
        size_t clen = 0;
        if (algo == BACKUP_CMP_LZ) {
            clen = gv_compress(comp, in + off, chunk, tmp, bound);
        }
#ifdef GV_HAVE_ZLIB
        else if (algo == BACKUP_CMP_ZLIB) {
            uLongf dl = (uLongf)bound;
            clen = compress2(tmp, &dl, in + off, (uLong)chunk, Z_DEFAULT_COMPRESSION) == Z_OK ? (size_t)dl : 0;
        }
#endif
        if (clen == 0) { rc = -1; break; }
        bb_u32(out, (uint32_t)chunk);
        bb_u32(out, (uint32_t)clen);
        bb_put(out, tmp, clen);
    }
    gv_free(tmp);
    if (comp) compression_destroy(comp);
    return (rc == 0 && !out->err) ? 0 : -1;
}

/** @brief Undo the compression wrapper; reports the algorithm in @p algo_out. */
static int bak_decompress(const unsigned char *in, size_t n, BakBuf *out, int *algo_out) {
    BakRd r = { in, n, BACKUP_CMP_MAGIC_LEN };
    const unsigned char *a;
    if (n < BACKUP_CMP_MAGIC_LEN || rd_take(&r, 1, &a) != 0) return -1;
    int algo = a[0];
    GV_Compressor *comp = NULL;
    if (algo == BACKUP_CMP_LZ) {
        GV_CompressionConfig cfg;
        compression_config_init(&cfg);
        cfg.type = GV_COMPRESS_LZ4;
        comp = compression_create(&cfg);
        if (!comp) return -1;
    } else {
#ifdef GV_HAVE_ZLIB
        if (algo != BACKUP_CMP_ZLIB) return -1;
#else
        return -1;
#endif
    }
    int rc = 0;
    while (rc == 0 && r.pos < r.len) {
        uint32_t raw, clen;
        const unsigned char *c;
        if (rd_u32(&r, &raw) != 0 || rd_u32(&r, &clen) != 0 || raw == 0 ||
            raw > BACKUP_CMP_CHUNK || rd_take(&r, clen, &c) != 0 || bb_reserve(out, raw) != 0) {
            rc = -1;
            break;
        }
        size_t got = 0;
        if (algo == BACKUP_CMP_LZ) {
            got = gv_decompress(comp, c, clen, out->data + out->len, raw);
        }
#ifdef GV_HAVE_ZLIB
        else {
            uLongf dl = (uLongf)raw;
            got = uncompress(out->data + out->len, &dl, c, (uLong)clen) == Z_OK ? (size_t)dl : 0;
        }
#endif
        if (got != raw) { rc = -1; break; }
        out->len += raw;
    }
    if (comp) compression_destroy(comp);
    *algo_out = algo;
    return (rc == 0 && !out->err) ? 0 : -1;
}

/** @brief Read a whole file into a gv_alloc'd buffer. */
static int backup_read_whole_file(const char *path, void **out, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int rc = -1;
    if (fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        if (sz >= 0 && fseek(f, 0, SEEK_SET) == 0) {
            void *b = gv_alloc((size_t)sz ? (size_t)sz : 1);
            if (b && ((size_t)sz == 0 || fread(b, 1, (size_t)sz, f) == (size_t)sz)) {
                *out = b;
                *len_out = (size_t)sz;
                rc = 0;
            } else {
                gv_free(b);
            }
        }
    }
    fclose(f);
    return rc;
}

/** @brief Load a backup file and strip its wrappers; *bound = 0 for a pre-V5 encrypted wrapper. */
static int bak_load_raw(const char *path, const char *key, BakBuf *out, int *cmp_algo,
                        int *bound_out, const char **err) {
    void *raw = NULL;
    size_t len = 0;
    memset(out, 0, sizeof(*out));
    if (cmp_algo) *cmp_algo = 0;
    int bound = 1;
    if (backup_read_whole_file(path, &raw, &len) != 0) {
        *err = "Failed to open backup file";
        return -1;
    }
    BakBuf cur = { raw, len, len, 0 };
    if (bak_is_encrypted(cur.data, cur.len)) {
        if (!key || key[0] == '\0') {
            bb_free(&cur);
            *err = "Backup is encrypted but no decryption key provided";
            return -1;
        }
        BakBuf dec = {0};
        int rc = bak_decrypt(cur.data, cur.len, key, &dec, &bound);
        bb_free(&cur);
        if (rc != 0) {
            bb_free(&dec);
            *err = "Decryption failed - wrong key or corrupted backup";
            return -1;
        }
        cur = dec;
    }
    if (cur.len >= BACKUP_CMP_MAGIC_LEN && memcmp(cur.data, BACKUP_CMP_MAGIC, BACKUP_CMP_MAGIC_LEN) == 0) {
        BakBuf dec = {0};
        int algo = 0;
        int rc = bak_decompress(cur.data, cur.len, &dec, &algo);
        bb_free(&cur);
        if (rc != 0) {
            bb_free(&dec);
            *err = "Decompression failed - corrupted or unsupported compressed backup";
            return -1;
        }
        if (cmp_algo) *cmp_algo = algo;
        cur = dec;
    }
    if (cur.len < BACKUP_MAGIC_LEN || memcmp(cur.data, BACKUP_MAGIC, BACKUP_MAGIC_LEN) != 0) {
        bb_free(&cur);
        *err = "Invalid backup file format";
        return -1;
    }
    *bound_out = bound;
    *out = cur;
    return 0;
}

typedef struct {
    GV_BackupHeader h;
    int incremental;
    int legacy_incremental;
    int has_checksum;
    uint64_t base_count;
    uint64_t base_created;
    uint64_t total_slots;
    char base_checksum[BACKUP_CHECKSUM_LEN];
    const unsigned char *vecs;
    uint64_t n_upd;
    const unsigned char *upd;
    uint64_t n_dead;
    const unsigned char *dead;
    uint32_t meta_present;
    uint64_t n_meta;
    const unsigned char *meta;
    int meta_truncated;
} BakImage;

/** @brief Parse just the header (and the incremental extension) of a plaintext backup. */
static int bak_parse_header(BakRd *r, BakImage *img, const char **err) {
    memset(img, 0, sizeof(*img));
    GV_BackupHeader *h = &img->h;
    *err = "Backup file truncated - failed to read header";
    if (rd_take(r, BACKUP_MAGIC_LEN, NULL) != 0 ||
        rd_u32(r, &h->version) != 0 || rd_u32(r, &h->flags) != 0 ||
        rd_u64(r, &h->created_at) != 0 || rd_u64(r, &h->vector_count) != 0 ||
        rd_u32(r, &h->dimension) != 0 || rd_u32(r, &h->index_type) != 0) {
        return -1;
    }
    if (h->version < GV_BACKUP_VERSION_MIN || h->version > GV_BACKUP_VERSION) {
        *err = "Unsupported backup version";
        return -1;
    }
    img->incremental = (h->flags & BACKUP_FLAG_INCREMENTAL) != 0;
    if (img->incremental && h->version < 4) {
        img->legacy_incremental = 1;
        if (rd_u64(r, &img->base_count) != 0 || rd_u64(r, &img->base_created) != 0) return -1;
        if (img->base_count > UINT64_MAX - h->vector_count) return -1;
        img->total_slots = img->base_count + h->vector_count;
        return 0;
    }
    const unsigned char *ck;
    if (rd_u64(r, &h->original_size) != 0 || rd_u64(r, &h->compressed_size) != 0 ||
        rd_take(r, BACKUP_CHECKSUM_LEN, &ck) != 0) {
        return -1;
    }
    memcpy(h->checksum, ck, BACKUP_CHECKSUM_LEN);
    h->checksum[BACKUP_CHECKSUM_LEN] = '\0';
    for (size_t i = 0; i < BACKUP_CHECKSUM_LEN; i++) {
        if (ck[i] != 0) { img->has_checksum = 1; break; }
    }
    if (img->incremental) {
        const unsigned char *bc;
        if (rd_u64(r, &img->base_count) != 0 || rd_u64(r, &img->base_created) != 0 ||
            rd_u64(r, &img->total_slots) != 0 || rd_take(r, BACKUP_CHECKSUM_LEN, &bc) != 0) {
            return -1;
        }
        memcpy(img->base_checksum, bc, BACKUP_CHECKSUM_LEN);
        uint64_t appended = img->total_slots > img->base_count ? img->total_slots - img->base_count : 0;
        if (appended != h->vector_count) {
            *err = "Incremental backup header is inconsistent";
            return -1;
        }
    } else {
        img->total_slots = h->vector_count;
    }
    return 0;
}

/** @brief Parse a whole plaintext backup held in memory; pointers in @p img alias @p buf. */
static int bak_parse(const unsigned char *buf, size_t len, BakImage *img, const char **err) {
    BakRd r = { buf, len, 0 };
    if (bak_parse_header(&r, img, err) != 0) return -1;
    const GV_BackupHeader *h = &img->h;
    if (h->dimension == 0) {
        *err = "Backup header declares dimension 0";
        return -1;
    }
    size_t per_vec = (size_t)h->dimension * sizeof(float);
    *err = "Backup file appears truncated";
    if (h->vector_count > (r.len - r.pos) / per_vec) return -1;
    if (rd_take(&r, (size_t)h->vector_count * per_vec, &img->vecs) != 0) return -1;
    if (img->legacy_incremental) return 0;

    if (img->incremental) {
        if (rd_u64(&r, &img->n_upd) != 0 || img->n_upd > (r.len - r.pos) / (per_vec + 8) ||
            rd_take(&r, (size_t)img->n_upd * (per_vec + 8), &img->upd) != 0) {
            return -1;
        }
        for (uint64_t i = 0; i < img->n_upd; i++) {
            uint64_t slot = bak_get_u64(img->upd + i * (per_vec + 8));
            if (slot >= img->base_count || slot >= img->total_slots) {
                *err = "Incremental backup has an out-of-range update";
                return -1;
            }
        }
    }
    if (h->version >= 3 || img->incremental) {
        if (rd_u64(&r, &img->n_dead) != 0 || img->n_dead > img->total_slots ||
            img->n_dead > (r.len - r.pos) / 8 || rd_take(&r, (size_t)img->n_dead * 8, &img->dead) != 0) {
            return -1;
        }
        for (uint64_t i = 0; i < img->n_dead; i++) {
            if (bak_get_u64(img->dead + i * 8) >= img->total_slots) {
                *err = "Backup has an out-of-range deleted slot";
                return -1;
            }
        }
    }
    if (h->version < 2) return 0;
    if (rd_u32(&r, &img->meta_present) != 0 || img->meta_present > 1) {
        if (img->incremental) { *err = "Incremental backup metadata section is corrupt"; return -1; }
        img->meta_present = 0;
        img->meta_truncated = 1;
        return 0;
    }
    if (!img->meta_present) return 0;
    img->meta = r.p + r.pos;
    if (img->incremental) {
        uint64_t n;
        if (rd_u64(&r, &n) != 0) { *err = "Incremental backup metadata section is corrupt"; return -1; }
        img->meta = r.p + r.pos;
        for (uint64_t i = 0; i < n; i++) {
            uint64_t slot;
            const unsigned char *s;
            size_t l;
            if (rd_u64(&r, &slot) != 0 || slot >= img->total_slots || rd_metadata(&r, &s, &l) != 0) {
                *err = "Incremental backup metadata section is corrupt";
                return -1;
            }
        }
        img->n_meta = n;
        return 0;
    }
    for (uint64_t i = 0; i < h->vector_count; i++) {
        const unsigned char *s;
        size_t l;
        if (rd_metadata(&r, &s, &l) != 0) {
            img->meta_truncated = 1;
            break;
        }
        img->n_meta++;
    }
    return 0;
}

/** @brief Check the embedded SHA-256 of a plaintext backup held in @p buf. */
static int bak_checksum_ok(unsigned char *buf, size_t len, const BakImage *img, const char **err) {
    if (!img->has_checksum) return 0;
    unsigned char saved[BACKUP_CHECKSUM_LEN];
    memcpy(saved, buf + BACKUP_HEADER_FIXED_SIZE, BACKUP_CHECKSUM_LEN);
    memset(buf + BACKUP_HEADER_FIXED_SIZE, 0, BACKUP_CHECKSUM_LEN);
    unsigned char hash[32];
    char hex[65];
    int rc = auth_sha256(buf, len, hash);
    memcpy(buf + BACKUP_HEADER_FIXED_SIZE, saved, BACKUP_CHECKSUM_LEN);
    if (rc != 0) {
        *err = "Failed to compute backup checksum";
        return -1;
    }
    auth_to_hex(hash, 32, hex);
    if (memcmp(hex, saved, BACKUP_CHECKSUM_LEN) != 0) {
        *err = "Checksum mismatch - backup may be corrupted";
        return -1;
    }
    return 0;
}

/**
 * @brief Load a backup and strip its wrappers. A pre-V5 encrypted wrapper does not bind its
 * chunks (and V1/V2 are unauthenticated CBC), so it is accepted only with a valid checksum.
 */
static int bak_load(const char *path, const char *key, BakBuf *out, int *cmp_algo, const char **err) {
    int bound = 1;
    if (bak_load_raw(path, key, out, cmp_algo, &bound, err) != 0) return -1;
    if (bound) return 0;
    BakImage img;
    int rc = bak_parse(out->data, out->len, &img, err);
    if (rc == 0 && !img.has_checksum) {
        *err = "Legacy encrypted backup has no checksum to authenticate it";
        rc = -1;
    }
    if (rc == 0) rc = bak_checksum_ok(out->data, out->len, &img, err);
    if (rc != 0) {
        bb_free(out);
        return -1;
    }
    return 0;
}

/** @brief Write the fixed header with zeroed size and checksum placeholders. */
static void bak_write_header(BakBuf *b, uint32_t flags, uint64_t created, uint64_t count,
                             uint32_t dim, uint32_t index_type) {
    bb_put(b, BACKUP_MAGIC, BACKUP_MAGIC_LEN);
    bb_u32(b, GV_BACKUP_VERSION);
    bb_u32(b, flags);
    bb_u64(b, created);
    bb_u64(b, count);
    bb_u32(b, dim);
    bb_u32(b, index_type);
    bb_u64(b, 0);
    bb_u64(b, 0);
    bb_zero(b, BACKUP_CHECKSUM_LEN);
}

/** @brief Patch the size fields and SHA-256 checksum into a serialized backup. */
static int bak_finalize(BakBuf *b, uint64_t data_size) {
    if (b->err || b->len < BACKUP_HEADER_SIZE) return -1;
    bb_patch_u64(b, BACKUP_SIZES_OFFSET, data_size);
    bb_patch_u64(b, BACKUP_SIZES_OFFSET + 8, 0);
    memset(b->data + BACKUP_HEADER_FIXED_SIZE, 0, BACKUP_CHECKSUM_LEN);
    unsigned char hash[32];
    char hex[65];
    if (auth_sha256(b->data, b->len, hash) != 0) return -1;
    auth_to_hex(hash, 32, hex);
    memcpy(b->data + BACKUP_HEADER_FIXED_SIZE, hex, BACKUP_CHECKSUM_LEN);
    return 0;
}

/** @brief Re-parse and checksum a freshly serialized backup before it is published. */
static int bak_self_verify(BakBuf *b, const char **err) {
    BakImage img;
    if (bak_parse(b->data, b->len, &img, err) != 0) return -1;
    if (img.meta_truncated) { *err = "Verification failed: metadata section unreadable"; return -1; }
    return bak_checksum_ok(b->data, b->len, &img, err);
}

/** @brief Compress/encrypt @p plain as requested and atomically publish it at @p path. */
static int bak_publish(const char *path, const BakBuf *plain, int cmp_algo, const char *key,
                       const char **err) {
    BakBuf cmp = {0}, enc = {0};
    const BakBuf *cur = plain;
    if (cmp_algo != 0) {
        if (bak_compress(cur->data, cur->len, cmp_algo, &cmp) != 0) {
            bb_free(&cmp);
            *err = "Failed to compress backup";
            return -1;
        }
        cur = &cmp;
    }
    if (key) {
        if (bak_encrypt(cur->data, cur->len, key, &enc) != 0) {
            bb_free(&cmp);
            bb_free(&enc);
            *err = "Failed to encrypt backup";
            return -1;
        }
        cur = &enc;
    }
    int rc = gv_atomic_write_file(path, cur->data, cur->len);
    bb_free(&cmp);
    bb_free(&enc);
    if (rc != 0) *err = "Failed to write backup file (disk full?)";
    return rc;
}

/** @brief True when row @p i is deleted, including committed transactional deletes. */
static int bak_row_deleted(const GV_SoAStorage *rows, size_t i) {
    if (!rows || i >= rows->count) return 0;
    return soa_storage_is_deleted(rows, i) > 0 || soa_storage_delete_version(rows, i) != 0;
}

/** @brief Append the deleted-slot section for slots [0, count). */
static void bak_write_tombstones(BakBuf *b, const GV_SoAStorage *rows, uint64_t count) {
    uint64_t n = 0;
    for (uint64_t i = 0; i < count; i++) n += (uint64_t)bak_row_deleted(rows, (size_t)i);
    bb_u64(b, n);
    for (uint64_t i = 0; i < count && n > 0; i++) {
        if (bak_row_deleted(rows, (size_t)i)) bb_u64(b, i);
    }
}

/** @brief Append row @p i's vector, or zeros when the row has no dense data. */
static void bak_write_row(BakBuf *b, const GV_SoAStorage *rows, size_t i, size_t dim) {
    const float *v = (rows && i < rows->count) ? soa_storage_get_data(rows, i) : NULL;
    if (v) bb_floats(b, v, dim);
    else bb_zero(b, dim * sizeof(float));
}

GV_BackupResult *backup_create(GV_Database *db, const char *backup_path,
                               const GV_BackupOptions *options,
                               GV_BackupProgressCallback progress,
                               void *user_data) {
    if (!db || !backup_path) {
        return create_result(0, "Invalid parameters");
    }
    double start_time = get_time_seconds();
    const GV_BackupOptions *opts = options ? options : &DEFAULT_BACKUP_OPTIONS;
    int cmp_algo = 0;
    if (bak_compression_algo(opts->compression, &cmp_algo) != 0) {
        return create_result(0, "Unsupported backup compression in this build");
    }

    BakBuf b = {0};
    uint64_t count;
    pthread_rwlock_rdlock(&db->rwlock);
    const GV_SoAStorage *rows = db_row_store(db);
    size_t dim = db->dimension;
    count = db->count;
    bak_write_header(&b, cmp_algo ? BACKUP_FLAG_COMPRESSED : 0, (uint64_t)time(NULL), count,
                     (uint32_t)dim, (uint32_t)db->index_type);
    for (uint64_t i = 0; i < count && !b.err; i++) bak_write_row(&b, rows, (size_t)i, dim);
    bak_write_tombstones(&b, rows, count);
    uint32_t meta_present = (opts->include_metadata && rows) ? 1u : 0u;
    bb_u32(&b, meta_present);
    for (uint64_t i = 0; meta_present && i < count && !b.err; i++) {
        bb_metadata(&b, i < rows->count ? soa_storage_get_metadata(rows, (size_t)i) : NULL);
    }
    pthread_rwlock_unlock(&db->rwlock);

    uint64_t data_size = count * (uint64_t)dim * sizeof(float);
    const char *err = NULL;
    if (b.err || bak_finalize(&b, data_size) != 0) {
        bb_free(&b);
        return create_result(0, "Failed to serialize backup (out of memory?)");
    }
    if (opts->verify_after && bak_self_verify(&b, &err) != 0) {
        bb_free(&b);
        return create_result(0, err);
    }
    int rc = bak_publish(backup_path, &b, cmp_algo, opts->encryption_key, &err);
    bb_free(&b);
    if (rc != 0) return create_result(0, err);
    if (progress) progress((size_t)count, (size_t)count, user_data);

    GV_BackupResult *result = create_result(1, NULL);
    if (result) {
        result->bytes_processed = data_size;
        result->vectors_processed = count;
        result->elapsed_seconds = get_time_seconds() - start_time;
    }
    return result;
}

GV_BackupResult *backup_create_from_file(const char *db_path, const char *backup_path,
                                         const GV_BackupOptions *options,
                                         GV_BackupProgressCallback progress,
                                         void *user_data) {
    if (!db_path || !backup_path) {
        return create_result(0, "Invalid parameters");
    }
    GV_Database *db = db_open(db_path, 0, GV_INDEX_TYPE_HNSW);
    if (!db) {
        return create_result(0, "Failed to open database");
    }
    GV_BackupResult *result = backup_create(db, backup_path, options, progress, user_data);
    db_close(db);
    return result;
}

void backup_result_free(GV_BackupResult *result) {
    if (!result) return;
    gv_free(result->error_message);
    gv_free(result);
}

/** @brief True for index types that must be trained before vectors can be inserted. */
static int bak_index_trainable(uint32_t type) {
    switch (type) {
        case GV_INDEX_TYPE_IVFPQ: case GV_INDEX_TYPE_IVFFLAT: case GV_INDEX_TYPE_IVFDISK:
        case GV_INDEX_TYPE_IVFSQ8: case GV_INDEX_TYPE_IVFTURBOQUANT: case GV_INDEX_TYPE_PQ:
            return 1;
        default:
            return 0;
    }
}

/** @brief Train a trainable index on @p n vectors. */
static int bak_train(GV_Database *db, uint32_t type, const float *data, size_t n, size_t dim) {
    switch (type) {
        case GV_INDEX_TYPE_IVFPQ: return db_ivfpq_train(db, data, n, dim);
        case GV_INDEX_TYPE_IVFFLAT: return db_ivfflat_train(db, data, n, dim);
        case GV_INDEX_TYPE_IVFDISK: return db_ivfdisk_train(db, data, n, dim);
        case GV_INDEX_TYPE_IVFSQ8: return db_ivfsq8_train(db, data, n, dim);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return db_ivfturboquant_train(db, data, n, dim);
        case GV_INDEX_TYPE_PQ: return db_pq_train(db, data, n, dim);
        default: return 0;
    }
}

/** @brief Build an in-memory database from a parsed full backup. */
static int bak_build_db(const BakImage *img, GV_Database **out, int *meta_complete, const char **err) {
    *out = NULL;
    *meta_complete = 1;
    if (img->incremental) {
        *err = "Incremental backups cannot be restored directly; merge them into a full backup first";
        return -1;
    }
    size_t dim = img->h.dimension;
    size_t count = (size_t)img->h.vector_count;
    if (count > 0 && dim > SIZE_MAX / sizeof(float) / count) {
        *err = "Backup header declares an implausible size";
        return -1;
    }
    unsigned char *dead = gv_calloc(count ? count : 1, 1);
    float *all = gv_alloc((count ? count : 1) * dim * sizeof(float));
    if (!dead || !all) {
        gv_free(dead);
        gv_free(all);
        *err = "Memory allocation failed";
        return -1;
    }
    for (uint64_t i = 0; i < img->n_dead; i++) dead[bak_get_u64(img->dead + i * 8)] = 1;
    bak_get_floats(all, img->vecs, count * dim);

    GV_Database *db = db_open(NULL, dim, (GV_IndexType)img->h.index_type);
    int rc = 0;
    if (!db) {
        *err = "Failed to create database";
        rc = -1;
    }
    size_t live = 0;
    for (size_t i = 0; i < count; i++) live += !dead[i];
    if (rc == 0 && bak_index_trainable(img->h.index_type) && count > 0) {
        const float *train = all;
        float *packed = NULL;
        if (live > 0 && live < count) {
            packed = gv_alloc(live * dim * sizeof(float));
            if (!packed) {
                *err = "Memory allocation failed";
                rc = -1;
            } else {
                size_t j = 0;
                for (size_t i = 0; i < count; i++) {
                    if (!dead[i]) memcpy(packed + j++ * dim, all + i * dim, dim * sizeof(float));
                }
                train = packed;
            }
        }
        if (rc == 0 && bak_train(db, img->h.index_type, train, live > 0 ? live : count, dim) != 0) {
            *err = "Failed to train index on backup vectors";
            rc = -1;
        }
        gv_free(packed);
    }
    for (size_t i = 0; rc == 0 && i < count; i++) {
        if (db_add_vector(db, all + i * dim, dim) != 0) {
            *err = "Failed to insert a backup vector into the restored database";
            rc = -1;
        }
    }
    gv_free(all);
    if (rc == 0 && img->meta_present) {
        BakRd r = { img->meta, SIZE_MAX, 0 };
        for (uint64_t i = 0; i < img->n_meta; i++) {
            const unsigned char *s;
            size_t l;
            if (rd_metadata(&r, &s, &l) != 0 || bak_apply_metadata_record(db, (size_t)i, s, l) != 0) {
                *meta_complete = 0;
                break;
            }
        }
    }
    if (img->meta_truncated) *meta_complete = 0;
    for (size_t i = 0; rc == 0 && i < count; i++) {
        if (dead[i] && db_delete_vector_by_index(db, i) != 0) {
            *err = "Failed to re-apply a deleted slot";
            rc = -1;
        }
    }
    gv_free(dead);
    if (rc != 0) {
        if (db) db_close(db);
        return -1;
    }
    *out = db;
    return 0;
}

/** @brief Load, parse and optionally checksum a backup for restore. */
static int bak_open_for_restore(const char *path, const GV_RestoreOptions *opts, BakBuf *buf,
                                BakImage *img, const char **err) {
    if (bak_load(path, opts->decryption_key, buf, NULL, err) != 0) return -1;
    if (bak_parse(buf->data, buf->len, img, err) != 0 ||
        (opts->verify_checksum && bak_checksum_ok(buf->data, buf->len, img, err) != 0)) {
        bb_free(buf);
        return -1;
    }
    return 0;
}

/** @brief Remove the WAL, checkpoint-generation and id-map sidecars that belong to @p db_path. */
static int bak_remove_db_sidecars(const char *db_path) {
    char *wal = db_build_wal_path(db_path);
    if (!wal) return -1;
    char p[4096];
    int rc = 0;
    if (remove(wal) != 0 && errno != ENOENT) rc = -1;
    if (snprintf(p, sizeof(p), "%s.ckptgen", wal) >= (int)sizeof(p) ||
        (remove(p) != 0 && errno != ENOENT)) {
        rc = -1;
    }
    if (snprintf(p, sizeof(p), "%s.ids", db_path) >= (int)sizeof(p) ||
        (remove(p) != 0 && errno != ENOENT)) {
        rc = -1;
    }
    if (gv_fsync_parent_dir(wal) != 0 || gv_fsync_parent_dir(db_path) != 0) rc = -1;
    gv_free(wal);
    return rc;
}

GV_BackupResult *backup_restore(const char *backup_path, const char *db_path,
                                const GV_RestoreOptions *options,
                                GV_BackupProgressCallback progress,
                                void *user_data) {
    if (!backup_path || !db_path) {
        return create_result(0, "Invalid parameters");
    }
    const GV_RestoreOptions *opts = options ? options : &DEFAULT_RESTORE_OPTIONS;
    double start_time = get_time_seconds();
    if (!opts->overwrite) {
        struct stat st;
        if (stat(db_path, &st) == 0) {
            return create_result(0, "Destination file already exists");
        }
    }
    BakBuf buf;
    BakImage img;
    const char *err = NULL;
    if (bak_open_for_restore(backup_path, opts, &buf, &img, &err) != 0) {
        return create_result(0, err);
    }
    if (progress) progress(0, (size_t)img.h.vector_count, user_data);
    GV_Database *db = NULL;
    int meta_complete = 1;
    int rc = bak_build_db(&img, &db, &meta_complete, &err);
    uint64_t vectors = img.h.vector_count, original = img.h.original_size;
    bb_free(&buf);
    if (rc != 0) return create_result(0, err);

    if (bak_remove_db_sidecars(db_path) != 0) {
        db_close(db);
        return create_result(0, "Failed to remove the destination's stale WAL / id-map files");
    }
    if (db_save(db, db_path) != 0) {
        db_close(db);
        return create_result(0, "Failed to save database");
    }
    db_close(db);
    if (progress) progress((size_t)vectors, (size_t)vectors, user_data);

    GV_BackupResult *result = create_result(1, NULL);
    if (result) {
        result->metadata_complete = meta_complete;
        result->bytes_processed = original;
        result->vectors_processed = vectors;
        result->elapsed_seconds = get_time_seconds() - start_time;
    }
    return result;
}

GV_BackupResult *backup_restore_to_db(const char *backup_path,
                                      const GV_RestoreOptions *options,
                                      GV_Database **db) {
    if (!backup_path || !db) {
        return create_result(0, "Invalid parameters");
    }
    *db = NULL;
    const GV_RestoreOptions *opts = options ? options : &DEFAULT_RESTORE_OPTIONS;
    BakBuf buf;
    BakImage img;
    const char *err = NULL;
    if (bak_open_for_restore(backup_path, opts, &buf, &img, &err) != 0) {
        return create_result(0, err);
    }
    int meta_complete = 1;
    int rc = bak_build_db(&img, db, &meta_complete, &err);
    uint64_t vectors = img.h.vector_count;
    bb_free(&buf);
    if (rc != 0) return create_result(0, err);
    GV_BackupResult *result = create_result(1, NULL);
    if (result) {
        result->metadata_complete = meta_complete;
        result->vectors_processed = vectors;
    }
    return result;
}

int backup_read_header(const char *backup_path, GV_BackupHeader *header) {
    if (!backup_path || !header) return -1;
    memset(header, 0, sizeof(*header));
    unsigned char pre[BACKUP_HEADER_SIZE + BACKUP_INCR_EXT_SIZE];
    FILE *fp = fopen(backup_path, "rb");
    if (!fp) return -1;
    size_t n = fread(pre, 1, sizeof(pre), fp);
    fclose(fp);
    BakImage img;
    const char *err;
    if (n >= BACKUP_MAGIC_LEN && memcmp(pre, BACKUP_MAGIC, BACKUP_MAGIC_LEN) == 0) {
        BakRd r = { pre, n, 0 };
        if (bak_parse_header(&r, &img, &err) != 0) return -1;
    } else {
        BakBuf buf;
        if (bak_load(backup_path, NULL, &buf, NULL, &err) != 0) return -1;
        BakRd r = { buf.data, buf.len, 0 };
        int rc = bak_parse_header(&r, &img, &err);
        bb_free(&buf);
        if (rc != 0) return -1;
    }
    *header = img.h;
    return 0;
}

GV_BackupResult *backup_verify(const char *backup_path, const char *decryption_key) {
    if (!backup_path) {
        return create_result(0, "Invalid parameters");
    }
    BakBuf buf;
    BakImage img;
    const char *err = NULL;
    if (bak_load(backup_path, decryption_key, &buf, NULL, &err) != 0) {
        return create_result(0, err);
    }
    int rc = bak_parse(buf.data, buf.len, &img, &err);
    if (rc == 0) rc = bak_checksum_ok(buf.data, buf.len, &img, &err);
    bb_free(&buf);
    return rc == 0 ? create_result(1, NULL) : create_result(0, err);
}

int backup_get_info(const char *backup_path, char *info_buf, size_t buf_size) {
    if (!backup_path || !info_buf || buf_size == 0) return -1;
    GV_BackupHeader header;
    if (backup_read_header(backup_path, &header) != 0) {
        snprintf(info_buf, buf_size, "Error: Failed to read backup header");
        return -1;
    }
    time_t created = (time_t)header.created_at;
    struct tm tm_info;
    char time_buf[64];
    if (gv_localtime(&created, &tm_info) == 0) {
        strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S", &tm_info);
    } else {
        snprintf(time_buf, sizeof(time_buf), "unknown");
    }
    const char *index_type;
    switch (header.index_type) {
        case GV_INDEX_TYPE_KDTREE: index_type = "KD-Tree"; break;
        case GV_INDEX_TYPE_HNSW: index_type = "HNSW"; break;
        case GV_INDEX_TYPE_IVFPQ: index_type = "IVF-PQ"; break;
        case GV_INDEX_TYPE_SPARSE: index_type = "Sparse"; break;
        case GV_INDEX_TYPE_FLAT: index_type = "Flat"; break;
        case GV_INDEX_TYPE_IVFFLAT: index_type = "IVF-Flat"; break;
        case GV_INDEX_TYPE_PQ: index_type = "PQ"; break;
        case GV_INDEX_TYPE_LSH: index_type = "LSH"; break;
        case GV_INDEX_TYPE_IVFSQ8: index_type = "IVF-SQ8"; break;
        case GV_INDEX_TYPE_IVFTURBOQUANT: index_type = "IVF-TurboQuant"; break;
        case GV_INDEX_TYPE_DISKANN: index_type = "DiskANN"; break;
        case GV_INDEX_TYPE_IVFDISK: index_type = "IVF-Disk"; break;
        case GV_INDEX_TYPE_RABITQ: index_type = "RaBitQ"; break;
        default: index_type = "Unknown"; break;
    }
    snprintf(info_buf, buf_size,
             "GigaVector Backup\n"
             "  Version: %u\n"
             "  Created: %s\n"
             "  Vectors: %llu\n"
             "  Dimension: %u\n"
             "  Index Type: %s\n"
             "  Original Size: %llu bytes\n"
             "  Compressed: %s\n"
             "  Incremental: %s\n"
             "  Checksum: %.16s...",
             header.version,
             time_buf,
             (unsigned long long)header.vector_count,
             header.dimension,
             index_type,
             (unsigned long long)header.original_size,
             (header.flags & BACKUP_FLAG_COMPRESSED) ? "Yes" : "No",
             (header.flags & BACKUP_FLAG_INCREMENTAL) ? "Yes" : "No",
             header.checksum);
    return 0;
}

/** @brief Record bytes of every slot's metadata in a full backup image (NULL when absent). */
static int bak_index_metadata(const BakImage *img, const unsigned char **ptr, size_t *len) {
    if (!img->meta_present) return 0;
    BakRd r = { img->meta, SIZE_MAX, 0 };
    for (uint64_t i = 0; i < img->n_meta; i++) {
        if (rd_metadata(&r, &ptr[i], &len[i]) != 0) return -1;
    }
    return 0;
}

GV_BackupResult *backup_create_incremental(GV_Database *db, const char *backup_path,
                                           const char *base_backup_path,
                                           const GV_BackupOptions *options) {
    if (!db || !backup_path || !base_backup_path) {
        return create_result(0, "Invalid parameters");
    }
    double start_time = get_time_seconds();
    const GV_BackupOptions *opts = options ? options : &DEFAULT_BACKUP_OPTIONS;
    int cmp_algo = 0;
    if (bak_compression_algo(opts->compression, &cmp_algo) != 0) {
        return create_result(0, "Unsupported backup compression in this build");
    }
    BakBuf base;
    BakImage bi;
    const char *err = NULL;
    if (bak_load(base_backup_path, opts->encryption_key, &base, NULL, &err) != 0) {
        return create_result(0, err);
    }
    if (bak_parse(base.data, base.len, &bi, &err) != 0 ||
        bak_checksum_ok(base.data, base.len, &bi, &err) != 0) {
        bb_free(&base);
        return create_result(0, err);
    }
    if (bi.incremental) {
        bb_free(&base);
        return create_result(0, "Base backup must be a full backup");
    }
    size_t dim = bi.h.dimension;
    size_t base_count = (size_t)bi.h.vector_count;
    const unsigned char **bmeta = gv_calloc(base_count ? base_count : 1, sizeof(*bmeta));
    size_t *bmeta_len = gv_calloc(base_count ? base_count : 1, sizeof(*bmeta_len));
    float *bvec = gv_alloc(dim * sizeof(float));
    BakBuf b = {0}, upd = {0}, meta = {0}, scratch = {0};
    if (!bmeta || !bmeta_len || !bvec) {
        err = "Memory allocation failed";
        goto fail;
    }
    (void)bak_index_metadata(&bi, bmeta, bmeta_len);

    pthread_rwlock_rdlock(&db->rwlock);
    if (db->dimension != dim) {
        pthread_rwlock_unlock(&db->rwlock);
        err = "Dimension mismatch with base backup";
        goto fail;
    }
    const GV_SoAStorage *rows = db_row_store(db);
    uint64_t total = db->count;
    uint64_t appended = total > base_count ? total - base_count : 0;
    uint64_t n_upd = 0, n_meta = 0;
    bak_write_header(&b, BACKUP_FLAG_INCREMENTAL | (cmp_algo ? BACKUP_FLAG_COMPRESSED : 0),
                     (uint64_t)time(NULL), appended, (uint32_t)dim, (uint32_t)db->index_type);
    bb_u64(&b, base_count);
    bb_u64(&b, bi.h.created_at);
    bb_u64(&b, total);
    bb_put(&b, bi.h.checksum, BACKUP_CHECKSUM_LEN);
    for (uint64_t i = base_count; i < total && !b.err; i++) bak_write_row(&b, rows, (size_t)i, dim);
    for (uint64_t i = 0; i < base_count && i < total && !upd.err; i++) {
        const float *cur = (rows && i < rows->count) ? soa_storage_get_data(rows, (size_t)i) : NULL;
        if (!cur || bak_row_deleted(rows, (size_t)i)) continue;
        bak_get_floats(bvec, bi.vecs + (size_t)i * dim * sizeof(float), dim);
        if (memcmp(bvec, cur, dim * sizeof(float)) != 0) {
            bb_u64(&upd, i);
            bb_floats(&upd, cur, dim);
            n_upd++;
        }
    }
    bb_u64(&b, n_upd);
    bb_put(&b, upd.data, upd.len);
    bak_write_tombstones(&b, rows, total);
    uint32_t meta_present = (opts->include_metadata && rows) ? 1u : 0u;
    for (uint64_t i = 0; meta_present && i < total && !meta.err; i++) {
        const GV_Metadata *m = i < rows->count ? soa_storage_get_metadata(rows, (size_t)i) : NULL;
        scratch.len = 0;
        bb_metadata(&scratch, m);
        int changed;
        if (i < base_count && i < bi.n_meta && bmeta[i]) {
            changed = scratch.len != bmeta_len[i] || memcmp(scratch.data, bmeta[i], scratch.len) != 0;
        } else {
            changed = m != NULL;
        }
        if (changed) {
            bb_u64(&meta, i);
            bb_put(&meta, scratch.data, scratch.len);
            n_meta++;
        }
    }
    pthread_rwlock_unlock(&db->rwlock);
    bb_u32(&b, meta_present);
    if (meta_present) {
        bb_u64(&b, n_meta);
        bb_put(&b, meta.data, meta.len);
    }
    if (upd.err || meta.err || scratch.err || bak_finalize(&b, appended * dim * sizeof(float)) != 0) {
        err = "Failed to serialize incremental backup (out of memory?)";
        goto fail;
    }
    if (opts->verify_after && bak_self_verify(&b, &err) != 0) goto fail;
    if (bak_publish(backup_path, &b, cmp_algo, opts->encryption_key, &err) != 0) goto fail;

    bb_free(&b); bb_free(&upd); bb_free(&meta); bb_free(&scratch); bb_free(&base);
    gv_free(bmeta); gv_free(bmeta_len); gv_free(bvec);
    GV_BackupResult *result = create_result(1, NULL);
    if (result) {
        result->vectors_processed = appended + n_upd;
        result->bytes_processed = (appended + n_upd) * dim * sizeof(float);
        result->elapsed_seconds = get_time_seconds() - start_time;
    }
    return result;

fail:
    bb_free(&b); bb_free(&upd); bb_free(&meta); bb_free(&scratch); bb_free(&base);
    gv_free(bmeta); gv_free(bmeta_len); gv_free(bvec);
    return create_result(0, err);
}

GV_BackupResult *backup_merge(const char *base_backup_path,
                              const char **incremental_paths, size_t incremental_count,
                              const char *output_path) {
    return backup_merge_with_key(base_backup_path, incremental_paths, incremental_count,
                                 output_path, NULL);
}

GV_BackupResult *backup_merge_with_key(const char *base_backup_path,
                                       const char **incremental_paths, size_t incremental_count,
                                       const char *output_path, const char *key) {
    if (!base_backup_path || !output_path || (incremental_count > 0 && !incremental_paths)) {
        return create_result(0, "Invalid parameters");
    }
    const char *err = NULL;
    BakBuf base, out = {0};
    BakImage bi, ii, chosen;
    memset(&chosen, 0, sizeof(chosen));
    int cmp_algo = 0;
    const unsigned char **vsrc = NULL, **msrc = NULL;
    size_t *mlen = NULL;
    unsigned char *dead = NULL;
    BakBuf *incs = NULL;
    size_t pick = SIZE_MAX;
    if (bak_load(base_backup_path, key, &base, &cmp_algo, &err) != 0) return create_result(0, err);
    if (bak_parse(base.data, base.len, &bi, &err) != 0 ||
        bak_checksum_ok(base.data, base.len, &bi, &err) != 0) {
        bb_free(&base);
        return create_result(0, err);
    }
    if (bi.incremental) {
        bb_free(&base);
        return create_result(0, "Base backup must be a full backup");
    }
    incs = gv_calloc(incremental_count ? incremental_count : 1, sizeof(*incs));
    if (!incs) { err = "Memory allocation failed"; goto fail; }
    for (size_t i = 0; i < incremental_count; i++) {
        if (bak_load(incremental_paths[i], key, &incs[i], NULL, &err) != 0) goto fail;
        if (bak_parse(incs[i].data, incs[i].len, &ii, &err) != 0 ||
            bak_checksum_ok(incs[i].data, incs[i].len, &ii, &err) != 0) {
            goto fail;
        }
        if (!ii.incremental || ii.h.dimension != bi.h.dimension) {
            err = "Incremental backup does not match the base (not incremental or dimension differs)";
            goto fail;
        }
        if (!ii.legacy_incremental && bi.has_checksum &&
            memcmp(ii.base_checksum, bi.h.checksum, BACKUP_CHECKSUM_LEN) != 0) {
            err = "Incremental backup was taken against a different base backup";
            goto fail;
        }
        if (ii.base_count != bi.h.vector_count) {
            err = "Incremental backup does not start at the base backup's slot count";
            goto fail;
        }
        if (pick == SIZE_MAX || ii.h.created_at >= chosen.h.created_at) {
            pick = i;
            chosen = ii;
        }
    }

    uint64_t base_count = bi.h.vector_count;
    uint64_t total = pick == SIZE_MAX ? base_count : chosen.total_slots;
    size_t dim = bi.h.dimension;
    size_t per_vec = dim * sizeof(float);
    size_t slots = (size_t)(total > base_count ? total : base_count);
    vsrc = gv_calloc(slots ? slots : 1, sizeof(*vsrc));
    msrc = gv_calloc(slots ? slots : 1, sizeof(*msrc));
    mlen = gv_calloc(slots ? slots : 1, sizeof(*mlen));
    dead = gv_calloc(slots ? slots : 1, 1);
    if (!vsrc || !msrc || !mlen || !dead) { err = "Memory allocation failed"; goto fail; }
    for (uint64_t i = 0; i < base_count; i++) vsrc[i] = bi.vecs + (size_t)i * per_vec;
    for (uint64_t i = 0; i < bi.n_dead; i++) dead[bak_get_u64(bi.dead + i * 8)] = 1;
    int meta_present = (int)bi.meta_present;
    (void)bak_index_metadata(&bi, msrc, mlen);
    if (pick != SIZE_MAX) {
        for (uint64_t i = base_count; i < total; i++) {
            vsrc[i] = chosen.vecs + (size_t)(i - base_count) * per_vec;
        }
        for (uint64_t i = 0; i < chosen.n_upd; i++) {
            const unsigned char *e = chosen.upd + (size_t)i * (per_vec + 8);
            vsrc[bak_get_u64(e)] = e + 8;
        }
        if (!chosen.legacy_incremental) {
            memset(dead, 0, slots ? slots : 1);
            for (uint64_t i = 0; i < chosen.n_dead; i++) dead[bak_get_u64(chosen.dead + i * 8)] = 1;
        }
        if (chosen.meta_present) {
            meta_present = 1;
            BakRd r = { chosen.meta, SIZE_MAX, 0 };
            for (uint64_t i = 0; i < chosen.n_meta; i++) {
                uint64_t slot;
                const unsigned char *s;
                size_t l;
                if (rd_u64(&r, &slot) != 0 || rd_metadata(&r, &s, &l) != 0) {
                    err = "Incremental backup metadata section is corrupt";
                    goto fail;
                }
                msrc[slot] = s;
                mlen[slot] = l;
            }
        }
    }

    uint32_t flags = cmp_algo ? BACKUP_FLAG_COMPRESSED : 0;
    bak_write_header(&out, flags, pick == SIZE_MAX ? bi.h.created_at : chosen.h.created_at,
                     total, (uint32_t)dim, bi.h.index_type);
    for (uint64_t i = 0; i < total && !out.err; i++) {
        if (vsrc[i]) bb_put(&out, vsrc[i], per_vec);
        else bb_zero(&out, per_vec);
    }
    uint64_t n_dead = 0;
    for (uint64_t i = 0; i < total; i++) n_dead += dead[i];
    bb_u64(&out, n_dead);
    for (uint64_t i = 0; i < total; i++) {
        if (dead[i]) bb_u64(&out, i);
    }
    bb_u32(&out, meta_present ? 1u : 0u);
    for (uint64_t i = 0; meta_present && i < total && !out.err; i++) {
        if (msrc[i]) bb_put(&out, msrc[i], mlen[i]);
        else bb_u32(&out, 0);
    }
    if (bak_finalize(&out, total * per_vec) != 0) {
        err = "Failed to serialize merged backup (out of memory?)";
        goto fail;
    }
    if (bak_self_verify(&out, &err) != 0) goto fail;
    if (bak_publish(output_path, &out, cmp_algo, key, &err) != 0) goto fail;

    for (size_t i = 0; i < incremental_count; i++) bb_free(&incs[i]);
    gv_free(incs);
    bb_free(&base); bb_free(&out);
    gv_free(vsrc); gv_free(msrc); gv_free(mlen); gv_free(dead);
    GV_BackupResult *result = create_result(1, NULL);
    if (result) result->vectors_processed = total;
    return result;

fail:
    for (size_t i = 0; incs && i < incremental_count; i++) bb_free(&incs[i]);
    gv_free(incs);
    bb_free(&base); bb_free(&out);
    gv_free(vsrc); gv_free(msrc); gv_free(mlen); gv_free(dead);
    return create_result(0, err);
}

int backup_compute_checksum(const char *backup_path, char *checksum_out) {
    if (!backup_path || !checksum_out) return -1;
    void *raw = NULL;
    size_t len = 0;
    if (backup_read_whole_file(backup_path, &raw, &len) != 0) return -1;
    if (len == 0) {
        gv_free(raw);
        return -1;
    }
    unsigned char *buf = raw;
    if (len > BACKUP_HEADER_FIXED_SIZE + BACKUP_CHECKSUM_LEN) {
        memset(buf + BACKUP_HEADER_FIXED_SIZE, 0, BACKUP_CHECKSUM_LEN);
    }
    unsigned char hash[32];
    int rc = auth_sha256(buf, len, hash);
    gv_free(raw);
    if (rc != 0) return -1;
    auth_to_hex(hash, 32, checksum_out);
    return 0;
}

const char *backup_compression_string(GV_BackupCompression compression) {
    switch (compression) {
        case GV_BACKUP_COMPRESS_NONE: return "none";
        case GV_BACKUP_COMPRESS_ZLIB: return "zlib";
        case GV_BACKUP_COMPRESS_LZ4: return "lz4";
        default: return "unknown";
    }
}

/** @brief Unique temp path in the system temp dir for object-store staging. */
static int backup_tmp_path(char *buf, size_t n, const char *key) {
    const char *dir = getenv("TMPDIR");
#ifdef _WIN32
    if (!dir) dir = getenv("TEMP");
    if (!dir) dir = getenv("TMP");
#endif
    if (!dir || !dir[0]) dir = "/tmp";
    uint32_t h = 2166136261u;
    for (const char *p = key; p && *p; p++) { h ^= (unsigned char)*p; h *= 16777619u; }
    unsigned char rnd[8];
    if (gv_secure_random_bytes(rnd, sizeof(rnd)) != 0) return -1;
    char rhex[17];
    for (int i = 0; i < 8; i++) snprintf(rhex + i * 2, 3, "%02x", rnd[i]);
    int w = snprintf(buf, n, "%s/gvbackup-%d-%08x-%s.tmp", dir, (int)getpid(), h, rhex);
    return (w > 0 && (size_t)w < n) ? 0 : -1;
}

GV_BackupResult *backup_to_object_store(GV_Database *db, struct GV_ObjectStore *os,
                                        const char *key, const GV_BackupOptions *options) {
    if (!db || !os || !key) return create_result(0, "Invalid parameters");
    char tmp[4096];
    if (backup_tmp_path(tmp, sizeof(tmp), key) != 0) return create_result(0, "Failed to build temp path");

    GV_BackupResult *result = backup_create(db, tmp, options, NULL, NULL);
    if (!result) { remove(tmp); return NULL; }
    if (result->success) {
        void *buf = NULL; size_t len = 0;
        if (backup_read_whole_file(tmp, &buf, &len) != 0 ||
            object_store_put((GV_ObjectStore *)os, key, buf, len) != 0) {
            gv_free(buf);
            remove(tmp);
            backup_result_free(result);
            return create_result(0, "Failed to write backup to object store");
        }
        gv_free(buf);
    }
    remove(tmp);
    return result;
}

GV_BackupResult *backup_restore_from_object_store(struct GV_ObjectStore *os, const char *key,
                                                  const char *db_path,
                                                  const GV_RestoreOptions *options) {
    if (!os || !key || !db_path) return create_result(0, "Invalid parameters");
    void *buf = NULL; size_t len = 0;
    if (object_store_get((GV_ObjectStore *)os, key, &buf, &len) != 0)
        return create_result(0, "Object not found in store");

    char tmp[4096];
    if (backup_tmp_path(tmp, sizeof(tmp), key) != 0) { gv_free(buf); return create_result(0, "Failed to build temp path"); }

    int wrote = 0;
    FILE *f = fopen(tmp, "wb");
    if (f) {
        wrote = (len == 0) || (fwrite(buf, 1, len, f) == len);
        if (fclose(f) != 0) wrote = 0;
    }
    gv_free(buf);
    if (!wrote) { remove(tmp); return create_result(0, "Failed to stage object for restore"); }

    GV_BackupResult *result = backup_restore(tmp, db_path, options, NULL, NULL);
    remove(tmp);
    return result;
}
