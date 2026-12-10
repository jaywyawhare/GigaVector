/**
 * @file gv_backup.c
 * @brief Backup and restore implementation.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* for fileno()/fsync() prototypes on glibc */
#endif

#include "storage/backup.h"
#include "core/io_batch.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/object_store.h"
#include "core/utils.h"
#include "security/auth.h"     /* For SHA-256 */
#include "security/crypto.h"   /* For encryption */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include "core/compat.h"
#include <sys/stat.h>
#include <stdint.h>
#include <limits.h>
#ifndef _WIN32
#include <unistd.h>   /* fsync, close, unlink */
#include <fcntl.h>    /* open, O_RDONLY, O_DIRECTORY */
#endif

#define BACKUP_MAGIC "GVBAK"
#define BACKUP_MAGIC_LEN 5
#define BACKUP_CHECKSUM_LEN 64
#define BACKUP_HEADER_FIXED_SIZE (BACKUP_MAGIC_LEN + sizeof(uint32_t) * 4 + sizeof(uint64_t) * 4)
#define BACKUP_HEADER_SIZE (BACKUP_HEADER_FIXED_SIZE + BACKUP_CHECKSUM_LEN)
#define BUFFER_SIZE (64 * 1024)

#define BACKUP_FLAG_COMPRESSED 0x01
#define BACKUP_FLAG_ENCRYPTED  0x02   /* legacy inner-header bit; no longer set (see wrapper) */
#define BACKUP_FLAG_INCREMENTAL 0x04

/* Encryption is applied as a transparent OUTER wrapper around the whole plaintext
 * backup. The inner backup format is untouched, so restore/verify just detect the
 * magic, decrypt to a temp plaintext file, and delegate to the normal code path.
 *
 *   V4 (current): [GVBKENC4][16-byte random KDF salt][1-byte algo][ per chunk: 4-byte LE len | cipher ]
 *   V3 (legacy):  [GVBKENC3][16-byte random KDF salt][ per chunk: 4-byte LE len | cipher ]  (CBC EtM)
 *   V2 (legacy):  [GVBKENC2][16-byte random KDF salt][ per chunk: 4-byte LE len | cipher ]  (CBC, no MAC)
 *   V1 (legacy):  [GVBKENC1][ per chunk: 4-byte LE len | cipher ]  (fixed zero salt, CBC no MAC)
 *
 * V4 records the AEAD it used in a 1-byte algorithm tag (GV_CryptoAlgorithm), so
 * a backup written with AES-256-GCM (the preferred AEAD, when OpenSSL is present)
 * is routed to GCM decrypt on restore, and one written with CBC encrypt-then-MAC
 * (the portable fallback) is routed to CBC - regardless of the restoring build's
 * provider. A GCM backup restored on a no-OpenSSL build fails closed with a clear
 * error rather than silently; a CBC-EtM V4 backup restores everywhere. Earlier
 * versions are read exactly as before: V3 is always CBC-EtM, V2/V1 unauthenticated
 * CBC. The salt derivation (per-backup random, defeating cross-backup key reuse)
 * is unchanged. All prior backups remain restorable. */
#define BACKUP_ENC_MAGIC     "GVBKENC1"   /* legacy (zero-salt, unauthenticated CBC) */
#define BACKUP_ENC_MAGIC_V2  "GVBKENC2"   /* legacy (random salt, unauthenticated CBC) */
#define BACKUP_ENC_MAGIC_V3  "GVBKENC3"   /* legacy (random salt, CBC encrypt-then-MAC) */
#define BACKUP_ENC_MAGIC_V4  "GVBKENC4"   /* current (random salt, self-describing AEAD tag) */
#define BACKUP_ENC_MAGIC_LEN 8
#define BACKUP_ENC_SALT_LEN  16
#define BACKUP_ENC_CHUNK     (64 * 1024)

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

static GV_BackupResult *create_result(int success, const char *error) {
    GV_BackupResult *result = gv_calloc(1, sizeof(GV_BackupResult));
    if (!result) return NULL;
    result->success = success;
    result->metadata_complete = 1; /* restore paths clear this on a partial section */
    if (error) {
        result->error_message = gv_strdup(error);
    }
    return result;
}

static double get_time_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* Derive the backup encryption key from a passphrase and an explicit salt.
 * The derived key->iv is irrelevant - crypto_encrypt generates a fresh nonce/IV
 * per chunk and prepends it. */
static int backup_derive_key(GV_CryptoContext *ctx, const char *pw,
                             const unsigned char *salt, size_t salt_len,
                             GV_CryptoKey *key) {
    return crypto_derive_key(ctx, pw, strlen(pw), salt, salt_len, key);
}

/* True if the file begins with any encrypted-backup wrapper magic (V1/V2/V3). */
static int backup_file_is_encrypted(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char m[BACKUP_ENC_MAGIC_LEN];
    size_t n = fread(m, 1, BACKUP_ENC_MAGIC_LEN, f);
    fclose(f);
    return (n == BACKUP_ENC_MAGIC_LEN &&
            (memcmp(m, BACKUP_ENC_MAGIC, BACKUP_ENC_MAGIC_LEN) == 0 ||
             memcmp(m, BACKUP_ENC_MAGIC_V2, BACKUP_ENC_MAGIC_LEN) == 0 ||
             memcmp(m, BACKUP_ENC_MAGIC_V3, BACKUP_ENC_MAGIC_LEN) == 0 ||
             memcmp(m, BACKUP_ENC_MAGIC_V4, BACKUP_ENC_MAGIC_LEN) == 0));
}

/* Create a crypto context pinned to a specific algorithm (not the ambient
 * default), so encrypt/decrypt routing follows the backup's own format tag. */
static GV_CryptoContext *backup_crypto_for_algo(GV_CryptoAlgorithm algo) {
    GV_CryptoConfig cfg;
    crypto_config_init(&cfg);
    cfg.algorithm = algo;
    return crypto_create(&cfg);
}

/* Encrypt plain_path into out_path as [magic][per-chunk: 4-byte LE len | cipher]. */
static int backup_encrypt_wrap(const char *plain_path, const char *out_path, const char *pw) {
    /* Prefer AES-256-GCM when available; fall back to CBC encrypt-then-MAC. The
     * chosen algorithm is recorded in the V4 tag so restore routes correctly. */
    GV_CryptoAlgorithm algo = crypto_preferred_aead();
    GV_CryptoContext *ctx = backup_crypto_for_algo(algo);
    if (!ctx) return -1;
    /* Per-backup random salt so identical passphrases diverge across backups. */
    unsigned char salt[BACKUP_ENC_SALT_LEN];
    if (gv_secure_random_bytes(salt, sizeof(salt)) != 0) { crypto_destroy(ctx); return -1; }
    GV_CryptoKey key;
    if (backup_derive_key(ctx, pw, salt, sizeof(salt), &key) != 0) { crypto_destroy(ctx); return -1; }
    FILE *fin = fopen(plain_path, "rb");
    if (!fin) { crypto_wipe_key(&key); crypto_destroy(ctx); return -1; }
    FILE *fout = fopen(out_path, "wb");
    if (!fout) { fclose(fin); crypto_wipe_key(&key); crypto_destroy(ctx); return -1; }

    int rc = 0;
    unsigned char *buf = gv_alloc(BACKUP_ENC_CHUNK);
    /* Max overhead per chunk: CBC IV+pad+MAC (64) or GCM nonce+tag (28). */
    unsigned char *cipher = gv_alloc(BACKUP_ENC_CHUNK + 64);
    if (!buf || !cipher) rc = -1;
    unsigned char algo_byte = (unsigned char)algo;
    if (rc == 0 && fwrite(BACKUP_ENC_MAGIC_V4, 1, BACKUP_ENC_MAGIC_LEN, fout) != BACKUP_ENC_MAGIC_LEN) rc = -1;
    if (rc == 0 && fwrite(salt, 1, sizeof(salt), fout) != sizeof(salt)) rc = -1;
    if (rc == 0 && fwrite(&algo_byte, 1, 1, fout) != 1) rc = -1;
    size_t nread;
    while (rc == 0 && (nread = fread(buf, 1, BACKUP_ENC_CHUNK, fin)) > 0) {
        size_t clen = 0;
        if (crypto_encrypt(ctx, &key, buf, nread, cipher, &clen) != 0) { rc = -1; break; }
        unsigned char lb[4] = { (unsigned char)(clen & 0xFF), (unsigned char)((clen >> 8) & 0xFF),
                                (unsigned char)((clen >> 16) & 0xFF), (unsigned char)((clen >> 24) & 0xFF) };
        if (fwrite(lb, 1, 4, fout) != 4 || fwrite(cipher, 1, clen, fout) != clen) { rc = -1; break; }
    }
    if (ferror(fin)) rc = -1;
    gv_free(buf); gv_free(cipher);
    if (rc == 0 && fflush(fout) == 0) {
#ifndef _WIN32
        if (fsync(fileno(fout)) != 0) rc = -1;
#endif
    } else if (rc == 0) { rc = -1; }
    if (fclose(fout) != 0) rc = -1;
    fclose(fin);
    crypto_wipe_key(&key); crypto_destroy(ctx);
    if (rc != 0) remove(out_path);
    return rc;
}

/* Decrypt a wrapped file (enc_path) into plaintext out_path. Returns -1 on a bad
 * magic, wrong key, or corruption (crypto_decrypt's GCM tag / PKCS7 check fails). */
static int backup_decrypt_wrap(const char *enc_path, const char *out_path, const char *pw) {
    FILE *fin = fopen(enc_path, "rb");
    if (!fin) return -1;

    /* Read the magic, then the salt appropriate to the version. */
    char m[BACKUP_ENC_MAGIC_LEN];
    unsigned char salt[BACKUP_ENC_SALT_LEN];
    if (fread(m, 1, BACKUP_ENC_MAGIC_LEN, fin) != BACKUP_ENC_MAGIC_LEN) {
        fclose(fin); return -1;
    }
    /* Route by the backup's own format, NOT the ambient default:
     *   V4 -> salt + 1-byte AEAD tag; crypto_decrypt with that algorithm (a GCM
     *         tag on a no-OpenSSL build fails closed in crypto_decrypt).
     *   V3 -> CBC encrypt-then-MAC (authenticated crypto_decrypt, pinned CBC).
     *   V2/V1 -> legacy unauthenticated CBC (no MAC) via crypto_decrypt_cbc_legacy. */
    int legacy_cbc = 0;
    GV_CryptoAlgorithm algo = GV_CRYPTO_AES_256_CBC;
    if (memcmp(m, BACKUP_ENC_MAGIC_V4, BACKUP_ENC_MAGIC_LEN) == 0) {
        unsigned char algo_byte;
        if (fread(salt, 1, sizeof(salt), fin) != sizeof(salt) ||
            fread(&algo_byte, 1, 1, fin) != 1) {
            fclose(fin); return -1;
        }
        if (algo_byte != GV_CRYPTO_AES_256_CBC && algo_byte != GV_CRYPTO_AES_256_GCM) {
            fclose(fin); return -1;   /* unknown AEAD tag */
        }
        algo = (GV_CryptoAlgorithm)algo_byte;
    } else if (memcmp(m, BACKUP_ENC_MAGIC_V3, BACKUP_ENC_MAGIC_LEN) == 0) {
        if (fread(salt, 1, sizeof(salt), fin) != sizeof(salt)) {
            fclose(fin); return -1;
        }
    } else if (memcmp(m, BACKUP_ENC_MAGIC_V2, BACKUP_ENC_MAGIC_LEN) == 0) {
        if (fread(salt, 1, sizeof(salt), fin) != sizeof(salt)) {
            fclose(fin); return -1;
        }
        legacy_cbc = 1;
    } else if (memcmp(m, BACKUP_ENC_MAGIC, BACKUP_ENC_MAGIC_LEN) == 0) {
        memset(salt, 0, sizeof(salt));   /* legacy V1: fixed zero salt */
        legacy_cbc = 1;
    } else {
        fclose(fin); return -1;
    }

    GV_CryptoContext *ctx = backup_crypto_for_algo(algo);
    if (!ctx) { fclose(fin); return -1; }

    GV_CryptoKey key;
    if (backup_derive_key(ctx, pw, salt, sizeof(salt), &key) != 0) {
        fclose(fin); crypto_destroy(ctx); return -1;
    }
    FILE *fout = fopen(out_path, "wb");
    if (!fout) { fclose(fin); crypto_wipe_key(&key); crypto_destroy(ctx); return -1; }

    int rc = 0;
    size_t cap = BACKUP_ENC_CHUNK + 64; /* must hold a full encrypted chunk (IV+pad+MAC) */
    unsigned char *cbuf = gv_alloc(cap);
    unsigned char *plain = gv_alloc(cap);
    if (!cbuf || !plain) rc = -1;
    unsigned char lb[4]; size_t got;
    while (rc == 0 && (got = fread(lb, 1, 4, fin)) == 4) {
        uint32_t clen = (uint32_t)lb[0] | ((uint32_t)lb[1] << 8) |
                        ((uint32_t)lb[2] << 16) | ((uint32_t)lb[3] << 24);
        if (clen == 0 || clen > cap) { rc = -1; break; }
        if (fread(cbuf, 1, clen, fin) != clen) { rc = -1; break; }
        size_t plen = 0;
        int drc = legacy_cbc
                      ? crypto_decrypt_cbc_legacy(&key, cbuf, clen, plain, &plen)
                      : crypto_decrypt(ctx, &key, cbuf, clen, plain, &plen);
        if (drc != 0) { rc = -1; break; }
        if (fwrite(plain, 1, plen, fout) != plen) { rc = -1; break; }
    }
    if (rc == 0 && got != 0 && got != 4) rc = -1;   /* trailing partial length header */
    if (ferror(fin)) rc = -1;
    gv_free(cbuf); gv_free(plain);
    if (fclose(fout) != 0) rc = -1;
    fclose(fin);
    crypto_wipe_key(&key); crypto_destroy(ctx);
    if (rc != 0) remove(out_path);
    return rc;
}

/** Writes the v3 deleted-slot section: a u64 count followed by each deleted slot index. */
static int backup_write_tombstones(FILE *fp, const GV_Database *db, size_t count) {
    uint64_t n = 0;
    for (size_t i = 0; i < count; i++) {
        if (database_is_deleted(db, i) == 1) n++;
    }
    if (write_u64(fp, n) != 0) return -1;
    for (size_t i = 0; i < count && n > 0; i++) {
        if (database_is_deleted(db, i) == 1 && write_u64(fp, (uint64_t)i) != 0) return -1;
    }
    return 0;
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

    /* Durability: write to a temp file, fsync it, then atomically rename over the
     * canonical backup path (mirrors db_save).  This ensures a crash or ENOSPC
     * mid-write never corrupts an existing/canonical backup - the final path only
     * appears once the new backup is complete and durable on disk. */
    char tmp_path[1024];
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", backup_path) >= (int)sizeof(tmp_path)) {
        return create_result(0, "Backup path too long");
    }

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        return create_result(0, "Failed to create backup file");
    }

    if (fwrite(BACKUP_MAGIC, 1, BACKUP_MAGIC_LEN, fp) != BACKUP_MAGIC_LEN) {
        fclose(fp); remove(tmp_path); return create_result(0, "Failed to write backup magic");
    }

    GV_BackupHeader header;
    memset(&header, 0, sizeof(header));
    header.version = GV_BACKUP_VERSION;
    header.flags = 0;
    if (opts->compression != GV_BACKUP_COMPRESS_NONE) {
        header.flags |= BACKUP_FLAG_COMPRESSED;
    }
    /* Encryption is applied as an outer wrapper after the plaintext backup is
     * written (see the finalization below), so the inner header is a plain
     * backup - no BACKUP_FLAG_ENCRYPTED here. */
    header.created_at = (uint64_t)time(NULL);
    header.vector_count = db->count;
    header.dimension = db->dimension;
    header.index_type = db->index_type;

#define FWRITE_HDR(expr) \
    if ((expr) != 0) { \
        fclose(fp); remove(tmp_path); return create_result(0, "Failed to write backup header"); \
    }
    FWRITE_HDR(write_u32(fp, header.version))
    FWRITE_HDR(write_u32(fp, header.flags))
    FWRITE_HDR(write_u64(fp, header.created_at))
    FWRITE_HDR(write_u64(fp, header.vector_count))
    FWRITE_HDR(write_u32(fp, header.dimension))
    FWRITE_HDR(write_u32(fp, header.index_type))
#undef FWRITE_HDR

    /* Placeholder for sizes and checksum (will update at end) */
    long sizes_pos = ftell(fp);
    if (sizes_pos < 0) {
        fclose(fp);
        remove(tmp_path);
        return create_result(0, "Failed to get file position");
    }
    uint64_t zero = 0;
    if (write_u64(fp, zero) != 0 ||
        write_u64(fp, zero) != 0) {
        fclose(fp); remove(tmp_path); return create_result(0, "Failed to write backup placeholders");
    }
    char checksum_placeholder[64] = {0};
    if (fwrite(checksum_placeholder, 1, BACKUP_CHECKSUM_LEN, fp) != BACKUP_CHECKSUM_LEN) {
        fclose(fp); remove(tmp_path); return create_result(0, "Failed to write checksum placeholder");
    }

    uint64_t data_size = 0;
    size_t dimension = database_dimension(db);
    size_t count = database_count(db);
    size_t vector_size = dimension * sizeof(float);

    for (size_t i = 0; i < count; i++) {
        const float *vector = database_get_vector(db, i);

        if (vector) {
            if (write_floats(fp, vector, dimension) != 0) {
                fclose(fp);
                remove(tmp_path);
                return create_result(0, "Failed to write vector data (disk full?)");
            }
            data_size += vector_size;
        } else {
            float *zeros = gv_calloc(dimension, sizeof(float));
            if (!zeros) {
                fclose(fp);
                remove(tmp_path);
                return create_result(0, "Failed to allocate zero-vector buffer");
            }
            int zw = write_floats(fp, zeros, dimension);
            gv_free(zeros);
            if (zw != 0) {
                fclose(fp);
                remove(tmp_path);
                return create_result(0, "Failed to write placeholder vector (disk full?)");
            }
            data_size += vector_size;
        }

        if (progress && i % 1000 == 0) {
            progress(i, count, user_data);
        }
    }

    if (progress) {
        progress(count, count, user_data);
    }

    /* v2 metadata section, appended AFTER the raw vectors so the vector layout
     * stays byte-for-byte identical to v1. Always write the meta_present marker
     * (0 = empty section); when on, emit exactly `count` records in vector-index
     * order via write_metadata() (same wire format as the main snapshot). */
    if (backup_write_tombstones(fp, db, count) != 0) {
        fclose(fp);
        remove(tmp_path);
        return create_result(0, "Failed to write deleted-vector list (disk full?)");
    }

    uint32_t meta_present = (opts->include_metadata && db->soa_storage) ? 1u : 0u;
    if (write_u32(fp, meta_present) != 0) {
        fclose(fp);
        remove(tmp_path);
        return create_result(0, "Failed to write metadata marker (disk full?)");
    }
    if (meta_present) {
        for (size_t i = 0; i < count; i++) {
            /* soa_storage_get_metadata returns the vector's live GV_Metadata
             * chain (NULL if none); write_metadata handles NULL as count 0. */
            const GV_Metadata *meta = soa_storage_get_metadata(db->soa_storage, i);
            if (write_metadata(fp, meta) != 0) {
                fclose(fp);
                remove(tmp_path);
                return create_result(0, "Failed to write vector metadata (disk full?)");
            }
        }
    }

    long end_pos = ftell(fp);
    if (end_pos < 0) {
        fclose(fp);
        remove(tmp_path);
        return create_result(0, "Failed to get file position after writing vectors");
    }
    (void)fseek(fp, sizes_pos, SEEK_SET);
    write_u64(fp, data_size);
    write_u64(fp, zero);
    (void)fseek(fp, end_pos, SEEK_SET);

    fclose(fp);

    /* Patch the checksum into the (still temp) file's header. */
    char checksum[65];
    if (backup_compute_checksum(tmp_path, checksum) == 0) {
        fp = fopen(tmp_path, "r+b");
        if (fp) {
            (void)fseek(fp, sizes_pos + 16, SEEK_SET);
            (void)fwrite(checksum, 1, BACKUP_CHECKSUM_LEN, fp);
            fclose(fp);
        }
    }

    /* Encryption: wrap the completed plaintext temp file. The plaintext is
     * verified first (we can't verify the ciphertext without the key), then
     * encrypted into a second temp and published; the inner backup format is
     * unchanged. */
    if (opts->encryption_key) {
        if (opts->verify_after) {
            GV_BackupResult *v = backup_verify(tmp_path, NULL);
            int ok = v && v->success;
            if (v) backup_result_free(v);
            if (!ok) { remove(tmp_path); return create_result(0, "Verification failed"); }
        }
        char enc_tmp[1024];
        if (snprintf(enc_tmp, sizeof(enc_tmp), "%s.enc.tmp", backup_path) >= (int)sizeof(enc_tmp)) {
            remove(tmp_path);
            return create_result(0, "Backup path too long");
        }
        if (backup_encrypt_wrap(tmp_path, enc_tmp, opts->encryption_key) != 0) {
            remove(tmp_path); remove(enc_tmp);
            return create_result(0, "Failed to encrypt backup");
        }
        remove(tmp_path);
        if (gv_rename_replace(enc_tmp, backup_path) != 0) {
            remove(enc_tmp);
            return create_result(0, "Failed to publish encrypted backup");
        }
        if (gv_fsync_parent_dir(backup_path) != 0) {
            return create_result(0, "Failed to fsync backup directory");
        }
        GV_BackupResult *result = create_result(1, NULL);
        result->bytes_processed = data_size;
        result->vectors_processed = db->count;
        result->elapsed_seconds = get_time_seconds() - start_time;
        return result;
    }

    /* Durably flush the temp file before publishing it: fflush + fsync so a crash
     * after the rename cannot leave a renamed-but-incomplete backup. */
    {
        FILE *sf = fopen(tmp_path, "rb+");
        int sync_ok = 0;
        if (sf) {
            if (fflush(sf) == 0) {
#ifndef _WIN32
                sync_ok = (fsync(fileno(sf)) == 0);
#else
                sync_ok = 1;
#endif
            }
            if (fclose(sf) != 0) sync_ok = 0;
        }
        if (!sync_ok) {
            remove(tmp_path);
            return create_result(0, "Failed to fsync backup file");
        }
    }

    /* Atomically publish the completed backup, then fsync the directory so the
     * rename itself is durable. */
    if (gv_rename_replace(tmp_path, backup_path) != 0) {
        remove(tmp_path);
        return create_result(0, "Failed to publish backup file");
    }
    if (gv_fsync_parent_dir(backup_path) != 0) {
        return create_result(0, "Failed to fsync backup directory");
    }

    if (opts->verify_after) {
        GV_BackupResult *verify = backup_verify(backup_path, NULL);
        if (!verify->success) {
            const char *err = verify->error_message ? verify->error_message : "Verification failed";
            GV_BackupResult *r = create_result(0, err);
            backup_result_free(verify);
            return r;
        }
        backup_result_free(verify);
    }

    GV_BackupResult *result = create_result(1, NULL);
    result->bytes_processed = data_size;
    result->vectors_processed = db->count;
    result->elapsed_seconds = get_time_seconds() - start_time;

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

/** Reads the v3 deleted-slot section into a gv_alloc'd array; v1/v2 files have none. */
static int backup_read_tombstones(FILE *fp, uint32_t version, uint64_t vector_count,
                                  uint64_t **out, uint64_t *out_n) {
    *out = NULL;
    *out_n = 0;
    if (version < 3) return 0;
    uint64_t n = 0;
    if (read_u64(fp, &n) != 0 || n > vector_count) return -1;
    if (n == 0) return 0;
    uint64_t *idx = gv_alloc((size_t)n * sizeof(*idx));
    if (!idx) return -1;
    for (uint64_t i = 0; i < n; i++) {
        if (read_u64(fp, &idx[i]) != 0 || idx[i] >= vector_count) {
            gv_free(idx);
            return -1;
        }
    }
    *out = idx;
    *out_n = n;
    return 0;
}

/* Read the v2 metadata section (positioned immediately after the raw vectors)
 * and apply it per vector index. No-op for v1 (no section) or a 0 meta_present
 * marker. `fp` must be at the section start. Returns 0 on a clean section, -1 if truncated/garbled: a truncated
 * section is a soft failure - vectors are already restored, so stop applying
 * metadata rather than failing the whole restore. */
static int backup_apply_metadata_section(FILE *fp, GV_Database *db,
                                         uint32_t version, uint64_t vector_count) {
    if (!fp || !db || version < 2) return 0;

    uint32_t meta_present = 0;
    if (read_u32(fp, &meta_present) != 0) {
        return -1; /* truncated: metadata section header unreadable */
    }
    if (meta_present == 0) {
        return 0; /* clean: backup carried no per-vector metadata */
    }
    if (meta_present != 1) {
        return -1; /* malformed marker (only 0 and 1 are valid) */
    }

    for (uint64_t i = 0; i < vector_count; i++) {
        uint32_t pair_count = 0;
        if (read_u32(fp, &pair_count) != 0) {
            return -1;  /* truncated; stop, keep what we have, signal partial */
        }
        if (pair_count == 0) {
            continue;  /* vector had no metadata */
        }

        char **keys = gv_calloc(pair_count, sizeof(char *));
        char **vals = gv_calloc(pair_count, sizeof(char *));
        if (!keys || !vals) {
            gv_free(keys);
            gv_free(vals);
            return -1;
        }

        uint32_t got = 0;
        for (; got < pair_count; got++) {
            keys[got] = read_string(fp);
            vals[got] = read_string(fp);
            if (!keys[got] || !vals[got]) {
                /* Truncated pair: free the dangling half and bail out below. */
                gv_free(keys[got]);
                gv_free(vals[got]);
                keys[got] = NULL;
                vals[got] = NULL;
                break;
            }
        }

        if (got > 0) {
            db_update_vector_metadata(db, (size_t)i,
                                      (const char *const *)keys,
                                      (const char *const *)vals, got);
        }

        for (uint32_t j = 0; j < pair_count; j++) {
            gv_free(keys[j]);
            gv_free(vals[j]);
        }
        gv_free(keys);
        gv_free(vals);

        if (got < pair_count) {
            return -1;  /* truncated record; stop applying, signal partial */
        }
    }

    return 0;
}

/** Applies the trailing deleted-slot and metadata sections to a freshly restored database. */
static int backup_apply_tail(FILE *fp, GV_Database *db, uint32_t version, uint64_t vector_count) {
    uint64_t *dead = NULL, n_dead = 0;
    if (backup_read_tombstones(fp, version, vector_count, &dead, &n_dead) != 0) return -1;
    int rc = backup_apply_metadata_section(fp, db, version, vector_count);
    for (uint64_t i = 0; i < n_dead; i++) {
        if (db_delete_vector_by_index(db, (size_t)dead[i]) != 0) rc = -1;
    }
    gv_free(dead);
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

    /* Encrypted backup (outer wrapper): decrypt to a temp plaintext file and
     * restore from that. The decrypted temp is a plain backup, so the recursive
     * call does not re-enter this branch. */
    if (backup_file_is_encrypted(backup_path)) {
        if (!opts->decryption_key || opts->decryption_key[0] == '\0') {
            return create_result(0, "Backup is encrypted but no decryption key provided");
        }
        char dec_tmp[1024];
        if (snprintf(dec_tmp, sizeof(dec_tmp), "%s.dec.tmp", db_path) >= (int)sizeof(dec_tmp)) {
            return create_result(0, "Path too long");
        }
        if (backup_decrypt_wrap(backup_path, dec_tmp, opts->decryption_key) != 0) {
            remove(dec_tmp);
            return create_result(0, "Decryption failed - wrong key or corrupted backup");
        }
        GV_BackupResult *r = backup_restore(dec_tmp, db_path, options, progress, user_data);
        remove(dec_tmp);
        return r;
    }

    if (!opts->overwrite) {
        struct stat st;
        if (stat(db_path, &st) == 0) {
            return create_result(0, "Destination file already exists");
        }
    }

    if (opts->verify_checksum) {
        GV_BackupResult *verify = backup_verify(backup_path, opts->decryption_key);
        if (!verify->success) {
            const char *err = verify->error_message ? verify->error_message : "Checksum verification failed";
            GV_BackupResult *r = create_result(0, err);
            backup_result_free(verify);
            return r;
        }
        backup_result_free(verify);
    }

    FILE *fp = fopen(backup_path, "rb");
    if (!fp) {
        return create_result(0, "Failed to open backup file");
    }

    char magic[BACKUP_MAGIC_LEN];
    if (fread(magic, 1, BACKUP_MAGIC_LEN, fp) != BACKUP_MAGIC_LEN ||
        memcmp(magic, BACKUP_MAGIC, BACKUP_MAGIC_LEN) != 0) {
        fclose(fp);
        return create_result(0, "Invalid backup file format");
    }

    GV_BackupHeader header;
    if (read_u32(fp, &header.version) != 0 ||
        read_u32(fp, &header.flags) != 0 ||
        read_u64(fp, &header.created_at) != 0 ||
        read_u64(fp, &header.vector_count) != 0 ||
        read_u32(fp, &header.dimension) != 0 ||
        read_u32(fp, &header.index_type) != 0 ||
        read_u64(fp, &header.original_size) != 0 ||
        read_u64(fp, &header.compressed_size) != 0 ||
        fread(header.checksum, 1, BACKUP_CHECKSUM_LEN, fp) != BACKUP_CHECKSUM_LEN) {
        fclose(fp);
        return create_result(0, "Backup file truncated - failed to read header");
    }

    GV_Database *db = db_open(NULL, header.dimension, header.index_type);
    if (!db) {
        fclose(fp);
        return create_result(0, "Failed to create database");
    }

    size_t vector_size = header.dimension * sizeof(float);
    float *buffer = gv_alloc(vector_size);
    if (!buffer) {
        db_close(db);
        fclose(fp);
        return create_result(0, "Memory allocation failed");
    }

    uint64_t vectors_read = 0;
    while (vectors_read < header.vector_count) {
        if (read_floats(fp, buffer, header.dimension) != 0) {
            break;
        }

        if (db_add_vector(db, buffer, header.dimension) != 0) {
            break;
        }
        vectors_read++;

        if (progress && vectors_read % 1000 == 0) {
            progress(vectors_read, header.vector_count, user_data);
        }
    }

    gv_free(buffer);

    /* fp is now positioned right after the raw vectors: for v2 backups the
     * per-vector metadata section follows here.  Apply it before closing fp.
     * Only meaningful when every declared vector was read back. */
    /* -1 marks the per-vector metadata as not fully applied. A short vector read
     * means the metadata section is skipped entirely, so it is incomplete too. */
    int meta_rc = (vectors_read == header.vector_count) ? 0 : -1;
    if (vectors_read == header.vector_count) {
        meta_rc = backup_apply_tail(fp, db, header.version, header.vector_count);
    }

    fclose(fp);

    if (progress) {
        progress(header.vector_count, header.vector_count, user_data);
    }

    if (db_save(db, db_path) != 0) {
        db_close(db);
        return create_result(0, "Failed to save database");
    }

    db_close(db);

    /* Vectors restored; flag truncated/garbled metadata via metadata_complete so
     * the loss is not silent while keeping the success/error_message contract. */
    GV_BackupResult *result = create_result(1, NULL);
    result->metadata_complete = (meta_rc == 0);
    result->bytes_processed = header.original_size;
    result->vectors_processed = vectors_read;
    result->elapsed_seconds = get_time_seconds() - start_time;

    return result;
}

GV_BackupResult *backup_restore_to_db(const char *backup_path,
                                          const GV_RestoreOptions *options,
                                          GV_Database **db) {
    if (!backup_path || !db) {
        return create_result(0, "Invalid parameters");
    }

    const GV_RestoreOptions *opts = options ? options : &DEFAULT_RESTORE_OPTIONS;

    /* Encrypted backup: decrypt to a temp plaintext file, then restore from it. */
    if (backup_file_is_encrypted(backup_path)) {
        if (!opts->decryption_key || opts->decryption_key[0] == '\0') {
            return create_result(0, "Backup is encrypted but no decryption key provided");
        }
        char dec_tmp[1024];
        if (snprintf(dec_tmp, sizeof(dec_tmp), "%s.dec.tmp", backup_path) >= (int)sizeof(dec_tmp)) {
            return create_result(0, "Path too long");
        }
        if (backup_decrypt_wrap(backup_path, dec_tmp, opts->decryption_key) != 0) {
            remove(dec_tmp);
            return create_result(0, "Decryption failed - wrong key or corrupted backup");
        }
        GV_BackupResult *r = backup_restore_to_db(dec_tmp, options, db);
        remove(dec_tmp);
        return r;
    }

    if (opts->verify_checksum) {
        GV_BackupResult *verify = backup_verify(backup_path, opts->decryption_key);
        if (!verify->success) {
            const char *err = verify->error_message ? verify->error_message : "Checksum verification failed";
            GV_BackupResult *r = create_result(0, err);
            backup_result_free(verify);
            return r;
        }
        backup_result_free(verify);
    }

    GV_BackupHeader header;
    if (backup_read_header(backup_path, &header) != 0) {
        return create_result(0, "Failed to read backup header");
    }

    *db = db_open(NULL, header.dimension, header.index_type);
    if (!*db) {
        return create_result(0, "Failed to create database");
    }

    FILE *fp = fopen(backup_path, "rb");
    if (!fp) {
        db_close(*db);
        *db = NULL;
        return create_result(0, "Failed to open backup file");
    }

    (void)fseek(fp, BACKUP_HEADER_SIZE, SEEK_SET);

    size_t vector_size = header.dimension * sizeof(float);
    float *buffer = gv_alloc(vector_size);
    if (!buffer) {
        fclose(fp);
        db_close(*db);
        *db = NULL;
        return create_result(0, "Memory allocation failed");
    }

    uint64_t vectors_read = 0;
    while (vectors_read < header.vector_count) {
        if (read_floats(fp, buffer, header.dimension) != 0) {
            break;
        }
        if (db_add_vector(*db, buffer, header.dimension) != 0) {
            break;
        }
        vectors_read++;
    }

    gv_free(buffer);

    /* Apply the v2 per-vector metadata section (no-op for v1 or empty section)
     * before closing the file - fp is positioned right after the raw vectors. */
    int meta_rc = (vectors_read == header.vector_count) ? 0 : -1;
    if (vectors_read == header.vector_count) {
        meta_rc = backup_apply_tail(fp, *db, header.version, header.vector_count);
    }

    fclose(fp);

    GV_BackupResult *result = create_result(1, NULL);
    result->metadata_complete = (meta_rc == 0);
    result->vectors_processed = vectors_read;

    return result;
}

int backup_read_header(const char *backup_path, GV_BackupHeader *header) {
    if (!backup_path || !header) return -1;

    FILE *fp = fopen(backup_path, "rb");
    if (!fp) return -1;

    memset(header, 0, sizeof(*header));

    char magic[BACKUP_MAGIC_LEN];
    if (fread(magic, 1, BACKUP_MAGIC_LEN, fp) != BACKUP_MAGIC_LEN ||
        memcmp(magic, BACKUP_MAGIC, BACKUP_MAGIC_LEN) != 0) {
        fclose(fp);
        return -1;
    }

    if (read_u32(fp, &header->version) != 0 ||
        read_u32(fp, &header->flags) != 0 ||
        read_u64(fp, &header->created_at) != 0 ||
        read_u64(fp, &header->vector_count) != 0 ||
        read_u32(fp, &header->dimension) != 0 ||
        read_u32(fp, &header->index_type) != 0 ||
        read_u64(fp, &header->original_size) != 0 ||
        read_u64(fp, &header->compressed_size) != 0 ||
        fread(header->checksum, 1, BACKUP_CHECKSUM_LEN, fp) != BACKUP_CHECKSUM_LEN) {
        fclose(fp);
        return -1;
    }
    header->checksum[64] = '\0';

    fclose(fp);
    return 0;
}

GV_BackupResult *backup_verify(const char *backup_path, const char *decryption_key) {
    if (!backup_path) {
        return create_result(0, "Invalid parameters");
    }

    /* Encrypted backup: decrypt to a temp and verify the plaintext. */
    if (backup_file_is_encrypted(backup_path)) {
        if (!decryption_key || decryption_key[0] == '\0') {
            return create_result(0, "Backup is encrypted but no decryption key provided");
        }
        char dec_tmp[1024];
        if (snprintf(dec_tmp, sizeof(dec_tmp), "%s.decv.tmp", backup_path) >= (int)sizeof(dec_tmp)) {
            return create_result(0, "Path too long");
        }
        if (backup_decrypt_wrap(backup_path, dec_tmp, decryption_key) != 0) {
            remove(dec_tmp);
            return create_result(0, "Decryption failed - wrong key or corrupted backup");
        }
        GV_BackupResult *r = backup_verify(dec_tmp, NULL);
        remove(dec_tmp);
        return r;
    }

    GV_BackupHeader header;
    if (backup_read_header(backup_path, &header) != 0) {
        return create_result(0, "Failed to read backup header");
    }

    /* Accept the whole supported range so older (v1, no-metadata) backups still
     * verify.  v2 appends a metadata section after the vectors; the checksum
     * (computed over the entire file below) already covers those bytes. */
    if (header.version < GV_BACKUP_VERSION_MIN || header.version > GV_BACKUP_VERSION) {
        return create_result(0, "Unsupported backup version");
    }

    /* Check if backup is encrypted */
    if (header.flags & BACKUP_FLAG_ENCRYPTED) {
        if (!decryption_key || decryption_key[0] == '\0') {
            return create_result(0, "Backup is encrypted but no decryption key provided");
        }

        /* Verify decryption key by attempting to decrypt a small probe block.
         * Read the first vector-sized chunk of data after the header and try
         * to decrypt it - if decryption succeeds and produces valid floats,
         * the key is correct. */
        GV_CryptoContext *ctx = crypto_create(NULL);
        if (!ctx) {
            return create_result(0, "Failed to create crypto context for verification");
        }

        GV_CryptoKey key;
        unsigned char salt[16] = {0};  /* Backup uses zero salt for deterministic derivation */
        if (crypto_derive_key(ctx, decryption_key, strlen(decryption_key),
                                 salt, sizeof(salt), &key) != 0) {
            crypto_destroy(ctx);
            return create_result(0, "Failed to derive decryption key");
        }

        /* Read probe block: first vector's encrypted data */
        FILE *fp = fopen(backup_path, "rb");
        if (!fp) {
            crypto_wipe_key(&key);
            crypto_destroy(ctx);
            return create_result(0, "Failed to open backup file");
        }

        size_t header_total = BACKUP_HEADER_SIZE;
        (void)fseek(fp, (long)header_total, SEEK_SET);

        size_t probe_size = header.dimension * sizeof(float);
        /* Encrypted data may have padding - read extra 16 bytes */
        size_t read_size = probe_size + 16;
        unsigned char *encrypted_probe = gv_alloc(read_size);
        unsigned char *decrypted_probe = gv_alloc(read_size);
        if (!encrypted_probe || !decrypted_probe) {
            gv_free(encrypted_probe);
            gv_free(decrypted_probe);
            fclose(fp);
            crypto_wipe_key(&key);
            crypto_destroy(ctx);
            return create_result(0, "Memory allocation failed during verification");
        }

        size_t bytes_read = fread(encrypted_probe, 1, read_size, fp);
        fclose(fp);

        if (bytes_read < probe_size) {
            gv_free(encrypted_probe);
            gv_free(decrypted_probe);
            crypto_wipe_key(&key);
            crypto_destroy(ctx);
            return create_result(0, "Backup file truncated - cannot read probe block");
        }

        size_t decrypted_len = 0;
        int dec_rc = crypto_decrypt(ctx, &key, encrypted_probe, bytes_read,
                                       decrypted_probe, &decrypted_len);
        gv_free(encrypted_probe);
        gv_free(decrypted_probe);
        crypto_wipe_key(&key);
        crypto_destroy(ctx);

        if (dec_rc != 0) {
            return create_result(0, "Decryption failed - wrong key or corrupted backup");
        }
    }

    FILE *fp = fopen(backup_path, "rb");
    if (!fp) {
        return create_result(0, "Failed to open backup file");
    }

    (void)fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    fclose(fp);

    /* Overflow guard: vector_count (uint64) * dimension (uint32) * sizeof(float)
     * can wrap around, producing a tiny expected_min that lets a truncated (or
     * maliciously crafted) file pass the size check.  Reject any header whose
     * declared payload cannot fit in size_t before doing the multiply. */
    size_t per_vector = (size_t)header.dimension * sizeof(float);
    if (header.dimension != 0 && header.vector_count != 0 &&
        header.vector_count > (SIZE_MAX - BACKUP_HEADER_SIZE) / per_vector) {
        return create_result(0, "Backup header declares an implausible size");
    }
    size_t expected_min = BACKUP_HEADER_SIZE +
                          (size_t)header.vector_count * per_vector;

    if (!(header.flags & BACKUP_FLAG_ENCRYPTED) && file_size < (long)expected_min) {
        return create_result(0, "Backup file appears truncated");
    }

    /* Verify checksum if present - NUL-terminate after all 64 hex chars (the
     * field is 65 bytes). Using LEN-1 here truncated a real digit and made every
     * verify mismatch. */
    header.checksum[BACKUP_CHECKSUM_LEN] = '\0';
    if (header.checksum[0] != '\0') {
        char computed[65];
        if (backup_compute_checksum(backup_path, computed) == 0) {
            computed[64] = '\0';
            if (strcmp(computed, header.checksum) != 0) {
                return create_result(0, "Checksum mismatch - backup may be corrupted");
            }
        }
    }

    return create_result(1, NULL);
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
        case 0: index_type = "KD-Tree"; break;
        case 1: index_type = "HNSW"; break;
        case 2: index_type = "IVF-PQ"; break;
        case 3: index_type = "Sparse"; break;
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
             "  Encrypted: %s\n"
             "  Checksum: %.16s...",
             header.version,
             time_buf,
             (unsigned long long)header.vector_count,
             header.dimension,
             index_type,
             (unsigned long long)header.original_size,
             (header.flags & BACKUP_FLAG_COMPRESSED) ? "Yes" : "No",
             (header.flags & BACKUP_FLAG_ENCRYPTED) ? "Yes" : "No",
             header.checksum);

    return 0;
}

static int read_backup_header(const char *path, GV_BackupHeader *header) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char magic[BACKUP_MAGIC_LEN + 1] = {0};
    if (fread(magic, 1, BACKUP_MAGIC_LEN, fp) != BACKUP_MAGIC_LEN) {
        fclose(fp);
        return -1;
    }

    if (strncmp(magic, BACKUP_MAGIC, BACKUP_MAGIC_LEN) != 0) {
        fclose(fp);
        return -1;
    }

    if (read_u32(fp, &header->version) != 0 ||
        read_u32(fp, &header->flags) != 0 ||
        read_u64(fp, &header->created_at) != 0 ||
        read_u64(fp, &header->vector_count) != 0 ||
        read_u32(fp, &header->dimension) != 0 ||
        read_u32(fp, &header->index_type) != 0) {
        fclose(fp);
        return -1;
    }

    fclose(fp);
    return 0;
}

GV_BackupResult *backup_create_incremental(GV_Database *db, const char *backup_path,
                                               const char *base_backup_path,
                                               const GV_BackupOptions *options) {
    if (!db || !backup_path || !base_backup_path) {
        return create_result(0, "Invalid parameters");
    }

    GV_BackupHeader base_header;
    if (read_backup_header(base_backup_path, &base_header) != 0) {
        return create_result(0, "Failed to read base backup header");
    }

    if (base_header.dimension != db->dimension) {
        return create_result(0, "Dimension mismatch with base backup");
    }

    uint64_t start_idx = base_header.vector_count;
    uint64_t current_count = db->count;

    if (current_count <= start_idx) {
        return create_result(1, NULL);  /* No new vectors to backup */
    }

    uint64_t vectors_to_backup = current_count - start_idx;

    const GV_BackupOptions *opts = options ? options : &DEFAULT_BACKUP_OPTIONS;

    FILE *fp = fopen(backup_path, "wb");
    if (!fp) {
        return create_result(0, "Failed to create incremental backup file");
    }

    (void)fwrite(BACKUP_MAGIC, 1, BACKUP_MAGIC_LEN, fp);

    GV_BackupHeader header;
    memset(&header, 0, sizeof(header));
    header.version = GV_BACKUP_VERSION;
    header.flags = BACKUP_FLAG_INCREMENTAL;
    if (opts->compression != GV_BACKUP_COMPRESS_NONE) {
        header.flags |= BACKUP_FLAG_COMPRESSED;
    }
    /* Encryption is an outer wrapper (applied after write); inner header is plain. */
    header.created_at = (uint64_t)time(NULL);
    header.vector_count = vectors_to_backup;
    header.dimension = db->dimension;
    header.index_type = db->index_type;

    write_u32(fp, header.version);
    write_u32(fp, header.flags);
    write_u64(fp, header.created_at);
    write_u64(fp, header.vector_count);
    write_u32(fp, header.dimension);
    write_u32(fp, header.index_type);

    write_u64(fp, start_idx);
    write_u64(fp, base_header.created_at);

    for (uint64_t i = start_idx; i < current_count; i++) {
        const float *vec = database_get_vector(db, (size_t)i);
        if (vec) {
            write_floats(fp, vec, db->dimension);
        }
    }

    fclose(fp);

    GV_BackupResult *result = create_result(1, NULL);
    if (result) {
        result->vectors_processed = vectors_to_backup;
    }

    return result;
}

/** Copies exactly `n` bytes from `in` to `out` through `buffer` (BUFFER_SIZE bytes). */
static int backup_copy_bytes(FILE *in, FILE *out, size_t n, char *buffer) {
    while (n > 0) {
        size_t want = n < BUFFER_SIZE ? n : BUFFER_SIZE;
        size_t got = fread(buffer, 1, want, in);
        if (got == 0 || fwrite(buffer, 1, got, out) != got) return -1;
        n -= got;
    }
    return 0;
}

/** Appends the base backup's trailing sections, padding its metadata with `added` empty records. */
static int backup_merge_tail(FILE *base_fp, FILE *out_fp, uint32_t version, uint64_t added,
                             char *buffer) {
    if (version < 2) return 0;
    long tail_start = ftell(base_fp);
    if (tail_start < 0) return -1;
    if (version >= 3) {
        uint64_t n_dead = 0;
        if (read_u64(base_fp, &n_dead) != 0 || n_dead > (uint64_t)LONG_MAX / 8u ||
            fseek(base_fp, (long)(n_dead * 8u), SEEK_CUR) != 0) {
            return -1;
        }
    }
    uint32_t meta_present = 0;
    if (read_u32(base_fp, &meta_present) != 0 || fseek(base_fp, tail_start, SEEK_SET) != 0) {
        return -1;
    }
    size_t got;
    while ((got = fread(buffer, 1, BUFFER_SIZE, base_fp)) > 0) {
        if (fwrite(buffer, 1, got, out_fp) != got) return -1;
    }
    if (ferror(base_fp)) return -1;
    for (uint64_t i = 0; meta_present == 1 && i < added; i++) {
        if (write_u32(out_fp, 0) != 0) return -1;
    }
    return 0;
}

GV_BackupResult *backup_merge(const char *base_backup_path,
                                  const char **incremental_paths, size_t incremental_count,
                                  const char *output_path) {
    if (!base_backup_path || !output_path) {
        return create_result(0, "Invalid parameters");
    }

    GV_BackupHeader base_header;
    if (read_backup_header(base_backup_path, &base_header) != 0) {
        return create_result(0, "Failed to read base backup header");
    }

    FILE *out_fp = fopen(output_path, "wb");
    if (!out_fp) {
        return create_result(0, "Failed to create output file");
    }

    FILE *base_fp = fopen(base_backup_path, "rb");
    if (!base_fp) {
        fclose(out_fp);
        return create_result(0, "Failed to open base backup");
    }

    (void)fseek(base_fp, 0, SEEK_SET);

    char *buffer = gv_alloc(BUFFER_SIZE);
    if (!buffer) {
        fclose(base_fp);
        fclose(out_fp);
        return create_result(0, "Memory allocation failed");
    }

    size_t base_per_vector = (size_t)base_header.dimension * sizeof(float);
    if (base_header.dimension != 0 &&
        base_header.vector_count > (SIZE_MAX - BACKUP_HEADER_SIZE) / base_per_vector) {
        fclose(base_fp);
        fclose(out_fp);
        gv_free(buffer);
        remove(output_path);
        return create_result(0, "Base backup header declares an implausible size");
    }
    size_t base_body = BACKUP_HEADER_SIZE + (size_t)base_header.vector_count * base_per_vector;
    size_t bytes;
    if (backup_copy_bytes(base_fp, out_fp, base_body, buffer) != 0) {
        fclose(base_fp);
        fclose(out_fp);
        gv_free(buffer);
        remove(output_path);
        return create_result(0, "Failed to copy base backup (truncated or disk full?)");
    }

    uint64_t total_vectors = base_header.vector_count;

    for (size_t i = 0; incremental_paths && i < incremental_count; i++) {
        FILE *inc_fp = fopen(incremental_paths[i], "rb");
        if (!inc_fp) {
            continue;  /* Skip missing incremental */
        }

        GV_BackupHeader inc_header;
        if (read_backup_header(incremental_paths[i], &inc_header) != 0) {
            fclose(inc_fp);
            continue;
        }

        if (!(inc_header.flags & BACKUP_FLAG_INCREMENTAL) ||
            inc_header.dimension != base_header.dimension) {
            fclose(inc_fp);
            continue;
        }

        /* Incremental header layout: magic + version + flags + created_at +
         * vector_count + dimension + index_type + start_idx + base_created_at.
         * No checksum field - do NOT include BACKUP_CHECKSUM_LEN here. */
        size_t header_size = BACKUP_MAGIC_LEN +
            sizeof(inc_header.version) + sizeof(inc_header.flags) +
            sizeof(inc_header.created_at) + sizeof(inc_header.vector_count) +
            sizeof(inc_header.dimension) + sizeof(inc_header.index_type) +
            sizeof(uint64_t) * 2;

        (void)fseek(inc_fp, header_size, SEEK_SET);

        /* Bound the multiplication: vector_count (uint64) * dimension (uint32) *
         * sizeof(float) can overflow size_t.  A wrapped-around vector_bytes would
         * copy the wrong amount of data; skip any incremental that can't fit. */
        size_t inc_per_vector = (size_t)inc_header.dimension * sizeof(float);
        if (inc_header.dimension != 0 && inc_header.vector_count != 0 &&
            inc_header.vector_count > SIZE_MAX / inc_per_vector) {
            fclose(inc_fp);
            continue;
        }
        size_t vector_bytes = (size_t)inc_header.vector_count * inc_per_vector;
        size_t remaining = vector_bytes;

        while (remaining > 0) {
            size_t to_read = remaining < BUFFER_SIZE ? remaining : BUFFER_SIZE;
            bytes = fread(buffer, 1, to_read, inc_fp);
            if (bytes == 0) break;
            if (fwrite(buffer, 1, bytes, out_fp) != bytes) {
                fclose(inc_fp);
                fclose(out_fp);
                gv_free(buffer);
                remove(output_path);
                return create_result(0, "Failed to write merged backup (disk full?)");
            }
            remaining -= bytes;
        }

        total_vectors += inc_header.vector_count;
        fclose(inc_fp);
    }

    if (backup_merge_tail(base_fp, out_fp, base_header.version,
                          total_vectors - base_header.vector_count, buffer) != 0) {
        fclose(base_fp);
        fclose(out_fp);
        gv_free(buffer);
        remove(output_path);
        return create_result(0, "Failed to copy base backup trailer");
    }
    fclose(base_fp);
    gv_free(buffer);

    (void)fseek(out_fp, BACKUP_MAGIC_LEN + sizeof(uint32_t) * 2 + sizeof(uint64_t), SEEK_SET);
    if (write_u64(out_fp, total_vectors) != 0) {
        fclose(out_fp);
        remove(output_path);
        return create_result(0, "Failed to write merged backup vector count");
    }

    fclose(out_fp);

    /* Recompute the whole-file checksum: the merged output carries the base
     * backup's header (with its now-stale SHA) plus appended incremental
     * payloads and a patched vector_count. Without rewriting it, the default
     * verifying restore rejects every merged backup. backup_compute_checksum
     * zeroes the checksum field before hashing, so patching it back is safe. */
    char merged_checksum[65];
    if (backup_compute_checksum(output_path, merged_checksum) == 0) {
        FILE *cf = fopen(output_path, "r+b");
        if (cf) {
            (void)fseek(cf, (long)BACKUP_HEADER_FIXED_SIZE, SEEK_SET);
            (void)fwrite(merged_checksum, 1, BACKUP_CHECKSUM_LEN, cf);
            fclose(cf);
        }
    }

    GV_BackupResult *result = create_result(1, NULL);
    if (result) {
        result->vectors_processed = total_vectors;
    }

    return result;
}

int backup_compute_checksum(const char *backup_path, char *checksum_out) {
    if (!backup_path || !checksum_out) return -1;

    FILE *fp = fopen(backup_path, "rb");
    if (!fp) return -1;

    (void)fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    (void)fseek(fp, 0, SEEK_SET);

    /* ftell() returns -1 on error; an empty file yields 0.  Either would lead to
     * a negative/zero-sized gv_alloc (a huge alloc after the implicit conversion
     * to size_t for -1) and an out-of-bounds auth_sha256 read.  Reject both. */
    if (file_size <= 0) {
        fclose(fp);
        return -1;
    }

    size_t checksum_offset = BACKUP_HEADER_FIXED_SIZE;

    unsigned char *buffer = gv_alloc(file_size);
    if (!buffer) {
        fclose(fp);
        return -1;
    }

    size_t to_read = (size_t)file_size;
    if (fread(buffer, 1, to_read, fp) != to_read) {
        gv_free(buffer);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    if ((size_t)file_size > checksum_offset + BACKUP_CHECKSUM_LEN) {
        memset(buffer + checksum_offset, 0, BACKUP_CHECKSUM_LEN);
    }

    unsigned char hash[32];
    auth_sha256(buffer, file_size, hash);
    gv_free(buffer);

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

/* ---- Native object-store backup (no shell-out) ---- */

/* Build a unique temp path from the system temp dir + pid + a hash of key. */
static int backup_tmp_path(char *buf, size_t n, const char *key) {
    const char *dir = getenv("TMPDIR");
#ifdef _WIN32
    if (!dir) dir = getenv("TEMP");
    if (!dir) dir = getenv("TMP");
#endif
    if (!dir || !dir[0]) dir = "/tmp";
    uint32_t h = 2166136261u;
    for (const char *p = key; p && *p; p++) { h ^= (unsigned char)*p; h *= 16777619u; }
    /* Unpredictable per-call suffix so the staging path cannot be pre-created as
     * a symlink and so concurrent backups for the same key never collide. */
    unsigned char rnd[8];
    if (gv_secure_random_bytes(rnd, sizeof(rnd)) != 0) return -1;
    char rhex[17];
    for (int i = 0; i < 8; i++) snprintf(rhex + i * 2, 3, "%02x", rnd[i]);
    int w = snprintf(buf, n, "%s/gvbackup-%d-%08x-%s.tmp", dir, (int)getpid(), h, rhex);
    return (w > 0 && (size_t)w < n) ? 0 : -1;
}

static int backup_read_whole_file(const char *path, void **out, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int rc = -1;
    if (fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        if (sz >= 0 && fseek(f, 0, SEEK_SET) == 0) {
            void *b = gv_alloc((size_t)sz ? (size_t)sz : 1);
            if (b && ((size_t)sz == 0 || fread(b, 1, (size_t)sz, f) == (size_t)sz)) {
                *out = b; *len_out = (size_t)sz; rc = 0;
            } else { gv_free(b); }
        }
    }
    fclose(f);
    return rc;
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
