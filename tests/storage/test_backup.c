#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "storage/backup.h"
#include "storage/database.h"
#include "security/crypto.h"
#include "storage/db_internal.h"
#include "storage/soa_storage.h"
#include "core/utils.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static char tmp_backup_path[512];
static char tmp_restore_path[512];
static char tmp_incr_path[512];
static char tmp_merged_path[512];
static char tmp_missing_db_path[512];
static char tmp_missing_bak_path[512];
static int tmp_paths_ready;

static int ensure_temp_paths(void) {
    if (tmp_paths_ready) {
        return 0;
    }
    if (gv_test_make_temp_path(tmp_backup_path, sizeof(tmp_backup_path),
                               "gv_test_backup", ".bak") != 0) {
        return -1;
    }
    if (gv_test_make_temp_path(tmp_restore_path, sizeof(tmp_restore_path),
                               "gv_test_restore", ".db") != 0) {
        return -1;
    }
    if (gv_test_make_temp_path(tmp_incr_path, sizeof(tmp_incr_path),
                               "gv_test_incr", ".bak") != 0) {
        return -1;
    }
    if (gv_test_make_temp_path(tmp_merged_path, sizeof(tmp_merged_path),
                               "gv_test_merged", ".bak") != 0) {
        return -1;
    }
    if (gv_test_make_temp_path(tmp_missing_db_path, sizeof(tmp_missing_db_path),
                               "gv_test_missing_db", ".db") != 0) {
        return -1;
    }
    if (gv_test_make_temp_path(tmp_missing_bak_path, sizeof(tmp_missing_bak_path),
                               "gv_test_missing_bak", ".bak") != 0) {
        return -1;
    }
    tmp_paths_ready = 1;
    return 0;
}

static void cleanup_temp_files(void) {
    if (!tmp_paths_ready) {
        return;
    }
    unlink(tmp_backup_path);
    unlink(tmp_restore_path);
    unlink(tmp_incr_path);
    unlink(tmp_merged_path);
    unlink(tmp_missing_db_path);
    unlink(tmp_missing_bak_path);
}

static int test_backup_options_init(void) {
    GV_BackupOptions opts;
    memset(&opts, 0xFF, sizeof(opts));
    backup_options_init(&opts);
    ASSERT(opts.compression == GV_BACKUP_COMPRESS_NONE, "default compression should be NONE");
    ASSERT(opts.include_wal == 1, "default include_wal should be 1");
    ASSERT(opts.include_metadata == 1, "default include_metadata should be 1");
    ASSERT(opts.verify_after == 1, "default verify_after should be 1");
    ASSERT(opts.encryption_key == NULL, "default encryption_key should be NULL");
    return 0;
}

static int test_restore_options_init(void) {
    GV_RestoreOptions opts;
    memset(&opts, 0xFF, sizeof(opts));
    restore_options_init(&opts);
    ASSERT(opts.overwrite == 0, "default overwrite should be 0");
    ASSERT(opts.verify_checksum == 1, "default verify_checksum should be 1");
    ASSERT(opts.decryption_key == NULL, "default decryption_key should be NULL");
    return 0;
}

static int test_compression_string(void) {
    const char *s;

    s = backup_compression_string(GV_BACKUP_COMPRESS_NONE);
    ASSERT(s != NULL, "compression string for NONE should not be NULL");

    s = backup_compression_string(GV_BACKUP_COMPRESS_ZLIB);
    ASSERT(s != NULL, "compression string for ZLIB should not be NULL");

    s = backup_compression_string(GV_BACKUP_COMPRESS_LZ4);
    ASSERT(s != NULL, "compression string for LZ4 should not be NULL");

    return 0;
}

static int test_result_free_null(void) {
    backup_result_free(NULL);
    return 0;
}

static int test_backup_create_nonexistent(void) {
    cleanup_temp_files();
    ASSERT(ensure_temp_paths() == 0, "temp paths");
    GV_BackupOptions opts;
    backup_options_init(&opts);

    GV_BackupResult *result = backup_create_from_file(
        tmp_missing_db_path, tmp_backup_path, &opts, NULL, NULL);
    /* With a non-existent source, we expect either NULL or result->success == 0 */
    if (result != NULL) {
        ASSERT(result->success == 0, "backup of non-existent file should fail");
        backup_result_free(result);
    }
    cleanup_temp_files();
    return 0;
}

static int test_read_header_nonexistent(void) {
    ASSERT(ensure_temp_paths() == 0, "temp paths");
    GV_BackupHeader header;
    memset(&header, 0, sizeof(header));
    int rc = backup_read_header(tmp_missing_bak_path, &header);
    ASSERT(rc == -1, "read header on non-existent file should return -1");
    return 0;
}

static int test_verify_nonexistent(void) {
    ASSERT(ensure_temp_paths() == 0, "temp paths");
    GV_BackupResult *result = backup_verify(tmp_missing_bak_path, NULL);
    if (result != NULL) {
        ASSERT(result->success == 0, "verify non-existent backup should fail");
        backup_result_free(result);
    }
    return 0;
}

static int test_header_struct(void) {
    GV_BackupHeader header;
    memset(&header, 0, sizeof(header));

    header.version = GV_BACKUP_VERSION;
    ASSERT(header.version == GV_BACKUP_VERSION, "backup version matches current");
    ASSERT(header.version >= GV_BACKUP_VERSION_MIN, "backup version >= min supported");

    header.vector_count = 1000;
    header.dimension = 128;
    ASSERT(header.vector_count == 1000, "vector_count should be 1000");
    ASSERT(header.dimension == 128, "dimension should be 128");
    ASSERT(sizeof(header.checksum) == 65, "checksum buffer should be 65 bytes");

    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

/* Encrypted backup: V2 header, per-backup random salt, and a key round-trip. */
static int test_encrypted_backup_salt(void) {
    char srcdb[512], bakA[512], bakB[512], restored[512];
    ASSERT(gv_test_make_temp_path(srcdb, sizeof(srcdb), "gv_enc_src", ".db") == 0, "src path");
    ASSERT(gv_test_make_temp_path(bakA, sizeof(bakA), "gv_enc_a", ".bak") == 0, "bakA path");
    ASSERT(gv_test_make_temp_path(bakB, sizeof(bakB), "gv_enc_b", ".bak") == 0, "bakB path");
    ASSERT(gv_test_make_temp_path(restored, sizeof(restored), "gv_enc_rst", ".db") == 0, "restore path");
    remove(srcdb); remove(bakA); remove(bakB); remove(restored);

    GV_Database *db = db_open(srcdb, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open source db");
    float v[4] = {1, 0, 0, 0};
    { int _r = db_add_vector(db, v, 4); ASSERT(_r == 0, "add vector"); }

    GV_BackupOptions opts;
    backup_options_init(&opts);
    opts.encryption_key = "correct horse battery staple";

    GV_BackupResult *ra = backup_create(db, bakA, &opts, NULL, NULL);
    ASSERT(ra && ra->success, "encrypted backup A succeeds");
    backup_result_free(ra);
    GV_BackupResult *rb = backup_create(db, bakB, &opts, NULL, NULL);
    ASSERT(rb && rb->success, "encrypted backup B succeeds");
    backup_result_free(rb);
    db_close(db);

    /* Both backups carry the V4 magic (random salt + self-describing AEAD tag)
     * and a 16-byte salt that MUST differ, even though the passphrase is
     * identical. The byte after the salt is the AEAD tag (CBC=1 or GCM=2). */
    unsigned char ha[25], hb[25];
    FILE *fa = fopen(bakA, "rb"); ASSERT(fa != NULL, "open bakA");
    ASSERT(fread(ha, 1, 25, fa) == 25, "read bakA header"); fclose(fa);
    FILE *fb = fopen(bakB, "rb"); ASSERT(fb != NULL, "open bakB");
    ASSERT(fread(hb, 1, 25, fb) == 25, "read bakB header"); fclose(fb);
    ASSERT(memcmp(ha, "GVBKENC4", 8) == 0, "backup uses V4 (random-salt, self-describing AEAD) magic");
    ASSERT(memcmp(ha + 8, hb + 8, 16) != 0, "per-backup salts differ for same passphrase");
    /* The on-disk AEAD tag must equal this build's preferred AEAD: GCM when
     * OpenSSL is present, else CBC encrypt-then-MAC. Both restore below. */
    ASSERT(ha[24] == (unsigned char)crypto_preferred_aead(),
           "V4 AEAD tag matches crypto_preferred_aead()");

    /* Restore with the correct key round-trips the data. */
    GV_RestoreOptions ropts;
    restore_options_init(&ropts);
    ropts.decryption_key = "correct horse battery staple";
    ropts.overwrite = 1;
    GV_BackupResult *rr = backup_restore(bakA, restored, &ropts, NULL, NULL);
    ASSERT(rr && rr->success, "restore with correct key succeeds");
    backup_result_free(rr);

    GV_Database *db2 = db_open(restored, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "reopen restored db");
    GV_SearchResult res[1];
    int n = db_search(db2, v, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "restored vector searchable");
    gv_search_results_free(res, (size_t)(n > 0 ? n : 0));
    db_close(db2);

    remove(srcdb); remove(bakA); remove(bakB); remove(restored);
    return 0;
}

static int test_tombstones_survive_merge_restore(void) {
    char base[512], incr[512], merged[512];
    ASSERT(gv_test_make_temp_path(base, sizeof(base), "gv_tomb_base", ".bak") == 0, "base path");
    ASSERT(gv_test_make_temp_path(incr, sizeof(incr), "gv_tomb_incr", ".bak") == 0, "incr path");
    ASSERT(gv_test_make_temp_path(merged, sizeof(merged), "gv_tomb_merged", ".bak") == 0, "merged path");
    remove(base); remove(incr); remove(merged);

    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open db");
    for (int i = 0; i < 4; i++) {
        float v[4] = {(float)i, 0, 0, 1};
        ASSERT(db_add_vector_with_metadata(db, v, 4, "tag", i == 0 ? "first" : "other") == 0, "add");
    }
    ASSERT(db_delete_vector_by_index(db, 1) == 0, "delete slot 1");
    GV_BackupResult *r = backup_create(db, base, NULL, NULL, NULL);
    ASSERT(r && r->success, "full backup");
    backup_result_free(r);
    for (int i = 4; i < 6; i++) {
        float v[4] = {(float)i, 0, 0, 1};
        ASSERT(db_add_vector(db, v, 4) == 0, "add after base");
    }
    r = backup_create_incremental(db, incr, base, NULL);
    ASSERT(r && r->success, "incremental backup");
    backup_result_free(r);
    const char *incs[1] = {incr};
    r = backup_merge(base, incs, 1, merged);
    ASSERT(r && r->success, "merge");
    backup_result_free(r);
    db_close(db);

    GV_Database *out = NULL;
    r = backup_restore_to_db(merged, NULL, &out);
    ASSERT(r && r->success && out, "restore merged");
    ASSERT(r->metadata_complete, "metadata fully applied");
    backup_result_free(r);
    ASSERT(database_count(out) == 6, "all slots restored");
    ASSERT(database_live_count(out) == 5, "deleted slot not resurrected");
    ASSERT(database_is_deleted(out, 1) == 1, "slot 1 still deleted");
    const float *v5 = database_get_vector(out, 5);
    ASSERT(v5 && v5[0] == 5.0f && v5[3] == 1.0f, "incremental vector intact after merge");
    const char *tag = metadata_get_direct(soa_storage_get_metadata(out->soa_storage, 0), "tag");
    ASSERT(tag && strcmp(tag, "first") == 0, "base metadata kept");
    db_close(out);
    remove(base); remove(incr); remove(merged);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing encrypted backup salt...",        test_encrypted_backup_salt},
        {"Testing tombstones survive merge...",     test_tombstones_survive_merge_restore},
        {"Testing backup options init...",          test_backup_options_init},
        {"Testing restore options init...",         test_restore_options_init},
        {"Testing compression string...",           test_compression_string},
        {"Testing result gv_free NULL...",             test_result_free_null},
        {"Testing backup create non-existent...",   test_backup_create_nonexistent},
        {"Testing read header non-existent...",     test_read_header_nonexistent},
        {"Testing verify non-existent...",          test_verify_nonexistent},
        {"Testing header struct...",                test_header_struct},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    cleanup_temp_files();
    return passed == n ? 0 : 1;
}
