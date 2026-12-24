#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include "storage/backup.h"
#include "storage/database.h"
#include "security/crypto.h"
#include "storage/db_internal.h"
#include "storage/soa_storage.h"
#include "core/utils.h"
#include "../test_tmp.h"

#define main gvinspect_main
#include "../../tools/inspect_cli.c"
#undef main
#define main gvbackup_main
#define print_usage gvbackup_usage
#include "../../tools/backup_cli.c"
#undef main
#undef print_usage
#define main gvrestore_main
#define print_usage gvrestore_usage
#include "../../tools/restore_cli.c"
#undef main
#undef print_usage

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

    unsigned char ha[25], hb[25];
    FILE *fa = fopen(bakA, "rb"); ASSERT(fa != NULL, "open bakA");
    ASSERT(fread(ha, 1, 25, fa) == 25, "read bakA header"); fclose(fa);
    FILE *fb = fopen(bakB, "rb"); ASSERT(fb != NULL, "open bakB");
    ASSERT(fread(hb, 1, 25, fb) == 25, "read bakB header"); fclose(fb);
    ASSERT(memcmp(ha, "GVBKENC5", 8) == 0, "backup uses V5 (chunk-bound AEAD) magic");
    ASSERT(memcmp(ha + 8, hb + 8, 16) != 0, "per-backup salts differ for same passphrase");
    ASSERT(ha[24] == (unsigned char)crypto_preferred_aead(),
           "V4 AEAD tag matches crypto_preferred_aead()");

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

static int test_restore_overwrite_drops_stale_sidecars(void) {
    char dbp[512], bak[512], wal[600], ids[600], walcopy[600];
    ASSERT(gv_test_make_temp_path(dbp, sizeof(dbp), "gv_rst_ow", ".db") == 0, "db path");
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_rst_ow", ".bak") == 0, "bak path");
    snprintf(wal, sizeof(wal), "%s.wal", dbp);
    snprintf(ids, sizeof(ids), "%s.ids", dbp);
    snprintf(walcopy, sizeof(walcopy), "%s.walcopy", dbp);
    remove(dbp); remove(bak); remove(wal); remove(ids); remove(walcopy);

    GV_Database *old = db_open(dbp, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(old != NULL, "open old db");
    for (int i = 0; i < 5; i++) {
        float v[4] = {100.0f + (float)i, 0, 0, 0};
        ASSERT(db_add_vector(old, v, 4) == 0, "add old");
    }
    int had_wal = gv_test_copy_file(wal, walcopy) == 0;
    db_close(old);
    if (had_wal) ASSERT(gv_test_copy_file(walcopy, wal) == 0, "plant stale wal");
    ASSERT(gv_test_write_file(ids, "stale", 5) == 0, "plant ids");

    GV_Database *src = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(src != NULL, "open src");
    for (int i = 0; i < 2; i++) {
        float v[4] = {(float)i, 1, 0, 0};
        ASSERT(db_add_vector(src, v, 4) == 0, "add src");
    }
    GV_BackupResult *r = backup_create(src, bak, NULL, NULL, NULL);
    ASSERT(r && r->success, "backup src");
    backup_result_free(r);
    db_close(src);

    GV_RestoreOptions ro;
    restore_options_init(&ro);
    ro.overwrite = 1;
    r = backup_restore(bak, dbp, &ro, NULL, NULL);
    ASSERT(r && r->success, "restore over existing db");
    backup_result_free(r);
    ASSERT(!gv_test_file_exists(wal), "stale wal removed");
    ASSERT(!gv_test_file_exists(ids), "stale id map removed");

    GV_Database *db = db_open(dbp, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "reopen restored");
    ASSERT(database_count(db) == 2, "only restored rows present after reopen");
    const float *v0 = database_get_vector(db, 0);
    ASSERT(v0 && v0[0] == 0.0f && v0[1] == 1.0f, "restored row 0 intact");
    db_close(db);
    remove(dbp); remove(bak); remove(wal); remove(ids); remove(walcopy);
    return 0;
}

static int test_restore_rejects_short_backup(void) {
    char bak[512];
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_rst_short", ".bak") == 0, "bak path");
    remove(bak);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    for (int i = 0; i < 4; i++) {
        float v[4] = {(float)i, 0, 0, 1};
        ASSERT(db_add_vector(db, v, 4) == 0, "add");
    }
    GV_BackupOptions bo;
    backup_options_init(&bo);
    bo.include_metadata = 0;
    GV_BackupResult *r = backup_create(db, bak, &bo, NULL, NULL);
    ASSERT(r && r->success, "backup");
    backup_result_free(r);
    db_close(db);

    size_t n;
    unsigned char *buf = gv_test_read_file(bak, &n);
    ASSERT(buf && n > 160, "backup has header and vectors");
    ASSERT(gv_test_write_file(bak, buf, 117 + 40) == 0, "truncate inside vectors");
    free(buf);

    GV_RestoreOptions ro;
    restore_options_init(&ro);
    ro.verify_checksum = 0;
    GV_Database *out = NULL;
    r = backup_restore_to_db(bak, &ro, &out);
    ASSERT(r && !r->success && out == NULL, "short backup is rejected, not partially restored");
    backup_result_free(r);
    remove(bak);
    return 0;
}

static int test_restore_trains_ivf_index(void) {
    char bak[512];
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_rst_ivf", ".bak") == 0, "bak path");
    remove(bak);
    const size_t dim = 8, n = 100;
    float data[100 * 8];
    for (size_t i = 0; i < n * dim; i++) data[i] = (float)((i * 37u) % 101u) / 101.0f;
    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_IVFFLAT);
    ASSERT(db != NULL, "open ivfflat");
    ASSERT(db_ivfflat_train(db, data, n, dim) == 0, "train source");
    for (size_t i = 0; i < n; i++) ASSERT(db_add_vector(db, data + i * dim, dim) == 0, "add");
    GV_BackupResult *r = backup_create(db, bak, NULL, NULL, NULL);
    ASSERT(r && r->success, "backup ivfflat");
    backup_result_free(r);
    db_close(db);

    GV_Database *out = NULL;
    r = backup_restore_to_db(bak, NULL, &out);
    ASSERT(r && r->success && out, "restore trains the fresh ivf index");
    ASSERT(r->vectors_processed == n, "all vectors restored");
    backup_result_free(r);
    ASSERT(database_count(out) == n, "row count after restore");
    db_close(out);
    remove(bak);
    return 0;
}

typedef struct {
    GV_Database *db;
    int stop;
} BackupWriterCtx;

static void *backup_writer_thread(void *arg) {
    BackupWriterCtx *c = arg;
    float v[4] = {1, 2, 3, 4};
    size_t i = 0;
    while (!__atomic_load_n(&c->stop, __ATOMIC_ACQUIRE)) {
        v[0] = (float)i;
        if (db_add_vector(c->db, v, 4) != 0) break;
        if (i % 3 == 0) (void)db_delete_vector_by_index(c->db, i / 2);
        if (i % 50 == 49) (void)db_compact(c->db);
        i++;
    }
    return NULL;
}

static int test_backup_consistent_under_writes(void) {
    char bak[512];
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_bak_conc", ".bak") == 0, "bak path");
    remove(bak);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL, "open");
    BackupWriterCtx c = { db, 0 };
    pthread_t th;
    ASSERT(pthread_create(&th, NULL, backup_writer_thread, &c) == 0, "start writer");
    int ok = 1;
    for (int k = 0; k < 10 && ok; k++) {
        GV_BackupResult *r = backup_create(db, bak, NULL, NULL, NULL);
        ok = r && r->success;
        backup_result_free(r);
        if (!ok) break;
        GV_BackupResult *v = backup_verify(bak, NULL);
        ok = v && v->success;
        backup_result_free(v);
    }
    __atomic_store_n(&c.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th, NULL);
    db_close(db);
    remove(bak);
    ASSERT(ok, "every backup taken under concurrent writes verifies");
    return 0;
}

static int test_incremental_updates_deletes_encrypted(void) {
    char base[512], incr[512], merged[512];
    ASSERT(gv_test_make_temp_path(base, sizeof(base), "gv_inc_base", ".bak") == 0, "base path");
    ASSERT(gv_test_make_temp_path(incr, sizeof(incr), "gv_inc_incr", ".bak") == 0, "incr path");
    ASSERT(gv_test_make_temp_path(merged, sizeof(merged), "gv_inc_merged", ".bak") == 0, "merged path");
    remove(base); remove(incr); remove(merged);
    const char *key = "incremental passphrase";

    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    for (int i = 0; i < 4; i++) {
        float v[4] = {(float)i, 0, 0, 1};
        ASSERT(db_add_vector_with_metadata(db, v, 4, "tag", "orig") == 0, "add");
    }
    GV_BackupOptions bo;
    backup_options_init(&bo);
    bo.encryption_key = key;
    bo.compression = GV_BACKUP_COMPRESS_LZ4;
    GV_BackupResult *r = backup_create(db, base, &bo, NULL, NULL);
    ASSERT(r && r->success, "encrypted compressed base");
    backup_result_free(r);

    float upd[4] = {9, 9, 9, 9};
    ASSERT(db_update_vector(db, 0, upd, 4) == 0, "update slot 0");
    ASSERT(db_delete_vector_by_index(db, 2) == 0, "delete slot 2");
    const char *k[1] = {"tag"}, *val[1] = {"changed"};
    ASSERT(db_update_vector_metadata(db, 3, k, val, 1) == 0, "change metadata slot 3");
    float add[4] = {7, 0, 0, 1};
    ASSERT(db_add_vector_with_metadata(db, add, 4, "tag", "new") == 0, "append");

    r = backup_create_incremental(db, incr, base, &bo);
    ASSERT(r && r->success, "encrypted incremental");
    backup_result_free(r);
    db_close(db);

    FILE *f = fopen(incr, "rb");
    ASSERT(f != NULL, "open incr");
    char magic[8];
    ASSERT(fread(magic, 1, 8, f) == 8, "read incr magic");
    fclose(f);
    ASSERT(memcmp(magic, "GVBKENC5", 8) == 0, "incremental is encrypted");

    GV_RestoreOptions ro;
    restore_options_init(&ro);
    ro.decryption_key = key;
    GV_Database *out = NULL;
    r = backup_restore_to_db(incr, &ro, &out);
    ASSERT(r && !r->success && out == NULL, "incremental alone is not restorable");
    backup_result_free(r);

    const char *incs[1] = {incr};
    r = backup_merge(base, incs, 1, merged);
    ASSERT(r && !r->success, "merge without key fails on encrypted inputs");
    backup_result_free(r);
    r = backup_merge_with_key(base, incs, 1, merged, key);
    ASSERT(r && r->success, "merge with key");
    backup_result_free(r);

    r = backup_restore_to_db(merged, &ro, &out);
    ASSERT(r && r->success && out, "restore merged");
    ASSERT(r->metadata_complete, "metadata complete");
    backup_result_free(r);
    ASSERT(database_count(out) == 5, "slot count");
    ASSERT(database_is_deleted(out, 2) == 1, "delete carried by incremental");
    const float *v0 = database_get_vector(out, 0);
    ASSERT(v0 && v0[0] == 9.0f, "update carried by incremental");
    const char *t3 = metadata_get_direct(soa_storage_get_metadata(out->soa_storage, 3), "tag");
    ASSERT(t3 && strcmp(t3, "changed") == 0, "metadata change carried");
    const char *t4 = metadata_get_direct(soa_storage_get_metadata(out->soa_storage, 4), "tag");
    ASSERT(t4 && strcmp(t4, "new") == 0, "appended metadata carried");
    const char *t1 = metadata_get_direct(soa_storage_get_metadata(out->soa_storage, 1), "tag");
    ASSERT(t1 && strcmp(t1, "orig") == 0, "untouched metadata kept");
    db_close(out);
    remove(base); remove(incr); remove(merged);
    return 0;
}

static int test_compression_roundtrip_or_reject(void) {
    char bak[512];
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_bak_cmp", ".bak") == 0, "bak path");
    remove(bak);
    GV_Database *db = db_open(NULL, 16, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    for (int i = 0; i < 200; i++) {
        float v[16] = {0};
        v[i % 16] = 1.0f;
        ASSERT(db_add_vector(db, v, 16) == 0, "add");
    }
    GV_BackupOptions bo;
    backup_options_init(&bo);
    bo.compression = GV_BACKUP_COMPRESS_LZ4;
    GV_BackupResult *r = backup_create(db, bak, &bo, NULL, NULL);
    ASSERT(r && r->success, "lz backup");
    backup_result_free(r);
    db_close(db);
    long sz = gv_test_file_size(bak);
    ASSERT(sz > 0 && sz < 200 * 16 * 4, "compressed backup is smaller than raw vectors");
    GV_BackupHeader h;
    ASSERT(backup_read_header(bak, &h) == 0 && h.vector_count == 200, "header readable through wrapper");
    GV_Database *out = NULL;
    r = backup_restore_to_db(bak, NULL, &out);
    ASSERT(r && r->success && out && database_count(out) == 200, "restore compressed");
    backup_result_free(r);
    db_close(out);
    remove(bak);
    return 0;
}

/** @brief A V5 backup with a replayed trailing chunk must not restore. */
static int test_encrypted_backup_rejects_extra_chunk(void) {
    char srcdb[512], bak[512], restored[512];
    ASSERT(gv_test_make_temp_path(srcdb, sizeof(srcdb), "gv_encx_src", ".db") == 0, "src path");
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_encx", ".bak") == 0, "bak path");
    ASSERT(gv_test_make_temp_path(restored, sizeof(restored), "gv_encx_rst", ".db") == 0, "restore path");
    remove(srcdb); remove(bak); remove(restored);

    GV_Database *db = db_open(srcdb, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open source db");
    float v[4] = {1, 0, 0, 0};
    ASSERT(db_add_vector(db, v, 4) == 0, "add vector");
    GV_BackupOptions opts;
    backup_options_init(&opts);
    opts.encryption_key = "k";
    GV_BackupResult *r = backup_create(db, bak, &opts, NULL, NULL);
    ASSERT(r && r->success, "encrypted backup succeeds");
    backup_result_free(r);
    db_close(db);

    size_t len;
    unsigned char *buf = gv_test_read_file(bak, &len);
    ASSERT(buf && len > 29, "backup has a chunk");
    size_t first = 25 + 4 + ((size_t)buf[25] | (size_t)buf[26] << 8 | (size_t)buf[27] << 16 | (size_t)buf[28] << 24);
    ASSERT(first <= len, "first chunk fits");
    FILE *f = fopen(bak, "ab");
    ASSERT(f != NULL, "append backup");
    ASSERT(fwrite(buf + 25, 1, first - 25, f) == first - 25, "duplicate first chunk");
    fclose(f);
    free(buf);

    GV_RestoreOptions ropts;
    restore_options_init(&ropts);
    ropts.decryption_key = "k";
    ropts.overwrite = 1;
    GV_BackupResult *rr = backup_restore(bak, restored, &ropts, NULL, NULL);
    ASSERT(!rr || !rr->success, "restore rejects a replayed chunk");
    backup_result_free(rr);
    remove(srcdb); remove(bak); remove(restored);
    return 0;
}

/** @brief Exit code of "gvinspect <path> --verify [--json]". */
static int verify_exit(char *path, int json) {
    char *argv[] = {(char *)"gvinspect", path, (char *)"--verify", (char *)"--json", NULL};
    optind = 1;
    return gvinspect_main(json ? 4 : 3, argv);
}

static int test_inspect_verify_exit_code(void) {
    char bak[512], dbp[512], missing[512];
    ASSERT(gv_test_make_temp_path(bak, sizeof(bak), "gv_inspect", ".gvb") == 0 &&
           gv_test_make_temp_path(dbp, sizeof(dbp), "gv_inspect", ".gvdb") == 0 &&
           gv_test_make_temp_path(missing, sizeof(missing), "gv_inspect_missing", ".gvb") == 0, "temp paths");
    remove(missing);
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    float v[4] = {1, 2, 3, 4};
    ASSERT(db && db_add_vector(db, v, 4) == 0, "database");
    GV_BackupResult *r = backup_create(db, bak, NULL, NULL, NULL);
    ASSERT(r && r->success, "backup");
    backup_result_free(r);
    db_close(db);
    for (int json = 0; json < 2; ++json) {
        ASSERT(verify_exit(bak, json) == 0, "a good backup exits 0");
        ASSERT(verify_exit(missing, json) != 0, "a missing backup does not");
    }
    ASSERT(gv_test_flip_byte(bak, -1, 0x40) == 0 && gv_test_write_file(dbp, "junk", 4) == 0, "damage the backup");
    for (int json = 0; json < 2; ++json) {
        ASSERT(verify_exit(bak, json) != 0, "a damaged backup does not exit 0");
        ASSERT(verify_exit(dbp, json) != 0, "nor does a database that cannot be opened");
    }
    remove(bak);
    gv_test_remove_db(dbp);
    return 0;
}

/** @brief Exit code of "<tool> --source <from> --dest <to>". */
static int copy_exit(int (*tool)(int, char **), char *from, char *to) {
    char *argv[] = {(char *)"tool", (char *)"--source", from, (char *)"--dest", to, NULL};
    optind = 1;
    return tool(5, argv);
}

static int test_tools_open_database_files(void) {
    static const GV_IndexType types[] = {GV_INDEX_TYPE_KDTREE, GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_FLAT};
    char dir[256], src[512], bak[512], copy[512];
    for (int i = 0; i < 6; ++i) {
        ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_tools") == 0, "temp dir");
        snprintf(src, sizeof(src), "%s/src.gvdb", dir);
        snprintf(bak, sizeof(bak), "%s/src.gvb", dir);
        snprintf(copy, sizeof(copy), "%s/copy.gvdb", dir);
        ASSERT(verify_exit(src, 0) != 0 && copy_exit(gvbackup_main, src, bak) != 0, "a missing database fails");
        ASSERT(rmdir(dir) == 0 && gv_test_mkdir(dir) == 0, "and leaves no file behind");

        const float v[4] = {1, 2, 3, 4};
        GV_Database *db = db_open(src, 4, types[i / 2]);
        ASSERT(db != NULL && db_add_vector(db, v, 4) == 0, "database");
        ASSERT(i % 2 == 0 || db_save(db, NULL) == 0, "save");
        db_close(db);
        ASSERT(verify_exit(src, 0) == 0 && verify_exit(src, 1) == 0, "gvinspect opens the database");
        ASSERT(copy_exit(gvbackup_main, src, bak) == 0, "gvbackup opens the database");
        ASSERT(copy_exit(gvrestore_main, bak, copy) == 0, "gvrestore restores it");
        ASSERT(verify_exit(copy, 0) == 0, "gvinspect opens the restored database");
        db = db_open(copy, 0, GV_INDEX_TYPE_IVFPQ);
        ASSERT(db != NULL && db->index_type == types[i / 2] && db->dimension == 4 && db->count == 1, "same rows");
        db_close(db);
        gv_test_rmrf(dir);
    }
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing encrypted backup salt...",        test_encrypted_backup_salt},
        {"Testing encrypted extra chunk...",        test_encrypted_backup_rejects_extra_chunk},
        {"Testing tombstones survive merge...",     test_tombstones_survive_merge_restore},
        {"Testing restore drops stale sidecars...", test_restore_overwrite_drops_stale_sidecars},
        {"Testing short backup rejected...",        test_restore_rejects_short_backup},
        {"Testing restore trains ivf...",           test_restore_trains_ivf_index},
        {"Testing backup under writes...",          test_backup_consistent_under_writes},
        {"Testing incremental updates/deletes...",  test_incremental_updates_deletes_encrypted},
        {"Testing compressed backup...",            test_compression_roundtrip_or_reject},
        {"Testing backup options init...",          test_backup_options_init},
        {"Testing restore options init...",         test_restore_options_init},
        {"Testing compression string...",           test_compression_string},
        {"Testing result gv_free NULL...",             test_result_free_null},
        {"Testing backup create non-existent...",   test_backup_create_nonexistent},
        {"Testing read header non-existent...",     test_read_header_nonexistent},
        {"Testing verify non-existent...",          test_verify_nonexistent},
        {"Testing header struct...",                test_header_struct},
        {"Testing gvinspect exit code...",          test_inspect_verify_exit_code},
        {"Testing tools on database files...",      test_tools_open_database_files},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    cleanup_temp_files();
    return passed == n ? 0 : 1;
}
