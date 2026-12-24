#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "storage/database.h"
#include "storage/backup.h"
#include "storage/backup_sink.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

static int captured = 0;
static char cap_obj[256];
static int my_put(void *ctx, const char *obj, const char *path) {
    (void)ctx; captured = 1; snprintf(cap_obj, sizeof cap_obj, "%s", obj);
    return gv_test_file_size(path) > 0 ? 0 : 1;
}

/** @brief Keeps the file name of the last two local copies, newest first. */
static int name_put(void *ctx, const char *obj, const char *path) {
    (void)obj;
    char (*names)[256] = (char (*)[256])ctx;
    memcpy(names[1], names[0], sizeof(names[0]));
    snprintf(names[0], sizeof(names[0]), "%s", strrchr(path, '/') + 1);
    return 0;
}

#ifndef _WIN32
/** @brief Succeeds when no other user can reach, or swap, the file at @p path. */
static int private_put(void *ctx, const char *obj, const char *path) {
    (void)obj;
    char *dir = (char *)ctx;
    struct stat st;
    snprintf(dir, 256, "%s", path);
    *strrchr(dir, '/') = '\0';
    return stat(dir, &st) == 0 && st.st_uid == geteuid() && (st.st_mode & 077) == 0 ? 0 : 1;
}

static int failing_put(void *ctx, const char *obj, const char *path) {
    (void)private_put(ctx, obj, path);
    return 1;
}
#endif

int main(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_HNSW);
    float v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 100; i++) { int _r = db_add_vector(db, v, 8); (void)_r; }

    GV_BackupResult *r = backup_create(db, "/tmp/gv_vok.gvbak", NULL, NULL, NULL);
    ASSERT(r && r->success, "backup with default verify_after passes");
    if (r) backup_result_free(r);

    GV_BackupSink sink = { my_put, NULL };
    ASSERT(db_backup_to_sink(db, "snap/2026.gvbak", NULL, &sink) == 0, "backup_to_sink ok");
    ASSERT(captured && strcmp(cap_obj, "snap/2026.gvbak") == 0, "sink saw the object name");

    GV_BackupSink csink = { gv_backup_command_put, (void *)"cp %f /tmp/gv_out_%o" };
    ASSERT(db_backup_to_sink(db, "cloud.bak", NULL, &csink) == 0, "command sink uploads");

    char names[2][256] = {"", ""};
    GV_BackupSink nsink = { name_put, names };
    ASSERT(db_backup_to_sink(db, "o", NULL, &nsink) == 0 && db_backup_to_sink(db, "o", NULL, &nsink) == 0, "two backups");
    ASSERT(strcmp(names[0], names[1]) != 0, "copied into one directory they do not overwrite each other");

#ifndef _WIN32
    char dir[256];
    GV_BackupSink psink = { private_put, dir };
    ASSERT(db_backup_to_sink(db, "o", NULL, &psink) == 0, "the local copy is in a directory of our own");
    ASSERT(access(dir, F_OK) != 0, "which is gone afterwards");
    GV_BackupSink fsink = { failing_put, dir };
    ASSERT(db_backup_to_sink(db, "o", NULL, &fsink) == -1, "failed upload is reported");
    ASSERT(access(dir, F_OK) != 0, "and leaves nothing behind");
#endif

    ASSERT(gv_backup_command_put((void *)"echo %o", "a;rm -rf x", "/tmp/x") != 0, "injection rejected");

    ASSERT(db_backup_to_sink(NULL, "o", NULL, &sink) == -1, "null db -> -1");
    ASSERT(db_backup_to_sink(db, "o", NULL, NULL) == -1, "null sink -> -1");

    db_close(db);
    remove("/tmp/gv_vok.gvbak"); remove("/tmp/gv_out_cloud.bak");
    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL BACKUP-SINK TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
