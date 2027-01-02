/**
 * @file test_full_fsync.c
 * @brief Which system call a durable write makes, and what each of its errors leads to.
 *
 * The sync calls of the log code are replaced by fakes, so this does not show that data survives a real power cut.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>

#if defined(_WIN32) || defined(GV_NO_DISK_FLUSH)
int main(void) {
    printf("skipped: no sync calls to replace in this build\n");
    return 0;
}
#else
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

static int g_full, g_plain, g_full_errno, g_plain_errno;

static int fake_result(int err) {
    if (err == 0) return 0;
    errno = err;
    return -1;
}

static int fake_fsync(int fd) {
    (void)fd;
    g_plain++;
    return fake_result(g_plain_errno);
}

#ifdef __APPLE__
/** @brief Stands in for fcntl(), which the included sources may call for F_FULLFSYNC only. */
static inline int fake_fcntl(int fd, int cmd) {
    (void)fd;
    if (cmd == F_FULLFSYNC) {
        g_full++;
        return fake_result(g_full_errno);
    }
    fprintf(stderr, "unexpected fcntl command %d\n", cmd);
    return fake_result(EINVAL);
}
#define fcntl fake_fcntl
#endif

#define fsync fake_fsync
#define fdatasync fake_fsync
#include "../../src/storage/wal.c"
#include "../../src/features/gv_wal_codec.h"
#undef fsync
#undef fdatasync
#undef fcntl

#include "../test_tmp.h"

#define CHECK(c) do { if (!(c)) { \
    printf("FAIL %s:%d: %s (full %d, plain %d, errno %d)\n", __FILE__, __LINE__, #c, g_full, g_plain, errno); \
    return 1; } } while (0)

static void fake_reset(int full_errno, int plain_errno) {
    g_full = g_plain = 0;
    g_full_errno = full_errno;
    g_plain_errno = plain_errno;
    errno = 0;
}

#ifdef __APPLE__
static int test_helper(void) {
    static const int unsupported[] = {ENOTSUP, EOPNOTSUPP, ENOTTY};
    static const int real[] = {EIO, ENOSPC, EBADF, EINVAL, EROFS, EINTR};

    fake_reset(0, EIO);
    CHECK(gv_fsync_fd(3) == 0 && g_full == 1 && g_plain == 0);
    for (size_t i = 0; i < sizeof(unsupported) / sizeof(unsupported[0]); i++) {
        fake_reset(unsupported[i], 0);
        CHECK(gv_fsync_fd(3) == 0 && g_full == 1 && g_plain == 1);
        fake_reset(unsupported[i], EIO);
        CHECK(gv_fsync_fd(3) == -1 && errno == EIO && g_plain == 1);
    }
    for (size_t i = 0; i < sizeof(real) / sizeof(real[0]); i++) {
        fake_reset(real[i], 0);
        CHECK(gv_fsync_fd(3) == -1 && errno == real[i] && g_plain == 0);
    }
    fake_reset(0, EIO);
    CHECK(gv_fsync_parent_dir("./x") == 0 && g_full == 1 && g_plain == 0);
    return 0;
}
#else
static int test_helper(void) {
    fake_reset(0, 0);
    CHECK(gv_fsync_fd(3) == 0 && g_full == 0 && g_plain == 1);
    fake_reset(0, EIO);
    CHECK(gv_fsync_fd(3) == -1 && errno == EIO && g_plain == 1);
    return 0;
}
#endif

/** @brief 1 when the calls since the last reset were all of the kind that reaches the disk on this system. */
static int synced_fully(void) {
#ifdef __APPLE__
    return g_full > 0 && g_plain == 0;
#else
    return g_full == 0 && g_plain > 0;
#endif
}

static int test_log(const char *dir) {
    char path[512];
    const float v[4] = {1, 2, 3, 4};
    snprintf(path, sizeof(path), "%s/log", dir);

    fake_reset(0, 0);
    GV_WAL *wal = wal_open(path, 4, 0);
    CHECK(wal != NULL && synced_fully());
    fake_reset(0, 0);
    CHECK(wal_append_insert(wal, v, 4, NULL, NULL) == 0 && synced_fully() && g_full + g_plain == 1);

    fake_reset(EIO, EIO);
    CHECK(wal_append_insert(wal, v, 4, NULL, NULL) != 0 && wal_is_failed(wal));
    fake_reset(0, 0);
    CHECK(wal_append_insert(wal, v, 4, NULL, NULL) != 0);
    wal_close(wal);
    return 0;
}

static int test_graph_log(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/graph.wal", dir);
    FILE *f = gv_wal_open_append(path);
    CHECK(f != NULL);
    fake_reset(0, 0);
    CHECK(gv_wal_write_durable(f, "abc", 3, NULL, 0) == 0 && synced_fully() && g_full + g_plain == 1);
    fake_reset(EIO, EIO);
    CHECK(gv_wal_write_durable(f, "def", 3, NULL, 0) == -1);
    CHECK(fclose(f) == 0 && gv_test_file_size(path) == 3);
    return 0;
}

int main(void) {
    char dir[256];
    CHECK(gv_test_mkdtemp(dir, sizeof(dir), "gv_full_fsync") == 0);
    if (test_helper() != 0 || test_log(dir) != 0 || test_graph_log(dir) != 0) return 1;
    gv_test_rmrf(dir);
    printf("all sync call tests passed (fake sync calls; no power cut was tested)\n");
    return 0;
}
#endif
