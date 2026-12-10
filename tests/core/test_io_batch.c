#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <pthread.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include "core/io_batch.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define FILE_BYTES 65536u

static char g_path[512];

/** Byte at file offset i: a pattern that differs between nearby offsets. */
static unsigned char pattern(size_t i) {
    return (unsigned char)((i * 131u + (i >> 8)) & 0xFF);
}

static int make_file(void) {
    gv_test_make_temp_path(g_path, sizeof(g_path), "gv_io_batch", ".bin");
    FILE *f = fopen(g_path, "wb");
    if (!f) return -1;
    for (size_t i = 0; i < FILE_BYTES; i++) fputc(pattern(i), f);
    fclose(f);
    return 0;
}

static int check_range(const unsigned char *buf, uint64_t off, size_t len) {
    for (size_t i = 0; i < len; i++)
        if (buf[i] != pattern((size_t)off + i)) return 0;
    return 1;
}

static int test_io_batch_single(void) {
    int fd = open(g_path, O_RDONLY);
    ASSERT(fd >= 0, "open");
    unsigned char buf[300];
    GV_IoRead r = { fd, buf, sizeof(buf), 4097, 0 };
    ASSERT(gv_io_read_batch(&r, 1) == 0, "single read succeeds");
    ASSERT(r.res == (long long)sizeof(buf), "single read is complete");
    ASSERT(check_range(buf, 4097, sizeof(buf)), "single read returns the right bytes");
    close(fd);
    return 0;
}

static int test_io_batch_many(void) {
    int fd = open(g_path, O_RDONLY);
    ASSERT(fd >= 0, "open");
    enum { N = 64, LEN = 512 };
    unsigned char *bufs = (unsigned char *)malloc((size_t)N * LEN);
    ASSERT(bufs != NULL, "alloc");
    GV_IoRead reqs[N];
    for (size_t i = 0; i < N; i++) {
        uint64_t off = (uint64_t)((i * 7919u) % (FILE_BYTES - LEN));
        reqs[i] = (GV_IoRead){ fd, bufs + i * LEN, LEN, off, 0 };
    }
    ASSERT(gv_io_read_batch(reqs, N) == 0, "batched reads succeed");
    for (size_t i = 0; i < N; i++) {
        ASSERT(reqs[i].res == LEN, "every batched read is complete");
        ASSERT(check_range(reqs[i].buf, reqs[i].off, LEN), "every batched read has its own bytes");
    }
    free(bufs);
    close(fd);
    return 0;
}

static int test_io_batch_eof(void) {
    int fd = open(g_path, O_RDONLY);
    ASSERT(fd >= 0, "open");
    unsigned char a[256], b[256], c[64];
    GV_IoRead reqs[3] = {
        { fd, a, sizeof(a), FILE_BYTES - 100, 0 },
        { fd, b, sizeof(b), FILE_BYTES + 4096, 0 },
        { fd, c, sizeof(c), 0, 0 },
    };
    ASSERT(gv_io_read_batch(reqs, 3) == 0, "reads at and past EOF are not errors");
    ASSERT(reqs[0].res == 100, "a read straddling EOF is short");
    ASSERT(check_range(a, FILE_BYTES - 100, 100), "the short read has the tail bytes");
    ASSERT(reqs[1].res == 0, "a read past EOF returns 0 bytes");
    ASSERT(reqs[2].res == (long long)sizeof(c) && check_range(c, 0, sizeof(c)), "other reads unaffected");
    close(fd);
    return 0;
}

static int test_io_batch_bad_fd(void) {
    unsigned char buf[16];
    GV_IoRead reqs[2] = { { -1, buf, sizeof(buf), 0, 0 }, { -1, buf, sizeof(buf), 0, 0 } };
    ASSERT(gv_io_read_batch(reqs, 2) == -1, "a bad fd fails the batch");
    ASSERT(reqs[0].res < 0 && reqs[1].res < 0, "each failed request carries -errno");
    ASSERT(gv_io_read_batch(NULL, 0) == 0, "an empty batch is a no-op");
    return 0;
}

static void *thread_batches(void *arg) {
    int *ok = (int *)arg;
    *ok = test_io_batch_many() == 0 && test_io_batch_eof() == 0;
    return NULL;
}

static int test_io_batch_threads(void) {
    enum { T = 6 };
    pthread_t th[T];
    int ok[T];
    for (int i = 0; i < T; i++) ASSERT(pthread_create(&th[i], NULL, thread_batches, &ok[i]) == 0, "spawn");
    for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < T; i++) ASSERT(ok[i], "concurrent batches all correct");
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    if (make_file() != 0) {
        fprintf(stderr, "FAIL: could not create the test file\n");
        return 1;
    }
    printf("io_uring batches: %s\n", gv_io_batch_async() ? "yes" : "no (pread fallback)");
    TestCase tests[] = {
        {"Testing io batch single read...", test_io_batch_single},
        {"Testing io batch many reads...", test_io_batch_many},
        {"Testing io batch EOF handling...", test_io_batch_eof},
        {"Testing io batch bad fd...", test_io_batch_bad_fd},
        {"Testing io batch across threads...", test_io_batch_threads},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) {
            passed++;
        } else {
            fprintf(stderr, "  in: %s\n", tests[i].name);
        }
    }
    remove(g_path);
    return passed == n ? 0 : 1;
}
