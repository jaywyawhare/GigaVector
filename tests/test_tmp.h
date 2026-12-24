#ifndef GV_TEST_TMP_H
#define GV_TEST_TMP_H

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

/** @brief 1 where snapshots are mapped, so that damage can surface after the open. */
#ifdef _WIN32
#define GV_TEST_MAPS_FILES 0
#else
#define GV_TEST_MAPS_FILES 1
#endif

static inline const char *gv_test_tmp_root(void) {
    const char *root = getenv("TMPDIR");
    if (!root || !*root) root = getenv("TEMP");
    if (!root || !*root) root = getenv("TMP");
    if (!root || !*root) root = "/tmp";
    return root;
}

static inline unsigned long gv_test_pid(void) {
#ifdef _WIN32
    return (unsigned long)_getpid();
#else
    return (unsigned long)getpid();
#endif
}

static inline int gv_test_make_temp_path(char *buf, size_t size,
                                         const char *stem, const char *suffix) {
    int n = snprintf(buf, size, "%s/%s_%lu%s",
                     gv_test_tmp_root(), stem, gv_test_pid(), suffix ? suffix : "");
    return (n < 0 || (size_t)n >= size) ? -1 : 0;
}

static inline int gv_test_mkdir(const char *path) {
#ifdef _WIN32
    if (_mkdir(path) == 0 || errno == EEXIST) return 0;
#else
    if (mkdir(path, 0700) == 0 || errno == EEXIST) return 0;
#endif
    return -1;
}

static inline int gv_test_mkdtemp(char *buf, size_t size, const char *stem) {
    static unsigned seq;
    seq++;
    int n = snprintf(buf, size, "%s/%s_%lu_%u",
                     gv_test_tmp_root(), stem, gv_test_pid(), seq);
    if (n < 0 || (size_t)n >= size) return -1;
    return gv_test_mkdir(buf);
}

static inline int gv_test_mkstemp(char *buf, size_t size, const char *stem) {
    static unsigned seq;
    seq++;
    int n = snprintf(buf, size, "%s/%s_%lu_%u",
                     gv_test_tmp_root(), stem, gv_test_pid(), seq);
    if (n < 0 || (size_t)n >= size) return -1;
#ifdef _WIN32
    return _open(buf, _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    return open(buf, O_RDWR | O_CREAT | O_EXCL, 0600);
#endif
}

/** @brief Remove a file or directory tree, ignoring paths that are already gone. */
#ifdef _WIN32
#include <windows.h>
static inline int gv_test_rmrf(const char *path) {
    if (path == NULL || !*path) return 0;

    DWORD attr = GetFileAttributesA(path);
    if (attr == INVALID_FILE_ATTRIBUTES) return 0;
    if (!(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        return DeleteFileA(path) ? 0 : -1;
    }

    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*", path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    int rc = 0;
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0)
                continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s\\%s", path, fd.cFileName);
            if (gv_test_rmrf(child) != 0) rc = -1;
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    if (!RemoveDirectoryA(path)) rc = -1;
    return rc;
}
#else
#include <dirent.h>
static inline int gv_test_rmrf(const char *path) {
    if (path == NULL || !*path) return 0;

    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (!S_ISDIR(st.st_mode)) {
        return unlink(path);
    }

    DIR *d = opendir(path);
    int rc = 0;
    if (d != NULL) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
                continue;
            char child[1024];
            int n = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            if (n < 0 || (size_t)n >= sizeof(child)) { rc = -1; continue; }
            if (gv_test_rmrf(child) != 0) rc = -1;
        }
        closedir(d);
    }
    if (rmdir(path) != 0) rc = -1;
    return rc;
}
#endif

/** @brief Set environment variable @p key to @p value, replacing any existing value. */
static inline int gv_test_setenv(const char *key, const char *value) {
#ifdef _WIN32
    return _putenv_s(key, value);
#else
    return setenv(key, value, 1);
#endif
}

/** @brief Remove environment variable @p key. */
static inline int gv_test_unsetenv(const char *key) {
#ifdef _WIN32
    return _putenv_s(key, "");
#else
    return unsetenv(key);
#endif
}

/** @brief Value of @p name in ./.env, else in the environment, NULL when empty; valid until the next call. */
static inline const char *gv_test_env_key(const char *name) {
    static char value[1024];
    char line[2048];
    size_t key_len = strlen(name);
    FILE *f = fopen(".env", "r");
    value[0] = '\0';
    while (f && !value[0] && fgets(line, sizeof(line), f)) {
        if (strncmp(line, name, key_len) != 0 || line[key_len] != '=') continue;
        char *v = line + key_len + 1;
        size_t len = strcspn(v, "\n");
        if (len >= 2 && (v[0] == '"' || v[0] == '\'') && v[len - 1] == v[0]) {
            v++;
            len -= 2;
        }
        if (len >= sizeof(value)) continue;
        memcpy(value, v, len);
        value[len] = '\0';
    }
    if (f) fclose(f);
    if (value[0]) return value;
    const char *env = getenv(name);
    return env && *env ? env : NULL;
}

/** @brief Read-only stream over @p len bytes of @p buf that cannot be memory-mapped where mapping exists. */
static inline FILE *gv_test_memstream(const void *buf, size_t len) {
#ifdef _WIN32
    FILE *f = tmpfile();
    if (f && (fwrite(buf, 1, len, f) != len || fseek(f, 0, SEEK_SET) != 0)) {
        fclose(f);
        f = NULL;
    }
    return f;
#else
    return fmemopen((void *)buf, len, "rb");
#endif
}

/** @brief 1 when @p path can be opened for reading. */
static inline int gv_test_file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

/** @brief Size of @p path in bytes, -1 when it cannot be opened. */
static inline long gv_test_file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    fclose(f);
    return n;
}

/** @brief Whole content of @p path in a malloc'd buffer with its size in @p len, NULL on failure. */
static inline unsigned char *gv_test_read_file(const char *path, size_t *len) {
    long n = gv_test_file_size(path);
    FILE *f = n >= 0 ? fopen(path, "rb") : NULL;
    unsigned char *buf = f ? (unsigned char *)malloc((size_t)n + 1) : NULL;
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    if (f) fclose(f);
    *len = buf ? (size_t)n : 0;
    return buf;
}

/** @brief Replace the content of @p path with @p len bytes; 0 on success. */
static inline int gv_test_write_file(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = len == 0 || fwrite(data, 1, len, f) == len;
    return fclose(f) == 0 && ok ? 0 : -1;
}

/** @brief Copy the file @p src over @p dst; 0 on success. */
static inline int gv_test_copy_file(const char *src, const char *dst) {
    size_t len;
    unsigned char *buf = gv_test_read_file(src, &len);
    int rc = buf ? gv_test_write_file(dst, buf, len) : -1;
    free(buf);
    return rc;
}

/** @brief XOR the byte at offset @p at of @p path (from the end when negative) with @p mask; 0 on success. */
static inline int gv_test_flip_byte(const char *path, long at, int mask) {
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
    int whence = at < 0 ? SEEK_END : SEEK_SET;
    int c = fseek(f, at, whence) == 0 ? fgetc(f) : EOF;
    int ok = c != EOF && fseek(f, at, whence) == 0 && fputc(c ^ mask, f) != EOF;
    return fclose(f) == 0 && ok ? 0 : -1;
}

/** @brief Next value of the 64-bit xorshift state @p s. */
static inline uint64_t gv_test_xorshift64(uint64_t *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

/**
 * @brief The @p k rows nearest to @p q among the @p n at @p rows, by a full scan.
 * @param best Squared Euclidean distances, ascending; INFINITY past the last row.
 * @param ids  Row numbers in the same order, or NULL.
 */
static inline void gv_test_nearest_l2(const float *rows, size_t n, size_t dim, const float *q, size_t k, float *best,
                                      size_t *ids) {
    for (size_t j = 0; j < k; ++j) best[j] = INFINITY;
    for (size_t i = 0; i < n; ++i) {
        float d = 0.0f;
        for (size_t j = 0; j < dim; ++j) d += (rows[i * dim + j] - q[j]) * (rows[i * dim + j] - q[j]);
        if (d >= best[k - 1]) continue;
        size_t at = k - 1;
        for (; at > 0 && best[at - 1] > d; --at) {
            best[at] = best[at - 1];
            if (ids) ids[at] = ids[at - 1];
        }
        best[at] = d;
        if (ids) ids[at] = i;
    }
}

#ifndef _WIN32
/** @brief Make writes past @p max bytes of any file fail, as on a full disk; a negative @p max lifts the limit. 0 on success. */
static inline int gv_test_cap_file_size(long max) {
    struct rlimit rl;
    if (signal(SIGXFSZ, SIG_IGN) == SIG_ERR || getrlimit(RLIMIT_FSIZE, &rl) != 0) return -1;
    rl.rlim_cur = max < 0 ? rl.rlim_max : (rlim_t)max;
    return setrlimit(RLIMIT_FSIZE, &rl);
}

/** @brief A loopback TCP port that was free a moment ago, -1 on failure. */
static inline int gv_test_pick_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    socklen_t len = sizeof(addr);
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (fd < 0) return -1;
    int ok = bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0 && getsockname(fd, (struct sockaddr *)&addr, &len) == 0;
    close(fd);
    return ok ? ntohs(addr.sin_port) : -1;
}
#endif

/** @brief Remove a database file and every sidecar the library writes next to it. */
static inline void gv_test_remove_db(const char *path) {
    static const char *const sidecars[] = {
        "", ".wal", ".wal.ckptgen", ".wal.repl", ".lock", ".ids", ".tmp",
        ".graph", ".gc", ".diskann", ".ivfdisk", ".manifest.json", ".wal.next", ".wal.links",
    };
    if (path == NULL || !*path) return;
    for (size_t i = 0; i < sizeof(sidecars) / sizeof(sidecars[0]); ++i) {
        char p[512];
        int n = snprintf(p, sizeof(p), "%s%s", path, sidecars[i]);
        if (n > 0 && (size_t)n < sizeof(p)) remove(p);
    }
    for (int gen = 0; gen < 64; ++gen) {
        char p[512];
        int n = snprintf(p, sizeof(p), "%s.wal.g%d", path, gen);
        if (n > 0 && (size_t)n < sizeof(p)) remove(p);
    }
}

#endif
