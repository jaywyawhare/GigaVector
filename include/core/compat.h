#ifndef GV_COMPAT_H
#define GV_COMPAT_H

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <process.h>
#include <stdint.h>

#include <unistd.h>
#include <sys/time.h>

#ifndef getpid
#define getpid() ((int)GetCurrentProcessId())
#endif

#ifndef strcasecmp
#define strcasecmp(a,b)    _stricmp((a),(b))
#endif
#ifndef strncasecmp
#define strncasecmp(a,b,n) _strnicmp((a),(b),(n))
#endif

#ifndef strtok_r
#define strtok_r(s,d,p) strtok_s((s),(d),(p))
#endif

#include <ctype.h>
#include <string.h>
static inline char *strcasestr(const char *haystack, const char *needle) {
    if (!*needle) return (char *)haystack;
    for (; *haystack; haystack++) {
        const char *h = haystack, *n = needle;
        while (*h && *n &&
               tolower((unsigned char)*h) == tolower((unsigned char)*n)) {
            h++;
            n++;
        }
        if (!*n) return (char *)haystack;
    }
    return NULL;
}

#ifndef _SSIZE_T_DEFINED
#define _SSIZE_T_DEFINED
typedef SSIZE_T ssize_t;
#endif

#include <stdio.h>
#include <stdlib.h>
#include "core/memory.h"
static inline ssize_t getline(char **lineptr, size_t *n, FILE *stream) {
    if (!lineptr || !n || !stream) return -1;
    if (!*lineptr || *n == 0) {
        size_t cap = 128;
        char *buf = (char *)gv_libc_realloc(*lineptr, cap);
        if (!buf) return -1;
        *lineptr = buf;
        *n = cap;
    }
    size_t len = 0;
    int c;
    while ((c = fgetc(stream)) != EOF) {
        if (len + 1 >= *n) {
            size_t cap = *n * 2;
            char *buf = (char *)gv_libc_realloc(*lineptr, cap);
            if (!buf) return -1;
            *lineptr = buf;
            *n = cap;
        }
        (*lineptr)[len++] = (char)c;
        if (c == '\n') break;
    }
    if (len == 0 && c == EOF) return -1;
    (*lineptr)[len] = '\0';
    return (ssize_t)len;
}

#include <sys/stat.h>
#ifndef S_ISDIR
#define S_ISDIR(m)  (((m) & _S_IFMT) == _S_IFDIR)
#endif
#ifndef S_ISREG
#define S_ISREG(m)  (((m) & _S_IFMT) == _S_IFREG)
#endif

#endif

#include <stdio.h>
#include <errno.h>
#ifdef _WIN32
/** Map a Win32 error code from a file operation to the nearest errno value. */
static inline int gv_win32_errno(DWORD err) {
    switch (err) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_INVALID_DRIVE:
        return ENOENT;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
    case ERROR_LOCK_VIOLATION:
        return EACCES;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS:
        return EEXIST;
    case ERROR_NOT_SAME_DEVICE:
        return EXDEV;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL:
        return ENOSPC;
    case ERROR_WRITE_PROTECT:
        return EROFS;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
        return ENOMEM;
    case ERROR_INVALID_NAME:
    case ERROR_INVALID_PARAMETER:
    case ERROR_BAD_PATHNAME:
        return EINVAL;
    case ERROR_FILENAME_EXCED_RANGE:
        return ENAMETOOLONG;
    case ERROR_DIR_NOT_EMPTY:
        return ENOTEMPTY;
    default:
        return EIO;
    }
}

/** Wait a moment and return 1 when attempt @p attempt failed with an error another process's open handle can cause. */
static inline int gv_win32_file_busy(int err, int attempt) {
    if (err != EACCES || attempt >= 20) return 0;
    Sleep(5);
    return 1;
}
#endif

/** Atomically replace @p dst with @p src (MoveFileEx on Windows); -1 with errno set on failure. */
static inline int gv_rename_replace(const char *src, const char *dst) {
#ifdef _WIN32
#ifdef GV_NO_DISK_FLUSH
    const DWORD through = 0;
#else
    const DWORD through = MOVEFILE_WRITE_THROUGH;
#endif
    int err = 0, attempt = 0;
    do {
        if (MoveFileExA(src, dst, MOVEFILE_REPLACE_EXISTING | through)) return 0;
        err = gv_win32_errno(GetLastError());
    } while (gv_win32_file_busy(err, attempt++));
    errno = err;
    return -1;
#else
    return rename(src, dst);
#endif
}

#ifndef _WIN32
#include <fcntl.h>
#include <string.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <errno.h>
/** Sources that define _POSIX_C_SOURCE do not get this from <fcntl.h>. */
#ifndef F_FULLFSYNC
#define F_FULLFSYNC 51
#endif

/** fsync and flush the drive's cache, which fsync alone leaves out on macOS; plain fsync where the file system cannot. */
static inline int gv_full_fsync_fd(int fd) {
    if (fcntl(fd, F_FULLFSYNC) != -1) return 0;
    return errno == ENOTSUP || errno == EOPNOTSUPP || errno == ENOTTY ? fsync(fd) : -1;
}
#endif

/** Force what was written to @p fd to stable storage; 0 on success. GV_NO_DISK_FLUSH builds, for tests only, skip it. */
static inline int gv_fsync_fd(int fd) {
#ifdef GV_NO_DISK_FLUSH
    (void)fd;
    return 0;
#elif defined(_WIN32)
    return _commit(fd);
#elif defined(__APPLE__)
    return gv_full_fsync_fd(fd);
#else
    return fsync(fd);
#endif
}

/** fsync the file behind @p f, whose stdio buffer the caller has flushed; 0 on success. */
static inline int gv_fsync_file(FILE *f) {
    return gv_fsync_fd(fileno(f));
}

/** fsync the directory holding @p path so a rename into it is durable; 0 on success or on Windows. */
static inline int gv_fsync_parent_dir(const char *path) {
#ifndef _WIN32
    const char *slash = strrchr(path, '/');
    char dir[4096];
    if (!slash) {
        dir[0] = '.';
        dir[1] = '\0';
    } else {
        size_t n = (size_t)(slash - path);
        if (n == 0) n = 1;
        if (n >= sizeof(dir)) return -1;
        memcpy(dir, path, n);
        dir[n] = '\0';
    }
#ifdef O_DIRECTORY
    int fd = open(dir, O_RDONLY | O_DIRECTORY);
#else
    int fd = open(dir, O_RDONLY);
#endif
    if (fd < 0) return -1;
    int rc = gv_fsync_fd(fd);
    close(fd);
    return rc;
#else
    (void)path;
    return 0;
#endif
}

static inline int gv_rand_r(unsigned int *seed) {
    *seed = *seed * 1103515245u + 12345u;
    return (int)((*seed >> 16) & 0x7FFF);
}

#ifndef _WIN32
#include <unistd.h>
#endif

/** Usable logical CPU count (affinity and cgroup quota aware, cached), always >= 1. */
long gv_get_cpu_count(void);

/** 1 where a backslash separates path components and ':' starts a drive or a stream. */
#ifdef _WIN32
#define GV_PATH_BACKSLASH 1
#else
#define GV_PATH_BACKSLASH 0
#endif

#define GV_NODISCARD __attribute__((warn_unused_result))

#endif
