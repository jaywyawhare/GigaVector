#ifndef GIGAVECTOR_GV_FILE_LOCK_H
#define GIGAVECTOR_GV_FILE_LOCK_H

/**
 * @file file_lock.h
 * @brief Exclusive advisory lock on a lock file, across threads and processes.
 */

#include <errno.h>
#include <fcntl.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

/** @brief Create @p path if needed and lock it, waiting when @p wait; the fd to pass to gv_file_unlock, or -1. */
static inline int gv_file_lock(const char *path, int wait) {
#ifdef _WIN32
    int fd = _open(path, _O_RDWR | _O_CREAT | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) return -1;
    OVERLAPPED ov = {0};
    DWORD flags = LOCKFILE_EXCLUSIVE_LOCK | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY);
    if (LockFileEx((HANDLE)_get_osfhandle(fd), flags, 0, 1, 0, &ov)) return fd;
    _close(fd);
    return -1;
#else
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    int rc;
    do rc = flock(fd, LOCK_EX | (wait ? 0 : LOCK_NB)); while (rc != 0 && errno == EINTR);
    if (rc == 0) return fd;
    close(fd);
    return -1;
#endif
}

/** @brief Release a lock from gv_file_lock. */
static inline void gv_file_unlock(int fd) {
#ifdef _WIN32
    OVERLAPPED ov = {0};
    UnlockFileEx((HANDLE)_get_osfhandle(fd), 0, 1, 0, &ov);
    _close(fd);
#else
    close(fd);
#endif
}

#endif
