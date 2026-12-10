#ifndef GIGAVECTOR_GV_IO_BATCH_H
#define GIGAVECTOR_GV_IO_BATCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file io_batch.h
 * @brief Batched positional reads over io_uring, falling back to pread().
 */

/** One positional read of @c len bytes at @c off into @c buf. */
typedef struct {
    int fd;
    void *buf;
    size_t len;
    uint64_t off;
    long long res; /**< Out: bytes read (short only at end of file), or -errno. */
} GV_IoRead;

/**
 * @brief Run every read in @p reqs and wait for all of them.
 * @param reqs Requests; each one's @c res is filled in.
 * @param n Number of requests.
 * @return 0 when every request completed without an I/O error, -1 otherwise.
 */
int gv_io_read_batch(GV_IoRead *reqs, size_t n);

/** @brief 1 if batches on the calling thread go through io_uring, else 0. */
int gv_io_batch_async(void);

/**
 * @brief fsync the directory containing @p path so a rename into it is durable.
 * @param path File path inside the directory.
 * @return 0 on success or on Windows, -1 on failure.
 */
int gv_fsync_parent_dir(const char *path);

#ifdef __cplusplus
}
#endif

#endif
