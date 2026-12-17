#ifndef GIGAVECTOR_GV_ATOMIC_FILE_H
#define GIGAVECTOR_GV_ATOMIC_FILE_H

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file atomic_file.h
 * @brief Crash-safe file replacement: write a temp file, fsync, rename over the target, fsync the directory.
 */

/** In-progress atomic write; open with gv_atomic_open, finish with gv_atomic_commit or gv_atomic_abort. */
typedef struct {
    FILE *fp;            /**< Stream to write the new contents to. */
    char tmp_path[4096]; /**< Unique temp file next to the target. */
    char path[4096];     /**< Target path replaced on commit. */
} GV_AtomicFile;

/**
 * @brief Open a unique temp file next to @p path for writing.
 * @return The stream (also in @c af->fp), or NULL on failure.
 */
FILE *gv_atomic_open(GV_AtomicFile *af, const char *path);

/**
 * @brief Flush, fsync and close the temp file, rename it over the target and fsync the directory.
 * @param ok Pass 0 to abort instead (caller saw a write error); the temp file is removed.
 * @return 0 when the new contents are durable at the target, -1 otherwise (target untouched).
 */
int gv_atomic_commit(GV_AtomicFile *af, int ok);

/** @brief Close and remove the temp file without touching the target. */
void gv_atomic_abort(GV_AtomicFile *af);

/**
 * @brief Atomically replace @p path with @p size bytes from @p data.
 * @return 0 on success, -1 on failure (target untouched).
 */
int gv_atomic_write_file(const char *path, const void *data, size_t size);

#ifdef __cplusplus
}
#endif

#endif
