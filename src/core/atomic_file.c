#include "core/atomic_file.h"
#include "core/compat.h"

#include <stdatomic.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>
#include <process.h>
#endif

static atomic_uint g_atomic_seq;

/** @brief fsync the stream's file descriptor. */
static int atomic_sync(FILE *fp) {
#ifndef _WIN32
    return fsync(fileno(fp));
#else
    return _commit(_fileno(fp));
#endif
}

FILE *gv_atomic_open(GV_AtomicFile *af, const char *path) {
    if (!af || !path || !*path) return NULL;
    af->fp = NULL;
    size_t len = strlen(path);
    if (len >= sizeof(af->path)) return NULL;
    memcpy(af->path, path, len + 1);
    unsigned seq = atomic_fetch_add(&g_atomic_seq, 1u);
    int n = snprintf(af->tmp_path, sizeof(af->tmp_path), "%s.%d.%u.tmp", path,
                     (int)getpid(), seq);
    if (n < 0 || (size_t)n >= sizeof(af->tmp_path)) return NULL;
    af->fp = fopen(af->tmp_path, "wb");
    return af->fp;
}

void gv_atomic_abort(GV_AtomicFile *af) {
    if (!af) return;
    if (af->fp) {
        fclose(af->fp);
        af->fp = NULL;
    }
    remove(af->tmp_path);
}

int gv_atomic_commit(GV_AtomicFile *af, int ok) {
    if (!af || !af->fp) return -1;
    int bad = !ok || ferror(af->fp);
    if (!bad) bad = fflush(af->fp) != 0;
    if (!bad) bad = atomic_sync(af->fp) != 0;
    if (fclose(af->fp) != 0) bad = 1;
    af->fp = NULL;
    if (bad || gv_rename_replace(af->tmp_path, af->path) != 0) {
        remove(af->tmp_path);
        return -1;
    }
    return gv_fsync_parent_dir(af->path) == 0 ? 0 : -1;
}

int gv_atomic_write_file(const char *path, const void *data, size_t size) {
    GV_AtomicFile af;
    if (!gv_atomic_open(&af, path)) return -1;
    int ok = size == 0 || fwrite(data, 1, size, af.fp) == size;
    return gv_atomic_commit(&af, ok);
}
