/*
 * vlog.c - WiscKey-style append-only value log with garbage collection.
 *
 * See include/storage/vlog.h for the on-disk layout and API contract.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sys/types.h>

#include "storage/vlog.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/compat.h"   /* gv_rename_replace (Windows-safe atomic publish) */

#if defined(_WIN32)
#include <windows.h>
#include <io.h>
#define vlog_fsync(f) _commit(_fileno(f))
#else
#include <unistd.h>
#define vlog_fsync(f) fsync(fileno(f))
#endif

#define VLOG_MAGIC       "GVVL"
#define VLOG_VERSION     1u
#define VLOG_HEADER_SIZE 16u
#define VLOG_RECHDR_SIZE 8u   /* [u32 length][u32 crc] */
/* Sanity cap on a single value to reject corrupt length fields (256 MiB). */
#define VLOG_MAX_VALUE   (256u * 1024u * 1024u)

struct GV_VLog {
    FILE       *fp;
    char       *path;
    uint64_t    write_pos;
    size_t      record_count;
    pthread_rwlock_t lock;
    pthread_mutex_t  append_mutex;
};

/** @brief Read exactly @p len bytes at @p off; 0 on success. */
static int vlog_pread_full(FILE *fp, void *buf, size_t len, uint64_t off) {
    unsigned char *p = (unsigned char *)buf;
    while (len > 0) {
#if defined(_WIN32)
        HANDLE h = (HANDLE)_get_osfhandle(_fileno(fp));
        if (h == INVALID_HANDLE_VALUE) return -1;
        OVERLAPPED ov = {0};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD chunk = len > 0x40000000u ? 0x40000000u : (DWORD)len;
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, &ov) || got == 0) return -1;
        size_t n = (size_t)got;
#else
        ssize_t r = pread(fileno(fp), p, len, (off_t)off);
        if (r <= 0) return -1;
        size_t n = (size_t)r;
#endif
        p += n;
        len -= n;
        off += n;
    }
    return 0;
}

/** @brief Write exactly @p len bytes at @p off; 0 on success. */
static int vlog_pwrite_full(FILE *fp, const void *buf, size_t len, uint64_t off) {
    const unsigned char *p = (const unsigned char *)buf;
    while (len > 0) {
#if defined(_WIN32)
        HANDLE h = (HANDLE)_get_osfhandle(_fileno(fp));
        if (h == INVALID_HANDLE_VALUE) return -1;
        OVERLAPPED ov = {0};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD chunk = len > 0x40000000u ? 0x40000000u : (DWORD)len;
        DWORD put = 0;
        if (!WriteFile(h, p, chunk, &put, &ov) || put == 0) return -1;
        size_t n = (size_t)put;
#else
        ssize_t r = pwrite(fileno(fp), p, len, (off_t)off);
        if (r <= 0) return -1;
        size_t n = (size_t)r;
#endif
        p += n;
        len -= n;
        off += n;
    }
    return 0;
}

static uint32_t vlog_crc(const void *data, size_t len) {
    uint32_t c = gv_crc32_init();
    c = gv_crc32_update(c, data, len);
    return gv_crc32_finish(c);
}

/* Write the 16-byte header at the start of a freshly created file. */
static int vlog_write_header(FILE *fp) {
    unsigned char hdr[VLOG_HEADER_SIZE];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, VLOG_MAGIC, 4);
    gv_put_u32(hdr + 4, VLOG_VERSION);
    if (fseek(fp, 0, SEEK_SET) != 0) return -1;
    if (fwrite(hdr, 1, VLOG_HEADER_SIZE, fp) != VLOG_HEADER_SIZE) return -1;
    return fflush(fp) == 0 ? 0 : -1;
}

/* Validate an existing file's header; returns 0 if valid. */
static int vlog_check_header(FILE *fp) {
    unsigned char hdr[VLOG_HEADER_SIZE];
    if (vlog_pread_full(fp, hdr, VLOG_HEADER_SIZE, 0) != 0) return -1;
    if (memcmp(hdr, VLOG_MAGIC, 4) != 0) return -1;
    if (gv_get_u32(hdr + 4) != VLOG_VERSION) return -1;
    return 0;
}

/** @brief Size of the file behind @p fp in bytes, or -1. */
static long long vlog_file_size(FILE *fp) {
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_END) != 0) return -1;
    return (long long)_ftelli64(fp);
#else
    if (fseeko(fp, 0, SEEK_END) != 0) return -1;
    return (long long)ftello(fp);
#endif
}

/** @brief Count leading records whose length and CRC check out; *valid_end_out = end of the last good one. */
static size_t vlog_scan_count(FILE *fp, uint64_t file_size, uint64_t *valid_end_out) {
    size_t count = 0;
    uint64_t pos = VLOG_HEADER_SIZE;
    unsigned char rh[VLOG_RECHDR_SIZE];
    unsigned char *buf = NULL;
    size_t buf_cap = 0;
    while (pos + VLOG_RECHDR_SIZE <= file_size) {
        if (vlog_pread_full(fp, rh, VLOG_RECHDR_SIZE, pos) != 0) break;
        uint32_t len = gv_get_u32(rh);
        uint32_t crc = gv_get_u32(rh + 4);
        if (len > VLOG_MAX_VALUE) break;
        uint64_t next = pos + VLOG_RECHDR_SIZE + len;
        if (next > file_size) break;
        if (len == 0) {
            if (crc != 0) break;
        } else {
            if (len > buf_cap) {
                unsigned char *nb = (unsigned char *)gv_realloc(buf, len);
                if (!nb) break;
                buf = nb;
                buf_cap = len;
            }
            if (vlog_pread_full(fp, buf, len, pos + VLOG_RECHDR_SIZE) != 0) break;
            if (vlog_crc(buf, len) != crc) break;
        }
        count++;
        pos = next;
    }
    gv_free(buf);
    if (valid_end_out) *valid_end_out = pos;
    return count;
}

GV_VLog *vlog_open(const char *path) {
    if (!path) return NULL;
    GV_VLog *vl = (GV_VLog *)gv_calloc(1, sizeof(GV_VLog));
    if (!vl) return NULL;
    vl->path = gv_dup_cstr(path);
    if (!vl->path) { gv_free(vl); return NULL; }

    FILE *fp = fopen(path, "r+b");
    if (fp) {
        long long sz = vlog_check_header(fp) == 0 ? vlog_file_size(fp) : -1;
        if (sz < 0) { fclose(fp); gv_free(vl->path); gv_free(vl); return NULL; }
        if (sz < (long long)VLOG_HEADER_SIZE) sz = VLOG_HEADER_SIZE;
        uint64_t valid_end = VLOG_HEADER_SIZE;
        vl->record_count = vlog_scan_count(fp, (uint64_t)sz, &valid_end);
        if (valid_end < (uint64_t)sz &&
            (ftruncate(fileno(fp), (off_t)valid_end) != 0 || vlog_fsync(fp) != 0)) {
            fclose(fp); gv_free(vl->path); gv_free(vl); return NULL;
        }
        vl->write_pos = valid_end;
    } else {
        fp = fopen(path, "w+b");
        if (!fp) { gv_free(vl->path); gv_free(vl); return NULL; }
        if (vlog_write_header(fp) != 0) { fclose(fp); gv_free(vl->path); gv_free(vl); return NULL; }
        vl->write_pos = VLOG_HEADER_SIZE;
        vl->record_count = 0;
    }
    vl->fp = fp;
    pthread_rwlock_init(&vl->lock, NULL);
    pthread_mutex_init(&vl->append_mutex, NULL);
    return vl;
}

int vlog_append(GV_VLog *vl, const void *value, size_t len, uint64_t *offset_out) {
    if (!vl || !offset_out || (len && !value) || len > VLOG_MAX_VALUE) return -1;
    unsigned char *rec = (unsigned char *)gv_alloc(VLOG_RECHDR_SIZE + len);
    if (!rec) return -1;
    gv_put_u32(rec, (uint32_t)len);
    gv_put_u32(rec + 4, len ? vlog_crc(value, len) : 0u);
    if (len) memcpy(rec + VLOG_RECHDR_SIZE, value, len);

    pthread_rwlock_rdlock(&vl->lock);
    pthread_mutex_lock(&vl->append_mutex);
    int rc = -1;
    uint64_t at = __atomic_load_n(&vl->write_pos, __ATOMIC_RELAXED);
    if (vl->fp && vlog_pwrite_full(vl->fp, rec, VLOG_RECHDR_SIZE + len, at) == 0) {
        *offset_out = at;
        vl->record_count++;
        __atomic_store_n(&vl->write_pos, at + VLOG_RECHDR_SIZE + len, __ATOMIC_RELEASE);
        rc = 0;
    }
    pthread_mutex_unlock(&vl->append_mutex);
    pthread_rwlock_unlock(&vl->lock);
    gv_free(rec);
    return rc;
}

/** @brief Read and CRC-check the record at @p offset bounded by @p end; caller holds the lock. */
static int vlog_read_record(GV_VLog *vl, uint64_t offset, uint64_t end, void **value_out,
                            uint32_t *len_out) {
    unsigned char rh[VLOG_RECHDR_SIZE];
    if (offset + VLOG_RECHDR_SIZE > end) return -1;
    if (vlog_pread_full(vl->fp, rh, VLOG_RECHDR_SIZE, offset) != 0) return -1;
    uint32_t len = gv_get_u32(rh);
    uint32_t crc = gv_get_u32(rh + 4);
    if (len > VLOG_MAX_VALUE || offset + VLOG_RECHDR_SIZE + len > end) return 1;
    void *buf = NULL;
    if (len) {
        buf = gv_alloc(len);
        if (!buf) return -1;
        if (vlog_pread_full(vl->fp, buf, len, offset + VLOG_RECHDR_SIZE) != 0 ||
            vlog_crc(buf, len) != crc) {
            gv_free(buf);
            return -1;
        }
    }
    *value_out = buf;
    *len_out = len;
    return 0;
}

int vlog_read(GV_VLog *vl, uint64_t offset, void **value_out, size_t *len_out) {
    if (!vl || !len_out || offset < VLOG_HEADER_SIZE) return -1;
    pthread_rwlock_rdlock(&vl->lock);
    void *buf = NULL;
    uint32_t len = 0;
    int rc = vl->fp ? vlog_read_record(vl, offset, __atomic_load_n(&vl->write_pos, __ATOMIC_ACQUIRE),
                                       &buf, &len) : -1;
    pthread_rwlock_unlock(&vl->lock);
    if (rc != 0) return -1;
    if (value_out) *value_out = buf; else gv_free(buf);
    *len_out = len;
    return 0;
}

int vlog_sync(GV_VLog *vl) {
    if (!vl) return -1;
    pthread_rwlock_rdlock(&vl->lock);
    int rc = (vl->fp && vlog_fsync(vl->fp) == 0) ? 0 : -1;
    pthread_rwlock_unlock(&vl->lock);
    return rc;
}

uint64_t vlog_size(const GV_VLog *vl) {
    return vl ? __atomic_load_n(&vl->write_pos, __ATOMIC_ACQUIRE) : 0;
}

size_t vlog_record_count(const GV_VLog *vl) { return vl ? vl->record_count : 0; }

int vlog_scan(GV_VLog *vl, GV_VLogScanFn cb, void *ctx) {
    if (!vl || !cb) return -1;
    pthread_rwlock_rdlock(&vl->lock);
    if (!vl->fp) { pthread_rwlock_unlock(&vl->lock); return -1; }
    uint64_t end = __atomic_load_n(&vl->write_pos, __ATOMIC_ACQUIRE);
    int result = 0;
    uint64_t pos = VLOG_HEADER_SIZE;
    while (pos + VLOG_RECHDR_SIZE <= end) {
        void *buf = NULL;
        uint32_t len = 0;
        int rc = vlog_read_record(vl, pos, end, &buf, &len);
        if (rc > 0) break;
        if (rc < 0) { result = -1; break; }
        int stop = cb(pos, buf, len, ctx);
        gv_free(buf);
        if (stop) { result = 1; break; }
        pos += VLOG_RECHDR_SIZE + len;
    }
    pthread_rwlock_unlock(&vl->lock);
    return result;
}

int vlog_gc(GV_VLog *vl, GV_VLogLiveFn live, void *ctx,
            uint64_t **old_offsets_out, uint64_t **new_offsets_out,
            size_t *n_remapped_out) {
    if (!vl || !live || !n_remapped_out) return -1;

    pthread_rwlock_wrlock(&vl->lock);
    if (!vl->fp) { pthread_rwlock_unlock(&vl->lock); return -1; }

    char *tmp_path = (char *)gv_alloc(strlen(vl->path) + 5);
    if (!tmp_path) { pthread_rwlock_unlock(&vl->lock); return -1; }
    sprintf(tmp_path, "%s.gc", vl->path);

    FILE *out = fopen(tmp_path, "w+b");
    if (!out) { gv_free(tmp_path); pthread_rwlock_unlock(&vl->lock); return -1; }
    if (vlog_write_header(out) != 0) { fclose(out); remove(tmp_path); gv_free(tmp_path); pthread_rwlock_unlock(&vl->lock); return -1; }

    uint64_t out_pos = VLOG_HEADER_SIZE;
    size_t cap = 0, n = 0;
    uint64_t *old_arr = NULL, *new_arr = NULL;
    size_t new_count = 0;
    int err = 0;

    uint64_t end = vl->write_pos;
    uint64_t pos = VLOG_HEADER_SIZE;
    unsigned char rh[VLOG_RECHDR_SIZE];
    while (pos + VLOG_RECHDR_SIZE <= end) {
        if (vlog_pread_full(vl->fp, rh, VLOG_RECHDR_SIZE, pos) != 0) { err = 1; break; }
        uint32_t len = gv_get_u32(rh);
        if (len > VLOG_MAX_VALUE || pos + VLOG_RECHDR_SIZE + len > end) break;

        if (live(pos, ctx)) {
            /* Copy the whole record (header + payload) verbatim to the new log. */
            unsigned char *buf = (unsigned char *)gv_alloc(VLOG_RECHDR_SIZE + len);
            if (!buf) { err = 1; break; }
            memcpy(buf, rh, VLOG_RECHDR_SIZE);
            if (len && vlog_pread_full(vl->fp, buf + VLOG_RECHDR_SIZE, len, pos + VLOG_RECHDR_SIZE) != 0) { gv_free(buf); err = 1; break; }
            if (fwrite(buf, 1, VLOG_RECHDR_SIZE + len, out) != VLOG_RECHDR_SIZE + len) { gv_free(buf); err = 1; break; }
            gv_free(buf);

            if (n == cap) {
                size_t ncap = cap ? cap * 2 : 16;
                uint64_t *o2 = (uint64_t *)gv_realloc(old_arr, ncap * sizeof(uint64_t));
                if (!o2) { err = 1; break; }
                old_arr = o2;
                uint64_t *n2 = (uint64_t *)gv_realloc(new_arr, ncap * sizeof(uint64_t));
                if (!n2) { err = 1; break; }
                new_arr = n2;
                cap = ncap;
            }
            old_arr[n] = pos;
            new_arr[n] = out_pos;
            n++;
            out_pos += VLOG_RECHDR_SIZE + len;
            new_count++;
        }
        pos += VLOG_RECHDR_SIZE + len;
    }

    if (err) {
        fclose(out); remove(tmp_path); gv_free(tmp_path);
        gv_free(old_arr); gv_free(new_arr);
        pthread_rwlock_unlock(&vl->lock);
        return -1;
    }

    /* Atomically swap the compacted file in for the old one. fsync the new file's
     * data before the rename so a crash can't leave a renamed-but-unflushed log
     * with zero/garbage records where preserved values should be. */
    if (fflush(out) != 0 || vlog_fsync(out) != 0) { fclose(out); remove(tmp_path); gv_free(tmp_path); gv_free(old_arr); gv_free(new_arr); pthread_rwlock_unlock(&vl->lock); return -1; }
    fclose(out);
    fclose(vl->fp);
    if (gv_rename_replace(tmp_path, vl->path) != 0) {
        remove(tmp_path); gv_free(tmp_path);
        /* Best effort: reopen the original so the handle stays usable. */
        vl->fp = fopen(vl->path, "r+b");
        gv_free(old_arr); gv_free(new_arr);
        pthread_rwlock_unlock(&vl->lock);
        return -1;
    }
    gv_free(tmp_path);
    (void)gv_fsync_parent_dir(vl->path);

    vl->fp = fopen(vl->path, "r+b");
    if (!vl->fp) { gv_free(old_arr); gv_free(new_arr); pthread_rwlock_unlock(&vl->lock); return -1; }
    __atomic_store_n(&vl->write_pos, out_pos, __ATOMIC_RELEASE);
    vl->record_count = new_count;

    pthread_rwlock_unlock(&vl->lock);

    if (old_offsets_out) *old_offsets_out = old_arr; else gv_free(old_arr);
    if (new_offsets_out) *new_offsets_out = new_arr; else gv_free(new_arr);
    *n_remapped_out = n;
    return 0;
}

void vlog_close(GV_VLog *vl) {
    if (!vl) return;
    pthread_rwlock_wrlock(&vl->lock);
    if (vl->fp) fclose(vl->fp);
    vl->fp = NULL;
    pthread_rwlock_unlock(&vl->lock);
    pthread_rwlock_destroy(&vl->lock);
    pthread_mutex_destroy(&vl->append_mutex);
    gv_free(vl->path);
    gv_free(vl);
}
