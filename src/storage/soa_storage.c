#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <stdatomic.h>
#include <math.h>
#include <errno.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <pthread.h>
#include <unistd.h>
#endif
#include "storage/soa_storage.h"
#include "storage/soa_watch.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "search/distance.h"
#include "storage/db_internal.h"
#include "core/sim_time.h"

#define GV_SOA_SAVE_MAGIC 0x534F4153u
#define GV_SOA_PIN_CHUNK ((size_t)64 << 20)

#if !defined(_WIN32) && defined(MADV_POPULATE_WRITE)
typedef struct {
    pthread_t thread;
    char *base;
    size_t len;
    _Atomic int stop;
} SoAPinner;

/** @brief Break copy-on-write over the mapping chunk by chunk so reclaim cannot drop the vectors. */
static void *soa_pin_run(void *arg) {
    SoAPinner *p = (SoAPinner *)arg;
    for (size_t at = 0; at < p->len && !atomic_load_explicit(&p->stop, memory_order_relaxed); at += GV_SOA_PIN_CHUNK) {
        size_t n = p->len - at < GV_SOA_PIN_CHUNK ? p->len - at : GV_SOA_PIN_CHUNK;
        if (madvise(p->base + at, n, MADV_POPULATE_WRITE) != 0) break;
    }
    return NULL;
}

/** @brief Start pinning the adopted mapping of @p st in the background; best effort. */
static void soa_pin_start(GV_SoAStorage *st) {
    SoAPinner *p = (SoAPinner *)gv_alloc(sizeof(*p));
    if (p == NULL) return;
    p->base = (char *)st->map_base;
    p->len = st->map_len;
    atomic_init(&p->stop, 0);
    if (pthread_create(&p->thread, NULL, soa_pin_run, p) != 0) {
        gv_free(p);
        return;
    }
    st->pinner = p;
}

/** @brief Stop and join the pinning thread of @p st. */
static void soa_pin_stop(GV_SoAStorage *st) {
    SoAPinner *p = (SoAPinner *)st->pinner;
    if (p == NULL) return;
    atomic_store_explicit(&p->stop, 1, memory_order_relaxed);
    pthread_join(p->thread, NULL);
    gv_free(p);
    st->pinner = NULL;
}
#else
static void soa_pin_start(GV_SoAStorage *st) { (void)st; }
static void soa_pin_stop(GV_SoAStorage *st) { (void)st; }
#endif

#define SOA_FILE_CHUNK ((size_t)1 << 20)
#define SOA_FILE_MAX_CHUNKS 8192u

typedef struct {
    int fd;
    size_t page;
    uint64_t len;
    size_t chunk;      /**< Bytes of the snapshot's vector region moved to the file at a time. */
    uint64_t *moved;   /**< Per chunk, its file offset plus one, or 0 while it is still in the snapshot. */
    size_t chunks;
} SoARowFile;

typedef struct SoADir {
    struct SoADir *prev;
    size_t slots;
    GV_SoASegment seg[];
} SoADir;

static void *soa_alloc(GV_SoAStorage *storage, size_t size) {
    return gv_pool_alloc(storage != NULL ? storage->owner_db : NULL, size);
}

static void soa_free(GV_SoAStorage *storage, void *ptr) {
    if (ptr == NULL) {
        return;
    }
    GV_Database *db = storage != NULL ? storage->owner_db : NULL;
    gv_pool_free(db, ptr);
}

#ifndef _WIN32
/** @brief Reserve @p n more bytes at the end of the row file; their offset, or UINT64_MAX when the disk is full. */
static uint64_t soa_file_extend(SoARowFile *f, size_t n) {
    uint64_t at = f->len;
#ifdef __APPLE__
    fstore_t want = {.fst_flags = F_ALLOCATEALL, .fst_posmode = F_PEOFPOSMODE, .fst_length = (off_t)n};
    int rc = fcntl(f->fd, F_PREALLOCATE, &want);
    if (rc != 0 && errno != ENOTSUP && errno != EINVAL) return UINT64_MAX;
    rc = ftruncate(f->fd, (off_t)(at + n));
#else
    int rc = posix_fallocate(f->fd, (off_t)at, (off_t)n);
#endif
    if (rc != 0) return UINT64_MAX;
    f->len = at + n;
    return at;
}

/** @brief Write exactly @p n bytes at @p off of the row file; 0 or -1. */
static int soa_file_write(const SoARowFile *f, const void *data, size_t n, uint64_t off) {
    const char *p = (const char *)data;
    while (n > 0) {
        ssize_t put = pwrite(f->fd, p, n, (off_t)off);
        if (put < 0 && errno == EINTR) continue;
        if (put <= 0) return -1;
        p += put;
        off += (uint64_t)put;
        n -= (size_t)put;
    }
    return 0;
}

/** @brief Read exactly @p n bytes at @p off of the row file; 0 or -1. */
static int soa_file_read(const SoARowFile *f, void *dst, size_t n, uint64_t off) {
    char *p = (char *)dst;
    while (n > 0) {
        ssize_t got = pread(f->fd, p, n, (off_t)off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return -1;
        p += got;
        off += (uint64_t)got;
        n -= (size_t)got;
    }
    return 0;
}

/** @brief Map room for @p bytes of vectors at the end of the row file into @p g; 0 or -1. */
static int soa_file_map(SoARowFile *f, GV_SoASegment *g, size_t bytes) {
    if (bytes > SIZE_MAX - f->page) return -1;
    size_t len = (bytes + f->page - 1) / f->page * f->page;
    uint64_t at = soa_file_extend(f, len);
    if (at == UINT64_MAX) {
        GV_LOG_ERROR("row file: cannot reserve %zu bytes (errno=%d)", len, errno);
        return -1;
    }
    void *m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, f->fd, (off_t)at);
    if (m == MAP_FAILED) return -1;
    g->data = (float *)m;
    g->map_len = len;
    g->file_off = at;
    return 0;
}

/** @brief Unmap the vectors of @p g when they live in the row file. */
static void soa_file_unmap(GV_SoASegment *g) {
    if (g->map_len > 0) munmap(g->data, g->map_len);
    g->map_len = 0;
}

static void soa_file_close(SoARowFile *f) {
    if (f == NULL) return;
    close(f->fd);
    gv_free(f->moved);
    gv_free(f);
}

/** @brief 1 when chunk @p c lies completely inside the snapshot's vector section. */
static int soa_chunk_whole(const GV_SoAStorage *st, const SoARowFile *f, size_t c) {
    return st->pf_region.heap == 0 && c < f->chunks &&
           (c + 1) * f->chunk <= st->pf_rows * st->dimension * sizeof(float);
}

/** @brief Replace chunk @p c of the snapshot mapping by a copy in the row file at the same address; 0 or -1. */
static int soa_chunk_move(GV_SoAStorage *st, SoARowFile *f, size_t c) {
    if (f->moved[c] != 0) return 0;
    void *buf = gv_alloc(f->chunk);
    if (buf == NULL) return -1;
    int rc = gv_pf_read(st->pf, st->pf_off + (uint64_t)c * f->chunk, buf, f->chunk);
    uint64_t at = rc == 0 ? soa_file_extend(f, f->chunk) : UINT64_MAX;
    if (at == UINT64_MAX || soa_file_write(f, buf, f->chunk, at) != 0) rc = -1;
    gv_free(buf);
    if (rc == 0 && mmap((char *)st->pf_region.addr + c * f->chunk, f->chunk, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, f->fd, (off_t)at) == MAP_FAILED)
        rc = -1;
    if (rc == 0) f->moved[c] = at + 1;
    return rc;
}

/** @brief Overwrite bytes of the snapshot's vector region, moving whole chunks to the row file first; 0 or -1. */
static int soa_region_write(GV_SoAStorage *st, SoARowFile *f, size_t at, const char *p, size_t n) {
    for (size_t c = at / f->chunk; c * f->chunk < at + n; ++c)
        if (soa_chunk_whole(st, f, c) && soa_chunk_move(st, f, c) != 0) return -1;
    while (n > 0) {
        size_t c = at / f->chunk, k = f->chunk - at % f->chunk;
        if (k > n) k = n;
        if (!soa_chunk_whole(st, f, c)) memcpy((char *)st->pf_region.addr + at, p, k);
        else if (soa_file_write(f, p, k, f->moved[c] - 1 + at % f->chunk) != 0) return -1;
        at += k;
        p += k;
        n -= k;
    }
    return 0;
}

/** @brief Copy bytes of the snapshot's vector region without faulting in its mapping; 0 or -1. */
static int soa_region_read(const GV_SoAStorage *st, const SoARowFile *f, size_t at, char *p, size_t n) {
    while (n > 0) {
        size_t c = at / f->chunk, k = f->chunk - at % f->chunk;
        if (k > n) k = n;
        if (!soa_chunk_whole(st, f, c)) {
            if (gv_pf_touch(st->pf, st->pf_off + at, k) != 0) return -1;
            memcpy(p, (const char *)st->pf_region.addr + at, k);
        } else if (f->moved[c] != 0 ? soa_file_read(f, p, k, f->moved[c] - 1 + at % f->chunk) != 0
                                  : gv_pf_read(st->pf, st->pf_off + at, p, k) != 0)
            return -1;
        at += k;
        p += k;
        n -= k;
    }
    return 0;
}

/** @brief Track which chunks of a just adopted snapshot region moved to the row file; 0 or -1. */
static int soa_file_track(GV_SoAStorage *st) {
    SoARowFile *f = (SoARowFile *)st->row_file;
    size_t bytes = st->pf_rows * st->dimension * sizeof(float);
    f->chunk = SOA_FILE_CHUNK;
    while (bytes / f->chunk > SOA_FILE_MAX_CHUNKS) f->chunk *= 2;
    f->chunks = bytes / f->chunk;
    f->moved = (uint64_t *)gv_calloc(f->chunks + 1, sizeof(uint64_t));
    return f->moved != NULL ? 0 : -1;
}
#else
static int soa_file_map(SoARowFile *f, GV_SoASegment *g, size_t bytes) { (void)f; (void)g; (void)bytes; return -1; }
static int soa_file_write(const SoARowFile *f, const void *p, size_t n, uint64_t off) {
    (void)f; (void)p; (void)n; (void)off;
    return -1;
}
static int soa_file_read(const SoARowFile *f, void *p, size_t n, uint64_t off) {
    (void)f; (void)p; (void)n; (void)off;
    return -1;
}
static void soa_file_unmap(GV_SoASegment *g) { (void)g; }
static void soa_file_close(SoARowFile *f) { gv_free(f); }
static int soa_region_write(GV_SoAStorage *st, SoARowFile *f, size_t at, const char *p, size_t n) {
    (void)st; (void)f; (void)at; (void)p; (void)n;
    return -1;
}
static int soa_region_read(const GV_SoAStorage *st, const SoARowFile *f, size_t at, char *p, size_t n) {
    (void)st; (void)f; (void)at; (void)p; (void)n;
    return -1;
}
static int soa_file_track(GV_SoAStorage *st) { (void)st; return -1; }
#endif

#define SOA_ROW_META (sizeof(GV_Metadata *) + 3 * sizeof(uint64_t) + sizeof(uint8_t))

/** @brief Bytes needed for a segment of @p rows rows, or 0 on overflow. */
static size_t soa_segment_bytes(size_t rows, size_t dim) {
    if (dim > SIZE_MAX / sizeof(float) / rows) return 0;
    size_t vec = rows * dim * sizeof(float);
    if (rows > (SIZE_MAX - vec - GV_SOA_VEC_ALIGN) / SOA_ROW_META) return 0;
    return GV_SOA_VEC_ALIGN + vec + rows * SOA_ROW_META;
}

static void soa_segment_carve(GV_SoASegment *g, char *p, size_t rows);

/** @brief Carve the per-row arrays of a segment out of @p base. */
static void soa_segment_layout(GV_SoASegment *g, void *base, size_t rows, size_t dim) {
    g->base = base;
    g->map_len = 0;
    g->data = soa_align_data(base);
    soa_segment_carve(g, (char *)(g->data + rows * dim), rows);
}

/** @brief Lay out a segment whose vectors stay at @p data; @p base holds only the per-row fields. */
static void soa_segment_layout_external(GV_SoASegment *g, void *base, float *data, size_t rows) {
    g->base = base;
    g->data = data;
    soa_segment_carve(g, (char *)base, rows);
}

/** @brief Carve the per-row fields of a @p rows row segment starting at @p p. */
static void soa_segment_carve(GV_SoASegment *g, char *p, size_t rows) {
    g->metadata = (GV_Metadata **)p;
    p += rows * sizeof(GV_Metadata *);
    g->insert_timestamps = (uint64_t *)p;
    p += rows * sizeof(uint64_t);
    g->create_version = (uint64_t *)p;
    p += rows * sizeof(uint64_t);
    g->delete_version = (uint64_t *)p;
    p += rows * sizeof(uint64_t);
    g->deleted = (uint8_t *)p;
}

/** @brief Zero every per-row field of a segment (vector floats are left as-is). */
static void soa_segment_clear_rows(GV_SoASegment *g, size_t rows) {
    memset(g->metadata, 0, rows * sizeof(GV_Metadata *));
    memset(g->insert_timestamps, 0, rows * sizeof(uint64_t));
    memset(g->create_version, 0, rows * sizeof(uint64_t));
    memset(g->delete_version, 0, rows * sizeof(uint64_t));
    memset(g->deleted, 0, rows);
}

/** @brief Give @p g its per-row fields on the heap and its vectors in the row file; 0 or -1. */
static int soa_segment_in_file(GV_SoAStorage *st, GV_SoASegment *g, size_t rows) {
    GV_SoASegment fresh = {0};
    void *meta = soa_alloc(st, rows * SOA_ROW_META);
    if (meta == NULL || soa_file_map((SoARowFile *)st->row_file, &fresh, rows * st->dimension * sizeof(float)) != 0) {
        soa_free(st, meta);
        return -1;
    }
    soa_segment_layout_external(&fresh, meta, fresh.data, rows);
    *g = fresh;
    return 0;
}

/** @brief Store the vector of slot @p off (row @p i) of @p g wherever the storage keeps it; 0 or -1. */
static int soa_put_vector(GV_SoAStorage *st, GV_SoASegment *g, size_t off, size_t i, const float *data) {
    size_t row = st->dimension * sizeof(float);
    SoARowFile *f = (SoARowFile *)st->row_file;
    if (g->map_len > 0) return soa_file_write(f, data, row, g->file_off + off * row);
    if (f != NULL && i < st->pf_rows) return soa_region_write(st, f, i * row, (const char *)data, row);
    memcpy(g->data + off * st->dimension, data, row);
    return 0;
}

/** @brief Ensure the directory has room for @p need segments; retires the old block. */
static int soa_dir_reserve(GV_SoAStorage *storage, size_t need) {
    SoADir *cur = (SoADir *)storage->dir;
    if (cur != NULL && cur->slots >= need) return 0;
    size_t slots = cur != NULL ? cur->slots * 2 : 8;
    while (slots < need) {
        if (slots > SIZE_MAX / 2) return -1;
        slots *= 2;
    }
    if (slots > (SIZE_MAX - sizeof(SoADir)) / sizeof(GV_SoASegment)) return -1;
    SoADir *d = (SoADir *)gv_alloc(sizeof(SoADir) + slots * sizeof(GV_SoASegment));
    if (d == NULL) return -1;
    d->prev = cur;
    d->slots = slots;
    if (storage->seg_count > 0) {
        memcpy(d->seg, storage->segs, storage->seg_count * sizeof(GV_SoASegment));
    }
    storage->dir = d;
    storage->segs = d->seg;
    return 0;
}

/** @brief Rows of a @p rows row segment starting at row @p start that hold data. */
static size_t soa_segment_used(const GV_SoAStorage *st, size_t start, size_t rows) {
    size_t used = st->count > start ? st->count - start : 0;
    return used < rows ? used : rows;
}

/** @brief Allocate segments until capacity >= @p min_capacity. Existing rows never move. */
static int soa_storage_grow(GV_SoAStorage *storage, size_t min_capacity)
{
    while (storage->capacity < min_capacity) {
        size_t j = storage->seg_count;
        size_t rows = soa_storage_segment_rows(storage, j);
        if (storage->capacity > SIZE_MAX - rows) return -1;
        size_t bytes = soa_segment_bytes(rows, storage->dimension);
        if (bytes == 0 || soa_dir_reserve(storage, j + 1) != 0) return -1;
        GV_SoASegment *g = &storage->segs[j];
        if (storage->row_file != NULL) {
            if (soa_segment_in_file(storage, g, rows) != 0) return -1;
        } else {
            void *base = soa_alloc(storage, bytes);
            if (base == NULL) return -1;
#ifdef MADV_POPULATE_WRITE
            if (bytes >= ((size_t)1 << 20))
                (void)madvise((void *)(((uintptr_t)base + 4095u) & ~(uintptr_t)4095u), bytes - 4096u,
                              MADV_POPULATE_WRITE);
#endif
            soa_segment_layout(g, base, rows, storage->dimension);
        }
        soa_segment_clear_rows(g, rows);
        storage->seg_count = j + 1;
        storage->capacity += rows;
    }
    return 0;
}

int soa_storage_reserve(GV_SoAStorage *storage, size_t min_capacity) {
    if (storage == NULL) return -1;
    return soa_storage_grow(storage, min_capacity);
}

static unsigned soa_pow2_ceil_shift(size_t x) {
    return x <= 1 ? 0u : soa__log2(x - 1) + 1u;
}

GV_SoAStorage *soa_storage_create(size_t dimension, size_t initial_capacity) {
    if (dimension == 0) {
        return NULL;
    }

    GV_SoAStorage *storage = (GV_SoAStorage *)gv_alloc(sizeof(GV_SoAStorage));
    if (storage == NULL) {
        return NULL;
    }
    memset(storage, 0, sizeof(*storage));
    storage->dimension = dimension;

    size_t row_bytes = dimension * sizeof(float);
    size_t target = row_bytes <= GV_SOA_SEG_TARGET_BYTES ? GV_SOA_SEG_TARGET_BYTES / row_bytes : 1;
    unsigned shift = soa__log2(target);
    if (shift < soa__log2(GV_SOA_SEG_MIN_ROWS)) shift = soa__log2(GV_SOA_SEG_MIN_ROWS);
    if (shift > soa__log2(GV_SOA_SEG_MAX_ROWS)) shift = soa__log2(GV_SOA_SEG_MAX_ROWS);
    size_t want = initial_capacity > 0 ? initial_capacity : 1024;
    unsigned first = soa_pow2_ceil_shift(want);
    if (first < soa__log2(GV_SOA_SEG_FIRST_MIN_ROWS)) first = soa__log2(GV_SOA_SEG_FIRST_MIN_ROWS);
    if (first > shift) first = shift;
    storage->seg_shift = shift;
    storage->first_shift = first;
    storage->ladder = (size_t)(shift - first) + 1;

    if (soa_storage_grow(storage, want) != 0) {
        soa_storage_destroy(storage);
        return NULL;
    }
    return storage;
}

void soa_storage_bind_database(GV_SoAStorage *storage, GV_Database *db) {
    if (storage == NULL || db == NULL || storage->owner_db == db || storage->row_file != NULL) {
        return;
    }
    size_t n = storage->seg_count;
    void **fresh = n > 0 ? (void **)gv_calloc(n, sizeof(void *)) : NULL;
    if (n > 0 && fresh == NULL) return;
    for (size_t j = 0; j < n; ++j) {
        size_t rows = soa_storage_segment_rows(storage, j);
        fresh[j] = gv_db_alloc(db, soa_segment_bytes(rows, storage->dimension));
        if (fresh[j] == NULL) {
            for (size_t k = 0; k < j; ++k) gv_db_free(db, fresh[k]);
            gv_free(fresh);
            return;
        }
    }
    size_t start = 0;
    for (size_t j = 0; j < n; ++j) {
        size_t rows = soa_storage_segment_rows(storage, j);
        size_t used = soa_segment_used(storage, start, rows);
        GV_SoASegment old = storage->segs[j];
        GV_SoASegment *g = &storage->segs[j];
        soa_segment_layout(g, fresh[j], rows, storage->dimension);
        soa_segment_clear_rows(g, rows);
        if (used > 0) {
            memcpy(g->data, old.data, used * storage->dimension * sizeof(float));
            memcpy(g->metadata, old.metadata, used * sizeof(GV_Metadata *));
            memcpy(g->insert_timestamps, old.insert_timestamps, used * sizeof(uint64_t));
            memcpy(g->create_version, old.create_version, used * sizeof(uint64_t));
            memcpy(g->delete_version, old.delete_version, used * sizeof(uint64_t));
            memcpy(g->deleted, old.deleted, used);
        }
        soa_free(storage, old.base);
        start += rows;
    }
    gv_free(fresh);
    storage->owner_db = db;
}

int soa_storage_use_file(GV_SoAStorage *st, const char *dir) {
#ifdef _WIN32
    (void)st;
    (void)dir;
    return -1;
#else
    char path[1100];
    if (st == NULL || dir == NULL || st->count != 0 || st->pf != NULL || st->map_len != 0 || st->row_file != NULL)
        return -1;
    if (snprintf(path, sizeof(path), "%s/rows.tmpXXXXXX", dir) >= (int)sizeof(path)) return -1;
    SoARowFile *f = (SoARowFile *)gv_calloc(1, sizeof(*f));
    if (f == NULL) return -1;
    f->fd = mkstemp(path);
    if (f->fd < 0 || unlink(path) != 0) {
        if (f->fd >= 0) close(f->fd);
        gv_free(f);
        return -1;
    }
    (void)fcntl(f->fd, F_SETFD, FD_CLOEXEC);
    long page = sysconf(_SC_PAGESIZE);
    f->page = page > (long)GV_PF_MAP_ALIGN ? (size_t)page : GV_PF_MAP_ALIGN;
    for (size_t j = 0; j < st->seg_count; ++j) soa_free(st, st->segs[j].base);
    st->seg_count = 0;
    st->capacity = 0;
    st->row_file = f;
    return 0;
#endif
}

int soa_storage_file_backed(const GV_SoAStorage *storage) {
    return storage != NULL && storage->row_file != NULL;
}

void soa_storage_destroy(GV_SoAStorage *storage) {
    if (storage == NULL) {
        return;
    }

    size_t start = 0;
    for (size_t j = 0; j < storage->seg_count; ++j) {
        GV_SoASegment *g = &storage->segs[j];
        size_t rows = soa_storage_segment_rows(storage, j);
        size_t used = soa_segment_used(storage, start, rows);
        for (size_t r = 0; r < used; ++r) soa_metadata_free(g->metadata[r]);
        soa_file_unmap(g);
        soa_free(storage, g->base);
        start += rows;
    }
    for (SoADir *d = (SoADir *)storage->dir; d != NULL;) {
        SoADir *prev = d->prev;
        gv_free(d);
        d = prev;
    }
    soa_pin_stop(storage);
#ifndef _WIN32
    if (storage->map_len > 0) munmap(storage->map_base, storage->map_len);
#endif
    if (storage->pf != NULL) {
        gv_pf_region_free(storage->pf, &storage->pf_region);
        gv_pf_unref(storage->pf);
        gv_free(storage->pf_zero);
    }
    soa_file_close((SoARowFile *)storage->row_file);
    gv_free(storage);
}

/** @brief Give segment @p j (of @p rows rows) the vectors at @p at, in place when it is mappable. */
static int soa_adopt_segment(GV_SoAStorage *st, size_t j, size_t rows, size_t n, float *at) {
    int in_place = (st->pf != NULL || (st->map_len > 0 && n == rows)) && ((uintptr_t)at & (GV_SOA_VEC_ALIGN - 1)) == 0;
    GV_SoASegment *g = &st->segs[j];
    int exists = j < st->seg_count;
    if (in_place) {
        void *meta = soa_alloc(st, rows * SOA_ROW_META);
        if (meta == NULL) return -1;
        if (exists) {
            soa_file_unmap(g);
            soa_free(st, g->base);
        }
        soa_segment_layout_external(g, meta, at, rows);
        g->map_len = 0;
    } else {
        if (!exists) {
            void *base = soa_alloc(st, soa_segment_bytes(rows, st->dimension));
            if (base == NULL) return -1;
            soa_segment_layout(g, base, rows, st->dimension);
        }
        memcpy(g->data, at, n * st->dimension * sizeof(float));
    }
    soa_segment_clear_rows(g, rows);
    if (!exists) {
        st->seg_count = j + 1;
        st->capacity += rows;
    }
    return 0;
}

/** @brief Point the segments of an empty storage at @p rows rows starting at @p src. */
static int soa_adopt_all(GV_SoAStorage *storage, float *src, size_t rows) {
    uint64_t now = gv_time_now_ms();
    size_t dim = storage->dimension;
    for (size_t j = 0, start = 0; start < rows; ++j) {
        size_t seg_rows = soa_storage_segment_rows(storage, j);
        size_t n = rows - start < seg_rows ? rows - start : seg_rows;
        if (j >= storage->seg_count && soa_dir_reserve(storage, j + 1) != 0) return -1;
        if (soa_adopt_segment(storage, j, seg_rows, n, src + start * dim) != 0) return -1;
        for (size_t r = 0; r < n; ++r) storage->segs[j].insert_timestamps[r] = now;
        start += n;
        storage->count = start;
    }
    storage->norm_todo = rows;
    return 0;
}

int soa_storage_adopt_rows(GV_SoAStorage *storage, float *src, size_t rows, void *map_base, size_t map_len) {
    if (storage == NULL || storage->count != 0 || storage->map_len != 0 || (rows > 0 && src == NULL)) {
#ifndef _WIN32
        if (map_len > 0) munmap(map_base, map_len);
#endif
        return -1;
    }
    storage->map_base = map_base;
    storage->map_len = map_len;
    return soa_adopt_all(storage, src, rows);
}

int soa_storage_adopt_file(GV_SoAStorage *st, GV_PageFile *pf, size_t rows, uint32_t vec_id,
                           uint32_t off_id, uint32_t meta_id) {
    if (st == NULL || pf == NULL || st->count != 0 || st->map_len != 0 || st->pf != NULL) return -1;
    if (rows == 0) return 0;
    uint64_t len, olen;
    size_t cap = 0;
    for (size_t j = 0; cap < rows; ++j) cap += soa_storage_segment_rows(st, j);
    if (st->dimension > SIZE_MAX / sizeof(float) / cap) return -1;
    size_t row = st->dimension * sizeof(float);
    void *vec = gv_pf_section(pf, vec_id, &len, &st->pf_off, 0);
    const void *off = gv_pf_section(pf, off_id, &olen, &st->pf_meta_off_at, 1);
    const void *meta = gv_pf_section(pf, meta_id, &st->pf_meta_len, &st->pf_meta_at, 1);
    if (vec == NULL || off == NULL || meta == NULL || len != (uint64_t)rows * row ||
        olen != ((uint64_t)rows + 1) * sizeof(uint64_t))
        return -1;
    st->pf_zero = (float *)gv_calloc(st->dimension, sizeof(float));
    if (st->pf_zero == NULL || gv_pf_region(pf, vec_id, cap * row, &st->pf_region) != 0) {
        gv_free(st->pf_zero);
        st->pf_zero = NULL;
        return -1;
    }
    st->pf = gv_pf_ref(pf);
    st->pf_meta_off = (const uint8_t *)off;
    st->pf_meta = (const uint8_t *)meta;
    if (soa_adopt_all(st, (float *)st->pf_region.addr, rows) != 0) return -1;
    st->pf_rows = rows;
    if (st->row_file != NULL && soa_file_track(st) != 0) return -1;
    for (size_t i = 0; i < rows; ++i) {
        size_t o;
        GV_SoASegment *g = soa_storage_seg(st, i, &o);
        g->metadata[o] = GV_SOA_META_LAZY;
    }
    return 0;
}

/** @brief Verified serialized metadata of snapshot row @p i; 0, or -1 when damaged. */
static int soa_meta_bytes(const GV_SoAStorage *st, size_t i, const uint8_t **p, size_t *n) {
    if (gv_pf_touch(st->pf, st->pf_meta_off_at + (uint64_t)i * 8, 16) != 0) return -1;
    uint64_t a = gv_get_u64(st->pf_meta_off + i * 8), b = gv_get_u64(st->pf_meta_off + i * 8 + 8);
    if (a > b || b > st->pf_meta_len) return gv_pf_reject(st->pf, st->pf_meta_off_at + (uint64_t)i * 8);
    if (gv_pf_touch(st->pf, st->pf_meta_at + a, b - a) != 0) return -1;
    *p = st->pf_meta + a;
    *n = (size_t)(b - a);
    return 0;
}

/** @brief Decode a serialized metadata list; 0, -1 when malformed, or -2 when out of memory. */
static int soa_meta_decode(const uint8_t *p, size_t n, GV_Metadata **out) {
    GV_Metadata *head = NULL, **tail = &head;
    size_t at = 4;
    uint32_t count = n >= 4 ? gv_get_u32(p) : 0;
    int bad = n > 0 && n < 4 ? -1 : 0;
    for (uint32_t i = 0; !bad && i < count; ++i) {
        GV_Metadata *m = (GV_Metadata *)gv_calloc(1, sizeof(*m));
        if (m == NULL) {
            bad = -2;
            break;
        }
        *tail = m;
        tail = &m->next;
        for (int f = 0; f < 2 && !bad; ++f) {
            size_t len = n - at >= 4 ? gv_get_u32(p + at) : SIZE_MAX;
            if (len == SIZE_MAX || len > n - at - 4) {
                bad = -1;
                break;
            }
            char *str = (char *)gv_alloc(len + 1);
            if (str == NULL) {
                bad = -2;
                break;
            }
            memcpy(str, p + at + 4, len);
            str[len] = '\0';
            at += 4 + len;
            if (f == 0) m->key = str;
            else m->value = str;
        }
    }
    if (!bad && n > 0 && at != n) bad = -1;
    if (!bad) {
        *out = head;
        return 0;
    }
    metadata_free(head);
    return bad;
}

/** @brief Metadata in @p slot of row @p i, decoding and publishing it on first use. */
static GV_Metadata *soa_meta_get(const GV_SoAStorage *st, GV_Metadata **slot, size_t i) {
    GV_Metadata *m = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (m != GV_SOA_META_LAZY) return m;
    const uint8_t *p;
    size_t n;
    GV_Metadata *fresh = NULL;
    if (soa_meta_bytes(st, i, &p, &n) != 0) return NULL;
    int rc = soa_meta_decode(p, n, &fresh);
    if (rc == -1) (void)gv_pf_reject(st->pf, st->pf_meta_at);
    if (rc != 0) return NULL;
    if (__atomic_compare_exchange_n(slot, &m, fresh, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return fresh;
    metadata_free(fresh);
    return m;
}

int soa_storage_metadata_lazy(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->pf_rows) return 0;
    size_t off;
    const GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    return __atomic_load_n(&g->metadata[off], __ATOMIC_ACQUIRE) == GV_SOA_META_LAZY;
}

int soa_storage_read_metadata(const GV_SoAStorage *storage, size_t index, const GV_Metadata **out) {
    *out = soa_storage_get_metadata(storage, index);
    return *out == NULL && soa_storage_metadata_lazy(storage, index) ? -1 : 0;
}

int soa_storage_snapshot_metadata(const GV_SoAStorage *storage, size_t index, const uint8_t **p, size_t *n) {
    return storage != NULL && index < storage->pf_rows ? soa_meta_bytes(storage, index, p, n) : -1;
}

int soa_storage_read_rows(const GV_SoAStorage *st, size_t i, size_t n, float *out) {
    if (st == NULL || out == NULL || i > st->count || n > st->count - i) return -1;
    size_t dim = st->dimension, row = dim * sizeof(float);
    const SoARowFile *f = (const SoARowFile *)st->row_file;
    while (n > 0) {
        size_t off;
        const GV_SoASegment *g = soa_storage_seg(st, i, &off);
        size_t k = soa_storage_segment_rows(st, soa_storage_locate(st, i, &off)) - off;
        if (k > n) k = n;
        if (i < st->pf_rows && k > st->pf_rows - i) k = st->pf_rows - i;
        if (g->map_len > 0) {
            if (soa_file_read(f, out, k * row, g->file_off + off * row) != 0) return -1;
        } else if (f != NULL && i < st->pf_rows) {
            if (soa_region_read(st, f, i * row, (char *)out, k * row) != 0) return -1;
        } else {
            size_t run;
            const float *src = soa_storage_run(st, i, &run);
            if (k > run) k = run;
            memcpy(out, src, k * row);
        }
        out += k * dim;
        i += k;
        n -= k;
    }
    return gv_pf_damaged(st->pf) ? -1 : 0;
}

void soa_storage_copy_deleted(const GV_SoAStorage *st, size_t rows, uint8_t *out) {
    for (size_t i = 0, n = 0; i < rows; i += n) {
        size_t off;
        const GV_SoASegment *g = soa_storage_seg(st, i, &off);
        n = soa_storage_segment_rows(st, soa_storage_locate(st, i, &off)) - off;
        if (n > rows - i) n = rows - i;
        memcpy(out + i, g->deleted + off, n);
    }
}

void soa_storage_pin(GV_SoAStorage *storage) {
    if (storage != NULL && storage->map_len > 0 && storage->pinner == NULL) soa_pin_start(storage);
}

#define SOA_NORM_SLACK 1e-3f
#define SOA_NORM_RUN_FLOATS ((size_t)1 << 20)

/** @brief Fold the length of the row @p v into what @p st knows of its rows. */
static void soa_note_norm(GV_SoAStorage *st, const float *v) {
    if (st->norm_mixed) return;
    float n2 = -gv_distance_raw(v, v, st->dimension, GV_DISTANCE_DOT_PRODUCT);
    if (n2 == 0.0f) {
        if (st->zero_rows < UINT32_MAX) st->zero_rows++;
    } else if (!isfinite(n2) || (st->norm2 > 0.0f && !(fabsf(n2 - st->norm2) <= SOA_NORM_SLACK * st->norm2))) {
        __atomic_store_n(&st->norm_mixed, 1, __ATOMIC_RELEASE);
    } else if (st->norm2 == 0.0f) {
        st->norm2 = n2;
    }
}

void soa_storage_learn_norms(GV_SoAStorage *s) {
    if (soa_storage_norms(s) != GV_SOA_NORMS_UNKNOWN || gv_pf_pending(s->pf) ||
        __atomic_exchange_n(&s->norm_busy, 1, __ATOMIC_ACQUIRE)) return;
    size_t i = s->norm_seen, run = SOA_NORM_RUN_FLOATS / s->dimension + 1;
    size_t end = s->norm_todo > i + run ? i + run : s->norm_todo;
    for (; i < end && !s->norm_mixed; ++i)
        if (i < s->count && soa_storage_is_deleted(s, i) == 0) soa_note_norm(s, soa_storage_row(s, i));
    __atomic_store_n(&s->norm_seen, i, __ATOMIC_RELEASE);
    __atomic_store_n(&s->norm_busy, 0, __ATOMIC_RELEASE);
}

void soa_storage_set_norms(GV_SoAStorage *s, GV_SoANorms norms, float norm2, uint32_t zero_rows) {
    if (norms == GV_SOA_NORMS_UNKNOWN || !isfinite(norm2) || norm2 < 0.0f) return;
    s->norm2 = norm2;
    s->zero_rows = zero_rows;
    s->norm_mixed = norms != GV_SOA_NORMS_SHARED;
    s->norm_seen = s->norm_todo;
}

/** @brief 1 when every value of row @p v is zero. */
static int soa_row_is_zero(const float *v, size_t dim) {
    for (size_t j = 0; j < dim; ++j)
        if (v[j] != 0.0f) return 0;
    return 1;
}

size_t soa_storage_add(GV_SoAStorage *storage, const float *data, GV_Metadata *metadata) {
    if (storage == NULL || data == NULL) {
        return (size_t)-1;
    }

    if (storage->count >= storage->capacity) {
        if (storage->count == SIZE_MAX || soa_storage_grow(storage, storage->count + 1) != 0) {
            return (size_t)-1;
        }
    }

    size_t index = storage->count;
    size_t off;
    GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    if (soa_put_vector(storage, g, off, index, data) != 0) return (size_t)-1;
    g->metadata[off] = metadata;
    g->deleted[off] = 0;
    g->insert_timestamps[off] = gv_time_now_ms();
    g->create_version[off] = 0;
    g->delete_version[off] = 0;
    storage->count++;
    soa_note_norm(storage, data);

    return index;
}

const float *soa_storage_get_data(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count || soa_storage_touch(storage, index) != 0) {
        return NULL;
    }
    return soa_storage_row(storage, index);
}

GV_Metadata *soa_storage_get_metadata(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) {
        return NULL;
    }
    size_t off;
    const GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    return soa_meta_get(storage, &g->metadata[off], index);
}

int soa_storage_get_vector_view(const GV_SoAStorage *storage, size_t index, GV_Vector *out_vector) {
    if (storage == NULL || out_vector == NULL || index >= storage->count) {
        return -1;
    }

    size_t off;
    const GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    out_vector->dimension = storage->dimension;
    out_vector->data = g->data + off * storage->dimension;
    out_vector->metadata = soa_meta_get(storage, &g->metadata[off], index);
    return gv_pf_damaged(storage->pf) || soa_storage_touch(storage, index) != 0 ? -1 : 0;
}

size_t soa_storage_count(const GV_SoAStorage *storage) {
    if (storage == NULL) {
        return 0;
    }
    return storage->count;
}

size_t soa_storage_dimension(const GV_SoAStorage *storage) {
    if (storage == NULL) {
        return 0;
    }
    return storage->dimension;
}

int soa_storage_mark_deleted(GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) {
        return -1;
    }
    size_t off;
    GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    if (storage->watch != NULL) soa_watch_note(storage, index, GV_SOA_CHANGED_STATE);
    if (g->deleted[off] == 0) {
        storage->deleted_count++;
        if (g->delete_version[off] != 0) storage->version_deleted--;
        if (storage->zero_rows > 0 && index >= storage->norm_todo &&
            soa_row_is_zero(soa_storage_row(storage, index), storage->dimension)) storage->zero_rows--;
    }
    g->deleted[off] = 1;
    return 0;
}

int soa_storage_is_deleted(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) {
        return -1;
    }
    size_t off;
    return soa_storage_seg(storage, index, &off)->deleted[off];
}

uint64_t soa_storage_create_version(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) return 0;
    size_t off;
    return soa_storage_seg(storage, index, &off)->create_version[off];
}

uint64_t soa_storage_delete_version(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) return 0;
    size_t off;
    return soa_storage_seg(storage, index, &off)->delete_version[off];
}

void soa_storage_set_create_version(GV_SoAStorage *storage, size_t index, uint64_t version) {
    if (storage == NULL || index >= storage->count) return;
    size_t off;
    if (storage->watch != NULL) soa_watch_note(storage, index, GV_SOA_CHANGED_STATE);
    soa_storage_seg(storage, index, &off)->create_version[off] = version;
}

void soa_storage_set_delete_version(GV_SoAStorage *storage, size_t index, uint64_t version) {
    if (storage == NULL || index >= storage->count) return;
    size_t off;
    if (storage->watch != NULL) soa_watch_note(storage, index, GV_SOA_CHANGED_STATE);
    GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    if (g->deleted[off] == 0) {
        storage->version_deleted += version != 0;
        storage->version_deleted -= g->delete_version[off] != 0;
    }
    g->delete_version[off] = version;
}

int soa_storage_update_data(GV_SoAStorage *storage, size_t index, const float *data) {
    if (storage == NULL || data == NULL || index >= storage->count) {
        return -1;
    }
    size_t off;
    GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    if (g->deleted[off] != 0) {
        return -1;
    }
    if (storage->watch != NULL) soa_watch_note(storage, index, GV_SOA_CHANGED_VECTOR);
    if (soa_put_vector(storage, g, off, index, data) != 0) return -1;
    soa_note_norm(storage, data);
    return 0;
}

int soa_storage_update_metadata(GV_SoAStorage *storage, size_t index, GV_Metadata *metadata) {
    if (storage == NULL || index >= storage->count) {
        return -1;
    }
    size_t off;
    GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    if (g->deleted[off] != 0) {
        return -1;
    }
    if (storage->watch != NULL) soa_watch_note(storage, index, GV_SOA_CHANGED_META);
    soa_metadata_free(g->metadata[off]);
    g->metadata[off] = metadata;
    return 0;
}

int soa_storage_set_timestamp(GV_SoAStorage *storage, size_t index, uint64_t timestamp_ms)
{
    if (storage == NULL || index >= storage->count) return -1;
    size_t off;
    soa_storage_seg(storage, index, &off)->insert_timestamps[off] = timestamp_ms;
    return 0;
}

int soa_storage_save(const GV_SoAStorage *storage, FILE *out, uint32_t version)
{
    if (!storage || !out) return -1;
    (void)version;
    if (write_u32(out, GV_SOA_SAVE_MAGIC) != 0) return -1;
    if (write_u32(out, (uint32_t)storage->dimension) != 0) return -1;
    if (write_u64(out, (uint64_t)storage->count) != 0) return -1;

    size_t dim = storage->dimension;
    for (size_t i = 0, n = 0; i < storage->count; i += n) {
        size_t off;
        const GV_SoASegment *g = soa_storage_seg(storage, i, &off);
        soa_storage_run(storage, i, &n);
        for (size_t r = off; r < off + n; ++r) {
            if (write_u32(out, (uint32_t)g->deleted[r]) != 0) return -1;
            if (fwrite(g->data + r * dim, sizeof(float), dim, out) != dim) return -1;
            const GV_Metadata *meta = NULL;
            if (soa_storage_read_metadata(storage, i + r - off, &meta) != 0 || write_metadata(out, meta) != 0) return -1;
        }
    }
    return 0;
}

int soa_storage_load(GV_SoAStorage *storage, FILE *in, uint32_t version)
{
    if (!storage || !in) return -1;
    (void)version;

    uint32_t magic = 0, dim = 0;
    uint64_t count = 0;
    if (read_u32(in, &magic) != 0 || magic != GV_SOA_SAVE_MAGIC) return -1;
    if (read_u32(in, &dim) != 0) return -1;
    if (read_u64(in, &count) != 0) return -1;
    if (dim == 0 || count > 100000000u) return -1;
    if (storage->dimension != (size_t)dim) return -1;
    if (!gv_file_has_bytes(in, count * (uint64_t)dim * sizeof(float))) return -1;

    if (soa_storage_grow(storage, (size_t)count) != 0) return -1;

    size_t d = storage->dimension;
    for (size_t i = 0, n = 0; i < storage->count; i += n) {
        size_t off;
        GV_SoASegment *g = soa_storage_seg(storage, i, &off);
        soa_storage_run(storage, i, &n);
        for (size_t r = off; r < off + n; ++r) {
            metadata_free(g->metadata[r]);
            g->metadata[r] = NULL;
        }
    }

    storage->count = 0;
    storage->deleted_count = 0;
    storage->norm2 = 0.0f;
    storage->zero_rows = 0;
    storage->norm_mixed = 0;
    storage->norm_seen = 0;
    storage->norm_todo = (size_t)count;
    float *row = storage->row_file != NULL ? (float *)gv_alloc(d * sizeof(float)) : NULL;
    if (storage->row_file != NULL && row == NULL) return -1;
    int rc = 0;
    for (size_t i = 0; i < (size_t)count && rc == 0; ++i) {
        size_t off;
        GV_SoASegment *g = soa_storage_seg(storage, i, &off);
        float *dst = row != NULL ? row : g->data + off * d;
        uint32_t deleted = 0;
        GV_Vector read = {0};
        rc = read_u32(in, &deleted) != 0 || fread(dst, sizeof(float), d, in) != d ||
             (row != NULL && soa_put_vector(storage, g, off, i, row) != 0) ||
             read_metadata_into_vector(in, &read) != 0 ? -1 : 0;
        if (rc != 0) {
            metadata_free(read.metadata);
            break;
        }
        g->metadata[off] = read.metadata;
        g->deleted[off] = deleted != 0 ? 1u : 0u;
        if (deleted != 0) storage->deleted_count++;
        g->insert_timestamps[off] = 0;
        g->create_version[off] = 0;
        g->delete_version[off] = 0;
        storage->count = i + 1;
    }
    gv_free(row);
    return rc;
}

int soa_storage_copy_metadata(const GV_SoAStorage *storage, size_t index, GV_Metadata **out) {
    GV_Vector copy = {0};
    const GV_Metadata *m = NULL;
    int rc = soa_storage_read_metadata(storage, index, &m);
    for (; rc == 0 && m != NULL; m = m->next)
        if (m->key != NULL && m->value != NULL) rc = vector_set_metadata(&copy, m->key, m->value);
    if (rc != 0) vector_clear_metadata(&copy);
    *out = copy.metadata;
    return rc;
}

int soa_storage_copy_kept(GV_SoAStorage *dst, const GV_SoAStorage *src, size_t from, size_t to, const uint8_t *drop) {
    if (dst == NULL || src == NULL || to > src->count) return -1;
    for (size_t i = from; i < to; ++i) {
        if (drop[i]) continue;
        GV_Metadata *copy = NULL;
        size_t j = soa_storage_copy_metadata(src, i, &copy) == 0
                       ? soa_storage_add(dst, soa_storage_row(src, i), copy) : (size_t)-1;
        if (j == (size_t)-1) {
            metadata_free(copy);
            return -1;
        }
        size_t off, doff;
        const GV_SoASegment *g = soa_storage_seg(src, i, &off);
        GV_SoASegment *dg = soa_storage_seg(dst, j, &doff);
        dg->insert_timestamps[doff] = g->insert_timestamps[off];
        dg->create_version[doff] = g->create_version[off];
        soa_storage_set_delete_version(dst, j, g->delete_version[off]);
    }
    return gv_pf_damaged(src->pf) ? -1 : 0;
}
