#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <stdatomic.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <pthread.h>
#endif
#include "storage/soa_storage.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "core/memory.h"
#include "core/utils.h"
#include "storage/database.h"
#include "core/sim_time.h"

#define GV_SOA_SAVE_MAGIC 0x534F4153u /* "SOAS" */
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

/** @brief Allocate segments until capacity >= @p min_capacity. Existing rows never move. */
static int soa_storage_grow(GV_SoAStorage *storage, size_t min_capacity)
{
    while (storage->capacity < min_capacity) {
        size_t j = storage->seg_count;
        size_t rows = soa_storage_segment_rows(storage, j);
        if (storage->capacity > SIZE_MAX - rows) return -1;
        size_t bytes = soa_segment_bytes(rows, storage->dimension);
        if (bytes == 0 || soa_dir_reserve(storage, j + 1) != 0) return -1;
        void *base = soa_alloc(storage, bytes);
        if (base == NULL) return -1;
#ifdef MADV_POPULATE_WRITE
        if (bytes >= ((size_t)1 << 20))
            (void)madvise((void *)(((uintptr_t)base + 4095u) & ~(uintptr_t)4095u), bytes - 4096u,
                          MADV_POPULATE_WRITE);
#endif
        GV_SoASegment *g = &storage->segs[j];
        soa_segment_layout(g, base, rows, storage->dimension);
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
    if (storage == NULL || db == NULL || storage->owner_db == db) {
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
        size_t used = storage->count > start ? storage->count - start : 0;
        if (used > rows) used = rows;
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

void soa_storage_destroy(GV_SoAStorage *storage) {
    if (storage == NULL) {
        return;
    }

    size_t start = 0;
    for (size_t j = 0; j < storage->seg_count; ++j) {
        GV_SoASegment *g = &storage->segs[j];
        size_t rows = soa_storage_segment_rows(storage, j);
        size_t used = storage->count > start ? storage->count - start : 0;
        if (used > rows) used = rows;
        for (size_t r = 0; r < used; ++r) {
            if (g->metadata[r] != NULL) {
                GV_Vector temp_vector = { .dimension = storage->dimension, .data = NULL,
                                          .metadata = g->metadata[r] };
                vector_clear_metadata(&temp_vector);
            }
        }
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
    gv_free(storage);
}

/** @brief Give segment @p j (of @p rows rows) the vectors at @p at, in place when it is mappable. */
static int soa_adopt_segment(GV_SoAStorage *st, size_t j, size_t rows, size_t n, float *at) {
    int in_place = st->map_len > 0 && n == rows && ((uintptr_t)at & (GV_SOA_VEC_ALIGN - 1)) == 0;
    GV_SoASegment *g = &st->segs[j];
    int exists = j < st->seg_count;
    if (in_place) {
        void *meta = soa_alloc(st, rows * SOA_ROW_META);
        if (meta == NULL) return -1;
        if (exists) soa_free(st, g->base);
        soa_segment_layout_external(g, meta, at, rows);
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

int soa_storage_adopt_rows(GV_SoAStorage *storage, float *src, size_t rows, void *map_base, size_t map_len) {
    if (storage == NULL || storage->count != 0 || storage->map_len != 0 || (rows > 0 && src == NULL)) {
#ifndef _WIN32
        if (map_len > 0) munmap(map_base, map_len);
#endif
        return -1;
    }
    storage->map_base = map_base;
    storage->map_len = map_len;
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
    return 0;
}

void soa_storage_pin(GV_SoAStorage *storage) {
    if (storage != NULL && storage->map_len > 0 && storage->pinner == NULL) soa_pin_start(storage);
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
    memcpy(g->data + off * storage->dimension, data, storage->dimension * sizeof(float));
    g->metadata[off] = metadata;
    g->deleted[off] = 0;
    g->insert_timestamps[off] = gv_time_now_ms();
    g->create_version[off] = 0;
    g->delete_version[off] = 0;
    storage->count++;

    return index;
}

const float *soa_storage_get_data(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) {
        return NULL;
    }
    return soa_storage_row(storage, index);
}

GV_Metadata *soa_storage_get_metadata(const GV_SoAStorage *storage, size_t index) {
    if (storage == NULL || index >= storage->count) {
        return NULL;
    }
    size_t off;
    return soa_storage_seg(storage, index, &off)->metadata[off];
}

int soa_storage_get_vector_view(const GV_SoAStorage *storage, size_t index, GV_Vector *out_vector) {
    if (storage == NULL || out_vector == NULL || index >= storage->count) {
        return -1;
    }

    size_t off;
    const GV_SoASegment *g = soa_storage_seg(storage, index, &off);
    out_vector->dimension = storage->dimension;
    out_vector->data = g->data + off * storage->dimension;
    out_vector->metadata = g->metadata[off];
    return 0;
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
    if (g->deleted[off] == 0) {
        storage->deleted_count++;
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
    soa_storage_seg(storage, index, &off)->create_version[off] = version;
}

void soa_storage_set_delete_version(GV_SoAStorage *storage, size_t index, uint64_t version) {
    if (storage == NULL || index >= storage->count) return;
    size_t off;
    soa_storage_seg(storage, index, &off)->delete_version[off] = version;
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
    memcpy(g->data + off * storage->dimension, data, storage->dimension * sizeof(float));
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
    if (g->metadata[off] != NULL) {
        GV_Vector temp_vec = { .dimension = storage->dimension, .data = NULL, .metadata = g->metadata[off] };
        vector_clear_metadata(&temp_vec);
    }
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
            if (write_metadata(out, g->metadata[r]) != 0) return -1;
        }
    }
    return 0;
}

static int soa_read_metadata(FILE *in, GV_Metadata **out)
{
    *out = NULL;
    uint32_t count = 0;
    if (read_u32(in, &count) != 0) return -1;
    GV_Vector tmp = { .dimension = 0, .data = NULL, .metadata = NULL };
    for (uint32_t i = 0; i < count; ++i) {
        char *key = read_string(in);
        char *value = read_string(in);
        if (!key || !value) {
            gv_free(key);
            gv_free(value);
            vector_clear_metadata(&tmp);
            return -1;
        }
        if (vector_set_metadata(&tmp, key, value) != 0) {
            gv_free(key);
            gv_free(value);
            vector_clear_metadata(&tmp);
            return -1;
        }
        gv_free(key);
        gv_free(value);
    }
    *out = tmp.metadata;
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
            if (g->metadata[r]) {
                GV_Vector tmp = { .dimension = d, .data = NULL, .metadata = g->metadata[r] };
                vector_clear_metadata(&tmp);
                g->metadata[r] = NULL;
            }
        }
    }

    /* Advance count as each record is fully read, NOT up front: a truncated
     * file would otherwise leave slots [i, count) with uninitialized data but
     * deleted==0 (segments do not zero the float block), i.e. live garbage
     * vectors. On a mid-record failure, count reflects only what loaded. */
    storage->count = 0;
    storage->deleted_count = 0;
    for (size_t i = 0; i < (size_t)count; ++i) {
        size_t off;
        GV_SoASegment *g = soa_storage_seg(storage, i, &off);
        uint32_t deleted = 0;
        if (read_u32(in, &deleted) != 0) return -1;
        g->deleted[off] = deleted != 0 ? 1u : 0u;
        if (deleted != 0) storage->deleted_count++;
        if (fread(g->data + off * d, sizeof(float), d, in) != d) {
            g->deleted[off] = 0;
            if (deleted != 0) storage->deleted_count--;
            return -1;
        }
        if (soa_read_metadata(in, &g->metadata[off]) != 0) {
            g->deleted[off] = 0;
            if (deleted != 0) storage->deleted_count--;
            return -1;
        }
        /* Timestamps are not persisted; initialize to 0 (oldest). */
        g->insert_timestamps[off] = 0;
        g->create_version[off] = 0;
        g->delete_version[off] = 0;
        storage->count = i + 1;
    }
    return 0;
}

GV_SoAStorage *soa_storage_compact_copy(const GV_SoAStorage *src, struct GV_Database *db,
                                        size_t *index_map) {
    if (src == NULL || index_map == NULL) return NULL;
    size_t live = src->count - src->deleted_count;
    GV_SoAStorage *dst = soa_storage_create(src->dimension, live > 0 ? live : 1);
    if (dst == NULL) return NULL;
    if (db != NULL) {
        soa_storage_bind_database(dst, db);
        if (dst->owner_db == NULL) {
            soa_storage_destroy(dst);
            return NULL;
        }
    }
    for (size_t i = 0, n = 0; i < src->count; i += n) {
        size_t off;
        const GV_SoASegment *g = soa_storage_seg(src, i, &off);
        soa_storage_run(src, i, &n);
        for (size_t k = 0; k < n; ++k) {
            size_t r = off + k;
            if (g->deleted[r] != 0) {
                index_map[i + k] = (size_t)-1;
                continue;
            }
            GV_Vector copy = { .dimension = src->dimension, .data = NULL, .metadata = NULL };
            for (const GV_Metadata *m = g->metadata[r]; m != NULL; m = m->next) {
                if (m->key != NULL && m->value != NULL &&
                    vector_set_metadata(&copy, m->key, m->value) != 0) {
                    vector_clear_metadata(&copy);
                    soa_storage_destroy(dst);
                    return NULL;
                }
            }
            size_t j = soa_storage_add(dst, g->data + r * src->dimension, copy.metadata);
            if (j == (size_t)-1) {
                vector_clear_metadata(&copy);
                soa_storage_destroy(dst);
                return NULL;
            }
            size_t doff;
            GV_SoASegment *dg = soa_storage_seg(dst, j, &doff);
            dg->insert_timestamps[doff] = g->insert_timestamps[r];
            dg->create_version[doff] = g->create_version[r];
            dg->delete_version[doff] = g->delete_version[r];
            index_map[i + k] = j;
        }
    }
    return dst;
}
