#ifndef GIGAVECTOR_GV_SOA_STORAGE_H
#define GIGAVECTOR_GV_SOA_STORAGE_H

#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include "core/types.h"

struct GV_Database;

#ifdef __cplusplus
extern "C" {
#endif

#define GV_SOA_VEC_ALIGN 64u

static inline float *soa_align_data(void *base) {
    return (float *)(((uintptr_t)base + (GV_SOA_VEC_ALIGN - 1)) &
                     ~(uintptr_t)(GV_SOA_VEC_ALIGN - 1));
}

#define GV_SOA_SEG_TARGET_BYTES (8u * 1024u * 1024u)
#define GV_SOA_SEG_MIN_ROWS 1024u
#define GV_SOA_SEG_MAX_ROWS 65536u
#define GV_SOA_SEG_FIRST_MIN_ROWS 16u

/**
 * @brief One fixed block of rows: vectors plus every per-row field.
 */
typedef struct {
    float *data;                   /**< rows x dimension floats, GV_SOA_VEC_ALIGN-aligned. */
    GV_Metadata **metadata;        /**< Per-row metadata list (may be NULL). */
    uint64_t *insert_timestamps;   /**< Per-row insertion timestamp (ms since epoch). */
    uint64_t *create_version;      /**< MVCC: commit version that created the row (0 = always visible). */
    uint64_t *delete_version;      /**< MVCC: commit version that deleted the row (0 = live). */
    uint8_t *deleted;              /**< Per-row tombstone: 1 deleted, 0 live. */
    void *base;                    /**< Raw allocation backing all arrays above. */
} GV_SoASegment;

/**
 * @brief Segmented Structure-of-Arrays storage for dense vectors with stable row pointers.
 */
typedef struct {
    size_t dimension;              /**< Dimensionality of all vectors. */
    size_t count;                  /**< Current number of vectors stored. */
    size_t capacity;               /**< Rows backed by allocated segments. */
    size_t deleted_count;          /**< Number of slots in [0, count) whose deleted flag is set. */
    unsigned seg_shift;            /**< log2 of rows per full segment (S). */
    unsigned first_shift;          /**< log2 of rows in segment 0 (B <= S). */
    size_t ladder;                 /**< Segments covering rows [0, S): seg_shift - first_shift + 1. */
    GV_SoASegment *segs;           /**< Segment directory (seg_count used entries). */
    size_t seg_count;              /**< Allocated segments. */
    void *dir;                     /**< Current directory block; older blocks chained from it. */
    struct GV_Database *owner_db;  /**< When set, segment allocations use gv_db_alloc. */
    void *map_base;                /**< Private file mapping some segments' vectors live in, or NULL. */
    size_t map_len;                /**< Length of map_base, unmapped on destroy. */
    void *pinner;                  /**< Background thread copying map_base into private memory, or NULL. */
} GV_SoAStorage;

static inline unsigned soa__log2(size_t x) {
    return (unsigned)(63 - __builtin_clzll((unsigned long long)x));
}

/** @brief Segment index of row @p i; stores the row's offset within it in @p off. */
static inline size_t soa_storage_locate(const GV_SoAStorage *s, size_t i, size_t *off) {
    if ((i >> s->seg_shift) != 0) {
        *off = i & (((size_t)1 << s->seg_shift) - 1);
        return s->ladder + (i >> s->seg_shift) - 1;
    }
    if ((i >> s->first_shift) == 0) {
        *off = i;
        return 0;
    }
    unsigned l = soa__log2(i);
    *off = i - ((size_t)1 << l);
    return (size_t)(l - s->first_shift + 1);
}

/** @brief Number of rows held by segment @p j. */
static inline size_t soa_storage_segment_rows(const GV_SoAStorage *s, size_t j) {
    if (j >= s->ladder) return (size_t)1 << s->seg_shift;
    return (size_t)1 << (j == 0 ? s->first_shift : s->first_shift + (unsigned)j - 1);
}

/** @brief Segment holding row @p i (< capacity); @p off receives the in-segment offset. */
static inline GV_SoASegment *soa_storage_seg(const GV_SoAStorage *s, size_t i, size_t *off) {
    return &s->segs[soa_storage_locate(s, i, off)];
}

/** @brief Vector of row @p i (< capacity); stable for the storage's lifetime. */
static inline const float *soa_storage_row(const GV_SoAStorage *s, size_t i) {
    size_t off;
    const GV_SoASegment *g = soa_storage_seg(s, i, &off);
    return g->data + off * s->dimension;
}

/** @brief Mutable vector of row @p i (< capacity). */
static inline float *soa_storage_row_mut(GV_SoAStorage *s, size_t i) {
    size_t off;
    GV_SoASegment *g = soa_storage_seg(s, i, &off);
    return g->data + off * s->dimension;
}

/** @brief Segment cache for row-at-a-time walks; zero-initialize before first use. */
typedef struct {
    const GV_SoASegment *seg;
    size_t lo;                     /**< First row of the cached segment. */
    size_t hi;                     /**< One past its last row. */
} GV_SoACursor;

/** @brief Segment holding row @p i (< capacity) through cursor @p c; @p off receives the offset. */
static inline const GV_SoASegment *soa_storage_cursor(const GV_SoAStorage *s, GV_SoACursor *c,
                                                      size_t i, size_t *off) {
    if (c->seg == NULL || i - c->lo >= c->hi - c->lo) {
        size_t o;
        size_t j = soa_storage_locate(s, i, &o);
        c->seg = &s->segs[j];
        c->lo = i - o;
        c->hi = c->lo + soa_storage_segment_rows(s, j);
    }
    *off = i - c->lo;
    return c->seg;
}

/**
 * @brief Contiguous run of rows starting at row @p i.
 * @param n Receives the run length, 0 when @p i >= count.
 * @return Row @p i, or NULL when @p i >= count.
 */
static inline const float *soa_storage_run(const GV_SoAStorage *s, size_t i, size_t *n) {
    if (i >= s->count) {
        *n = 0;
        return NULL;
    }
    size_t off;
    size_t j = soa_storage_locate(s, i, &off);
    size_t left = soa_storage_segment_rows(s, j) - off;
    size_t rem = s->count - i;
    *n = left < rem ? left : rem;
    return s->segs[j].data + off * s->dimension;
}

/**
 * @brief Create a new SoA storage with the given dimension and initial capacity.
 *
 * @param dimension Vector dimensionality; must be > 0.
 * @param initial_capacity Initial capacity (number of vectors); 0 uses default (1024).
 * @return Allocated storage or NULL on failure.
 */
GV_SoAStorage *soa_storage_create(size_t dimension, size_t initial_capacity);

/**
 * @brief Route SoA heap growth through @p db's memory pool (gv_db_alloc/realloc).
 */
void soa_storage_bind_database(GV_SoAStorage *storage, struct GV_Database *db);

/**
 * @brief Destroy SoA storage and free all resources.
 *
 * @param storage Storage to destroy; safe to call with NULL.
 */
void soa_storage_destroy(GV_SoAStorage *storage);

/**
 * @brief Fill an empty storage with @p rows rows whose vectors are the rows x dimension floats at @p src.
 *
 * Full, 64-byte aligned segments keep their vectors in place at @p src; the rest are copied. When
 * @p map_len is nonzero, @p map_base is a private mapping covering @p src that the storage owns from
 * then on (unmapped on destroy, also on failure). Rows start live with no metadata.
 */
int soa_storage_adopt_rows(GV_SoAStorage *storage, float *src, size_t rows, void *map_base, size_t map_len);

/**
 * @brief Copy the adopted mapping into private memory on a background thread, so reclaim
 *        cannot drop vectors that hot loops read. Without it, unmodified rows stay file-backed.
 */
void soa_storage_pin(GV_SoAStorage *storage);

/**
 * @brief Add a vector to the storage.
 *
 * @param storage Target storage; must be non-NULL.
 * @param data Pointer to dimension floats to copy.
 * @param metadata Optional metadata to attach; ownership transferred if non-NULL.
 * @return Vector index (>= 0) on success, or (size_t)-1 on failure.
 */
size_t soa_storage_add(GV_SoAStorage *storage, const float *data, GV_Metadata *metadata);

/**
 * @brief Get a pointer to the data for a vector at the given index.
 *
 * The returned pointer is stable until the storage is destroyed.
 *
 * @param storage Storage to query; must be non-NULL.
 * @param index Vector index; must be < storage->count.
 * @return Pointer to the vector's data, or NULL on invalid index.
 */
const float *soa_storage_get_data(const GV_SoAStorage *storage, size_t index);

/**
 * @brief Get metadata for a vector at the given index.
 *
 * @param storage Storage to query; must be non-NULL.
 * @param index Vector index; must be < storage->count.
 * @return Metadata pointer (may be NULL if no metadata), or NULL on invalid index.
 */
GV_Metadata *soa_storage_get_metadata(const GV_SoAStorage *storage, size_t index);

/**
 * @brief Create a GV_Vector view of a vector in SoA storage (for compatibility).
 *
 * This creates a lightweight view that points into the SoA storage.
 * The returned vector should NOT be destroyed with vector_destroy.
 * It is only valid while the storage exists.
 *
 * @param storage Storage to query; must be non-NULL.
 * @param index Vector index; must be < storage->count.
 * @param out_vector Output pointer to fill; must be non-NULL.
 * @return 0 on success, -1 on invalid arguments.
 */
int soa_storage_get_vector_view(const GV_SoAStorage *storage, size_t index, GV_Vector *out_vector);

/**
 * @brief Get the current count of vectors in storage.
 *
 * @param storage Storage to query; must be non-NULL.
 * @return Number of vectors stored.
 */
size_t soa_storage_count(const GV_SoAStorage *storage);

/**
 * @brief Get the dimension of vectors in storage.
 *
 * @param storage Storage to query; must be non-NULL.
 * @return Vector dimension.
 */
size_t soa_storage_dimension(const GV_SoAStorage *storage);

/**
 * @brief Mark a vector as deleted.
 *
 * @param storage Storage to modify; must be non-NULL.
 * @param index Vector index to mark as deleted; must be < storage->count.
 * @return 0 on success, -1 on invalid arguments.
 */
int soa_storage_mark_deleted(GV_SoAStorage *storage, size_t index);

/**
 * @brief Check if a vector is deleted.
 *
 * @param storage Storage to query; must be non-NULL.
 * @param index Vector index to check; must be < storage->count.
 * @return 1 if deleted, 0 if active, -1 on invalid arguments.
 */
int soa_storage_is_deleted(const GV_SoAStorage *storage, size_t index);

/** @brief MVCC create/delete commit version for a vector (0 if none / out of range). */
uint64_t soa_storage_create_version(const GV_SoAStorage *storage, size_t index);
uint64_t soa_storage_delete_version(const GV_SoAStorage *storage, size_t index);

/** @brief Stamp the MVCC create/delete commit version for a vector. */
void soa_storage_set_create_version(GV_SoAStorage *storage, size_t index, uint64_t version);
void soa_storage_set_delete_version(GV_SoAStorage *storage, size_t index, uint64_t version);

/**
 * @brief Update vector data at a given index.
 *
 * @param storage Storage to modify; must be non-NULL.
 * @param index Vector index to update; must be < storage->count.
 * @param data Pointer to dimension floats to copy.
 * @return 0 on success, -1 on invalid arguments.
 */
int soa_storage_update_data(GV_SoAStorage *storage, size_t index, const float *data);

/**
 * @brief Update metadata for a vector at a given index.
 *
 * Ownership of the new metadata is transferred to the storage.
 * Old metadata is freed.
 *
 * @param storage Storage to modify; must be non-NULL.
 * @param index Vector index to update; must be < storage->count.
 * @param metadata New metadata to attach; ownership transferred if non-NULL.
 * @return 0 on success, -1 on invalid arguments.
 */
int soa_storage_update_metadata(GV_SoAStorage *storage, size_t index, GV_Metadata *metadata);

/**
 * @brief Ensure storage can hold at least @p min_capacity vectors.
 *
 * No-op if already large enough.
 *
 * @param storage Storage to grow; must be non-NULL.
 * @param min_capacity Minimum capacity (number of vectors) to guarantee.
 * @return 0 on success, -1 on invalid arguments or allocation failure.
 */
int soa_storage_reserve(GV_SoAStorage *storage, size_t min_capacity);

/**
 * @brief Build a new storage holding deep copies of the live rows of @p src, in order.
 * @param db Memory pool owner for the copy; may be NULL.
 * @param index_map src->count entries; receives each row's new index, or (size_t)-1 if deleted.
 * @return New storage, or NULL on allocation failure.
 */
GV_SoAStorage *soa_storage_compact_copy(const GV_SoAStorage *src, struct GV_Database *db,
                                        size_t *index_map);

int soa_storage_save(const GV_SoAStorage *storage, FILE *out, uint32_t version);
int soa_storage_load(GV_SoAStorage *storage, FILE *in, uint32_t version);

/**
 * @brief Refresh the insertion timestamp for a vector (e.g., after an update).
 *
 * @param storage Storage to modify; must be non-NULL.
 * @param index Vector index; must be < storage->count.
 * @param timestamp_ms New timestamp in milliseconds since epoch.
 * @return 0 on success, -1 on invalid arguments.
 */
int soa_storage_set_timestamp(GV_SoAStorage *storage, size_t index, uint64_t timestamp_ms);

#ifdef __cplusplus
}
#endif

#endif


