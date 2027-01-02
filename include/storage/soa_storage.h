#ifndef GIGAVECTOR_GV_SOA_STORAGE_H
#define GIGAVECTOR_GV_SOA_STORAGE_H

#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include "core/types.h"
#include "storage/page_file.h"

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
    size_t map_len;                /**< Bytes of the row file mapped at data, 0 when data is not in a row file. */
    uint64_t file_off;             /**< Offset of data in the row file when map_len is nonzero. */
} GV_SoASegment;

/**
 * @brief Segmented Structure-of-Arrays storage for dense vectors with stable row pointers.
 */
typedef struct {
    size_t dimension;              /**< Dimensionality of all vectors. */
    size_t count;                  /**< Current number of vectors stored. */
    size_t capacity;               /**< Rows backed by allocated segments. */
    size_t deleted_count;          /**< Number of slots in [0, count) whose deleted flag is set. */
    size_t version_deleted;        /**< Rows a transaction deleted that are not yet marked deleted. */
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
    GV_PageFile *pf;               /**< Snapshot whose sections back the first pf_rows rows, or NULL. */
    size_t pf_rows;                /**< Rows whose vectors came from pf and are verified on first use. */
    uint64_t pf_off;               /**< File offset of row 0's vector in pf. */
    GV_PfRegion pf_region;         /**< Private mapping of the vector section. */
    float *pf_zero;                /**< Zero row returned in place of a row that failed verification. */
    const uint8_t *pf_meta_off;    /**< pf_rows + 1 little-endian u64 offsets into pf_meta. */
    const uint8_t *pf_meta;        /**< Serialized metadata of the first pf_rows rows. */
    uint64_t pf_meta_off_at;       /**< File offset of pf_meta_off. */
    uint64_t pf_meta_at;           /**< File offset of pf_meta. */
    uint64_t pf_meta_len;          /**< Bytes in pf_meta. */
    void *row_file;                /**< Unlinked scratch file that new and changed vectors live in, or NULL. */
    struct GV_SoAWatch *watch;     /**< Told about every change to existing rows (soa_watch.h), or NULL. */
    float norm2;                   /**< Squared length of the first nonzero row seen, 0 before it. */
    uint32_t zero_rows;            /**< Live all-zero rows seen, at most; saturates. */
    int norm_mixed;                /**< Set once a row had another length than norm2. */
    int norm_busy;                 /**< Set while a thread measures adopted rows. */
    size_t norm_seen;              /**< Adopted rows measured so far. */
    size_t norm_todo;              /**< Rows that were adopted from a file without a record of their lengths. */
} GV_SoAStorage;

/** What is known of the lengths of the rows of a storage. */
typedef enum {
    GV_SOA_NORMS_UNKNOWN = 0,
    GV_SOA_NORMS_SHARED = 1,       /**< Every nonzero row has the length norm2, or there is none. */
    GV_SOA_NORMS_MIXED = 2
} GV_SoANorms;

/** @brief What is known of the row lengths, without reading a row. */
static inline GV_SoANorms soa_storage_norms(const GV_SoAStorage *s) {
    if (__atomic_load_n(&s->norm_mixed, __ATOMIC_ACQUIRE)) return GV_SOA_NORMS_MIXED;
    return __atomic_load_n(&s->norm_seen, __ATOMIC_ACQUIRE) >= s->norm_todo ? GV_SOA_NORMS_SHARED : GV_SOA_NORMS_UNKNOWN;
}

/** @brief Measure the next run of adopted rows unless they are unread or another thread is at it; shared access. */
void soa_storage_learn_norms(GV_SoAStorage *s);

/** @brief Take the row lengths a snapshot recorded; for a storage whose rows were just adopted. */
void soa_storage_set_norms(GV_SoAStorage *s, GV_SoANorms norms, float norm2, uint32_t zero_rows);

/** Marks a row whose metadata is still only in the snapshot. */
#define GV_SOA_META_LAZY ((GV_Metadata *)(uintptr_t)1)

/** @brief Verify the snapshot bytes behind row @p i's vector; 0, or -1 when the snapshot is damaged. */
static inline int soa_storage_touch(const GV_SoAStorage *s, size_t i) {
    if (!gv_pf_pending(s->pf) || i >= s->pf_rows) return 0;
    return gv_pf_touch_slow(s->pf, s->pf_off + (uint64_t)i * s->dimension * sizeof(float),
                            s->dimension * sizeof(float));
}

/** @brief Start reading row @p i's vector when its snapshot pages have not been read yet. */
static inline void soa_storage_readahead(const GV_SoAStorage *s, size_t i) {
    if (gv_pf_pending(s->pf) && i < s->pf_rows)
        gv_pf_readahead(s->pf, s->pf_off + (uint64_t)i * s->dimension * sizeof(float), s->dimension * sizeof(float));
}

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

/** @brief Vector of row @p i (< capacity), or zeros when its snapshot page is damaged; stable for the storage's lifetime. */
static inline const float *soa_storage_row(const GV_SoAStorage *s, size_t i) {
    size_t off;
    if (soa_storage_touch(s, i) != 0) return s->pf_zero;
    const GV_SoASegment *g = soa_storage_seg(s, i, &off);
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
 * @param n Receives the run length, 0 when @p i >= count; a damaged snapshot yields zero rows one at a time.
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
    if (gv_pf_pending(s->pf) && i < s->pf_rows) {
        size_t rows = s->pf_rows - i < *n ? s->pf_rows - i : *n;
        uint64_t row = s->dimension * sizeof(float);
        if (gv_pf_touch_slow(s->pf, s->pf_off + i * row, rows * row) != 0) {
            *n = 1;
            return s->pf_zero;
        }
    }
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
 * @brief Fill an empty storage with @p rows rows of vectors at @p src, kept in place where aligned.
 * @param map_base - private mapping covering @p src, owned by the storage when @p map_len is nonzero
 */
int soa_storage_adopt_rows(GV_SoAStorage *storage, float *src, size_t rows, void *map_base, size_t map_len);

/**
 * @brief Fill an empty storage with @p rows rows kept in snapshot @p pf until they are used.
 * @param vec_id - section of rows x dimension floats, aligned to GV_PF_MAP_ALIGN
 * @param off_id - section of rows + 1 u64 offsets into section @p meta_id of serialized metadata lists
 */
int soa_storage_adopt_file(GV_SoAStorage *storage, GV_PageFile *pf, size_t rows, uint32_t vec_id,
                           uint32_t off_id, uint32_t meta_id);

/**
 * @brief Keep the vectors of an empty storage in a file under @p dir instead of on the heap.
 *
 * The file is unlinked as soon as it exists and holds nothing that must survive a restart. Rows stay readable
 * through the same stable pointers, but may be changed only by soa_storage_update_data().
 * @return 0, or -1 when the platform or @p dir cannot provide it; the storage then keeps using the heap.
 */
int soa_storage_use_file(GV_SoAStorage *storage, const char *dir);

/** @brief 1 when new vectors go to a row file. */
int soa_storage_file_backed(const GV_SoAStorage *storage);

/** @brief Read @p n consecutive vectors from row @p i on into @p out without mapping file-backed ones; 0 or -1. */
int soa_storage_read_rows(const GV_SoAStorage *storage, size_t i, size_t n, float *out);

/** @brief Copy the tombstone bytes of the first @p rows rows to @p out. */
void soa_storage_copy_deleted(const GV_SoAStorage *storage, size_t rows, uint8_t *out);

/** @brief Metadata of row @p index in @p out, NULL when it has none; -1 when it could not be read, by damage or memory. */
int soa_storage_read_metadata(const GV_SoAStorage *storage, size_t index, const GV_Metadata **out);

/** @brief 1 when row @p index still has its metadata only in the snapshot. */
int soa_storage_metadata_lazy(const GV_SoAStorage *storage, size_t index);

/** @brief Verified serialized metadata row @p index had in the snapshot it was loaded from; 0 or -1. */
int soa_storage_snapshot_metadata(const GV_SoAStorage *storage, size_t index, const uint8_t **p, size_t *n);

/** @brief Copy the adopted mapping into private memory on a background thread. */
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
 * @brief View of a stored vector; valid while the storage exists and not to be passed to vector_destroy().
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

/** @brief Append deep copies of rows [@p from, @p to) of @p src whose @p drop byte is zero, live, to @p dst; 0 or -1. */
int soa_storage_copy_kept(GV_SoAStorage *dst, const GV_SoAStorage *src, size_t from, size_t to, const uint8_t *drop);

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


