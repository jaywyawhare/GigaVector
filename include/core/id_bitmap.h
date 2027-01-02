#ifndef GIGAVECTOR_GV_ID_BITMAP_H
#define GIGAVECTOR_GV_ID_BITMAP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file id_bitmap.h
 * @brief Compact set of 64-bit ids: chunks by high 48 bits, each a sorted array or a bitmap of the low 16.
 *
 * Not internally locked; callers synchronize concurrent access.
 */
typedef struct GV_IdBitmap GV_IdBitmap;

/** @brief Create an empty bitmap. Returns NULL on OOM. */
GV_IdBitmap *gv_id_bitmap_create(void);

/** @brief Free a bitmap. Safe on NULL. */
void gv_id_bitmap_free(GV_IdBitmap *b);

/** @brief Add @p id to the set. Idempotent. Returns 0 on success, -1 on OOM. */
int gv_id_bitmap_add(GV_IdBitmap *b, uint64_t id);

/** @brief Remove @p id if present. Returns 0 on success. */
int gv_id_bitmap_remove(GV_IdBitmap *b, uint64_t id);

/** @brief Test membership. Returns 1 if present, else 0. */
int gv_id_bitmap_contains(const GV_IdBitmap *b, uint64_t id);

/** @brief Copy the membership of ids [@p base, @p base + 4096) into 64 words, @p base a multiple of 4096; returns how many are set. */
unsigned gv_id_bitmap_window(const GV_IdBitmap *b, uint64_t base, uint64_t out[64]);

/** @brief Smallest id >= @p id in the set, or UINT64_MAX. */
uint64_t gv_id_bitmap_next(const GV_IdBitmap *b, uint64_t id);

/** @brief Number of ids in the set. */
uint64_t gv_id_bitmap_cardinality(const GV_IdBitmap *b);

/** @brief Remove all ids, retaining the (now empty) bitmap. */
void gv_id_bitmap_clear(GV_IdBitmap *b);

/** @brief Deep copy. Returns NULL on OOM (or if @p b is NULL). */
GV_IdBitmap *gv_id_bitmap_clone(const GV_IdBitmap *b);

/** @brief In-place union: @c dst |= src. Returns 0 on success, -1 on OOM. */
int gv_id_bitmap_or_into(GV_IdBitmap *dst, const GV_IdBitmap *src);

/** @brief New bitmap equal to @c a & b (intersection). NULL on OOM. */
GV_IdBitmap *gv_id_bitmap_and(const GV_IdBitmap *a, const GV_IdBitmap *b);

/** @brief New bitmap equal to @c a | b (union). NULL on OOM. */
GV_IdBitmap *gv_id_bitmap_or(const GV_IdBitmap *a, const GV_IdBitmap *b);

/**
 * @brief Iterate over members in ascending order.
 * @param fn Callback invoked per id; return 0 to continue, non-zero to stop.
 * @return 0 if iteration completed, else the non-zero value that stopped it.
 */
int gv_id_bitmap_iterate(const GV_IdBitmap *b,
                         int (*fn)(uint64_t id, void *ctx), void *ctx);

/** Ids gathered in any order, one bit each; start from {0} and end with gv_id_bits_finish. */
typedef struct {
    uint64_t *bits;
    size_t words;
} GV_IdBits;

/** @brief Add @p id; 0, or -1 on OOM. */
int gv_id_bits_add(GV_IdBits *s, uint64_t id);
/** @brief Add every member of @p b; 0, or -1 on OOM. */
int gv_id_bits_or(GV_IdBits *s, const GV_IdBitmap *b);
/** @brief Add every member of @p plus that is not in @p minus, which may be NULL; 0, or -1 on OOM. */
int gv_id_bits_or_diff(GV_IdBits *s, const GV_IdBits *plus, const GV_IdBits *minus);
/** @brief Remove every member of @p b. */
void gv_id_bits_clear(GV_IdBits *s, const GV_IdBitmap *b);
/** @brief Number of ids in @p s. */
size_t gv_id_bits_count(const GV_IdBits *s);
/** @brief Test membership. */
static inline int gv_id_bits_has(const GV_IdBits *s, uint64_t id) {
    return id >> 6 < s->words && (s->bits[id >> 6] >> (id & 63) & 1);
}
/** @brief Remove @p id if present. */
static inline void gv_id_bits_remove(GV_IdBits *s, uint64_t id) {
    if (id >> 6 < s->words) s->bits[id >> 6] &= ~((uint64_t)1 << (id & 63));
}
/** @brief Release @p s and return its ids as a bitmap, NULL on OOM or when @p keep is 0. */
GV_IdBitmap *gv_id_bits_finish(GV_IdBits *s, int keep);

/** @brief Set bit @p id of the zeroed @p bits for every member below @p nbits. */
void gv_id_bitmap_to_bits(const GV_IdBitmap *b, uint64_t *bits, size_t nbits);

/** @brief Write up to @p n members spread evenly over the set to @p out, ascending; returns how many. */
size_t gv_id_bitmap_sample(const GV_IdBitmap *b, size_t n, uint64_t *out);

/**
 * @brief Serialize to a little-endian byte buffer of @p *out_len bytes that the caller frees with gv_free; 0 or -1.
 */
int gv_id_bitmap_serialize(const GV_IdBitmap *b, uint8_t **out, size_t *out_len);

/**
 * @brief New bitmap from a gv_id_bitmap_serialize() buffer, for the caller to free.
 *
 * Every field is checked before use, so truncated or corrupt input gives NULL.
 */
GV_IdBitmap *gv_id_bitmap_deserialize(const uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif
