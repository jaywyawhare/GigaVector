#ifndef GIGAVECTOR_GV_POST_LIST_H
#define GIGAVECTOR_GV_POST_LIST_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file post_list.h
 * @brief Sorted postings in blocks of at most 256, each with the bounds top-k evaluation prunes on.
 *
 * A block stores document numbers as 2- or 4-byte offsets from its first document, then one value per
 * posting: a count in 1 or 4 bytes, or a float. Position lists of the postings follow in a separate buffer.
 */

#define GV_POST_BLOCK 256u

typedef struct {
    uint32_t first, last;   /**< First and last document number. */
    float hi, lo;           /**< Largest and smallest impact ever added; removals may leave them loose. */
    uint16_t count, cap;    /**< Postings stored and allocated; cap 0 while data belongs to a snapshot. */
    uint8_t doc_w, val_w;   /**< Bytes per document offset (2 or 4) and per value (1 or 4). */
    uint8_t *data;          /**< cap (count when mapped) offsets, then as many values. */
} GV_PostBlock;

/** Positions of a block's postings: per posting its value many varint deltas. */
typedef struct {
    uint8_t *data;
    uint32_t len, cap;      /**< Bytes used and allocated; cap 0 while data belongs to a snapshot. */
} GV_PosBlock;

typedef struct {
    GV_PostBlock *blk;
    GV_PosBlock *pos;       /**< Parallel to blk, or NULL without positions. */
    uint32_t n, cap;
    size_t count;
} GV_PostList;

typedef struct {
    uint32_t val;           /**< Count, or the bits of a float. */
    float impact;
    const uint8_t *pos;     /**< Encoded positions, or NULL. */
    uint32_t pos_len;
} GV_Post;

static inline uint32_t gv_post_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float gv_post_float(uint32_t u) {
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

/** @brief Postings the arrays of @p b are laid out for. */
static inline size_t gv_post_stride(const GV_PostBlock *b) { return b->cap ? b->cap : b->count; }

/** @brief Document of posting @p i. */
static inline uint32_t gv_post_doc(const GV_PostBlock *b, size_t i) {
    if (b->doc_w == 2) {
        uint16_t v;
        memcpy(&v, b->data + i * 2, 2);
        return b->first + v;
    }
    uint32_t v;
    memcpy(&v, b->data + i * 4, 4);
    return b->first + v;
}

/** @brief Value of posting @p i. */
static inline uint32_t gv_post_val(const GV_PostBlock *b, size_t i) {
    const uint8_t *v = b->data + gv_post_stride(b) * b->doc_w;
    uint32_t u;
    if (b->val_w == 1) return v[i];
    memcpy(&u, v + i * 4, 4);
    return u;
}

/** @brief Unpack the documents and values of @p b into arrays of GV_POST_BLOCK entries. */
static inline __attribute__((always_inline)) void gv_post_unpack(const GV_PostBlock *b, uint32_t *__restrict docs, uint32_t *__restrict vals) {
    uint32_t n = b->count, first = b->first;
    const uint8_t *__restrict v = b->data + gv_post_stride(b) * b->doc_w;
    if (b->doc_w == 2) {
        uint16_t d[GV_POST_BLOCK];
        memcpy(d, b->data, n * 2u);
        for (uint32_t i = 0; i < n; i++) docs[i] = first + d[i];
    } else {
        memcpy(docs, b->data, n * 4u);
        for (uint32_t i = 0; i < n; i++) docs[i] += first;
    }
    if (b->val_w == 4) memcpy(vals, v, n * 4u);
    else
        for (uint32_t i = 0; i < n; i++) vals[i] = v[i];
}

/** @brief Append @p v to @p p as a varint; returns the byte after it. */
static inline uint8_t *gv_varint_put(uint8_t *p, uint32_t v) {
    while (v >= 0x80) {
        *p++ = (uint8_t)(v | 0x80);
        v >>= 7;
    }
    *p++ = (uint8_t)v;
    return p;
}

/** @brief Read a varint of at most 5 bytes before @p end; NULL when it is cut off. */
static inline const uint8_t *gv_varint_get(const uint8_t *p, const uint8_t *end, uint32_t *v) {
    uint32_t r = 0;
    for (unsigned s = 0; s < 35 && p < end; s += 7) {
        uint8_t c = *p++;
        r |= (uint32_t)(c & 0x7F) << s;
        if (c < 0x80) {
            *v = r;
            return p;
        }
    }
    return NULL;
}

/** @brief Release everything @p l owns and empty it. */
void gv_post_free(GV_PostList *l);

/** @brief Insert the posting of the absent document @p doc; 0, 1 when it already has one, -1 when out of memory. */
int gv_post_add(GV_PostList *l, uint32_t doc, const GV_Post *p);

/** @brief Remove the posting of @p doc; 0, 1 when it has none, -1 when out of memory. */
int gv_post_remove(GV_PostList *l, uint32_t doc);

/** @brief First block at or after @p from whose last document is >= @p doc (l->n when none). */
uint32_t gv_post_block(const GV_PostList *l, uint32_t from, uint32_t doc);

/** @brief Posting of @p doc inside block @p b, or -1. */
int gv_post_in_block(const GV_PostBlock *b, uint32_t doc);

/** @brief Find the posting of @p doc: 1 with its block and index, else 0. */
int gv_post_find(const GV_PostList *l, uint32_t doc, uint32_t *block, uint32_t *index);

/** @brief Encoded positions of posting @p i of block @p bi; NULL when damaged or absent. */
const uint8_t *gv_post_positions(const GV_PostList *l, uint32_t bi, uint32_t i, uint32_t *len);

/** @brief Move every posting from document d to @p map[d], which keeps their order; 0, or -1 with @p l half done. */
int gv_post_renumber(GV_PostList *l, const uint32_t *map);

/** @brief 1 when the documents of @p b are ascending and end at its last document. */
int gv_post_block_valid(const GV_PostBlock *b);

/** @brief Heap bytes held by @p l. */
size_t gv_post_bytes(const GV_PostList *l);

#ifdef __cplusplus
}
#endif

#endif
