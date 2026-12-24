#ifndef GV_COLD_INTERNAL_H
#define GV_COLD_INTERNAL_H

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "core/memory.h"
#include "core/utils.h"
#include "index/cold_index.h"
#include "storage/object_store.h"

/**
 * @file cold_internal.h
 * @brief Shared types of the cold index: on-store formats, codec, disk cache and builder.
 */

#define COLD_PART_BYTES   ((size_t)64 << 20)
#define COLD_GET_BYTES    ((size_t)1 << 20)
#define COLD_HOLE_BYTES   ((size_t)2 << 20)
#define COLD_CONNECTIONS  128
#define COLD_TRIP_BYTES   ((size_t)16 << 20)
#define COLD_MAX_BLOCK    ((uint32_t)1 << 30)
#define COLD_PART_VECTORS 0x80000000u
#define COLD_PART_DOCS    0x40000000u
#define COLD_LIST_BYTES   24
#define COLD_ADDR_BYTES   12
#define COLD_BOUND_BYTES  64
#define COLD_POSTINGS     256
#define COLD_INFO_ROWS    256
#define COLD_INFO_BYTES   (COLD_INFO_ROWS * 12 + 4)
#define COLD_INFO_CHUNK   1024
#define COLD_SLOT_ROWS    32
#define COLD_SLOT_CHUNK   256
#define COLD_SLOT_HEAD    20
#define COLD_LIST_ROWS    250
#define COLD_LIST_LEAST   100
#define COLD_LIST_WIDE    4
#define COLD_MAX_TERM     256
#define COLD_MAX_KEY      1024
#define COLD_MAX_DIM      65536u
#define COLD_SEED         UINT64_C(0x67766331)

/** Random name of an immutable object. */
typedef struct {
    uint64_t hi;
    uint64_t lo;
} ColdId;

static inline int id_eq(ColdId a, ColdId b) {
    return a.hi == b.hi && a.lo == b.lo;
}

/** A block inside a segment: part number (COLD_PART_VECTORS or COLD_PART_DOCS marks its stream), offset and length. */
typedef struct {
    uint32_t part;
    uint32_t off;
    uint32_t len;
} ColdAddr;

/** @brief Write @p a as COLD_ADDR_BYTES bytes. */
static inline void cold_put_addr(uint8_t *p, ColdAddr a) {
    gv_put_u32(p, a.part);
    gv_put_u32(p + 4, a.off);
    gv_put_u32(p + 8, a.len);
}

static inline ColdAddr cold_get_addr(const uint8_t *p) {
    return (ColdAddr){gv_get_u32(p), gv_get_u32(p + 4), gv_get_u32(p + 8)};
}

/** Random rotation plus 1-bit residual code. */
typedef struct {
    size_t dim;
    size_t bits;
    size_t span;
    float *signs;
} ColdCodec;

/** One inverted list: where its codes and vectors are. The spread is known in directories and, since version 3, groups. */
typedef struct {
    ColdAddr codes;
    uint32_t rows;
    uint32_t vec_part;
    uint32_t vec_off;
    float spread;       /**< Mean squared distance of the rows from the centroid. */
} ColdList;

/** A loaded second-level block: lists and their centroids, as floats or, since version 3, as wide codes in slots. */
typedef struct {
    uint32_t count;
    ColdList *lists;
    float *centroids;
    uint8_t *codes;
} ColdGroup;

typedef struct {
    uint64_t first_id;
    uint32_t count;
    ColdAddr addr;
} ColdIdRun;

/** Decoded segment root. */
typedef struct {
    uint64_t rows;
    uint32_t nlist;
    uint32_t ngroups;
    uint32_t nruns;
    ColdAddr aux;       /**< Directory of attributes and text; length 0 without any. */
    float *centers;
    ColdAddr *groups;
    ColdIdRun *runs;
} ColdRoot;

/** Column pointers into a verified codes block. */
typedef struct {
    size_t rows;
    const uint8_t *ids;
    const uint8_t *add;
    const uint8_t *scale;
    const uint8_t *vec_crc;
    const uint8_t *codes;
} ColdCodes;

/** Growable output buffer; @c failed latches the first failure. */
typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    int failed;
} ColdOut;

/** Bounded input; @c bad latches the first overrun, after which every read yields zero. */
typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int bad;
} ColdIn;

/** @brief Room for @p n more bytes, or NULL. */
static inline uint8_t *cold_out(ColdOut *o, size_t n) {
    if (o->failed) return NULL;
    if (o->len + n > o->cap) {
        size_t cap = o->cap ? o->cap + o->cap / 2 : 16;
        while (cap < o->len + n) cap *= 2;
        uint8_t *nb = (uint8_t *)gv_realloc(o->buf, cap);
        if (!nb) {
            o->failed = 1;
            return NULL;
        }
        o->buf = nb;
        o->cap = cap;
    }
    o->len += n;
    return o->buf + o->len - n;
}

static inline void cold_out_bytes(ColdOut *o, const void *data, size_t n) {
    uint8_t *p = n ? cold_out(o, n) : NULL;
    if (p) memcpy(p, data, n);
}

static inline void cold_out_u8(ColdOut *o, uint8_t v) {
    cold_out_bytes(o, &v, 1);
}

static inline void cold_out_u32(ColdOut *o, uint32_t v) {
    uint8_t *p = cold_out(o, 4);
    if (p) gv_put_u32(p, v);
}

static inline void cold_out_u64(ColdOut *o, uint64_t v) {
    uint8_t *p = cold_out(o, 8);
    if (p) gv_put_u64(p, v);
}

static inline void cold_out_f64(ColdOut *o, double v) {
    uint64_t bits;
    memcpy(&bits, &v, 8);
    cold_out_u64(o, bits);
}

static inline void cold_out_varint(ColdOut *o, uint64_t v) {
    uint8_t b[10];
    size_t n = 0;
    while (v >= 128) {
        b[n++] = (uint8_t)(v | 128);
        v >>= 7;
    }
    b[n++] = (uint8_t)v;
    cold_out_bytes(o, b, n);
}

static inline void cold_out_addr(ColdOut *o, ColdAddr a) {
    uint8_t *p = cold_out(o, COLD_ADDR_BYTES);
    if (p) cold_put_addr(p, a);
}

/** @brief Length-prefixed string with its terminator, so a reader can use it in place. */
static inline void cold_out_str(ColdOut *o, const char *s, size_t n) {
    cold_out_varint(o, n);
    cold_out_bytes(o, s, n);
    cold_out_u8(o, 0);
}

/** @brief The next @p n bytes, or NULL. */
static inline const uint8_t *cold_in(ColdIn *in, uint64_t n) {
    if (in->bad || n > (uint64_t)(in->end - in->p)) {
        in->bad = 1;
        return NULL;
    }
    in->p += n;
    return in->p - n;
}

static inline uint8_t cold_in_u8(ColdIn *in) {
    const uint8_t *p = cold_in(in, 1);
    return p ? *p : 0;
}

static inline uint32_t cold_in_u32(ColdIn *in) {
    const uint8_t *p = cold_in(in, 4);
    return p ? gv_get_u32(p) : 0;
}

static inline uint64_t cold_in_u64(ColdIn *in) {
    const uint8_t *p = cold_in(in, 8);
    return p ? gv_get_u64(p) : 0;
}

static inline double cold_in_f64(ColdIn *in) {
    uint64_t bits = cold_in_u64(in);
    double v;
    memcpy(&v, &bits, 8);
    return v;
}

static inline uint64_t cold_in_varint(ColdIn *in) {
    uint64_t v = 0;
    for (int shift = 0; shift < 64 && !in->bad && in->p < in->end; shift += 7) {
        uint8_t b = *in->p++;
        v |= (uint64_t)(b & 127) << shift;
        if (!(b & 128)) return v;
    }
    in->bad = 1;
    return 0;
}

static inline ColdAddr cold_in_addr(ColdIn *in) {
    const uint8_t *p = cold_in(in, COLD_ADDR_BYTES);
    return p ? cold_get_addr(p) : (ColdAddr){0, 0, 0};
}

/** @brief String written by cold_out_str(), in place; NULL when malformed. */
static inline const char *cold_in_str(ColdIn *in) {
    uint64_t n = cold_in_varint(in);
    const uint8_t *p = n < UINT32_MAX ? cold_in(in, n + 1) : NULL;
    if (!p || p[n] || memchr(p, 0, (size_t)n)) {
        in->bad = 1;
        return NULL;
    }
    return (const char *)p;
}

/** Which rows a stored row set covers without being read. */
typedef enum { COLD_SET_NONE = 0, COLD_SET_ALL, COLD_SET_STORED } ColdSetKind;

typedef struct {
    ColdSetKind kind;
    ColdAddr addr;
} ColdSet;

/** One sorted block of attribute values and the closed bounds of what is in it. */
typedef struct {
    ColdAddr addr;
    int numeric;
    double lo;
    double hi;
    const char *first;
    const char *last;
    uint32_t slot;      /**< Slot of the block's first ordered row. */
} ColdValueBlock;

typedef struct {
    const char *name;
    ColdSet present;
    ColdSet number;     /**< Rows with a value that starts with a number. */
    uint32_t nblocks;
    ColdValueBlock *blocks;
    uint32_t slot_max;  /**< Values with at most this many rows have them, in value order, in the key's slots; 0 without slots. */
    uint32_t nslots;
    uint32_t nslot_chunks;
    ColdAddr *slots;    /**< Up to COLD_SLOT_CHUNK codes blocks of COLD_SLOT_ROWS rows, then as many refining blocks. */
} ColdKey;

typedef struct {
    ColdAddr addr;
    const char *first;
} ColdDictBlock;

/** Directory of a segment's, or a pending log's, attributes and text. Strings point into @c bytes. */
typedef struct {
    uint8_t *bytes;
    uint8_t *image;       /**< Every block, when they are in memory rather than in the store. */
    uint32_t format;
    uint32_t rows;
    uint32_t nlists;
    uint32_t ngroups;
    ColdList *lists;
    float spread_sd;       /**< Typical deviation, within a list, of a row's squared distance from the centroid. */
    uint32_t *list_first;  /**< First row of each list, plus the row count. */
    uint32_t *group_first; /**< First list of each group, plus the list count. */
    uint32_t nchunks;
    ColdAddr *info;        /**< Runs of COLD_INFO_CHUNK row blocks. */
    ColdAddr docs;
    uint64_t text_rows;
    uint64_t text_tokens;
    uint32_t ndict;
    ColdDictBlock *dict;
    uint32_t nkeys;
    ColdKey *keys;
} ColdAux;

/** A term's entry in a dictionary block; @c data is its postings (inline) or its block table. */
typedef struct {
    uint64_t df;
    int is_inline;
    ColdAddr region;
    ColdIn data;
} ColdTerm;

/** One block of postings: rows in (prev, last], bounds for any score in it, and one posting that is in it. */
typedef struct {
    uint32_t prev;
    uint32_t last;
    uint32_t count;
    uint32_t off;
    uint32_t len;
    uint32_t max_tf;
    uint32_t min_dl;
    uint32_t best_tf;
    uint32_t best_dl;
    uint32_t crc;
} ColdPostBlock;

/** One posting of a term. */
typedef struct {
    uint32_t row;
    uint32_t tf;
    uint32_t dl;
} ColdPost;

/** What a finished segment build hands to the publisher. */
typedef struct {
    ColdId id;
    uint64_t rows;
    uint8_t *root;
    size_t root_len;
    uint64_t *ids;
    uint32_t parts[3];
} ColdBuilt;

/** @brief CRC-32 of a buffer. */
uint32_t gv_cold_crc(const void *data, size_t len);
/** @brief Fresh random id; 0 or -1. */
int gv_cold_id_new(ColdId *id);
/** @brief gv_alloc'd "<prefix>/<id><suffix>", or NULL. */
char *gv_cold_key(const char *prefix, ColdId id, const char *suffix);
/** @brief gv_alloc'd key of segment part @p part, or NULL. */
char *gv_cold_part_key(const char *prefix, ColdId id, uint32_t part);
/** @brief Create a scratch file in @p tmp_dir; 0 or -1. Either way *@p f and *@p path go to gv_cold_spool_close(). */
int gv_cold_spool_open(const char *tmp_dir, FILE **f, char **path);
/** @brief Close and delete a scratch file; NULLs are fine. */
void gv_cold_spool_close(FILE *f, char *path);
/** @brief qsort comparator for uint64_t. */
int gv_cold_cmp_u64(const void *a, const void *b);
/** @brief 1 when sorted @p ids holds @p id. */
int gv_cold_has_id(const uint64_t *ids, size_t n, uint64_t id);

/** @brief Prepare the rotation every segment of dimension @p dim uses; 0 or -1. */
int gv_cold_codec_init(ColdCodec *c, size_t dim);
void gv_cold_codec_free(ColdCodec *c);
/** @brief Rotate @p src (dim floats) into @p dst (bits floats). */
void gv_cold_rotate(const ColdCodec *c, const float *src, float *dst);
/** @brief Encode a residual given its rotated form and the rotated centroid. */
void gv_cold_encode(const ColdCodec *c, const float *rot_residual, const float *rot_center, uint8_t *code,
                    float *add, float *scale);
/** @brief Byte lookup table (bits / 8 x 256 floats) of the rotated query; returns the sum of its components. */
float gv_cold_build_lut(const ColdCodec *c, const float *rot_query, float *lut);
/** @brief Estimated squared L2, less |row|^2 for the dot metric, of every row of @p b into @p out. */
void gv_cold_score(const ColdCodec *c, const ColdCodes *b, const float *lut, float sum, float center_l2, float *out);

/** @brief Bytes of a centroid in a group: squared norm, spread, a zero, two factors and COLD_LIST_WIDE bits per dimension. */
static inline size_t cold_centroid_bytes(size_t bits) {
    return COLD_SLOT_HEAD + bits * COLD_LIST_WIDE / 8;
}

/** @brief Bytes of one row of a refining block: two factors and the low bits. */
static inline size_t cold_fine_bytes(size_t bits) {
    return 8 + bits / 8;
}

/** @brief Bytes of one slot: id, vector checksum, two factors and a sign per dimension, then its row of a refining block. */
static inline size_t cold_slot_bytes(size_t bits) {
    return COLD_SLOT_HEAD + bits / 8 + cold_fine_bytes(bits);
}

/** @brief Bytes of a checksummed refining block. */
static inline size_t cold_fine_block(size_t bits) {
    return COLD_SLOT_ROWS * cold_fine_bytes(bits) + 4;
}

/** A rotated query as integers, for the codes of centroids. */
typedef struct {
    int16_t *q;
    float step;
    float sum;
} ColdWideQuery;

/** @brief Rows per list for a segment of @p rows rows: fewer in small ones, whose lists would each mix many clusters. */
size_t gv_cold_auto_rows(uint64_t rows);
/** @brief gv_cold_encode() with COLD_LIST_WIDE bits per dimension. */
void gv_cold_encode_wide(const ColdCodec *c, const float *rot_residual, const float *rot_center, uint8_t *code, float *add,
                         float *scale);
/** @brief Prepare @p rot_query, its integers going to @p q (bits of them). */
void gv_cold_wide_query(const ColdCodec *c, const float *rot_query, int16_t *q, ColdWideQuery *out);
/** @brief Low bits and factors that make the signs of gv_cold_encode() a 2-bit code; subtract @p less from the constant one. */
void gv_cold_encode_fine(const ColdCodec *c, const float *rot_residual, const float *rot_center, float less, uint8_t *fine);
/** @brief gv_cold_score() of one row from its @p signs and its row of a refining block. */
float gv_cold_score_fine(const ColdCodec *c, const uint8_t *signs, const uint8_t *fine, const float *lut, float sum,
                         float center_l2);

/** @brief Bytes of a codes block of @p rows rows. */
size_t gv_cold_codes_size(size_t rows, size_t bits);
/** @brief Lay out @p buf as a codes block. */
void gv_cold_codes_map(ColdCodes *b, const uint8_t *buf, size_t rows);
/** @brief Append a version 3 group around @p center, checksum included; 0 or -1. */
int gv_cold_group_encode(const ColdCodec *c, ColdOut *out, const ColdList *lists, const float *centroids, const float *center,
                         size_t count);
/** @brief Parse a verified group block of a version @p version segment; NULL when malformed. */
ColdGroup *gv_cold_group_decode(const uint8_t *buf, size_t len, size_t dim, size_t bits, uint32_t version);
/** @brief Squared distance of list @p i's centroid from @p query, @p center_l2 being the group center's; its squared norm goes to *@p norm. */
float gv_cold_group_l2(const ColdCodec *c, const ColdGroup *g, size_t i, const float *query, const ColdWideQuery *wide,
                       float center_l2, float *norm);
void gv_cold_group_free(ColdGroup *g);
/** @brief Write @p count list entries of COLD_LIST_BYTES each. */
void gv_cold_lists_encode(uint8_t *p, const ColdList *lists, size_t count);
/** @brief Read list entries; 1, or 0 when any is inconsistent with @p dim and @p bits (0 skips that check). */
int gv_cold_lists_decode(const uint8_t *p, ColdList *lists, size_t count, size_t dim, size_t bits);
/** @brief gv_alloc'd serialized root of the current version, length in *@p len, or NULL. */
uint8_t *gv_cold_root_encode(const ColdRoot *r, size_t dim, size_t *len);
/** @brief Parse a root written by format @p version; 0 or -1. */
int gv_cold_root_decode(ColdRoot *r, const uint8_t *buf, size_t len, size_t dim, uint32_t version);
void gv_cold_root_free(ColdRoot *r);
/** @brief Round each row of @p v to half precision and back, as a reader will see it. */
void gv_cold_round_f16(float *v, size_t rows, size_t dim);
/** @brief 1 when @p v is finite and so short that squared distances between such rows fit in a float. */
int gv_cold_row_fits(const float *v, size_t dim);

/** @brief Append the stored form of @p doc to @p out; 0, or -1 when it is not storable. */
int gv_cold_record_encode(ColdOut *out, const GV_ColdDoc *doc);

/** Puts a finished block somewhere; its address goes to *@p at. 0 or -1. */
typedef int (*ColdSink)(void *arg, const void *data, size_t len, ColdAddr *at);

/** Turns records into attribute and text indexes, spilling to disk beyond a memory limit. */
typedef struct ColdInverter ColdInverter;

ColdInverter *gv_cold_inverter_new(const char *tmp_dir, size_t max_bytes);
void gv_cold_inverter_free(ColdInverter *v);
/** @brief Index record @p rec as row @p row; rows must ascend. 0 or -1. */
int gv_cold_inverter_add(ColdInverter *v, uint32_t row, const uint8_t *rec, size_t len);
/** Where the slots of the ordered keys come from; at most @c budget of them are written. */
typedef struct {
    size_t bits;
    uint64_t budget;
    int (*read)(void *arg, const uint32_t *rows, size_t n, uint8_t *out);
    void *arg;
} ColdSlotSource;

/** @brief Write every block through @p sink and append the directory's text and key sections to @p dir. No slots if @p slots is NULL. 0 or -1. */
int gv_cold_inverter_finish(ColdInverter *v, uint32_t rows, ColdSink sink, void *arg, const ColdSlotSource *slots, ColdOut *dir);
/** @brief Index the records of a pending log, all in memory; NULL when malformed or out of memory. */
ColdAux *gv_cold_aux_from_log(const uint8_t *extra, size_t len, uint32_t rows);

/** @brief Start a directory: lists of each group, row blocks and record blocks. Zero lists for a log. */
void gv_cold_aux_begin(ColdOut *dir, uint32_t rows, const ColdList *lists, uint32_t nlists, float spread_sd,
                       const uint32_t *group_lists, uint32_t ngroups, const ColdAddr *info, uint32_t nchunks, ColdAddr docs);
/** @brief Parse a directory, taking over @p bytes (freed on failure); @p bits 0 skips checks against the codec. NULL when malformed. */
ColdAux *gv_cold_aux_decode(uint8_t *bytes, size_t len, size_t dim, size_t bits);
void gv_cold_aux_free(ColdAux *a);
/** @brief Encode the set bits of @p bits, in the smallest of three forms. */
void gv_cold_rows_encode(ColdOut *out, const uint64_t *bits, uint32_t rows);
/** @brief Union an encoded row set into @p bits; 0, or -1 when malformed. */
int gv_cold_rows_decode(ColdIn *in, uint32_t rows, uint64_t *bits);
/** @brief Union the rows of every value @p match accepts (NULL for all) into @p bits; 0, or -1 when malformed. */
int gv_cold_values_scan(const uint8_t *buf, size_t len, const ColdAux *a, int (*match)(const void *arg, const char *value),
                        const void *arg, uint64_t *bits);
/** Receives a row and its slot. */
typedef void (*ColdSlotFn)(void *arg, uint32_t row, uint32_t slot);
/** @brief Report the slot of every ordered row in block @p b of key @p k whose value @p match accepts; 0, or -1 when malformed. */
int gv_cold_values_slots(const uint8_t *buf, size_t len, const ColdAux *a, const ColdKey *k, const ColdValueBlock *b,
                         int (*match)(const void *arg, const char *value), const void *match_arg, uint64_t *scratch, ColdSlotFn fn,
                         void *arg);
/** @brief Look @p term up in a dictionary block; 1 and *@p out, 0 when absent, -1 when malformed. */
int gv_cold_dict_find(const uint8_t *buf, size_t len, const char *term, ColdTerm *out);
/** @brief Append to @p out the address of every posting region a dictionary block names; 0, or -1 when malformed. */
int gv_cold_dict_regions(const uint8_t *buf, size_t len, ColdOut *out);
/** @brief Parse a term's block table into @p out (one per COLD_POSTINGS postings); 0, or -1 when malformed. */
int gv_cold_post_blocks(const ColdTerm *t, uint32_t rows, ColdPostBlock *out);
/** @brief Decode @p count postings of rows after @p prev (UINT32_MAX before the first); 0, or -1 when malformed. */
int gv_cold_posts_decode(const uint8_t *buf, size_t len, uint32_t count, uint32_t prev, uint32_t rows, ColdPost *out);

typedef struct ColdCache ColdCache;

/** Cache key: an object part and the offset a block starts at. */
typedef struct {
    ColdId id;
    uint32_t part;
    uint32_t off;
} ColdCacheKey;

/** Where a cached block's bytes are. */
typedef struct {
    int fd;
    uint64_t pos;
    uint32_t len;
} ColdCacheHit;

/** @brief Open the cache in @p dir, keeping blocks from earlier runs; NULL when the directory is unusable or in use. */
ColdCache *gv_cold_cache_open(const char *dir, uint64_t max_bytes);
void gv_cold_cache_close(ColdCache *c);
/** @brief Find @p key; 1 and *@p hit, or 0. The bytes may be recycled at any time, so readers must verify them. */
int gv_cold_cache_find(ColdCache *c, const ColdCacheKey *key, ColdCacheHit *hit);
/** @brief Store a block; failures only cost a later refetch. */
void gv_cold_cache_put(ColdCache *c, const ColdCacheKey *key, const void *data, uint32_t len);
/** @brief Forget @p key. */
void gv_cold_cache_drop(ColdCache *c, const ColdCacheKey *key);
/** @brief Largest block the cache accepts. */
uint32_t gv_cold_cache_max_block(const ColdCache *c);

/** Fill up to @p max rows; the record of row i is the next @p rec_len[i] bytes of @p records. Count, 0 or negative. */
typedef long (*ColdRowSource)(void *arg, size_t max, uint64_t *ids, float *vectors, ColdOut *records, uint32_t *rec_len);

/** Inputs of one segment build. */
typedef struct {
    GV_ObjectStore *store;
    const char *prefix;
    const char *tmp_dir;
    size_t dim;
    GV_DistanceType metric;
    size_t rows_per_list;     /**< 0 picks gv_cold_auto_rows(). */
    size_t threads;
    size_t filter_copies;
    ColdRowSource next;
    int (*alive)(void *arg);  /**< Called before every upload; nonzero aborts the build. */
    void *arg;
} ColdBuildSpec;

/** @brief Build and upload a segment from @p s->next, later rows winning over earlier ones with the same id. 0 or -1. */
int gv_cold_build(const ColdBuildSpec *s, ColdBuilt *out);
void gv_cold_built_free(ColdBuilt *b);
/** @brief Delete the uploaded parts of a segment that was never published. */
void gv_cold_built_discard(const ColdBuildSpec *s, const ColdBuilt *b);

/** @brief Run @p fn(arg, i) for i in [0, n) on up to @p threads threads; -1 if any call returned non-zero. */
int gv_cold_parallel(size_t threads, size_t n, int (*fn)(void *arg, size_t i), void *arg);

#endif
