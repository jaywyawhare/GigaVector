/**
 * @file id_bitmap.c
 * @brief 64-bit id set: key-sorted chunks, each a sorted array of up to 4096 low values or a 65536-bit bitmap.
 */

#include "core/id_bitmap.h"
#include "core/memory.h"
#include "core/utils.h"

#include <string.h>

#define GV_IDBM_CONT_ARRAY  0u
#define GV_IDBM_CONT_BITMAP 1u

#define GV_IDBM_ARRAY_MAX 4096u

#define GV_IDBM_BITMAP_WORDS 1024u
#define GV_IDBM_BITMAP_BYTES (GV_IDBM_BITMAP_WORDS * 8u)

#define GV_IDBM_MAGIC   0x47564942u
#define GV_IDBM_VERSION 1u

#define GV_IDBM_MAX_CHUNKS   ((size_t)1u << 26)

typedef struct {
    uint64_t key;       /**< high 48 bits (id >> 16). */
    uint32_t card;      /**< number of low-16 values in this container. */
    uint8_t  type;      /**< GV_IDBM_CONT_ARRAY or GV_IDBM_CONT_BITMAP. */
    union {
        uint16_t *arr;  /**< ARRAY: sorted, @c cap slots allocated. */
        uint64_t *bits; /**< BITMAP: GV_IDBM_BITMAP_WORDS words. */
    } c;
    uint32_t cap;       /**< ARRAY: allocated slots. */
} GV_IdChunk;

struct GV_IdBitmap {
    GV_IdChunk *chunks;
    size_t      nchunks;
    size_t      cap;
};

static inline int bitmap_test(const uint64_t *bits, uint16_t v)
{
    return (bits[v >> 6] >> (v & 63u)) & 1u;
}

static inline void bitmap_set(uint64_t *bits, uint16_t v)
{
    bits[v >> 6] |= (uint64_t)1u << (v & 63u);
}

static inline void bitmap_clear_bit(uint64_t *bits, uint16_t v)
{
    bits[v >> 6] &= ~((uint64_t)1u << (v & 63u));
}

static size_t chunk_search(const GV_IdBitmap *b, uint64_t key, int *found)
{
    size_t lo = 0, hi = b->nchunks;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        uint64_t k = b->chunks[mid].key;
        if (k == key) { *found = 1; return mid; }
        if (k < key) lo = mid + 1;
        else hi = mid;
    }
    *found = 0;
    return lo;
}

/** @brief The chunk of @p b that would hold @p id, or NULL. */
static GV_IdChunk *chunk_of(const GV_IdBitmap *b, uint64_t id)
{
    int found = 0;
    size_t idx = b ? chunk_search(b, id >> 16, &found) : 0;
    return found ? &b->chunks[idx] : NULL;
}

static uint32_t array_search(const uint16_t *arr, uint32_t n, uint16_t v, int *found)
{
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (arr[mid] == v) { *found = 1; return mid; }
        if (arr[mid] < v) lo = mid + 1;
        else hi = mid;
    }
    *found = 0;
    return lo;
}

static void chunk_fini(GV_IdChunk *ch)
{
    if (ch->type == GV_IDBM_CONT_BITMAP) gv_free(ch->c.bits);
    else gv_free(ch->c.arr);
    ch->c.arr = NULL;
    ch->cap = 0;
    ch->card = 0;
}

/** @brief Make room for @p more chunks; 0 or -1. */
static int bitmap_reserve(GV_IdBitmap *b, size_t more)
{
    if (b->cap - b->nchunks >= more) return 0;
    size_t ncap = b->cap ? b->cap * 2 : 8;
    if (ncap < b->nchunks + more) ncap = b->nchunks + more;
    GV_IdChunk *nc = (GV_IdChunk *)gv_realloc(b->chunks, ncap * sizeof(*nc));
    if (!nc) return -1;
    b->chunks = nc;
    b->cap = ncap;
    return 0;
}

static int chunk_insert_empty(GV_IdBitmap *b, size_t at, uint64_t key)
{
    if (bitmap_reserve(b, 1) != 0) return -1;
    memmove(&b->chunks[at + 1], &b->chunks[at],
            (b->nchunks - at) * sizeof(b->chunks[0]));
    GV_IdChunk *ch = &b->chunks[at];
    ch->key = key;
    ch->card = 0;
    ch->type = GV_IDBM_CONT_ARRAY;
    ch->cap = 0;
    ch->c.arr = NULL;
    b->nchunks++;
    return 0;
}

static void chunk_remove_at(GV_IdBitmap *b, size_t at)
{
    chunk_fini(&b->chunks[at]);
    memmove(&b->chunks[at], &b->chunks[at + 1],
            (b->nchunks - at - 1) * sizeof(b->chunks[0]));
    b->nchunks--;
}

static int chunk_promote(GV_IdChunk *ch)
{
    uint64_t *bits = (uint64_t *)gv_calloc(GV_IDBM_BITMAP_WORDS, sizeof(uint64_t));
    if (!bits) return -1;
    for (uint32_t i = 0; i < ch->card; i++) bitmap_set(bits, ch->c.arr[i]);
    gv_free(ch->c.arr);
    ch->c.bits = bits;
    ch->type = GV_IDBM_CONT_BITMAP;
    ch->cap = 0;
    return 0;
}

static int chunk_add(GV_IdChunk *ch, uint16_t v)
{
    if (ch->type == GV_IDBM_CONT_BITMAP) {
        if (bitmap_test(ch->c.bits, v)) return 0;
        bitmap_set(ch->c.bits, v);
        ch->card++;
        return 1;
    }

    int found = 0;
    uint32_t pos = array_search(ch->c.arr, ch->card, v, &found);
    if (found) return 0;

    if (ch->card >= GV_IDBM_ARRAY_MAX) {
        if (chunk_promote(ch) != 0) return -1;
        if (bitmap_test(ch->c.bits, v)) return 0;
        bitmap_set(ch->c.bits, v);
        ch->card++;
        return 1;
    }

    if (ch->card >= ch->cap) {
        uint32_t ncap = ch->cap ? ch->cap * 2 : 4;
        if (ncap > GV_IDBM_ARRAY_MAX) ncap = GV_IDBM_ARRAY_MAX;
        uint16_t *na = (uint16_t *)gv_realloc(ch->c.arr, (size_t)ncap * sizeof(uint16_t));
        if (!na) return -1;
        ch->c.arr = na;
        ch->cap = ncap;
    }
    memmove(&ch->c.arr[pos + 1], &ch->c.arr[pos],
            (ch->card - pos) * sizeof(uint16_t));
    ch->c.arr[pos] = v;
    ch->card++;
    return 1;
}

static int chunk_remove(GV_IdChunk *ch, uint16_t v)
{
    if (ch->type == GV_IDBM_CONT_BITMAP) {
        if (!bitmap_test(ch->c.bits, v)) return 0;
        bitmap_clear_bit(ch->c.bits, v);
        ch->card--;
        return 1;
    }
    int found = 0;
    uint32_t pos = array_search(ch->c.arr, ch->card, v, &found);
    if (!found) return 0;
    memmove(&ch->c.arr[pos], &ch->c.arr[pos + 1],
            (ch->card - pos - 1) * sizeof(uint16_t));
    ch->card--;
    return 1;
}

GV_IdBitmap *gv_id_bitmap_create(void)
{
    return (GV_IdBitmap *)gv_calloc(1, sizeof(GV_IdBitmap));
}

void gv_id_bitmap_clear(GV_IdBitmap *b)
{
    if (!b) return;
    for (size_t i = 0; i < b->nchunks; i++) chunk_fini(&b->chunks[i]);
    b->nchunks = 0;
}

void gv_id_bitmap_free(GV_IdBitmap *b)
{
    if (!b) return;
    gv_id_bitmap_clear(b);
    gv_free(b->chunks);
    gv_free(b);
}

int gv_id_bitmap_add(GV_IdBitmap *b, uint64_t id)
{
    if (!b) return -1;
    uint64_t key = id >> 16;
    uint16_t lo = (uint16_t)(id & 0xFFFFu);
    int found = 0;
    size_t idx = chunk_search(b, key, &found);
    if (!found) {
        if (chunk_insert_empty(b, idx, key) != 0) return -1;
    }
    int r = chunk_add(&b->chunks[idx], lo);
    if (r < 0) {
        if (!found && b->chunks[idx].card == 0) chunk_remove_at(b, idx);
        return -1;
    }
    return 0;
}

int gv_id_bitmap_remove(GV_IdBitmap *b, uint64_t id)
{
    GV_IdChunk *ch = chunk_of(b, id);
    if (!ch) return 0;
    chunk_remove(ch, (uint16_t)(id & 0xFFFFu));
    if (ch->card == 0) chunk_remove_at(b, (size_t)(ch - b->chunks));
    return 0;
}

int gv_id_bitmap_contains(const GV_IdBitmap *b, uint64_t id)
{
    const GV_IdChunk *ch = chunk_of(b, id);
    if (!ch) return 0;
    uint16_t lo = (uint16_t)(id & 0xFFFFu);
    if (ch->type == GV_IDBM_CONT_BITMAP) return bitmap_test(ch->c.bits, lo);
    int f2 = 0;
    (void)array_search(ch->c.arr, ch->card, lo, &f2);
    return f2;
}

unsigned gv_id_bitmap_window(const GV_IdBitmap *b, uint64_t base, uint64_t out[64])
{
    const GV_IdChunk *ch = chunk_of(b, base);
    memset(out, 0, 64 * sizeof(uint64_t));
    if (!ch) return 0;
    uint32_t lo = (uint32_t)(base & 0xF000u);
    unsigned n = 0;
    if (ch->type == GV_IDBM_CONT_BITMAP) {
        memcpy(out, ch->c.bits + lo / 64u, 64 * sizeof(uint64_t));
        for (unsigned i = 0; i < 64; i++) n += gv_popcount64(out[i]);
        return n;
    }
    int hit = 0;
    for (uint32_t i = array_search(ch->c.arr, ch->card, (uint16_t)lo, &hit); i < ch->card && ch->c.arr[i] < lo + 4096u; i++, n++) {
        uint32_t l = ch->c.arr[i] - lo;
        out[l >> 6] |= (uint64_t)1u << (l & 63u);
    }
    return n;
}

uint64_t gv_id_bitmap_next(const GV_IdBitmap *b, uint64_t id)
{
    int found = 0;
    size_t idx = b ? chunk_search(b, id >> 16, &found) : 0;
    for (uint32_t lo = found ? (uint32_t)(id & 0xFFFFu) : 0; b && idx < b->nchunks; idx++, lo = 0) {
        const GV_IdChunk *ch = &b->chunks[idx];
        if (ch->type == GV_IDBM_CONT_ARRAY) {
            int hit = 0;
            uint32_t at = array_search(ch->c.arr, ch->card, (uint16_t)lo, &hit);
            if (at < ch->card) return (ch->key << 16) | ch->c.arr[at];
            continue;
        }
        for (uint32_t w = lo / 64u; w < GV_IDBM_BITMAP_WORDS; w++) {
            uint64_t bits = ch->c.bits[w] & (w == lo / 64u ? ~(uint64_t)0 << (lo & 63u) : ~(uint64_t)0);
            if (bits) return (ch->key << 16) | (w * 64u + (uint32_t)__builtin_ctzll(bits));
        }
    }
    return UINT64_MAX;
}

uint64_t gv_id_bitmap_cardinality(const GV_IdBitmap *b)
{
    if (!b) return 0;
    uint64_t total = 0;
    for (size_t i = 0; i < b->nchunks; i++) total += b->chunks[i].card;
    return total;
}

void gv_id_bitmap_to_bits(const GV_IdBitmap *b, uint64_t *bits, size_t nbits)
{
    for (size_t i = 0; b && i < b->nchunks; i++) {
        const GV_IdChunk *ch = &b->chunks[i];
        if (ch->key > (nbits >> 16) || ((size_t)ch->key << 16) >= nbits) break;
        size_t base = (size_t)ch->key << 16, room = nbits - base;
        uint64_t *to = bits + base / 64;
        if (ch->type == GV_IDBM_CONT_BITMAP) {
            size_t full = room >= 65536u ? GV_IDBM_BITMAP_WORDS : room / 64;
            memcpy(to, ch->c.bits, full * 8);
            if (full < GV_IDBM_BITMAP_WORDS && room % 64) to[full] = ch->c.bits[full] & (((uint64_t)1 << (room % 64)) - 1);
            continue;
        }
        for (uint32_t j = 0; j < ch->card && ch->c.arr[j] < room; j++) bitmap_set(to, ch->c.arr[j]);
    }
}

/** @brief Write the set bits of @p bits to @p out in ascending order; returns the count. */
static uint32_t bitmap_to_array(const uint64_t *bits, uint16_t *out)
{
    uint32_t n = 0;
    for (uint32_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) {
        uint64_t word = bits[w];
        while (word) {
            out[n++] = (uint16_t)(w * 64u + (uint32_t)__builtin_ctzll(word));
            word &= word - 1;
        }
    }
    return n;
}

/** @brief Grow @p s to cover @p id. */
static int id_bits_cover(GV_IdBits *s, uint64_t id)
{
    if (id >> 6 < s->words) return 0;
    if (id >= SIZE_MAX / 2) return -1;
    size_t words = ((size_t)(id >> 16) + 1) * GV_IDBM_BITMAP_WORDS;
    if (words < s->words * 2) words = s->words * 2;
    uint64_t *nb = (uint64_t *)gv_realloc(s->bits, words * 8);
    if (!nb) return -1;
    memset(nb + s->words, 0, (words - s->words) * 8);
    s->bits = nb;
    s->words = words;
    return 0;
}

int gv_id_bits_add(GV_IdBits *s, uint64_t id)
{
    if (id_bits_cover(s, id) != 0) return -1;
    s->bits[id >> 6] |= (uint64_t)1 << (id & 63);
    return 0;
}

int gv_id_bits_or(GV_IdBits *s, const GV_IdBitmap *b)
{
    if (!b || b->nchunks == 0) return 0;
    if (id_bits_cover(s, b->chunks[b->nchunks - 1].key << 16 | 0xFFFFu) != 0) return -1;
    for (size_t i = 0; i < b->nchunks; i++) {
        const GV_IdChunk *ch = &b->chunks[i];
        uint64_t *to = s->bits + (size_t)ch->key * GV_IDBM_BITMAP_WORDS;
        if (ch->type == GV_IDBM_CONT_BITMAP) {
            for (size_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) to[w] |= ch->c.bits[w];
        } else {
            for (uint32_t j = 0; j < ch->card; j++) bitmap_set(to, ch->c.arr[j]);
        }
    }
    return 0;
}

int gv_id_bits_or_diff(GV_IdBits *s, const GV_IdBits *plus, const GV_IdBits *minus)
{
    if (plus->words > 0 && id_bits_cover(s, (uint64_t)plus->words * 64 - 1) != 0) return -1;
    size_t both = !minus ? 0 : minus->words < plus->words ? minus->words : plus->words;
    for (size_t w = 0; w < both; w++) s->bits[w] |= plus->bits[w] & ~minus->bits[w];
    for (size_t w = both; w < plus->words; w++) s->bits[w] |= plus->bits[w];
    return 0;
}

void gv_id_bits_clear(GV_IdBits *s, const GV_IdBitmap *b)
{
    for (size_t i = 0; b && i < b->nchunks; i++) {
        const GV_IdChunk *ch = &b->chunks[i];
        if (ch->key >= s->words / GV_IDBM_BITMAP_WORDS) break;
        uint64_t *to = s->bits + (size_t)ch->key * GV_IDBM_BITMAP_WORDS;
        if (ch->type == GV_IDBM_CONT_BITMAP) {
            for (size_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) to[w] &= ~ch->c.bits[w];
        } else {
            for (uint32_t j = 0; j < ch->card; j++) bitmap_clear_bit(to, ch->c.arr[j]);
        }
    }
}

size_t gv_id_bits_count(const GV_IdBits *s)
{
    size_t n = 0;
    for (size_t w = 0; w < s->words; w++) n += (size_t)gv_popcount64(s->bits[w]);
    return n;
}

GV_IdBitmap *gv_id_bits_finish(GV_IdBits *s, int keep)
{
    GV_IdBitmap *out = keep ? gv_id_bitmap_create() : NULL;
    for (size_t at = 0; out && at < s->words; at += GV_IDBM_BITMAP_WORDS) {
        const uint64_t *bits = s->bits + at;
        uint32_t card = 0;
        for (size_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) card += (uint32_t)gv_popcount64(bits[w]);
        if (card == 0) continue;
        int dense = card > GV_IDBM_ARRAY_MAX;
        void *mem = gv_alloc(dense ? GV_IDBM_BITMAP_BYTES : card * sizeof(uint16_t));
        if (!mem || bitmap_reserve(out, 1) != 0) {
            gv_free(mem);
            gv_id_bitmap_free(out);
            out = NULL;
            break;
        }
        /* cppcheck-suppress nullPointerRedundantCheck */
        GV_IdChunk *ch = &out->chunks[out->nchunks++];
        *ch = (GV_IdChunk){ .key = at / GV_IDBM_BITMAP_WORDS, .card = card,
                            .type = dense ? GV_IDBM_CONT_BITMAP : GV_IDBM_CONT_ARRAY, .cap = dense ? 0 : card };
        if (dense) {
            memcpy(mem, bits, GV_IDBM_BITMAP_BYTES);
            ch->c.bits = (uint64_t *)mem;
        } else {
            bitmap_to_array(bits, (uint16_t *)mem);
            ch->c.arr = (uint16_t *)mem;
        }
    }
    gv_free(s->bits);
    *s = (GV_IdBits){ 0 };
    return out;
}

/** @brief The value of rank @p r in chunk @p ch. */
static uint16_t chunk_select(const GV_IdChunk *ch, uint32_t r)
{
    if (ch->type == GV_IDBM_CONT_ARRAY) return ch->c.arr[r];
    uint32_t w = 0;
    for (uint32_t c; r >= (c = (uint32_t)gv_popcount64(ch->c.bits[w])); w++) r -= c;
    uint64_t word = ch->c.bits[w];
    while (r-- > 0) word &= word - 1;
    return (uint16_t)(w * 64u + (uint32_t)__builtin_ctzll(word));
}

size_t gv_id_bitmap_sample(const GV_IdBitmap *b, size_t n, uint64_t *out)
{
    uint64_t card = gv_id_bitmap_cardinality(b), before = 0;
    if (n > card) n = (size_t)card;
    size_t c = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t rank = (uint64_t)(((double)i + 0.5) * (double)card / (double)n);
        while (rank - before >= b->chunks[c].card) before += b->chunks[c++].card;
        out[i] = b->chunks[c].key << 16 | chunk_select(&b->chunks[c], (uint32_t)(rank - before));
    }
    return n;
}

static int chunk_copy(GV_IdChunk *dst, const GV_IdChunk *src)
{
    dst->key = src->key;
    dst->card = src->card;
    dst->type = src->type;
    dst->cap = 0;
    dst->c.arr = NULL;
    if (src->type == GV_IDBM_CONT_BITMAP) {
        uint64_t *bits = (uint64_t *)gv_alloc(GV_IDBM_BITMAP_BYTES);
        if (!bits) return -1;
        memcpy(bits, src->c.bits, GV_IDBM_BITMAP_BYTES);
        dst->c.bits = bits;
    } else if (src->card > 0) {
        uint16_t *arr = (uint16_t *)gv_alloc((size_t)src->card * sizeof(uint16_t));
        if (!arr) return -1;
        memcpy(arr, src->c.arr, (size_t)src->card * sizeof(uint16_t));
        dst->c.arr = arr;
        dst->cap = src->card;
    }
    return 0;
}

GV_IdBitmap *gv_id_bitmap_clone(const GV_IdBitmap *b)
{
    if (!b) return NULL;
    GV_IdBitmap *out = gv_id_bitmap_create();
    if (!out) return NULL;
    if (b->nchunks == 0) return out;

    out->chunks = (GV_IdChunk *)gv_calloc(b->nchunks, sizeof(GV_IdChunk));
    if (!out->chunks) { gv_id_bitmap_free(out); return NULL; }
    out->cap = b->nchunks;

    for (size_t i = 0; i < b->nchunks; i++) {
        if (chunk_copy(&out->chunks[i], &b->chunks[i]) != 0) {
            out->nchunks = i;
            gv_id_bitmap_free(out);
            return NULL;
        }
        out->nchunks++;
    }
    return out;
}

/** @brief Replace the container of @p ch with the @p n ascending values in @p vals (owned, @p cap slots), promoting past the array limit. */
static int chunk_adopt_array(GV_IdChunk *ch, uint16_t *vals, uint32_t n, uint32_t cap)
{
    GV_IdChunk t = *ch;
    t.type = GV_IDBM_CONT_ARRAY;
    t.c.arr = vals;
    t.card = n;
    t.cap = cap;
    if (n > GV_IDBM_ARRAY_MAX && chunk_promote(&t) != 0) { gv_free(vals); return -1; }
    chunk_fini(ch);
    *ch = t;
    return 0;
}

/** @brief Merge low values of @p src chunk into @p dst chunk (dst |= src); returns 0 or -1 on OOM. */
static int chunk_or_into(GV_IdChunk *dst, const GV_IdChunk *src)
{
    if (dst->type == GV_IDBM_CONT_ARRAY && src->type == GV_IDBM_CONT_BITMAP) {
        uint32_t uni = src->card;
        for (uint32_t i = 0; i < dst->card; i++)
            uni += !bitmap_test(src->c.bits, dst->c.arr[i]);
        if (uni > GV_IDBM_ARRAY_MAX && chunk_promote(dst) != 0) return -1;
    }
    if (dst->type == GV_IDBM_CONT_BITMAP) {
        uint64_t *db = dst->c.bits;
        if (src->type == GV_IDBM_CONT_BITMAP) {
            uint32_t card = 0;
            for (uint32_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) {
                db[w] |= src->c.bits[w];
                card += gv_popcount64(db[w]);
            }
            dst->card = card;
        } else {
            for (uint32_t i = 0; i < src->card; i++) {
                uint16_t v = src->c.arr[i];
                dst->card += !bitmap_test(db, v);
                bitmap_set(db, v);
            }
        }
        return 0;
    }

    const uint16_t *sa = src->c.arr;
    uint16_t *tmp = NULL;
    if (src->type == GV_IDBM_CONT_BITMAP) {
        tmp = (uint16_t *)gv_alloc((size_t)src->card * sizeof(uint16_t));
        if (!tmp) return -1;
        bitmap_to_array(src->c.bits, tmp);
        sa = tmp;
    }
    uint32_t cap = dst->card + src->card;
    uint16_t *m = (uint16_t *)gv_alloc((size_t)cap * sizeof(uint16_t));
    if (!m) { gv_free(tmp); return -1; }
    const uint16_t *da = dst->c.arr;
    uint32_t i = 0, j = 0, n = 0;
    while (i < dst->card && j < src->card) {
        if (da[i] < sa[j]) m[n++] = da[i++];
        else if (sa[j] < da[i]) m[n++] = sa[j++];
        else { m[n++] = da[i++]; j++; }
    }
    while (i < dst->card) m[n++] = da[i++];
    while (j < src->card) m[n++] = sa[j++];
    gv_free(tmp);
    if (chunk_adopt_array(dst, m, n, cap) != 0) return -1;
    return 0;
}

int gv_id_bitmap_or_into(GV_IdBitmap *dst, const GV_IdBitmap *src)
{
    if (!dst) return -1;
    if (!src || src->nchunks == 0) return 0;
    size_t missing = 0;
    for (size_t i = 0; i < src->nchunks; i++) {
        int found = 0;
        size_t idx = chunk_search(dst, src->chunks[i].key, &found);
        if (!found) missing++;
        else if (chunk_or_into(&dst->chunks[idx], &src->chunks[i]) != 0) return -1;
    }
    if (missing == 0 || bitmap_reserve(dst, missing) != 0) return missing == 0 ? 0 : -1;

    GV_IdChunk *ch = dst->chunks;
    size_t i = dst->nchunks, j = src->nchunks, k = i + missing;
    dst->nchunks = k;
    while (k > i) {
        if (i > 0 && ch[i - 1].key >= src->chunks[j - 1].key) {
            j -= ch[i - 1].key == src->chunks[j - 1].key;
            ch[--k] = ch[--i];
        } else if (chunk_copy(&ch[k - 1], &src->chunks[j - 1]) == 0) {
            k--;
            j--;
        } else {
            memmove(ch + i, ch + k, (dst->nchunks - k) * sizeof(*ch));
            dst->nchunks -= k - i;
            return -1;
        }
    }
    return 0;
}

GV_IdBitmap *gv_id_bitmap_or(const GV_IdBitmap *a, const GV_IdBitmap *b)
{
    GV_IdBitmap *out;
    if (a) {
        out = gv_id_bitmap_clone(a);
        if (!out) return NULL;
        if (gv_id_bitmap_or_into(out, b) != 0) { gv_id_bitmap_free(out); return NULL; }
    } else if (b) {
        out = gv_id_bitmap_clone(b);
        if (!out) return NULL;
    } else {
        out = gv_id_bitmap_create();
    }
    return out;
}

/** @brief Intersect two chunks with the same key into empty chunk @p out; returns 0 or -1 on OOM. */
static int chunk_and_into(GV_IdChunk *out, const GV_IdChunk *x, const GV_IdChunk *y)
{
    if (x->type == GV_IDBM_CONT_BITMAP && y->type == GV_IDBM_CONT_BITMAP) {
        uint64_t *bits = (uint64_t *)gv_alloc(GV_IDBM_BITMAP_BYTES);
        if (!bits) return -1;
        uint32_t card = 0;
        for (uint32_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) {
            bits[w] = x->c.bits[w] & y->c.bits[w];
            card += gv_popcount64(bits[w]);
        }
        if (card > GV_IDBM_ARRAY_MAX) {
            out->type = GV_IDBM_CONT_BITMAP;
            out->c.bits = bits;
            out->card = card;
            out->cap = 0;
            return 0;
        }
        uint16_t *arr = card ? (uint16_t *)gv_alloc((size_t)card * sizeof(uint16_t)) : NULL;
        if (card && !arr) { gv_free(bits); return -1; }
        if (card) bitmap_to_array(bits, arr);
        gv_free(bits);
        return chunk_adopt_array(out, arr, card, card);
    }

    const GV_IdChunk *ax = (x->type == GV_IDBM_CONT_ARRAY) ? x : y;
    const GV_IdChunk *oy = (ax == x) ? y : x;
    uint32_t cap = (oy->type == GV_IDBM_CONT_ARRAY && oy->card < ax->card) ? oy->card : ax->card;
    if (cap == 0) return 0;
    uint16_t *arr = (uint16_t *)gv_alloc((size_t)cap * sizeof(uint16_t));
    if (!arr) return -1;
    uint32_t n = 0;
    if (oy->type == GV_IDBM_CONT_BITMAP) {
        for (uint32_t i = 0; i < ax->card; i++)
            if (bitmap_test(oy->c.bits, ax->c.arr[i])) arr[n++] = ax->c.arr[i];
    } else {
        uint32_t i = 0, j = 0;
        while (i < ax->card && j < oy->card) {
            if (ax->c.arr[i] < oy->c.arr[j]) i++;
            else if (oy->c.arr[j] < ax->c.arr[i]) j++;
            else { arr[n++] = ax->c.arr[i++]; j++; }
        }
    }
    return chunk_adopt_array(out, arr, n, cap);
}

GV_IdBitmap *gv_id_bitmap_and(const GV_IdBitmap *a, const GV_IdBitmap *b)
{
    GV_IdBitmap *out = gv_id_bitmap_create();
    if (!out) return NULL;
    if (!a || !b || a->nchunks == 0 || b->nchunks == 0) return out;

    size_t i = 0, j = 0;
    while (i < a->nchunks && j < b->nchunks) {
        uint64_t ka = a->chunks[i].key, kb = b->chunks[j].key;
        if (ka < kb) { i++; continue; }
        if (kb < ka) { j++; continue; }
        if (chunk_insert_empty(out, out->nchunks, ka) != 0) {
            gv_id_bitmap_free(out); return NULL;
        }
        GV_IdChunk *oc = &out->chunks[out->nchunks - 1];
        if (chunk_and_into(oc, &a->chunks[i], &b->chunks[j]) != 0) {
            gv_id_bitmap_free(out); return NULL;
        }
        if (oc->card == 0) chunk_remove_at(out, out->nchunks - 1);
        i++; j++;
    }
    return out;
}

int gv_id_bitmap_iterate(const GV_IdBitmap *b,
                         int (*fn)(uint64_t id, void *ctx), void *ctx)
{
    if (!b || !fn) return 0;
    for (size_t i = 0; i < b->nchunks; i++) {
        const GV_IdChunk *ch = &b->chunks[i];
        uint64_t base = ch->key << 16;
        if (ch->type == GV_IDBM_CONT_BITMAP) {
            const uint64_t *bits = ch->c.bits;
            for (uint32_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) {
                uint64_t word = bits[w];
                while (word) {
                    uint32_t bpos = (uint32_t)__builtin_ctzll(word);
                    word &= word - 1;
                    uint64_t id = base | (uint64_t)(w * 64u + bpos);
                    int r = fn(id, ctx);
                    if (r) return r;
                }
            }
        } else {
            for (uint32_t k = 0; k < ch->card; k++) {
                uint64_t id = base | (uint64_t)ch->c.arr[k];
                int r = fn(id, ctx);
                if (r) return r;
            }
        }
    }
    return 0;
}

int gv_id_bitmap_serialize(const GV_IdBitmap *b, uint8_t **out, size_t *out_len)
{
    if (!b || !out || !out_len) return -1;

    size_t total = 4 + 4 + 8;
    for (size_t i = 0; i < b->nchunks; i++) {
        const GV_IdChunk *ch = &b->chunks[i];
        total += 8 + 1 + 4;
        if (ch->type == GV_IDBM_CONT_BITMAP) total += GV_IDBM_BITMAP_BYTES;
        else total += (size_t)ch->card * 2u;
    }
    total += 4;

    uint8_t *buf = (uint8_t *)gv_alloc(total);
    if (!buf) return -1;

    uint8_t *p = buf;
    gv_put_u32(p, GV_IDBM_MAGIC);   p += 4;
    gv_put_u32(p, GV_IDBM_VERSION); p += 4;
    gv_put_u64(p, (uint64_t)b->nchunks); p += 8;

    for (size_t i = 0; i < b->nchunks; i++) {
        const GV_IdChunk *ch = &b->chunks[i];
        gv_put_u64(p, ch->key); p += 8;
        *p++ = ch->type;
        gv_put_u32(p, ch->card); p += 4;
        if (ch->type == GV_IDBM_CONT_BITMAP) {
            for (uint32_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) {
                gv_put_u64(p, ch->c.bits[w]); p += 8;
            }
        } else {
            for (uint32_t k = 0; k < ch->card; k++) {
                p[0] = (uint8_t)(ch->c.arr[k]);
                p[1] = (uint8_t)(ch->c.arr[k] >> 8);
                p += 2;
            }
        }
    }

    uint32_t crc = gv_crc32(buf, (size_t)(p - buf));
    gv_put_u32(p, crc); p += 4;

    *out = buf;
    *out_len = total;
    return 0;
}

GV_IdBitmap *gv_id_bitmap_deserialize(const uint8_t *data, size_t len)
{
    if (!data) return NULL;
    if (len < 20) return NULL;

    if (gv_get_u32(data) != GV_IDBM_MAGIC) return NULL;
    if (gv_get_u32(data + 4) != GV_IDBM_VERSION) return NULL;

    size_t body = len - 4;
    uint32_t stored = gv_get_u32(data + body);
    if (gv_crc32(data, body) != stored) return NULL;

    uint64_t nchunks = gv_get_u64(data + 8);
    if (nchunks > GV_IDBM_MAX_CHUNKS) return NULL;

    GV_IdBitmap *b = gv_id_bitmap_create();
    if (!b) return NULL;

    size_t pos = 16;
    uint64_t prev_key = 0;
    int have_prev = 0;

    for (uint64_t ci = 0; ci < nchunks; ci++) {
        if (pos + 13 > body) goto fail;
        uint64_t key = gv_get_u64(data + pos); pos += 8;
        uint8_t type = data[pos]; pos += 1;
        uint32_t card = gv_get_u32(data + pos); pos += 4;

        if (key >= ((uint64_t)1u << 48)) goto fail;
        if (have_prev && key <= prev_key) goto fail;
        prev_key = key; have_prev = 1;

        if (type == GV_IDBM_CONT_ARRAY) {
            if (card == 0 || card > GV_IDBM_ARRAY_MAX) goto fail;
            size_t need = (size_t)card * 2u;
            if (pos + need > body) goto fail;

            if (bitmap_reserve(b, 1) != 0) goto fail;
            GV_IdChunk *ch = &b->chunks[b->nchunks];
            ch->key = key;
            ch->type = GV_IDBM_CONT_ARRAY;
            ch->card = card;
            ch->cap = card;
            ch->c.arr = (uint16_t *)gv_alloc(need);
            if (!ch->c.arr) goto fail;

            uint16_t prev_v = 0; int have_v = 0;
            for (uint32_t k = 0; k < card; k++) {
                uint16_t v = (uint16_t)((uint16_t)data[pos] |
                                        ((uint16_t)data[pos + 1] << 8));
                pos += 2;
                if (have_v && v <= prev_v) {
                    gv_free(ch->c.arr);
                    goto fail;
                }
                ch->c.arr[k] = v;
                prev_v = v; have_v = 1;
            }
            b->nchunks++;
        } else if (type == GV_IDBM_CONT_BITMAP) {
            if (pos + GV_IDBM_BITMAP_BYTES > body) goto fail;

            if (bitmap_reserve(b, 1) != 0) goto fail;
            GV_IdChunk *ch = &b->chunks[b->nchunks];
            ch->key = key;
            ch->type = GV_IDBM_CONT_BITMAP;
            ch->cap = 0;
            ch->c.bits = (uint64_t *)gv_alloc(GV_IDBM_BITMAP_BYTES);
            if (!ch->c.bits) goto fail;

            uint32_t popcount = 0;
            for (uint32_t w = 0; w < GV_IDBM_BITMAP_WORDS; w++) {
                uint64_t word = gv_get_u64(data + pos); pos += 8;
                ch->c.bits[w] = word;
                popcount += (uint32_t)gv_popcount64(word);
            }
            if (popcount == 0 || popcount != card) {
                gv_free(ch->c.bits);
                goto fail;
            }
            ch->card = card;
            b->nchunks++;
        } else {
            goto fail;
        }
    }

    if (pos != body) goto fail;

    return b;

fail:
    gv_id_bitmap_free(b);
    return NULL;
}
