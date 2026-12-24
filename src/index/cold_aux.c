/**
 * @file cold_aux.c
 * @brief Readers for the attribute and text blocks of the cold index. Every length and offset is checked.
 */

#include "cold_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AUX_FORMAT 2u

enum { ROWS_GAPS = 0, ROWS_BITMAP, ROWS_RUNS };

void gv_cold_rows_encode(ColdOut *out, const uint64_t *bits, uint32_t rows) {
    size_t words = ((size_t)rows + 63) / 64, bytes = ((size_t)rows + 7) / 8, n = 0, runs = 0;
    uint64_t carry = 0;
    for (size_t i = 0; i < words; i++) {
        n += (size_t)__builtin_popcountll(bits[i]);
        runs += (size_t)__builtin_popcountll(bits[i] & ~(bits[i] << 1 | carry));
        carry = bits[i] >> 63;
    }
    size_t gap_bytes = n * (rows / (n + 1) < 100 ? 1 : 2), run_bytes = runs * 3;
    if (run_bytes < bytes && run_bytes < gap_bytes) {
        cold_out_u8(out, ROWS_RUNS);
        cold_out_varint(out, runs);
        uint64_t at = 0, from = 0;
        for (uint64_t row = 0; row < rows;) {
            uint64_t rest = bits[row >> 6] >> (row & 63);
            if (!(rest & 1)) {
                row = rest ? row + (uint64_t)__builtin_ctzll(rest) : (row | 63) + 1;
                continue;
            }
            for (from = row; row < rows && (bits[row >> 6] >> (row & 63) & 1); row++) {}
            cold_out_varint(out, from - at);
            cold_out_varint(out, row - from);
            at = row;
        }
    } else if (gap_bytes < bytes) {
        cold_out_u8(out, ROWS_GAPS);
        cold_out_varint(out, n);
        uint32_t at = 0;
        for (size_t i = 0; i < words; i++) {
            for (uint64_t w = bits[i]; w; w &= w - 1) {
                uint32_t row = (uint32_t)(i * 64) + (uint32_t)__builtin_ctzll(w);
                cold_out_varint(out, row - at);
                at = row + 1;
            }
        }
    } else {
        cold_out_u8(out, ROWS_BITMAP);
        for (size_t i = 0; i < bytes; i++) cold_out_u8(out, (uint8_t)(bits[i >> 3] >> (8 * (i & 7))));
    }
}

/** @brief Set bits [from, to). */
static void set_run(uint64_t *bits, uint64_t from, uint64_t to) {
    while (from < to) {
        uint64_t upto = (from | 63) + 1 < to ? (from | 63) + 1 : to, n = upto - from;
        bits[from >> 6] |= (n == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << n) - 1)) << (from & 63);
        from = upto;
    }
}

int gv_cold_rows_decode(ColdIn *in, uint32_t rows, uint64_t *bits) {
    uint8_t form = cold_in_u8(in);
    if (form == ROWS_BITMAP) {
        size_t bytes = ((size_t)rows + 7) / 8;
        const uint8_t *p = cold_in(in, bytes);
        if (!p || (rows % 8 && p[bytes - 1] >> (rows % 8))) return -1;
        for (size_t i = 0; i < bytes; i++) bits[i >> 3] |= (uint64_t)p[i] << (8 * (i & 7));
        return 0;
    }
    if (form != ROWS_GAPS && form != ROWS_RUNS) return -1;
    uint64_t n = cold_in_varint(in), at = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t gap = cold_in_varint(in), len = form == ROWS_RUNS ? cold_in_varint(in) : 1;
        if (in->bad || gap > rows - at || len == 0 || len > rows - at - gap) return -1;
        if (form == ROWS_RUNS) set_run(bits, at + gap, at + gap + len);
        else bits[(at + gap) >> 6] |= UINT64_C(1) << ((at + gap) & 63);
        at += gap + len;
    }
    return in->bad ? -1 : 0;
}

/** @brief Read the next entry of a value block; its value, or NULL when malformed. */
static const char *read_value(ColdIn *in, const ColdAux *a, uint64_t *count, ColdIn *set) {
    const char *value = cold_in_str(in);
    *count = a->format > 1 ? cold_in_varint(in) : 0;
    uint64_t n = cold_in_varint(in);
    const uint8_t *p = cold_in(in, n);
    if (!value || !p || *count > a->rows) return NULL;
    *set = (ColdIn){p, p + n, 0};
    return value;
}

int gv_cold_values_scan(const uint8_t *buf, size_t len, const ColdAux *a, int (*match)(const void *arg, const char *value),
                        const void *arg, uint64_t *bits) {
    ColdIn in = {buf, buf + len, 0}, set;
    uint64_t count;
    while (in.p < in.end) {
        const char *value = read_value(&in, a, &count, &set);
        if (!value) return -1;
        if (match && !match(arg, value)) continue;
        if (gv_cold_rows_decode(&set, a->rows, bits) != 0 || set.p != set.end) return -1;
    }
    return 0;
}

int gv_cold_values_slots(const uint8_t *buf, size_t len, const ColdAux *a, const ColdKey *k, const ColdValueBlock *b,
                         int (*match)(const void *arg, const char *value), const void *match_arg, uint64_t *scratch, ColdSlotFn fn,
                         void *arg) {
    ColdIn in = {buf, buf + len, 0}, set;
    size_t words = ((size_t)a->rows + 63) / 64;
    uint64_t count, slot = b->slot;
    while (in.p < in.end) {
        const char *value = read_value(&in, a, &count, &set);
        if (!value) return -1;
        if (count > k->slot_max) continue;
        uint64_t first = slot;
        slot += count;
        if (slot > k->nslots) return -1;
        if (!match(match_arg, value)) continue;
        memset(scratch, 0, words * 8);
        if (gv_cold_rows_decode(&set, a->rows, scratch) != 0 || set.p != set.end) return -1;
        for (size_t i = 0; i < words; i++) {
            for (uint64_t w = scratch[i]; w; w &= w - 1) {
                if (first == slot) return -1;
                fn(arg, (uint32_t)(i * 64) + (uint32_t)__builtin_ctzll(w), (uint32_t)first++);
            }
        }
        if (first != slot) return -1;
    }
    return 0;
}

/** @brief Read the next dictionary entry; its term, or NULL when malformed. */
static const char *read_term(ColdIn *in, ColdTerm *e) {
    const char *t = cold_in_str(in);
    *e = (ColdTerm){.df = cold_in_varint(in)};
    e->is_inline = e->df <= COLD_POSTINGS;
    if (!e->is_inline) e->region = cold_in_addr(in);
    uint64_t n = cold_in_varint(in);
    const uint8_t *p = cold_in(in, n);
    if (!t || !p || e->df == 0) return NULL;
    e->data = (ColdIn){p, p + n, 0};
    return t;
}

int gv_cold_dict_find(const uint8_t *buf, size_t len, const char *term, ColdTerm *out) {
    ColdIn in = {buf, buf + len, 0};
    while (in.p < in.end) {
        const char *t = read_term(&in, out);
        if (!t) return -1;
        int c = strcmp(t, term);
        if (c >= 0) return c == 0;
    }
    return 0;
}

int gv_cold_dict_regions(const uint8_t *buf, size_t len, ColdOut *out) {
    ColdIn in = {buf, buf + len, 0};
    ColdTerm e;
    while (in.p < in.end) {
        if (!read_term(&in, &e)) return -1;
        if (!e.is_inline) cold_out_bytes(out, &e.region, sizeof(e.region));
    }
    return out->failed ? -1 : 0;
}

int gv_cold_post_blocks(const ColdTerm *t, uint32_t rows, ColdPostBlock *out) {
    ColdIn in = t->data;
    uint64_t left = t->df, off = 0, prev = 0;
    for (size_t i = 0; left; i++) {
        ColdPostBlock b = {.prev = i ? (uint32_t)prev - 1 : UINT32_MAX,
                           .count = left < COLD_POSTINGS ? (uint32_t)left : COLD_POSTINGS, .off = (uint32_t)off};
        uint64_t gap = cold_in_varint(&in), len = cold_in_varint(&in), v[4];
        for (int j = 0; j < 4; j++) v[j] = cold_in_varint(&in);
        b.crc = cold_in_u32(&in);
        for (int j = 0; j < 4; j++) if (v[j] > UINT32_MAX) return -1;
        if (in.bad || gap >= rows - prev || len > t->region.len - off || v[0] == 0 || v[2] > v[0] || v[3] < v[1]) return -1;
        b.last = (uint32_t)(prev + gap);
        b.len = (uint32_t)len;
        b.max_tf = (uint32_t)v[0];
        b.min_dl = (uint32_t)v[1];
        b.best_tf = (uint32_t)v[2];
        b.best_dl = (uint32_t)v[3];
        out[i] = b;
        prev = (uint64_t)b.last + 1;
        off += len;
        left -= b.count;
    }
    return in.p == in.end && off == t->region.len ? 0 : -1;
}

int gv_cold_posts_decode(const uint8_t *buf, size_t len, uint32_t count, uint32_t prev, uint32_t rows, ColdPost *out) {
    ColdIn in = {buf, buf + len, 0};
    uint64_t next = prev == UINT32_MAX ? 0 : (uint64_t)prev + 1;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t gap = cold_in_varint(&in), v = cold_in_varint(&in), tf = v & 1 ? cold_in_varint(&in) : 1;
        if (in.bad || next >= rows || gap >= rows - next || tf == 0 || tf > UINT32_MAX || v >> 1 > UINT32_MAX) return -1;
        next += gap;
        out[i] = (ColdPost){(uint32_t)next, (uint32_t)tf, (uint32_t)(v >> 1)};
        next++;
    }
    return in.p == in.end ? 0 : -1;
}

void gv_cold_aux_begin(ColdOut *dir, uint32_t rows, const ColdList *lists, uint32_t nlists, float spread_sd,
                       const uint32_t *group_lists, uint32_t ngroups, const ColdAddr *info, uint32_t nchunks, ColdAddr docs) {
    cold_out_u32(dir, AUX_FORMAT);
    cold_out_varint(dir, rows);
    cold_out_varint(dir, nlists);
    uint8_t *p = cold_out(dir, (size_t)nlists * COLD_LIST_BYTES);
    if (p && nlists) gv_cold_lists_encode(p, lists, nlists);
    for (uint32_t i = 0; i < nlists; i++) cold_out_bytes(dir, &lists[i].spread, 4);
    cold_out_bytes(dir, &spread_sd, 4);
    cold_out_varint(dir, ngroups);
    for (uint32_t i = 0; i < ngroups; i++) cold_out_varint(dir, group_lists[i]);
    cold_out_varint(dir, nchunks);
    for (uint32_t i = 0; i < nchunks; i++) cold_out_addr(dir, info[i]);
    cold_out_addr(dir, docs);
}

/** @brief gv_calloc for @p n items that each take at least one byte of @p in; NULL when they cannot fit. */
static void *aux_array(ColdIn *in, uint64_t n, size_t size) {
    if (in->bad || n > (uint64_t)(in->end - in->p)) {
        in->bad = 1;
        return NULL;
    }
    void *p = gv_calloc((size_t)n + 1, size);
    if (!p) in->bad = 1;
    return p;
}

static ColdSet read_set(ColdIn *in) {
    ColdSet s = {(ColdSetKind)cold_in_u8(in), {0, 0, 0}};
    if (s.kind == COLD_SET_STORED) s.addr = cold_in_addr(in);
    else if (s.kind != COLD_SET_NONE && s.kind != COLD_SET_ALL) in->bad = 1;
    return s;
}

/** @brief Parse where a key's slots are; @p bits 0 allows none. */
static void read_slots(ColdIn *in, ColdKey *k, uint32_t rows, size_t bits) {
    uint64_t max = cold_in_varint(in);
    if (max == 0 || in->bad) return;
    uint64_t n = cold_in_varint(in), first = 0;
    if (!bits || max > rows || n == 0 || n >= UINT32_MAX) {
        in->bad = 1;
        return;
    }
    for (uint32_t i = 0; !in->bad && i < k->nblocks; i++) {
        first += cold_in_varint(in);
        if (first > n) in->bad = 1;
        k->blocks[i].slot = (uint32_t)first;
    }
    uint64_t blocks = (n + COLD_SLOT_ROWS - 1) / COLD_SLOT_ROWS, chunks = (blocks + COLD_SLOT_CHUNK - 1) / COLD_SLOT_CHUNK;
    k->slots = (ColdAddr *)aux_array(in, chunks, sizeof(*k->slots));
    for (uint64_t i = 0; !in->bad && i < chunks; i++) {
        uint64_t left = blocks - i * COLD_SLOT_CHUNK;
        k->slots[i] = cold_in_addr(in);
        if (k->slots[i].len != (left < COLD_SLOT_CHUNK ? left : COLD_SLOT_CHUNK) * (gv_cold_codes_size(COLD_SLOT_ROWS, bits) + cold_fine_block(bits))) in->bad = 1;
    }
    k->slot_max = (uint32_t)max;
    k->nslots = (uint32_t)n;
    k->nslot_chunks = (uint32_t)chunks;
}

/** @brief Parse the entry of one attribute key. */
static void read_key(ColdIn *in, ColdKey *k) {
    k->name = cold_in_str(in);
    k->present = read_set(in);
    k->number = read_set(in);
    uint64_t n = cold_in_varint(in);
    k->blocks = (ColdValueBlock *)aux_array(in, n, sizeof(*k->blocks));
    if (!k->blocks) return;
    k->nblocks = (uint32_t)n;
    for (uint32_t i = 0; !in->bad && i < k->nblocks; i++) {
        ColdValueBlock *b = &k->blocks[i];
        b->addr = cold_in_addr(in);
        b->numeric = cold_in_u8(in);
        if (b->numeric) {
            b->lo = cold_in_f64(in);
            b->hi = cold_in_f64(in);
            if (isnan(b->lo) || isnan(b->hi)) in->bad = 1;
        } else {
            b->first = cold_in_str(in);
            b->last = cold_in_str(in);
        }
    }
}

/** @brief Parse the list and group tables. */
static void read_lists(ColdIn *in, ColdAux *a, size_t dim, size_t bits) {
    uint64_t n = cold_in_varint(in);
    const uint8_t *p = n <= UINT32_MAX ? cold_in(in, n * COLD_LIST_BYTES) : NULL, *spread = cold_in(in, p ? n * 4 + 4 : 0);
    if (!p || !spread) {
        in->bad = 1;
        return;
    }
    a->lists = (ColdList *)gv_alloc((size_t)(n + 1) * sizeof(*a->lists));
    a->list_first = (uint32_t *)gv_calloc((size_t)n + 1, sizeof(*a->list_first));
    if (!a->lists || !a->list_first || !gv_cold_lists_decode(p, a->lists, (size_t)n, dim, bits)) {
        in->bad = 1;
        return;
    }
    a->nlists = (uint32_t)n;
    memcpy(&a->spread_sd, spread + n * 4, 4);
    if (!(a->spread_sd >= 0.0f) || isinf(a->spread_sd)) in->bad = 1;
    uint64_t row = 0;
    for (uint32_t i = 0; i < a->nlists; i++) {
        ColdList *l = &a->lists[i];
        memcpy(&l->spread, spread + i * 4, 4);
        if (!(l->spread >= 0.0f) || isinf(l->spread)) in->bad = 1;
        row += l->rows;
        if (row > a->rows) in->bad = 1;
        a->list_first[i + 1] = (uint32_t)row;
    }
    if (n && row != a->rows) in->bad = 1;
    n = cold_in_varint(in);
    a->group_first = (uint32_t *)aux_array(in, n, sizeof(*a->group_first));
    if (!a->group_first) return;
    a->ngroups = (uint32_t)n;
    uint64_t list = 0;
    for (uint32_t i = 0; !in->bad && i < a->ngroups; i++) {
        list += cold_in_varint(in);
        if (list > a->nlists) in->bad = 1;
        a->group_first[i + 1] = (uint32_t)list;
    }
    if (list != a->nlists) in->bad = 1;
}

ColdAux *gv_cold_aux_decode(uint8_t *bytes, size_t len, size_t dim, size_t bits) {
    ColdAux *a = (ColdAux *)gv_calloc(1, sizeof(*a));
    if (!a) {
        gv_free(bytes);
        return NULL;
    }
    a->bytes = bytes;
    ColdIn in = {bytes, bytes + (len >= 4 ? len - 4 : 0), len < 4};
    a->format = cold_in_u32(&in);
    if (a->format == 0 || a->format > AUX_FORMAT) in.bad = 1;
    uint64_t rows = cold_in_varint(&in), n;
    if (rows == 0 || rows >= UINT32_MAX) in.bad = 1;
    a->rows = (uint32_t)rows;
    if (!in.bad) read_lists(&in, a, dim, bits);
    n = cold_in_varint(&in);
    a->info = (ColdAddr *)aux_array(&in, n, sizeof(*a->info));
    if (a->info) a->nchunks = (uint32_t)n;
    for (uint32_t i = 0; !in.bad && i < a->nchunks; i++) a->info[i] = cold_in_addr(&in);
    uint64_t blocks = (rows + COLD_INFO_ROWS - 1) / COLD_INFO_ROWS;
    if (a->nlists && a->nchunks != (blocks + COLD_INFO_CHUNK - 1) / COLD_INFO_CHUNK) in.bad = 1;
    for (uint32_t i = 0; !in.bad && i < a->nchunks; i++) {
        uint64_t left = blocks - (uint64_t)i * COLD_INFO_CHUNK;
        if (a->info[i].len != (left < COLD_INFO_CHUNK ? left : COLD_INFO_CHUNK) * COLD_INFO_BYTES) in.bad = 1;
    }
    a->docs = cold_in_addr(&in);
    a->text_rows = cold_in_varint(&in);
    a->text_tokens = cold_in_varint(&in);
    if (a->text_rows > rows) in.bad = 1;
    n = cold_in_varint(&in);
    a->dict = (ColdDictBlock *)aux_array(&in, n, sizeof(*a->dict));
    if (a->dict) a->ndict = (uint32_t)n;
    for (uint32_t i = 0; !in.bad && i < a->ndict; i++) {
        a->dict[i].addr = cold_in_addr(&in);
        a->dict[i].first = cold_in_str(&in);
    }
    n = cold_in_varint(&in);
    a->keys = (ColdKey *)aux_array(&in, n, sizeof(*a->keys));
    if (a->keys) a->nkeys = (uint32_t)n;
    for (uint32_t i = 0; !in.bad && i < a->nkeys; i++) {
        read_key(&in, &a->keys[i]);
        if (a->format > 1 && !in.bad) read_slots(&in, &a->keys[i], a->rows, bits);
    }
    if (in.bad || in.p != in.end) {
        gv_cold_aux_free(a);
        return NULL;
    }
    return a;
}

void gv_cold_aux_free(ColdAux *a) {
    if (!a) return;
    for (uint32_t i = 0; i < a->nkeys; i++) {
        gv_free(a->keys[i].blocks);
        gv_free(a->keys[i].slots);
    }
    gv_free(a->keys);
    gv_free(a->dict);
    gv_free(a->info);
    gv_free(a->lists);
    gv_free(a->list_first);
    gv_free(a->group_first);
    gv_free(a->image);
    gv_free(a->bytes);
    gv_free(a);
}
