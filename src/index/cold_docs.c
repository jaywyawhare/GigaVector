/**
 * @file cold_docs.c
 * @brief Attributes and text of cold rows: stored records and the inverted indexes built from them.
 */

#include "cold_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "core/numfmt.h"
#include "multimodal/bm25.h"

#define RECORD_MAX_BYTES   ((size_t)16 << 20)
#define RECORD_MAX_ATTRS   4096
#define VALUE_BLOCK_BYTES  ((size_t)64 << 10)
#define DICT_BLOCK_BYTES   ((size_t)32 << 10)
#define BLOCKS_PER_DOUBLE  1024
#define KEY_NUMBER         1
#define KEY_STRING         2
#define SLOT_MIN_ROWS      1024
#define SLOT_MAX_SHARE     4
#define SLOT_MIN_REPEAT    16

/** @brief Block size that keeps a directory near BLOCKS_PER_DOUBLE entries however much there is to index. */
static size_t block_target(size_t base, size_t blocks) {
    size_t shift = blocks / BLOCKS_PER_DOUBLE;
    return base << (shift < 12 ? shift : 12);
}

static int record_value(ColdOut *out, const GV_TypedValue *v) {
    cold_out_u8(out, (uint8_t)v->type);
    switch (v->type) {
    case GV_META_TYPE_NULL:
        return 0;
    case GV_META_TYPE_STRING: {
        const char *s = v->data.string_val ? v->data.string_val : "";
        cold_out_str(out, s, strlen(s));
        return 0;
    }
    case GV_META_TYPE_INT64:
        cold_out_u64(out, (uint64_t)v->data.int_val);
        return 0;
    case GV_META_TYPE_FLOAT64:
        cold_out_f64(out, v->data.float_val);
        return 0;
    case GV_META_TYPE_BOOL:
        cold_out_u8(out, v->data.bool_val);
        return 0;
    case GV_META_TYPE_ARRAY:
        cold_out_varint(out, v->data.array_val.count);
        for (size_t i = 0; i < v->data.array_val.count; i++) {
            const GV_TypedValue *e = &v->data.array_val.items[i];
            if (e->type != GV_META_TYPE_STRING || !e->data.string_val) return -1;
            cold_out_str(out, e->data.string_val, strlen(e->data.string_val));
        }
        return 0;
    default:
        return -1;
    }
}

int gv_cold_record_encode(ColdOut *out, const GV_ColdDoc *doc) {
    size_t n = 0, start = out->len;
    for (const GV_TypedMetadata *m = doc->attributes; m; m = m->next) {
        if (!m->key || !*m->key || strlen(m->key) > COLD_MAX_KEY || ++n > RECORD_MAX_ATTRS) return -1;
        for (const GV_TypedMetadata *o = doc->attributes; o != m; o = o->next) {
            if (strcmp(o->key, m->key) == 0) return -1;
        }
    }
    if (n == 0 && !doc->text) return 0;
    cold_out_varint(out, n);
    for (const GV_TypedMetadata *m = doc->attributes; m; m = m->next) {
        cold_out_str(out, m->key, strlen(m->key));
        if (record_value(out, &m->value) != 0) return -1;
    }
    cold_out_u8(out, doc->text != NULL);
    if (doc->text) cold_out_str(out, doc->text, strlen(doc->text));
    return out->failed || out->len - start > RECORD_MAX_BYTES ? -1 : 0;
}

/** Postings of one term, newest row last. */
typedef struct {
    uint64_t count;
    uint32_t hash;
    uint32_t len;
    uint32_t last;
    uint32_t tf;
    ColdOut out;
    uint8_t key[];
} InvTerm;

struct ColdInverter {
    const char *tmp_dir;
    size_t max_bytes;
    size_t used;
    InvTerm **slots;
    size_t cap;
    size_t count;
    InvTerm **doc_terms;
    size_t ndoc;
    size_t doc_cap;
    uint64_t text_rows;
    uint64_t text_tokens;
    FILE **runs;
    char **run_paths;
    size_t nruns;
    ColdOut scratch;
    GV_BM25Config bm25;
};

ColdInverter *gv_cold_inverter_new(const char *tmp_dir, size_t max_bytes) {
    ColdInverter *v = (ColdInverter *)gv_calloc(1, sizeof(*v));
    if (!v) return NULL;
    v->tmp_dir = tmp_dir;
    v->max_bytes = max_bytes;
    bm25_config_init(&v->bm25);
    return v;
}

static void inverter_clear(ColdInverter *v) {
    for (size_t i = 0; i < v->cap; i++) {
        if (v->slots[i]) gv_free(v->slots[i]->out.buf);
        gv_free(v->slots[i]);
    }
    gv_free(v->slots);
    v->slots = NULL;
    v->cap = v->count = v->used = 0;
}

void gv_cold_inverter_free(ColdInverter *v) {
    if (!v) return;
    inverter_clear(v);
    for (size_t i = 0; i < v->nruns; i++) gv_cold_spool_close(v->runs[i], v->run_paths[i]);
    gv_free(v->runs);
    gv_free(v->run_paths);
    gv_free(v->doc_terms);
    gv_free(v->scratch.buf);
    gv_free(v);
}

/** @brief Term entry for @p key, created when new; NULL when out of memory. */
static InvTerm *inverter_term(ColdInverter *v, const void *key, size_t len) {
    if ((v->count + 1) * 4 > v->cap * 3) {
        size_t cap = v->cap ? v->cap * 2 : 256;
        InvTerm **ns = (InvTerm **)gv_calloc(cap, sizeof(*ns));
        if (!ns) return NULL;
        for (size_t i = 0; i < v->cap; i++) {
            if (!v->slots[i]) continue;
            size_t j = v->slots[i]->hash & (cap - 1);
            while (ns[j]) j = (j + 1) & (cap - 1);
            ns[j] = v->slots[i];
        }
        gv_free(v->slots);
        v->used += (cap - v->cap) * sizeof(*ns);
        v->slots = ns;
        v->cap = cap;
    }
    uint32_t hash = gv_fnv1a(key, len);
    size_t i = hash & (v->cap - 1);
    for (; v->slots[i]; i = (i + 1) & (v->cap - 1)) {
        InvTerm *t = v->slots[i];
        if (t->hash == hash && t->len == len && memcmp(t->key, key, len) == 0) return t;
    }
    InvTerm *t = (InvTerm *)gv_calloc(1, sizeof(*t) + len);
    if (!t) return NULL;
    t->hash = hash;
    t->len = (uint32_t)len;
    t->last = UINT32_MAX;
    memcpy(t->key, key, len);
    v->slots[i] = t;
    v->count++;
    v->used += sizeof(*t) + len + 16;
    return t;
}

/** @brief Append one posting; text postings (@p dl set) carry their term frequency and document length. */
static void put_post(ColdOut *out, uint32_t gap, int text, uint32_t tf, uint32_t dl) {
    cold_out_varint(out, gap);
    if (!text) return;
    cold_out_varint(out, (uint64_t)dl << 1 | (tf > 1));
    if (tf > 1) cold_out_varint(out, tf);
}

static int term_add(ColdInverter *v, InvTerm *t, uint32_t row, int text, uint32_t tf, uint32_t dl) {
    if (t->count && t->last == row) return 0;
    size_t cap = t->out.cap;
    put_post(&t->out, row - t->last - 1, text, tf, dl);
    v->used += t->out.cap - cap;
    t->last = row;
    t->count++;
    return t->out.failed ? -1 : 0;
}

/** @brief Index one attribute value; keys sort by name, numbers before strings, then by value. */
static int invert_value(ColdInverter *v, uint32_t row, const char *key, const char *value) {
    ColdOut *s = &v->scratch;
    char *end = NULL;
    double num = gv_strtod_c(value, &end);
    int prefix = end != value, numeric = prefix && !isnan(num);
    s->len = 0;
    cold_out_u8(s, 'A');
    cold_out_bytes(s, key, strlen(key) + 1);
    cold_out_u8(s, numeric ? KEY_NUMBER : KEY_STRING);
    if (numeric) {
        uint64_t bits;
        memcpy(&bits, &num, 8);
        bits = bits >> 63 ? ~bits : bits | UINT64_C(1) << 63;
        for (int i = 7; i >= 0; i--) cold_out_u8(s, (uint8_t)(bits >> (8 * i)));
    }
    cold_out_bytes(s, value, strlen(value));
    InvTerm *t = s->failed ? NULL : inverter_term(v, s->buf, s->len);
    return t ? term_add(v, t, row, 0, 0, 0) : -1;
}

/** @brief tokenizer_analyze() sink counting one token of the current text. */
static int token_sink(void *ctx, const char *token, size_t len, size_t position, size_t start, size_t end) {
    ColdInverter *v = (ColdInverter *)ctx;
    char key[COLD_MAX_TERM + 1];
    (void)position;
    (void)start;
    (void)end;
    if (len > COLD_MAX_TERM) return -1;
    key[0] = 'T';
    memcpy(key + 1, token, len);
    InvTerm *t = inverter_term(v, key, len + 1);
    if (!t) return -1;
    if (t->tf++ == 0) {
        if (v->ndoc == v->doc_cap) {
            size_t cap = v->doc_cap ? v->doc_cap * 2 : 64;
            InvTerm **nd = (InvTerm **)gv_realloc(v->doc_terms, cap * sizeof(*nd));
            if (!nd) return -1;
            v->doc_terms = nd;
            v->doc_cap = cap;
        }
        v->doc_terms[v->ndoc++] = t;
    }
    return 0;
}

static int invert_text(ColdInverter *v, uint32_t row, const char *text) {
    v->ndoc = 0;
    size_t len = strlen(text);
    int rc = len ? tokenizer_analyze(&v->bm25.tokenizer, text, len, NULL, NULL, token_sink, v) : 0;
    uint64_t dl = 0;
    for (size_t i = 0; i < v->ndoc; i++) dl += v->doc_terms[i]->tf;
    for (size_t i = 0; i < v->ndoc; i++) {
        InvTerm *t = v->doc_terms[i];
        if (rc == 0) rc = term_add(v, t, row, 1, t->tf, (uint32_t)dl);
        t->tf = 0;
    }
    v->text_rows++;
    v->text_tokens += dl;
    return rc;
}

/** @brief Index the value at @p in under @p key; 0 or -1. */
static int invert_typed(ColdInverter *v, uint32_t row, const char *key, ColdIn *in) {
    char buf[64];
    switch (cold_in_u8(in)) {
    case GV_META_TYPE_NULL:
        return in->bad ? -1 : 0;
    case GV_META_TYPE_STRING: {
        const char *s = cold_in_str(in);
        return s ? invert_value(v, row, key, s) : -1;
    }
    case GV_META_TYPE_INT64:
        snprintf(buf, sizeof(buf), "%" PRId64, (int64_t)cold_in_u64(in));
        return in->bad ? -1 : invert_value(v, row, key, buf);
    case GV_META_TYPE_FLOAT64: {
        double d = cold_in_f64(in);
        gv_snprintf_c(buf, sizeof(buf), "%.15g", d);
        if (gv_strtod_c(buf, NULL) != d) gv_fmt_double_c(buf, sizeof(buf), d);
        return in->bad ? -1 : invert_value(v, row, key, buf);
    }
    case GV_META_TYPE_BOOL: {
        int b = cold_in_u8(in);
        return in->bad ? -1 : invert_value(v, row, key, b ? "true" : "false");
    }
    case GV_META_TYPE_ARRAY: {
        uint64_t n = cold_in_varint(in);
        for (uint64_t i = 0; i < n; i++) {
            const char *s = cold_in_str(in);
            if (!s || invert_value(v, row, key, s) != 0) return -1;
        }
        return in->bad ? -1 : 0;
    }
    default:
        return -1;
    }
}

static int cmp_key(const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
    int c = memcmp(a, b, an < bn ? an : bn);
    return c ? c : (an > bn) - (an < bn);
}

static int cmp_term(const void *a, const void *b) {
    const InvTerm *x = *(InvTerm *const *)a, *y = *(InvTerm *const *)b;
    return cmp_key(x->key, x->len, y->key, y->len);
}

/** @brief Move the terms to the front of the slot array, sorted. */
static void inverter_sort(ColdInverter *v) {
    size_t n = 0;
    for (size_t i = 0; i < v->cap; i++) {
        if (!v->slots[i]) continue;
        InvTerm *t = v->slots[i];
        v->slots[i] = NULL;
        v->slots[n++] = t;
    }
    if (n) qsort(v->slots, n, sizeof(*v->slots), cmp_term);
}

/** @brief Write the terms held in memory as one sorted run; 0 or -1. */
static int inverter_spill(ColdInverter *v) {
    FILE **nr = (FILE **)gv_realloc(v->runs, (v->nruns + 1) * sizeof(*nr));
    if (nr) v->runs = nr;
    char **np = nr ? (char **)gv_realloc(v->run_paths, (v->nruns + 1) * sizeof(*np)) : NULL;
    if (!np) return -1;
    v->run_paths = np;
    int rc = gv_cold_spool_open(v->tmp_dir, &nr[v->nruns], &np[v->nruns]);
    FILE *f = nr[v->nruns++];
    if (rc != 0) return -1;
    inverter_sort(v);
    int ok = 1;
    for (size_t i = 0; ok && i < v->count; i++) {
        const InvTerm *t = v->slots[i];
        uint8_t head[24];
        gv_put_u32(head, t->len);
        gv_put_u32(head + 4, 0);
        gv_put_u64(head + 8, t->count);
        gv_put_u64(head + 16, t->out.len);
        ok = fwrite(head, 1, sizeof(head), f) == sizeof(head) && fwrite(t->key, 1, t->len, f) == t->len &&
             fwrite(t->out.buf, 1, t->out.len, f) == t->out.len;
    }
    inverter_clear(v);
    return ok && fflush(f) == 0 && fseek(f, 0, SEEK_SET) == 0 ? 0 : -1;
}

int gv_cold_inverter_add(ColdInverter *v, uint32_t row, const uint8_t *rec, size_t len) {
    if (len == 0) return 0;
    ColdIn in = {rec, rec + len, 0};
    uint64_t n = cold_in_varint(&in);
    for (uint64_t i = 0; i < n; i++) {
        const char *key = cold_in_str(&in);
        if (!key || invert_typed(v, row, key, &in) != 0) return -1;
    }
    if (cold_in_u8(&in)) {
        const char *text = cold_in_str(&in);
        if (!text || invert_text(v, row, text) != 0) return -1;
    }
    if (in.bad || in.p != in.end) return -1;
    return v->used > v->max_bytes ? inverter_spill(v) : 0;
}

/** A sorted run of terms, in memory or in a spill file. */
typedef struct {
    FILE *f;
    InvTerm **terms;
    size_t left;
    const uint8_t *key;
    size_t len;
    uint64_t count;
    ColdIn data;
    ColdOut buf;
} InvCursor;

/** @brief Step to the next term; 1, 0 at the end, or -1. */
static int cursor_next(InvCursor *c) {
    c->key = NULL;
    if (!c->f) {
        if (c->left == 0) return 0;
        const InvTerm *t = *c->terms++;
        c->left--;
        c->key = t->key;
        c->len = t->len;
        c->count = t->count;
        c->data = (ColdIn){t->out.buf, t->out.buf + t->out.len, 0};
        return 1;
    }
    uint8_t head[24];
    size_t got = fread(head, 1, sizeof(head), c->f);
    if (got == 0 && feof(c->f)) return 0;
    if (got != sizeof(head)) return -1;
    c->len = gv_get_u32(head);
    c->count = gv_get_u64(head + 8);
    size_t bytes = (size_t)gv_get_u64(head + 16);
    c->buf.len = 0;
    uint8_t *p = cold_out(&c->buf, c->len + bytes);
    if (!p || fread(p, 1, c->len + bytes, c->f) != c->len + bytes) return -1;
    c->key = p;
    c->data = (ColdIn){p + c->len, p + c->len + bytes, 0};
    return 1;
}

/** Output side of an inversion. */
typedef struct {
    ColdSink sink;
    void *arg;
    uint32_t rows;
    size_t words;
    double k1, b, avgdl;
    ColdOut keys;
    ColdOut dict;
    ColdOut block;
    ColdOut dict_block;
    ColdOut set;
    ColdOut first;
    ColdOut last;
    ColdOut key_blocks;
    ColdOut tmp;
    char *key;
    int numeric;
    double lo, hi;
    uint32_t nkeys, nblocks, ndict;
    const ColdSlotSource *slots;
    uint32_t slot_max;       /**< Values with more rows than this get no slots; 0 when nothing does. */
    uint64_t budget;
    uint64_t nvalues;        /**< Values of the current key with slots. */
    int any_number;
    ColdOut slot_rows;       /**< Row of every slot of the current key. */
    ColdOut slot_first;      /**< First slot of every value block, as varint steps. */
    uint32_t block_slot;
    uint32_t last_slot;
    uint64_t *present;
    uint64_t *number;
    uint64_t *bits;
} InvWriter;

/** @brief Checksum @p o, hand it to the sink and empty it; 0 or -1. */
static int put_block(InvWriter *w, ColdOut *o, ColdAddr *at) {
    cold_out_u32(o, gv_cold_crc(o->buf, o->len));
    int rc = o->failed ? -1 : w->sink(w->arg, o->buf, o->len, at);
    o->len = 0;
    return rc;
}

static void put_bound(ColdOut *o, const ColdOut *s) {
    cold_out_str(o, (const char *)s->buf, s->len < COLD_BOUND_BYTES ? s->len : COLD_BOUND_BYTES);
}

/** @brief Finish the current block of values; 0 or -1. */
static int flush_values(InvWriter *w) {
    if (w->block.len == 0) return 0;
    ColdAddr at;
    if (put_block(w, &w->block, &at) != 0) return -1;
    cold_out_addr(&w->key_blocks, at);
    cold_out_u8(&w->key_blocks, (uint8_t)w->numeric);
    if (w->numeric) {
        cold_out_f64(&w->key_blocks, w->lo);
        cold_out_f64(&w->key_blocks, w->hi);
    } else {
        put_bound(&w->key_blocks, &w->first);
        put_bound(&w->key_blocks, &w->last);
    }
    cold_out_varint(&w->slot_first, w->block_slot - w->last_slot);
    w->last_slot = w->block_slot;
    w->nblocks++;
    return 0;
}

/** @brief Lay out @p n consecutive slots as a codes block at @p codes and a refining block at @p fine, checksums included. */
static void slot_blocks(const uint8_t *raw, size_t n, size_t bits, uint8_t *codes, uint8_t *fine) {
    size_t size = gv_cold_codes_size(COLD_SLOT_ROWS, bits), row = cold_fine_bytes(bits);
    ColdCodes c;
    gv_cold_codes_map(&c, codes, COLD_SLOT_ROWS);
    for (size_t i = 0; i < n; i++, raw += cold_slot_bytes(bits)) {
        memcpy(codes + (c.ids - codes) + i * 8, raw, 8);
        memcpy(codes + (c.add - codes) + i * 4, raw + 8, 4);
        memcpy(codes + (c.scale - codes) + i * 4, raw + 12, 4);
        memcpy(codes + (c.vec_crc - codes) + i * 4, raw + 16, 4);
        memcpy(codes + (c.codes - codes) + i * (bits / 8), raw + COLD_SLOT_HEAD, bits / 8);
        memcpy(fine + i * row, raw + COLD_SLOT_HEAD + bits / 8, row);
    }
    gv_put_u32(codes + size - 4, gv_cold_crc(codes, size - 4));
    gv_put_u32(fine + COLD_SLOT_ROWS * row, gv_cold_crc(fine, COLD_SLOT_ROWS * row));
}

/** @brief Write the current key's slots in checksummed blocks and append their description to its entry; 0 or -1. */
static int put_slots(InvWriter *w) {
    size_t n = w->slot_rows.len / sizeof(uint32_t), bits = w->slots ? w->slots->bits : 0;
    size_t size = cold_slot_bytes(bits), codes = gv_cold_codes_size(COLD_SLOT_ROWS, bits), fine = cold_fine_block(bits);
    int wanted = n >= SLOT_MIN_ROWS && n <= w->budget && (w->any_number || n / SLOT_MIN_REPEAT >= w->nvalues);
    if (w->slot_rows.failed || w->slot_first.failed) return -1;
    cold_out_varint(&w->keys, wanted ? w->slot_max : 0);
    if (!wanted) return 0;
    w->budget -= n;
    cold_out_varint(&w->keys, n);
    cold_out_bytes(&w->keys, w->slot_first.buf, w->slot_first.len);
    const uint32_t *rows = (const uint32_t *)(const void *)w->slot_rows.buf;
    size_t blocks = (n + COLD_SLOT_ROWS - 1) / COLD_SLOT_ROWS;
    for (size_t at = 0; at < blocks; at += COLD_SLOT_CHUNK) {
        size_t m = blocks - at < COLD_SLOT_CHUNK ? blocks - at : COLD_SLOT_CHUNK, first = at * COLD_SLOT_ROWS;
        size_t count = n - first < m * COLD_SLOT_ROWS ? n - first : m * COLD_SLOT_ROWS;
        w->tmp.len = w->set.len = 0;
        uint8_t *raw = cold_out(&w->tmp, count * size), *out = raw ? cold_out(&w->set, m * (codes + fine)) : NULL;
        if (!out || w->slots->read(w->slots->arg, rows + first, count, raw) != 0) return -1;
        memset(out, 0, m * (codes + fine));
        for (size_t i = 0; i < m; i++) {
            size_t left = count - i * COLD_SLOT_ROWS;
            slot_blocks(raw + i * COLD_SLOT_ROWS * size, left < COLD_SLOT_ROWS ? left : COLD_SLOT_ROWS, bits, out + i * codes,
                        out + m * codes + i * fine);
        }
        ColdAddr addr;
        if (w->sink(w->arg, w->set.buf, w->set.len, &addr) != 0) return -1;
        cold_out_addr(&w->keys, addr);
    }
    return 0;
}

/** @brief Describe a row set in the current key's entry, storing it when it is neither empty nor full. 0 or -1. */
static int put_set(InvWriter *w, const uint64_t *bits) {
    uint64_t n = 0;
    for (size_t i = 0; i < w->words; i++) n += (uint64_t)__builtin_popcountll(bits[i]);
    ColdSetKind kind = n == 0 ? COLD_SET_NONE : n == w->rows ? COLD_SET_ALL : COLD_SET_STORED;
    cold_out_u8(&w->keys, (uint8_t)kind);
    if (kind != COLD_SET_STORED) return 0;
    ColdAddr at;
    w->tmp.len = 0;
    gv_cold_rows_encode(&w->tmp, bits, w->rows);
    if (put_block(w, &w->tmp, &at) != 0) return -1;
    cold_out_addr(&w->keys, at);
    return 0;
}

/** @brief Finish the current attribute key; 0 or -1. */
static int flush_key(InvWriter *w) {
    if (!w->key) return 0;
    if (flush_values(w) != 0) return -1;
    cold_out_str(&w->keys, w->key, strlen(w->key));
    if (put_set(w, w->present) != 0 || put_set(w, w->number) != 0) return -1;
    cold_out_varint(&w->keys, w->nblocks);
    cold_out_bytes(&w->keys, w->key_blocks.buf, w->key_blocks.len);
    if (put_slots(w) != 0) return -1;
    w->key_blocks.len = w->slot_rows.len = w->slot_first.len = 0;
    w->nvalues = 0;
    w->any_number = 0;
    w->last_slot = 0;
    w->nblocks = 0;
    w->nkeys++;
    memset(w->present, 0, w->words * 8);
    memset(w->number, 0, w->words * 8);
    gv_free(w->key);
    w->key = NULL;
    return w->keys.failed ? -1 : 0;
}

/** @brief Write one attribute value and its rows; 0 or -1. */
static int put_value(InvWriter *w, const uint8_t *key, size_t len, const ColdPost *posts, size_t n) {
    const char *name = (const char *)key + 1;
    size_t at = strlen(name) + 2;
    int numeric = key[at++] == KEY_NUMBER;
    double num = 0;
    if (numeric) {
        uint64_t bits = 0;
        for (int i = 0; i < 8; i++) bits = bits << 8 | key[at++];
        bits = bits >> 63 ? bits & ~(UINT64_C(1) << 63) : ~bits;
        memcpy(&num, &bits, 8);
    }
    if (!w->key || strcmp(w->key, name) != 0) {
        if (flush_key(w) != 0 || !(w->key = gv_dup_cstr(name))) return -1;
    } else if ((numeric != w->numeric || w->block.len >= block_target(VALUE_BLOCK_BYTES, w->nblocks)) && flush_values(w) != 0) {
        return -1;
    }
    w->tmp.len = 0;
    cold_out_bytes(&w->tmp, key + at, len - at);
    cold_out_u8(&w->tmp, 0);
    if (w->tmp.failed) return -1;
    char *end = NULL, *value = (char *)w->tmp.buf;
    (void)gv_strtod_c(value, &end);
    int prefix = end != value;
    if (w->block.len == 0) {
        w->numeric = numeric;
        w->block_slot = (uint32_t)(w->slot_rows.len / sizeof(uint32_t));
        w->lo = num;
        w->first.len = 0;
        cold_out_bytes(&w->first, key + at, len - at);
    }
    w->hi = num;
    w->last.len = 0;
    cold_out_bytes(&w->last, key + at, len - at);
    for (size_t i = 0; i < n; i++) {
        w->present[posts[i].row >> 6] |= UINT64_C(1) << (posts[i].row & 63);
        if (prefix) w->number[posts[i].row >> 6] |= UINT64_C(1) << (posts[i].row & 63);
    }
    if (n <= w->slot_max) {
        w->nvalues++;
        w->any_number |= numeric;
        for (size_t i = 0; i < n; i++) cold_out_bytes(&w->slot_rows, &posts[i].row, sizeof(uint32_t));
        if (w->slot_rows.len / sizeof(uint32_t) >= UINT32_MAX) return -1;
    }
    cold_out_str(&w->block, value, len - at);
    cold_out_varint(&w->block, n);
    w->tmp.len = w->set.len = 0;
    if (n < 64) {
        cold_out_u8(&w->set, 0);
        cold_out_varint(&w->set, n);
        for (size_t i = 0; i < n; i++) cold_out_varint(&w->set, posts[i].row - (i ? posts[i - 1].row + 1 : 0));
    } else {
        memset(w->bits, 0, w->words * 8);
        for (size_t i = 0; i < n; i++) w->bits[posts[i].row >> 6] |= UINT64_C(1) << (posts[i].row & 63);
        gv_cold_rows_encode(&w->set, w->bits, w->rows);
    }
    cold_out_varint(&w->block, w->set.len);
    cold_out_bytes(&w->block, w->set.buf, w->set.len);
    return w->block.failed || w->first.failed || w->last.failed || w->set.failed ? -1 : 0;
}

/** @brief Finish the current dictionary block; 0 or -1. */
static int flush_dict(InvWriter *w) {
    if (w->dict_block.len == 0) return 0;
    ColdAddr at;
    if (put_block(w, &w->dict_block, &at) != 0) return -1;
    cold_out_addr(&w->dict, at);
    cold_out_str(&w->dict, (const char *)w->first.buf, w->first.len);
    w->ndict++;
    return w->dict.failed ? -1 : 0;
}

/** @brief Write one term and its postings; 0 or -1. */
static int put_term(InvWriter *w, const uint8_t *term, size_t len, const ColdPost *posts, size_t n) {
    ColdOut *d = &w->dict_block;
    if (d->len >= block_target(DICT_BLOCK_BYTES, w->ndict) && flush_dict(w) != 0) return -1;
    if (d->len == 0) {
        w->first.len = 0;
        cold_out_bytes(&w->first, term, len);
    }
    cold_out_str(d, (const char *)term, len);
    cold_out_varint(d, n);
    w->tmp.len = w->set.len = 0;
    uint32_t prev = UINT32_MAX;
    for (size_t at = 0; at < n; at += COLD_POSTINGS) {
        size_t m = n - at < COLD_POSTINGS ? n - at : COLD_POSTINGS, start = w->tmp.len, best = at;
        uint32_t max_tf = 0, min_dl = UINT32_MAX, before = prev;
        double top = -1.0;
        for (size_t i = at; i < at + m; i++) {
            put_post(&w->tmp, posts[i].row - prev - 1, 1, posts[i].tf, posts[i].dl);
            prev = posts[i].row;
            if (posts[i].tf > max_tf) max_tf = posts[i].tf;
            if (posts[i].dl < min_dl) min_dl = posts[i].dl;
            double s = gv_bm25_term_score(1.0, posts[i].tf, posts[i].dl, w->k1, w->b, w->avgdl);
            if (s > top) {
                top = s;
                best = i;
            }
        }
        if (n <= COLD_POSTINGS || w->tmp.failed) continue;
        cold_out_varint(&w->set, prev - before - 1);
        cold_out_varint(&w->set, w->tmp.len - start);
        cold_out_varint(&w->set, max_tf);
        cold_out_varint(&w->set, min_dl);
        cold_out_varint(&w->set, posts[best].tf);
        cold_out_varint(&w->set, posts[best].dl);
        cold_out_u32(&w->set, gv_cold_crc(w->tmp.buf + start, w->tmp.len - start));
    }
    if (w->tmp.failed || w->set.failed) return -1;
    if (n > COLD_POSTINGS) {
        ColdAddr at;
        if (w->sink(w->arg, w->tmp.buf, w->tmp.len, &at) != 0) return -1;
        cold_out_addr(d, at);
        cold_out_varint(d, w->set.len);
        cold_out_bytes(d, w->set.buf, w->set.len);
    } else {
        cold_out_varint(d, w->tmp.len);
        cold_out_bytes(d, w->tmp.buf, w->tmp.len);
    }
    return d->failed || w->first.failed ? -1 : 0;
}

/** @brief Gather the postings of the smallest key across the cursors and step past it; the count, or -1. */
static long long merge_term(InvCursor *c, size_t nc, ColdOut *key, ColdPost **posts, size_t *cap) {
    const InvCursor *min = NULL;
    for (size_t i = 0; i < nc; i++) {
        if (c[i].key && (!min || cmp_key(c[i].key, c[i].len, min->key, min->len) < 0)) min = &c[i];
    }
    if (!min) return 0;
    key->len = 0;
    cold_out_bytes(key, min->key, min->len);
    if (key->failed) return -1;
    int text = key->buf[0] == 'T';
    size_t n = 0;
    for (size_t i = 0; i < nc; i++) {
        if (!c[i].key || cmp_key(c[i].key, c[i].len, key->buf, key->len) != 0) continue;
        if (n + c[i].count > *cap) {
            *cap = (n + (size_t)c[i].count) * 2;
            ColdPost *np = (ColdPost *)gv_realloc(*posts, *cap * sizeof(*np));
            if (!np) return -1;
            *posts = np;
        }
        uint32_t prev = UINT32_MAX;
        for (uint64_t j = 0; j < c[i].count; j++) {
            ColdPost p = {.row = prev + 1 + (uint32_t)cold_in_varint(&c[i].data)};
            if (text) {
                uint64_t v = cold_in_varint(&c[i].data);
                p.dl = (uint32_t)(v >> 1);
                p.tf = v & 1 ? (uint32_t)cold_in_varint(&c[i].data) : 1;
            }
            prev = p.row;
            (*posts)[n++] = p;
        }
        if (c[i].data.bad || cursor_next(&c[i]) < 0) return -1;
    }
    return (long long)n;
}

int gv_cold_inverter_finish(ColdInverter *v, uint32_t rows, ColdSink sink, void *arg, const ColdSlotSource *slots, ColdOut *dir) {
    InvWriter w = {.sink = sink, .arg = arg, .rows = rows, .words = ((size_t)rows + 63) / 64, .k1 = v->bm25.k1,
                   .b = v->bm25.b,
                   .avgdl = v->text_tokens ? (double)v->text_tokens / (double)v->text_rows : 1.0};
    if (slots && rows >= SLOT_MIN_ROWS) {
        w.slots = slots;
        w.slot_max = rows / SLOT_MAX_SHARE;
        w.budget = slots->budget;
    }
    if (v->nruns && inverter_spill(v) != 0) return -1;
    size_t nc = v->nruns ? v->nruns : 1, cap = 0;
    InvCursor *c = (InvCursor *)gv_calloc(nc, sizeof(*c));
    ColdPost *posts = NULL;
    ColdOut key = {0};
    w.present = (uint64_t *)gv_calloc(w.words + 1, 8);
    w.number = (uint64_t *)gv_calloc(w.words + 1, 8);
    w.bits = (uint64_t *)gv_calloc(w.words + 1, 8);
    int rc = c && w.present && w.number && w.bits ? 0 : -1;
    if (rc == 0 && !v->nruns) {
        inverter_sort(v);
        c[0].terms = v->slots;
        c[0].left = v->count;
    }
    for (size_t i = 0; rc == 0 && i < nc; i++) {
        if (v->nruns) c[i].f = v->runs[i];
        if (cursor_next(&c[i]) < 0) rc = -1;
    }
    long long n = 0;
    while (rc == 0 && (n = merge_term(c, nc, &key, &posts, &cap)) > 0) {
        if (key.buf[0] == 'A') rc = put_value(&w, key.buf, key.len, posts, (size_t)n);
        else if (w.key && flush_key(&w) != 0) rc = -1;
        else rc = put_term(&w, key.buf + 1, key.len - 1, posts, (size_t)n);
    }
    if (n < 0) rc = -1;
    if (rc == 0) rc = flush_key(&w);
    if (rc == 0) rc = flush_dict(&w);
    if (rc == 0) {
        cold_out_varint(dir, v->text_rows);
        cold_out_varint(dir, v->text_tokens);
        cold_out_varint(dir, w.ndict);
        cold_out_bytes(dir, w.dict.buf, w.dict.len);
        cold_out_varint(dir, w.nkeys);
        cold_out_bytes(dir, w.keys.buf, w.keys.len);
        cold_out_u32(dir, gv_cold_crc(dir->buf, dir->len));
        if (dir->failed) rc = -1;
    }
    for (size_t i = 0; c && i < nc; i++) gv_free(c[i].buf.buf);
    ColdOut *bufs[] = {&w.keys, &w.dict, &w.block, &w.dict_block, &w.set, &w.first, &w.last, &w.key_blocks, &w.tmp, &w.slot_rows, &w.slot_first, &key};
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) gv_free(bufs[i]->buf);
    gv_free(w.key);
    gv_free(w.present);
    gv_free(w.number);
    gv_free(w.bits);
    gv_free(posts);
    gv_free(c);
    return rc;
}

/** @brief ColdSink appending to an in-memory image. */
static int image_sink(void *arg, const void *data, size_t len, ColdAddr *at) {
    ColdOut *o = (ColdOut *)arg;
    if (o->len + len > UINT32_MAX) return -1;
    *at = (ColdAddr){0, (uint32_t)o->len, (uint32_t)len};
    cold_out_bytes(o, data, len);
    return o->failed ? -1 : 0;
}

ColdAux *gv_cold_aux_from_log(const uint8_t *extra, size_t len, uint32_t rows) {
    ColdInverter *v = gv_cold_inverter_new(NULL, SIZE_MAX);
    ColdOut image = {0}, dir = {0};
    ColdIn in = {extra, extra + len, 0};
    int rc = v ? 0 : -1;
    for (uint32_t row = 0; rc == 0 && row < rows; row++) {
        uint64_t n = cold_in_varint(&in);
        const uint8_t *rec = cold_in(&in, n);
        rc = rec ? gv_cold_inverter_add(v, row, rec, (size_t)n) : -1;
    }
    if (rc == 0 && in.p != in.end) rc = -1;
    if (rc == 0) {
        gv_cold_aux_begin(&dir, rows, NULL, 0, 0.0f, NULL, 0, NULL, 0, (ColdAddr){0, 0, 0});
        rc = gv_cold_inverter_finish(v, rows, image_sink, &image, NULL, &dir);
    }
    gv_cold_inverter_free(v);
    ColdAux *a = NULL;
    if (rc == 0) a = gv_cold_aux_decode(dir.buf, dir.len, 0, 0);
    else gv_free(dir.buf);
    if (a) a->image = image.buf;
    else gv_free(image.buf);
    return a;
}
