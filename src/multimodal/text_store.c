/**
 * @file text_store.c
 * @brief File format of the text indexes: a page file whose postings are used in place (see text_index.h).
 *
 * All values are little-endian. Terms without documents are dropped on writing, the others keep their order.
 */

#include "multimodal/text_index.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>

enum {
    TEXT_SEC_HEAD = 1,
    TEXT_SEC_TERMS,     /**< Per term: u32 hash, u32 blocks; u64 name offset, first block, documents. */
    TEXT_SEC_SLOTS,     /**< Open-addressing table of u32 term + 1. */
    TEXT_SEC_NAMES,
    TEXT_SEC_LENS,      /**< u32 length per document number, GV_TEXT_ABSENT for unused ones. */
    TEXT_SEC_IDS,       /**< u64 public id per document number, when they differ. */
    TEXT_SEC_FWD,       /**< Term lists of the documents, back to back. */
    TEXT_SEC_FWD_OFF,   /**< u64 start of each document's list, and the end. */
    TEXT_SEC_BLOCKS,    /**< Block records of GV_TEXT_BLOCK_BYTES. */
    TEXT_SEC_DATA,      /**< Per block: document offsets, counts, positions. */
    TEXT_SEC_EXTRA
};

#define TEXT_HEAD_BYTES 171u
#define TEXT_HAS_IDS 1u
#define TEXT_HAS_POSITIONS 2u

typedef struct {
    uint32_t *new_id;       /**< Per term: number in the file, or GV_TEXT_NO_TERM. */
    uint32_t n_terms;
    uint64_t n_blocks, data_len, names_len, fwd_len;
} TextPlan;

/** @brief The bits of a double. */
static uint64_t text_f64_bits(double v) {
    uint64_t u;
    memcpy(&u, &v, 8);
    return u;
}

/** @brief The double with bits @p u. */
static double text_f64(uint64_t u) {
    double v;
    memcpy(&v, &u, 8);
    return v;
}

/** @brief Write @p n integers of @p width bytes in little-endian order. */
static void text_put_ints(GV_PfWriter *w, const void *src, size_t n, size_t width) {
    if (GV_LITTLE_ENDIAN || width == 1) {
        gv_pfw_write(w, src, n * width);
        return;
    }
    for (const uint8_t *p = src, *end = p + n * width; p < end; p += width) {
        uint8_t le[8];
        for (size_t i = 0; i < width; i++) le[i] = p[width - 1 - i];
        /* cppcheck-suppress uninitvar */
        gv_pfw_write(w, le, width);
    }
}

/** @brief Load every term and number those still in use; 0 or -1. */
static int text_plan(const GV_BM25Index *ix, TextPlan *p) {
    memset(p, 0, sizeof(*p));
    p->new_id = gv_alloc(((size_t)ix->n_terms + 1) * sizeof(*p->new_id));
    if (!p->new_id) return -1;
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        p->new_id[i] = GV_TEXT_NO_TERM;
        if (gv_text_term_df(ix, i) == 0) continue;
        const GV_TextTerm *t = gv_text_term_by_id(ix, i);
        if (!t) return -1;
        p->new_id[i] = p->n_terms++;
        p->n_blocks += t->pl.n;
        p->names_len += strlen(t->name) + 1;
        for (uint32_t b = 0; b < t->pl.n; b++) {
            const GV_PostBlock *k = &t->pl.blk[b];
            p->data_len += (uint64_t)k->count * ((uint64_t)k->doc_w + k->val_w) + (t->pl.pos ? t->pl.pos[b].len : 0);
        }
    }
    p->names_len++;
    return 0;
}

/** @brief Write the terms with their hash table and names; 0 or -1. */
static int text_write_terms(const GV_BM25Index *ix, const TextPlan *p, GV_PfWriter *w) {
    size_t slots = 8;
    while (slots < (size_t)p->n_terms * 2) slots *= 2;
    uint8_t *table = gv_calloc(slots, 4);
    if (!table) return -1;
    uint64_t name = 0, first = 0;
    gv_pfw_begin(w, TEXT_SEC_TERMS, 64);
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        if (p->new_id[i] == GV_TEXT_NO_TERM) continue;
        const GV_TextTerm *t = ix->terms[i];
        uint32_t h = hash_str(t->name);
        gv_pfw_u32(w, h);
        gv_pfw_u32(w, t->pl.n);
        gv_pfw_u64(w, name);
        gv_pfw_u64(w, first);
        gv_pfw_u64(w, t->pl.count);
        name += strlen(t->name) + 1;
        first += t->pl.n;
        size_t at = h & (slots - 1);
        while (gv_get_u32(table + at * 4) != 0) at = (at + 1) & (slots - 1);
        gv_put_u32(table + at * 4, p->new_id[i] + 1);
    }
    gv_pfw_begin(w, TEXT_SEC_SLOTS, 64);
    gv_pfw_write(w, table, slots * 4);
    gv_free(table);
    gv_pfw_begin(w, TEXT_SEC_NAMES, 64);
    for (uint32_t i = 0; i < ix->n_terms; i++)
        if (p->new_id[i] != GV_TEXT_NO_TERM) gv_pfw_write(w, ix->terms[i]->name, strlen(ix->terms[i]->name) + 1);
    gv_pfw_write(w, "", 1);
    return 0;
}

/** @brief Write the term lists of all documents with the new term numbers; 0 or -1. */
static int text_write_forward(const GV_BM25Index *ix, TextPlan *p, GV_PfWriter *w) {
    uint64_t *off = gv_alloc(((size_t)ix->n_docs + 1) * sizeof(*off));
    if (!off) return -1;
    gv_pfw_begin(w, TEXT_SEC_FWD, 64);
    for (uint32_t d = 0; d < ix->n_docs; d++) {
        off[d] = p->fwd_len;
        if (ix->len[d] == GV_TEXT_ABSENT) continue;
        const uint8_t *end = NULL, *q = gv_text_forward(ix, d, &end);
        uint32_t n = 0, id = 0, prev = 0, step;
        uint8_t buf[512], *o = buf;
        if (!q || !(q = gv_varint_get(q, end, &n))) goto fail;
        o = gv_varint_put(o, n);
        for (uint32_t i = 0; i < n; i++) {
            if (!(q = gv_varint_get(q, end, &step)) || (id += step) >= ix->n_terms || p->new_id[id] == GV_TEXT_NO_TERM)
                goto fail;
            o = gv_varint_put(o, p->new_id[id] - prev);
            prev = p->new_id[id];
            if (o - buf > (long)sizeof(buf) - 8) {
                gv_pfw_write(w, buf, (size_t)(o - buf));
                p->fwd_len += (uint64_t)(o - buf);
                o = buf;
            }
        }
        gv_pfw_write(w, buf, (size_t)(o - buf));
        p->fwd_len += (uint64_t)(o - buf);
    }
    off[ix->n_docs] = p->fwd_len;
    gv_pfw_begin(w, TEXT_SEC_FWD_OFF, 64);
    text_put_ints(w, off, (size_t)ix->n_docs + 1, 8);
    gv_free(off);
    return 0;
fail:
    gv_free(off);
    return -1;
}

/** @brief Write the block records, with bounds for the average length @p avgdl, and their data. */
static void text_write_blocks(const GV_BM25Index *ix, const TextPlan *p, GV_PfWriter *w, double avgdl) {
    uint64_t off = 0;
    gv_pfw_begin(w, TEXT_SEC_BLOCKS, 64);
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        const GV_PostList *pl = p->new_id[i] == GV_TEXT_NO_TERM ? NULL : &ix->terms[i]->pl;
        for (uint32_t b = 0; pl && b < pl->n; b++) {
            const GV_PostBlock *k = &pl->blk[b];
            uint32_t docs[GV_POST_BLOCK], tf[GV_POST_BLOCK], pos_len = pl->pos ? pl->pos[b].len : 0;
            float hi = -1.0f, lo = 0.0f;
            gv_post_unpack(k, docs, tf);
            for (uint32_t j = 0; j < k->count; j++) {
                float v = gv_text_impact(ix, tf[j], ix->len[docs[j]], avgdl);
                hi = j == 0 || v > hi ? v : hi;
                lo = j == 0 || v < lo ? v : lo;
            }
            gv_pfw_u32(w, k->first);
            gv_pfw_u32(w, k->last);
            gv_pfw_u32(w, gv_post_bits(hi));
            gv_pfw_u32(w, gv_post_bits(lo));
            gv_pfw_u32(w, k->count | (uint32_t)k->doc_w << 16 | (uint32_t)k->val_w << 24);
            gv_pfw_u32(w, pos_len);
            gv_pfw_u64(w, off);
            off += (uint64_t)k->count * ((uint64_t)k->doc_w + k->val_w) + pos_len;
        }
    }
    gv_pfw_begin(w, TEXT_SEC_DATA, GV_PF_MAP_ALIGN);
    for (uint32_t i = 0; i < ix->n_terms; i++) {
        const GV_PostList *pl = p->new_id[i] == GV_TEXT_NO_TERM ? NULL : &ix->terms[i]->pl;
        for (uint32_t b = 0; pl && b < pl->n; b++) {
            const GV_PostBlock *k = &pl->blk[b];
            text_put_ints(w, k->data, k->count, k->doc_w);
            text_put_ints(w, k->data + gv_post_stride(k) * k->doc_w, k->count, k->val_w);
            if (pl->pos && pl->pos[b].len) gv_pfw_write(w, pl->pos[b].data, pl->pos[b].len);
        }
    }
}

/** @brief Write the fixed header. */
static void text_write_head(const GV_BM25Index *ix, const TextPlan *p, GV_PfWriter *w, const GV_TextFileInfo *info) {
    const GV_TokenizerConfig *tk = &ix->config.tokenizer;
    double avgdl = gv_text_avgdl(ix);
    gv_pfw_begin(w, TEXT_SEC_HEAD, 64);
    gv_pfw_write(w, info->magic, 7);
    gv_pfw_u32(w, info->version);
    gv_pfw_u64(w, text_f64_bits(ix->config.k1));
    gv_pfw_u64(w, text_f64_bits(ix->config.b));
    gv_pfw_u64(w, text_f64_bits(avgdl));
    gv_pfw_u64(w, ix->live_docs);
    gv_pfw_u64(w, ix->total_len);
    gv_pfw_u64(w, ix->postings);
    gv_pfw_u64(w, ix->n_docs);
    gv_pfw_u64(w, p->n_terms);
    gv_pfw_u64(w, p->n_blocks);
    gv_pfw_u64(w, p->data_len);
    gv_pfw_u64(w, p->names_len);
    gv_pfw_u64(w, info->extra_len);
    gv_pfw_u32(w, (ix->ids ? TEXT_HAS_IDS : 0) | (ix->positions ? TEXT_HAS_POSITIONS : 0));
    gv_pfw_u32(w, (uint32_t)tk->type);
    gv_pfw_u32(w, tk->lowercase != 0);
    gv_pfw_u32(w, tk->remove_stopwords != 0);
    gv_pfw_u64(w, tk->min_token_length);
    gv_pfw_u64(w, tk->max_token_length == SIZE_MAX ? UINT64_MAX : tk->max_token_length);
    for (int i = 0; i < 3; i++) gv_pfw_u64(w, info->user[i]);
    gv_pfw_u64(w, 0);
}

int gv_text_write(const GV_BM25Index *ix, FILE *fp, const GV_TextFileInfo *info) {
    if (gv_pf_verify_all(ix->base.pf) != 0) return -1;
    TextPlan p = {0};
    GV_PfWriter w;
    int rc = -1;
    if (gv_pfw_open(&w, fp) != 0 || text_plan(ix, &p) != 0) goto out;
    text_write_head(ix, &p, &w, info);
    if (text_write_terms(ix, &p, &w) != 0) goto out;
    gv_pfw_begin(&w, TEXT_SEC_LENS, 64);
    text_put_ints(&w, ix->len, ix->n_docs, 4);
    if (ix->ids) {
        gv_pfw_begin(&w, TEXT_SEC_IDS, 64);
        text_put_ints(&w, ix->ids, ix->n_docs, 8);
    }
    if (text_write_forward(ix, &p, &w) != 0) goto out;
    text_write_blocks(ix, &p, &w, gv_text_avgdl(ix));
    if (info->extra_len) {
        gv_pfw_begin(&w, TEXT_SEC_EXTRA, 64);
        gv_pfw_write(&w, info->extra, info->extra_len);
    }
    rc = 0;
out:
    if (gv_pfw_finish(&w) != 0) rc = -1;
    gv_free(p.new_id);
    return rc;
}

/** @brief Native copy of @p n little-endian integers of @p width bytes; NULL when out of memory. */
static void *text_native_copy(const uint8_t *src, size_t n, size_t width) {
    uint8_t *out = gv_alloc(n * width + 1);
    for (size_t i = 0; out && i < n * width; i++) out[i / width * width + (width - 1 - i % width)] = src[i];
    return out;
}

int gv_text_block_native(GV_PostBlock *k) {
    size_t n = k->count;
    uint8_t *docs = text_native_copy(k->data, n, k->doc_w), *vals = text_native_copy(k->data + n * k->doc_w, n, k->val_w);
    uint8_t *data = gv_alloc(n * ((size_t)k->doc_w + k->val_w));
    if (docs && vals && data) {
        memcpy(data, docs, n * k->doc_w);
        memcpy(data + n * k->doc_w, vals, n * k->val_w);
        k->data = data;
        k->cap = k->count;
        data = NULL;
    }
    gv_free(data);
    gv_free(docs);
    gv_free(vals);
    return k->cap ? 0 : -1;
}

/** @brief Check the tables that queries index without looking; 0 or -1. */
static int text_check(const GV_BM25Index *ix) {
    const GV_TextBase *b = &ix->base;
    uint64_t first = 0, postings = 0, live = 0, length = 0;
    if (b->names_len == 0 || b->names[b->names_len - 1] != '\0') return -1;
    for (uint32_t i = 0; i < b->n_terms; i++) {
        const uint8_t *r = b->terms + (size_t)i * 32u;
        uint32_t blocks = gv_get_u32(r + 4);
        uint64_t df = gv_get_u64(r + 24);
        if (gv_get_u64(r + 8) >= b->names_len || gv_get_u64(r + 16) != first || blocks == 0 ||
            blocks > b->n_blocks - first || df < blocks || df > (uint64_t)blocks * GV_POST_BLOCK)
            return -1;
        first += blocks;
        postings += df;
    }
    for (size_t i = 0; i <= b->mask; i++)
        if (gv_get_u32(b->slots + i * 4) > b->n_terms) return -1;
    for (uint32_t d = 0; d < b->n_docs; d++) {
        uint32_t len = ix->len[d];
        live += len != GV_TEXT_ABSENT;
        length += len != GV_TEXT_ABSENT ? len : 0;
    }
    return first == b->n_blocks && postings == ix->postings && live == ix->live_docs && length == ix->total_len ? 0 : -1;
}

/** @brief Load the lengths and ids of the documents; 0 or -1. */
static int text_attach_docs(GV_BM25Index *ix, GV_PageFile *pf, int mapped) {
    const void *len = NULL, *ids = NULL;
    uint32_t n = ix->base.n_docs;
    if (gv_pf_load(pf, TEXT_SEC_LENS, (uint64_t)n * 4, &len) != 0 ||
        (mapped && gv_pf_load(pf, TEXT_SEC_IDS, (uint64_t)n * 8, &ids) != 0))
        return -1;
    ix->len = (uint32_t *)(uintptr_t)len;
    ix->ids = (uint64_t *)(uintptr_t)ids;
    if (!GV_LITTLE_ENDIAN) {
        ix->len = text_native_copy(len, n, 4);
        ix->ids = mapped ? text_native_copy(ids, n, 8) : NULL;
        ix->cap_docs = n ? n : 1;
        ix->fwd = gv_calloc((size_t)n + 1, sizeof(*ix->fwd));
        if (!ix->len || (mapped && !ix->ids) || !ix->fwd) return -1;
    }
    ix->n_docs = n;
    if (!mapped) return 0;
    if (gv_id_map_reserve(&ix->slots, ix->live_docs < n ? ix->live_docs : n) != 0) return -1;
    for (uint32_t d = 0; d < n; d++) {
        if (ix->len[d] == GV_TEXT_ABSENT) continue;
        if (ix->ids[d] >= SIZE_MAX || gv_id_map_get(&ix->slots, ix->ids[d]) != GV_ID_MAP_NONE ||
            gv_id_map_put(&ix->slots, ix->ids[d], d) != 0)
            return -1;
    }
    return 0;
}

/** @brief Attach the sections of @p pf to the empty index; 0 or -1. */
static int text_attach(GV_BM25Index *ix, GV_PageFile *pf, const uint8_t *head) {
    GV_TextBase *b = &ix->base;
    uint64_t docs = gv_get_u64(head + 59), terms = gv_get_u64(head + 67), slots, len, off_len;
    const void *sec;
    ix->live_docs = (size_t)gv_get_u64(head + 35);
    ix->total_len = (size_t)gv_get_u64(head + 43);
    ix->postings = (size_t)gv_get_u64(head + 51);
    ix->ref_avgdl = text_f64(gv_get_u64(head + 27));
    b->n_blocks = gv_get_u64(head + 75);
    b->data_len = gv_get_u64(head + 83);
    b->names_len = gv_get_u64(head + 91);
    if (docs >= UINT32_MAX || terms >= UINT32_MAX / 4 || b->n_blocks > UINT64_MAX / GV_TEXT_BLOCK_BYTES ||
        b->names_len > SIZE_MAX || !(ix->ref_avgdl > 0.0 && ix->ref_avgdl < 1e18))
        return -1;
    b->n_docs = (uint32_t)docs;
    if (gv_pf_load(pf, TEXT_SEC_TERMS, terms * 32u, &sec) != 0) return -1;
    b->terms = sec;
    if (gv_pf_load(pf, TEXT_SEC_NAMES, b->names_len, &sec) != 0) return -1;
    b->names = sec;
    b->slots = gv_pf_section(pf, TEXT_SEC_SLOTS, &slots, NULL, 1);
    if (!b->slots || gv_pf_verify_section(pf, TEXT_SEC_SLOTS) != 0 || slots % 4 != 0 || slots / 4 <= terms ||
        ((slots / 4) & (slots / 4 - 1)) != 0)
        return -1;
    b->mask = (size_t)(slots / 4) - 1;
    if (text_attach_docs(ix, pf, (gv_get_u32(head + 107) & TEXT_HAS_IDS) != 0) != 0) return -1;
    b->fwd = gv_pf_section(pf, TEXT_SEC_FWD, &b->fwd_len, &b->fwd_at, 1);
    b->fwd_off = gv_pf_section(pf, TEXT_SEC_FWD_OFF, &off_len, &b->fwd_off_at, 1);
    b->blocks = gv_pf_section(pf, TEXT_SEC_BLOCKS, &len, &b->blocks_at, 1);
    if (!b->fwd || !b->fwd_off || !b->blocks || off_len != (docs + 1) * 8 || len != b->n_blocks * GV_TEXT_BLOCK_BYTES)
        return -1;
    b->data = gv_pf_section(pf, TEXT_SEC_DATA, &len, &b->data_at, 1);
    if (!b->data || len != b->data_len) return -1;
    b->n_terms = (uint32_t)terms;
    ix->terms = gv_calloc((size_t)terms + 1, sizeof(*ix->terms));
    if (!ix->terms || text_check(ix) != 0) return -1;
    ix->n_terms = ix->cap_terms = b->n_terms;
    ix->live_terms = b->n_terms;
    b->pf = gv_pf_ref(pf);
    gv_pf_schedule(pf, TEXT_SEC_DATA, NULL, 0);
    gv_pf_opened(pf, 1);
    return 0;
}

GV_BM25Index *gv_text_open(FILE *fp, const char *path, GV_TextFileInfo *info) {
    GV_PageFile *pf = gv_pf_open(fp, path);
    const void *sec;
    GV_BM25Index *ix = NULL;
    info->extra = NULL;
    if (pf && gv_pf_load(pf, TEXT_SEC_HEAD, TEXT_HEAD_BYTES, &sec) == 0) {
        const uint8_t *head = sec;
        GV_BM25Config c;
        bm25_config_init(&c);
        c.k1 = text_f64(gv_get_u64(head + 11));
        c.b = text_f64(gv_get_u64(head + 19));
        c.tokenizer.type = (GV_TokenizerType)gv_get_u32(head + 111);
        c.tokenizer.lowercase = (int)gv_get_u32(head + 115);
        c.tokenizer.remove_stopwords = (int)gv_get_u32(head + 119);
        c.tokenizer.min_token_length = (size_t)gv_get_u64(head + 123);
        uint64_t max = gv_get_u64(head + 131);
        c.tokenizer.max_token_length = max > SIZE_MAX ? SIZE_MAX : (size_t)max;
        for (int i = 0; i < 3; i++) info->user[i] = gv_get_u64(head + 139 + 8 * i);
        info->extra_len = (size_t)gv_get_u64(head + 99);
        int bad = memcmp(head, info->magic, 7) != 0 || gv_get_u32(head + 7) != info->version ||
                  c.tokenizer.type > GV_TOKENIZER_STANDARD || gv_get_u32(head + 107) > (TEXT_HAS_IDS | TEXT_HAS_POSITIONS) ||
                  (info->extra_len && gv_pf_load(pf, TEXT_SEC_EXTRA, info->extra_len, &info->extra) != 0);
        if (!bad) ix = gv_text_create(&c, (gv_get_u32(head + 107) & TEXT_HAS_POSITIONS) != 0);
        if (ix && text_attach(ix, pf, head) != 0) {
            bm25_destroy(ix);
            ix = NULL;
        }
    }
    gv_pf_unref(pf);
    return ix;
}
