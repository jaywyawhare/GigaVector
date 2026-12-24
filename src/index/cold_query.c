/**
 * @file cold_query.c
 * @brief Vector, text and hybrid search over a snapshot, with filters. The parts of a query share batches of reads.
 */

#include "cold_state.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/heap.h"
#include "core/id_map.h"
#include "index/ivf_base.h"
#include "multimodal/bm25.h"
#include "search/filter.h"
#include "search/fusion.h"

#define SHARE_SLACK         2.0
#define FILTER_GROUP_BYTES  ((size_t)4 << 20)
#define FILTER_WANT_ROWS    100
#define FILTER_MAX_EXACT    1024
#define FILTER_SPREAD       1.5
#define FILTER_MISS         0.01
#define FILTER_SLOT_BYTES   ((size_t)8 << 20)
#define FILTER_ROW_BYTES    ((size_t)18 << 20)
#define FILTER_FAR_BYTES    ((size_t)8 << 20)
#define FILTER_BROAD_BYTES  ((size_t)36 << 20)
#define FILTER_BROAD_SHARE  8
#define FILTER_DEEP_SHARE   16
#define FILTER_SEG_BYTES    ((size_t)1 << 19)
#define FILTER_SLOT_RERANK  128
#define FILTER_SIGN_RERANK  700
#define FILTER_MAX_LEAVES   64
#define FILTER_FAR_RERANK   400
#define FILTER_SEG_RERANK   32
#define FILTER_MAX_RERANK   1024
#define TEXT_WINDOW         ((uint32_t)1 << 16)
#define POST_CHUNK_BLOCKS   64
#define POST_CHUNK_DENSE    16
#define HYBRID_DEPTH        3
#define HYBRID_RRF_K        60.0

/** A row chosen by code, waiting for its exact distance. */
typedef struct {
    float dist;
    uint32_t seg;
    uint64_t id;
    uint32_t part;
    uint32_t off;
    uint32_t run_off;
    uint32_t crc;
} ColdCand;

typedef struct {
    float dist;
    uint64_t id;
} ColdBest;

/** A group, or a list inside it, ranked by centroid distance. */
typedef struct {
    float dist;
    uint32_t seg;
    uint32_t group;
    uint32_t list;
    uint32_t matches;
    float mean;         /**< Expected ranking distance of a row in the list. */
    float sd;
    float hits;         /**< Expected share of the result. */
} ColdProbe;

/** A row by position, ranked by text score. */
typedef struct {
    double dist;
    uint32_t unit;
    uint32_t row;
} ColdRowRef;

GV_HEAP_DEFINE(cand_heap, ColdCand)
GV_HEAP_DEFINE(best_heap, ColdBest)
GV_HEAP_DEFINE(probe_heap, ColdProbe)
GV_MIN_HEAP_DEFINE(text_heap, ColdRowRef)

/** A segment or pending log: rows that share one directory. */
typedef struct {
    ColdSeg *seg;
    ColdBlob *log;
    const ColdAux *aux;
    uint32_t rows;
    uint64_t *bits;      /**< Rows passing the filter; NULL when all or none do. */
    uint64_t matches;
    uint32_t *rank;      /**< Matching rows before each word of @c bits. */
    uint64_t *slots;     /**< Key and slot of every matching row, when all have one. */
    uint64_t slot_blocks; /**< Blocks they are in. */
    GV_IdMap blocks;     /**< Block address to position in the current load. */
} ColdUnit;

/** One query term in one unit. */
typedef struct {
    uint32_t unit;
    uint32_t term;
    uint64_t df;
    ColdPost *posts;       /**< Every posting, when there are few. */
    ColdPostBlock *blocks;
    size_t nblocks;
    ColdAddr region;
    size_t *fetch;         /**< Read of the current load each block is in, SIZE_MAX when skipped. */
    double bound;
} ColdTermRef;

typedef struct {
    uint64_t id;
    double score;
} ColdTextHit;

typedef enum { VEC_ROUTE, VEC_NEAR, VEC_PLAN, VEC_SCAN, VEC_ROWS, VEC_RERANK, VEC_DONE } VecState;
#define SLOT_NONE UINT64_MAX
typedef enum { TEXT_DICT, TEXT_POSTS, TEXT_IDS, TEXT_DONE } TextState;

typedef struct {
    GV_ColdIndex *ci;
    ColdSnap *snap;
    GV_ColdStats *st;
    const ColdPendingSet *pending;
    ColdUnit *units;
    size_t nunits;
    const GV_Filter *filter;
    int filtered;
    size_t depth;
    size_t top;            /**< Hits the caller wants; a hybrid query looks deeper but covers only these fully. */

    VecState vec;
    const float *query;
    const float *unit;
    float unit_norm2;
    float *rot;            /**< The rotated query, then its integers. */
    ColdWideQuery wide;
    float *lut;
    float lut_sum;
    int fine;              /**< Slots are read with their refining blocks. */
    size_t nprobe;
    int share_probe;       /**< nprobe is for the whole index: each segment gets a share. */
    size_t rerank;
    size_t far_rerank;     /**< With a filter: rerank once lists beyond the near ones are needed. */
    size_t slot_rerank;    /**< The same when only slots are read. */
    size_t sign_rerank;    /**< The same without their refining blocks, or when many rows match. */
    size_t want_rows;
    size_t code_bytes;     /**< With a filter: most codes to read beyond the near lists. */
    int all_groups;
    int exhausted;
    ColdProbe *probes;
    size_t nprobes;
    ColdProbe *slotted;    /**< Lists searched through their rows' slots; they follow the probes in the same array. */
    size_t nslotted;
    ColdProbe *nearby;       /**< With a filter: the closest lists, read while the filter is still being resolved. */
    size_t nnear;
    ColdFetch *lists;      /**< Codes of the probed lists; cached ones come last and are read while scanning. */
    const ColdProbe **list_probe;
    size_t missing;
    ColdRowRef *rows;
    size_t *row_at;        /**< Read of the current load each row's vector is in. */
    size_t nrows;
    ColdCand *cand;
    size_t ncand;
    ColdBest *best;
    size_t nbest;
    float *vecs;
    size_t first;          /**< This part's first read in the current load. */

    TextState text;
    char **terms;
    size_t nterms;
    double *idf;
    double avgdl;
    GV_BM25Config bm25;
    ColdTermRef *refs;
    size_t nrefs;
    size_t text_want;
    size_t dead;
    ColdRowRef *found;
    size_t nfound;
    ColdTextHit *hits;
    size_t nhits;
    size_t text_first;
} ColdSearch;

/** @brief Queue a read of @p u's bytes at @p f, or point it at the unit's in-memory image. 0 or -1. */
static int unit_fetch(ColdLoad *load, const ColdUnit *u, ColdFetch f) {
    if (!u->aux || !u->aux->image) {
        f.id = u->seg->id;
        return gv_cold_load_add(load, f, LOAD_OWN, NULL, 0);
    }
    f.buf = u->aux->image + f.off;
    f.done = 1;
    return gv_cold_load_add(load, f, LOAD_RAW, NULL, 0);
}

/** @brief Queue a checksummed block of @p u once; 0 or -1. */
static int unit_block(ColdLoad *load, ColdUnit *u, ColdAddr a) {
    uint64_t key = (uint64_t)a.part << 32 | a.off;
    if (gv_id_map_get(&u->blocks, key) != GV_ID_MAP_NONE) return 0;
    if (a.len < 4 || gv_id_map_put(&u->blocks, key, load->count) != 0) return -1;
    return unit_fetch(load, u, (ColdFetch){.part = a.part, .off = a.off, .len = a.len, .check = CHECK_TRAILER});
}

/** @brief Block queued by unit_block(), without its checksum; NULL when it was not queued. */
static const uint8_t *unit_loaded(const ColdLoad *load, const ColdUnit *u, ColdAddr a, size_t *len) {
    size_t at = gv_id_map_get(&u->blocks, (uint64_t)a.part << 32 | a.off);
    if (at == GV_ID_MAP_NONE || at >= load->count) return NULL;
    *len = load->fetch[at].len - 4;
    return load->fetch[at].buf;
}

/** @brief Number of set bits in [@p from, @p to). */
static uint64_t count_bits(const uint64_t *bits, uint64_t from, uint64_t to) {
    if (from >= to) return 0;
    size_t a = from >> 6, b = (to - 1) >> 6;
    uint64_t lo = ~UINT64_C(0) << (from & 63), hi = ~UINT64_C(0) >> (63 - ((to - 1) & 63)), n = 0;
    if (a == b) return (uint64_t)__builtin_popcountll(bits[a] & lo & hi);
    n = (uint64_t)__builtin_popcountll(bits[a] & lo) + (uint64_t)__builtin_popcountll(bits[b] & hi);
    for (size_t i = a + 1; i < b; i++) n += (uint64_t)__builtin_popcountll(bits[i]);
    return n;
}

static int unit_has(const ColdUnit *u, uint32_t row) {
    return u->bits ? (int)(u->bits[row >> 6] >> (row & 63) & 1) : u->matches != 0;
}

/** @brief Rows of @p u in [from, to) that pass the filter. */
static uint64_t unit_count(const ColdUnit *u, uint64_t from, uint64_t to) {
    if (u->bits) return count_bits(u->bits, from, to);
    return u->matches ? to - from : 0;
}

/** A unit being filtered and the load its blocks are in. */
typedef struct {
    ColdUnit *unit;
    ColdLoad *load;
    size_t words;
} FilterUnit;

static const ColdKey *aux_key(const ColdAux *a, const char *name) {
    size_t lo = 0, hi = a->nkeys;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int c = strcmp(a->keys[mid].name, name);
        if (c == 0) return &a->keys[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

/** @brief gv_filter_leaf_span() of one stored block. */
static int block_span(const GV_FilterLeaf *leaf, const ColdValueBlock *b) {
    GV_FilterSpan s = {b->numeric, b->lo, b->hi, b->first, b->last, COLD_BOUND_BYTES};
    return gv_filter_leaf_span(leaf, &s);
}

/** @brief The stored row set a leaf starts from, or NULL when it needs none. */
static const ColdSet *leaf_base(const GV_FilterLeaf *leaf, const ColdKey *k) {
    GV_FilterLeafKind kind = gv_filter_leaf_kind(leaf);
    if (kind == GV_FILTER_LEAF_MATCH) return NULL;
    return kind == GV_FILTER_LEAF_NOT_EQUAL_NUM ? &k->number : &k->present;
}

/** @brief gv_filter_visit() callback queueing the blocks a leaf needs. */
static int leaf_gather(void *ctx, const GV_FilterLeaf *leaf, uint64_t *rows) {
    FilterUnit *f = (FilterUnit *)ctx;
    const ColdKey *k = aux_key(f->unit->aux, gv_filter_leaf_key(leaf));
    (void)rows;
    if (!k) return 0;
    const ColdSet *base = leaf_base(leaf, k);
    if (base && base->kind == COLD_SET_STORED && unit_block(f->load, f->unit, base->addr) != 0) return -1;
    for (uint32_t i = 0; i < k->nblocks; i++) {
        if (block_span(leaf, &k->blocks[i]) && unit_block(f->load, f->unit, k->blocks[i].addr) != 0) return -1;
    }
    return 0;
}

/** @brief Union a stored row set into @p out; 0 or -1. */
static int set_rows(const FilterUnit *f, const ColdSet *s, uint64_t *out) {
    if (s->kind == COLD_SET_ALL) memset(out, 0xff, f->words * 8);
    if (s->kind != COLD_SET_STORED) return 0;
    size_t len;
    const uint8_t *p = unit_loaded(f->load, f->unit, s->addr, &len);
    if (!p) return -1;
    ColdIn in = {p, p + len, 0};
    return gv_cold_rows_decode(&in, f->unit->rows, out) == 0 && in.p == in.end ? 0 : -1;
}

static int leaf_match(const void *leaf, const char *value) {
    return gv_filter_leaf_match((const GV_FilterLeaf *)leaf, value);
}

/** @brief gv_filter_rows() callback resolving a leaf from the unit's loaded blocks. */
static int leaf_rows(void *ctx, const GV_FilterLeaf *leaf, uint64_t *out) {
    FilterUnit *f = (FilterUnit *)ctx;
    GV_FilterLeafKind kind = gv_filter_leaf_kind(leaf);
    const ColdKey *k = f->unit->aux ? aux_key(f->unit->aux, gv_filter_leaf_key(leaf)) : NULL;
    memset(out, k || kind != GV_FILTER_LEAF_ABSENT ? 0 : 0xff, f->words * 8);
    if (!k) return 0;
    for (uint32_t i = 0; i < k->nblocks; i++) {
        int span = block_span(leaf, &k->blocks[i]);
        if (!span) continue;
        size_t len;
        const uint8_t *p = unit_loaded(f->load, f->unit, k->blocks[i].addr, &len);
        if (!p || gv_cold_values_scan(p, len, f->unit->aux, span == 2 ? NULL : leaf_match, leaf, out) != 0) return -1;
    }
    const ColdSet *base = leaf_base(leaf, k);
    if (!base) return 0;
    uint64_t *have = (uint64_t *)gv_calloc(f->words, 8);
    int rc = have ? set_rows(f, base, have) : -1;
    for (size_t i = 0; rc == 0 && i < f->words; i++)
        out[i] = kind == GV_FILTER_LEAF_ABSENT ? ~have[i] | out[i] : have[i] & ~out[i];
    gv_free(have);
    return rc;
}

/** @brief Queue every attribute block the filter needs; 0 or -1. */
static int filter_gather(ColdSearch *s, ColdLoad *load) {
    for (size_t i = 0; i < s->nunits; i++) {
        FilterUnit f = {.unit = &s->units[i], .load = load};
        if (f.unit->aux && gv_filter_visit(s->filter, leaf_gather, &f) != 0) return -1;
    }
    return 0;
}

/** The comparisons of a filter on one key. */
typedef struct {
    const GV_FilterLeaf *leaf[FILTER_MAX_LEAVES];
    size_t count;
} LeafSet;

/** @brief gv_filter_visit() callback collecting the leaves. */
static int leaf_collect(void *ctx, const GV_FilterLeaf *leaf, uint64_t *rows) {
    LeafSet *l = (LeafSet *)ctx;
    (void)rows;
    if (l->count == FILTER_MAX_LEAVES) return -1;
    l->leaf[l->count++] = leaf;
    return 0;
}

static int leaves_match(const void *arg, const char *value) {
    const LeafSet *l = (const LeafSet *)arg;
    for (size_t i = 0; i < l->count; i++) if (gv_filter_leaf_match(l->leaf[i], value)) return 1;
    return 0;
}

/** Slots one key offers for the matching rows of a unit. */
typedef struct {
    const ColdUnit *unit;
    uint64_t key;
    uint64_t *slots;
    uint64_t found;
    uint64_t blocks;
    uint32_t last;
} SlotPick;

/** @brief Matching rows of @p u before row @p row. */
static uint32_t unit_rank(const ColdUnit *u, uint32_t row) {
    return u->rank[row >> 6] + (uint32_t)__builtin_popcountll(u->bits[row >> 6] & ((UINT64_C(1) << (row & 63)) - 1));
}

/** @brief ColdSlotFn noting the slot of a matching row. */
static void slot_pick(void *arg, uint32_t row, uint32_t slot) {
    SlotPick *p = (SlotPick *)arg;
    if (!unit_has(p->unit, row)) return;
    uint64_t *at = &p->slots[unit_rank(p->unit, row)];
    if (*at != SLOT_NONE) return;
    *at = p->key << 32 | slot;
    p->found++;
    p->blocks += p->last != slot / COLD_SLOT_ROWS;
    p->last = slot / COLD_SLOT_ROWS;
}

/** @brief Find a slot for every matching row of @p u, in the key that needs the fewest blocks or in several; 0 or -1. */
static int unit_slots(const ColdSearch *s, const ColdLoad *load, ColdUnit *u) {
    LeafSet all = {{0}, 0};
    size_t words = ((size_t)u->rows + 63) / 64, n = (size_t)u->matches;
    if (!u->bits || !u->seg || gv_filter_visit(s->filter, leaf_collect, &all) != 0) return 0;
    u->rank = (uint32_t *)gv_alloc((words + 1) * sizeof(*u->rank));
    uint64_t *best = (uint64_t *)gv_alloc(n * 8), *merged = (uint64_t *)gv_alloc(n * 8), *one = (uint64_t *)gv_alloc(n * 8);
    uint64_t *scratch = (uint64_t *)gv_alloc((words + 1) * 8), blocks = UINT64_MAX, merged_blocks = 0, have = 0;
    int rc = u->rank && best && merged && one && scratch ? 0 : -1;
    for (size_t i = 0, before = 0; rc == 0 && i < words; i++) {
        u->rank[i] = (uint32_t)before;
        before += (size_t)__builtin_popcountll(u->bits[i]);
    }
    if (rc == 0) memset(merged, 0xff, n * 8);
    for (size_t i = 0; rc == 0 && i < all.count; i++) {
        const char *name = gv_filter_leaf_key(all.leaf[i]);
        const ColdKey *k = aux_key(u->aux, name);
        LeafSet same = {{0}, 0};
        int seen = 0;
        for (size_t j = 0; j < all.count; j++) {
            if (strcmp(gv_filter_leaf_key(all.leaf[j]), name) != 0) continue;
            same.leaf[same.count++] = all.leaf[j];
            seen |= j < i;
        }
        if (!k || !k->slot_max || seen) continue;
        SlotPick p = {.unit = u, .key = (uint64_t)(k - u->aux->keys), .slots = one, .last = UINT32_MAX};
        memset(one, 0xff, n * 8);
        for (uint32_t b = 0; rc == 0 && b < k->nblocks; b++) {
            size_t len;
            const uint8_t *data = unit_loaded(load, u, k->blocks[b].addr, &len);
            if (data) rc = gv_cold_values_slots(data, len, u->aux, k, &k->blocks[b], leaves_match, &same, scratch, slot_pick, &p);
        }
        if (rc == 0 && p.found == n && p.blocks < blocks) {
            uint64_t *t = best;
            best = one;
            one = t;
            blocks = p.blocks;
        } else {
            uint64_t last = SLOT_NONE;
            for (size_t j = 0; rc == 0 && blocks == UINT64_MAX && j < n; j++) {
                if (merged[j] != SLOT_NONE || one[j] == SLOT_NONE) continue;
                merged[j] = one[j];
                merged_blocks += last != one[j] / COLD_SLOT_ROWS;
                last = one[j] / COLD_SLOT_ROWS;
                have++;
            }
        }
    }
    if (rc == 0 && blocks != UINT64_MAX) {
        u->slots = best;
        u->slot_blocks = blocks;
        best = NULL;
    } else if (rc == 0 && have == n) {
        u->slots = merged;
        u->slot_blocks = merged_blocks;
        merged = NULL;
    }
    gv_free(best);
    gv_free(merged);
    gv_free(one);
    gv_free(scratch);
    return rc;
}

/** @brief Turn the loaded blocks into row bitmaps; 0 or -1. */
static int filter_finish(ColdSearch *s, ColdLoad *load) {
    s->filtered = 1;
    for (size_t i = 0; i < s->nunits; i++) {
        ColdUnit *u = &s->units[i];
        FilterUnit f = {.unit = u, .load = load, .words = u->aux ? ((size_t)u->rows + 63) / 64 : 1};
        uint64_t *bits = (uint64_t *)gv_calloc(f.words + 1, 8);
        if (!bits || gv_filter_rows(s->filter, f.words, leaf_rows, &f, bits) != 0) {
            gv_free(bits);
            return -1;
        }
        if (u->aux) {
            if (u->rows & 63) bits[f.words - 1] &= (UINT64_C(1) << (u->rows & 63)) - 1;
            u->matches = count_bits(bits, 0, u->rows);
        } else {
            u->matches = bits[0] & 1 ? u->rows : 0;
        }
        if (u->matches == 0 || u->matches == u->rows) gv_free(bits);
        else u->bits = bits;
        if (s->vec != VEC_DONE && u->matches <= u->rows / 4 && unit_slots(s, load, u) != 0) return -1;
        gv_id_map_free(&u->blocks);
        s->st->rows_matched += u->matches;
    }
    return 0;
}

/** @brief Distance used to rank centroids for the index's metric. */
static void centroid_distances(const ColdSearch *s, const float *rows, size_t n, float *out) {
    if (s->ci->metric == GV_DISTANCE_DOT_PRODUCT)
        gv_distance_rows(s->unit, rows, n, s->ci->dim, GV_DISTANCE_DOT_PRODUCT, out);
    else
        gv_l2sq_rows(s->unit, rows, n, s->ci->dim, out);
}

/** @brief Distances used to rank the lists of @p g, group number @p group of @p seg. */
static void list_distances(const ColdSearch *s, const ColdSeg *seg, uint32_t group, const ColdGroup *g, float *out) {
    float center = gv_l2sq_raw(s->unit, seg->root.centers + (size_t)group * s->ci->dim, s->ci->dim), norm;
    for (size_t i = 0; i < g->count; i++) {
        out[i] = gv_cold_group_l2(&s->ci->codec, g, i, s->unit, &s->wide, center, &norm);
        if (s->ci->metric == GV_DISTANCE_DOT_PRODUCT) out[i] = 0.5f * (out[i] - s->unit_norm2 - norm);
    }
}

/** @brief Offer the @p n groups or lists at distances @p d to @p heap, tagged as @p tag with their position. */
static void probe_rank(const float *d, size_t n, ColdProbe tag, int groups, ColdProbe *heap, size_t *count, size_t cap) {
    for (size_t i = 0; i < n; i++) {
        tag.dist = d[i];
        if (groups) tag.group = (uint32_t)i;
        else tag.list = (uint32_t)i;
        probe_heap_push(heap, count, cap, tag);
    }
}

/** @brief Offer the groups of segment number @p at to @p heap; 0 or -1. */
static int rank_groups(const ColdSearch *s, size_t at, ColdProbe *heap, size_t *count, size_t cap) {
    const ColdRoot *r = &s->snap->segs[at].seg->root;
    float *d = (float *)gv_alloc(r->ngroups * sizeof(float));
    if (!d) return -1;
    centroid_distances(s, r->centers, r->ngroups, d);
    probe_rank(d, r->ngroups, (ColdProbe){.seg = (uint32_t)at}, 1, heap, count, cap);
    gv_free(d);
    return 0;
}

/** @brief Order @p p by position, so that lists of one unit are read in the order of its rows. */
static int cmp_place(const void *a, const void *b) {
    const ColdProbe *x = (const ColdProbe *)a, *y = (const ColdProbe *)b;
    if (x->seg != y->seg) return x->seg < y->seg ? -1 : 1;
    if (x->group != y->group) return x->group < y->group ? -1 : 1;
    return (x->list > y->list) - (x->list < y->list);
}
static int cmp_probe(const void *a, const void *b) {
    const ColdProbe *x = (const ColdProbe *)a, *y = (const ColdProbe *)b;
    if (x->dist != y->dist) return x->dist < y->dist ? -1 : 1;
    return cmp_place(a, b);
}

/** @brief Closest lists to scan and groups to open in @p seg; an automatic nprobe shrinks with the root of its share of the rows. */
static void probe_plan(const ColdSearch *s, const ColdSeg *seg, size_t *lists, size_t *groups) {
    size_t per_list = (size_t)(seg->root.rows / seg->root.nlist) + 1;
    size_t per_group = seg->root.nlist / seg->root.ngroups + 1;
    size_t want = 2 * s->rerank / per_list + 1, probe = s->nprobe;
    if (s->share_probe) {
        double rows = 0.0;
        for (size_t i = 0; i < s->snap->nsegs; i++) rows += (double)s->snap->segs[i].seg->root.rows;
        double part = SHARE_SLACK * sqrt((double)seg->root.rows / rows), size = (double)seg->root.rows / seg->root.nlist;
        if ((double)seg->root.rows < rows) probe = (size_t)ceil((double)probe * part * fmax(1.0, 0.75 * COLD_LIST_ROWS / size));
    }
    *lists = want > probe ? want : probe;
    if (*lists > seg->root.nlist) *lists = seg->root.nlist;
    *groups = COLD_GROUP_SPREAD * *lists / per_group + 1;
    size_t least = seg->version > 2 ? COLD_MIN_GROUPS : COLD_OLD_GROUPS;
    if (*groups < least) *groups = least;
    if (*groups > seg->root.ngroups) *groups = seg->root.ngroups;
}

/** @brief Queue the closest groups of every segment, and with a filter further ones within a byte budget. 0 or -1. */
static int route_gather(ColdSearch *s, ColdLoad *load) {
    const ColdSnap *snap = s->snap;
    size_t total = 0, n = 0, bytes = 0;
    for (size_t i = 0; i < snap->nsegs; i++) total += snap->segs[i].seg->root.ngroups;
    ColdProbe *open = (ColdProbe *)gv_alloc((total + 1) * sizeof(*open));
    size_t *need = (size_t *)gv_alloc((snap->nsegs + 1) * sizeof(*need));
    int rc = open && need ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < snap->nsegs; i++) {
        ColdSeg *seg = snap->segs[i].seg;
        size_t lists, m = 0;
        probe_plan(s, seg, &lists, &need[i]);
        rc = rank_groups(s, i, open + n, &m, s->filter ? seg->root.ngroups : need[i]);
        n += m;
    }
    if (rc == 0 && n) qsort(open, n, sizeof(*open), cmp_probe);
    for (size_t i = 0; rc == 0 && i < n; i++) {
        ColdSeg *seg = snap->segs[open[i].seg].seg;
        if (need[open[i].seg]) need[open[i].seg]--;
        else if (!s->all_groups && bytes >= FILTER_GROUP_BYTES) continue;
        bytes += seg->root.groups[open[i].group].len;
        rc = gv_cold_load_group(load, seg, open[i].group);
    }
    gv_free(open);
    gv_free(need);
    return rc;
}

/** @brief Loaded group a probe points into. */
static const ColdGroup *probe_group(const ColdSearch *s, const ColdProbe *p) {
    return atomic_load(&s->snap->segs[p->seg].seg->groups[p->group]);
}

/** @brief Pick the closest lists among the loaded groups, as many as the segments' shares add up to; 0 or -1. */
static int plan_lists(ColdSearch *s) {
    const ColdSnap *snap = s->snap;
    size_t total = 0, lists, groups;
    for (size_t i = 0; i < snap->nsegs; i++) {
        probe_plan(s, snap->segs[i].seg, &lists, &groups);
        total += lists;
    }
    s->probes = (ColdProbe *)gv_alloc((total + 1) * sizeof(ColdProbe));
    s->nprobes = 0;
    s->exhausted = 1;
    int rc = s->probes ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < snap->nsegs; i++) {
        const ColdSeg *seg = snap->segs[i].seg;
        size_t m = 0;
        probe_plan(s, seg, &lists, &groups);
        ColdProbe *open = (ColdProbe *)gv_alloc((groups + 1) * sizeof(*open));
        float *d = (float *)gv_alloc(seg->root.nlist * sizeof(float));
        rc = open && d ? rank_groups(s, i, open, &m, groups) : -1;
        for (size_t j = 0; rc == 0 && j < m; j++) {
            const ColdGroup *g = probe_group(s, &open[j]);
            if (g->count > seg->root.nlist) rc = -1;
            if (rc != 0) break;
            list_distances(s, seg, open[j].group, g, d);
            probe_rank(d, g->count, open[j], 0, s->probes, &s->nprobes, total);
        }
        gv_free(d);
        gv_free(open);
        if (lists < seg->root.nlist || groups < seg->root.ngroups) s->exhausted = 0;
    }
    return rc;
}

/** @brief Where gv_cold_score() should put the rows of list @p l, their residuals (deviation @p sd) being unrelated to the query. */
static void probe_spread(const ColdSearch *s, ColdProbe *p, const ColdList *l, float sd) {
    double dim = (double)s->ci->dim, var;
    if (s->ci->metric == GV_DISTANCE_DOT_PRODUCT) {
        var = 4.0 * s->unit_norm2 * l->spread / dim;
        p->mean = s->unit_norm2 + 2.0f * p->dist;
    } else {
        var = 4.0 * p->dist * l->spread / dim + (double)sd * sd;
        p->mean = p->dist + l->spread;
    }
    p->sd = (float)sqrt(FILTER_SPREAD * var);
}

/** @brief Expected number of @p p's matching rows closer than @p limit. */
static double probe_below(const ColdProbe *p, double limit) {
    double z = p->sd > 0.0f ? (limit - p->mean) / p->sd : limit < p->mean ? -9.0 : 9.0;
    if (z < -6.0) return 0.0;
    return p->matches * (z > 6.0 ? 1.0 : 0.5 * erfc(-z * 0.70710678118654752));
}

/**
 * @brief Set every list's expected share of the best @p depth rows, given the estimates of @p found rows already seen.
 * @return The sum over the lists.
 */
static double probe_shares(ColdProbe *p, size_t n, const ColdCand *seen, size_t found, double depth) {
    double lo = INFINITY, hi = -INFINITY, rows = (double)found, sum = 0.0;
    for (size_t i = 0; i < found; i++) {
        lo = fmin(lo, seen[i].dist);
        hi = fmax(hi, seen[i].dist);
    }
    for (size_t i = 0; i < n; i++) {
        rows += p[i].matches;
        lo = fmin(lo, p[i].mean - 6.0 * p[i].sd);
        hi = fmax(hi, p[i].mean + 6.0 * p[i].sd);
    }
    for (int step = 0; step < 24 && rows > depth; step++) {
        double mid = 0.5 * (lo + hi), have = 0.0;
        for (size_t i = 0; i < found; i++) have += seen[i].dist <= mid;
        for (size_t i = 0; i < n && have < depth; i++) have += probe_below(&p[i], mid);
        if (have < depth) lo = mid;
        else hi = mid;
    }
    for (size_t i = 0; i < n; i++) sum += p[i].hits = rows > depth ? (float)probe_below(&p[i], hi) : (float)p[i].matches;
    return sum;
}

static int cmp_hits(const void *a, const void *b) {
    const ColdProbe *x = (const ColdProbe *)a, *y = (const ColdProbe *)b;
    if (x->hits != y->hits) return x->hits > y->hits ? -1 : 1;
    return cmp_probe(a, b);
}

/** @brief 1 when the list was read ahead of the filter. */
static int near_list(const ColdSearch *s, uint32_t seg, uint32_t group, uint32_t list) {
    for (size_t i = 0; i < s->nnear; i++) {
        if (s->nearby[i].list == list && s->nearby[i].group == group && s->nearby[i].seg == seg) return 1;
    }
    return 0;
}

/** @brief 1 when group @p g of @p u, as loaded, has the lists and rows that the directory gives it. */
static int group_agrees(const ColdUnit *u, const ColdGroup *grp, uint32_t g) {
    const ColdAux *a = u->aux;
    if (!a) return 1;
    uint32_t first = a->group_first[g], n = a->group_first[g + 1] - first;
    if (grp->count != n) return 0;
    for (uint32_t l = 0; l < n; l++) if (grp->lists[l].rows != a->list_first[first + l + 1] - a->list_first[first + l]) return 0;
    return 1;
}

/** @brief Rank the lists of every segment that hold matching rows, into @p out; 0 or -1. */
static int rank_matching(ColdSearch *s, ColdProbe *out, size_t *count) {
    for (size_t i = 0; i < s->snap->nsegs; i++) {
        const ColdUnit *u = &s->units[i];
        const ColdSeg *seg = u->seg;
        if (!u->matches) continue;
        float *d = (float *)gv_alloc((seg->root.ngroups + (size_t)seg->root.nlist) * sizeof(float));
        if (!d) return -1;
        float *ld = d + seg->root.ngroups;
        centroid_distances(s, seg->root.centers, seg->root.ngroups, d);
        int rc = 0;
        size_t lists = 0;
        for (uint32_t g = 0; rc == 0 && g < seg->root.ngroups; g++) {
            const ColdGroup *grp = atomic_load(&seg->groups[g]);
            uint32_t first = u->aux ? u->aux->group_first[g] : 0;
            uint32_t n = u->aux ? u->aux->group_first[g + 1] - first : grp ? grp->count : 0;
            if (!u->aux && !grp) s->exhausted = 0;
            lists += n;
            if (lists > seg->root.nlist || (grp && !group_agrees(u, grp, g))) rc = -1;
            else if (grp) list_distances(s, seg, g, grp, ld);
            for (uint32_t l = 0; rc == 0 && l < n; l++) {
                uint32_t m = u->aux ? (uint32_t)unit_count(u, u->aux->list_first[first + l], u->aux->list_first[first + l + 1])
                                    : grp->lists[l].rows;
                if (!m || near_list(s, (uint32_t)i, g, l)) continue;
                ColdProbe p = {.dist = grp ? ld[l] : d[g], .seg = (uint32_t)i, .group = g, .list = l, .matches = m};
                if (u->aux) probe_spread(s, &p, &u->aux->lists[first + l], u->aux->spread_sd);
                else probe_spread(s, &p, &(ColdList){.rows = m}, 0.0f);
                out[(*count)++] = p;
            }
        }
        gv_free(d);
        if (rc != 0) return -1;
    }
    return 0;
}

/** @brief 1 when reading the rows themselves should take no longer than scanning @p lists out of @p of lists and @p slot_bytes of slots. */
static int rows_are_cheaper(const ColdSearch *s, size_t lists, size_t of, size_t slot_bytes, size_t rows) {
    if (rows > FILTER_MAX_EXACT) return 0;
    double bytes = (double)lists * (double)gv_cold_codes_size(COLD_LIST_ROWS, s->ci->codec.bits);
    double apart = 1.0 - (double)lists / (double)of, gets = (double)lists * apart + bytes / (double)COLD_GET_BYTES;
    double codes = gv_cold_batch_cost(gets + 1.0, bytes + (double)slot_bytes) + gv_cold_batch_cost((double)(rows < s->rerank ? rows : s->rerank), 0.0);
    double ids = slot_bytes ? 1.0 + (double)slot_bytes / (double)COLD_GET_BYTES : (double)rows;
    return gv_cold_batch_cost((double)rows + ids, (double)rows * (double)s->ci->dim * sizeof(float)) <= codes;
}

/** @brief Position of list @p p in its segment's directory. */
static uint32_t probe_index(const ColdUnit *u, const ColdProbe *p) {
    return u->aux->group_first[p->group] + p->list;
}

/** @brief First row of list @p p. */
static uint32_t probe_row(const ColdUnit *u, const ColdProbe *p) {
    return u->aux->list_first[probe_index(u, p)];
}

/** @brief List every matching row of @p n lists in s->rows. */
static void add_rows(ColdSearch *s, const ColdProbe *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const ColdUnit *u = &s->units[p[i].seg];
        if (!p[i].matches) continue;
        uint32_t l = probe_index(u, &p[i]);
        for (uint32_t r = u->aux->list_first[l]; r < u->aux->list_first[l + 1]; r++) {
            if (unit_has(u, r)) s->rows[s->nrows++] = (ColdRowRef){l, p[i].seg, r};
        }
    }
}

/** @brief The directory's entry of list @p p. */
static const ColdList *probe_list(const ColdUnit *u, const ColdProbe *p) {
    return &u->aux->lists[probe_index(u, p)];
}

/** @brief Bytes of the codes of list @p p. */
static size_t probe_code_bytes(const ColdSearch *s, const ColdProbe *p) {
    const ColdUnit *u = &s->units[p->seg];
    return u->aux ? probe_list(u, p)->codes.len : gv_cold_codes_size(COLD_LIST_ROWS, s->ci->codec.bits);
}

/** @brief Bytes to read for the matching rows of @p p from their slots, more than any list when they have none. */
static size_t probe_slot_bytes(const ColdSearch *s, const ColdProbe *p) {
    size_t blocks = (p->matches + COLD_SLOT_ROWS - 2) / COLD_SLOT_ROWS + 1;
    return s->units[p->seg].slots ? blocks * gv_cold_codes_size(COLD_SLOT_ROWS, s->ci->codec.bits) : SIZE_MAX / 4;
}


/** @brief Choose which matching lists to search besides the near ones, and whether to read codes, slots or rows. 0 or -1. */
static int plan_matching(ColdSearch *s) {
    size_t total = 0, n = 0, rows = 0, m = 0, bytes = 0, all = 0;
    size_t lists = 0, codes = gv_cold_codes_size(COLD_SLOT_ROWS, s->ci->codec.bits), fine = cold_fine_block(s->ci->codec.bits);
    size_t more = s->snap->nsegs * FILTER_SEG_BYTES, stored = 0, found = 0;
    int direct = 1, slots = 1, dense = 1;
    for (size_t i = 0; i < s->snap->nsegs; i++) {
        const ColdUnit *u = &s->units[i];
        total += u->seg->root.nlist;
        stored += u->rows;
        found += (size_t)u->matches;
        slots &= !u->matches || u->slots != NULL;
        dense &= !u->matches || u->slots != NULL || (u->seg->version > 2 && u->matches > u->rows / 4);
        all += u->slots ? (size_t)u->slot_blocks : 0;
    }
    size_t budget = found > stored / FILTER_BROAD_SHARE ? FILTER_BROAD_BYTES : FILTER_FAR_BYTES;
    s->probes = (ColdProbe *)gv_alloc((total + 1) * sizeof(ColdProbe));
    s->exhausted = 1;
    if (!s->probes || rank_matching(s, s->probes, &n) != 0) return -1;
    double left = probe_shares(s->probes, n, s->cand, s->ncand, (double)s->top), miss = FILTER_MISS * (double)s->top;
    if (n) qsort(s->probes, n, sizeof(*s->probes), cmp_hits);
    for (size_t i = 0; i < n; i++) lists += probe_code_bytes(s, &s->probes[i]);
    s->fine = slots && all * (codes + fine) <= FILTER_SLOT_BYTES;
    slots = s->fine || (slots && all * codes <= FILTER_ROW_BYTES + more && all * codes < lists / 2);
    for (size_t i = 0; i < s->nnear; i++) {
        rows += s->nearby[i].matches;
        direct &= !s->nearby[i].matches || s->units[s->nearby[i].seg].aux != NULL;
    }
    int farthest = left > miss || rows < s->want_rows;
    for (; m < n && farthest; m++) {
        const ColdProbe *p = &s->probes[m];
        size_t list = probe_code_bytes(s, p), part = 2 * probe_slot_bytes(s, p);
        int enough = rows >= s->want_rows && (dense ? bytes >= budget + more : left <= miss);
        if (!slots && (enough || bytes >= s->code_bytes)) break;
        left -= p->hits;
        rows += p->matches;
        direct &= s->units[p->seg].aux != NULL;
        bytes += part < list ? part / 2 : list;
    }
    if (m < n) s->exhausted = 0;
    s->nprobes = m;
    if (m == 0) return 0;
    if (direct && rows_are_cheaper(s, slots ? 0 : m, total, slots ? all * codes : 0, rows)) {
        s->rows = (ColdRowRef *)gv_alloc((rows + 1) * sizeof(ColdRowRef));
        if (!s->rows) return -1;
        s->ncand = s->nrows = 0;
        s->fine = 0;
        add_rows(s, s->nearby, s->nnear);
        add_rows(s, s->probes, m);
        return 0;
    }
    s->rerank = s->fine ? s->slot_rerank : slots || found > stored / FILTER_DEEP_SHARE ? s->sign_rerank : s->far_rerank;
    if (s->fine) {
        s->ncand = 0;
        for (size_t i = 0; i < s->nnear; i++) if (s->nearby[i].matches) s->probes[m++] = s->nearby[i];
    }
    s->nprobes = 0;
    for (size_t i = 0; i < m; i++) {
        ColdProbe p = s->probes[i];
        if (slots || 2 * probe_slot_bytes(s, &p) < probe_code_bytes(s, &p)) continue;
        s->probes[i] = s->probes[s->nprobes];
        s->probes[s->nprobes++] = p;
    }
    s->slotted = s->probes + s->nprobes;
    s->nslotted = m - s->nprobes;
    qsort(s->slotted, s->nslotted, sizeof(*s->slotted), cmp_place);
    return 0;
}

/** @brief Count the matches of the near lists now that the filter is known; 0, or -1 when a group and the directory differ. */
static int near_matches(ColdSearch *s) {
    for (size_t i = 0; i < s->nprobes; i++) {
        ColdProbe *p = &s->probes[i];
        const ColdUnit *u = &s->units[p->seg];
        if (!group_agrees(u, probe_group(s, p), p->group)) return -1;
        uint32_t rows = probe_group(s, p)->lists[p->list].rows;
        uint32_t first = u->bits ? probe_row(u, p) : 0;
        p->matches = (uint32_t)unit_count(u, first, (uint64_t)first + rows);
    }
    return 0;
}

/** @brief gv_cold_fetch_all() for blocks expected to be on disk or found damaged; a round trip it takes raises the limit. */
static int fetch_late(ColdSearch *s, ColdFetch *f, size_t n) {
    uint32_t trips = s->st->round_trips, limit = s->st->round_trip_limit;
    int rc = gv_cold_fetch_all(s->ci, f, n, s->st);
    s->st->round_trip_limit = limit + s->st->round_trips - trips;
    return rc;
}

/** @brief Queue the row block holding the id and vector checksum of row @p row; 0 or -1. */
static int info_fetch(ColdLoad *load, const ColdUnit *u, uint32_t row) {
    uint32_t block = row / COLD_INFO_ROWS;
    ColdAddr a = u->aux->info[block / COLD_INFO_CHUNK];
    return unit_fetch(load, u, (ColdFetch){.part = a.part, .off = a.off + block % COLD_INFO_CHUNK * COLD_INFO_BYTES,
                                           .len = COLD_INFO_BYTES, .check = CHECK_TRAILER, .in_run = 1, .run_off = a.off});
}

/** @brief Codes block, or refining block when @p fine, holding slot @p at, a member of ColdUnit::slots. */
static ColdAddr slot_block(const ColdSearch *s, const ColdUnit *u, uint64_t at, int fine) {
    size_t bits = s->ci->codec.bits, codes = gv_cold_codes_size(COLD_SLOT_ROWS, bits), size = cold_fine_block(bits);
    uint32_t block = (uint32_t)at / COLD_SLOT_ROWS;
    ColdAddr a = u->aux->keys[at >> 32].slots[block / COLD_SLOT_CHUNK];
    size_t off = block % COLD_SLOT_CHUNK * (fine ? size : codes) + (fine ? a.len / (codes + size) * codes : 0);
    return (ColdAddr){a.part, a.off + (uint32_t)off, (uint32_t)(fine ? size : codes)};
}

/** @brief Queue the blocks of matching row number @p rank of @p u unless they were the last ones queued; 0 or -1. */
static int slot_fetch(const ColdSearch *s, ColdLoad *load, ColdUnit *u, uint32_t rank, uint64_t *last) {
    uint64_t block = u->slots[rank] / COLD_SLOT_ROWS;
    if (block == *last) return 0;
    *last = block;
    if (s->fine && unit_block(load, u, slot_block(s, u, u->slots[rank], 1)) != 0) return -1;
    return unit_block(load, u, slot_block(s, u, u->slots[rank], 0));
}

/** @brief Columns of row @p r of @p b alone. */
static ColdCodes codes_row(const ColdCodes *b, size_t r, size_t bits) {
    return (ColdCodes){1, b->ids + r * 8, b->add + r * 4, b->scale + r * 4, b->vec_crc + r * 4, b->codes + r * (bits / 8)};
}

/** @brief The loaded slot of matching row number @p rank of @p u; 0, or -1 when it is not loaded. */
static int slot_loaded(const ColdSearch *s, const ColdLoad *load, const ColdUnit *u, uint32_t rank, ColdCodes *out) {
    size_t len;
    const uint8_t *p = unit_loaded(load, u, slot_block(s, u, u->slots[rank], 0), &len);
    if (!p || len != gv_cold_codes_size(COLD_SLOT_ROWS, s->ci->codec.bits) - 4) return -1;
    gv_cold_codes_map(out, p, COLD_SLOT_ROWS);
    *out = codes_row(out, (uint32_t)u->slots[rank] % COLD_SLOT_ROWS, s->ci->codec.bits);
    return 0;
}

/** @brief Estimated distance of matching row number @p rank of @p u, @p one being its loaded slot; NAN when not loaded. */
static float slot_score(const ColdSearch *s, const ColdLoad *load, const ColdUnit *u, uint32_t rank, const ColdCodes *one, float c2) {
    const ColdCodec *c = &s->ci->codec;
    float d;
    size_t len;
    if (!s->fine) {
        gv_cold_score(c, one, s->lut, s->lut_sum, c2, &d);
        return d;
    }
    const uint8_t *p = unit_loaded(load, u, slot_block(s, u, u->slots[rank], 1), &len);
    if (!p || len != cold_fine_block(c->bits) - 4) return NAN;
    p += (uint32_t)u->slots[rank] % COLD_SLOT_ROWS * cold_fine_bytes(c->bits);
    return gv_cold_score_fine(c, one->codes, p, s->lut, s->lut_sum, c2);
}

/** @brief Queue the slots of every matching row in the slotted lists; 0 or -1. */
static int slots_gather(ColdSearch *s, ColdLoad *load) {
    uint64_t last = SLOT_NONE;
    for (size_t i = 0; i < s->nslotted; i++) {
        const ColdProbe *p = &s->slotted[i];
        ColdUnit *u = &s->units[p->seg];
        uint32_t rank = unit_rank(u, probe_row(u, p));
        if (i && p[-1].seg != p->seg) last = SLOT_NONE;
        for (uint32_t j = 0; j < p->matches; j++) if (slot_fetch(s, load, u, rank + j, &last) != 0) return -1;
    }
    return 0;
}

/** @brief Score the slotted lists' matching rows into the candidate heap; 0 or -1. */
static int slots_finish(ColdSearch *s, const ColdLoad *load) {
    size_t dim = s->ci->dim;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < s->nslotted; i++) {
        const ColdProbe *p = &s->slotted[i];
        const ColdUnit *u = &s->units[p->seg];
        const ColdSegRef *ref = &s->snap->segs[p->seg];
        uint32_t list = probe_index(u, p), first = u->aux->list_first[list], rank = unit_rank(u, first);
        const ColdList *l = &u->aux->lists[list];
        float c2 = gv_l2sq_raw(s->unit, u->seg->root.centers + (size_t)p->group * dim, dim);
        for (uint32_t r = first; r < u->aux->list_first[list + 1]; r++) {
            if (!unit_has(u, r)) continue;
            ColdCodes slot;
            float d = NAN;
            if (slot_loaded(s, load, u, rank, &slot) == 0) d = slot_score(s, load, u, rank, &slot, c2);
            rank++;
            if (isnan(d)) {
                rc = -1;
                break;
            }
            if (s->ncand == s->rerank && d >= s->cand[0].dist) continue;
            uint64_t id = gv_get_u64(slot.ids);
            if (!gv_cold_row_live(ref, s->pending, id)) continue;
            cand_heap_push(s->cand, &s->ncand, s->rerank,
                           (ColdCand){.dist = d, .seg = p->seg, .id = id, .part = l->vec_part, .run_off = l->vec_off,
                                      .off = l->vec_off + (r - first) * (uint32_t)(dim * 4), .crc = gv_get_u32(slot.vec_crc)});
        }
        s->st->rows_scanned += p->matches;
        s->st->lists++;
    }
    for (size_t i = 0; i < s->nslotted; i++) gv_id_map_free(&s->units[s->slotted[i].seg].blocks);
    return rc;
}

/** @brief Queue the chosen rows' vectors and the blocks naming them; 0 or -1. */
static int rows_gather(ColdSearch *s, ColdLoad *load) {
    size_t dim = s->ci->dim;
    uint64_t last = SLOT_NONE;
    s->vecs = (float *)gv_alloc((s->nrows + 1) * dim * sizeof(float));
    s->row_at = (size_t *)gv_alloc((s->nrows + 1) * sizeof(*s->row_at));
    if (!s->vecs || !s->row_at) return -1;
    for (size_t i = 0; i < s->nrows; i++) {
        ColdUnit *u = &s->units[s->rows[i].unit];
        uint32_t l = (uint32_t)s->rows[i].dist;
        const ColdList *list = &u->aux->lists[l];
        ColdFetch f = {.id = u->seg->id, .part = list->vec_part, .len = (uint32_t)(dim * sizeof(float)), .in_run = 1,
                       .off = list->vec_off + (s->rows[i].row - u->aux->list_first[l]) * (uint32_t)(dim * sizeof(float)),
                       .run_off = list->vec_off, .buf = (uint8_t *)(s->vecs + i * dim)};
        if (i && s->rows[i - 1].unit != s->rows[i].unit) last = SLOT_NONE;
        s->row_at[i] = load->count;
        if (gv_cold_load_add(load, f, LOAD_RAW, NULL, 0) != 0) return -1;
        if (u->slots ? slot_fetch(s, load, u, unit_rank(u, s->rows[i].row), &last) : info_fetch(load, u, s->rows[i].row)) return -1;
    }
    return 0;
}

/** @brief The id and vector checksum of chosen row @p i, from its slot or row block; 0, or -1 when not loaded. */
static int row_info(const ColdSearch *s, const ColdLoad *load, size_t i, uint64_t *id, uint32_t *crc) {
    const ColdUnit *u = &s->units[s->rows[i].unit];
    ColdCodes slot;
    if (!u->slots) {
        const uint8_t *info = load->fetch[s->row_at[i] + 1].buf + s->rows[i].row % COLD_INFO_ROWS * 12;
        slot.ids = info;
        slot.vec_crc = info + 8;
    } else if (slot_loaded(s, load, u, unit_rank(u, s->rows[i].row), &slot) != 0) {
        return -1;
    }
    *id = gv_get_u64(slot.ids);
    *crc = gv_get_u32(slot.vec_crc);
    return 0;
}

/** @brief Score the fetched rows exactly, rereading any that fail their checksum; 0 or GV_COLD_*. */
static int rows_finish(ColdSearch *s, ColdLoad *load) {
    ColdFetch *again = NULL;
    size_t n = 0;
    uint64_t id;
    uint32_t crc;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < s->nrows; i++) {
        ColdFetch *f = &load->fetch[s->row_at[i]];
        if (row_info(s, load, i, &id, &f->crc) != 0) rc = GV_COLD_ERROR;
        if (rc != 0 || gv_cold_crc(f->buf, f->len) == f->crc) continue;
        if (!again && !(again = (ColdFetch *)gv_alloc(s->nrows * sizeof(*again)))) rc = GV_COLD_ERROR;
        if (rc == 0) {
            again[n] = *f;
            again[n].done = 0;
            again[n++].check = CHECK_GIVEN;
        }
    }
    if (rc == 0 && n) rc = fetch_late(s, again, n);
    for (size_t i = 0; rc == 0 && i < s->nrows; i++) {
        uint32_t seg = s->rows[i].unit;
        if (row_info(s, load, i, &id, &crc) != 0) rc = GV_COLD_ERROR;
        if (rc != 0 || !gv_cold_row_live(&s->snap->segs[seg], s->pending, id)) continue;
        float d = gv_distance_raw(s->query, s->vecs + i * s->ci->dim, s->ci->dim, s->ci->metric);
        best_heap_push(s->best, &s->nbest, s->depth, (ColdBest){d, id});
        s->st->reranked++;
    }
    for (size_t i = 0; i < s->nrows; i++) gv_id_map_free(&s->units[s->rows[i].unit].blocks);
    gv_free(again);
    return rc;
}

/** @brief Order the probed lists with uncached ones first, and queue those plus groups not loaded yet. 0 or -1. */
static int scan_gather(ColdSearch *s, ColdLoad *load) {
    GV_ColdIndex *ci = s->ci;
    size_t n = s->nprobes, cached = n;
    s->lists = (ColdFetch *)gv_calloc(n + 1, sizeof(*s->lists));
    s->list_probe = (const ColdProbe **)gv_calloc(n + 1, sizeof(*s->list_probe));
    s->missing = 0;
    if (!s->lists || !s->list_probe) return -1;
    for (size_t i = 0; i < n; i++) {
        const ColdProbe *p = &s->probes[i];
        const ColdUnit *u = &s->units[p->seg];
        const ColdGroup *g = probe_group(s, p);
        const ColdList *l = g ? &g->lists[p->list] : probe_list(u, p);
        ColdFetch f = block_fetch(u->seg->id, l->codes, NULL);
        ColdCacheKey key = fetch_key(&f, f.off);
        ColdCacheHit h;
        size_t at = ci->cache && gv_cold_cache_find(ci->cache, &key, &h) ? --cached : s->missing++;
        s->lists[at] = f;
        s->list_probe[at] = p;
    }
    for (size_t i = 0; i < s->missing; i++) if (gv_cold_load_add(load, s->lists[i], LOAD_OWN, NULL, 0) != 0) return -1;
    for (size_t i = 0; i < n; i++) {
        size_t before = load->count;
        const ColdProbe *p = &s->probes[i];
        for (size_t j = 0; j < i && before != SIZE_MAX; j++) {
            if (s->probes[j].seg == p->seg && s->probes[j].group == p->group) before = SIZE_MAX;
        }
        if (before != SIZE_MAX && gv_cold_load_group(load, s->units[p->seg].seg, p->group) != 0) return -1;
    }
    return 0;
}

/** @brief Keep the best rows of one list in the candidate heap, @p est being scratch for its rows; 0 or -1. */
static int scan_list(ColdSearch *s, float *est, const ColdProbe *p, const ColdFetch *f) {
    GV_ColdIndex *ci = s->ci;
    const ColdSegRef *ref = &s->snap->segs[p->seg];
    const ColdUnit *u = &s->units[p->seg];
    const ColdGroup *g = probe_group(s, p);
    if (s->filtered && !p->matches) return 0;
    if (!g || p->list >= g->count || gv_cold_codes_size(g->lists[p->list].rows, ci->codec.bits) != f->len) return -1;
    const ColdList *l = &g->lists[p->list];
    float norm, center = gv_l2sq_raw(s->unit, u->seg->root.centers + (size_t)p->group * ci->dim, ci->dim);
    float c2 = gv_cold_group_l2(&ci->codec, g, p->list, s->unit, &s->wide, center, &norm);
    uint32_t base = u->bits ? probe_row(u, p) : 0;
    int sparse = u->bits && p->matches * 4 < l->rows;
    ColdCodes b;
    gv_cold_codes_map(&b, f->buf, l->rows);
    if (!sparse) gv_cold_score(&ci->codec, &b, s->lut, s->lut_sum, c2, est);
    for (size_t r = 0; r < b.rows; r++) {
        if (u->bits && !unit_has(u, base + (uint32_t)r)) continue;
        if (sparse) {
            ColdCodes one = codes_row(&b, r, ci->codec.bits);
            gv_cold_score(&ci->codec, &one, s->lut, s->lut_sum, c2, est + r);
        }
        if (s->ncand == s->rerank && est[r] >= s->cand[0].dist) continue;
        uint64_t id = gv_get_u64(b.ids + r * 8);
        if (!gv_cold_row_live(ref, s->pending, id)) continue;
        ColdCand c = {.dist = est[r], .seg = p->seg, .id = id, .part = l->vec_part,
                      .off = l->vec_off + (uint32_t)(r * ci->dim * 4), .run_off = l->vec_off,
                      .crc = gv_get_u32(b.vec_crc + r * 4)};
        cand_heap_push(s->cand, &s->ncand, s->rerank, c);
    }
    s->st->rows_scanned += sparse ? p->matches : b.rows;
    s->st->lists++;
    return 0;
}

/** @brief Scan the fetched lists, then stream the cached ones through a small buffer. 0 or GV_COLD_*. */
static int scan_finish(ColdSearch *s, ColdLoad *load) {
    GV_ColdIndex *ci = s->ci;
    size_t n = s->nprobes, room = COLD_SCAN_BYTES, bits = ci->codec.bits;
    for (size_t i = s->missing; i < n; i++) if (s->lists[i].len > room) room = s->lists[i].len;
    size_t max_rows = 0;
    for (size_t i = 0; i < n; i++) if (s->lists[i].len / (bits / 8) + 1 > max_rows) max_rows = s->lists[i].len / (bits / 8) + 1;
    uint8_t *buf = s->missing < n ? (uint8_t *)gv_alloc(room) : NULL;
    float *est = (float *)gv_alloc((max_rows + 1) * sizeof(float));
    int rc = est && (buf || s->missing == n) ? 0 : GV_COLD_ERROR;
    for (size_t i = 0; rc == 0 && i < s->missing; i++) rc = scan_list(s, est, s->list_probe[i], &load->fetch[s->first + i]);
    for (size_t i = s->missing, m; rc == 0 && i < n; i += m) {
        size_t bytes = 0;
        if (s->filtered && !s->list_probe[i]->matches) {
            m = 1;
            continue;
        }
        for (m = 0; i + m < n && (m == 0 || bytes + s->lists[i + m].len <= room); m++) {
            s->lists[i + m].buf = buf + bytes;
            bytes += s->lists[i + m].len;
        }
        rc = fetch_late(s, s->lists + i, m);
        for (size_t j = i; rc == 0 && j < i + m; j++) rc = scan_list(s, est, s->list_probe[j], &s->lists[j]);
    }
    gv_free(est);
    gv_free(buf);
    return rc;
}

/** @brief Queue the candidates' full vectors; 0 or -1. */
static int rerank_gather(ColdSearch *s, ColdLoad *load) {
    size_t row = s->ci->dim * sizeof(float);
    s->vecs = (float *)gv_alloc((s->ncand + 1) * row);
    if (!s->vecs) return -1;
    for (size_t i = 0; i < s->ncand; i++) {
        const ColdCand *c = &s->cand[i];
        ColdFetch f = {.id = s->units[c->seg].seg->id, .part = c->part, .off = c->off, .len = (uint32_t)row,
                       .buf = (uint8_t *)(s->vecs + i * s->ci->dim), .check = CHECK_GIVEN, .crc = c->crc, .in_run = 1,
                       .run_off = c->run_off};
        if (gv_cold_load_add(load, f, LOAD_RAW, NULL, 0) != 0) return -1;
    }
    return 0;
}

static void rerank_finish(ColdSearch *s) {
    for (size_t i = 0; i < s->ncand; i++) {
        float d = gv_distance_raw(s->query, s->vecs + i * s->ci->dim, s->ci->dim, s->ci->metric);
        best_heap_push(s->best, &s->nbest, s->depth, (ColdBest){d, s->cand[i].id});
    }
    s->st->reranked += (uint32_t)s->ncand;
}

/** @brief Score every live pending row that passes the filter exactly. */
static void score_pending(ColdSearch *s) {
    size_t dim = s->ci->dim;
    for (size_t i = 0; i < s->pending->count; i++) {
        const ColdPending *p = &s->pending->items[i];
        const ColdBlob *b = s->snap->logs[p->log];
        if (p->row >= b->rows || (s->filtered && !unit_has(&s->units[s->snap->nsegs + p->log], p->row))) continue;
        const float *v = blob_vectors(b, atomic_load(&b->data)) + (size_t)p->row * dim;
        best_heap_push(s->best, &s->nbest, s->depth, (ColdBest){gv_distance_raw(s->query, v, dim, s->ci->metric), p->id});
        s->st->rows_exact++;
    }
}

/** @brief Drop what one attempt at the vector search allocated. */
static void vec_reset(ColdSearch *s) {
    gv_free(s->probes);
    gv_free(s->lists);
    gv_free(s->list_probe);
    gv_free(s->rows);
    gv_free(s->row_at);
    gv_free(s->vecs);
    s->row_at = NULL;
    s->slotted = NULL;
    s->probes = NULL;
    s->lists = NULL;
    s->list_probe = NULL;
    s->rows = NULL;
    s->vecs = NULL;
    s->nprobes = s->nslotted = s->nrows = 0;
}

/** @brief Queue the vector search's next reads; 0 or -1. */
static int vec_gather(ColdSearch *s, ColdLoad *load) {
    s->first = load->count;
    if (s->vec == VEC_ROUTE) return route_gather(s, load);
    if (s->vec == VEC_NEAR) return plan_lists(s) == 0 ? scan_gather(s, load) : -1;
    if (s->vec == VEC_PLAN) {
        if ((s->filter ? plan_matching(s) : plan_lists(s)) != 0) return -1;
        s->vec = s->rows ? VEC_ROWS : VEC_SCAN;
        if (s->rows) return rows_gather(s, load);
        if (s->nprobes || s->nslotted || s->ncand < s->depth) return scan_gather(s, load) == 0 ? slots_gather(s, load) : -1;
        s->vec = VEC_RERANK;
    }
    return rerank_gather(s, load);
}

/** @brief Consume the vector search's reads and choose its next step; 0 or GV_COLD_*. */
static int vec_finish(ColdSearch *s, ColdLoad *load) {
    int rc = 0;
    switch (s->vec) {
    case VEC_ROUTE:
        s->vec = s->filter && !s->all_groups ? VEC_NEAR : VEC_PLAN;
        return 0;
    case VEC_NEAR:
        rc = near_matches(s) == 0 ? scan_finish(s, load) : GV_COLD_ERROR;
        s->nearby = s->probes;
        s->nnear = s->nprobes;
        s->probes = NULL;
        vec_reset(s);
        s->vec = VEC_PLAN;
        return rc;
    case VEC_RERANK:
        rerank_finish(s);
        s->vec = VEC_DONE;
        return 0;
    default:
        break;
    }
    int direct = s->vec == VEC_ROWS;
    rc = direct ? rows_finish(s, load) : scan_finish(s, load);
    if (rc == 0 && !direct) rc = slots_finish(s, load) == 0 ? 0 : GV_COLD_ERROR;
    if (rc != 0) return rc;
    if ((direct ? s->nbest : s->ncand) < s->depth && !s->exhausted) {
        s->nprobe *= 8;
        s->st->round_trip_limit += 2;
        s->want_rows *= 8;
        s->code_bytes *= 4;
        s->nbest = s->ncand = s->nnear = 0;
        s->all_groups = s->filter != NULL;
        s->vec = VEC_ROUTE;
        vec_reset(s);
        return 0;
    }
    s->vec = direct || s->ncand == 0 ? VEC_DONE : VEC_RERANK;
    return 0;
}

/** @brief Dictionary block of @p a that would hold @p term, or NULL. */
static const ColdDictBlock *dict_block(const ColdAux *a, const char *term) {
    size_t lo = 0, hi = a->ndict;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (strcmp(a->dict[mid].first, term) <= 0) lo = mid + 1;
        else hi = mid;
    }
    return lo ? &a->dict[lo - 1] : NULL;
}

/** @brief Queue the dictionary blocks of every query term; 0 or -1. */
static int dict_gather(ColdSearch *s, ColdLoad *load) {
    for (size_t i = 0; i < s->nunits; i++) {
        if (!s->units[i].aux) continue;
        for (size_t t = 0; t < s->nterms; t++) {
            const ColdDictBlock *b = dict_block(s->units[i].aux, s->terms[t]);
            if (b && unit_block(load, &s->units[i], b->addr) != 0) return -1;
        }
    }
    return 0;
}

/** @brief Decode what the dictionary says about one term in one unit; 0 or -1. */
static int open_term(ColdSearch *s, const ColdLoad *load, uint32_t unit, uint32_t term) {
    const ColdUnit *u = &s->units[unit];
    const ColdDictBlock *b = dict_block(u->aux, s->terms[term]);
    size_t len;
    const uint8_t *p = b ? unit_loaded(load, u, b->addr, &len) : NULL;
    ColdTerm e;
    if (!b) return 0;
    int found = p ? gv_cold_dict_find(p, len, s->terms[term], &e) : -1;
    if (found <= 0) return found;
    if (e.df > u->rows) return -1;
    ColdTermRef *r = &s->refs[s->nrefs++];
    *r = (ColdTermRef){.unit = unit, .term = term, .df = e.df, .region = e.region};
    if (e.is_inline) {
        r->posts = (ColdPost *)gv_alloc((size_t)e.df * sizeof(ColdPost));
        return r->posts ? gv_cold_posts_decode(e.data.p, (size_t)(e.data.end - e.data.p), (uint32_t)e.df, UINT32_MAX, u->rows,
                                               r->posts) : -1;
    }
    r->nblocks = (size_t)((e.df + COLD_POSTINGS - 1) / COLD_POSTINGS);
    r->blocks = (ColdPostBlock *)gv_alloc(r->nblocks * sizeof(ColdPostBlock));
    r->fetch = (size_t *)gv_alloc(r->nblocks * sizeof(size_t));
    return r->blocks && r->fetch ? gv_cold_post_blocks(&e, u->rows, r->blocks) : -1;
}

static double score_post(const ColdSearch *s, uint32_t term, uint32_t tf, uint32_t dl) {
    return gv_bm25_term_score(s->idf[term], tf, dl, s->bm25.k1, s->bm25.b, s->avgdl);
}

/** @brief Open every term everywhere and derive the statistics shared by all units; 0 or -1. */
static int dict_finish(ColdSearch *s, const ColdLoad *load) {
    uint64_t docs = 0, tokens = 0;
    s->refs = (ColdTermRef *)gv_calloc(s->nunits * s->nterms + 1, sizeof(*s->refs));
    uint64_t *df = (uint64_t *)gv_calloc(s->nterms + 1, sizeof(*df));
    s->idf = (double *)gv_calloc(s->nterms + 1, sizeof(double));
    int rc = s->refs && df && s->idf ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < s->nunits; i++) {
        const ColdAux *a = s->units[i].aux;
        if (!a) continue;
        docs += a->text_rows;
        tokens += a->text_tokens;
        for (size_t t = 0; rc == 0 && t < s->nterms; t++) rc = open_term(s, load, (uint32_t)i, (uint32_t)t);
    }
    for (size_t i = 0; i < s->nrefs; i++) df[s->refs[i].term] += s->refs[i].df;
    s->avgdl = tokens ? (double)tokens / (double)docs : 1.0;
    for (size_t t = 0; rc == 0 && t < s->nterms; t++) s->idf[t] = gv_bm25_idf((double)docs, (size_t)df[t]);
    for (size_t i = 0; rc == 0 && i < s->nrefs; i++) {
        ColdTermRef *r = &s->refs[i];
        for (uint64_t j = 0; r->posts && j < r->df; j++) r->bound = fmax(r->bound, score_post(s, r->term, r->posts[j].tf, r->posts[j].dl));
        for (size_t j = 0; j < r->nblocks; j++) r->bound = fmax(r->bound, score_post(s, r->term, r->blocks[j].max_tf, r->blocks[j].min_dl));
    }
    for (size_t i = 0; i < s->nunits; i++) if (!s->filter) gv_id_map_free(&s->units[i].blocks);
    gv_free(df);
    return rc;
}

static int cmp_score_desc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

/**
 * @brief A score that at least s->text_want live rows reach, from single postings known to exist; 0 when unknown.
 *
 * Each posting listed for a term is a different row, and at most s->dead of them are dead.
 */
static double text_threshold(const ColdSearch *s) {
    double best = 0.0;
    size_t need = s->text_want + s->dead, cap = 0;
    if (s->filter) return 0.0;
    for (size_t i = 0; i < s->nrefs; i++) cap += s->refs[i].posts ? (size_t)s->refs[i].df : s->refs[i].nblocks;
    double *v = cap >= need ? (double *)gv_alloc((cap + 1) * sizeof(double)) : NULL;
    for (uint32_t t = 0; v && t < s->nterms; t++) {
        size_t n = 0;
        for (size_t i = 0; i < s->nrefs; i++) {
            const ColdTermRef *r = &s->refs[i];
            if (r->term != t) continue;
            for (uint64_t j = 0; r->posts && j < r->df; j++) v[n++] = score_post(s, t, r->posts[j].tf, r->posts[j].dl);
            for (size_t j = 0; j < r->nblocks; j++) v[n++] = score_post(s, t, r->blocks[j].best_tf, r->blocks[j].best_dl);
        }
        if (n < need) continue;
        qsort(v, n, sizeof(double), cmp_score_desc);
        if (v[need - 1] > best) best = v[need - 1];
    }
    gv_free(v);
    return best * (1.0 - 1e-9);
}

/** @brief Highest score @p r can add to a row in (prev, last]; @p at resumes the walk for ascending ranges. */
static double range_bound(const ColdSearch *s, const ColdTermRef *r, uint32_t prev, uint32_t last, size_t *at) {
    if (r->posts) return r->bound;
    uint32_t from = prev + 1;
    while (*at < r->nblocks && r->blocks[*at].last < from) (*at)++;
    double best = 0.0;
    for (size_t i = *at; i < r->nblocks && r->blocks[i].prev + 1 <= last; i++)
        best = fmax(best, score_post(s, r->term, r->blocks[i].max_tf, r->blocks[i].min_dl));
    return best;
}

/** @brief Queue the wanted blocks of the chunk starting at @p first: all of it when many are, else one by one. 0 or -1. */
static int chunk_gather(ColdLoad *load, const ColdUnit *u, ColdTermRef *r, size_t first) {
    size_t end = first + POST_CHUNK_BLOCKS < r->nblocks ? first + POST_CHUNK_BLOCKS : r->nblocks, want = 0;
    for (size_t b = first; b < end; b++) want += r->fetch[b] != SIZE_MAX;
    size_t step = want >= POST_CHUNK_DENSE ? end - first : 1;
    for (size_t b = first; want && b < end; b += step) {
        const ColdPostBlock *p = &r->blocks[b], *last = p + step - 1;
        if (step == 1 && r->fetch[b] == SIZE_MAX) continue;
        for (size_t j = b; j < b + step; j++) if (r->fetch[j] != SIZE_MAX) r->fetch[j] = load->count;
        ColdFetch f = {.part = r->region.part, .off = r->region.off + p->off, .len = last->off + last->len - p->off,
                       .check = CHECK_POSTINGS, .blocks = p, .nblocks = (uint32_t)step, .in_run = 1, .run_off = r->region.off};
        if (unit_fetch(load, u, f) != 0) return -1;
    }
    return 0;
}

/** @brief Queue the posting blocks that can hold a matching row scoring above the threshold; 0 or -1. */
static int posts_gather(ColdSearch *s, ColdLoad *load) {
    double floor_score = text_threshold(s);
    size_t *at = (size_t *)gv_alloc((s->nrefs + 1) * sizeof(size_t));
    int rc = at ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < s->nrefs; i++) {
        ColdTermRef *r = &s->refs[i];
        const ColdUnit *u = &s->units[r->unit];
        memset(at, 0, s->nrefs * sizeof(size_t));
        for (size_t b = 0; rc == 0 && b < r->nblocks; b++) {
            const ColdPostBlock *p = &r->blocks[b];
            r->fetch[b] = SIZE_MAX;
            if (s->filter && !unit_count(u, (uint64_t)(uint32_t)(p->prev + 1), (uint64_t)p->last + 1)) continue;
            if (floor_score > 0.0) {
                double most = score_post(s, r->term, p->max_tf, p->min_dl);
                for (size_t j = 0; j < s->nrefs && most < floor_score; j++) {
                    if (j != i && s->refs[j].unit == r->unit) most += range_bound(s, &s->refs[j], p->prev, p->last, &at[j]);
                }
                if (most < floor_score) continue;
            }
            r->fetch[b] = 0;
        }
        for (size_t b = 0; rc == 0 && b < r->nblocks; b += POST_CHUNK_BLOCKS) rc = chunk_gather(load, u, r, b);
    }
    gv_free(at);
    return rc;
}

/** Reading position in one term's postings. */
typedef struct {
    const ColdTermRef *ref;
    size_t block;
    const ColdPost *posts;
    uint64_t at;
    uint64_t count;
    ColdPost buf[COLD_POSTINGS];
} PostCursor;

/** @brief Make the next posting available, decoding blocks as needed; 1, 0 at the end, or -1. */
static int cursor_fill(PostCursor *c, const ColdLoad *load, uint32_t rows) {
    while (c->at == c->count) {
        const ColdTermRef *r = c->ref;
        while (c->block < r->nblocks && r->fetch[c->block] == SIZE_MAX) c->block++;
        if (c->block >= r->nblocks) return 0;
        const ColdPostBlock *b = &r->blocks[c->block];
        const ColdFetch *f = &load->fetch[r->fetch[c->block++]];
        if (gv_cold_posts_decode(f->buf + (b->off - f->blocks[0].off), b->len, b->count, b->prev, rows, c->buf) != 0) return -1;
        c->posts = c->buf;
        c->at = 0;
        c->count = b->count;
    }
    return 1;
}

/** @brief Add up the scores of one unit's rows and keep the best; 0 or -1. */
static int score_unit(ColdSearch *s, const ColdLoad *load, uint32_t unit, PostCursor *cur, double *acc) {
    const ColdUnit *u = &s->units[unit];
    size_t n = 0;
    for (size_t i = 0; i < s->nrefs; i++) {
        const ColdTermRef *r = &s->refs[i];
        if (r->unit != unit) continue;
        cur[n].ref = r;
        cur[n].block = 0;
        cur[n].posts = r->posts;
        cur[n].at = 0;
        cur[n++].count = r->posts ? r->df : 0;
    }
    for (;;) {
        uint32_t low = UINT32_MAX;
        for (size_t i = 0; i < n; i++) {
            int rc = cursor_fill(&cur[i], load, u->rows);
            if (rc < 0) return -1;
            if (rc && cur[i].posts[cur[i].at].row < low) low = cur[i].posts[cur[i].at].row;
        }
        if (low == UINT32_MAX) return 0;
        uint32_t base = low & ~(TEXT_WINDOW - 1);
        uint32_t top = 0;
        for (size_t i = 0; i < n; i++) {
            PostCursor *c = &cur[i];
            int rc;
            while ((rc = cursor_fill(c, load, u->rows)) > 0 && c->posts[c->at].row - base < TEXT_WINDOW) {
                const ColdPost *p = &c->posts[c->at++];
                if (s->filter && !unit_has(u, p->row)) continue;
                acc[p->row - base] += score_post(s, c->ref->term, p->tf, p->dl);
                if (p->row - base > top) top = p->row - base;
                s->st->postings++;
            }
            if (rc < 0) return -1;
        }
        for (uint32_t r = 0; r <= top; r++) {
            if (acc[r] == 0.0) continue;
            text_heap_push(s->found, &s->nfound, s->text_want, (ColdRowRef){acc[r], unit, base + r});
            acc[r] = 0.0;
        }
    }
}

/** @brief Score the fetched postings; 0 or -1. */
static int posts_finish(ColdSearch *s, const ColdLoad *load) {
    PostCursor *cur = (PostCursor *)gv_alloc((s->nterms + 1) * sizeof(*cur));
    double *acc = (double *)gv_calloc(TEXT_WINDOW, sizeof(double));
    gv_free(s->found);
    s->found = (ColdRowRef *)gv_alloc(s->text_want * sizeof(*s->found));
    s->nfound = 0;
    int rc = cur && acc && s->found ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < s->nunits; i++) {
        if (s->units[i].aux && s->units[i].matches) rc = score_unit(s, load, (uint32_t)i, cur, acc);
    }
    gv_free(cur);
    gv_free(acc);
    return rc;
}

/** @brief Queue the row blocks naming the best text rows; 0 or -1. */
static int ids_gather(ColdSearch *s, ColdLoad *load) {
    for (size_t i = 0; i < s->nfound; i++) {
        const ColdUnit *u = &s->units[s->found[i].unit];
        if (u->seg && info_fetch(load, u, s->found[i].row) != 0) return -1;
    }
    return 0;
}

static int cmp_text_hit(const void *a, const void *b) {
    const ColdTextHit *x = (const ColdTextHit *)a, *y = (const ColdTextHit *)b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

/** @brief Resolve ids, drop dead rows and decide whether deeper candidates are needed; 0 or -1. */
static int ids_finish(ColdSearch *s, const ColdLoad *load) {
    gv_free(s->hits);
    s->hits = (ColdTextHit *)gv_alloc((s->nfound + 1) * sizeof(*s->hits));
    s->nhits = 0;
    if (!s->hits) return -1;
    size_t at = s->text_first;
    for (size_t i = 0; i < s->nfound; i++) {
        const ColdRowRef *f = &s->found[i];
        const ColdUnit *u = &s->units[f->unit];
        uint64_t id;
        int live;
        if (u->seg) {
            id = gv_get_u64(load->fetch[at++].buf + f->row % COLD_INFO_ROWS * 12);
            live = gv_cold_row_live(&s->snap->segs[f->unit], s->pending, id);
        } else {
            id = blob_ids(atomic_load(&u->log->data))[f->row];
            const ColdPending *p = gv_cold_pending_find(s->pending, id);
            live = p && p->log == f->unit - s->snap->nsegs && p->row == f->row;
        }
        if (live) s->hits[s->nhits++] = (ColdTextHit){id, f->dist};
    }
    if (s->nhits < s->depth && s->nfound == s->text_want) {
        s->text_want *= 4;
        s->st->round_trip_limit += 2;
        s->text = TEXT_POSTS;
        return 0;
    }
    if (s->nhits) qsort(s->hits, s->nhits, sizeof(*s->hits), cmp_text_hit);
    if (s->nhits > s->depth) s->nhits = s->depth;
    s->text = TEXT_DONE;
    return 0;
}

/** @brief Queue the text search's next reads; 0 or -1. */
static int text_gather(ColdSearch *s, ColdLoad *load) {
    s->text_first = load->count;
    if (s->text == TEXT_DICT) return dict_gather(s, load);
    return s->text == TEXT_POSTS ? posts_gather(s, load) : ids_gather(s, load);
}

/** @brief Consume the text search's reads and choose its next step; 0 or -1. */
static int text_finish(ColdSearch *s, const ColdLoad *load) {
    if (s->text == TEXT_IDS) return ids_finish(s, load);
    int rc = s->text == TEXT_DICT ? dict_finish(s, load) : posts_finish(s, load);
    if (s->text == TEXT_POSTS) s->text = s->nfound ? TEXT_IDS : TEXT_DONE;
    else s->text = s->nrefs ? TEXT_POSTS : TEXT_DONE;
    return rc;
}

/** @brief First batch: groups, directories and pending writes; then describe every unit. 0 or GV_COLD_*. */
static int search_open(ColdSearch *s) {
    ColdSnap *snap = s->snap;
    int extra = s->filter || s->text != TEXT_DONE;
    ColdLoad load = {0};
    int rc = gv_cold_load_writes(&load, s->ci, snap, extra);
    for (size_t i = 0; rc == 0 && extra && i < snap->nsegs; i++) rc = gv_cold_load_aux(&load, snap->segs[i].seg);
    if (rc == 0 && s->vec == VEC_ROUTE) rc = vec_gather(s, &load);
    if (rc == 0) rc = gv_cold_load_run(s->ci, &load, s->st);
    if (rc == 0 && s->vec == VEC_ROUTE) rc = vec_finish(s, &load);
    gv_cold_load_free(&load);
    if (rc != 0) return rc;
    s->pending = gv_cold_pending(snap);
    s->nunits = snap->nsegs + snap->nlogs;
    s->units = (ColdUnit *)gv_calloc(s->nunits + 1, sizeof(*s->units));
    if (!s->pending || !s->units) return GV_COLD_ERROR;
    s->dead = s->pending->count;
    for (size_t i = 0; i < snap->nsegs; i++) {
        ColdSeg *seg = snap->segs[i].seg;
        s->units[i] = (ColdUnit){.seg = seg, .aux = atomic_load(&seg->aux), .rows = (uint32_t)seg->root.rows, .matches = seg->root.rows};
        s->dead += snap->segs[i].dead ? snap->segs[i].dead->dels : 0;
    }
    for (size_t i = 0; i < snap->nlogs; i++) {
        ColdBlob *b = snap->logs[i];
        ColdUnit *u = &s->units[snap->nsegs + i];
        *u = (ColdUnit){.log = b, .rows = b->rows, .matches = b->rows};
        s->dead += b->rows;
        if (!extra || !b->extra_len) continue;
        u->aux = gv_cold_blob_aux(b);
        if (!u->aux) return GV_COLD_ERROR;
    }
    return 0;
}

/** @brief Run every part of the query to completion, one shared batch of reads at a time. 0 or GV_COLD_*. */
static int search_run(ColdSearch *s) {
    int rc = search_open(s);
    if (rc == 0 && s->text != TEXT_DONE) {
        size_t slack = s->dead < 2 * s->depth + 64 ? s->dead : 2 * s->depth + 64;
        s->text_want = s->depth + slack;
    }
    while (rc == 0 && (s->vec != VEC_DONE || s->text != TEXT_DONE)) {
        ColdLoad load = {0};
        int filter = s->filter && !s->filtered, none = 0;
        if (filter) rc = filter_gather(s, &load);
        if (rc == 0 && filter && load.count == 0) {
            rc = filter_finish(s, &load);
            none = s->st->rows_matched == 0;
            filter = 0;
        }
        int text = !none && s->text != TEXT_DONE && (!filter || s->text == TEXT_DICT);
        int vec = !none && s->vec != VEC_DONE;
        if (rc == 0 && text) rc = text_gather(s, &load);
        if (rc == 0 && vec) rc = vec_gather(s, &load);
        if (rc == 0) rc = gv_cold_load_run(s->ci, &load, s->st);
        if (rc == 0 && text) rc = text_finish(s, &load);
        if (rc == 0 && filter) rc = filter_finish(s, &load);
        if (rc == 0 && vec) rc = vec_finish(s, &load);
        gv_cold_load_free(&load);
        if (rc == 0 && s->filter && s->st->rows_matched == 0) break;
    }
    return rc;
}

static int cmp_best(const void *a, const void *b) {
    const ColdBest *x = (const ColdBest *)a, *y = (const ColdBest *)b;
    if (x->dist != y->dist) return x->dist < y->dist ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

/** @brief Fuse both rankings by reciprocal rank; the count or -1. */
static int fuse_hits(const ColdSearch *s, const GV_ColdQuery *q, GV_ColdMatch *out) {
    GV_FuseItem *items = (GV_FuseItem *)gv_alloc((s->nbest + s->nhits + 1) * sizeof(*items));
    GV_FusedHit *hits = (GV_FusedHit *)gv_alloc(q->k * sizeof(*hits));
    int n = -1;
    if (items && hits) {
        for (size_t i = 0; i < s->nbest; i++) items[i] = (GV_FuseItem){(size_t)s->best[i].id, -s->best[i].dist};
        for (size_t i = 0; i < s->nhits; i++) items[s->nbest + i] = (GV_FuseItem){(size_t)s->hits[i].id, (float)s->hits[i].score};
        GV_FuseList lists[2] = {{items, s->nbest, q->vector_weight}, {items + s->nbest, s->nhits, q->text_weight}};
        GV_FuseMethod method = q->vector_weight == 0.0 && q->text_weight == 0.0 ? GV_FUSE_RRF : GV_FUSE_WEIGHTED_RRF;
        n = gv_fuse(lists, 2, method, q->rrf_k > 0.0 ? q->rrf_k : HYBRID_RRF_K, hits, q->k);
    }
    for (int i = 0; i < n; i++) {
        size_t v = hits[i].rank[0], t = hits[i].rank[1];
        out[i] = (GV_ColdMatch){.id = hits[i].id, .score = hits[i].fused, .text_score = t ? s->hits[t - 1].score : 0.0,
                                .distance = v ? s->best[v - 1].dist : NAN};
    }
    gv_free(items);
    gv_free(hits);
    return n;
}

/** @brief Order what the search found into @p out; the count or GV_COLD_ERROR. */
static int search_results(ColdSearch *s, const GV_ColdQuery *q, GV_ColdMatch *out) {
    if (q->vector) {
        score_pending(s);
        if (s->nbest) qsort(s->best, s->nbest, sizeof(*s->best), cmp_best);
    }
    if (q->vector && q->text) return fuse_hits(s, q, out);
    for (size_t i = 0; i < s->nbest; i++)
        out[i] = (GV_ColdMatch){.id = s->best[i].id, .score = -(double)s->best[i].dist, .distance = s->best[i].dist};
    for (size_t i = 0; i < s->nhits; i++)
        out[i] = (GV_ColdMatch){.id = s->hits[i].id, .score = s->hits[i].score, .text_score = s->hits[i].score, .distance = NAN};
    return (int)(s->nbest + s->nhits);
}

static void search_free(ColdSearch *s) {
    vec_reset(s);
    gv_free(s->nearby);
    for (size_t i = 0; s->units && i < s->nunits; i++) {
        gv_free(s->units[i].bits);
        gv_free(s->units[i].rank);
        gv_free(s->units[i].slots);
        gv_id_map_free(&s->units[i].blocks);
    }
    for (size_t i = 0; i < s->nrefs; i++) {
        gv_free(s->refs[i].posts);
        gv_free(s->refs[i].blocks);
        gv_free(s->refs[i].fetch);
    }
    gv_free(s->units);
    gv_free(s->refs);
    gv_free(s->idf);
    gv_free(s->found);
    gv_free(s->hits);
    gv_free(s->cand);
    gv_free(s->best);
    gv_free(s->rot);
    gv_free(s->lut);
}

/** @brief Search one snapshot; the count or GV_COLD_*. */
static int search_snap(GV_ColdIndex *ci, ColdSnap *snap, const GV_ColdQuery *q, const float *unit, const GV_Filter *filter,
                       char **terms, size_t nterms, GV_ColdMatch *out, GV_ColdStats *st) {
    ColdSearch s = {.ci = ci, .snap = snap, .st = st, .filter = filter, .query = q->vector, .unit = unit, .depth = q->k, .top = q->k,
                    .terms = terms, .nterms = nterms, .want_rows = FILTER_WANT_ROWS, .code_bytes = ci->code_bytes,
                    .vec = q->vector ? VEC_ROUTE : VEC_DONE, .text = nterms ? TEXT_DICT : TEXT_DONE};
    if (q->vector && q->text) s.depth = q->depth > q->k ? q->depth : q->depth ? q->k : HYBRID_DEPTH * q->k;
    bm25_config_init(&s.bm25);
    st->round_trip_limit += nterms ? GV_COLD_TRIPS_TEXT : filter ? GV_COLD_TRIPS_FILTER : GV_COLD_TRIPS_VECTOR;
    s.nprobe = q->nprobe ? q->nprobe : atomic_load(&ci->nprobe);
    s.rerank = q->rerank ? q->rerank : atomic_load(&ci->rerank);
    for (size_t i = 0; q->vector && i < ci->dim; i++) s.unit_norm2 += unit[i] * unit[i];
    s.share_probe = s.nprobe == 0;
    if (s.nprobe == 0) s.nprobe = COLD_AUTO_NPROBE;
    if (s.nprobe > COLD_MAX_K) s.nprobe = COLD_MAX_K;
    int given = s.rerank != 0;
    if (s.rerank == 0) s.rerank = COLD_AUTO_RERANK > 4 * s.depth ? COLD_AUTO_RERANK : 4 * s.depth;
    if (s.rerank < s.depth) s.rerank = s.depth;
    size_t farthest = FILTER_FAR_RERANK + FILTER_SEG_RERANK * snap->nsegs;
    if (farthest > FILTER_MAX_RERANK) farthest = FILTER_MAX_RERANK;
    s.far_rerank = given || s.rerank > farthest ? s.rerank : farthest;
    s.slot_rerank = given ? s.rerank : 2 * s.depth > FILTER_SLOT_RERANK ? 2 * s.depth : FILTER_SLOT_RERANK;
    s.sign_rerank = given || s.rerank > FILTER_SIGN_RERANK ? s.rerank : FILTER_SIGN_RERANK;
    if (q->vector) {
        size_t most = s.far_rerank > s.sign_rerank ? s.far_rerank : s.sign_rerank;
        s.cand = (ColdCand *)gv_alloc(most * sizeof(*s.cand));
        s.best = (ColdBest *)gv_alloc(s.depth * sizeof(*s.best));
        s.rot = (float *)gv_alloc(ci->codec.bits * (sizeof(float) + sizeof(int16_t)));
        s.lut = (float *)gv_alloc(ci->codec.bits / 8 * 256 * sizeof(float));
        if (s.rot && s.lut) {
            gv_cold_rotate(&ci->codec, unit, s.rot);
            gv_cold_wide_query(&ci->codec, s.rot, (int16_t *)(void *)(s.rot + ci->codec.bits), &s.wide);
            s.lut_sum = gv_cold_build_lut(&ci->codec, s.rot, s.lut);
        }
    }
    int rc = !q->vector || (s.cand && s.best && s.rot && s.lut) ? search_run(&s) : GV_COLD_ERROR;
    if (rc == 0) rc = search_results(&s, q, out);
    search_free(&s);
    return rc;
}

/** @brief 1 when the query is well formed. */
static int query_valid(const GV_ColdIndex *ci, const GV_ColdQuery *q) {
    if ((!q->vector && !q->text) || q->k > COLD_MAX_K || q->depth > COLD_MAX_K || q->rerank > COLD_MAX_K) return 0;
    if (!(q->rrf_k >= 0.0) || !(q->vector_weight >= 0.0) || !(q->text_weight >= 0.0) || !isfinite(q->rrf_k) ||
        !isfinite(q->vector_weight) || !isfinite(q->text_weight))
        return 0;
    return !q->vector || gv_cold_row_fits(q->vector, ci->dim);
}

int cold_index_query(GV_ColdIndex *ci, const GV_ColdQuery *q, GV_ColdMatch *hits, GV_ColdStats *stats) {
    GV_ColdStats local;
    if (!stats) stats = &local;
    memset(stats, 0, sizeof(*stats));
    if (!ci || !q || !hits || !query_valid(ci, q)) return GV_COLD_ERROR;
    if (q->k == 0) return 0;
    GV_Filter *filter = NULL;
    GV_TokenList tokens = {0};
    char **terms = NULL;
    size_t nterms = 0;
    float *unit = (float *)gv_alloc(ci->dim * sizeof(float));
    int rc = unit && (!q->filter || (filter = filter_parse(q->filter))) ? GV_COLD_NOT_FOUND : GV_COLD_ERROR;
    if (rc != GV_COLD_ERROR && q->text && *q->text) {
        GV_BM25Config cfg;
        bm25_config_init(&cfg);
        GV_Tokenizer *tok = tokenizer_create(&cfg.tokenizer);
        if (!tok || tokenizer_tokenize(tok, q->text, 0, &tokens) != 0) rc = GV_COLD_ERROR;
        else if (tokens.count && token_list_unique(&tokens, &terms, &nterms) != 0) rc = GV_COLD_ERROR;
        tokenizer_destroy(tok);
    }
    if (unit && q->vector) {
        memcpy(unit, q->vector, ci->dim * sizeof(float));
        if (ci->metric == GV_DISTANCE_COSINE) ivf_normalize(unit, ci->dim);
    }
    for (int attempt = 0; attempt < 2 && rc == GV_COLD_NOT_FOUND; attempt++) {
        if (attempt > 0 && cold_index_refresh(ci) != 0) break;
        ColdSnap *s = gv_cold_snap_acquire(ci);
        stats->rows_matched = 0;
        rc = search_snap(ci, s, q, unit, filter, terms, nterms, hits, stats);
        gv_cold_snap_release(s);
    }
    if (terms) unique_tokens_free(terms, nterms);
    token_list_free(&tokens);
    filter_destroy(filter);
    gv_free(unit);
    return rc == GV_COLD_NOT_FOUND ? GV_COLD_ERROR : rc;
}

int cold_index_search(GV_ColdIndex *ci, const float *query, size_t k, GV_ColdHit *hits, GV_ColdStats *stats) {
    if (!query || !hits || k > COLD_MAX_K) return GV_COLD_ERROR;
    GV_ColdMatch *m = (GV_ColdMatch *)gv_alloc((k + 1) * sizeof(*m));
    if (!m) return GV_COLD_ERROR;
    int n = cold_index_query(ci, &(GV_ColdQuery){.vector = query, .k = k}, m, stats);
    for (int i = 0; i < n; i++) hits[i] = (GV_ColdHit){m[i].id, m[i].distance};
    gv_free(m);
    return n;
}
