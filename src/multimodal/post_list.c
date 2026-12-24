/**
 * @file post_list.c
 * @brief Blocked posting lists (see post_list.h).
 */

#include "multimodal/post_list.h"
#include "core/memory.h"

#define POST_MERGE 96u

typedef struct {
    uint32_t docs[GV_POST_BLOCK + 1];
    uint32_t vals[GV_POST_BLOCK + 1];
    uint32_t n;
} PostUnpacked;

void gv_post_free(GV_PostList *l) {
    for (uint32_t i = 0; i < l->n; i++) {
        if (l->blk[i].cap) gv_free(l->blk[i].data);
        if (l->pos && l->pos[i].cap) gv_free(l->pos[i].data);
    }
    gv_free(l->blk);
    gv_free(l->pos);
    memset(l, 0, sizeof(*l));
}

uint32_t gv_post_block(const GV_PostList *l, uint32_t from, uint32_t doc) {
    uint32_t n = l->n;
    if (from >= n || l->blk[from].last >= doc) return from;
    uint32_t lo = from, step = 1, hi = from + 1;
    while (hi < n && l->blk[hi].last < doc) {
        lo = hi;
        step *= 2;
        hi = n - hi > step ? hi + step : n;
    }
    lo++;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (l->blk[mid].last < doc) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief First posting of @p b whose document is >= @p doc. */
static uint32_t post_lower(const GV_PostBlock *b, uint32_t doc) {
    if (doc <= b->first) return 0;
    uint32_t base = 0, n = b->count, want = doc - b->first;
    if (b->doc_w == 2) {
        const uint8_t *d = b->data;
        while (n > 1) {
            uint32_t half = n / 2;
            uint16_t v;
            memcpy(&v, d + (base + half - 1) * 2, 2);
            base += v < want ? half : 0;
            n -= half;
        }
    } else {
        while (n > 1) {
            uint32_t half = n / 2;
            base += gv_post_doc(b, base + half - 1) < doc ? half : 0;
            n -= half;
        }
    }
    return base + (gv_post_doc(b, base) < doc);
}

int gv_post_in_block(const GV_PostBlock *b, uint32_t doc) {
    if (doc < b->first || doc > b->last) return -1;
    uint32_t i = post_lower(b, doc);
    return i < b->count && gv_post_doc(b, i) == doc ? (int)i : -1;
}

int gv_post_find(const GV_PostList *l, uint32_t doc, uint32_t *block, uint32_t *index) {
    uint32_t bi = 0, n = l->n;
    if (n == 0 || l->blk[n - 1].last < doc) return 0;
    while (n > 1) {
        uint32_t half = n / 2;
        bi += l->blk[bi + half - 1].last < doc ? half : 0;
        n -= half;
    }
    int i = gv_post_in_block(&l->blk[bi], doc);
    *block = bi;
    *index = i < 0 ? 0 : (uint32_t)i;
    return i >= 0;
}

/** @brief Room for @p need postings, rounded up; a full block is allocated exactly. */
static uint16_t post_cap(uint32_t need) {
    uint32_t cap = 2;
    while (cap < need) cap *= 2;
    return (uint16_t)(cap > GV_POST_BLOCK ? GV_POST_BLOCK : cap);
}

/** @brief Rewrite @p b to hold the unpacked postings [@p from, @p to) of @p u; 0 or -1 with @p b unchanged. */
static int post_pack(GV_PostBlock *b, const PostUnpacked *u, uint32_t from, uint32_t to, uint32_t min_cap) {
    uint32_t n = to - from, first = u->docs[from], big = 0;
    for (uint32_t i = from; i < to; i++) big |= u->vals[i];
    uint8_t dw = u->docs[to - 1] - first <= UINT16_MAX ? 2 : 4, vw = big <= UINT8_MAX ? 1 : 4;
    uint16_t cap = post_cap(n > min_cap ? n : min_cap);
    uint8_t *data = gv_alloc((size_t)cap * (dw + vw));
    if (!data) return -1;
    uint8_t *v = data + (size_t)cap * dw;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t off = u->docs[from + i] - first, val = u->vals[from + i];
        if (dw == 2) memcpy(data + i * 2, &(uint16_t){(uint16_t)off}, 2);
        else memcpy(data + i * 4, &off, 4);
        if (vw == 1) v[i] = (uint8_t)val;
        else memcpy(v + i * 4, &val, 4);
    }
    if (b->cap) gv_free(b->data);
    b->data = data;
    b->first = first;
    b->last = u->docs[to - 1];
    b->count = (uint16_t)n;
    b->cap = cap;
    b->doc_w = dw;
    b->val_w = vw;
    return 0;
}

/** @brief Open an empty block at index @p at; 0 or -1. */
static int post_open_block(GV_PostList *l, uint32_t at, int with_pos) {
    if (l->n == l->cap) {
        uint32_t cap = l->cap ? l->cap * 2 : 1;
        GV_PostBlock *nb = gv_realloc(l->blk, cap * sizeof(*nb));
        if (!nb) return -1;
        l->blk = nb;
        if (with_pos) {
            GV_PosBlock *np = gv_realloc(l->pos, cap * sizeof(*np));
            if (!np) return -1;
            l->pos = np;
        }
        l->cap = cap;
    }
    memmove(&l->blk[at + 1], &l->blk[at], (l->n - at) * sizeof(*l->blk));
    memset(&l->blk[at], 0, sizeof(*l->blk));
    if (l->pos) {
        memmove(&l->pos[at + 1], &l->pos[at], (l->n - at) * sizeof(*l->pos));
        memset(&l->pos[at], 0, sizeof(*l->pos));
    }
    l->n++;
    return 0;
}

/** @brief Drop block @p at with its buffers. */
static void post_close_block(GV_PostList *l, uint32_t at) {
    if (l->blk[at].cap) gv_free(l->blk[at].data);
    memmove(&l->blk[at], &l->blk[at + 1], (l->n - at - 1) * sizeof(*l->blk));
    if (l->pos) {
        if (l->pos[at].cap) gv_free(l->pos[at].data);
        memmove(&l->pos[at], &l->pos[at + 1], (l->n - at - 1) * sizeof(*l->pos));
    }
    l->n--;
}

/** @brief Byte offset of the positions of posting @p i in block @p bi, or UINT32_MAX when damaged. */
static uint32_t post_pos_offset(const GV_PostList *l, uint32_t bi, uint32_t i) {
    const GV_PosBlock *p = &l->pos[bi];
    uint64_t skip = 0;
    for (uint32_t j = 0; j < i; j++) skip += gv_post_val(&l->blk[bi], j);
    uint32_t at = 0;
    while (skip > 0 && at < p->len) skip -= p->data[at++] < 0x80;
    return skip == 0 ? at : UINT32_MAX;
}

const uint8_t *gv_post_positions(const GV_PostList *l, uint32_t bi, uint32_t i, uint32_t *len) {
    if (!l->pos) return NULL;
    uint32_t at = post_pos_offset(l, bi, i);
    if (at == UINT32_MAX) return NULL;
    *len = l->pos[bi].len - at;
    return l->pos[bi].data + at;
}

/** @brief Replace @p cut bytes at @p at by @p n bytes; 0 or -1 with @p p unchanged. */
static int post_pos_splice(GV_PosBlock *p, uint32_t at, uint32_t cut, const uint8_t *src, uint32_t n) {
    if (n > UINT32_MAX - p->len) return -1;
    uint32_t len = p->len - cut + n;
    if (p->cap < len || p->cap == 0) {
        uint32_t cap = at == p->len && p->cap ? (len < UINT32_MAX / 2 ? len + len / 2 : len) : len;
        uint8_t *d = gv_alloc(cap ? cap : 1);
        if (!d) return -1;
        if (at) memcpy(d, p->data, at);
        if (p->len > at + cut) memcpy(d + at + n, p->data + at + cut, p->len - at - cut);
        if (p->cap) gv_free(p->data);
        p->data = d;
        p->cap = cap ? cap : 1;
    } else {
        memmove(p->data + at + n, p->data + at + cut, p->len - at - cut);
    }
    if (n) memcpy(p->data + at, src, n);
    p->len = len;
    return 0;
}

/** @brief Split the full block @p bi in two halves; 0 or -1 with the list unchanged. */
static int post_split(GV_PostList *l, uint32_t bi) {
    PostUnpacked u;
    gv_post_unpack(&l->blk[bi], u.docs, u.vals);
    uint32_t n = l->blk[bi].count, half = n / 2;
    uint32_t cut = l->pos ? post_pos_offset(l, bi, half) : 0;
    if (cut == UINT32_MAX || post_open_block(l, bi + 1, l->pos != NULL) != 0) return -1;
    GV_PostBlock *a = &l->blk[bi], *b = &l->blk[bi + 1], left = {0};
    if (l->pos && post_pos_splice(&l->pos[bi + 1], 0, 0, l->pos[bi].data + cut, l->pos[bi].len - cut) != 0) goto fail;
    if (post_pack(b, &u, half, n, 0) != 0) goto fail;
    if (post_pack(&left, &u, 0, half, 0) != 0) goto fail;
    left.hi = b->hi = a->hi;
    left.lo = b->lo = a->lo;
    if (a->cap) gv_free(a->data);
    *a = left;
    if (l->pos) l->pos[bi].len = cut;
    return 0;
fail:
    post_close_block(l, bi + 1);
    return -1;
}

/** @brief Append in place to the last block when its layout can take (@p doc, @p val); 1 when done. */
static int post_append(GV_PostBlock *b, uint32_t doc, uint32_t val) {
    uint32_t off = doc - b->first;
    if (b->count >= b->cap || (b->doc_w == 2 && off > UINT16_MAX) || (b->val_w == 1 && val > UINT8_MAX)) return 0;
    uint8_t *v = b->data + (size_t)b->cap * b->doc_w;
    if (b->doc_w == 2) memcpy(b->data + b->count * 2u, &(uint16_t){(uint16_t)off}, 2);
    else memcpy(b->data + b->count * 4u, &off, 4);
    if (b->val_w == 1) v[b->count] = (uint8_t)val;
    else memcpy(v + b->count * 4u, &val, 4);
    b->count++;
    b->last = doc;
    return 1;
}

int gv_post_add(GV_PostList *l, uint32_t doc, const GV_Post *p) {
    int tail = l->n == 0 || doc > l->blk[l->n - 1].last;
    uint32_t bi = tail ? (l->n ? l->n - 1 : 0) : gv_post_block(l, 0, doc), at;
    if (l->n == 0 || (tail && l->blk[bi].count == GV_POST_BLOCK)) {
        bi = l->n;
        if (post_open_block(l, bi, p->pos != NULL) != 0) return -1;
        PostUnpacked u = {.docs = {doc}, .vals = {p->val}};
        GV_PostBlock nb = {.hi = p->impact, .lo = p->impact};
        if ((l->pos && post_pos_splice(&l->pos[bi], 0, 0, p->pos, p->pos_len) != 0) ||
            post_pack(&nb, &u, 0, 1, bi > 0 ? 16 : 1) != 0) {
            post_close_block(l, bi);
            return -1;
        }
        l->blk[bi] = nb;
        l->count++;
        return 0;
    }
    if (tail) {
        at = l->blk[bi].count;
    } else {
        at = post_lower(&l->blk[bi], doc);
        if (gv_post_doc(&l->blk[bi], at) == doc) return 1;
        if (l->blk[bi].count == GV_POST_BLOCK) {
            if (post_split(l, bi) != 0) return -1;
            bi = gv_post_block(l, bi, doc);
            at = post_lower(&l->blk[bi], doc);
        }
    }
    GV_PostBlock *b = &l->blk[bi];
    uint32_t pos_at = 0;
    if (l->pos) {
        pos_at = at == b->count ? l->pos[bi].len : post_pos_offset(l, bi, at);
        if (pos_at == UINT32_MAX || post_pos_splice(&l->pos[bi], pos_at, 0, p->pos, p->pos_len) != 0) return -1;
    }
    if (at < b->count || !post_append(b, doc, p->val)) {
        PostUnpacked u;
        uint32_t n = b->count;
        gv_post_unpack(b, u.docs, u.vals);
        memmove(&u.docs[at + 1], &u.docs[at], (n - at) * sizeof(u.docs[0]));
        memmove(&u.vals[at + 1], &u.vals[at], (n - at) * sizeof(u.vals[0]));
        u.docs[at] = doc;
        u.vals[at] = p->val;
        if (post_pack(b, &u, 0, n + 1, 0) != 0) {
            if (l->pos) (void)post_pos_splice(&l->pos[bi], pos_at, p->pos_len, NULL, 0);
            return -1;
        }
    }
    if (p->impact > b->hi) b->hi = p->impact;
    if (p->impact < b->lo) b->lo = p->impact;
    l->count++;
    return 0;
}

/** @brief Fold block @p bi + 1 into @p bi when both are small; failure leaves them apart. */
static void post_merge(GV_PostList *l, uint32_t bi) {
    if (bi + 1 >= l->n || l->blk[bi].count + l->blk[bi + 1].count > POST_MERGE) return;
    PostUnpacked u;
    GV_PostBlock *a = &l->blk[bi], *b = &l->blk[bi + 1];
    uint32_t n = a->count, m = b->count;
    gv_post_unpack(a, u.docs, u.vals);
    gv_post_unpack(b, u.docs + n, u.vals + n);
    uint32_t had = l->pos ? l->pos[bi].len : 0;
    if (l->pos && post_pos_splice(&l->pos[bi], had, 0, l->pos[bi + 1].data, l->pos[bi + 1].len) != 0) return;
    if (post_pack(a, &u, 0, n + m, 0) != 0) {
        if (l->pos) l->pos[bi].len = had;
        return;
    }
    if (b->hi > a->hi) a->hi = b->hi;
    if (b->lo < a->lo) a->lo = b->lo;
    post_close_block(l, bi + 1);
}

int gv_post_remove(GV_PostList *l, uint32_t doc) {
    uint32_t bi, at;
    if (!gv_post_find(l, doc, &bi, &at)) return 1;
    GV_PostBlock *b = &l->blk[bi];
    if (b->count == 1) {
        post_close_block(l, bi);
        l->count--;
        return 0;
    }
    PostUnpacked u;
    GV_PosBlock fresh = {0};
    uint32_t n = b->count;
    gv_post_unpack(b, u.docs, u.vals);
    if (l->pos) {
        uint32_t from = post_pos_offset(l, bi, at);
        uint32_t to = at + 1 == n ? l->pos[bi].len : post_pos_offset(l, bi, at + 1);
        if (from == UINT32_MAX || to == UINT32_MAX) return -1;
        if (post_pos_splice(&fresh, 0, 0, l->pos[bi].data, l->pos[bi].len) != 0) return -1;
        (void)post_pos_splice(&fresh, from, to - from, NULL, 0);
    }
    memmove(&u.docs[at], &u.docs[at + 1], (n - at - 1) * sizeof(u.docs[0]));
    memmove(&u.vals[at], &u.vals[at + 1], (n - at - 1) * sizeof(u.vals[0]));
    if (post_pack(b, &u, 0, n - 1, 0) != 0) {
        gv_free(fresh.data);
        return -1;
    }
    if (l->pos) {
        if (l->pos[bi].cap) gv_free(l->pos[bi].data);
        l->pos[bi] = fresh;
    }
    l->count--;
    if (n - 1 < POST_MERGE / 2) {
        post_merge(l, bi);
        if (bi > 0) post_merge(l, bi - 1);
    }
    return 0;
}

int gv_post_renumber(GV_PostList *l, const uint32_t *map) {
    for (uint32_t bi = 0; bi < l->n; bi++) {
        GV_PostBlock *b = &l->blk[bi];
        PostUnpacked u;
        if (map[b->last] - map[b->first] == b->last - b->first) {
            b->first = map[b->first];
            b->last = map[b->last];
            continue;
        }
        gv_post_unpack(b, u.docs, u.vals);
        for (uint32_t i = 0; i < b->count; i++) u.docs[i] = map[u.docs[i]];
        if (post_pack(b, &u, 0, b->count, 0) != 0) return -1;
    }
    return 0;
}

int gv_post_block_valid(const GV_PostBlock *b) {
    uint32_t docs[GV_POST_BLOCK], vals[GV_POST_BLOCK], bad = 0;
    if (b->count == 0 || b->count > GV_POST_BLOCK) return 0;
    gv_post_unpack(b, docs, vals);
    for (uint32_t i = 1; i < b->count; i++) bad |= docs[i] <= docs[i - 1];
    return !bad && docs[0] == b->first && docs[b->count - 1] == b->last;
}

size_t gv_post_bytes(const GV_PostList *l) {
    size_t sum = l->cap * (sizeof(*l->blk) + (l->pos ? sizeof(*l->pos) : 0));
    for (uint32_t i = 0; i < l->n; i++) {
        sum += (size_t)l->blk[i].cap * (l->blk[i].doc_w + l->blk[i].val_w);
        if (l->pos) sum += l->pos[i].cap;
    }
    return sum;
}
