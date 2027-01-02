#include <string.h>

#include "index/hnsw_links.h"
#include "hnsw_internal.h"
#include "core/crc32.h"
#include "core/memory.h"
#include "core/utils.h"

#define LK_MAGIC 0x4b4c5647u
#define LK_VERSION 1u
#define LK_HEADER 48u
#define LK_NODE 9u
#define LK_LINKED 0x80u
#define LK_PROBES 16u

/** @brief Fingerprint of a vector from evenly spaced components. */
static uint32_t lk_print(const float *v, size_t dim) {
    size_t step = dim > LK_PROBES ? dim / LK_PROBES : 1;
    uint32_t h = 0x811c9dc5u;
    for (size_t j = 0; j < dim; j += step) {
        uint32_t bits;
        memcpy(&bits, &v[j], sizeof(bits));
        h = (h ^ bits) * 0x9e3779b1u;
        h ^= h >> 15;
    }
    return h;
}

/** @brief Room for @p n more bytes in the writer's buffer. */
static uint8_t *lk_room(GV_HNSWLinksWriter *w, size_t n) {
    if (w->len + n > w->cap) {
        size_t cap = w->cap * 2 > w->len + n ? w->cap * 2 : w->len + n;
        uint8_t *b = (uint8_t *)gv_realloc(w->buf, cap);
        if (!b) return NULL;
        w->buf = b;
        w->cap = cap;
    }
    return w->buf + w->len;
}

int gv_hnsw_links_begin(GV_HNSWLinksWriter *w, const void *index, uint64_t gen, FILE *out) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index;
    memset(w, 0, sizeof(*w));
    if (!ix || !out || ix->count > (size_t)INT32_MAX) return -1;
    w->out = out;
    w->crc = gv_crc32_init();
    w->count = ix->count;
    uint8_t *p = lk_room(w, LK_HEADER);
    if (!p) return -1;
    memset(p, 0, LK_HEADER);
    gv_put_u32(p, LK_MAGIC);
    gv_put_u32(p + 4, LK_VERSION);
    gv_put_u32(p + 8, (uint32_t)ix->dimension);
    gv_put_u32(p + 12, (uint32_t)ix->M);
    gv_put_u32(p + 16, (uint32_t)ix->distance_type);
    gv_put_u64(p + 24, gen);
    gv_put_u64(p + 32, (uint64_t)ix->count);
    w->len = LK_HEADER;
    return 0;
}

int gv_hnsw_links_copy(GV_HNSWLinksWriter *w, const void *index, size_t n) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index;
    if (w->count > ix->count) return -1;
    for (; n > 0 && w->next < w->count; --n, ++w->next) {
        size_t i = w->next;
        const GV_HNSWNode *nd = &ix->nodes[i];
        int linked = gv_hnsw_linked(ix, i);
        size_t slots = ix->cum_nb_per_level[nd->level + 1];
        uint8_t *p = lk_room(w, LK_NODE + (nd->level + 1) * 2 + slots * 4), *start = p;
        if (!p) return -1;
        p[0] = (uint8_t)(nd->level | (linked ? LK_LINKED : 0u));
        gv_put_u32(p + 1, (uint32_t)nd->vector_index);
        gv_put_u32(p + 5, lk_print(soa_storage_row(ix->soa_storage, nd->vector_index), ix->dimension));
        p += LK_NODE;
        for (size_t l = 0; linked && l <= nd->level; ++l) {
            const int32_t *nb = gv_hnsw_nb_begin(ix, i, l);
            uint8_t *cnt = p;
            size_t m = 0, mx = gv_hnsw_max_nb(ix, l);
            p += 2;
            for (; m < mx; ++m, p += 4) {
                int32_t v = gv_hnsw_nb_load(&nb[m]);
                if (v < 0) break;
                gv_put_u32(p, (uint32_t)v);
            }
            cnt[0] = (uint8_t)m;
            cnt[1] = (uint8_t)(m >> 8);
        }
        w->len += (size_t)(p - start);
    }
    return w->next < w->count;
}

int gv_hnsw_links_flush(GV_HNSWLinksWriter *w) {
    if (w->len == 0) return 0;
    w->crc = gv_crc32_update_bulk(w->crc, w->buf, w->len);
    int rc = fwrite(w->buf, 1, w->len, w->out) == w->len ? 0 : -1;
    w->len = 0;
    return rc;
}

int gv_hnsw_links_end(GV_HNSWLinksWriter *w, int ok) {
    int rc = ok && w->next == w->count && gv_hnsw_links_flush(w) == 0 ? 0 : -1;
    if (rc == 0) {
        uint8_t c[4];
        gv_put_u32(c, gv_crc32_finish(w->crc));
        if (fwrite(c, 1, sizeof(c), w->out) != sizeof(c)) rc = -1;
    }
    gv_free(w->buf);
    w->buf = NULL;
    return rc;
}

/** @brief Read all of @p in, checking its trailing checksum; NULL when damaged. */
static uint8_t *lk_read(FILE *in, size_t *len) {
    if (fseek(in, 0, SEEK_END) != 0) return NULL;
    long size = ftell(in);
    if (size < (long)(LK_HEADER + 4) || fseek(in, 0, SEEK_SET) != 0) return NULL;
    size_t n = (size_t)size - 4;
    uint8_t *b = (uint8_t *)gv_alloc(n + 4);
    if (!b) return NULL;
    if (fread(b, 1, n + 4, in) != n + 4 ||
        gv_crc32_finish(gv_crc32_update_bulk(gv_crc32_init(), b, n)) != gv_get_u32(b + n)) {
        gv_free(b);
        return NULL;
    }
    *len = n;
    return b;
}

/** State shared by the passes of gv_hnsw_links_adopt. */
typedef struct {
    GV_HNSWIndex *ix;
    const uint8_t *body, *end;
    size_t m;        /**< Nodes taken from the file. */
    uint8_t *level;  /**< New level of every node. */
    uint8_t *keep;   /**< 1 when a node's links survive. */
    int32_t *nb;
    size_t *off;
    size_t slots;
} LkAdopt;

/** @brief Walk one node record at @p p; returns the next record or NULL when malformed. */
static const uint8_t *lk_next(const LkAdopt *a, const uint8_t *p) {
    if ((size_t)(a->end - p) < LK_NODE) return NULL;
    size_t level = p[0] & ~LK_LINKED;
    int linked = (p[0] & LK_LINKED) != 0;
    if (level > a->ix->maxLevel) return NULL;
    p += LK_NODE;
    for (size_t l = 0; linked && l <= level; ++l) {
        if (a->end - p < 2) return NULL;
        size_t c = (size_t)p[0] | (size_t)p[1] << 8;
        p += 2;
        if (c > gv_hnsw_max_nb(a->ix, l) || (size_t)(a->end - p) < c * 4) return NULL;
        p += c * 4;
    }
    return p;
}

/** @brief Read levels and decide which nodes keep their links; returns 0 or -1. */
static int lk_scan(LkAdopt *a, size_t verify_from) {
    const GV_HNSWIndex *ix = a->ix;
    const uint8_t *p = a->body;
    size_t wrong = 0;
    for (size_t i = 0; i < ix->count; ++i) a->level[i] = (uint8_t)ix->nodes[i].level;
    for (size_t i = 0; i < a->m; ++i) {
        const uint8_t *next = lk_next(a, p);
        if (!next) return -1;
        const GV_HNSWNode *nd = &ix->nodes[i];
        int same = nd->vector_index == gv_get_u32(p + 1) &&
                   (nd->vector_index < verify_from || lk_print(soa_storage_row(ix->soa_storage, nd->vector_index), ix->dimension) == gv_get_u32(p + 5));
        if (!same && !nd->deleted) wrong++;
        a->level[i] = p[0] & (uint8_t)~LK_LINKED;
        a->keep[i] = same && (p[0] & LK_LINKED);
        p = next;
    }
    return wrong > a->m / 64 + 16 ? -1 : 0;
}

/** @brief Fill the new neighbour slots from the file and from nodes past it that are already linked. */
static void lk_fill(LkAdopt *a) {
    const GV_HNSWIndex *ix = a->ix;
    const uint8_t *p = a->body;
    for (size_t i = 0; i < ix->count; ++i) {
        const uint8_t *q = p + LK_NODE;
        if (i < a->m) p = lk_next(a, p);
        if (!a->keep[i]) continue;
        for (size_t l = 0; l <= a->level[i]; ++l) {
            int32_t *to = a->nb + a->off[i] + ix->cum_nb_per_level[l];
            const int32_t *own = i < a->m ? NULL : gv_hnsw_nb_begin(ix, i, l);
            size_t c = gv_hnsw_max_nb(ix, l), w = 0;
            if (!own) {
                c = (size_t)q[0] | (size_t)q[1] << 8;
                q += 2;
            }
            for (size_t j = 0; j < c; ++j) {
                uint32_t v = own ? (uint32_t)own[j] : gv_get_u32(q + 4 * j);
                if (v < ix->count && v != i && a->keep[v] && a->level[v] >= l) to[w++] = (int32_t)v;
            }
            if (!own) q += 4 * c;
        }
    }
}

/** @brief Stop keeping nodes no kept node points at, except @p ep, so they are linked again. */
static int lk_drop_orphans(LkAdopt *a, size_t ep) {
    const GV_HNSWIndex *ix = a->ix;
    uint8_t *seen = (uint8_t *)gv_calloc(ix->count, 1);
    if (!seen) return -1;
    for (size_t i = 0; i < ix->count; ++i) {
        const int32_t *nb = a->nb + a->off[i];
        for (size_t j = 0; a->keep[i] && j < 2 * ix->M && nb[j] >= 0; ++j) seen[nb[j]] = 1;
    }
    for (size_t i = 0; i < ix->count; ++i)
        if (a->keep[i] && !seen[i] && i != ep && !ix->nodes[i].deleted) a->keep[i] = 0;
    gv_free(seen);
    return 0;
}

/** @brief Swap the new graph into the index; returns the nodes linked. */
static size_t lk_install(LkAdopt *a, size_t ep) {
    GV_HNSWIndex *ix = a->ix;
    size_t linked = 0;
    for (size_t i = 0; i < ix->count; ++i) {
        ix->nodes[i].level = a->level[i];
        ix->nodes[i].link_state = a->keep[i] ? GV_HNSW_LINKED : GV_HNSW_PENDING;
        linked += a->keep[i];
        ix->offsets[i] = a->off[i];
    }
    gv_hnsw_replace_neighbors(ix, a->nb, a->slots);
    a->nb = NULL;
    ix->n_unlinked = ix->count - linked;
    ix->n_link_failed = 0;
    size_t floor = 0;
    while (floor < ix->count && a->keep[floor]) ++floor;
    ix->link_floor = floor;
    gv_hnsw_retag(ix);
    gv_hnsw_ep_store(ix, ep);
    return linked;
}

/** @brief Body of gv_hnsw_links_adopt once the file is in memory. */
static long lk_apply(LkAdopt *a, size_t verify_from, const size_t *changed, size_t n_changed) {
    GV_HNSWIndex *ix = a->ix;
    if (lk_scan(a, verify_from) != 0) return -1;
    for (size_t i = a->m; i < ix->count; ++i) a->keep[i] = ix->nodes[i].link_state == GV_HNSW_LINKED;
    for (size_t c = 0; c < n_changed; ++c) {
        size_t node = gv_hnsw_node_of(ix, changed[c]);
        if (node != SIZE_MAX) a->keep[node] = 0;
    }
    size_t ep = SIZE_MAX;
    for (size_t i = 0; i < ix->count; ++i) {
        a->off[i] = a->slots;
        a->slots += ix->cum_nb_per_level[a->level[i] + 1u];
        if (a->keep[i] && (ep == SIZE_MAX || a->level[i] > a->level[ep])) ep = i;
    }
    if (ep == SIZE_MAX) return -1;
    a->nb = (int32_t *)gv_alloc(a->slots * sizeof(int32_t));
    if (!a->nb) return -1;
    memset(a->nb, 0xFF, a->slots * sizeof(int32_t));
    lk_fill(a);
    if (lk_drop_orphans(a, ep) != 0) return -1;
    return (long)lk_install(a, ep);
}

long gv_hnsw_links_adopt(void *index, FILE *in, uint64_t gen, size_t verify_from, const size_t *changed,
                         size_t n_changed) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index;
    if (!ix || !in || ix->count == 0) return -1;
    size_t len = 0;
    uint8_t *file = lk_read(in, &len);
    if (!file) return -1;
    long rc = -1;
    uint64_t count = gv_get_u64(file + 32);
    LkAdopt a = {.ix = ix, .body = file + LK_HEADER, .end = file + len};
    if (gv_get_u32(file) == LK_MAGIC && gv_get_u32(file + 4) == LK_VERSION &&
        gv_get_u32(file + 8) == (uint32_t)ix->dimension && gv_get_u32(file + 12) == (uint32_t)ix->M &&
        gv_get_u32(file + 16) == (uint32_t)ix->distance_type && gv_get_u64(file + 24) == gen && count > 0) {
        a.m = count < ix->count ? (size_t)count : ix->count;
        a.level = (uint8_t *)gv_alloc(ix->count);
        a.keep = (uint8_t *)gv_calloc(ix->count, 1);
        a.off = (size_t *)gv_alloc(ix->count * sizeof(size_t));
        if (a.level && a.keep && a.off) rc = lk_apply(&a, verify_from, changed, n_changed);
    }
    gv_free(a.nb);
    gv_free(a.off);
    gv_free(a.keep);
    gv_free(a.level);
    gv_free(file);
    return rc;
}
