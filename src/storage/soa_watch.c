#include <string.h>

#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "storage/soa_watch.h"

#define WATCH_BYTES ((size_t)1 << 20)
#define WATCH_META_ROWS 2048u

/** @brief Spread row numbers over the table. */
static size_t watch_hash(size_t row) {
    return (size_t)(((uint64_t)row * 0x9e3779b97f4a7c15ull) >> 20);
}

/** @brief Change recorded for @p row, or NULL. */
static GV_SoAChange *watch_find(const GV_SoAWatch *w, size_t row) {
    if (w->count == 0) return NULL;
    for (size_t at = watch_hash(row) & w->mask; w->slots[at] != 0; at = (at + 1) & w->mask)
        if (w->list[w->slots[at] - 1].row == row) return &w->list[w->slots[at] - 1];
    return NULL;
}

const float *soa_watch_old_vector(const GV_SoAWatch *w, size_t row) {
    const GV_SoAChange *c = watch_find(w, row);
    return c != NULL ? c->vector : NULL;
}

/** @brief Enter change @p i into the table. */
static void watch_place(GV_SoAWatch *w, size_t i) {
    size_t at = watch_hash(w->list[i].row) & w->mask;
    while (w->slots[at] != 0) at = (at + 1) & w->mask;
    w->slots[at] = (uint32_t)i + 1;
}

/** @brief Change of @p row, added when it is the first one; NULL when out of memory. */
static GV_SoAChange *watch_add(GV_SoAWatch *w, size_t row) {
    GV_SoAChange *c = watch_find(w, row);
    if (c != NULL) return c;
    if (w->count == w->cap) {
        size_t cap = w->cap != 0 ? w->cap * 2 : 256;
        GV_SoAChange *list = (GV_SoAChange *)gv_realloc(w->list, cap * sizeof(*list));
        if (list == NULL) return NULL;
        w->list = list;
        uint32_t *slots = (uint32_t *)gv_calloc(cap * 2, sizeof(*slots));
        if (slots == NULL || cap >= UINT32_MAX / 2) {
            gv_free(slots);
            return NULL;
        }
        gv_free(w->slots);
        w->slots = slots;
        w->mask = cap * 2 - 1;
        w->cap = cap;
        for (size_t i = 0; i < w->count; ++i) watch_place(w, i);
    }
    w->list[w->count] = (GV_SoAChange){.row = row};
    watch_place(w, w->count);
    return &w->list[w->count++];
}

void soa_watch_note(GV_SoAStorage *st, size_t index, unsigned what) {
    GV_SoAWatch *w = st->watch;
    if (w == NULL || index >= w->rows || w->failed) return;
    GV_SoAChange *c = watch_add(w, index);
    if (c == NULL) {
        w->failed = 1;
        return;
    }
    if (w->keep && (what & ~c->what & GV_SOA_CHANGED_VECTOR)) {
        c->vector = (float *)gv_alloc(st->dimension * sizeof(float));
        if (c->vector == NULL || soa_storage_read_rows(st, index, 1, c->vector) != 0) w->failed = 1;
    }
    if (w->keep && (what & ~c->what & GV_SOA_CHANGED_META)) {
        size_t off;
        GV_SoASegment *g = soa_storage_seg(st, index, &off);
        c->metadata = g->metadata[off];
        g->metadata[off] = NULL;
    }
    c->what |= what;
}

/** @brief Free the recorded changes of @p w. */
static void watch_clear(GV_SoAWatch *w) {
    for (size_t i = 0; i < w->count; ++i) {
        gv_free(w->list[i].vector);
        soa_metadata_free(w->list[i].metadata);
    }
    gv_free(w->list);
    gv_free(w->slots);
    w->list = NULL;
    w->slots = NULL;
    w->count = w->cap = w->mask = 0;
}

int soa_watch_begin(GV_SoAStorage *st, GV_SoAWatch *w, int keep) {
    if (st == NULL || w == NULL || st->watch != NULL) return -1;
    memset(w, 0, sizeof(*w));
    w->rows = st->count;
    w->keep = keep;
    st->watch = w;
    return 0;
}

void soa_watch_end(GV_SoAStorage *st, GV_SoAWatch *w) {
    if (st != NULL && st->watch == w) st->watch = NULL;
    watch_clear(w);
}

int soa_watch_take(GV_SoAStorage *st, GV_SoAWatch *w, GV_SoAChange **out, size_t *n) {
    *out = w->list;
    *n = w->count;
    w->list = NULL;
    w->count = w->cap = 0;
    gv_free(w->slots);
    w->slots = NULL;
    w->mask = 0;
    w->rows = st->count;
    return w->failed ? -1 : 0;
}

int soa_watch_read_rows(const GV_SoAStorage *st, const GV_SoAWatch *w, size_t i, size_t n, float *out) {
    if (soa_storage_read_rows(st, i, n, out) != 0) return -1;
    if (w->failed) return -1;
    for (size_t r = 0; w->count > 0 && r < n; ++r) {
        const float *old = soa_watch_old_vector(w, i + r);
        if (old != NULL) memcpy(out + r * st->dimension, old, st->dimension * sizeof(float));
    }
    return 0;
}

typedef struct {
    uint8_t *p;
    size_t len, cap;
} WatchBuf;

/** @brief Room for @p n more bytes in @p b, or NULL. */
static uint8_t *watch_room(WatchBuf *b, size_t n) {
    if (n > b->cap - b->len) {
        size_t cap = b->cap * 2 > b->len + n ? b->cap * 2 : b->len + n + 4096;
        uint8_t *p = (uint8_t *)gv_realloc(b->p, cap);
        if (p == NULL) return NULL;
        b->p = p;
        b->cap = cap;
    }
    b->len += n;
    return b->p + b->len - n;
}

/** @brief Serialize the metadata row @p row had when the watch began; writers excluded. 0 or -1. */
static int watch_put_meta(const GV_SoAStorage *st, const GV_SoAWatch *w, size_t row, WatchBuf *b) {
    const GV_SoAChange *c = watch_find(w, row);
    const GV_Metadata *head = NULL;
    int lazy = c != NULL && (c->what & GV_SOA_CHANGED_META) ? c->metadata == GV_SOA_META_LAZY : soa_storage_metadata_lazy(st, row);
    if (lazy) {
        const uint8_t *p;
        size_t n;
        if (soa_storage_snapshot_metadata(st, row, &p, &n) != 0) return -1;
        uint8_t *at = n > 0 ? watch_room(b, n) : NULL;
        if (at != NULL) memcpy(at, p, n);
        return n == 0 || at != NULL ? 0 : -1;
    }
    head = c != NULL && (c->what & GV_SOA_CHANGED_META) ? c->metadata : soa_storage_get_metadata(st, row);
    uint32_t count = 0;
    for (const GV_Metadata *m = head; m != NULL; m = m->next) count++;
    if (count == 0) return 0;
    uint8_t *at = watch_room(b, 4);
    if (at == NULL) return -1;
    gv_put_u32(at, count);
    for (const GV_Metadata *m = head; m != NULL; m = m->next) {
        for (int f = 0; f < 2; ++f) {
            const char *s = f == 0 ? m->key : m->value;
            size_t n = s != NULL ? strlen(s) : 0;
            if ((at = watch_room(b, 4 + n)) == NULL) return -1;
            gv_put_u32(at, (uint32_t)n);
            if (n > 0) memcpy(at + 4, s, n);
        }
    }
    return 0;
}

int soa_watch_write_sections(const GV_SoAStorage *st, const GV_SoAWatch *w, const GV_ReadGate *gate, GV_PfWriter *out,
                             uint32_t vec_id, uint32_t off_id, uint32_t meta_id,
                             int (*on_meta)(void *ctx, size_t row, const uint8_t *p, size_t len), void *ctx) {
    size_t rows = w->rows, row_bytes = st->dimension * sizeof(float);
    size_t batch = WATCH_BYTES / row_bytes > 0 ? WATCH_BYTES / row_bytes : 1;
    uint64_t *off = (uint64_t *)gv_alloc((rows + 1) * sizeof(uint64_t));
    float *vec = (float *)gv_alloc(batch * row_bytes);
    WatchBuf b = {0};
    int rc = off != NULL && vec != NULL ? 0 : -1;
    uint64_t base = 0;
    gv_pfw_begin(out, meta_id, 64);
    for (size_t r = 0; rc == 0 && r < rows;) {
        size_t first = r;
        b.len = 0;
        gate->enter(gate->ctx);
        for (; rc == 0 && r < rows && r - first < WATCH_META_ROWS && b.len < WATCH_BYTES; ++r) {
            off[r] = base + b.len;
            rc = watch_put_meta(st, w, r, &b);
        }
        if (w->failed) rc = -1;
        gate->leave(gate->ctx);
        for (size_t k = first; rc == 0 && on_meta != NULL && k < r; ++k) {
            size_t from = (size_t)(off[k] - base), to = k + 1 < r ? (size_t)(off[k + 1] - base) : b.len;
            if (to > from) rc = on_meta(ctx, k, b.p + from, to - from);
        }
        if (rc == 0 && b.len > 0) gv_pfw_write(out, b.p, b.len);
        base += b.len;
    }
    gv_pfw_begin(out, off_id, 64);
    for (size_t r = 0; rc == 0 && r < rows; ++r) gv_pfw_u64(out, off[r]);
    gv_pfw_u64(out, base);
    gv_pfw_begin(out, vec_id, GV_PF_MAP_ALIGN);
    for (size_t r = 0; rc == 0 && r < rows; r += batch) {
        size_t k = rows - r < batch ? rows - r : batch;
        gate->enter(gate->ctx);
        rc = soa_watch_read_rows(st, w, r, k, vec);
        gate->leave(gate->ctx);
        if (rc == 0) gv_pfw_write(out, vec, k * row_bytes);
    }
    gv_free(off);
    gv_free(vec);
    gv_free(b.p);
    return rc != 0 || out->err ? -1 : 0;
}
