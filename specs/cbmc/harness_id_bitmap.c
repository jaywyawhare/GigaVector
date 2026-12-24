#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include "core/id_bitmap.h"
#include "core/memory.h"

#if defined(__CPROVER__) || defined(__CPROVER)
uint64_t nondet_u64(void);
#  define NONDET_U64() nondet_u64()
#  define ASSUME(c)    __CPROVER_assume(c)
#else
static uint64_t g_seed = 0x9E3779B97F4A7C15ULL;
static uint64_t NONDET_U64(void) {
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
    return g_seed;
}
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
#endif

#define ID_BOUND 4u

static void add_nondet_ids(GV_IdBitmap *b, unsigned n) {
    for (unsigned i = 0; i < n; i++) {
        uint64_t id = NONDET_U64() % ID_BOUND;
        gv_id_bitmap_add(b, id);
    }
}

static void check_and_laws(void) {
    GV_IdBitmap *a = gv_id_bitmap_create();
    GV_IdBitmap *b = gv_id_bitmap_create();
    if (!a || !b) { gv_id_bitmap_free(a); gv_id_bitmap_free(b); return; }
    add_nondet_ids(a, 2);
    add_nondet_ids(b, 2);

    GV_IdBitmap *ab = gv_id_bitmap_and(a, b);
    GV_IdBitmap *ba = gv_id_bitmap_and(b, a);
    if (ab && ba) {
        for (uint64_t id = 0; id < ID_BOUND; id++) {
            int in_a  = gv_id_bitmap_contains(a, id);
            int in_b  = gv_id_bitmap_contains(b, id);
            int in_ab = gv_id_bitmap_contains(ab, id);
            int in_ba = gv_id_bitmap_contains(ba, id);
            assert(in_ab == (in_a && in_b));
            assert(in_ab == in_ba);
        }
    }
    gv_id_bitmap_free(ab); gv_id_bitmap_free(ba);
    gv_id_bitmap_free(a);  gv_id_bitmap_free(b);
}

static void check_or_laws(void) {
    GV_IdBitmap *a = gv_id_bitmap_create();
    GV_IdBitmap *b = gv_id_bitmap_create();
    if (!a || !b) { gv_id_bitmap_free(a); gv_id_bitmap_free(b); return; }
    add_nondet_ids(a, 2);
    add_nondet_ids(b, 2);

    GV_IdBitmap *ab = gv_id_bitmap_or(a, b);
    GV_IdBitmap *ba = gv_id_bitmap_or(b, a);
    if (ab && ba) {
        for (uint64_t id = 0; id < ID_BOUND; id++) {
            int in_a  = gv_id_bitmap_contains(a, id);
            int in_b  = gv_id_bitmap_contains(b, id);
            assert(gv_id_bitmap_contains(ab, id) == (in_a || in_b));
            assert(gv_id_bitmap_contains(ab, id) == gv_id_bitmap_contains(ba, id));
        }
    }
    gv_id_bitmap_free(ab); gv_id_bitmap_free(ba);
    gv_id_bitmap_free(a);  gv_id_bitmap_free(b);
}

static void check_add_remove(void) {
    GV_IdBitmap *b = gv_id_bitmap_create();
    if (!b) return;
    uint64_t id = NONDET_U64() % ID_BOUND;

    gv_id_bitmap_add(b, id);
    assert(gv_id_bitmap_contains(b, id) == 1);
    gv_id_bitmap_add(b, id);
    assert(gv_id_bitmap_contains(b, id) == 1);
    gv_id_bitmap_remove(b, id);
    assert(gv_id_bitmap_contains(b, id) == 0);
    gv_id_bitmap_remove(b, id);
    assert(gv_id_bitmap_contains(b, id) == 0);

    gv_id_bitmap_free(b);
}

static void check_clone(void) {
    GV_IdBitmap *a = gv_id_bitmap_create();
    if (!a) return;
    add_nondet_ids(a, 2);
    GV_IdBitmap *c = gv_id_bitmap_clone(a);
    if (c) {
        for (uint64_t id = 0; id < ID_BOUND; id++)
            assert(gv_id_bitmap_contains(a, id) == gv_id_bitmap_contains(c, id));
    }
    gv_id_bitmap_free(c);
    gv_id_bitmap_free(a);
}

static void check_serialize_roundtrip(void) {
    GV_IdBitmap *a = gv_id_bitmap_create();
    if (!a) return;
    add_nondet_ids(a, 2);

    uint8_t *buf = NULL; size_t len = 0;
    if (gv_id_bitmap_serialize(a, &buf, &len) == 0 && buf) {
        GV_IdBitmap *b = gv_id_bitmap_deserialize(buf, len);
        if (b) {
            for (uint64_t id = 0; id < ID_BOUND; id++)
                assert(gv_id_bitmap_contains(a, id) == gv_id_bitmap_contains(b, id));
            gv_id_bitmap_free(b);
        }
        gv_free(buf);
    }
    gv_id_bitmap_free(a);
}

int main(void) {
    check_add_remove();
    check_and_laws();
    check_or_laws();
    check_clone();
    check_serialize_roundtrip();
    return 0;
}
