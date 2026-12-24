#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <stdint.h>
#include "core/arena.h"

#if defined(__CPROVER__) || defined(__CPROVER)
uint64_t nondet_u64(void);
float    nondet_float(void);
size_t   nondet_size(void);
unsigned char nondet_uchar(void);
#  define ASSUME(c) __CPROVER_assume(c)
#else
static uint64_t g_seed = 0x9E3779B97F4A7C15ULL;
static uint64_t nondet_u64(void) {
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
    return g_seed;
}
static float nondet_float(void) {
    return (float)((int)(nondet_u64() % 2000) - 1000) / 100.0f;
}
static size_t nondet_size(void) { return (size_t)(nondet_u64() % 8); }
static unsigned char nondet_uchar(void) { return (unsigned char)(nondet_u64() & 0xFF); }
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
#endif

#define BACKING 256

int main(void) {
    unsigned char backing[BACKING];
    GV_Arena arena;
    if (gv_arena_init_static(&arena, backing, BACKING) != 0) return 0;

    size_t s1 = nondet_size();
    size_t s2 = nondet_size();
    ASSUME(s1 <= 32 && s2 <= 32);

    size_t al1 = 1u << (nondet_u64() % 5);
    size_t al2 = 1u << (nondet_u64() % 5);

    unsigned char *p1 = (unsigned char *)gv_arena_alloc(&arena, s1, al1);
    unsigned char *p2 = (unsigned char *)gv_arena_alloc(&arena, s2, al2);

    if (p1) {
        assert(((uintptr_t)p1 % al1) == 0);
        assert(p1 >= backing);
        assert(p1 + s1 <= backing + BACKING);
    }
    if (p2) {
        assert(((uintptr_t)p2 % al2) == 0);
        assert(p2 >= backing);
        assert(p2 + s2 <= backing + BACKING);
    }
    if (p1 && p2 && s1 > 0 && s2 > 0)
        assert(p1 + s1 <= p2 || p2 + s2 <= p1);

    assert(gv_arena_used(&arena) <= gv_arena_capacity(&arena));

    gv_arena_reset(&arena);
    assert(gv_arena_used(&arena) == 0);

    void *huge = gv_arena_alloc(&arena, SIZE_MAX / 2, 8);
    assert(huge == NULL);

    gv_arena_fini(&arena);
    return 0;
}
