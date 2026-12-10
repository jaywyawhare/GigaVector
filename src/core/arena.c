#include "core/arena.h"
#include "core/memory.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifndef GV_ARENA_DEFAULT_ALIGN
#define GV_ARENA_DEFAULT_ALIGN 16u
#endif

typedef struct GV_ArenaBlock {
    struct GV_ArenaBlock *prev;
    size_t capacity;
    uint8_t data[];
} GV_ArenaBlock;

/** @brief Allocate one heap block with @p capacity data bytes; NULL on overflow or OOM. */
static GV_ArenaBlock *arena_block_new(size_t capacity, GV_ArenaBlock *prev) {
    if (capacity > SIZE_MAX - sizeof(GV_ArenaBlock)) {
        return NULL;
    }
    GV_ArenaBlock *b = (GV_ArenaBlock *)gv_alloc(sizeof(GV_ArenaBlock) + capacity);
    if (b == NULL) {
        return NULL;
    }
    b->prev = prev;
    b->capacity = capacity;
    return b;
}

/** @brief Free every heap block in the chain starting at @p b. */
static void arena_free_chain(GV_ArenaBlock *b) {
    while (b != NULL) {
        GV_ArenaBlock *prev = b->prev;
        gv_free(b);
        b = prev;
    }
}

/** @brief Offset in the current block where an @p alignment-aligned object starts; SIZE_MAX on overflow. */
static size_t arena_aligned_start(const GV_Arena *arena, size_t alignment) {
    uintptr_t cur = (uintptr_t)arena->base + arena->offset;
    if (cur < (uintptr_t)arena->base || cur > UINTPTR_MAX - (alignment - 1)) {
        return SIZE_MAX;
    }
    uintptr_t aligned = (cur + (alignment - 1)) & ~(uintptr_t)(alignment - 1);
    return arena->offset + (size_t)(aligned - cur);
}

/** @brief Start a fresh block with room for @p need bytes at @p alignment; earlier blocks stay valid. */
static int arena_grow(GV_Arena *arena, size_t need, size_t alignment) {
    if ((arena->flags & GV_ARENA_OWN_HEAP) == 0 || (arena->flags & GV_ARENA_STATIC) != 0) {
        return -1;
    }
    if (need > SIZE_MAX - alignment) {
        return -1;
    }
    size_t min_cap = need + alignment;
    if (min_cap > (size_t)PTRDIFF_MAX - sizeof(GV_ArenaBlock)) {
        return -1;
    }
    size_t new_cap = arena->capacity > 0 ? arena->capacity : 4096;
    while (new_cap < min_cap) {
        if (new_cap > ((size_t)PTRDIFF_MAX - sizeof(GV_ArenaBlock)) / 2) {
            new_cap = min_cap;
            break;
        }
        new_cap *= 2;
    }

    GV_ArenaBlock *b = arena_block_new(new_cap, (GV_ArenaBlock *)arena->head);
    if (b == NULL) {
        return -1;
    }
    arena->retired_used += arena->offset;
    arena->retired_capacity += arena->capacity;
    arena->head = b;
    arena->base = b->data;
    arena->capacity = new_cap;
    arena->offset = 0;
    return 0;
}

int gv_arena_reserve(GV_Arena *arena, size_t total_bytes) {
    if (arena == NULL || arena->base == NULL) {
        return -1;
    }
    size_t used = gv_arena_used(arena);
    if (total_bytes <= used) {
        return 0;
    }
    size_t want = total_bytes - used;
    if (arena->capacity - arena->offset >= want) {
        return 0;
    }
    return arena_grow(arena, want, GV_ARENA_DEFAULT_ALIGN);
}

int gv_arena_init(GV_Arena *arena, size_t initial_capacity) {
    if (arena == NULL) {
        return -1;
    }
    memset(arena, 0, sizeof(*arena));
    if (initial_capacity == 0) {
        initial_capacity = 4096;
    }
    GV_ArenaBlock *b = arena_block_new(initial_capacity, NULL);
    if (b == NULL) {
        return -1;
    }
    arena->head = b;
    arena->base = b->data;
    arena->capacity = initial_capacity;
    arena->flags = GV_ARENA_OWN_HEAP;
    return 0;
}

int gv_arena_init_static(GV_Arena *arena, void *backing, size_t capacity) {
    if (arena == NULL || backing == NULL || capacity == 0) {
        return -1;
    }
    memset(arena, 0, sizeof(*arena));
    arena->base = (uint8_t *)backing;
    arena->capacity = capacity;
    arena->flags = GV_ARENA_STATIC;
    return 0;
}

void gv_arena_reset(GV_Arena *arena) {
    if (arena == NULL) {
        return;
    }
    GV_ArenaBlock *head = (GV_ArenaBlock *)arena->head;
    if (head != NULL && head->prev != NULL) {
        size_t total = arena->retired_capacity + arena->capacity;
        GV_ArenaBlock *one = arena_block_new(total, NULL);
        if (one != NULL) {
            arena_free_chain(head);
            head = one;
        } else {
            arena_free_chain(head->prev);
            head->prev = NULL;
        }
        arena->head = head;
        arena->base = head->data;
        arena->capacity = head->capacity;
    }
    arena->offset = 0;
    arena->retired_used = 0;
    arena->retired_capacity = 0;
}

void gv_arena_fini(GV_Arena *arena) {
    if (arena == NULL) {
        return;
    }
    arena_free_chain((GV_ArenaBlock *)arena->head);
    memset(arena, 0, sizeof(*arena));
}

void *gv_arena_alloc(GV_Arena *arena, size_t size, size_t alignment) {
    if (arena == NULL || size == 0 || arena->base == NULL) {
        return NULL;
    }
    if (alignment == 0) {
        alignment = GV_ARENA_DEFAULT_ALIGN;
    }
    if ((alignment & (alignment - 1)) != 0) {
        return NULL;
    }

    size_t start = arena_aligned_start(arena, alignment);
    if (start == SIZE_MAX || start > arena->capacity || size > arena->capacity - start) {
        if (arena_grow(arena, size, alignment) != 0) {
            return NULL;
        }
        start = arena_aligned_start(arena, alignment);
        if (start == SIZE_MAX || start > arena->capacity || size > arena->capacity - start) {
            return NULL;
        }
    }

    void *ptr = arena->base + start;
    arena->offset = start + size;
    return ptr;
}

void *gv_arena_calloc(GV_Arena *arena, size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) {
        return NULL;
    }
    size_t total = nmemb * size;
    void *ptr = gv_arena_alloc(arena, total, GV_ARENA_DEFAULT_ALIGN);
    if (ptr != NULL) {
        memset(ptr, 0, total);
    }
    return ptr;
}

char *gv_arena_strdup(GV_Arena *arena, const char *s) {
    if (s == NULL) {
        return NULL;
    }
    size_t len = strlen(s);
    char *out = (char *)gv_arena_alloc(arena, len + 1, 1);
    if (out == NULL) {
        return NULL;
    }
    memcpy(out, s, len + 1);
    return out;
}

size_t gv_arena_used(const GV_Arena *arena) {
    return arena == NULL ? 0 : arena->retired_used + arena->offset;
}

size_t gv_arena_capacity(const GV_Arena *arena) {
    return arena == NULL ? 0 : arena->retired_capacity + arena->capacity;
}
