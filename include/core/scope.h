#ifndef GV_SCOPE_H
#define GV_SCOPE_H

#include <stddef.h>
#include <stdio.h>

#include "core/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_OWN_BORROW = 0,
    GV_OWN_ARENA  = 1,
    GV_OWN_HEAP   = 2
} GV_OwnKind;

typedef struct GV_Bytes {
    void      *data;
    size_t     len;
    GV_OwnKind kind;
    GV_Arena  *arena;
} GV_Bytes;

void     gv_bytes_release(GV_Bytes *bytes);
GV_Bytes gv_bytes_from_arena(GV_Arena *arena, void *data, size_t len);
GV_Bytes gv_bytes_copy_heap(const void *data, size_t len);

#ifndef GV_TLS_ARENA_BYTES
#define GV_TLS_ARENA_BYTES (256u * 1024u)
#endif

GV_Arena *gv_tls_arena(void);
/** @brief Drop every TLS arena allocation on this thread; prefer mark/rewind inside library code. */
void      gv_tls_arena_reset(void);
/** @brief Current TLS arena position; pass to gv_tls_arena_rewind to free only what was allocated after it. */
size_t    gv_tls_arena_mark(void);
/** @brief Rewind the TLS arena to @p mark, keeping allocations made before the mark valid (no-op if already below it). */
void      gv_tls_arena_rewind(size_t mark);
void     *gv_tls_alloc(size_t size, size_t alignment);
void     *gv_tls_calloc(size_t nmemb, size_t size);
void     *gv_tls_alloc_or_heap(size_t size, size_t alignment, int *on_heap);
void     *gv_tls_calloc_or_heap(size_t nmemb, size_t size, int *on_heap);
void      gv_tls_free_or_heap(void *ptr, int on_heap);

/*
 * On GCC/Clang the arena carries __attribute__((cleanup)), so it is finalized
 * even when the block is left early via return/break/goto (see
 * test_early_return_unwinds). The control pointer drives a single iteration; the
 * cleanup - not the loop increment - performs finalization to avoid double-fini.
 * MSVC lacks cleanup attributes and falls back to the loop-increment form, which
 * only finalizes on normal block exit.
 */
#if defined(__GNUC__) || defined(__clang__)
#define GV_WITH_ARENA(arena, cap)                                              \
    for (GV_Arena arena __attribute__((cleanup(gv_arena_fini))),               \
             *_gv_scope_##arena =                                              \
                 (GV_Arena *)((gv_arena_init(&(arena), (cap)), (void *)1));    \
         _gv_scope_##arena;                                                    \
         _gv_scope_##arena = NULL)

#define GV_WITH_ARENA_STATIC(arena, backing, cap)                              \
    for (GV_Arena arena __attribute__((cleanup(gv_arena_reset))),              \
             *_gv_scope_##arena =                                              \
                 (GV_Arena *)((gv_arena_init_static(&(arena), (backing), (cap)),\
                               (void *)1));                                    \
         _gv_scope_##arena;                                                    \
         _gv_scope_##arena = NULL)
#else
#define GV_WITH_ARENA(arena, cap)                                              \
    for (GV_Arena arena, *_gv_scope_##arena =                                   \
            (GV_Arena *)((gv_arena_init(&(arena), (cap)), (void *)1));         \
         _gv_scope_##arena;                                                    \
         gv_arena_fini(&(arena)), _gv_scope_##arena = NULL)

#define GV_WITH_ARENA_STATIC(arena, backing, cap)                              \
    for (GV_Arena arena, *_gv_scope_##arena =                                   \
            (GV_Arena *)((gv_arena_init_static(&(arena), (backing), (cap)),     \
                          (void *)1));                                         \
         _gv_scope_##arena;                                                    \
         gv_arena_reset(&(arena)), _gv_scope_##arena = NULL)
#endif

#define GV_WITH_FILE(fp, path, mode)                                           \
    for (FILE *fp = fopen((path), (mode)), *_gv_file_done = (FILE *)1;         \
         _gv_file_done;                                                        \
         (fp != NULL ? (void)fclose(fp) : (void)0), fp = NULL,                \
         _gv_file_done = NULL)

typedef struct GV_SearchOverride {
    size_t ef_search;
    size_t nprobe;
} GV_SearchOverride;

/** @brief Install @p next as this thread's override and return the previous one for gv_search_override_restore. */
GV_SearchOverride gv_search_override_set(GV_SearchOverride next);
/** @brief Reinstate an override returned by gv_search_override_set. */
void gv_search_override_restore(GV_SearchOverride prev);
/** @brief This thread's efSearch override, 0 when none. */
size_t gv_search_override_ef(void);
/** @brief This thread's nprobe override, 0 when none. */
size_t gv_search_override_nprobe(void);

#ifdef __cplusplus
}
#endif

#endif /* GV_SCOPE_H */
