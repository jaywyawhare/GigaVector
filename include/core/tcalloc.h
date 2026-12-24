#ifndef GV_TCALLOC_H
#define GV_TCALLOC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Allocate @p size bytes (16-byte aligned); returns NULL on size 0 or OOM. */
void *gv_tc_malloc(size_t size);

/** Allocate @p nmemb*@p size zeroed bytes; returns NULL on overflow or OOM. */
void *gv_tc_calloc(size_t nmemb, size_t size);

/** Resize @p ptr to @p size bytes, preserving contents; NULL ptr acts as malloc. */
void *gv_tc_realloc(void *ptr, size_t size);

/** Free a pointer returned by gv_tc_malloc/calloc/realloc; NULL is a no-op. */
void gv_tc_free(void *ptr);

/** Usable bytes backing @p ptr (its size class or large payload), 0 for NULL. */
size_t gv_tc_usable_size(void *ptr);

/** 1 if the custom allocator is active, 0 if routing to libc (sanitizer/env). */
int gv_tc_active(void);

/** Unmap fully-idle small slabs and cached large spans; returns the bytes released. */
size_t gv_tc_release(void);

/**
 * Enable (@p on != 0) or disable the custom allocator at runtime, overriding the
 * GV_ALLOC default. Safe to flip after allocations: foreign pointers are routed
 * back to libc by the ownership registry. No-op under sanitizer builds.
 */
void gv_tc_set_enabled(int on);

#ifdef __cplusplus
}
#endif

#endif /* GV_TCALLOC_H */
