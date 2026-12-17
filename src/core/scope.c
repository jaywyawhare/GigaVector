#include "core/scope.h"
#include "core/memory.h"

#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <pthread.h>
#include "core/utils.h"

static void gv_tls_arena_key_destroy(void *value) {
    GV_Arena *arena = (GV_Arena *)value;
    if (arena == NULL) {
        return;
    }
    gv_arena_fini(arena);
    gv_free(arena);
}

GV_TLS_KEY_DEFINE(gv_tls_arena_key, gv_tls_arena_once, gv_tls_arena_key_create, gv_tls_arena_key_destroy)

/* Frees the calling thread's TLS arena.  Registered via atexit() so it runs
   before LSan's own atexit check (LIFO order: atexit runs after main returns
   but before shared-library unload, while __attribute__((destructor)) on a
   shared library runs during unload - after LSan). */
static void gv_tls_scope_atexit(void) {
    GV_TLS_KEY_ENSURE(gv_tls_arena_once, gv_tls_arena_key_create);
    GV_Arena *arena = (GV_Arena *)pthread_getspecific(gv_tls_arena_key);
    if (arena != NULL) {
        pthread_setspecific(gv_tls_arena_key, NULL);
        gv_arena_fini(arena);
        gv_free(arena);
    }
}

static pthread_once_t gv_tls_atexit_once = PTHREAD_ONCE_INIT;
static void gv_tls_register_atexit(void) { atexit(gv_tls_scope_atexit); }

GV_Arena *gv_tls_arena(void) {
    GV_TLS_KEY_ENSURE(gv_tls_arena_once, gv_tls_arena_key_create);
    GV_Arena *arena = (GV_Arena *)pthread_getspecific(gv_tls_arena_key);
    if (arena != NULL) {
        return arena;
    }

    arena = (GV_Arena *)gv_alloc(sizeof(GV_Arena));
    if (arena == NULL) {
        return NULL;
    }
    if (gv_arena_init(arena, GV_TLS_ARENA_BYTES) != 0) {
        gv_free(arena);
        return NULL;
    }
    /* Single fixed block: keeps per-thread memory bounded and makes mark/rewind a plain offset; oversized requests fall back to heap. */
    arena->flags |= GV_ARENA_STATIC;
    pthread_setspecific(gv_tls_arena_key, arena);
    pthread_once(&gv_tls_atexit_once, gv_tls_register_atexit);
    return arena;
}

void gv_tls_arena_reset(void) {
    GV_TLS_KEY_ENSURE(gv_tls_arena_once, gv_tls_arena_key_create);
    GV_Arena *arena = (GV_Arena *)pthread_getspecific(gv_tls_arena_key);
    if (arena != NULL) {
        gv_arena_reset(arena);
    }
}

void *gv_tls_alloc(size_t size, size_t alignment) {
    GV_Arena *arena = gv_tls_arena();
    if (arena == NULL) {
        return NULL;
    }
    return gv_arena_alloc(arena, size, alignment);
}

void *gv_tls_calloc(size_t nmemb, size_t size) {
    GV_Arena *arena = gv_tls_arena();
    if (arena == NULL) {
        return NULL;
    }
    return gv_arena_calloc(arena, nmemb, size);
}

void *gv_tls_alloc_or_heap(size_t size, size_t alignment, int *on_heap) {
    void *ptr = gv_tls_alloc(size, alignment);
    if (ptr != NULL) {
        if (on_heap != NULL) {
            *on_heap = 0;
        }
        return ptr;
    }
    ptr = gv_alloc(size);
    if (on_heap != NULL) {
        *on_heap = ptr != NULL ? 1 : 0;
    }
    return ptr;
}

void *gv_tls_calloc_or_heap(size_t nmemb, size_t size, int *on_heap) {
    void *ptr = gv_tls_calloc(nmemb, size);
    if (ptr != NULL) {
        if (on_heap != NULL) {
            *on_heap = 0;
        }
        return ptr;
    }
    ptr = gv_calloc(nmemb, size);
    if (on_heap != NULL) {
        *on_heap = ptr != NULL ? 1 : 0;
    }
    return ptr;
}

void gv_tls_free_or_heap(void *ptr, int on_heap) {
    if (on_heap && ptr != NULL) {
        gv_free(ptr);
    }
}
#else
#include <windows.h>

static DWORD gv_tls_arena_fls = FLS_OUT_OF_INDEXES;
static INIT_ONCE gv_tls_arena_once = INIT_ONCE_STATIC_INIT;

static VOID WINAPI gv_tls_arena_fls_destroy(PVOID value) {
    GV_Arena *arena = (GV_Arena *)value;
    if (arena == NULL) {
        return;
    }
    gv_arena_fini(arena);
    gv_free(arena);
}

static BOOL CALLBACK gv_tls_arena_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    gv_tls_arena_fls = FlsAlloc(gv_tls_arena_fls_destroy);
    return gv_tls_arena_fls != FLS_OUT_OF_INDEXES;
}

GV_Arena *gv_tls_arena(void) {
    InitOnceExecuteOnce(&gv_tls_arena_once, gv_tls_arena_init_once, NULL, NULL);
    if (gv_tls_arena_fls == FLS_OUT_OF_INDEXES) {
        return NULL;
    }
    GV_Arena *arena = (GV_Arena *)FlsGetValue(gv_tls_arena_fls);
    if (arena != NULL) {
        return arena;
    }
    arena = (GV_Arena *)gv_alloc(sizeof(GV_Arena));
    if (arena == NULL) {
        return NULL;
    }
    if (gv_arena_init(arena, GV_TLS_ARENA_BYTES) != 0) {
        gv_free(arena);
        return NULL;
    }
    arena->flags |= GV_ARENA_STATIC;
    FlsSetValue(gv_tls_arena_fls, arena);
    return arena;
}

void gv_tls_arena_reset(void) {
    InitOnceExecuteOnce(&gv_tls_arena_once, gv_tls_arena_init_once, NULL, NULL);
    if (gv_tls_arena_fls == FLS_OUT_OF_INDEXES) {
        return;
    }
    GV_Arena *arena = (GV_Arena *)FlsGetValue(gv_tls_arena_fls);
    if (arena != NULL) {
        gv_arena_reset(arena);
    }
}

void *gv_tls_alloc(size_t size, size_t alignment) {
    GV_Arena *arena = gv_tls_arena();
    if (arena == NULL) {
        return NULL;
    }
    return gv_arena_alloc(arena, size, alignment);
}

void *gv_tls_calloc(size_t nmemb, size_t size) {
    GV_Arena *arena = gv_tls_arena();
    if (arena == NULL) {
        return NULL;
    }
    return gv_arena_calloc(arena, nmemb, size);
}

void *gv_tls_alloc_or_heap(size_t size, size_t alignment, int *on_heap) {
    void *ptr = gv_tls_alloc(size, alignment);
    if (ptr != NULL) {
        if (on_heap != NULL) {
            *on_heap = 0;
        }
        return ptr;
    }
    ptr = gv_alloc(size);
    if (on_heap != NULL) {
        *on_heap = ptr != NULL ? 1 : 0;
    }
    return ptr;
}

void *gv_tls_calloc_or_heap(size_t nmemb, size_t size, int *on_heap) {
    void *ptr = gv_tls_calloc(nmemb, size);
    if (ptr != NULL) {
        if (on_heap != NULL) {
            *on_heap = 0;
        }
        return ptr;
    }
    ptr = gv_calloc(nmemb, size);
    if (on_heap != NULL) {
        *on_heap = ptr != NULL ? 1 : 0;
    }
    return ptr;
}

void gv_tls_free_or_heap(void *ptr, int on_heap) {
    if (on_heap && ptr != NULL) {
        gv_free(ptr);
    }
}

#endif

/** @brief Current TLS arena position, to hand to gv_tls_arena_rewind. */
size_t gv_tls_arena_mark(void) {
    GV_Arena *arena = gv_tls_arena();
    return arena != NULL ? arena->offset : 0;
}

/** @brief Release TLS arena allocations made after @p mark; earlier ones stay valid. */
void gv_tls_arena_rewind(size_t mark) {
    GV_Arena *arena = gv_tls_arena();
    if (arena != NULL && mark <= arena->offset) {
        arena->offset = mark;
    }
}

void gv_bytes_release(GV_Bytes *bytes) {
    if (bytes == NULL) {
        return;
    }

    if (bytes->kind == GV_OWN_HEAP && bytes->data != NULL) {
        gv_free(bytes->data);
    }

    bytes->data = NULL;
    bytes->len = 0;
    bytes->kind = GV_OWN_BORROW;
    bytes->arena = NULL;
}

GV_Bytes gv_bytes_from_arena(GV_Arena *arena, void *data, size_t len) {
    GV_Bytes bytes;
    bytes.data = data;
    bytes.len = len;
    bytes.kind = GV_OWN_ARENA;
    bytes.arena = arena;
    return bytes;
}

GV_Bytes gv_bytes_copy_heap(const void *data, size_t len) {
    GV_Bytes bytes;
    bytes.data = NULL;
    bytes.len = 0;
    bytes.kind = GV_OWN_BORROW;
    bytes.arena = NULL;

    if (len == 0) {
        bytes.kind = GV_OWN_HEAP;
        return bytes;
    }
    if (data == NULL) {
        return bytes;
    }

    void *copy = gv_alloc(len);
    if (copy == NULL) {
        return bytes;
    }
    memcpy(copy, data, len);

    bytes.data = copy;
    bytes.len = len;
    bytes.kind = GV_OWN_HEAP;
    return bytes;
}

static _Thread_local GV_SearchOverride gv_tls_search_override;

GV_SearchOverride gv_search_override_set(GV_SearchOverride next) {
    GV_SearchOverride prev = gv_tls_search_override;
    gv_tls_search_override = next;
    return prev;
}

void gv_search_override_restore(GV_SearchOverride prev) {
    gv_tls_search_override = prev;
}

size_t gv_search_override_ef(void) {
    return gv_tls_search_override.ef_search;
}

size_t gv_search_override_nprobe(void) {
    return gv_tls_search_override.nprobe;
}
