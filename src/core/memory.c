#include "core/memory.h"

#include <stdlib.h>
#include <string.h>

#include "core/tcalloc.h"

#ifdef _WIN32
#include <windows.h>

/** @brief Keep the DLL mapped until the process ends: pool threads and thread-exit handlers run its code after an unload. */
__attribute__((constructor)) static void gv_pin_module(void) {
    HMODULE self;
    (void)GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, (LPCSTR)(void *)&gv_pin_module, &self);
}
#endif

#ifdef GV_PROFILE_ALLOC

static size_t   s_live_bytes;
static size_t   s_peak_bytes;
static size_t   s_total_bytes;
static uint64_t s_alloc_count;
static uint64_t s_free_count;
static uint64_t s_realloc_count;

static inline size_t gv_block_size(void *p) {
    return gv_tc_usable_size(p);
}

static inline void gv_acct_add(size_t bytes) {
    __atomic_add_fetch(&s_total_bytes, bytes, __ATOMIC_RELAXED);
    size_t live = __atomic_add_fetch(&s_live_bytes, bytes, __ATOMIC_RELAXED);
    size_t peak = __atomic_load_n(&s_peak_bytes, __ATOMIC_RELAXED);
    while (live > peak &&
           !__atomic_compare_exchange_n(&s_peak_bytes, &peak, live, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}
static inline void gv_acct_sub(size_t bytes) {
    __atomic_sub_fetch(&s_live_bytes, bytes, __ATOMIC_RELAXED);
}

void gv_alloc_stats(GV_AllocStats *out) {
    if (!out) return;
    out->live_bytes    = __atomic_load_n(&s_live_bytes, __ATOMIC_RELAXED);
    out->peak_bytes    = __atomic_load_n(&s_peak_bytes, __ATOMIC_RELAXED);
    out->total_bytes   = __atomic_load_n(&s_total_bytes, __ATOMIC_RELAXED);
    out->alloc_count   = __atomic_load_n(&s_alloc_count, __ATOMIC_RELAXED);
    out->free_count    = __atomic_load_n(&s_free_count, __ATOMIC_RELAXED);
    out->realloc_count = __atomic_load_n(&s_realloc_count, __ATOMIC_RELAXED);
}
int gv_alloc_stats_enabled(void) { return 1; }
#else
void gv_alloc_stats(GV_AllocStats *out) {
    if (out) memset(out, 0, sizeof(*out));
}
int gv_alloc_stats_enabled(void) { return 0; }
#endif /* GV_PROFILE_ALLOC */

long gv_alloc_fail_after = -1;
long gv_alloc_fail_count = 0;

void gv_alloc_set_fail_after(long n) {
    __atomic_store_n(&gv_alloc_fail_count, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&gv_alloc_fail_after, n, __ATOMIC_RELAXED);
}

void gv_alloc_reset_fail(void) {
    gv_alloc_set_fail_after(-1);
}

static _Thread_local uint64_t t_failures;

uint64_t gv_alloc_failures(void) { return t_failures; }

/** @brief Count a failed allocation of this thread; gives NULL. */
static void *alloc_failed(void) {
    t_failures++;
    return NULL;
}

static int gv_alloc_should_fail(void) {
    long after = __atomic_load_n(&gv_alloc_fail_after, __ATOMIC_RELAXED);
    if (after < 0) {
        return 0;
    }
    long idx = __atomic_fetch_add(&gv_alloc_fail_count, 1, __ATOMIC_RELAXED);
    if (idx == after) {
        __atomic_store_n(&gv_alloc_fail_after, -1, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}

void *gv_alloc(size_t size) {
    if (size == 0) {
        return NULL;
    }
    if (gv_alloc_should_fail()) {
        return alloc_failed();
    }
    void *p = gv_tc_malloc(size);
#ifdef GV_PROFILE_ALLOC
    if (p) {
        __atomic_add_fetch(&s_alloc_count, 1, __ATOMIC_RELAXED);
        gv_acct_add(gv_block_size(p));
    }
#endif
    return p ? p : alloc_failed();
}

void *gv_calloc(size_t nmemb, size_t size) {
    if (nmemb == 0 || size == 0) {
        return NULL;
    }
    if (nmemb > SIZE_MAX / size) {
        return alloc_failed();
    }
    if (gv_alloc_should_fail()) {
        return alloc_failed();
    }
    void *p = gv_tc_calloc(nmemb, size);
#ifdef GV_PROFILE_ALLOC
    if (p) {
        __atomic_add_fetch(&s_alloc_count, 1, __ATOMIC_RELAXED);
        gv_acct_add(gv_block_size(p));
    }
#endif
    return p ? p : alloc_failed();
}

void *gv_realloc(void *ptr, size_t size) {
    if (size == 0) {
        gv_free(ptr);
        return NULL;
    }
    if (gv_alloc_should_fail()) {
        return alloc_failed();
    }
#ifdef GV_PROFILE_ALLOC
    size_t old_sz = gv_block_size(ptr);
    void *p = gv_tc_realloc(ptr, size);
    if (p) {
        __atomic_add_fetch(&s_realloc_count, 1, __ATOMIC_RELAXED);
        size_t new_sz = gv_block_size(p);
        if (new_sz >= old_sz) gv_acct_add(new_sz - old_sz);
        else                  gv_acct_sub(old_sz - new_sz);
    }
    return p ? p : alloc_failed();
#else
    void *p = gv_tc_realloc(ptr, size);
    return p ? p : alloc_failed();
#endif
}

void gv_free(void *ptr) {
#ifdef GV_PROFILE_ALLOC
    if (ptr) {
        __atomic_add_fetch(&s_free_count, 1, __ATOMIC_RELAXED);
        gv_acct_sub(gv_block_size(ptr));
    }
#endif
    gv_tc_free(ptr);
}

size_t gv_release(void) {
    return gv_tc_release();
}

char *gv_strdup(const char *s) {
    if (s == NULL) {
        return NULL;
    }
    size_t len = strlen(s) + 1;
    char *copy = (char *)gv_alloc(len);
    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, s, len);
    return copy;
}

/** Release memory that libc itself allocated (getline buffers, realpath, ...). */
void gv_libc_free(void *ptr) {
    free(ptr);
}

/** Grow a libc-owned buffer, for shims that emulate a libc allocating function. */
void *gv_libc_realloc(void *ptr, size_t size) {
    return realloc(ptr, size);
}

void *gv_aligned_alloc(size_t size, size_t alignment) {
    if (size == 0) {
        return NULL;
    }
    if (alignment < 16) {
        alignment = 16;
    }
    if ((alignment & (alignment - 1)) != 0) {
        return NULL;
    }
    size_t slack = alignment > 16 ? alignment : 16;
    if (size > SIZE_MAX - slack - 16) {
        return NULL;
    }
    void *base = gv_alloc(size + slack + 16);
    if (base == NULL) {
        return NULL;
    }
    uintptr_t user = ((uintptr_t)base + 16 + (alignment - 1)) & ~(uintptr_t)(alignment - 1);
    ((void **)user)[-1] = base;
    ((size_t *)user)[-2] = size;
    return (void *)user;
}

void *gv_aligned_realloc(void *ptr, size_t size, size_t alignment) {
    if (ptr == NULL) {
        return gv_aligned_alloc(size, alignment);
    }
    if (size == 0) {
        gv_aligned_free(ptr);
        return NULL;
    }
    size_t old = ((size_t *)ptr)[-2];
    if (size <= old) {
        return ptr;
    }
    void *next = gv_aligned_alloc(size, alignment);
    if (next == NULL) {
        return NULL;
    }
    memcpy(next, ptr, old < size ? old : size);
    gv_aligned_free(ptr);
    return next;
}

void gv_aligned_free(void *ptr) {
    if (ptr == NULL) {
        return;
    }
    gv_free(((void **)ptr)[-1]);
}

void gv_memory_init(GV_Memory *mem) {
    if (mem == NULL) {
        return;
    }
    memset(mem, 0, sizeof(*mem));
}

void gv_memory_fini(GV_Memory *mem) {
    if (mem == NULL) {
        return;
    }
    memset(mem, 0, sizeof(*mem));
}
