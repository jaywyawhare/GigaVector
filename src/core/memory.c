#include "core/memory.h"

#include <stdlib.h>
#include <string.h>

#include "core/tcalloc.h"

/* ---- Allocation accounting (see include/core/memory.h) ------------------- */
#ifdef GV_PROFILE_ALLOC

static size_t   s_live_bytes;
static size_t   s_peak_bytes;
static size_t   s_total_bytes;
static uint64_t s_alloc_count;
static uint64_t s_free_count;
static uint64_t s_realloc_count;

/* usable block size, or 0 for NULL — the real cost the allocator reserved
 * (size class / large payload for gv_tcalloc, malloc_usable_size under libc). */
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
        /* peak reloaded into `peak`; retry until we win or someone set higher */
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

/* Test-only allocation-failure injection (see include/core/memory.h contract).
 * Disabled by default (fail_after < 0), so normal builds pay one predictable
 * compare per allocation. fail_after = index of the allocation to fail (0 = the
 * next one), < 0 when disarmed. Not thread-synchronised - tests drive it single-
 * threaded. */
long gv_alloc_fail_after = -1;
long gv_alloc_fail_count = 0;

void gv_alloc_set_fail_after(long n) {
    gv_alloc_fail_after = n;
    gv_alloc_fail_count = 0;
}

void gv_alloc_reset_fail(void) {
    gv_alloc_fail_after = -1;
    gv_alloc_fail_count = 0;
}

/* Returns 1 if this allocation should be failed (and disarms injection). */
static int gv_alloc_should_fail(void) {
    if (gv_alloc_fail_after < 0) {
        return 0; /* disabled: single predictable branch, zero behaviour change */
    }
    long idx = gv_alloc_fail_count++;
    if (idx == gv_alloc_fail_after) {
        gv_alloc_fail_after = -1; /* fire exactly once, then disarm */
        return 1;
    }
    return 0;
}

void *gv_alloc(size_t size) {
    if (size == 0) {
        return NULL;
    }
    if (gv_alloc_should_fail()) {
        return NULL;
    }
    void *p = gv_tc_malloc(size);
#ifdef GV_PROFILE_ALLOC
    if (p) {
        __atomic_add_fetch(&s_alloc_count, 1, __ATOMIC_RELAXED);
        gv_acct_add(gv_block_size(p));
    }
#endif
    return p;
}

void *gv_calloc(size_t nmemb, size_t size) {
    if (nmemb == 0 || size == 0) {
        return NULL;
    }
    if (nmemb > SIZE_MAX / size) {
        return NULL;
    }
    if (gv_alloc_should_fail()) {
        return NULL;
    }
    void *p = gv_tc_calloc(nmemb, size);
#ifdef GV_PROFILE_ALLOC
    if (p) {
        __atomic_add_fetch(&s_alloc_count, 1, __ATOMIC_RELAXED);
        gv_acct_add(gv_block_size(p));
    }
#endif
    return p;
}

void *gv_realloc(void *ptr, size_t size) {
    if (size == 0) {
        gv_free(ptr);
        return NULL;
    }
    if (gv_alloc_should_fail()) {
        return NULL;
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
    return p;
#else
    return gv_tc_realloc(ptr, size);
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

/* Aligned allocations carry a 16-byte prefix just before the returned pointer:
 * the base gv_alloc block to free, and the requested size (for aligned realloc).
 * 16 bytes keeps the prefix itself aligned for any alignment >= 16. */
void *gv_aligned_alloc(size_t size, size_t alignment) {
    if (size == 0) {
        return NULL;
    }
    if (alignment < 16) {
        alignment = 16;
    }
    if ((alignment & (alignment - 1)) != 0) {
        return NULL; /* alignment must be a power of two */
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
        return ptr; /* already large enough and still aligned */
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
