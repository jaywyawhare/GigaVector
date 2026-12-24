#ifndef GV_MEMORY_H
#define GV_MEMORY_H

#include <stddef.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>

#if !defined(__GNUC__) && !defined(__clang__)
#error "GigaVector requires a GCC/Clang-compatible compiler (needs __builtin_* overflow and bit intrinsics). MinGW-w64 GCC is the supported Windows toolchain; MSVC is not supported."
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Memory {
    size_t live_bytes;  /**< Usable bytes held through gv_db_alloc. */
    size_t live_allocs; /**< Blocks held through gv_db_alloc. */
} GV_Memory;

void gv_memory_init(GV_Memory *mem);
void gv_memory_fini(GV_Memory *mem);

void gv_alloc_set_fail_after(long n);
void gv_alloc_reset_fail(void);

/** @brief Allocations that failed on the calling thread so far, so a long computation can check once whether any did. */
uint64_t gv_alloc_failures(void);

typedef struct GV_AllocStats {
    size_t   live_bytes;   /**< currently-allocated bytes (usable size) */
    size_t   peak_bytes;   /**< high-water mark of live_bytes */
    size_t   total_bytes;  /**< cumulative bytes ever allocated */
    uint64_t alloc_count;  /**< gv_alloc + gv_calloc calls that returned non-NULL */
    uint64_t free_count;   /**< gv_free calls on non-NULL */
    uint64_t realloc_count;/**< gv_realloc calls that returned non-NULL */
} GV_AllocStats;

void gv_alloc_stats(GV_AllocStats *out);
int  gv_alloc_stats_enabled(void); /**< 1 if built with -DGV_PROFILE_ALLOC */

void *gv_alloc(size_t size);
void *gv_calloc(size_t nmemb, size_t size);
void *gv_realloc(void *ptr, size_t size);
void  gv_free(void *ptr);
char *gv_strdup(const char *s);
void  gv_libc_free(void *ptr);
void *gv_libc_realloc(void *ptr, size_t size);

/**
 * Return fully-idle allocator slabs to the OS; returns the bytes released.
 * Call at an idle checkpoint (e.g. after vacuum/compaction) to shed the peak
 * RSS a churn-heavy burst left behind. No-op on the libc path. See gv_tc_release.
 */
size_t gv_release(void);

/** @brief Make the array whose pointer is at @p arr hold one more element; one with cap 0 is borrowed and gets copied. 0 or -1. */
static inline int gv_array_reserve(void *arr, size_t size, size_t count, size_t *cap) {
    if (count < *cap) return 0;
    size_t new_cap = *cap ? *cap * 2 : 4;
    while (new_cap <= count) new_cap *= 2;
    void *old, *grown;
    memcpy(&old, arr, sizeof(old));
    grown = *cap ? gv_realloc(old, new_cap * size) : gv_alloc(new_cap * size);
    if (!grown) return -1;
    if (*cap == 0 && count > 0) memcpy(grown, old, count * size);
    memcpy(arr, &grown, sizeof(grown));
    *cap = new_cap;
    return 0;
}

void *gv_aligned_alloc(size_t size, size_t alignment);
void *gv_aligned_realloc(void *ptr, size_t size, size_t alignment);
void  gv_aligned_free(void *ptr);

struct GV_Database;

void *gv_pool_alloc(struct GV_Database *db, size_t size);
void *gv_pool_calloc(struct GV_Database *db, size_t nmemb, size_t size);
void *gv_pool_realloc(struct GV_Database *db, void *ptr, size_t size);
void  gv_pool_free(struct GV_Database *db, void *ptr);

void *gv_db_alloc(struct GV_Database *db, size_t size);
void *gv_db_calloc(struct GV_Database *db, size_t nmemb, size_t size);
void *gv_db_realloc(struct GV_Database *db, void *ptr, size_t size);
void  gv_db_free(struct GV_Database *db, void *ptr);

#ifdef __cplusplus
}
#endif

#endif /* GV_MEMORY_H */
