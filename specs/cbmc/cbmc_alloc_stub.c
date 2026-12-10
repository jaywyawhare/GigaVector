/*
 * Allocator model for CBMC harnesses. List this file in CBMC-SOURCES instead of
 * src/core/memory.c, whose gv_tcalloc slab internals make harnesses intractable.
 * CBMC models malloc/free precisely, including the NULL path.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/config.h"
#include "core/memory.h"

void gv_memory_init(GV_Memory *mem) { memset(mem, 0, sizeof(*mem)); }
void gv_memory_fini(GV_Memory *mem) { (void)mem; }
void gv_alloc_set_fail_after(long n) { (void)n; }
void gv_alloc_reset_fail(void) {}
void gv_alloc_stats(GV_AllocStats *out) { if (out) memset(out, 0, sizeof(*out)); }
int gv_alloc_stats_enabled(void) { return 0; }
size_t gv_release(void) { return 0; }

unsigned int cpu_detect_features(void) { return GV_CPU_FEATURE_NONE; }

void *gv_alloc(size_t size) { return size ? malloc(size) : NULL; }

void *gv_calloc(size_t nmemb, size_t size) {
    if (nmemb == 0 || size == 0 || nmemb > SIZE_MAX / size) return NULL;
    return calloc(nmemb, size);
}

void *gv_realloc(void *ptr, size_t size) {
    if (size == 0) {
        free(ptr);
        return NULL;
    }
    return realloc(ptr, size);
}

void gv_free(void *ptr) { free(ptr); }
void gv_libc_free(void *ptr) { free(ptr); }
void *gv_libc_realloc(void *ptr, size_t size) { return realloc(ptr, size); }

char *gv_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

void *gv_aligned_alloc(size_t size, size_t alignment) { (void)alignment; return gv_alloc(size); }
void *gv_aligned_realloc(void *ptr, size_t size, size_t alignment) { (void)alignment; return gv_realloc(ptr, size); }
void gv_aligned_free(void *ptr) { free(ptr); }

void *gv_pool_alloc(struct GV_Database *db, size_t size) { (void)db; return gv_alloc(size); }
void *gv_pool_calloc(struct GV_Database *db, size_t nmemb, size_t size) { (void)db; return gv_calloc(nmemb, size); }
void *gv_pool_realloc(struct GV_Database *db, void *ptr, size_t size) { (void)db; return gv_realloc(ptr, size); }
void gv_pool_free(struct GV_Database *db, void *ptr) { (void)db; free(ptr); }

void *gv_db_alloc(struct GV_Database *db, size_t size) { (void)db; return gv_alloc(size); }
void *gv_db_calloc(struct GV_Database *db, size_t nmemb, size_t size) { (void)db; return gv_calloc(nmemb, size); }
void *gv_db_realloc(struct GV_Database *db, void *ptr, size_t size) { (void)db; return gv_realloc(ptr, size); }
void gv_db_free(struct GV_Database *db, void *ptr) { (void)db; free(ptr); }
