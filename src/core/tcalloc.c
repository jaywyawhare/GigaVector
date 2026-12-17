#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "core/tcalloc.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>

/* The system allocator's usable-size query is spelled differently per platform:
 * malloc_usable_size on glibc, malloc_size on macOS, _msize on Windows. Both the
 * real allocator and the libc forwarder route through GV_TC_USABLE. */
#if defined(__APPLE__)
#include <malloc/malloc.h>
#define GV_TC_USABLE(p) malloc_size(p)
#elif defined(_WIN32)
#include <malloc.h>
#define GV_TC_USABLE(p) _msize(p)
#else
#include <malloc.h>
#define GV_TC_USABLE(p) malloc_usable_size(p)
#endif

/* AddressSanitizer / ThreadSanitizer instrument libc malloc to catch bugs; a
 * custom allocator hides those allocations from them. Compile to libc forwarders
 * so the sanitizer gates keep their coverage. */
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define GV_TC_FORCE_LIBC 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
#define GV_TC_FORCE_LIBC 1
#endif
#endif

/* The slab path is built on mmap/munmap; Windows has no POSIX memory mapping, so
 * fall back to libc there rather than porting the slab layer to VirtualAlloc. */
#if defined(_WIN32) && !defined(GV_TC_FORCE_LIBC)
#define GV_TC_FORCE_LIBC 1
#endif

#ifdef GV_TC_FORCE_LIBC

/* Sanitizer builds: stay on libc so the tools keep intercepting allocations. */
void  *gv_tc_malloc(size_t size) { return size ? malloc(size) : NULL; }
void  *gv_tc_calloc(size_t n, size_t s) {
    if (!n || !s || n > SIZE_MAX / s) return NULL; /* match the slab path's overflow guard */
    return calloc(n, s);
}
void  *gv_tc_realloc(void *p, size_t s) { return realloc(p, s); }
void   gv_tc_free(void *p) { free(p); }
size_t gv_tc_usable_size(void *p) { return p ? GV_TC_USABLE(p) : 0; }
int    gv_tc_active(void) { return 0; }
void   gv_tc_set_enabled(int on) { (void)on; }
size_t gv_tc_release(void) { return 0; }

#else /* real allocator */

#include <sys/mman.h>
#include <unistd.h>
#include <stdio.h>

/* Slab geometry. 1 MiB slabs keep large small-classes at >=15 objects per slab
 * and let free() find a slab header by masking the pointer to this boundary. */
#define GV_TC_SLAB_SIZE   (1u << 20) /* 1 MiB, also the slab alignment */
#define GV_TC_SLAB_SHIFT  20
#define GV_TC_SLAB_MASK   ((uintptr_t)(GV_TC_SLAB_SIZE - 1))
#define GV_TC_MAX_SMALL   (64u * 1024u) /* above this -> direct mmap */
#define GV_TC_MAX_CLASSES 80            /* ladder is 65 classes; leaves headroom */
#define GV_TC_ALIGN       16u           /* matches malloc's min alignment */

#define GV_TC_LCACHE_SLOTS    8
#define GV_TC_LCACHE_MAX_SPAN (32u << 20)
#define GV_TC_LCACHE_MAX_SUM  (64u << 20)

/* Slab header at every slab base (GV_TC_SLAB_SIZE-aligned). The size class lives
 * in the ownership registry, not here, so the only field anyone reads back is the
 * mapped length of a large allocation, needed to munmap the exact region. */
typedef struct GV_Slab {
    size_t map_len; /* total mmap length (large allocations) */
} GV_Slab;

/* First object sits 16-byte aligned after the header. */
#define GV_TC_HDR_BYTES   ((sizeof(GV_Slab) + (GV_TC_ALIGN - 1)) & ~(size_t)(GV_TC_ALIGN - 1))

typedef struct GV_Central {
    pthread_mutex_t lock;
    void           *free_list;
    char           *carve;
    char           *carve_end;
    char           *carve_slab;
    uint32_t        batch;
} GV_Central;

/* Per-thread cache: a singly linked free list per class (next pointer lives in
 * the first 8 bytes of each free object). Alloc pops and free pushes with no
 * lock; the list is bounded by cap[] and spills a batch back to central. */
typedef struct GV_TCache {
    void    *list[GV_TC_MAX_CLASSES];
    uint32_t count[GV_TC_MAX_CLASSES];
} GV_TCache;

typedef struct GV_LargeSpan {
    void  *base;
    size_t len;
} GV_LargeSpan;

static uint32_t       g_class_size[GV_TC_MAX_CLASSES]; /* object size per class */
static uint32_t       g_class_count;                   /* number of active classes */
static uint8_t        g_size_to_class[GV_TC_MAX_SMALL / GV_TC_ALIGN + 1];
static GV_Central     g_central[GV_TC_MAX_CLASSES];
static int            g_inited; /* 0 until gv_tc_init runs; guarded by g_init_lock */
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_key_t  g_tcache_key;
static int            g_use_libc; /* routes new allocations to libc; atomic, flipped by gv_tc_set_enabled */
/** @brief 1 while new allocations go to libc; frees always resolve ownership by registry tag. */
static inline int gv_tc_libc(void) { return __atomic_load_n(&g_use_libc, __ATOMIC_RELAXED); }
static int            g_check;    /* GV_TC_CHECK=1: poison + verify freed objects */
static size_t         g_page;
static uint32_t       g_epoch;

static GV_LargeSpan    g_lcache[GV_TC_LCACHE_SLOTS];
static uint32_t        g_lcache_n;
static size_t          g_lcache_bytes;
static pthread_mutex_t g_large_lock = PTHREAD_MUTEX_INITIALIZER;

#define GV_TC_ADDR_BITS 48
#define GV_TC_L2_BITS   13
#define GV_TC_L1_BITS   (GV_TC_ADDR_BITS - GV_TC_SLAB_SHIFT - GV_TC_L2_BITS)
#define GV_TC_IDX_BITS  (GV_TC_L1_BITS + GV_TC_L2_BITS)
#define GV_TC_TAG_LARGE 0xFFu
static uint8_t         *g_reg[1u << GV_TC_L1_BITS];
static pthread_mutex_t   g_reg_lock = PTHREAD_MUTEX_INITIALIZER;

static inline uintptr_t gv_tc_slab_idx(const void *p) {
    return (uintptr_t)p >> GV_TC_SLAB_SHIFT;
}

/* Registry tag for @p p: 0 foreign, GV_TC_TAG_LARGE large, else class+1. Safe on
 * any pointer. */
static inline uint8_t gv_tc_tag(const void *p) {
    uintptr_t idx = gv_tc_slab_idx(p);
    if (idx >> GV_TC_IDX_BITS) return 0;
    uint8_t *leaf = __atomic_load_n(&g_reg[idx >> GV_TC_L2_BITS], __ATOMIC_ACQUIRE);
    if (!leaf) return 0;
    return __atomic_load_n(&leaf[idx & ((1u << GV_TC_L2_BITS) - 1)], __ATOMIC_ACQUIRE);
}

/** Tag the slab base at @p p with @p tag (0 releases it); -1 when it cannot be registered. */
static int gv_tc_mark(const void *p, uint8_t tag) {
    uintptr_t idx = gv_tc_slab_idx(p);
    if (idx >> GV_TC_IDX_BITS) return -1;
    uint32_t l1 = (uint32_t)(idx >> GV_TC_L2_BITS);
    uint32_t l2 = (uint32_t)(idx & ((1u << GV_TC_L2_BITS) - 1));
    pthread_mutex_lock(&g_reg_lock);
    uint8_t *leaf = g_reg[l1];
    if (!leaf) {
        if (!tag) { pthread_mutex_unlock(&g_reg_lock); return 0; }
        leaf = (uint8_t *)calloc(1u << GV_TC_L2_BITS, 1);
        if (!leaf) { pthread_mutex_unlock(&g_reg_lock); return -1; }
        __atomic_store_n(&g_reg[l1], leaf, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&leaf[l2], tag, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_reg_lock);
    return 0;
}

/* Round @p v up to the next multiple of @p a (a is a power of two). */
static inline size_t gv_tc_align_up(size_t v, size_t a) {
    return (v + (a - 1)) & ~(a - 1);
}

/* Explicit size-class ladder (ported from C-ML's cml_allocator): 16-byte
 * granularity for tiny sizes, widening in stages up to GV_TC_MAX_SMALL. Every
 * value is a multiple of 16 so objects stay 16-byte aligned, and the fine low end
 * keeps internal fragmentation small for the many small allocations a vector DB
 * makes (graph adjacency, metadata, candidate heaps). */
static const uint32_t GV_TC_SIZE_CLASSES[] = {
    16,   32,   48,   64,   80,   96,   112,  128,  144,  160, 176,  192,
    208,  224,  240,  256,  /* 16B steps */
    288,  320,  352,  384,  416,  448,  480,  512,  /* 32B steps */
    576,  640,  704,  768,  832,  896,              /* 64B steps */
    1024, 1152, 1280, 1408,                         /* 128B steps */
    1536, 1792, 2048, 2304,                         /* 256B steps */
    2560, 3072, 3584, 4096,                         /* 512B steps */
    4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192,
    9216, 10240, 11264, 12288,                      /* 1KiB steps */
    14336, 16384, 18432, 20480, 22528, 24576,       /* 2KiB steps */
    28672, 32768, 40960,                            /* medium */
    49152, 65536};                                  /* up to GV_TC_MAX_SMALL */

/* Install the ladder into g_class_size and build the request->class lookup. */
static void gv_tc_build_classes(void) {
    uint32_t n = sizeof(GV_TC_SIZE_CLASSES) / sizeof(GV_TC_SIZE_CLASSES[0]);
    if (n > GV_TC_MAX_CLASSES) n = GV_TC_MAX_CLASSES;
    for (uint32_t i = 0; i < n; ++i) g_class_size[i] = GV_TC_SIZE_CLASSES[i];
    g_class_count = n;

    /* size_to_class[k] maps a request of k*16 bytes to its class index. */
    uint32_t cls = 0;
    for (uint32_t k = 0; k <= GV_TC_MAX_SMALL / GV_TC_ALIGN; ++k) {
        uint32_t bytes = k * GV_TC_ALIGN;
        while (cls < n && g_class_size[cls] < bytes) cls++;
        g_size_to_class[k] = (uint8_t)(cls < n ? cls : n - 1);
    }
}

static void gv_tc_tcache_destroy(void *arg);

static _Thread_local GV_TCache t_cache;
static _Thread_local int        t_armed;
static _Thread_local uintptr_t  t_last_base;
static _Thread_local uint8_t    t_last_tag;
static _Thread_local uint32_t   t_last_epoch;

static void gv_tc_atfork_prepare(void) {
    pthread_mutex_lock(&g_init_lock);
    for (uint32_t i = 0; i < g_class_count; ++i) pthread_mutex_lock(&g_central[i].lock);
    pthread_mutex_lock(&g_large_lock);
    pthread_mutex_lock(&g_reg_lock);
}

static void gv_tc_atfork_parent(void) {
    pthread_mutex_unlock(&g_reg_lock);
    pthread_mutex_unlock(&g_large_lock);
    for (uint32_t i = g_class_count; i-- > 0;) pthread_mutex_unlock(&g_central[i].lock);
    pthread_mutex_unlock(&g_init_lock);
}

static void gv_tc_atfork_child(void) {
    gv_tc_atfork_parent();
    t_last_base = 0;
    t_last_tag = 0;
    t_last_epoch = 0;
}

static void gv_tc_init(void) {
    /* Default build routes the gv_alloc choke point through the slab cache
     * (-DGV_TCALLOC_DEFAULT_ON, set by the Makefile). GV_ALLOC=libc opts out at
     * runtime; GV_ALLOC=tc/gv/custom forces it on when compiled without the flag. */
#ifdef GV_TCALLOC_DEFAULT_ON
    int use_libc = 0;
#else
    int use_libc = 1;
#endif
    const char *env = getenv("GV_ALLOC");
    if (env) {
        if (strcmp(env, "libc") == 0) use_libc = 1;
        else if (strcmp(env, "tc") == 0 || strcmp(env, "gv") == 0 ||
                 strcmp(env, "custom") == 0) use_libc = 0;
    }
    __atomic_store_n(&g_use_libc, use_libc, __ATOMIC_RELAXED);
    const char *chk = getenv("GV_TC_CHECK");
    if (chk && chk[0] == '1') g_check = 1;
    g_page = (size_t)sysconf(_SC_PAGESIZE);
    if (g_page == 0) g_page = 4096;
    gv_tc_build_classes();
    for (uint32_t i = 0; i < g_class_count; ++i) {
        pthread_mutex_init(&g_central[i].lock, NULL);
        /* Move ~16 KiB worth of objects per batch, clamped to [8, 1024]. */
        uint32_t b = (16u * 1024u) / g_class_size[i];
        if (b < 8) b = 8;
        if (b > 1024) b = 1024;
        g_central[i].batch = b;
    }
    pthread_key_create(&g_tcache_key, gv_tc_tcache_destroy);
    pthread_atfork(gv_tc_atfork_prepare, gv_tc_atfork_parent, gv_tc_atfork_child);
}

/* One-time init behind an inlined acquire-load guard, so the hot path pays a
 * single predicted-taken branch instead of a cross-library pthread_once call. */
static inline void gv_tc_ensure(void) {
    if (__atomic_load_n(&g_inited, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&g_init_lock);
    if (!g_inited) {
        gv_tc_init();
        __atomic_store_n(&g_inited, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_init_lock);
}

/* Initialise at load so the hot-path guard above is always already satisfied. */
__attribute__((constructor)) static void gv_tc_ctor(void) { gv_tc_ensure(); }

/* mmap @p len bytes aligned to GV_TC_SLAB_SIZE by over-mapping and trimming the
 * unaligned head/tail. Returns NULL on failure. */
static void *gv_tc_map_aligned(size_t len) {
    if (len > SIZE_MAX - GV_TC_SLAB_SIZE) return NULL;
    size_t over = len + GV_TC_SLAB_SIZE;
    char *raw = mmap(NULL, over, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return NULL;
    uintptr_t base = ((uintptr_t)raw + GV_TC_SLAB_MASK) & ~GV_TC_SLAB_MASK;
    size_t head = (size_t)(base - (uintptr_t)raw);
    if (head) munmap(raw, head);
    size_t tail = over - head - len;
    if (tail) munmap((void *)(base + len), tail);
    return (void *)base;
}

/** Map a slab-aligned region of @p len bytes registered under @p tag; NULL on failure. */
static void *gv_tc_map_tagged(size_t len, uint8_t tag) {
    void *base = gv_tc_map_aligned(len);
    if (!base) return NULL;
    if (gv_tc_mark(base, tag) != 0) {
        munmap(base, len);
        return NULL;
    }
    return base;
}

/** Unregister then unmap a region. */
static void gv_tc_unmap_tagged(void *base, size_t len) {
    gv_tc_mark(base, 0);
    munmap(base, len);
}

/* GV_TC_CHECK integrity poison: every free object past its next-pointer is held
 * at 0xEF, so a write-after-free or an overflow from the neighbouring object is
 * caught the moment the object is handed back out, with its address. */
#define GV_TC_POISON 0xEF
static void gv_tc_poison(void *p, uint32_t obj) {
    if (obj > 8) memset((char *)p + 8, GV_TC_POISON, obj - 8);
}
static void gv_tc_verify(const void *p, uint32_t obj) {
    const unsigned char *b = (const unsigned char *)p;
    for (uint32_t i = 8; i < obj; i++) {
        if (b[i] != GV_TC_POISON) {
            fprintf(stderr,
                    "gv_tcalloc: object %p written while free (obj=%u, byte %u=0x%02x)\n",
                    p, obj, i, b[i]);
            abort();
        }
    }
}

/** Start carving a fresh slab for @p class_idx; caller holds the class lock. */
static int gv_tc_new_carve_slab(uint32_t class_idx) {
    char *slab = (char *)gv_tc_map_tagged(GV_TC_SLAB_SIZE, (uint8_t)(class_idx + 1));
    if (!slab) return -1;
    GV_Central *ce = &g_central[class_idx];
    ce->carve_slab = slab;
    ce->carve = slab + GV_TC_HDR_BYTES;
    ce->carve_end = slab + GV_TC_SLAB_SIZE;
    return 0;
}

static inline GV_TCache *gv_tc_get_cache(void) {
    if (!t_armed) {
        pthread_setspecific(g_tcache_key, (void *)1);
        t_armed = 1;
    }
    return &t_cache;
}

/* Return a whole free list (len objects) to the class's central store. */
static void gv_tc_flush_list(uint32_t class_idx, void *head, void *tail) {
    pthread_mutex_lock(&g_central[class_idx].lock);
    *(void **)tail = g_central[class_idx].free_list;
    g_central[class_idx].free_list = head;
    pthread_mutex_unlock(&g_central[class_idx].lock);
}

/* On thread exit, hand every cached object back to central so it stays usable.
 * Runs in the exiting thread's context, so t_cache (its TLS) is still live. */
static void gv_tc_tcache_destroy(void *arg) {
    (void)arg;
    for (uint32_t i = 0; i < g_class_count; ++i) {
        void *head = t_cache.list[i];
        if (!head) continue;
        void *tail = head;
        while (*(void **)tail) tail = *(void **)tail;
        gv_tc_flush_list(i, head, tail);
        t_cache.list[i] = NULL;
        t_cache.count[i] = 0;
    }
}

/** Refill @p c for @p class_idx and return one object, NULL when no memory could be mapped. */
static void *gv_tc_refill(GV_TCache *c, uint32_t class_idx) {
    GV_Central *ce = &g_central[class_idx];
    uint32_t obj = g_class_size[class_idx];
    void *head = NULL;
    uint32_t got = 0;
    pthread_mutex_lock(&ce->lock);
    void *p = ce->free_list;
    if (p) {
        head = p;
        got = 1;
        while (got < ce->batch && *(void **)p) {
            p = *(void **)p;
            got++;
        }
        ce->free_list = *(void **)p;
        *(void **)p = NULL;
    }
    while (got < ce->batch) {
        if (!ce->carve_slab || ce->carve + obj > ce->carve_end) {
            if (got || gv_tc_new_carve_slab(class_idx) != 0) break;
        }
        char *o = ce->carve;
        ce->carve += obj;
        *(void **)o = head;
        if (g_check) gv_tc_poison(o, obj);
        head = o;
        got++;
    }
    pthread_mutex_unlock(&ce->lock);
    if (!head) return NULL;

    c->list[class_idx] = *(void **)head;
    c->count[class_idx] = got - 1;
    if (g_check) gv_tc_verify(head, obj);
    return head;
}

/** Take a cached large span of @p len to 1.25x @p len bytes; NULL when none fits. */
static void *gv_tc_lcache_take(size_t len) {
    pthread_mutex_lock(&g_large_lock);
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < g_lcache_n; ++i) {
        size_t l = g_lcache[i].len;
        if (l >= len && l - len <= len / 4 &&
            (best == UINT32_MAX || l < g_lcache[best].len)) best = i;
    }
    void *base = NULL;
    if (best != UINT32_MAX) {
        base = g_lcache[best].base;
        g_lcache_bytes -= g_lcache[best].len;
        g_lcache[best] = g_lcache[--g_lcache_n];
    }
    pthread_mutex_unlock(&g_large_lock);
    return base;
}

/** Retire a large span into the reuse cache, or unmap it when it does not fit. */
static void gv_tc_lcache_put(void *base, size_t len) {
    GV_LargeSpan victim = {NULL, 0};
    if (len <= GV_TC_LCACHE_MAX_SPAN) {
        pthread_mutex_lock(&g_large_lock);
        if (g_lcache_n == GV_TC_LCACHE_SLOTS ||
            g_lcache_bytes + len > GV_TC_LCACHE_MAX_SUM) {
            if (g_lcache_n > 0) {
                victim = g_lcache[0];
                g_lcache_bytes -= victim.len;
                g_lcache[0] = g_lcache[--g_lcache_n];
            }
        }
        int cached = 0;
        if (g_lcache_n < GV_TC_LCACHE_SLOTS && g_lcache_bytes + len <= GV_TC_LCACHE_MAX_SUM) {
            g_lcache[g_lcache_n].base = base;
            g_lcache[g_lcache_n].len = len;
            g_lcache_n++;
            g_lcache_bytes += len;
            cached = 1;
        }
        pthread_mutex_unlock(&g_large_lock);
        if (victim.base) gv_tc_unmap_tagged(victim.base, victim.len);
        if (cached) return;
    }
    gv_tc_unmap_tagged(base, len);
}

/** Allocate a large slab-aligned span for a @p size byte payload (zeroed when @p zero), falling back to libc. */
static void *gv_tc_large_alloc(size_t size, int zero) {
    if (size > SIZE_MAX - GV_TC_HDR_BYTES - g_page) return NULL;
    size_t len = gv_tc_align_up(GV_TC_HDR_BYTES + size, g_page);
    if (len < GV_TC_SLAB_SIZE) len = GV_TC_SLAB_SIZE;
    GV_Slab *slab = zero ? NULL : (GV_Slab *)gv_tc_lcache_take(len);
    if (slab) return (char *)slab + GV_TC_HDR_BYTES;
    slab = (GV_Slab *)gv_tc_map_tagged(len, GV_TC_TAG_LARGE);
    if (!slab) return zero ? calloc(1, size) : malloc(size);
    slab->map_len = len;
    return (char *)slab + GV_TC_HDR_BYTES;
}

void *gv_tc_malloc(size_t size) {
    if (size == 0) return NULL;
    gv_tc_ensure();
    if (gv_tc_libc()) return malloc(size);

    if (size <= GV_TC_MAX_SMALL) {
        uint32_t k = (uint32_t)((size + GV_TC_ALIGN - 1) / GV_TC_ALIGN);
        uint32_t ci = g_size_to_class[k];
        GV_TCache *c = gv_tc_get_cache();
        void *p = c->list[ci];
        if (p) {
            c->list[ci] = *(void **)p;
            c->count[ci]--;
            if (g_check) gv_tc_verify(p, g_class_size[ci]);
            return p;
        }
        p = gv_tc_refill(c, ci);
        return p ? p : malloc(size);
    }

    return gv_tc_large_alloc(size, 0);
}

void *gv_tc_calloc(size_t nmemb, size_t size) {
    if (nmemb == 0 || size == 0) return NULL;
    if (nmemb > SIZE_MAX / size) return NULL;
    size_t total = nmemb * size;
    gv_tc_ensure();
    if (gv_tc_libc()) return calloc(nmemb, size);
    if (total > GV_TC_MAX_SMALL) return gv_tc_large_alloc(total, 1);
    void *p = gv_tc_malloc(total);
    if (p) memset(p, 0, total);
    return p;
}

size_t gv_tc_usable_size(void *ptr) {
    if (!ptr) return 0;
    gv_tc_ensure();
    uint8_t tag = gv_tc_tag(ptr);
    if (tag == 0) return GV_TC_USABLE(ptr);
    if (tag == GV_TC_TAG_LARGE) {
        GV_Slab *slab = (GV_Slab *)((uintptr_t)ptr & ~GV_TC_SLAB_MASK);
        return slab->map_len - GV_TC_HDR_BYTES;
    }
    return g_class_size[tag - 1];
}

void gv_tc_free(void *ptr) {
    if (!ptr) return;
    gv_tc_ensure();
    /* Foreign (raw libc) pointers reach gv_free too: the registry tag forwards
     * them to libc rather than masking to a header on a possibly unmapped page.
     * The tag also carries the size class, so the small path reads no slab header. */
    uint8_t tag;
    uintptr_t base = (uintptr_t)ptr & ~GV_TC_SLAB_MASK;
    uint32_t epoch = __atomic_load_n(&g_epoch, __ATOMIC_ACQUIRE);
    if (base == t_last_base && t_last_tag && t_last_epoch == epoch) {
        tag = t_last_tag;
    } else {
        tag = gv_tc_tag(ptr);
        if (tag != 0 && tag != GV_TC_TAG_LARGE) {
            t_last_base = base;
            t_last_tag = tag;
            t_last_epoch = epoch;
        }
    }
    if (tag == 0) { free(ptr); return; }
    if (tag == GV_TC_TAG_LARGE) {
        GV_Slab *slab = (GV_Slab *)base;
        gv_tc_lcache_put(slab, slab->map_len);
        return;
    }
    /* Small: push back onto the thread cache; spill a batch to central if full. */
    uint32_t ci = tag - 1;
    GV_TCache *c = gv_tc_get_cache();
    *(void **)ptr = c->list[ci];
    if (g_check) gv_tc_poison(ptr, g_class_size[ci]);
    c->list[ci] = ptr;
    c->count[ci]++;

    uint32_t cap = g_central[ci].batch * 2;
    if (c->count[ci] > cap) {
        /* Detach the oldest batch (tail of the list) and return it to central. */
        uint32_t keep = g_central[ci].batch;
        void *p = c->list[ci];
        for (uint32_t i = 1; i < keep; ++i) p = *(void **)p;
        void *spill_head = *(void **)p;
        *(void **)p = NULL; /* new tail of the kept portion */
        void *tail = spill_head; /* count > batch*2 >= keep+1, so spill_head is non-NULL */
        /* cppcheck-suppress nullPointer */
        while (*(void **)tail) tail = *(void **)tail;
        gv_tc_flush_list(ci, spill_head, tail);
        c->count[ci] = keep;
    }
}

/** Resize a large span with mremap; returns the payload or NULL to fall back to copy. */
static void *gv_tc_large_resize(GV_Slab *slab, size_t size) {
    size_t old_len = slab->map_len;
    if (size > SIZE_MAX - GV_TC_HDR_BYTES - g_page) return NULL;
    size_t new_len = gv_tc_align_up(GV_TC_HDR_BYTES + size, g_page);
    if (new_len < GV_TC_SLAB_SIZE) new_len = GV_TC_SLAB_SIZE;
    if (new_len <= old_len) {
        if (old_len - new_len >= GV_TC_SLAB_SIZE) {
            munmap((char *)slab + new_len, old_len - new_len);
            slab->map_len = new_len;
        }
        return (char *)slab + GV_TC_HDR_BYTES;
    }
#if defined(__linux__) && defined(MREMAP_MAYMOVE)
    void *r = mremap(slab, old_len, new_len, 0);
    if (r != MAP_FAILED) {
        slab->map_len = new_len;
        return (char *)slab + GV_TC_HDR_BYTES;
    }
#ifdef MREMAP_FIXED
    char *dst = (char *)gv_tc_map_tagged(new_len, GV_TC_TAG_LARGE);
    if (dst) {
        gv_tc_mark(slab, 0);
        r = mremap(slab, old_len, new_len, MREMAP_MAYMOVE | MREMAP_FIXED, dst);
        if (r != MAP_FAILED) {
            ((GV_Slab *)dst)->map_len = new_len;
            return dst + GV_TC_HDR_BYTES;
        }
        gv_tc_mark(slab, GV_TC_TAG_LARGE);
        gv_tc_unmap_tagged(dst, new_len);
    }
#endif
#endif
    return NULL;
}

void *gv_tc_realloc(void *ptr, size_t size) {
    if (!ptr) return gv_tc_malloc(size);
    if (size == 0) { gv_tc_free(ptr); return NULL; }
    gv_tc_ensure();
    /* A foreign pointer stays with libc so its allocator pairing is preserved. */
    uint8_t tag = gv_tc_tag(ptr);
    if (tag == 0) return realloc(ptr, size);

    size_t old;
    if (tag == GV_TC_TAG_LARGE) {
        GV_Slab *slab = (GV_Slab *)((uintptr_t)ptr & ~GV_TC_SLAB_MASK);
        if (size > GV_TC_MAX_SMALL) {
            void *np = gv_tc_large_resize(slab, size);
            if (np) return np;
        }
        old = slab->map_len - GV_TC_HDR_BYTES;
    } else {
        old = g_class_size[tag - 1];
        if (size <= old) {
            uint32_t k = (uint32_t)((size + GV_TC_ALIGN - 1) / GV_TC_ALIGN);
            if (g_class_size[g_size_to_class[k]] == old) return ptr;
        }
    }
    void *np = gv_tc_malloc(size);
    if (!np) return NULL;
    memcpy(np, ptr, old < size ? old : size);
    gv_tc_free(ptr);
    return np;
}

static int gv_tc_ptr_cmp(const void *a, const void *b) {
    uintptr_t x = (uintptr_t)(*(void *const *)a);
    uintptr_t y = (uintptr_t)(*(void *const *)b);
    return (x > y) - (x < y);
}

/** Bump the epoch that invalidates every thread's free-memo, once per release call. */
static inline void gv_tc_bump_epoch(int *bumped) {
    if (*bumped) return;
    __atomic_fetch_add(&g_epoch, 1, __ATOMIC_ACQ_REL);
    *bumped = 1;
}

size_t gv_tc_release(void) {
    gv_tc_ensure();
    size_t released = 0;
    int bumped = 0;

    for (uint32_t ci = 0; ci < g_class_count; ++ci) {
        uint32_t obj = g_class_size[ci];
        uint32_t per_slab = (GV_TC_SLAB_SIZE - (uint32_t)GV_TC_HDR_BYTES) / obj;
        if (per_slab == 0) continue;

        pthread_mutex_lock(&g_central[ci].lock);
        GV_Central *ce = &g_central[ci];

        uint32_t len = 0;
        for (void *p = ce->free_list; p; p = *(void **)p) len++;
        if (len == 0) { pthread_mutex_unlock(&ce->lock); continue; }

        void **arr = (void **)malloc((size_t)len * sizeof(void *));
        if (!arr) { pthread_mutex_unlock(&ce->lock); continue; }
        uint32_t n = 0;
        for (void *p = ce->free_list; p; p = *(void **)p) arr[n++] = p;
        qsort(arr, n, sizeof(void *), gv_tc_ptr_cmp);

        uintptr_t carve_base = (uintptr_t)ce->carve_slab;
        uint32_t carved = carve_base
            ? (uint32_t)((size_t)(ce->carve - (ce->carve_slab + GV_TC_HDR_BYTES)) / obj)
            : 0;

        void *keep = NULL;
        for (uint32_t i = 0; i < n; ) {
            uintptr_t sbase = (uintptr_t)arr[i] & ~GV_TC_SLAB_MASK;
            uint32_t j = i;
            while (j < n && ((uintptr_t)arr[j] & ~GV_TC_SLAB_MASK) == sbase) j++;
            uint32_t run = j - i;
            uint32_t expect = sbase == carve_base ? carved : per_slab;
            if (run == expect) {
                gv_tc_bump_epoch(&bumped);
                gv_tc_unmap_tagged((void *)sbase, GV_TC_SLAB_SIZE);
                released += GV_TC_SLAB_SIZE;
                if (sbase == carve_base) {
                    ce->carve_slab = ce->carve = ce->carve_end = NULL;
                    carve_base = 0;
                }
            } else {
                for (uint32_t k = i; k < j; ++k) { *(void **)arr[k] = keep; keep = arr[k]; }
            }
            i = j;
        }
        ce->free_list = keep;
        pthread_mutex_unlock(&ce->lock);
        free(arr);
    }

    pthread_mutex_lock(&g_large_lock);
    GV_LargeSpan spans[GV_TC_LCACHE_SLOTS];
    uint32_t ns = g_lcache_n;
    memcpy(spans, g_lcache, sizeof(GV_LargeSpan) * ns);
    g_lcache_n = 0;
    g_lcache_bytes = 0;
    pthread_mutex_unlock(&g_large_lock);
    for (uint32_t i = 0; i < ns; ++i) {
        gv_tc_unmap_tagged(spans[i].base, spans[i].len);
        released += spans[i].len;
    }
    return released;
}

int gv_tc_active(void) {
    gv_tc_ensure();
    return !gv_tc_libc();
}

void gv_tc_set_enabled(int on) {
    gv_tc_ensure();
    __atomic_store_n(&g_use_libc, on ? 0 : 1, __ATOMIC_RELAXED);
}

#endif /* GV_TC_FORCE_LIBC */
