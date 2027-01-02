#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/crc32.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "storage/page_file.h"

#define PF_MAGIC 0x3130465047564731ull
#define PF_FOOTER 48u
#define PF_DIRENT 24u
#define PF_WBUF (256u * GV_PF_PAGE)
#define PF_CHUNK (256u * GV_PF_PAGE)
#define PF_EAGER_MB 32
#define PF_SCHED 8

#if !defined(_WIN32) && GV_LITTLE_ENDIAN
#define PF_HAVE_MMAP 1
#else
#define PF_HAVE_MMAP 0
#endif

typedef struct {
    uint64_t off, len;
    char *addr;
    int pin;
} PfWork;

typedef struct {
    pthread_t thread;
    pthread_mutex_t mu;
    PfWork work[PF_SCHED];
    size_t nwork;
    int running;
} PfBackground;

/** @brief CRC-32 of one buffer. */
static uint32_t pf_crc(const void *p, size_t n) {
    return gv_crc32_finish(gv_crc32_update_bulk(gv_crc32_init(), p, n));
}

int gv_pfw_open(GV_PfWriter *w, FILE *f) {
    memset(w, 0, sizeof(*w));
    w->f = f;
    w->buf = (uint8_t *)gv_alloc(PF_WBUF);
    w->err = w->buf == NULL;
    return w->err ? -1 : 0;
}

/** @brief Checksum and write out the buffered pages (zero-padding the last one). */
static void pfw_flush(GV_PfWriter *w) {
    if (w->fill == 0 || w->err) return;
    size_t n = (w->fill + GV_PF_PAGE - 1) / GV_PF_PAGE;
    memset(w->buf + w->fill, 0, n * GV_PF_PAGE - w->fill);
    if (w->pages + n > w->cap) {
        size_t cap = (w->pages + n) * 2;
        uint32_t *c = (uint32_t *)gv_realloc(w->crcs, cap * sizeof(uint32_t));
        if (c == NULL) {
            w->err = 1;
            return;
        }
        w->crcs = c;
        w->cap = cap;
    }
    for (size_t i = 0; i < n; i++) w->crcs[w->pages + i] = pf_crc(w->buf + i * GV_PF_PAGE, GV_PF_PAGE);
    if (fwrite(w->buf, GV_PF_PAGE, n, w->f) != n) w->err = 1;
    w->pages += n;
    w->fill = 0;
}

void gv_pfw_write(GV_PfWriter *w, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    while (n > 0 && !w->err) {
        size_t k = PF_WBUF - w->fill < n ? PF_WBUF - w->fill : n;
        memcpy(w->buf + w->fill, p, k);
        w->fill += k;
        w->pos += k;
        p += k;
        n -= k;
        if (w->fill == PF_WBUF) pfw_flush(w);
    }
}

void gv_pfw_u32(GV_PfWriter *w, uint32_t v) {
    uint8_t b[4];
    gv_put_u32(b, v);
    gv_pfw_write(w, b, sizeof(b));
}

void gv_pfw_u64(GV_PfWriter *w, uint64_t v) {
    uint8_t b[8];
    gv_put_u64(b, v);
    gv_pfw_write(w, b, sizeof(b));
}

void gv_pfw_str(GV_PfWriter *w, const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n > UINT32_MAX) w->err = 1;
    gv_pfw_u32(w, (uint32_t)n);
    gv_pfw_write(w, s, n);
}

/** @brief Record the length of the open section. */
static void pfw_close_section(GV_PfWriter *w) {
    if (w->open) w->sec[w->nsec - 1].len = w->pos - w->sec[w->nsec - 1].off;
    w->open = 0;
}

void gv_pfw_begin(GV_PfWriter *w, uint32_t id, size_t align) {
    static const uint8_t zeros[256];
    pfw_close_section(w);
    if (w->nsec == GV_PF_MAX_SECTIONS) {
        w->err = 1;
        return;
    }
    while (!w->err && (w->pos & (align - 1)) != 0) {
        size_t gap = align - (size_t)(w->pos & (align - 1));
        gv_pfw_write(w, zeros, gap < sizeof(zeros) ? gap : sizeof(zeros));
    }
    w->sec[w->nsec] = (GV_PfSection){.id = id, .off = w->pos};
    w->nsec++;
    w->open = 1;
}

uint64_t gv_pfw_section_pos(const GV_PfWriter *w) {
    return w->open ? w->pos - w->sec[w->nsec - 1].off : 0;
}

int gv_pfw_finish(GV_PfWriter *w) {
    pfw_close_section(w);
    pfw_flush(w);
    uint32_t crc = gv_crc32_init();
    uint8_t rec[PF_FOOTER];
    for (size_t i = 0; i < w->pages && !w->err; i++) {
        gv_put_u32(rec, w->crcs[i]);
        crc = gv_crc32_update(crc, rec, 4);
        if (fwrite(rec, 1, 4, w->f) != 4) w->err = 1;
    }
    for (uint32_t i = 0; i < w->nsec && !w->err; i++) {
        gv_put_u32(rec, w->sec[i].id);
        gv_put_u32(rec + 4, 0);
        gv_put_u64(rec + 8, w->sec[i].off);
        gv_put_u64(rec + 16, w->sec[i].len);
        crc = gv_crc32_update(crc, rec, PF_DIRENT);
        if (fwrite(rec, 1, PF_DIRENT, w->f) != PF_DIRENT) w->err = 1;
    }
    memset(rec, 0, sizeof(rec));
    gv_put_u64(rec, PF_MAGIC);
    gv_put_u64(rec + 8, w->pages);
    gv_put_u32(rec + 16, w->nsec);
    gv_put_u32(rec + 20, gv_crc32_finish(crc));
    gv_put_u32(rec + PF_FOOTER - 4, pf_crc(rec, PF_FOOTER - 4));
    if (!w->err && fwrite(rec, 1, PF_FOOTER, w->f) != PF_FOOTER) w->err = 1;
    gv_free(w->buf);
    gv_free(w->crcs);
    w->buf = NULL;
    w->crcs = NULL;
    return w->err ? -1 : 0;
}

/** @brief Mark @p pf damaged, logging the first time; always -1. */
static int pf_fail(GV_PageFile *pf, uint64_t off, const char *why) {
    if (__atomic_exchange_n(&pf->bad, 1, __ATOMIC_SEQ_CST) == 0) {
        GV_LOG_ERROR("%s: %s at offset %llu; refusing to serve this file", pf->name ? pf->name : "snapshot", why,
                     (unsigned long long)off);
    }
    __atomic_store_n(&pf->state, 0, __ATOMIC_SEQ_CST);
    return -1;
}

/** @brief Note that every page is verified, unless damage was reported meanwhile. */
static void pf_all_seen(GV_PageFile *pf) {
    __atomic_store_n(&pf->state, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&pf->bad, __ATOMIC_SEQ_CST)) __atomic_store_n(&pf->state, 0, __ATOMIC_SEQ_CST);
}

/** @brief Read exactly @p n bytes at @p off without going through the mapping; 0 or -1. */
static int pf_read(GV_PageFile *pf, void *dst, size_t n, uint64_t off) {
#ifndef _WIN32
    if (pf->fd >= 0) {
        uint8_t *p = (uint8_t *)dst;
        while (n > 0) {
            ssize_t got = pread(pf->fd, p, n, (off_t)off);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return -1;
            p += got;
            off += (uint64_t)got;
            n -= (size_t)got;
        }
        return 0;
    }
#endif
    if (pf->in == NULL || off > (uint64_t)LONG_MAX) return -1;
    return fseek(pf->in, (long)off, SEEK_SET) == 0 && fread(dst, 1, n, pf->in) == n ? 0 : -1;
}

/** @brief 1 when page @p p was verified. */
static inline int pf_seen(const GV_PageFile *pf, size_t p) {
    return (__atomic_load_n(&pf->seen[p >> 6], __ATOMIC_ACQUIRE) >> (p & 63)) & 1u;
}

/** @brief Check the i32 values of the limited section that fall into page @p p; 0 or -1. */
static int pf_check_i32(const GV_PageFile *pf, size_t p, const uint8_t *page) {
    uint64_t lo = (uint64_t)p * GV_PF_PAGE, hi = lo + GV_PF_PAGE;
    uint64_t end = pf->i32_off + pf->i32_len;
    if (hi <= pf->i32_off || lo >= end) return 0;
    size_t from = pf->i32_off > lo ? (size_t)(pf->i32_off - lo) : 0;
    size_t to = end < hi ? (size_t)(end - lo) : GV_PF_PAGE;
    int bad = 0;
    for (size_t i = from; i + 4 <= to; i += 4) {
        int32_t v = (int32_t)gv_get_u32(page + i);
        bad |= v < -1 || v >= pf->i32_limit;
    }
    return bad ? -1 : 0;
}

/** @brief Verify @p n pages from @p first held in @p buf; 0, or -1 after marking the file damaged. */
static int pf_check(GV_PageFile *pf, size_t first, size_t n, const uint8_t *buf) {
    for (size_t i = 0; i < n; i++) {
        size_t p = first + i;
        if (pf_seen(pf, p)) continue;
        const uint8_t *page = buf + i * GV_PF_PAGE;
        if (pf_crc(page, GV_PF_PAGE) != pf->crcs[p]) return pf_fail(pf, (uint64_t)p * GV_PF_PAGE, "checksum mismatch");
        if (pf_check_i32(pf, p, page) != 0) return pf_fail(pf, (uint64_t)p * GV_PF_PAGE, "value out of range");
        __atomic_fetch_or(&pf->seen[p >> 6], (uint64_t)1 << (p & 63), __ATOMIC_RELEASE);
    }
    return 0;
}

/** @brief Verify the unseen pages in [@p from, @p to) through @p buf of @p cap pages; stops early on @p stop. */
static int pf_verify_pages(GV_PageFile *pf, size_t from, size_t to, uint8_t *buf, size_t cap, const int *stop) {
    for (size_t p = from; p < to;) {
        if (gv_pf_damaged(pf)) return -1;
        if (stop && __atomic_load_n(stop, __ATOMIC_RELAXED)) return 1;
        if (pf_seen(pf, p)) {
            p++;
            continue;
        }
        size_t n = 1;
        while (n < cap && p + n < to && !pf_seen(pf, p + n)) n++;
        if (pf_read(pf, buf, n * GV_PF_PAGE, (uint64_t)p * GV_PF_PAGE) != 0)
            return pf_fail(pf, (uint64_t)p * GV_PF_PAGE, "read error");
        if (pf_check(pf, p, n, buf) != 0) return -1;
        p += n;
    }
    return 0;
}

int gv_pf_touch_slow(GV_PageFile *pf, uint64_t off, uint64_t n) {
    if (gv_pf_damaged(pf)) return -1;
    if (n == 0) return 0;
    if (off >= pf->len || n > pf->len - off) return pf_fail(pf, off, "reference past the end");
    size_t from = (size_t)(off / GV_PF_PAGE), to = (size_t)((off + n - 1) / GV_PF_PAGE) + 1;
    while (from < to && pf_seen(pf, from)) from++;
    if (from == to) return 0;
    if (to - from <= 2) {
        uint8_t page[GV_PF_PAGE];
        return pf_verify_pages(pf, from, to, page, 1, NULL);
    }
    size_t cap = to - from < PF_CHUNK / GV_PF_PAGE ? to - from : PF_CHUNK / GV_PF_PAGE;
    uint8_t *buf = (uint8_t *)gv_alloc(cap * GV_PF_PAGE);
    if (buf == NULL) return -1;
    int rc = pf_verify_pages(pf, from, to, buf, cap, NULL);
    gv_free(buf);
    return rc;
}

void gv_pf_readahead(GV_PageFile *pf, uint64_t off, uint64_t n) {
#ifndef _WIN32
    if (pf->fd < 0 || n == 0 || off >= pf->len || n > pf->len - off) return;
    size_t from = (size_t)(off / GV_PF_PAGE), to = (size_t)((off + n - 1) / GV_PF_PAGE) + 1;
    while (from < to && pf_seen(pf, from)) from++;
    if (from == to) return;
#ifdef __APPLE__
    struct radvisory ra = {.ra_offset = (off_t)from * GV_PF_PAGE, .ra_count = (int)((to - from) * GV_PF_PAGE)};
    (void)fcntl(pf->fd, F_RDADVISE, &ra);
#else
    (void)posix_fadvise(pf->fd, (off_t)from * GV_PF_PAGE, (off_t)(to - from) * GV_PF_PAGE, POSIX_FADV_WILLNEED);
#endif
#else
    (void)pf;
    (void)off;
    (void)n;
#endif
}

int gv_pf_read(GV_PageFile *pf, uint64_t off, void *dst, size_t n) {
    if (gv_pf_touch(pf, off, n) != 0) return -1;
    if (off > pf->len || n > pf->len - off) return -1;
    return pf_read(pf, dst, n, off) == 0 ? 0 : pf_fail(pf, off, "read error");
}

typedef struct {
    GV_PageFile *pf;
    size_t from, to;
    int rc;
} PfRange;

/** @brief Verify one page range on a worker thread. */
static void *pf_range_run(void *arg) {
    PfRange *r = (PfRange *)arg;
    uint8_t *buf = (uint8_t *)gv_alloc(PF_CHUNK);
    /* cppcheck-suppress uninitvar */
    r->rc = buf ? pf_verify_pages(r->pf, r->from, r->to, buf, PF_CHUNK / GV_PF_PAGE, NULL) : -1;
    gv_free(buf);
    return NULL;
}

/** @brief Verify pages [@p from, @p to), on several threads when there are many. */
static int pf_verify_parallel(GV_PageFile *pf, size_t from, size_t to) {
    enum { MAXT = 4 };
    PfRange r[MAXT];
    pthread_t th[MAXT];
    int up[MAXT] = {0};
    size_t n = to - from, nt = pf->fd >= 0 && n > 4 * (PF_CHUNK / GV_PF_PAGE) ? MAXT : 1;
    for (size_t t = 0; t < nt; t++) r[t] = (PfRange){pf, from + n * t / nt, from + n * (t + 1) / nt, 0};
    for (size_t t = 1; t < nt; t++) up[t] = pthread_create(&th[t], NULL, pf_range_run, &r[t]) == 0;
    pf_range_run(&r[0]);
    int rc = r[0].rc;
    for (size_t t = 1; t < nt; t++) {
        if (up[t]) pthread_join(th[t], NULL);
        else pf_range_run(&r[t]);
        if (r[t].rc != 0) rc = -1;
    }
    return rc;
}

int gv_pf_verify_all(GV_PageFile *pf) {
    if (gv_pf_damaged(pf)) return -1;
    if (!gv_pf_pending(pf) || (pf->base == NULL && pf->in != NULL)) return 0;
    int rc = pf_verify_parallel(pf, 0, pf->pages);
    if (rc == 0) pf_all_seen(pf);
    return rc;
}

/** @brief Read an integer setting from the environment. */
static long pf_env(const char *name, long dflt) {
    const char *s = getenv(name);
    char *end = NULL;
    long v = s && *s ? strtol(s, &end, 10) : dflt;
    return s && *s && (*end != '\0' || v < 0) ? dflt : v;
}

/** @brief Read and verify the footer, checksum table and directory; 0 or -1. */
static int pf_read_meta(GV_PageFile *pf, uint64_t size) {
    uint8_t ft[PF_FOOTER];
    if (size < PF_FOOTER || pf_read(pf, ft, PF_FOOTER, size - PF_FOOTER) != 0) return -1;
    if (gv_get_u64(ft) != PF_MAGIC || gv_get_u32(ft + PF_FOOTER - 4) != pf_crc(ft, PF_FOOTER - 4)) return -1;
    uint64_t pages = gv_get_u64(ft + 8);
    uint32_t nsec = gv_get_u32(ft + 16);
    if (nsec > GV_PF_MAX_SECTIONS || pages == 0 || pages > size / GV_PF_PAGE) return -1;
    size_t tab = (size_t)pages * 4, dir = nsec * (size_t)PF_DIRENT;
    if (pages * GV_PF_PAGE + tab + dir + PF_FOOTER != size) return -1;
    uint8_t *m = (uint8_t *)gv_alloc(tab + dir);
    if (m == NULL) return -1;
    if (pf_read(pf, m, tab + dir, pages * GV_PF_PAGE) != 0 || pf_crc(m, tab + dir) != gv_get_u32(ft + 20)) {
        gv_free(m);
        return -1;
    }
    pf->pages = (size_t)pages;
    pf->len = pages * GV_PF_PAGE;
    pf->nsec = nsec;
    for (uint32_t i = 0; i < nsec; i++) {
        const uint8_t *e = m + tab + i * (size_t)PF_DIRENT;
        pf->sec[i] = (GV_PfSection){.id = gv_get_u32(e), .off = gv_get_u64(e + 8), .len = gv_get_u64(e + 16)};
        if (pf->sec[i].off > pf->len || pf->sec[i].len > pf->len - pf->sec[i].off) {
            gv_free(m);
            return -1;
        }
    }
    pf->crcs = (uint32_t *)(void *)m;
    for (size_t i = 0; i < pf->pages; i++) pf->crcs[i] = gv_get_u32(m + 4 * i);
    pf->seen = (uint64_t *)gv_calloc((pf->pages + 63) / 64, sizeof(uint64_t));
    return pf->seen ? 0 : -1;
}

GV_PageFile *gv_pf_open(FILE *in, const char *name) {
    if (!GV_LITTLE_ENDIAN || in == NULL || fseek(in, 0, SEEK_END) != 0) return NULL;
    long size = ftell(in);
    GV_PageFile *pf = size > 0 ? (GV_PageFile *)gv_calloc(1, sizeof(*pf)) : NULL;
    if (pf == NULL) return NULL;
    pf->refs = 1;
    pf->fd = -1;
    pf->in = in;
    pf->name = name ? gv_dup_cstr(name) : NULL;
#if PF_HAVE_MMAP
    int fd = fileno(in);
    if (fd >= 0 && pf_env("GV_SNAPSHOT_MMAP", 1) != 0) pf->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
#endif
    if (pf_read_meta(pf, (uint64_t)size) != 0) {
        GV_LOG_ERROR("%s: truncated or corrupt page file", name ? name : "snapshot");
        gv_pf_unref(pf);
        return NULL;
    }
#if PF_HAVE_MMAP
    if (pf->fd >= 0) {
        void *m = mmap(NULL, (size_t)pf->len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_NORESERVE, pf->fd, 0);
        if (m == MAP_FAILED) {
            close(pf->fd);
            pf->fd = -1;
        } else {
            pf->base = (uint8_t *)m;
        }
    }
#endif
    if (pf->base != NULL && pf->len <= (uint64_t)pf_env("GV_SNAPSHOT_EAGER_MB", PF_EAGER_MB) << 20 &&
        gv_pf_verify_all(pf) != 0) {
        gv_pf_unref(pf);
        return NULL;
    }
    return pf;
}

GV_PageFile *gv_pf_ref(GV_PageFile *pf) {
    if (pf) __atomic_add_fetch(&pf->refs, 1, __ATOMIC_RELAXED);
    return pf;
}

void gv_pf_unref(GV_PageFile *pf) {
    if (pf == NULL || __atomic_sub_fetch(&pf->refs, 1, __ATOMIC_ACQ_REL) > 0) return;
    PfBackground *bg = (PfBackground *)pf->bg;
    if (bg != NULL) {
        __atomic_store_n(&pf->stop, 1, __ATOMIC_RELAXED);
        if (bg->running) pthread_join(bg->thread, NULL);
        pthread_mutex_destroy(&bg->mu);
        gv_free(bg);
    }
#ifndef _WIN32
    if (pf->base != NULL) munmap(pf->base, (size_t)pf->len);
    if (pf->fd >= 0) close(pf->fd);
#endif
    for (uint32_t i = 0; i < pf->nsec; i++) gv_free(pf->sec[i].heap);
    gv_free(pf->crcs);
    gv_free(pf->seen);
    gv_free(pf->name);
    gv_free(pf);
}

/** @brief Directory entry of section @p id, or NULL. */
static GV_PfSection *pf_find(GV_PageFile *pf, uint32_t id) {
    for (uint32_t i = 0; i < pf->nsec; i++)
        if (pf->sec[i].id == id) return &pf->sec[i];
    return NULL;
}

/** @brief Copy a whole section into @p dst, verifying its pages on the way; 0 or -1. */
static int pf_copy_section(GV_PageFile *pf, const GV_PfSection *s, uint8_t *dst) {
    uint8_t *buf = (uint8_t *)gv_alloc(PF_CHUNK);
    if (buf == NULL) return -1;
    int rc = 0;
    for (uint64_t at = s->off, end = s->off + s->len; rc == 0 && at < end;) {
        uint64_t lo = at / GV_PF_PAGE * GV_PF_PAGE;
        size_t n = pf->len - lo < PF_CHUNK ? (size_t)(pf->len - lo) : PF_CHUNK;
        if (pf_read(pf, buf, n, lo) != 0) rc = pf_fail(pf, lo, "read error");
        size_t np = n / GV_PF_PAGE;
        for (size_t i = 0; rc == 0 && i < np; i++) {
            size_t p = (size_t)(lo / GV_PF_PAGE) + i;
            __atomic_fetch_and(&pf->seen[p >> 6], ~((uint64_t)1 << (p & 63)), __ATOMIC_RELAXED);
        }
        if (rc == 0) rc = pf_check(pf, (size_t)(lo / GV_PF_PAGE), np, buf);
        size_t skip = (size_t)(at - lo), take = n - skip;
        if ((uint64_t)take > end - at) take = (size_t)(end - at);
        if (rc == 0) memcpy(dst + (at - s->off), buf + skip, take);
        at += take;
    }
    gv_free(buf);
    return rc;
}

int gv_pf_reject(GV_PageFile *pf, uint64_t off) { return pf_fail(pf, off, "malformed record"); }

void *gv_pf_section(GV_PageFile *pf, uint32_t id, uint64_t *len, uint64_t *off, int heap) {
    GV_PfSection *s = pf ? pf_find(pf, id) : NULL;
    if (len) *len = s ? s->len : 0;
    if (off) *off = s ? s->off : 0;
    if (s == NULL) return NULL;
    if (pf->base != NULL) return pf->base + s->off;
    if (!heap) return s;
    if (s->heap == NULL) {
        void *h = gv_alloc((size_t)s->len + 1);
        if (h == NULL || pf_copy_section(pf, s, (uint8_t *)h) != 0) {
            gv_free(h);
            (void)pf_fail(pf, s->off, "unreadable section");
            return NULL;
        }
        s->heap = h;
    }
    return s->heap;
}

int gv_pf_verify_section(GV_PageFile *pf, uint32_t id) {
    const GV_PfSection *s = pf_find(pf, id);
    if (s == NULL || gv_pf_damaged(pf)) return -1;
    if (pf->base == NULL || s->len == 0 || !gv_pf_pending(pf)) return 0;
    return pf_verify_parallel(pf, (size_t)(s->off / GV_PF_PAGE), (size_t)((s->off + s->len - 1) / GV_PF_PAGE) + 1);
}

int gv_pf_load(GV_PageFile *pf, uint32_t id, uint64_t want, const void **out) {
    uint64_t len;
    *out = gv_pf_section(pf, id, &len, NULL, 1);
    return *out == NULL || len != want ? -1 : gv_pf_verify_section(pf, id);
}

int gv_pf_region(GV_PageFile *pf, uint32_t id, size_t cap, GV_PfRegion *rg) {
    GV_PfSection *s = pf_find(pf, id);
    memset(rg, 0, sizeof(*rg));
    if (s == NULL || s->len > cap) return -1;
    if (cap == 0) cap = 1;
#if PF_HAVE_MMAP
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    if (pf->base != NULL && s->len > 0 && s->off % page == 0 && cap <= SIZE_MAX - page) {
        size_t len = (cap + page - 1) / page * page;
        void *m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) return -1;
        if (mmap(m, (size_t)s->len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, pf->fd, (off_t)s->off) == MAP_FAILED) {
            munmap(m, len);
            return -1;
        }
        *rg = (GV_PfRegion){.addr = m, .len = len};
        return 0;
    }
#endif
    void *h = gv_aligned_alloc((cap + 63) / 64 * 64, 64);
    if (h == NULL || pf_copy_section(pf, s, (uint8_t *)h) != 0) {
        gv_aligned_free(h);
        return -1;
    }
    *rg = (GV_PfRegion){.addr = h, .len = cap, .heap = 1};
    return 0;
}

void gv_pf_region_free(GV_PageFile *pf, GV_PfRegion *rg) {
    if (rg->addr == NULL) return;
    PfBackground *bg = pf ? (PfBackground *)pf->bg : NULL;
    if (bg != NULL) {
        pthread_mutex_lock(&bg->mu);
        for (size_t i = 0; i < bg->nwork; i++)
            if (bg->work[i].addr == (char *)rg->addr) bg->work[i].addr = NULL;
        pthread_mutex_unlock(&bg->mu);
    }
    if (rg->heap) gv_aligned_free(rg->addr);
#ifndef _WIN32
    else munmap(rg->addr, rg->len);
#endif
    memset(rg, 0, sizeof(*rg));
}

int gv_pf_limit_i32(GV_PageFile *pf, uint32_t id, int32_t limit) {
    const GV_PfSection *s = pf_find(pf, id);
    if (s == NULL) return -1;
    int verified = !gv_pf_pending(pf);
    pf->i32_off = s->off;
    pf->i32_len = s->len;
    pf->i32_limit = limit;
    if (pf->base == NULL) return 0;
    for (size_t p = (size_t)(s->off / GV_PF_PAGE); (uint64_t)p * GV_PF_PAGE < s->off + s->len; p++)
        __atomic_fetch_and(&pf->seen[p >> 6], ~((uint64_t)1 << (p & 63)), __ATOMIC_RELAXED);
    __atomic_store_n(&pf->state, 0, __ATOMIC_RELEASE);
    return verified ? gv_pf_verify_all(pf) : 0;
}

/** @brief Allocate the background state on first use. */
static PfBackground *pf_background(GV_PageFile *pf) {
    if (pf->bg == NULL) {
        PfBackground *bg = (PfBackground *)gv_calloc(1, sizeof(*bg));
        if (bg == NULL) return NULL;
        pthread_mutex_init(&bg->mu, NULL);
        pf->bg = bg;
    }
    return (PfBackground *)pf->bg;
}

void gv_pf_schedule(GV_PageFile *pf, uint32_t id, const GV_PfRegion *rg, int pin) {
    const GV_PfSection *s = pf->base ? pf_find(pf, id) : NULL;
    PfBackground *bg = s ? pf_background(pf) : NULL;
    if (bg == NULL || bg->nwork == PF_SCHED) return;
    char *addr = rg == NULL ? (char *)pf->base + s->off : rg->heap ? NULL : (char *)rg->addr;
    bg->work[bg->nwork++] = (PfWork){s->off, s->len, addr, rg != NULL && pin};
}

#if PF_HAVE_MMAP
/** @brief Fault in part of scheduled work @p w while its region is still mapped. */
static void pf_populate(const GV_PageFile *pf, PfBackground *bg, const PfWork *w, uint64_t at, uint64_t n) {
    pthread_mutex_lock(&bg->mu);
#if defined(MADV_POPULATE_WRITE) && defined(MADV_POPULATE_READ)
    if (w->addr != NULL) (void)madvise(w->addr + at, (size_t)n, w->pin ? MADV_POPULATE_WRITE : MADV_POPULATE_READ);
#elif defined(__APPLE__)
    /* MADV_WILLNEED copies a writable private mapping into private memory here, so only pinned work may use it. */
    struct radvisory ra = {.ra_offset = (off_t)(w->off + at), .ra_count = (int)n};
    if (w->addr != NULL && w->pin) (void)madvise(w->addr + at, (size_t)n, MADV_WILLNEED);
    else if (w->addr != NULL) (void)fcntl(pf->fd, F_RDADVISE, &ra);
#else
    if (w->addr != NULL) (void)madvise(w->addr + at, (size_t)n, MADV_WILLNEED);
#endif
    (void)pf;
    pthread_mutex_unlock(&bg->mu);
}

/** @brief Verify and fault in the scheduled sections in order, then verify the rest of the file. */
static void *pf_bg_run(void *arg) {
    GV_PageFile *pf = (GV_PageFile *)arg;
    PfBackground *bg = (PfBackground *)pf->bg;
    uint8_t *buf = (uint8_t *)gv_alloc(PF_CHUNK);
    if (buf == NULL) return NULL;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < bg->nwork; i++) {
        PfWork *w = &bg->work[i];
        for (uint64_t at = 0; rc == 0 && at < w->len; at += PF_CHUNK) {
            uint64_t n = w->len - at < PF_CHUNK ? w->len - at : PF_CHUNK;
            size_t from = (size_t)((w->off + at) / GV_PF_PAGE), to = (size_t)((w->off + at + n - 1) / GV_PF_PAGE) + 1;
            rc = pf_verify_pages(pf, from, to, buf, PF_CHUNK / GV_PF_PAGE, &pf->stop);
            if (rc == 0) pf_populate(pf, bg, w, at, n);
        }
    }
    if (rc == 0) rc = pf_verify_pages(pf, 0, pf->pages, buf, PF_CHUNK / GV_PF_PAGE, &pf->stop);
    if (rc == 0) pf_all_seen(pf);
    gv_free(buf);
    return NULL;
}
#endif

void gv_pf_opened(GV_PageFile *pf, int background) {
    pf->in = NULL;
    if (pf->base == NULL) {
        pf_all_seen(pf);
        return;
    }
#if PF_HAVE_MMAP
    if (!background || pf_env("GV_SNAPSHOT_BACKGROUND", 1) == 0) return;
    PfBackground *bg = pf_background(pf);
    if (bg != NULL && (gv_pf_pending(pf) || bg->nwork > 0))
        bg->running = pthread_create(&bg->thread, NULL, pf_bg_run, pf) == 0;
#else
    (void)background;
#endif
}
