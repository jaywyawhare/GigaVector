#ifndef GIGAVECTOR_GV_PAGE_FILE_H
#define GIGAVECTOR_GV_PAGE_FILE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file page_file.h
 * @brief Sectioned snapshot container that is mapped at open and checksummed page by page.
 *
 * Layout: data pages, a CRC-32 per 4 KiB data page, the section directory, a fixed footer. Everything is
 * little-endian; the owner's own magic and version sit at offset 0 inside the first data page.
 *
 * Integrity guarantee:
 *  - The footer, directory and checksum table are verified by gv_pf_open(), which fails when they are damaged.
 *  - A file of at most 32 MiB (GV_SNAPSHOT_EAGER_MB overrides, in MiB) is verified completely by gv_pf_open().
 *  - In a larger file every page is verified before the first byte of it is used: readers call gv_pf_touch(),
 *    which checks the pages it has not seen yet, while a background thread checks the rest of the file
 *    (GV_SNAPSHOT_BACKGROUND=0 turns the thread off).
 *  - The first mismatch, in any page and on any thread, makes the file permanently damaged: gv_pf_touch() fails
 *    from then on and owners fail their calls instead of answering, so no answer is derived from a damaged page.
 *    Damage in a page nobody has needed yet is reported once the background thread reaches it.
 *  - A page is verified once, as read from the file at that moment. Damage that appears on disk later, after the
 *    page was dropped from the page cache, is not detected until the file is opened again.
 *
 * Without mmap (Windows, memory streams, GV_SNAPSHOT_MMAP=0) sections are read into the heap and verified while
 * the file is being opened. The file must not be modified in place while it is mapped; replacing it by rename is fine.
 */

#define GV_PF_PAGE 4096u
#define GV_PF_MAP_ALIGN 16384u
#define GV_PF_MAX_SECTIONS 32u

typedef struct {
    uint32_t id;
    uint64_t off;
    uint64_t len;
    void *heap;
} GV_PfSection;

/** Buffered writer; errors are sticky and reported by gv_pfw_finish(). */
typedef struct {
    FILE *f;
    uint8_t *buf;
    size_t fill;
    uint64_t pos;
    uint32_t *crcs;
    size_t pages;
    size_t cap;
    GV_PfSection sec[GV_PF_MAX_SECTIONS];
    uint32_t nsec;
    int open;
    int err;
} GV_PfWriter;

/** Writable private memory holding one section, with room to grow in place. */
typedef struct {
    void *addr;
    size_t len;
    int heap;
} GV_PfRegion;

typedef struct GV_PageFile {
    int state;                /**< 1 once every page is verified; read with acquire. */
    int bad;                  /**< 1 once any page failed verification. */
    int stop;
    int refs;
    int fd;
    FILE *in;                 /**< Source stream while opening without a mapping. */
    uint8_t *base;            /**< Private mapping of the data pages, or NULL. */
    uint64_t len;             /**< Bytes covered by the page checksums. */
    size_t pages;
    uint32_t *crcs;
    uint64_t *seen;           /**< One bit per verified page. */
    GV_PfSection sec[GV_PF_MAX_SECTIONS];
    uint32_t nsec;
    uint64_t i32_off, i32_len;
    int32_t i32_limit;
    void *bg;
    char *name;
} GV_PageFile;

/** @brief Start writing a page file into the empty stream @p f; 0 or -1. */
int gv_pfw_open(GV_PfWriter *w, FILE *f);

/** @brief Append @p n bytes. */
void gv_pfw_write(GV_PfWriter *w, const void *data, size_t n);
void gv_pfw_u32(GV_PfWriter *w, uint32_t v);
void gv_pfw_u64(GV_PfWriter *w, uint64_t v);

/** @brief Append a u32 length and the bytes of @p s. */
void gv_pfw_str(GV_PfWriter *w, const char *s);

/** @brief Open section @p id at a multiple of @p align (a power of two), closing the previous one. */
void gv_pfw_begin(GV_PfWriter *w, uint32_t id, size_t align);

/** @brief Bytes written to the open section so far. */
uint64_t gv_pfw_section_pos(const GV_PfWriter *w);

/** @brief Write the checksums, directory and footer and release the writer; 0, or -1 after any error. */
int gv_pfw_finish(GV_PfWriter *w);

/** @brief Open the page file in @p in (closed by the caller, right after opening); NULL when damaged or unreadable. */
GV_PageFile *gv_pf_open(FILE *in, const char *name);

GV_PageFile *gv_pf_ref(GV_PageFile *pf);
void gv_pf_unref(GV_PageFile *pf);

/** @brief Finish loading: drop the source stream, and with @p background verify what is left on a thread. */
void gv_pf_opened(GV_PageFile *pf, int background);

/**
 * @brief Section @p id (NULL and length 0 when absent); mapped bytes are unverified until touched.
 * @param heap - without a mapping, read the section into memory; 0 only reports its presence, length and offset
 */
void *gv_pf_section(GV_PageFile *pf, uint32_t id, uint64_t *len, uint64_t *off, int heap);

/** @brief Verify all of section @p id now, on several threads when it is large; 0 or -1. */
int gv_pf_verify_section(GV_PageFile *pf, uint32_t id);

/** @brief gv_pf_section() verified as a whole: 0, or -1 when absent, damaged or not exactly @p want bytes. */
int gv_pf_load(GV_PageFile *pf, uint32_t id, uint64_t want, const void **out);

/** @brief Put section @p id at the start of @p cap private writable bytes; 0 or -1. */
int gv_pf_region(GV_PageFile *pf, uint32_t id, size_t cap, GV_PfRegion *rg);
void gv_pf_region_free(GV_PageFile *pf, GV_PfRegion *rg);

/**
 * @brief Have the background thread verify section @p id and fault in @p rg, or the shared mapping when NULL.
 * @param pin - copy the pages of @p rg into private memory so they cannot be reclaimed
 */
void gv_pf_schedule(GV_PageFile *pf, uint32_t id, const GV_PfRegion *rg, int pin);

/** @brief Also reject section @p id when one of its i32 values lies outside [-1, @p limit); set before use, 0 or -1. */
int gv_pf_limit_i32(GV_PageFile *pf, uint32_t id, int32_t limit);

/** @brief Mark @p pf damaged because the record at @p off is malformed; always -1. */
int gv_pf_reject(GV_PageFile *pf, uint64_t off);

int gv_pf_touch_slow(GV_PageFile *pf, uint64_t off, uint64_t n);

/** @brief Ask the kernel to start reading the unverified pages of a range. */
void gv_pf_readahead(GV_PageFile *pf, uint64_t off, uint64_t n);

/** @brief Read @p n bytes at @p off into @p dst from the file rather than its mapping, verified first; 0 or -1. */
int gv_pf_read(GV_PageFile *pf, uint64_t off, void *dst, size_t n);

/** @brief Verify every page now; 0, or -1 when the file is damaged. */
int gv_pf_verify_all(GV_PageFile *pf);

/** @brief 1 while some pages of @p pf may still be unverified, or once it is known to be damaged. */
static inline int gv_pf_pending(const GV_PageFile *pf) {
    return pf != NULL && __atomic_load_n(&pf->state, __ATOMIC_ACQUIRE) == 0;
}

/** @brief Verify the pages under [@p off, @p off + @p n) before use; 0, or -1 when the file is damaged. */
static inline int gv_pf_touch(GV_PageFile *pf, uint64_t off, uint64_t n) {
    return gv_pf_pending(pf) ? gv_pf_touch_slow(pf, off, n) : 0;
}

/** @brief 1 once damage was found in @p pf. */
static inline int gv_pf_damaged(const GV_PageFile *pf) {
    return pf != NULL && __atomic_load_n(&pf->bad, __ATOMIC_ACQUIRE) != 0;
}

#ifdef __cplusplus
}
#endif

#endif
