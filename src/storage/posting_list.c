/**
 * @file posting_list.c
 * @brief Append-only on-disk posting lists for larger-than-RAM vector partitions.
 */

#include "storage/posting_list.h"
#include "core/memory.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>

#include "core/compat.h"
#include "core/crc32.h"
#include "core/utils.h"
#include "core/id_bitmap.h"
#include "core/log.h"
#include "core/io_batch.h"
#include "storage/db_index_ops.h"
#include "storage/disk_page_cache.h"
#include "storage/mmap.h"

#ifndef _WIN32
#include <unistd.h>
#else
#include <direct.h>
#include <io.h>
#define mkdir(path, mode) _mkdir(path)
#endif
#ifndef O_BINARY
#define O_BINARY 0
#endif

#define GV_POSTING_SEG_MAGIC       "GVPS"
#define GV_POSTING_CAT_MAGIC       "GVPC"
#define GV_POSTING_CAT_VERSION     4u   /**< v2 adds commit_counter, v3 adds log_gen, v4 adds extent refs. */
#define GV_POSTING_CAT_LOG_SUFFIX  ".log"
#define GV_POSTING_CAT_LOG_MAGIC   0x4C434756u  /**< "VGCL" */
#define GV_POSTING_CAT_LOG_MAGIC2  0x324C4356u  /**< "VCL2": records that also drop segments and name extents. */
#define GV_POSTING_CAT_LOG_MIN_COMPACT (1u << 20)
#define GV_POSTING_SEG_FMT_V1      1u
#define GV_POSTING_SEG_FMT_V2      2u
#define GV_POSTING_SEG_FMT_V3      3u
#define GV_POSTING_SEG_FMT_CODED   4u
#define GV_POSTING_SEG_HDR_SIZE    64u
#define GV_POSTING_CODED_HDR       128u
#define GV_POSTING_EXTENT_BYTES    (256u * 1024u * 1024u)
#define GV_POSTING_ENCODE_WINDOW   (32u * 1024u * 1024u)
#define GV_POSTING_MAX_OPEN_EXTENTS 96u
#define GV_POSTING_FOLD_RUN        8u
#define GV_POSTING_DEFER_COMMITS   512u
#define GV_POSTING_DEFER_BYTES     (32u * 1024u * 1024u)
#define GV_POSTING_ENTRY_HDR_V12   16u
#define GV_POSTING_ENTRY_HDR_V3    24u
#define GV_POSTING_MAX_SEGMENT_BYTES (2u * 1024u * 1024u)
#define GV_POSTING_CAT_HDR_SIZE    16u
#define GV_POSTING_HDR_PAYLOAD_OFF 40u
#define GV_POSTING_HDR_PQ_M_OFF    44u
#define GV_POSTING_DEFAULT_CACHE_MB 64u

typedef struct {
    uint64_t head_id;
    uint64_t sequence;
    uint64_t byte_len;
    uint32_t live_count;
    uint32_t records;       /**< Entries, 0 when unknown (legacy segments). */
    uint32_t hot_len;       /**< Header plus hot region of a coded segment. */
    uint64_t extent;        /**< Extent holding a coded segment; 0 for a segment with its own file. */
    uint64_t offset;
    char *rel_path;
} PostingSegmentRef;

typedef struct {
    uint64_t id;
    uint64_t size;
    uint64_t live;
    uint64_t last_use;
    unsigned pins;
    int fd;
} PostingExtent;

struct GV_PostingCatalog {
    char *base_dir;
    size_t sector_size;
    PostingSegmentRef *segments;
    size_t segment_count;
    size_t segment_cap;
    GV_DiskPageCache *page_cache;
    GV_DiskPageCache *shared_cache;
    int auto_live_count;
    int reconcile_depth;
    uint64_t commit_counter;   /**< Monotonic MVCC commit timestamp source. */
    uint64_t log_gen;          /**< Generation stamped on catalog log records; the snapshot covers lower ones. */
    uint64_t log_bytes;        /**< Current size of the catalog append log. */
    uint64_t snapshot_bytes;   /**< Size of the last full catalog snapshot. */
    int force_snapshot;        /**< 1: the next record becomes a snapshot. 2: so does the next flush, the files may hold a failed commit. */
    pthread_mutex_t extent_mu; /**< Guards the open handles, pins and last_use of extents. */
    PostingExtent **extents;   /**< Sorted by id. */
    size_t extent_count;
    size_t extent_cap;
    size_t extent_open;
    uint64_t extent_clock;
    uint64_t next_extent;
    PostingExtent *write_extent;
    int deferred;              /**< Commits become durable at the next flush instead of at once. */
    int broken;                /**< Segments already committed may never have reached the disk; nothing more is accepted. */
    int fresh_extent;          /**< No durable catalog names the write extent yet. */
    uint8_t *pending;          /**< Log records of the commits waiting for a flush. */
    size_t pending_len;
    size_t pending_cap;
    size_t pending_commits;
    uint64_t unsynced;         /**< Extent bytes written since the last flush. */
    char **doomed;             /**< Files the durable catalog may still name; the next flush deletes them. */
    size_t doomed_count;
    size_t doomed_cap;
};

typedef struct {
    uint32_t format_version;
    uint32_t entry_count;
    uint32_t dimension;
    uint8_t payload_type;
    uint32_t pq_m;
    size_t extension_bytes;
    size_t entries_offset;
    size_t entry_stride;
} PostingSegInfo;

typedef struct {
    GV_PostingVisitFn fn;
    void *ctx;
    const uint8_t *seg_data;
    PostingSegInfo info;
    const float *sq8_min;
    const float *sq8_max;
    const float *pq_codebook;
    float *scratch;
} PostingParseCtx;

static int posting_catalog_reconcile_head_live_counts(GV_PostingCatalog *cat,
                                                      uint64_t head_id);
static int posting_coded_visit_buffer(const uint8_t *data, size_t len, size_t max_dimension, GV_PostingVisitFn fn,
                                      void *ctx);
static int posting_coded_visit(GV_PostingCatalog *cat, const PostingSegmentRef *ref, GV_PostingVisitFn fn, void *ctx);
static int posting_extents_attach(GV_PostingCatalog *cat);
static void posting_extents_close(GV_PostingCatalog *cat);
static void posting_segment_forget(GV_PostingCatalog *cat, const PostingSegmentRef *ref, int unlink_file);
static int posting_extents_sync(GV_PostingCatalog *cat);
static void posting_delete_doomed(GV_PostingCatalog *cat);

static const float *posting_bytes_as_floats(const uint8_t *bytes)
{
    const float *out;
    memcpy(&out, &bytes, sizeof(out));
    return out;
}

static int posting_file_sync(FILE *f)
{
    if (fflush(f) != 0) return -1;
    return gv_fsync_file(f) == 0 ? 0 : -1;
}

static int posting_mkdir_p(const char *path)
{
    if (mkdir(path, 0700) == 0 || errno == EEXIST) return 0;
    return -1;
}

static int posting_join_path(char *buf, size_t buflen, const char *a, const char *b)
{
    if (!buf || buflen == 0 || !a || !b) return -1;
    int n = snprintf(buf, buflen, "%s/%s", a, b);
    return (n < 0 || (size_t)n >= buflen) ? -1 : 0;
}

static size_t posting_align_up(size_t value, size_t align)
{
    if (align == 0) return value;
    return (value + align - 1) / align * align;
}

static GV_DiskPageCache *posting_active_cache(const GV_PostingCatalog *cat)
{
    if (!cat) return NULL;
    return cat->shared_cache ? cat->shared_cache : cat->page_cache;
}

static int posting_cache_make_key(char *key, size_t keylen, const char *path)
{
    int n = snprintf(key, keylen, "post:%s", path);
    if (n < 0 || (size_t)n >= keylen) return -1;
    return 0;
}

static size_t posting_payload_bytes(uint8_t payload_type, size_t dimension, uint32_t pq_m)
{
    switch (payload_type) {
    case GV_POSTING_PAYLOAD_SQ8: return dimension;
    case GV_POSTING_PAYLOAD_PQ:  return pq_m;
    default:                     return dimension * sizeof(float);
    }
}

static size_t posting_entry_hdr_bytes(uint32_t format_version)
{
    return (format_version >= GV_POSTING_SEG_FMT_V3) ? GV_POSTING_ENTRY_HDR_V3
                                                     : GV_POSTING_ENTRY_HDR_V12;
}

static size_t posting_entry_stride_fmt(uint32_t format_version, uint8_t payload_type,
                                       size_t dimension, uint32_t pq_m)
{
    return posting_entry_hdr_bytes(format_version) +
           posting_payload_bytes(payload_type, dimension, pq_m);
}

static size_t posting_extension_bytes(uint8_t payload_type, size_t dimension, uint32_t pq_m)
{
    switch (payload_type) {
    case GV_POSTING_PAYLOAD_SQ8:
        return 2u * dimension * sizeof(float);
    case GV_POSTING_PAYLOAD_PQ:
        if (pq_m == 0 || dimension % pq_m != 0) return 0;
        return (size_t)pq_m * 256u * (dimension / pq_m) * sizeof(float);
    default:
        return 0;
    }
}

static void posting_sq8_quant_row(const float *data, size_t dim,
                                  const float *min_vals, const float *max_vals,
                                  uint8_t *codes)
{
    for (size_t d = 0; d < dim; ++d) {
        float range = max_vals[d] - min_vals[d];
        float norm = range > 1e-8f ? (data[d] - min_vals[d]) / range : 0.f;
        int code = (int)(norm * 255.f + 0.5f);
        if (code < 0) code = 0;
        if (code > 255) code = 255;
        codes[d] = (uint8_t)code;
    }
}

static void posting_sq8_dequant_row(const uint8_t *codes, size_t dim,
                                    const float *min_vals, const float *max_vals,
                                    float *out)
{
    for (size_t d = 0; d < dim; ++d) {
        float t = (float)codes[d] / 255.f;
        out[d] = min_vals[d] + t * (max_vals[d] - min_vals[d]);
    }
}

static void posting_pq_dequant_row(const uint8_t *codes, uint32_t pq_m, size_t dimension,
                                   const float *codebook, float *out)
{
    if (!codes || !codebook || pq_m == 0 || dimension % pq_m != 0) return;
    size_t dsub = dimension / pq_m;
    for (uint32_t mi = 0; mi < pq_m; ++mi) {
        uint8_t code = codes[mi];
        const float *centroid =
            codebook + (size_t)mi * 256u * dsub + (size_t)code * dsub;
        memcpy(out + mi * dsub, centroid, dsub * sizeof(float));
    }
}

static void posting_compute_sq8_minmax(const GV_PostingWriteEntry *entries, size_t entry_count,
                                       size_t dimension, float *min_vals, float *max_vals)
{
    for (size_t d = 0; d < dimension; ++d) {
        min_vals[d] = FLT_MAX;
        max_vals[d] = -FLT_MAX;
    }
    for (size_t i = 0; i < entry_count; ++i) {
        if (!entries[i].data) continue;
        for (size_t d = 0; d < dimension; ++d) {
            float v = entries[i].data[d];
            if (v < min_vals[d]) min_vals[d] = v;
            if (v > max_vals[d]) max_vals[d] = v;
        }
    }
}

static uint64_t posting_next_sequence(const GV_PostingCatalog *cat, uint64_t head_id)
{
    uint64_t next = 0;
    for (size_t i = 0; i < cat->segment_count; ++i) {
        if (cat->segments[i].head_id == head_id && cat->segments[i].sequence >= next) {
            next = cat->segments[i].sequence + 1;
        }
    }
    return next;
}

static int posting_segment_ref_cmp(const void *a, const void *b)
{
    const PostingSegmentRef *sa = (const PostingSegmentRef *)a;
    const PostingSegmentRef *sb = (const PostingSegmentRef *)b;
    if (sa->head_id != sb->head_id) return (sa->head_id < sb->head_id) ? -1 : 1;
    if (sa->sequence != sb->sequence) return (sa->sequence < sb->sequence) ? -1 : 1;
    return 0;
}

static void posting_free_segment_refs(PostingSegmentRef *refs, size_t count)
{
    if (!refs) return;
    for (size_t i = 0; i < count; ++i) gv_free(refs[i].rel_path);
    gv_free(refs);
}

static int posting_catalog_add_ref(GV_PostingCatalog *cat, const PostingSegmentRef *ref)
{
    if (cat->segment_count >= cat->segment_cap) {
        size_t new_cap = cat->segment_cap ? cat->segment_cap * 2 : 16;
        PostingSegmentRef *tmp =
            (PostingSegmentRef *)gv_realloc(cat->segments, new_cap * sizeof(PostingSegmentRef));
        if (!tmp) return -1;
        cat->segments = tmp;
        cat->segment_cap = new_cap;
    }
    cat->segments[cat->segment_count] = *ref;
    cat->segments[cat->segment_count].rel_path = ref->rel_path ? gv_dup_cstr(ref->rel_path) : NULL;
    if (ref->rel_path && !cat->segments[cat->segment_count].rel_path) return -1;
    cat->segment_count++;
    return 0;
}

static void posting_write_segment_header(uint8_t *hdr, uint64_t head_id, uint64_t sequence,
                                         uint32_t entry_count, uint32_t dimension,
                                         uint32_t entries_crc, uint8_t payload_type,
                                         uint32_t pq_m)
{
    memset(hdr, 0, GV_POSTING_SEG_HDR_SIZE);
    memcpy(hdr, GV_POSTING_SEG_MAGIC, 4);
    uint32_t version = GV_POSTING_SEG_FMT_V3;
    memcpy(hdr + 4, &version, 4);
    memcpy(hdr + 8, &head_id, 8);
    memcpy(hdr + 16, &sequence, 8);
    memcpy(hdr + 24, &entry_count, 4);
    memcpy(hdr + 28, &dimension, 4);
    memcpy(hdr + 32, &entries_crc, 4);
    hdr[GV_POSTING_HDR_PAYLOAD_OFF] = payload_type;
    memcpy(hdr + GV_POSTING_HDR_PQ_M_OFF, &pq_m, 4);
    uint32_t header_crc = gv_crc32(hdr, 36);
    memcpy(hdr + 36, &header_crc, 4);
}

static int posting_parse_seg_info(const uint8_t *hdr, size_t file_len, size_t sector_size,
                                  size_t max_dimension, PostingSegInfo *info)
{
    if (!hdr || !info || file_len < GV_POSTING_SEG_HDR_SIZE) return -1;
    if (memcmp(hdr, GV_POSTING_SEG_MAGIC, 4) != 0) return -1;

    uint32_t stored_hdr_crc = 0;
    memcpy(&stored_hdr_crc, hdr + 36, 4);
    if (stored_hdr_crc != gv_crc32(hdr, 36)) return -1;

    memset(info, 0, sizeof(*info));
    memcpy(&info->format_version, hdr + 4, 4);
    if (info->format_version != GV_POSTING_SEG_FMT_V1 &&
        info->format_version != GV_POSTING_SEG_FMT_V2 &&
        info->format_version != GV_POSTING_SEG_FMT_V3) {
        return -1;
    }

    memcpy(&info->entry_count, hdr + 24, 4);
    memcpy(&info->dimension, hdr + 28, 4);
    if (info->dimension == 0 ||
        (max_dimension > 0 && info->dimension > max_dimension) ||
        info->entry_count > 10000000u) {
        return -1;
    }

    if (info->format_version == GV_POSTING_SEG_FMT_V1) {
        info->payload_type = GV_POSTING_PAYLOAD_FLOAT;
        info->pq_m = 0;
    } else {
        info->payload_type = hdr[GV_POSTING_HDR_PAYLOAD_OFF];
        memcpy(&info->pq_m, hdr + GV_POSTING_HDR_PQ_M_OFF, 4);
        if (info->payload_type > GV_POSTING_PAYLOAD_PQ) return -1;
    }

    if (sector_size == 0) sector_size = GV_DISK_SECTOR_SIZE_DEFAULT;
    info->extension_bytes = posting_extension_bytes(info->payload_type, info->dimension, info->pq_m);
    if (info->payload_type == GV_POSTING_PAYLOAD_PQ && info->extension_bytes == 0) return -1;

    if (info->format_version == GV_POSTING_SEG_FMT_V1) {
        info->entries_offset = posting_align_up(GV_POSTING_SEG_HDR_SIZE, sector_size);
    } else {
        info->entries_offset = posting_align_up(GV_POSTING_SEG_HDR_SIZE + info->extension_bytes,
                                                sector_size);
    }
    info->entry_stride = posting_entry_stride_fmt(info->format_version, info->payload_type,
                                                  info->dimension, info->pq_m);
    return 0;
}

static int posting_visit_entry(PostingParseCtx *pc, size_t off)
{
    GV_PostingEntry entry;
    memset(&entry, 0, sizeof(entry));
    const uint8_t *data = pc->seg_data;
    memcpy(&entry.vector_id, data + off, 8);

    if (pc->info.format_version >= GV_POSTING_SEG_FMT_V3) {
        entry.flags = data[off + 8];
        memcpy(&entry.version, data + off + 12, 4);
        memcpy(&entry.commit_ts, data + off + 16, 8);
    } else {
        entry.version = data[off + 8];
        entry.flags = data[off + 9];
        entry.commit_ts = 0;
    }
    entry.dimension = pc->info.dimension;
    entry.payload_type = pc->info.payload_type;

    size_t payload_off = off + posting_entry_hdr_bytes(pc->info.format_version);
    switch (pc->info.payload_type) {
    case GV_POSTING_PAYLOAD_FLOAT:
        entry.data = posting_bytes_as_floats(data + payload_off);
        break;
    case GV_POSTING_PAYLOAD_SQ8:
        entry.codes = data + payload_off;
        entry.code_len = pc->info.dimension;
        if (pc->sq8_min && pc->sq8_max && pc->scratch) {
            posting_sq8_dequant_row(entry.codes, pc->info.dimension,
                                    pc->sq8_min, pc->sq8_max, pc->scratch);
            entry.data = pc->scratch;
        }
        break;
    case GV_POSTING_PAYLOAD_PQ:
        entry.codes = data + payload_off;
        entry.code_len = pc->info.pq_m;
        if (pc->pq_codebook && pc->scratch && entry.codes) {
            posting_pq_dequant_row(entry.codes, pc->info.pq_m, pc->info.dimension,
                                   pc->pq_codebook, pc->scratch);
            entry.data = pc->scratch;
        }
        break;
    default:
        return -1;
    }

    return pc->fn ? pc->fn(pc->ctx, &entry) : 0;
}

static int posting_segment_parse_buffer_impl(const uint8_t *data, size_t len,
                                             size_t sector_size, size_t max_dimension,
                                             GV_PostingVisitFn fn, void *ctx)
{
    if (!data || len == 0) return -1;
    if (len >= 8 && memcmp(data, GV_POSTING_SEG_MAGIC, 4) == 0 && gv_get_u32(data + 4) == GV_POSTING_SEG_FMT_CODED) {
        return posting_coded_visit_buffer(data, len, max_dimension, fn, ctx);
    }

    PostingSegInfo info;
    if (posting_parse_seg_info(data, len, sector_size, max_dimension, &info) != 0) return -1;

    size_t entries_size = (size_t)info.entry_count * info.entry_stride;
    if (info.entries_offset > len || entries_size > len - info.entries_offset) return -1;

    uint32_t entries_crc = 0;
    memcpy(&entries_crc, data + 32, 4);
    if (entries_crc != gv_crc32(data + info.entries_offset, entries_size)) return -1;

    const float *sq8_min = NULL;
    const float *sq8_max = NULL;
    const float *pq_codebook = NULL;
    if (info.payload_type == GV_POSTING_PAYLOAD_SQ8) {
        sq8_min = posting_bytes_as_floats(data + GV_POSTING_SEG_HDR_SIZE);
        sq8_max = sq8_min + info.dimension;
    } else if (info.payload_type == GV_POSTING_PAYLOAD_PQ) {
        pq_codebook = posting_bytes_as_floats(data + GV_POSTING_SEG_HDR_SIZE);
    }

    float *scratch = NULL;
    if (fn && (info.payload_type == GV_POSTING_PAYLOAD_SQ8 ||
               info.payload_type == GV_POSTING_PAYLOAD_PQ)) {
        scratch = (float *)gv_alloc(info.dimension * sizeof(float));
        if (!scratch) return -1;
    }

    PostingParseCtx pc = {
        .fn = fn, .ctx = ctx, .seg_data = data, .info = info,
        .sq8_min = sq8_min, .sq8_max = sq8_max, .pq_codebook = pq_codebook,
        .scratch = scratch
    };

    size_t off = info.entries_offset;
    int rc = 0;
    for (uint32_t i = 0; i < info.entry_count; ++i) {
        if (off + info.entry_stride > len) { rc = -1; break; }
        if (posting_visit_entry(&pc, off) != 0) { rc = -1; break; }
        off += info.entry_stride;
    }
    gv_free(scratch);
    return rc;
}

int posting_segment_parse_buffer(const uint8_t *data, size_t len, size_t max_dimension,
                                 GV_PostingVisitFn fn, void *ctx)
{
    return posting_segment_parse_buffer_impl(data, len, 0, max_dimension, fn, ctx);
}

int posting_segment_encode(uint64_t head_id, uint64_t sequence,
                           const GV_PostingWriteEntry *entries, size_t entry_count,
                           size_t dimension, size_t sector_size,
                           uint8_t **out_buf, size_t *out_len)
{
    GV_PostingSegmentParams params = { .payload_type = GV_POSTING_PAYLOAD_FLOAT };
    return posting_segment_encode_ex(head_id, sequence, entries, entry_count, dimension,
                                     sector_size, &params, 0, out_buf, out_len);
}

int posting_segment_encode_ex(uint64_t head_id, uint64_t sequence,
                              const GV_PostingWriteEntry *entries, size_t entry_count,
                              size_t dimension, size_t sector_size,
                              const GV_PostingSegmentParams *params,
                              uint64_t commit_ts,
                              uint8_t **out_buf, size_t *out_len)
{
    if (!out_buf || !out_len || dimension == 0) return -1;
    if (entry_count > 0 && !entries) return -1;

    GV_PostingSegmentParams local = { .payload_type = GV_POSTING_PAYLOAD_FLOAT };
    if (params) local = *params;
    if (sector_size == 0) sector_size = GV_DISK_SECTOR_SIZE_DEFAULT;

    uint8_t payload_type = (uint8_t)local.payload_type;
    uint32_t pq_m = local.pq_m;
    if (payload_type == GV_POSTING_PAYLOAD_PQ) {
        if (pq_m == 0 || dimension % pq_m != 0 || !local.pq_codebook) return -1;
    }

    size_t extension = posting_extension_bytes(payload_type, dimension, pq_m);
    size_t entries_offset = posting_align_up(GV_POSTING_SEG_HDR_SIZE + extension, sector_size);
    size_t entry_stride = posting_entry_stride_fmt(GV_POSTING_SEG_FMT_V3, payload_type, dimension, pq_m);
    size_t entries_size = entry_count * entry_stride;
    size_t total = posting_align_up(entries_offset + entries_size, sector_size);

    uint8_t *buf = (uint8_t *)gv_calloc(1, total);
    if (!buf) return -1;

    float *sq8_min = NULL;
    float *sq8_max = NULL;
    if (payload_type == GV_POSTING_PAYLOAD_SQ8 && entry_count > 0) {
        sq8_min = (float *)gv_alloc(2u * dimension * sizeof(float));
        if (!sq8_min) { gv_free(buf); return -1; }
        sq8_max = sq8_min + dimension;
        posting_compute_sq8_minmax(entries, entry_count, dimension, sq8_min, sq8_max);
        memcpy(buf + GV_POSTING_SEG_HDR_SIZE, sq8_min, 2u * dimension * sizeof(float));
    } else if (payload_type == GV_POSTING_PAYLOAD_PQ) {
        memcpy(buf + GV_POSTING_SEG_HDR_SIZE, local.pq_codebook, extension);
    }

    size_t off = entries_offset;
    for (size_t i = 0; i < entry_count; ++i) {
        memcpy(buf + off, &entries[i].vector_id, 8);
        buf[off + 8] = entries[i].flags;
        memcpy(buf + off + 12, &entries[i].version, 4);
        uint64_t cts = entries[i].commit_ts ? entries[i].commit_ts : commit_ts;
        memcpy(buf + off + 16, &cts, 8);

        uint8_t *payload = buf + off + GV_POSTING_ENTRY_HDR_V3;
        switch (payload_type) {
        case GV_POSTING_PAYLOAD_FLOAT:
            if (!entries[i].data) { gv_free(buf); gv_free(sq8_min); return -1; }
            memcpy(payload, entries[i].data, dimension * sizeof(float));
            break;
        case GV_POSTING_PAYLOAD_SQ8:
            if (!entries[i].data) { gv_free(buf); gv_free(sq8_min); return -1; }
            posting_sq8_quant_row(entries[i].data, dimension, sq8_min, sq8_max, payload);
            break;
        case GV_POSTING_PAYLOAD_PQ:
            if (!entries[i].codes) { gv_free(buf); gv_free(sq8_min); return -1; }
            memcpy(payload, entries[i].codes, pq_m);
            break;
        }
        off += entry_stride;
    }

    uint32_t entries_crc = gv_crc32(buf + entries_offset, entries_size);
    posting_write_segment_header(buf, head_id, sequence, (uint32_t)entry_count,
                                 (uint32_t)dimension, entries_crc, payload_type, pq_m);
    gv_free(sq8_min);
    *out_buf = buf;
    *out_len = total;
    return 0;
}

static int posting_read_file_bytes(const char *path, uint8_t **out_buf, size_t *out_len)
{
    GV_MMap *mm = mmap_open_readonly(path);
    if (mm) {
        const void *data = mmap_data(mm);
        size_t size = mmap_size(mm);
        if (!data || size == 0) { mmap_close(mm); return -1; }
        uint8_t *copy = (uint8_t *)gv_alloc(size);
        if (!copy) { mmap_close(mm); return -1; }
        memcpy(copy, data, size);
        mmap_close(mm);
        *out_buf = copy;
        *out_len = size;
        return 0;
    }

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return -1; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t *buf = (uint8_t *)gv_alloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        gv_free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out_buf = buf;
    *out_len = (size_t)sz;
    return 0;
}

/** @brief Visit the entries of the segment file at @p path, going through the page cache when it is enabled. */
static int posting_segment_visit_file(GV_PostingCatalog *cat, const char *path, GV_PostingVisitFn fn, void *ctx)
{
    GV_DiskPageCache *cache = posting_active_cache(cat);
    GV_DiskPageCacheStats stats = {0};
    if (cache) gv_disk_page_cache_get_stats(cache, &stats);
    char key[1024];
    size_t len = 0;
    int caching = stats.max_bytes > 0 && posting_cache_make_key(key, sizeof(key), path) == 0;
    if (caching) {
        const uint8_t *cached = gv_disk_page_cache_lookup(cache, key, &len);
        if (cached && len > 0) return posting_segment_parse_buffer_impl(cached, len, cat->sector_size, 0, fn, ctx);
    }
    uint8_t *buf = NULL;
    if (posting_read_file_bytes(path, &buf, &len) != 0) return -1;
    int rc = posting_segment_parse_buffer_impl(buf, len, cat->sector_size, 0, fn, ctx);
    if (caching) (void)gv_disk_page_cache_insert(cache, key, buf, len);
    gv_free(buf);
    return rc;
}

static int posting_buf_append(uint8_t **buf, size_t *len, size_t *cap,
                              const void *src, size_t n)
{
    if (*len + n > *cap) {
        size_t new_cap = *cap ? *cap * 2 : 256;
        while (new_cap < *len + n) new_cap *= 2;
        uint8_t *tmp = (uint8_t *)gv_realloc(*buf, new_cap);
        if (!tmp) return -1;
        *buf = tmp;
        *cap = new_cap;
    }
    memcpy(*buf + *len, src, n);
    *len += n;
    return 0;
}

/** @brief Append the serialized form of @p r, shared by snapshot v4 and log v2. */
static int posting_ref_append(uint8_t **buf, size_t *len, size_t *cap, const PostingSegmentRef *r)
{
    size_t pl = r->rel_path ? strlen(r->rel_path) : 0;
    if (pl > 65535u) return -1;
    uint8_t fixed[54];
    uint16_t plen = (uint16_t)pl;
    gv_put_u64(fixed, r->head_id);
    gv_put_u64(fixed + 8, r->sequence);
    gv_put_u64(fixed + 16, r->byte_len);
    gv_put_u32(fixed + 24, r->live_count);
    gv_put_u32(fixed + 28, r->records);
    gv_put_u32(fixed + 32, r->hot_len);
    gv_put_u64(fixed + 36, r->extent);
    gv_put_u64(fixed + 44, r->offset);
    memcpy(fixed + 52, &plen, 2);
    if (posting_buf_append(buf, len, cap, fixed, sizeof(fixed)) != 0) return -1;
    return plen ? posting_buf_append(buf, len, cap, r->rel_path, plen) : 0;
}

/** @brief Decode one ref written by posting_ref_append (or the older layout) at @p *p; rel_path is owned by the caller. */
static int posting_ref_parse(const uint8_t **p, const uint8_t *end, int extended, PostingSegmentRef *r)
{
    const uint8_t *q = *p;
    size_t fixed = extended ? 54 : 30;
    memset(r, 0, sizeof(*r));
    if ((size_t)(end - q) < fixed) return -1;
    r->head_id = gv_get_u64(q);
    r->sequence = gv_get_u64(q + 8);
    r->byte_len = gv_get_u64(q + 16);
    r->live_count = gv_get_u32(q + 24);
    if (extended) {
        r->records = gv_get_u32(q + 28);
        r->hot_len = gv_get_u32(q + 32);
        r->extent = gv_get_u64(q + 36);
        r->offset = gv_get_u64(q + 44);
    }
    uint16_t plen;
    memcpy(&plen, q + fixed - 2, 2);
    q += fixed;
    if ((size_t)(end - q) < plen || (r->extent == 0) != (plen > 0)) return -1;
    if (plen > 0) {
        r->rel_path = (char *)gv_alloc((size_t)plen + 1);
        if (!r->rel_path) return -1;
        memcpy(r->rel_path, q, plen);
        r->rel_path[plen] = '\0';
    }
    *p = q + plen;
    return 0;
}

static int posting_catalog_write_file(const GV_PostingCatalog *cat, const char *path)
{
    size_t cap = 256;
    size_t len = 0;
    uint8_t *buf = (uint8_t *)gv_alloc(cap);
    if (!buf) return -1;

    if (posting_buf_append(&buf, &len, &cap, GV_POSTING_CAT_MAGIC, 4) != 0) goto fail;
    uint32_t version = GV_POSTING_CAT_VERSION;
    if (posting_buf_append(&buf, &len, &cap, &version, 4) != 0) goto fail;
    uint64_t seg_count = (uint64_t)cat->segment_count;
    if (posting_buf_append(&buf, &len, &cap, &seg_count, 8) != 0) goto fail;
    if (posting_buf_append(&buf, &len, &cap, &cat->commit_counter, 8) != 0) goto fail;
    if (posting_buf_append(&buf, &len, &cap, &cat->log_gen, 8) != 0) goto fail;

    for (size_t i = 0; i < cat->segment_count; ++i) {
        if (posting_ref_append(&buf, &len, &cap, &cat->segments[i]) != 0) goto fail;
    }

    uint32_t file_crc = gv_crc32(buf, len);
    if (posting_buf_append(&buf, &len, &cap, &file_crc, 4) != 0) goto fail;

    FILE *f = fopen(path, "wb");
    if (!f) goto fail;
    int ok = fwrite(buf, 1, len, f) == len && posting_file_sync(f) == 0;
    if (fclose(f) != 0) ok = 0;
    gv_free(buf);
    if (ok) ((GV_PostingCatalog *)cat)->snapshot_bytes = len;
    return ok ? 0 : -1;

fail:
    gv_free(buf);
    return -1;
}

/** @brief Path of the catalog append log. */
static int posting_catalog_log_path(const GV_PostingCatalog *cat, char *buf, size_t buflen)
{
    char base[1024];
    if (posting_join_path(base, sizeof(base), cat->base_dir, GV_POSTING_CATALOG_FILENAME) != 0) return -1;
    return snprintf(buf, buflen, "%s%s", base, GV_POSTING_CAT_LOG_SUFFIX) < (int)buflen ? 0 : -1;
}

int posting_catalog_save(GV_PostingCatalog *cat)
{
    if (!cat || !cat->base_dir || posting_extents_sync(cat) != 0) return -1;
    char tmp_path[1024], final_path[1024];
    if (posting_join_path(final_path, sizeof(final_path), cat->base_dir,
                          GV_POSTING_CATALOG_FILENAME) != 0) {
        return -1;
    }
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", final_path) >= (int)sizeof(tmp_path)) return -1;
    if (posting_catalog_write_file(cat, tmp_path) != 0) {
        remove(tmp_path);
        return -1;
    }
    if (gv_rename_replace(tmp_path, final_path) != 0) { remove(tmp_path); return -1; }
    if (gv_fsync_parent_dir(final_path) != 0) {
        cat->force_snapshot = 2;
        return -1;
    }
    cat->log_gen++;
    cat->log_bytes = 0;
    cat->force_snapshot = 0;
    char log_path[1100];
    if (posting_catalog_log_path(cat, log_path, sizeof(log_path)) == 0) (void)remove(log_path);
    cat->pending_len = cat->pending_commits = 0;
    posting_delete_doomed(cat);
    return 0;
}

/** @brief Cut the file at @p path to @p size bytes; 0 or -1. */
static int posting_truncate(const char *path, uint64_t size)
{
#ifndef _WIN32
    return truncate(path, (off_t)size);
#else
    int fd = open(path, O_RDWR | O_BINARY);
    int rc = fd >= 0 && _chsize_s(fd, (long long)size) == 0 ? 0 : -1;
    if (fd >= 0) close(fd);
    return rc;
#endif
}

/**
 * @brief Queue one log record: @p dropped and @p added refs, plus the live counts of the segments of
 * @p live_head unless it is NULL.
 */
static int posting_catalog_log_queue(GV_PostingCatalog *cat, const PostingSegmentRef *dropped, size_t n_drop,
                                     const PostingSegmentRef *added, size_t n_add, const uint64_t *live_head)
{
    size_t start = cat->pending_len, len = start;
    uint32_t nl = 0;
    for (size_t i = 0; live_head && i < cat->segment_count; ++i) nl += cat->segments[i].head_id == *live_head;
    uint8_t head[36];
    gv_put_u32(head, GV_POSTING_CAT_LOG_MAGIC2);
    gv_put_u32(head + 4, 0);
    gv_put_u64(head + 8, cat->log_gen);
    gv_put_u64(head + 16, cat->commit_counter);
    gv_put_u32(head + 24, (uint32_t)n_drop);
    gv_put_u32(head + 28, (uint32_t)n_add);
    gv_put_u32(head + 32, nl);
    int ok = n_drop <= UINT32_MAX && n_add <= UINT32_MAX &&
             posting_buf_append(&cat->pending, &len, &cat->pending_cap, head, sizeof(head)) == 0;
    for (size_t i = 0; ok && i < n_drop; ++i) {
        gv_put_u64(head, dropped[i].head_id);
        gv_put_u64(head + 8, dropped[i].sequence);
        ok = posting_buf_append(&cat->pending, &len, &cat->pending_cap, head, 16) == 0;
    }
    for (size_t i = 0; ok && i < n_add; ++i) ok = posting_ref_append(&cat->pending, &len, &cat->pending_cap, &added[i]) == 0;
    for (size_t i = 0; ok && live_head && i < cat->segment_count; ++i) {
        const PostingSegmentRef *r = &cat->segments[i];
        if (r->head_id != *live_head) continue;
        gv_put_u64(head, r->head_id);
        gv_put_u64(head + 8, r->sequence);
        gv_put_u32(head + 16, r->live_count);
        ok = posting_buf_append(&cat->pending, &len, &cat->pending_cap, head, 20) == 0;
    }
    size_t body = len - start - 8;
    if (!ok || body > UINT32_MAX) return -1;
    gv_put_u32(cat->pending + start + 4, (uint32_t)body);
    gv_put_u32(head, gv_crc32(cat->pending + start + 8, body));
    if (posting_buf_append(&cat->pending, &len, &cat->pending_cap, head, 4) != 0) return -1;
    cat->pending_len = len;
    cat->pending_commits++;
    return 0;
}

/** @brief Durably append the queued records to the log; on failure the log is cut back to what it held. */
static int posting_catalog_log_write(GV_PostingCatalog *cat)
{
    char path[1100];
    if (posting_catalog_log_path(cat, path, sizeof(path)) != 0) return -1;
    int fresh = cat->log_bytes == 0;
    FILE *f = fopen(path, fresh ? "wb" : "ab");
    if (!f) return -1;
    int ok = fwrite(cat->pending, 1, cat->pending_len, f) == cat->pending_len && posting_file_sync(f) == 0;
    if (fclose(f) != 0) ok = 0;
    if (ok && fresh && gv_fsync_parent_dir(path) != 0) ok = 0;
    if (!ok) {
        if (posting_truncate(path, cat->log_bytes) != 0) cat->force_snapshot = 2;
        return -1;
    }
    cat->log_bytes += cat->pending_len;
    cat->pending_len = cat->pending_commits = 0;
    return 0;
}

int posting_catalog_flush(GV_PostingCatalog *cat)
{
    if (!cat || cat->broken) return -1;
    if (cat->pending_len > 0 || cat->force_snapshot == 2) {
        uint64_t compact_at = cat->snapshot_bytes > GV_POSTING_CAT_LOG_MIN_COMPACT
                                  ? cat->snapshot_bytes : GV_POSTING_CAT_LOG_MIN_COMPACT;
        if (cat->log_gen == 0 || cat->force_snapshot || cat->log_bytes >= compact_at) return posting_catalog_save(cat);
        if (posting_extents_sync(cat) != 0 || posting_catalog_log_write(cat) != 0) return -1;
    }
    posting_delete_doomed(cat);
    return 0;
}

int posting_catalog_set_deferred(GV_PostingCatalog *cat, int deferred)
{
    if (!cat) return -1;
    if (!deferred && posting_catalog_flush(cat) != 0) return -1;
    cat->deferred = deferred != 0;
    return 0;
}

int posting_catalog_deferred(const GV_PostingCatalog *cat)
{
    return cat ? cat->deferred : 0;
}

/** @brief Record a change to the segment list, durably unless commits are deferred; on failure nothing of it is kept. */
static int posting_catalog_persist(GV_PostingCatalog *cat, const PostingSegmentRef *dropped, size_t n_drop,
                                   const PostingSegmentRef *added, size_t n_add, const uint64_t *live_head)
{
    size_t before = cat->pending_len, commits = cat->pending_commits;
    if (cat->broken || posting_catalog_log_queue(cat, dropped, n_drop, added, n_add, live_head) != 0) return -1;
    if (cat->deferred && !cat->fresh_extent && cat->log_gen > 0 && !cat->force_snapshot &&
        cat->pending_commits < GV_POSTING_DEFER_COMMITS && cat->unsynced < GV_POSTING_DEFER_BYTES) {
        return 0;
    }
    if (posting_catalog_flush(cat) == 0) return 0;
    cat->pending_len = before;
    cat->pending_commits = commits;
    return -1;
}

/** @brief First segment at or after (head, seq) in the sorted catalog. */
static size_t posting_lower_bound(const GV_PostingCatalog *cat, uint64_t head_id, uint64_t seq)
{
    size_t lo = 0, hi = cat->segment_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const PostingSegmentRef *r = &cat->segments[mid];
        if (r->head_id < head_id || (r->head_id == head_id && r->sequence < seq)) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Index range [*lo, *hi) of the segments of @p head_id. */
static void posting_head_range(const GV_PostingCatalog *cat, uint64_t head_id, size_t *lo, size_t *hi)
{
    *lo = *hi = posting_lower_bound(cat, head_id, 0);
    while (*hi < cat->segment_count && cat->segments[*hi].head_id == head_id) ++*hi;
}

/** @brief The segment with this exact key, or NULL. */
static const PostingSegmentRef *posting_find_ref(const GV_PostingCatalog *cat, uint64_t head_id, uint64_t sequence)
{
    size_t at = posting_lower_bound(cat, head_id, sequence);
    if (at >= cat->segment_count) return NULL;
    const PostingSegmentRef *ref = &cat->segments[at];
    return ref->head_id == head_id && ref->sequence == sequence ? ref : NULL;
}

/** What a log record does to one segment. */
typedef enum { POSTING_LOG_DROP, POSTING_LOG_ADD, POSTING_LOG_LIVE } PostingLogOp;

/** One change read from the log; ref carries the key and what the operation needs. */
typedef struct {
    PostingSegmentRef ref;
    size_t order;
    PostingLogOp op;
} PostingLogChange;

typedef struct {
    PostingLogChange *at;
    size_t count;
    size_t cap;
} PostingLogChanges;

/** @brief Append one change; takes over ref->rel_path, also on failure. */
static int posting_log_push(PostingLogChanges *c, const PostingSegmentRef *ref, PostingLogOp op)
{
    if (c->count == c->cap) {
        size_t cap = c->cap ? c->cap * 2 : 256;
        PostingLogChange *grown = (PostingLogChange *)gv_realloc(c->at, cap * sizeof(*grown));
        if (!grown) {
            gv_free(ref->rel_path);
            return -1;
        }
        c->at = grown;
        c->cap = cap;
    }
    c->at[c->count] = (PostingLogChange){ .ref = *ref, .order = c->count, .op = op };
    c->count++;
    return 0;
}

/** @brief Order changes by segment, and those of one segment as they were logged. */
static int posting_log_change_cmp(const void *a, const void *b)
{
    const PostingLogChange *x = (const PostingLogChange *)a, *y = (const PostingLogChange *)b;
    int c = posting_segment_ref_cmp(&x->ref, &y->ref);
    return c != 0 ? c : (x->order > y->order) - (x->order < y->order);
}

/** @brief Merge the logged changes into the sorted catalog in one pass; uses up the changes when it succeeds. */
static int posting_log_merge(GV_PostingCatalog *cat, PostingLogChanges *c)
{
    if (c->count == 0) return 0;
    size_t cap = cat->segment_count + c->count, n = 0, s = 0;
    PostingSegmentRef *next = (PostingSegmentRef *)gv_alloc(cap * sizeof(*next));
    if (!next) return -1;
    qsort(c->at, c->count, sizeof(*c->at), posting_log_change_cmp);
    for (size_t i = 0; i < c->count;) {
        PostingSegmentRef key = c->at[i].ref, cur = {0};
        while (s < cat->segment_count && posting_segment_ref_cmp(&cat->segments[s], &key) < 0) next[n++] = cat->segments[s++];
        int present = s < cat->segment_count && posting_segment_ref_cmp(&cat->segments[s], &key) == 0;
        if (present) cur = cat->segments[s++];
        for (; i < c->count && posting_segment_ref_cmp(&c->at[i].ref, &key) == 0; ++i) {
            if (c->at[i].op == POSTING_LOG_LIVE) {
                cur.live_count = c->at[i].ref.live_count;
                continue;
            }
            gv_free(cur.rel_path);
            present = c->at[i].op == POSTING_LOG_ADD;
            cur = c->at[i].ref;
        }
        if (present) next[n++] = cur;
    }
    while (s < cat->segment_count) next[n++] = cat->segments[s++];
    gv_free(cat->segments);
    cat->segments = next;
    cat->segment_count = n;
    cat->segment_cap = cap;
    c->count = 0;
    return 0;
}

/** @brief Decode one log record body into @p out. */
static int posting_catalog_log_decode(GV_PostingCatalog *cat, const uint8_t *p, const uint8_t *end, int extended,
                                      PostingLogChanges *out)
{
    uint32_t n_drop = 0, na = 0, nl = 0;
    if ((size_t)(end - p) < (extended ? 28u : 20u)) return -1;
    uint64_t gen = gv_get_u64(p), cc = gv_get_u64(p + 8);
    p += 16;
    if (extended) {
        n_drop = gv_get_u32(p);
        na = gv_get_u32(p + 4);
        nl = gv_get_u32(p + 8);
        p += 12;
    } else {
        na = gv_get_u32(p);
        p += 4;
    }
    if (gen < cat->log_gen) return 0;
    if ((size_t)(end - p) / 16 < n_drop) return -1;
    for (uint32_t i = 0; i < n_drop; ++i, p += 16) {
        PostingSegmentRef ref = { .head_id = gv_get_u64(p), .sequence = gv_get_u64(p + 8) };
        if (posting_log_push(out, &ref, POSTING_LOG_DROP) != 0) return -1;
    }
    for (uint32_t i = 0; i < na; ++i) {
        PostingSegmentRef ref;
        if (posting_ref_parse(&p, end, extended, &ref) != 0 || posting_log_push(out, &ref, POSTING_LOG_ADD) != 0) return -1;
    }
    if (!extended) {
        if ((size_t)(end - p) < 4) return -1;
        nl = gv_get_u32(p);
        p += 4;
    }
    if ((size_t)(end - p) / 20 < nl) return -1;
    for (uint32_t i = 0; i < nl; ++i, p += 20) {
        PostingSegmentRef ref = { .head_id = gv_get_u64(p), .sequence = gv_get_u64(p + 8), .live_count = gv_get_u32(p + 16) };
        if (posting_log_push(out, &ref, POSTING_LOG_LIVE) != 0) return -1;
    }
    if (cc > cat->commit_counter) cat->commit_counter = cc;
    return 0;
}

/** @brief Replay the catalog append log over the loaded snapshot; a torn or corrupt tail is cut off. */
static int posting_catalog_log_replay(GV_PostingCatalog *cat)
{
    char path[1100];
    if (posting_catalog_log_path(cat, path, sizeof(path)) != 0) return -1;
    uint8_t *data = NULL;
    size_t len = 0;
    FILE *probe = fopen(path, "rb");
    if (!probe) return errno == ENOENT ? 0 : -1;
    int empty = fgetc(probe) == EOF, bad = ferror(probe);
    fclose(probe);
    if (bad) return -1;
    if (empty) return 0;
    if (posting_read_file_bytes(path, &data, &len) != 0) return -1;
    size_t off = 0;
    PostingLogChanges changes = {0};
    int rc = 0;
    while (off + 12 <= len) {
        uint32_t magic = 0, body_len = 0, crc = 0;
        memcpy(&magic, data + off, 4);
        memcpy(&body_len, data + off + 4, 4);
        if ((magic != GV_POSTING_CAT_LOG_MAGIC && magic != GV_POSTING_CAT_LOG_MAGIC2) || body_len > len - off - 12) break;
        memcpy(&crc, data + off + 8 + body_len, 4);
        if (gv_crc32(data + off + 8, body_len) != crc) break;
        rc = posting_catalog_log_decode(cat, data + off + 8, data + off + 8 + body_len,
                                        magic == GV_POSTING_CAT_LOG_MAGIC2, &changes);
        if (rc != 0) break;
        off += 12 + (size_t)body_len;
    }
    gv_free(data);
    if (rc == 0) rc = posting_log_merge(cat, &changes);
    for (size_t i = 0; i < changes.count; ++i) gv_free(changes.at[i].ref.rel_path);
    gv_free(changes.at);
    if (rc != 0) return -1;
    if (off < len && posting_truncate(path, off) != 0) return -1;
    cat->log_bytes = off;
    return 0;
}

int posting_catalog_load(GV_PostingCatalog *cat)
{
    if (!cat || !cat->base_dir) return -1;

    char path[1024];
    if (posting_join_path(path, sizeof(path), cat->base_dir, GV_POSTING_CATALOG_FILENAME) != 0) {
        return -1;
    }

    FILE *f = fopen(path, "rb");
    if (!f) {
        if (errno != ENOENT) return -1;
        cat->log_gen = 0;
        return posting_catalog_log_replay(cat);
    }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, GV_POSTING_CAT_MAGIC, 4) != 0) {
        fclose(f);
        return -1;
    }
    uint32_t version = 0;
    uint64_t segment_count = 0;
    if (read_u32(f, &version) != 0 ||
        version < 1u || version > GV_POSTING_CAT_VERSION ||
        read_u64(f, &segment_count) != 0) {
        fclose(f);
        return -1;
    }

    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long file_size = ftell(f);
    if (file_size < (long)(GV_POSTING_CAT_HDR_SIZE + sizeof(uint32_t))) { fclose(f); return -1; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }

    size_t body_len = (size_t)file_size - sizeof(uint32_t);
    uint8_t *body = (uint8_t *)gv_alloc(body_len);
    if (!body) { fclose(f); return -1; }
    if (fread(body, 1, body_len, f) != body_len) { gv_free(body); fclose(f); return -1; }
    uint32_t stored_crc = 0;
    if (read_u32(f, &stored_crc) != 0) { gv_free(body); fclose(f); return -1; }
    fclose(f);
    if (gv_crc32(body, body_len) != stored_crc) { gv_free(body); return -1; }

    posting_free_segment_refs(cat->segments, cat->segment_count);
    cat->segments = NULL;
    cat->segment_count = 0;
    cat->segment_cap = 0;

    const uint8_t *p = body + GV_POSTING_CAT_HDR_SIZE;
    const uint8_t *end = body + body_len;
    cat->commit_counter = 0;
    uint64_t covered_gen = 0;
    if (version >= 2u) {
        if ((size_t)(end - p) < 8) { gv_free(body); return -1; }
        memcpy(&cat->commit_counter, p, 8);
        p += 8;
    }
    if (version >= 3u) {
        if ((size_t)(end - p) < 8) { gv_free(body); return -1; }
        memcpy(&covered_gen, p, 8);
        p += 8;
    }
    for (uint64_t i = 0; i < segment_count; ++i) {
        PostingSegmentRef ref;
        int rc = posting_ref_parse(&p, end, version >= 4u, &ref);
        if (rc == 0) {
            rc = posting_catalog_add_ref(cat, &ref);
            gv_free(ref.rel_path);
        }
        if (rc != 0) {
            gv_free(body);
            return -1;
        }
    }
    gv_free(body);
    qsort(cat->segments, cat->segment_count, sizeof(PostingSegmentRef), posting_segment_ref_cmp);
    cat->snapshot_bytes = (uint64_t)file_size;
    cat->log_gen = version >= 3u ? covered_gen + 1 : 0;
    cat->force_snapshot = version < GV_POSTING_CAT_VERSION;
    return posting_catalog_log_replay(cat);
}

GV_PostingCatalog *posting_catalog_open(const char *base_dir, size_t sector_size)
{
    if (!base_dir || !*base_dir) return NULL;
    GV_PostingCatalog *cat = (GV_PostingCatalog *)gv_calloc(1, sizeof(GV_PostingCatalog));
    if (!cat) return NULL;
    cat->base_dir = gv_dup_cstr(base_dir);
    cat->sector_size = gv_disk_normalize_sector_size(sector_size);
    if (!cat->base_dir) { gv_free(cat); return NULL; }

    cat->page_cache = gv_disk_page_cache_create(GV_POSTING_DEFAULT_CACHE_MB * 1024u * 1024u);
    if (!cat->page_cache) {
        gv_free(cat->base_dir);
        gv_free(cat);
        return NULL;
    }
    cat->auto_live_count = 1;
    cat->next_extent = 1;
    if (pthread_mutex_init(&cat->extent_mu, NULL) != 0) {
        gv_disk_page_cache_destroy(cat->page_cache);
        gv_free(cat->base_dir);
        gv_free(cat);
        return NULL;
    }

    char segments_dir[1024];
    if (posting_mkdir_p(cat->base_dir) != 0 ||
        posting_join_path(segments_dir, sizeof(segments_dir), cat->base_dir,
                          GV_POSTING_SEGMENTS_SUBDIR) != 0 ||
        posting_mkdir_p(segments_dir) != 0) {
        posting_catalog_close(cat);
        return NULL;
    }
    if (posting_catalog_load(cat) != 0 || posting_extents_attach(cat) != 0) {
        posting_catalog_close(cat);
        return NULL;
    }
    return cat;
}

void posting_catalog_close(GV_PostingCatalog *cat)
{
    if (!cat) return;
    if (posting_catalog_flush(cat) != 0) {
        GV_LOG_ERROR("posting catalog '%s': the last commits could not be made durable", cat->base_dir);
    }
    for (size_t i = 0; i < cat->doomed_count; ++i) gv_free(cat->doomed[i]);
    gv_free(cat->doomed);
    gv_free(cat->pending);
    posting_extents_close(cat);
    pthread_mutex_destroy(&cat->extent_mu);
    gv_disk_page_cache_destroy(cat->page_cache);
    posting_free_segment_refs(cat->segments, cat->segment_count);
    gv_free(cat->base_dir);
    gv_free(cat);
}

void posting_catalog_attach_page_cache(GV_PostingCatalog *cat, GV_DiskPageCache *cache)
{
    if (!cat) return;
    cat->shared_cache = cache;
}

void posting_catalog_set_cache_mb(GV_PostingCatalog *cat, size_t cache_size_mb)
{
    if (!cat) return;
    GV_DiskPageCache *cache = posting_active_cache(cat);
    if (cache) {
        gv_disk_page_cache_set_max_bytes(cache, cache_size_mb * 1024u * 1024u);
    }
}

void posting_catalog_get_cache_stats(const GV_PostingCatalog *cat, GV_PostingCacheStats *out)
{
    if (!cat || !out) return;
    memset(out, 0, sizeof(*out));
    GV_DiskPageCache *cache = posting_active_cache(cat);
    if (!cache) return;
    GV_DiskPageCacheStats stats;
    gv_disk_page_cache_get_stats(cache, &stats);
    out->cache_hits = stats.cache_hits;
    out->cache_misses = stats.cache_misses;
    out->cached_segments = stats.cached_entries;
    out->cache_capacity = stats.max_bytes;
}

size_t posting_catalog_segment_count(const GV_PostingCatalog *cat)
{
    return cat ? cat->segment_count : 0;
}

size_t posting_catalog_segment_count_for_head(const GV_PostingCatalog *cat, uint64_t head_id)
{
    if (!cat) return 0;
    size_t lo, hi;
    posting_head_range(cat, head_id, &lo, &hi);
    return hi - lo;
}

size_t posting_catalog_head_byte_total(const GV_PostingCatalog *cat, uint64_t head_id)
{
    GV_PostingHeadSize size;
    posting_catalog_head_size(cat, head_id, &size);
    return size.byte_total;
}

void posting_catalog_head_size(const GV_PostingCatalog *cat, uint64_t head_id, GV_PostingHeadSize *out)
{
    memset(out, 0, sizeof(*out));
    if (!cat) return;
    size_t lo, hi;
    posting_head_range(cat, head_id, &lo, &hi);
    out->segment_count = hi - lo;
    for (size_t i = lo; i < hi; ++i) {
        out->byte_total += (size_t)cat->segments[i].byte_len;
        out->record_count += cat->segments[i].records;
        out->has_legacy |= cat->segments[i].extent == 0;
    }
}

static uint32_t posting_count_append_live(const GV_PostingWriteEntry *entries, size_t entry_count)
{
    uint32_t n = 0;
    for (size_t i = 0; i < entry_count; ++i) {
        if (!(entries[i].flags & GV_POSTING_FLAG_DELETED)) n++;
    }
    return n;
}

int posting_catalog_append_segment(GV_PostingCatalog *cat, uint64_t head_id,
                                   const GV_PostingWriteEntry *entries, size_t entry_count,
                                   size_t dimension)
{
    GV_PostingSegmentParams params = { .payload_type = GV_POSTING_PAYLOAD_FLOAT };
    return posting_catalog_append_segment_ex(cat, head_id, entries, entry_count, dimension, &params);
}

static int posting_catalog_write_segment(GV_PostingCatalog *cat, uint64_t head_id,
                                         const GV_PostingWriteEntry *entries, size_t entry_count,
                                         size_t dimension, const GV_PostingSegmentParams *local,
                                         uint64_t commit_ts)
{
    uint64_t sequence = posting_next_sequence(cat, head_id);
    uint8_t *seg_buf = NULL;
    size_t seg_len = 0;
    if (posting_segment_encode_ex(head_id, sequence, entries, entry_count, dimension,
                                  cat->sector_size, local, commit_ts, &seg_buf, &seg_len) != 0) {
        return -1;
    }

    char rel_path[256];
    if (snprintf(rel_path, sizeof(rel_path), "%s/head_%llu_seq_%llu.seg",
                 GV_POSTING_SEGMENTS_SUBDIR, (unsigned long long)head_id,
                 (unsigned long long)sequence) >= (int)sizeof(rel_path)) {
        gv_free(seg_buf);
        return -1;
    }

    char abs_path[1024], tmp_path[1040];
    if (posting_join_path(abs_path, sizeof(abs_path), cat->base_dir, rel_path) != 0 ||
        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", abs_path) >= (int)sizeof(tmp_path)) {
        gv_free(seg_buf);
        return -1;
    }

    FILE *f = fopen(tmp_path, "wb");
    if (!f) { gv_free(seg_buf); return -1; }
    int ok = fwrite(seg_buf, 1, seg_len, f) == seg_len && posting_file_sync(f) == 0;
    gv_free(seg_buf);
    if (fclose(f) != 0 || !ok) {
        remove(tmp_path);
        return -1;
    }

    if (gv_rename_replace(tmp_path, abs_path) != 0) { remove(tmp_path); return -1; }

    PostingSegmentRef ref;
    memset(&ref, 0, sizeof(ref));
    ref.head_id = head_id;
    ref.sequence = sequence;
    ref.byte_len = seg_len;
    ref.live_count = posting_count_append_live(entries, entry_count);
    ref.records = (uint32_t)entry_count;
    ref.rel_path = rel_path;
    if (posting_catalog_add_ref(cat, &ref) != 0) {
        remove(abs_path);
        return -1;
    }
    return 0;
}

static void posting_catalog_rollback_batch(GV_PostingCatalog *cat, size_t from)
{
    for (size_t i = from; i < cat->segment_count; ++i) {
        char abs_path[1024];
        if (posting_join_path(abs_path, sizeof(abs_path), cat->base_dir,
                              cat->segments[i].rel_path) == 0) {
            remove(abs_path);
        }
        gv_free(cat->segments[i].rel_path);
        cat->segments[i].rel_path = NULL;
    }
    cat->segment_count = from;
}

int posting_catalog_append_segment_ex(GV_PostingCatalog *cat, uint64_t head_id,
                                      const GV_PostingWriteEntry *entries, size_t entry_count,
                                      size_t dimension, const GV_PostingSegmentParams *params)
{
    if (!cat || dimension == 0 || (entry_count > 0 && !entries)) return -1;
    if (cat->doomed_count > 0 && posting_catalog_flush(cat) != 0) return -1;

    GV_PostingSegmentParams local = { .payload_type = GV_POSTING_PAYLOAD_FLOAT };
    if (params) local = *params;

    uint64_t commit_ts = ++cat->commit_counter;

    size_t stride = posting_entry_stride_fmt(GV_POSTING_SEG_FMT_V3, (uint8_t)local.payload_type,
                                             dimension, local.pq_m);
    size_t max_per_seg = GV_POSTING_MAX_SEGMENT_BYTES > stride ? GV_POSTING_MAX_SEGMENT_BYTES / stride : 1;

    size_t batch_start = cat->segment_count;

    if (entry_count == 0) {
        if (posting_catalog_write_segment(cat, head_id, entries, 0, dimension, &local, commit_ts) != 0) {
            posting_catalog_rollback_batch(cat, batch_start);
            return -1;
        }
    } else {
        for (size_t start = 0; start < entry_count; start += max_per_seg) {
            size_t n = entry_count - start;
            if (n > max_per_seg) n = max_per_seg;
            if (posting_catalog_write_segment(cat, head_id, entries + start, n, dimension,
                                              &local, commit_ts) != 0) {
                posting_catalog_rollback_batch(cat, batch_start);
                return -1;
            }
        }
    }

    size_t n_new = cat->segment_count - batch_start;
    PostingSegmentRef *before = (PostingSegmentRef *)gv_alloc(cat->segment_count * sizeof(PostingSegmentRef));
    if (!before) {
        posting_catalog_rollback_batch(cat, batch_start);
        return -1;
    }
    memcpy(before, cat->segments, cat->segment_count * sizeof(PostingSegmentRef));
    PostingSegmentRef *added = before + batch_start;

    qsort(cat->segments, cat->segment_count, sizeof(PostingSegmentRef), posting_segment_ref_cmp);
    if (cat->auto_live_count && cat->reconcile_depth == 0) {
        (void)posting_catalog_reconcile_head_live_counts(cat, head_id);
    }
    int rc = posting_catalog_persist(cat, NULL, 0, added, n_new, &head_id);
    if (rc != 0) {
        memcpy(cat->segments, before, batch_start * sizeof(PostingSegmentRef));
        cat->segment_count = batch_start;
        cat->force_snapshot = 2;
        for (size_t i = 0; i < n_new; ++i) {
            posting_segment_forget(cat, &added[i], 0);
            gv_free(added[i].rel_path);
        }
    }
    gv_free(before);
    return rc;
}

void posting_catalog_set_auto_live_count(GV_PostingCatalog *cat, int enabled)
{
    if (!cat) return;
    cat->auto_live_count = enabled ? 1 : 0;
}

int posting_catalog_get_auto_live_count(const GV_PostingCatalog *cat)
{
    return cat ? cat->auto_live_count : 0;
}

uint32_t posting_catalog_segment_live_count(const GV_PostingCatalog *cat,
                                            uint64_t head_id, uint64_t sequence)
{
    const PostingSegmentRef *ref = cat ? posting_find_ref(cat, head_id, sequence) : NULL;
    return ref ? ref->live_count : 0;
}

/** @brief Visit every entry of one segment, whichever way it is stored. */
static int posting_visit_ref(GV_PostingCatalog *cat, const PostingSegmentRef *ref, GV_PostingVisitFn fn, void *ctx)
{
    if (ref->extent) return posting_coded_visit(cat, ref, fn, ctx);
    char abs_path[1024];
    if (posting_join_path(abs_path, sizeof(abs_path), cat->base_dir, ref->rel_path) != 0) return -1;
    return posting_segment_visit_file(cat, abs_path, fn, ctx);
}

int posting_catalog_visit_head(GV_PostingCatalog *cat, uint64_t head_id,
                               GV_PostingVisitFn fn, void *ctx)
{
    if (!cat) return -1;
    size_t lo, hi;
    posting_head_range(cat, head_id, &lo, &hi);
    for (size_t i = lo; i < hi; ++i) {
        if (posting_visit_ref(cat, &cat->segments[i], fn, ctx) != 0) return -1;
    }
    return 0;
}

int posting_catalog_visit_segment(GV_PostingCatalog *cat, uint64_t head_id, uint64_t sequence, GV_PostingVisitFn fn,
                                  void *ctx)
{
    const PostingSegmentRef *ref = cat ? posting_find_ref(cat, head_id, sequence) : NULL;
    return ref ? posting_visit_ref(cat, ref, fn, ctx) : -1;
}

typedef struct {
    uint64_t vector_id;
    uint64_t commit_ts;
    uint32_t version;
    uint8_t flags;
    size_t dimension;
    size_t segment;
    float *data;
} CollectedEntry;

/** Entries gathered from the segments of a head. */
typedef struct {
    CollectedEntry *items;
    size_t count;
    size_t cap;
    size_t segment;   /**< Index of the segment being visited, recorded with each entry. */
    int with_data;    /**< Copy the vectors too. */
} CollectState;

static int posting_collect_visit(void *ctx, const GV_PostingEntry *entry)
{
    CollectState *st = (CollectState *)ctx;
    if (!entry || entry->dimension == 0) return -1;
    if (st->count >= st->cap) {
        size_t new_cap = st->cap ? st->cap * 2 : 64;
        CollectedEntry *tmp = (CollectedEntry *)gv_realloc(st->items, new_cap * sizeof(CollectedEntry));
        if (!tmp) return -1;
        st->items = tmp;
        st->cap = new_cap;
    }
    CollectedEntry *ce = &st->items[st->count++];
    *ce = (CollectedEntry){ .vector_id = entry->vector_id, .commit_ts = entry->commit_ts, .version = entry->version,
                            .flags = entry->flags, .dimension = entry->dimension, .segment = st->segment };
    if (st->with_data && entry->data) {
        ce->data = (float *)gv_alloc(entry->dimension * sizeof(float));
        if (!ce->data) return -1;
        memcpy(ce->data, entry->data, entry->dimension * sizeof(float));
    }
    return 0;
}

static void posting_collect_free(CollectState *st)
{
    for (size_t i = 0; i < st->count; ++i) gv_free(st->items[i].data);
    gv_free(st->items);
    memset(st, 0, sizeof(*st));
}

/** @brief Order by vector id, oldest version first. */
static int posting_collected_cmp(const void *a, const void *b)
{
    const CollectedEntry *ea = (const CollectedEntry *)a;
    const CollectedEntry *eb = (const CollectedEntry *)b;
    if (ea->vector_id != eb->vector_id) return (ea->vector_id < eb->vector_id) ? -1 : 1;
    if (ea->version != eb->version) return (ea->version < eb->version) ? -1 : 1;
    if (ea->commit_ts != eb->commit_ts) return (ea->commit_ts < eb->commit_ts) ? -1 : 1;
    uint8_t da = (uint8_t)(ea->flags & GV_POSTING_FLAG_DELETED);
    uint8_t db = (uint8_t)(eb->flags & GV_POSTING_FLAG_DELETED);
    if (da != db) return (da < db) ? -1 : 1;
    if (ea->flags != eb->flags) return (ea->flags < eb->flags) ? -1 : 1;
    if (ea->segment != eb->segment) return (ea->segment < eb->segment) ? -1 : 1;
    return (ea->data > eb->data) - (ea->data < eb->data);
}

/** @brief Keep only the newest version of each vector that is not deleted, in id order. */
static void posting_collect_live(CollectState *st)
{
    size_t live = 0;
    if (st->count > 0) qsort(st->items, st->count, sizeof(CollectedEntry), posting_collected_cmp);
    for (size_t i = 0; i < st->count; ++i) {
        const CollectedEntry *e = &st->items[i];
        int newest = i + 1 == st->count || e->vector_id != st->items[i + 1].vector_id;
        if (newest && !(e->flags & GV_POSTING_FLAG_DELETED)) st->items[live++] = *e;
        else gv_free(e->data);
    }
    st->count = live;
}

int posting_catalog_materialize_head(GV_PostingCatalog *cat, uint64_t head_id,
                                     GV_PostingHeadView *out)
{
    if (!cat || !out) return -1;
    memset(out, 0, sizeof(*out));

    CollectState live = { .with_data = 1 };
    if (posting_catalog_visit_head(cat, head_id, posting_collect_visit, &live) != 0) {
        posting_collect_free(&live);
        return -1;
    }
    posting_collect_live(&live);
    if (live.count == 0) {
        posting_collect_free(&live);
        return 0;
    }

    size_t dim = live.items[0].dimension;
    out->entries = (GV_PostingEntry *)gv_calloc(live.count, sizeof(GV_PostingEntry));
    out->data_pool = (float *)gv_alloc(live.count * dim * sizeof(float));
    if (!out->entries || !out->data_pool) {
        posting_head_view_free(out);
        posting_collect_free(&live);
        return -1;
    }
    out->dimension = dim;

    for (size_t i = 0; i < live.count; ++i) {
        const CollectedEntry *e = &live.items[i];
        if (!e->data) continue;
        float *row = out->data_pool + out->count * dim;
        memcpy(row, e->data, dim * sizeof(float));
        out->entries[out->count++] = (GV_PostingEntry){ .vector_id = e->vector_id, .version = e->version, .flags = e->flags,
                                                        .payload_type = GV_POSTING_PAYLOAD_FLOAT, .dimension = dim,
                                                        .data = row };
    }
    posting_collect_free(&live);
    return 0;
}

size_t posting_catalog_head_live_count(GV_PostingCatalog *cat, uint64_t head_id)
{
    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    if (posting_catalog_materialize_head(cat, head_id, &view) != 0) return 0;
    size_t n = view.count;
    posting_head_view_free(&view);
    return n;
}

/** @brief Count, for each segment of @p head_id, the vectors whose newest version it holds. */
static int posting_catalog_reconcile_head_live_counts(GV_PostingCatalog *cat,
                                                      uint64_t head_id)
{
    size_t lo, hi;
    posting_head_range(cat, head_id, &lo, &hi);
    CollectState live = {0};
    for (size_t i = lo; i < hi; ++i) {
        live.segment = i;
        if (posting_visit_ref(cat, &cat->segments[i], posting_collect_visit, &live) != 0) {
            posting_collect_free(&live);
            return -1;
        }
    }
    if (live.count > 0) {
        posting_collect_live(&live);
        for (size_t i = lo; i < hi; ++i) cat->segments[i].live_count = 0;
        for (size_t i = 0; i < live.count; ++i) cat->segments[live.items[i].segment].live_count++;
    }
    posting_collect_free(&live);
    return 0;
}

int posting_catalog_reconcile_live_counts(GV_PostingCatalog *cat)
{
    if (!cat) return -1;

    int rc = 0;
    uint64_t prev_head = UINT64_MAX;
    for (size_t i = 0; i < cat->segment_count; ++i) {
        if (cat->segments[i].head_id == prev_head) continue;
        prev_head = cat->segments[i].head_id;
        if (posting_catalog_reconcile_head_live_counts(cat, prev_head) != 0) rc = -1;
    }
    if (rc != 0) return rc;
    return posting_catalog_save(cat);
}

/**
 * @brief Drop the segments of @p head_id older than @p keep_seq: first from the durable catalog, then from disk.
 *
 * On failure the segments stay registered and their files stay in place.
 */
static int posting_catalog_supersede_old_head_segments(GV_PostingCatalog *cat,
                                                        uint64_t head_id, uint64_t keep_seq)
{
    size_t lo = posting_lower_bound(cat, head_id, 0), hi = posting_lower_bound(cat, head_id, keep_seq);
    size_t n = hi - lo, tail = cat->segment_count - hi;
    PostingSegmentRef *old = (PostingSegmentRef *)gv_alloc((n ? n : 1) * sizeof(PostingSegmentRef));
    if (!old) return -1;
    if (n) {
        memcpy(old, cat->segments + lo, n * sizeof(PostingSegmentRef));
        memmove(cat->segments + lo, cat->segments + hi, tail * sizeof(PostingSegmentRef));
        cat->segment_count -= n;
    }
    if (posting_catalog_save(cat) != 0) {
        if (n) {
            memmove(cat->segments + hi, cat->segments + lo, tail * sizeof(PostingSegmentRef));
            memcpy(cat->segments + lo, old, n * sizeof(PostingSegmentRef));
            cat->segment_count += n;
        }
        gv_free(old);
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        posting_segment_forget(cat, &old[i], 1);
        gv_free(old[i].rel_path);
    }
    gv_free(old);
    return 0;
}

int posting_catalog_compact_head(GV_PostingCatalog *cat, uint64_t head_id,
                                 size_t dimension, int use_sq8)
{
    if (!cat || dimension == 0) return -1;

    if (posting_catalog_segment_count_for_head(cat, head_id) <= 1) {
        return 0;
    }

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    if (posting_catalog_materialize_head(cat, head_id, &view) != 0) return -1;

    GV_PostingWriteEntry *writes =
        (GV_PostingWriteEntry *)gv_calloc(view.count ? view.count : 1, sizeof(GV_PostingWriteEntry));
    for (size_t i = 0; writes && i < view.count; ++i) {
        writes[i].vector_id = view.entries[i].vector_id;
        writes[i].version = view.entries[i].version;
        writes[i].flags = view.entries[i].flags;
        writes[i].data = view.entries[i].data;
    }
    int rc = writes ? posting_catalog_rewrite_head(cat, head_id, writes, view.count, dimension, use_sq8) : -1;
    gv_free(writes);
    posting_head_view_free(&view);
    return rc;
}

int posting_catalog_maybe_rollup_head(GV_PostingCatalog *cat, uint64_t head_id,
                                      size_t dimension, int use_sq8, size_t min_segments)
{
    if (!cat) return -1;
    if (min_segments < 2) min_segments = 2;
    if (posting_catalog_segment_count_for_head(cat, head_id) < min_segments) return 0;
    return posting_catalog_compact_head(cat, head_id, dimension, use_sq8);
}

int posting_catalog_head_live_ids(GV_PostingCatalog *cat, uint64_t head_id, GV_IdBitmap **out)
{
    if (!cat || !out) return -1;
    *out = NULL;

    CollectState live = {0};
    GV_IdBitmap *bm = NULL;
    int rc = posting_catalog_visit_head(cat, head_id, posting_collect_visit, &live);
    if (rc == 0 && !(bm = gv_id_bitmap_create())) rc = -1;
    if (rc == 0) posting_collect_live(&live);
    for (size_t i = 0; i < live.count && rc == 0; ++i) rc = gv_id_bitmap_add(bm, live.items[i].vector_id) != 0 ? -1 : 0;
    posting_collect_free(&live);
    if (rc != 0) {
        gv_id_bitmap_free(bm);
        return -1;
    }
    *out = bm;
    return 0;
}

int posting_catalog_rewrite_head(GV_PostingCatalog *cat, uint64_t head_id,
                                 const GV_PostingWriteEntry *entries, size_t entry_count,
                                 size_t dimension, int use_sq8)
{
    if (!cat || dimension == 0) return -1;
    if (entry_count > 0 && !entries) return -1;

    uint64_t keep_seq = posting_next_sequence(cat, head_id);

    int rc = 0;
    if (entry_count > 0) {
        GV_PostingSegmentParams params = { .payload_type = use_sq8 ? GV_POSTING_PAYLOAD_SQ8 : GV_POSTING_PAYLOAD_FLOAT };
        cat->reconcile_depth++;
        rc = posting_catalog_append_segment_ex(cat, head_id, entries, entry_count, dimension, &params);
        cat->reconcile_depth--;
    }
    if (rc != 0) return rc;

    return posting_catalog_supersede_old_head_segments(cat, head_id, keep_seq);
}

void posting_head_view_free(GV_PostingHeadView *view)
{
    if (!view) return;
    gv_free(view->entries);
    gv_free(view->data_pool);
    memset(view, 0, sizeof(*view));
}

/** @brief Path of extent @p id. */
static int posting_extent_path(const GV_PostingCatalog *cat, uint64_t id, char *buf, size_t cap)
{
    int n = snprintf(buf, cap, "%s/%s/ext_%016llx.gvx", cat->base_dir, GV_POSTING_SEGMENTS_SUBDIR,
                     (unsigned long long)id);
    return n < 0 || (size_t)n >= cap ? -1 : 0;
}

/** @brief Position of the first extent with an id of at least @p id. */
static size_t posting_extent_slot(const GV_PostingCatalog *cat, uint64_t id)
{
    size_t lo = 0, hi = cat->extent_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cat->extents[mid]->id < id) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static PostingExtent *posting_extent_find(const GV_PostingCatalog *cat, uint64_t id)
{
    size_t at = posting_extent_slot(cat, id);
    return at < cat->extent_count && cat->extents[at]->id == id ? cat->extents[at] : NULL;
}

/** @brief Register extent @p id with no open handle. */
static PostingExtent *posting_extent_add(GV_PostingCatalog *cat, uint64_t id, uint64_t size)
{
    if (cat->extent_count == cat->extent_cap) {
        size_t cap = cat->extent_cap ? cat->extent_cap * 2 : 16;
        PostingExtent **t = (PostingExtent **)gv_realloc(cat->extents, cap * sizeof(*t));
        if (!t) return NULL;
        cat->extents = t;
        cat->extent_cap = cap;
    }
    PostingExtent *e = (PostingExtent *)gv_calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->id = id;
    e->size = size;
    e->fd = -1;
    size_t at = posting_extent_slot(cat, id);
    memmove(cat->extents + at + 1, cat->extents + at, (cat->extent_count - at) * sizeof(*cat->extents));
    cat->extents[at] = e;
    cat->extent_count++;
    if (id >= cat->next_extent) cat->next_extent = id + 1;
    return e;
}

/** @brief Close the least recently used unpinned handles while too many are open; extent_mu is held. */
static void posting_extents_trim(GV_PostingCatalog *cat)
{
    while (cat->extent_open >= GV_POSTING_MAX_OPEN_EXTENTS) {
        PostingExtent *lru = NULL;
        for (size_t i = 0; i < cat->extent_count; ++i) {
            PostingExtent *e = cat->extents[i];
            if (e->fd >= 0 && e->pins == 0 && (!lru || e->last_use < lru->last_use)) lru = e;
        }
        if (!lru) return;
        close(lru->fd);
        lru->fd = -1;
        cat->extent_open--;
    }
}

/** @brief Keep extent @p id open until posting_extent_unpin; returns NULL when it cannot be opened. */
static PostingExtent *posting_extent_pin(GV_PostingCatalog *cat, uint64_t id)
{
    PostingExtent *e = posting_extent_find(cat, id);
    if (!e) return NULL;
    pthread_mutex_lock(&cat->extent_mu);
    if (e->fd < 0) {
        char path[1100];
        posting_extents_trim(cat);
        if (posting_extent_path(cat, id, path, sizeof(path)) == 0) e->fd = open(path, O_RDONLY | O_BINARY);
        if (e->fd >= 0) cat->extent_open++;
    }
    int ok = e->fd >= 0;
    if (ok) {
        e->pins++;
        e->last_use = ++cat->extent_clock;
    }
    pthread_mutex_unlock(&cat->extent_mu);
    return ok ? e : NULL;
}

static void posting_extent_unpin(GV_PostingCatalog *cat, PostingExtent *e)
{
    if (!e) return;
    pthread_mutex_lock(&cat->extent_mu);
    e->pins--;
    pthread_mutex_unlock(&cat->extent_mu);
}

/** @brief Delete @p path once no durable catalog names it: at once, or at the next flush while commits are pending. */
static void posting_delete_later(GV_PostingCatalog *cat, const char *path)
{
    if (cat->pending_len == 0 && !cat->broken) {
        (void)remove(path);
        return;
    }
    if (cat->doomed_count == cat->doomed_cap) {
        size_t cap = cat->doomed_cap ? cat->doomed_cap * 2 : 16;
        char **grown = (char **)gv_realloc(cat->doomed, cap * sizeof(*grown));
        if (!grown) return;
        cat->doomed = grown;
        cat->doomed_cap = cap;
    }
    char *copy = gv_dup_cstr(path);
    if (copy) cat->doomed[cat->doomed_count++] = copy;
}

/** @brief Delete the files that waited for the durable catalog to stop naming them. */
static void posting_delete_doomed(GV_PostingCatalog *cat)
{
    for (size_t i = 0; i < cat->doomed_count; ++i) {
        (void)remove(cat->doomed[i]);
        gv_free(cat->doomed[i]);
    }
    cat->doomed_count = 0;
}

/** @brief Close an extent and drop it from the table. */
static void posting_extent_remove(GV_PostingCatalog *cat, PostingExtent *e, int unlink_file)
{
    char path[1100];
    size_t at = posting_extent_slot(cat, e->id);
    if (e->fd >= 0) {
        close(e->fd);
        cat->extent_open--;
    }
    if (unlink_file && posting_extent_path(cat, e->id, path, sizeof(path)) == 0) posting_delete_later(cat, path);
    cat->extent_count--;
    memmove(cat->extents + at, cat->extents + at + 1, (cat->extent_count - at) * sizeof(*cat->extents));
    if (cat->write_extent == e) cat->write_extent = NULL;
    gv_free(e);
}

static void posting_extents_close(GV_PostingCatalog *cat)
{
    while (cat->extent_count > 0) posting_extent_remove(cat, cat->extents[cat->extent_count - 1], 0);
    gv_free(cat->extents);
}

/** @brief Build the extent table from the loaded refs, refusing refs past the end of a file, and delete orphans. */
static int posting_extents_attach(GV_PostingCatalog *cat)
{
    char path[1100];
    for (size_t i = 0; i < cat->segment_count; ++i) {
        const PostingSegmentRef *r = &cat->segments[i];
        if (r->extent == 0) continue;
        PostingExtent *e = posting_extent_find(cat, r->extent);
        if (!e) {
            struct stat st;
            if (posting_extent_path(cat, r->extent, path, sizeof(path)) != 0 || stat(path, &st) != 0) return -1;
            e = posting_extent_add(cat, r->extent, (uint64_t)st.st_size);
            if (!e) return -1;
        }
        if (r->offset > e->size || r->byte_len > e->size - r->offset || r->hot_len < GV_POSTING_CODED_HDR ||
            r->hot_len > r->byte_len) {
            return -1;
        }
        e->live += r->byte_len;
    }
    if (posting_join_path(path, sizeof(path), cat->base_dir, GV_POSTING_SEGMENTS_SUBDIR) != 0) return -1;
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "ext_", 4) != 0 || !isxdigit((unsigned char)ent->d_name[4])) continue;
        char *end;
        uint64_t id = strtoull(ent->d_name + 4, &end, 16);
        if (strcmp(end, ".gvx") != 0 || end - ent->d_name > 20) continue;
        if (posting_extent_find(cat, id)) continue;
        if (posting_extent_path(cat, id, path, sizeof(path)) == 0) (void)remove(path);
        if (id >= cat->next_extent) cat->next_extent = id + 1;
    }
    closedir(d);
    return 0;
}

/** @brief Make the current write extent durable and stop writing to it. */
static int posting_extent_seal(GV_PostingCatalog *cat)
{
    PostingExtent *e = cat->write_extent;
    if (!e) return 0;
    int rc = gv_fsync_fd(e->fd) == 0 ? 0 : -1;
    if (rc != 0 && cat->pending_len > 0) cat->broken = 1;
    cat->write_extent = NULL;
    posting_extent_unpin(cat, e);
    return rc;
}

/** @brief Make every extent byte written so far durable. A sync that failed must not be retried: the kernel forgets the pages. */
static int posting_extents_sync(GV_PostingCatalog *cat)
{
    if (cat->broken) return -1;
    if (cat->unsynced > 0 && cat->write_extent && gv_fsync_fd(cat->write_extent->fd) != 0) {
        if (cat->pending_commits > (cat->deferred ? 0u : 1u)) cat->broken = 1;
        return -1;
    }
    cat->unsynced = 0;
    cat->fresh_extent = 0;
    return 0;
}

/** @brief Extent that takes the next segment, starting a new file when the current one is full. */
static PostingExtent *posting_extent_for_write(GV_PostingCatalog *cat)
{
    if (cat->write_extent && cat->write_extent->size < GV_POSTING_EXTENT_BYTES) return cat->write_extent;
    if (posting_extent_seal(cat) != 0) return NULL;
    char path[1100];
    int fd = -1;
    uint64_t id = cat->next_extent;
    for (int tries = 0; tries < 1000 && fd < 0; ++tries, ++id) {
        if (posting_extent_path(cat, id, path, sizeof(path)) != 0) return NULL;
        fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_BINARY, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) return NULL;
    }
    if (fd < 0) return NULL;
    PostingExtent *e = gv_fsync_parent_dir(path) == 0 ? posting_extent_add(cat, id, 0) : NULL;
    if (!e) {
        close(fd);
        (void)remove(path);
        return NULL;
    }
    pthread_mutex_lock(&cat->extent_mu);
    posting_extents_trim(cat);
    e->fd = fd;
    e->pins = 1;
    e->last_use = ++cat->extent_clock;
    cat->extent_open++;
    pthread_mutex_unlock(&cat->extent_mu);
    cat->fresh_extent = 1;
    cat->write_extent = e;
    return e;
}

/** @brief Append @p len bytes to the current extent; *id and *off receive their place. Not yet durable. */
static int posting_extent_write(GV_PostingCatalog *cat, const uint8_t *data, size_t len, uint64_t *id, uint64_t *off)
{
    PostingExtent *e = posting_extent_for_write(cat);
    if (!e || lseek(e->fd, (off_t)e->size, SEEK_SET) < 0) return -1;
    for (size_t done = 0; done < len;) {
        size_t chunk = len - done < (1u << 30) ? len - done : (1u << 30);
        long long w = (long long)write(e->fd, data + done, (unsigned)chunk);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        done += (size_t)w;
    }
    *id = e->id;
    *off = e->size;
    e->size += len;
    cat->unsynced += len;
    return 0;
}

typedef struct {
    uint64_t extent;
    uint64_t offset;
} PostingBlockKey;

/** Key of a full vector; the checksum keeps it apart from anything else ever stored at the place. */
typedef struct {
    uint64_t extent;
    uint64_t offset;
    uint64_t crc;
} PostingVectorKey;

/** @brief Release what a segment no longer in the catalog occupies: cached bytes and, with @p unlink_file, disk space. */
static void posting_segment_forget(GV_PostingCatalog *cat, const PostingSegmentRef *ref, int unlink_file)
{
    GV_DiskPageCache *cache = posting_active_cache(cat);
    if (ref->extent) {
        PostingBlockKey key = { ref->extent, ref->offset };
        gv_disk_page_cache_remove_key(cache, &key, sizeof(key));
        PostingExtent *e = posting_extent_find(cat, ref->extent);
        if (!e) return;
        e->live -= ref->byte_len;
        if (e->live == 0 && e != cat->write_extent) posting_extent_remove(cat, e, unlink_file);
        return;
    }
    char abs_path[1024], key[1024];
    if (posting_join_path(abs_path, sizeof(abs_path), cat->base_dir, ref->rel_path) != 0) return;
    if (posting_cache_make_key(key, sizeof(key), abs_path) == 0) gv_disk_page_cache_remove(cache, key);
    if (unlink_file) posting_delete_later(cat, abs_path);
}

/** Byte offsets of the parts of a coded segment, all relative to its start. */
typedef struct {
    size_t ids;
    size_t versions;
    size_t factors;
    size_t crcs;
    size_t codes;
    size_t hot_len;
    size_t centroid;
    size_t vectors;
    size_t vector_bytes;
    size_t total;
} PostingCodedLayout;

/** @brief Bytes one stored vector takes: floats, or its minimum, step and one byte per dimension. */
static size_t posting_vector_bytes(size_t dimension, int sq8)
{
    return sq8 ? 2 * sizeof(float) + dimension : dimension * sizeof(float);
}

/** @brief Layout for @p n entries of which @p nvec carry vectors; the caller bounds all three counts. */
static PostingCodedLayout posting_coded_layout(size_t n, size_t nvec, size_t dimension, int sq8)
{
    PostingCodedLayout l;
    size_t bits = (dimension + 63) / 64 * 64;
    l.ids = GV_POSTING_CODED_HDR;
    l.versions = l.ids + n * 8;
    l.factors = posting_align_up(l.versions + n * 4, 16);
    l.crcs = l.factors + nvec * sizeof(GV_RbqFactor);
    l.codes = posting_align_up(l.crcs + nvec * 4, 32);
    l.hot_len = posting_align_up(l.codes + gv_rbq_codes_size(bits, nvec), 64);
    l.centroid = l.hot_len;
    l.vector_bytes = posting_vector_bytes(dimension, sq8);
    l.vectors = posting_align_up(l.centroid + (nvec ? dimension * sizeof(float) : 0), 64);
    l.total = posting_align_up(l.vectors + nvec * l.vector_bytes, 64);
    return l;
}

typedef struct {
    uint64_t head_id;
    uint64_t sequence;
    uint64_t commit_ts;
    uint64_t seed;
    size_t dimension;
    int sq8;
    uint32_t centroid_crc;
    PostingCodedLayout layout;
} PostingCodedInfo;

/** @brief CRC-32 over large buffers with the fast kernel. */
static uint32_t posting_crc32_bulk(const void *data, size_t len)
{
    return gv_crc32_finish(gv_crc32_update_bulk(gv_crc32_init(), data, len));
}

/**
 * @brief Validate a coded segment's header and hot region and point @p b into it.
 * @param verify - also check the hot region's checksum
 */
static int posting_coded_parse(const uint8_t *data, size_t len, size_t max_dimension, int verify, PostingCodedInfo *info,
                               GV_PostingBlock *b)
{
    if (len < GV_POSTING_CODED_HDR || memcmp(data, GV_POSTING_SEG_MAGIC, 4) != 0 ||
        gv_get_u32(data + 4) != GV_POSTING_SEG_FMT_CODED ||
        gv_get_u32(data + 124) != gv_crc32(data, 124)) {
        return -1;
    }
    size_t n = gv_get_u32(data + 24), dim = gv_get_u32(data + 28), nvec = gv_get_u32(data + 32);
    uint32_t flags = gv_get_u32(data + 36);
    if (dim == 0 || dim > (1u << 24) || (max_dimension > 0 && dim > max_dimension) || flags > 1 || nvec > n ||
        n > GV_POSTING_BLOCK_MAX) {
        return -1;
    }
    info->head_id = gv_get_u64(data + 8);
    info->sequence = gv_get_u64(data + 16);
    info->commit_ts = gv_get_u64(data + 40);
    info->seed = gv_get_u64(data + 48);
    info->centroid_crc = gv_get_u32(data + 76);
    info->dimension = dim;
    info->sq8 = (int)flags;
    info->layout = posting_coded_layout(n, nvec, dim, info->sq8);
    if (gv_get_u64(data + 56) != info->layout.hot_len || gv_get_u64(data + 64) != info->layout.total ||
        info->layout.hot_len > len) {
        return -1;
    }
    if (verify && gv_get_u32(data + 72) != posting_crc32_bulk(data + GV_POSTING_CODED_HDR,
                                                              info->layout.hot_len - GV_POSTING_CODED_HDR)) {
        return -1;
    }
    memset(b, 0, sizeof(*b));
    b->head_id = info->head_id;
    b->sequence = info->sequence;
    b->count = n;
    b->vector_count = nvec;
    b->ids = (const uint64_t *)(const void *)(data + info->layout.ids);
    b->versions = (const uint32_t *)(const void *)(data + info->layout.versions);
    b->factors = (const GV_RbqFactor *)(const void *)(data + info->layout.factors);
    b->vector_crcs = (const uint32_t *)(const void *)(data + info->layout.crcs);
    b->codes = data + info->layout.codes;
    b->centroid_crc = info->centroid_crc;
    b->sq8 = (uint32_t)info->sq8;
    return 0;
}

/** @brief Decode one stored vector into @p out. */
static void posting_vector_decode(const uint8_t *rec, size_t dimension, int sq8, float *out)
{
    if (!sq8) {
        memcpy(out, rec, dimension * sizeof(float));
        return;
    }
    float lo, step;
    memcpy(&lo, rec, sizeof(lo));
    memcpy(&step, rec + sizeof(lo), sizeof(step));
    rec += 2 * sizeof(float);
    for (size_t d = 0; d < dimension; ++d) out[d] = lo + step * (float)rec[d];
}

/** @brief Store @p vec as its minimum, step and one byte per dimension. */
static void posting_vector_encode_sq8(const float *vec, size_t dimension, uint8_t *rec)
{
    float lo = vec[0], hi = vec[0];
    for (size_t d = 1; d < dimension; ++d) {
        if (vec[d] < lo) lo = vec[d];
        if (vec[d] > hi) hi = vec[d];
    }
    float step = (hi - lo) / 255.0f, inv = step > 0.0f ? 1.0f / step : 0.0f;
    memcpy(rec, &lo, sizeof(lo));
    memcpy(rec + sizeof(lo), &step, sizeof(step));
    rec += 2 * sizeof(float);
    for (size_t d = 0; d < dimension; ++d) {
        float c = (vec[d] - lo) * inv + 0.5f;
        rec[d] = (uint8_t)(c >= 255.0f ? 255.0f : c > 0.0f ? c : 0.0f);
    }
}

/** @brief Visit every entry of a complete coded segment held in an 8-byte aligned buffer. */
static int posting_coded_visit_aligned(const uint8_t *data, size_t len, size_t max_dimension, GV_PostingVisitFn fn,
                                       void *ctx)
{
    PostingCodedInfo info;
    GV_PostingBlock b;
    if (posting_coded_parse(data, len, max_dimension, 1, &info, &b) != 0 || info.layout.total > len) return -1;
    float *vec = (float *)gv_alloc(info.dimension * sizeof(float));
    if (!vec) return -1;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < b.count; ++i) {
        GV_PostingEntry e;
        memset(&e, 0, sizeof(e));
        e.vector_id = b.ids[i];
        e.version = b.versions[i];
        e.commit_ts = info.commit_ts;
        e.dimension = info.dimension;
        e.flags = i >= b.vector_count ? GV_POSTING_FLAG_DELETED : 0;
        if (i < b.vector_count) {
            const uint8_t *rec = data + info.layout.vectors + i * info.layout.vector_bytes;
            if (posting_crc32_bulk(rec, info.layout.vector_bytes) != b.vector_crcs[i]) {
                rc = -1;
                break;
            }
            posting_vector_decode(rec, info.dimension, info.sq8, vec);
            e.data = vec;
        }
        if (fn && fn(ctx, &e) != 0) rc = -1;
    }
    gv_free(vec);
    return rc;
}

/** @brief posting_coded_visit_aligned for a buffer with any alignment. */
static int posting_coded_visit_buffer(const uint8_t *data, size_t len, size_t max_dimension, GV_PostingVisitFn fn,
                                      void *ctx)
{
    if (((uintptr_t)data & 7) == 0) return posting_coded_visit_aligned(data, len, max_dimension, fn, ctx);
    uint8_t *copy = (uint8_t *)gv_alloc(len);
    if (!copy) return -1;
    memcpy(copy, data, len);
    int rc = posting_coded_visit_aligned(copy, len, max_dimension, fn, ctx);
    gv_free(copy);
    return rc;
}

/** @brief Read @p len bytes at @p off of extent @p id into a new buffer. */
static uint8_t *posting_extent_read(GV_PostingCatalog *cat, uint64_t id, uint64_t off, size_t len)
{
    PostingExtent *e = posting_extent_pin(cat, id);
    uint8_t *buf = e ? (uint8_t *)gv_alloc(len) : NULL;
    if (buf) {
        GV_IoRead r = { .fd = e->fd, .buf = buf, .len = len, .off = off };
        if (gv_io_read_batch(&r, 1) != 0 || r.res != (long long)len) {
            gv_free(buf);
            buf = NULL;
        }
    }
    posting_extent_unpin(cat, e);
    return buf;
}

static int posting_coded_visit(GV_PostingCatalog *cat, const PostingSegmentRef *ref, GV_PostingVisitFn fn, void *ctx)
{
    uint8_t *buf = posting_extent_read(cat, ref->extent, ref->offset, (size_t)ref->byte_len);
    if (!buf) return -1;
    int rc = gv_get_u64(buf + 8) == ref->head_id && gv_get_u64(buf + 16) == ref->sequence
                 ? posting_coded_visit_aligned(buf, (size_t)ref->byte_len, 0, fn, ctx) : -1;
    gv_free(buf);
    return rc;
}

/** One segment being encoded for a commit. */
typedef struct {
    const GV_PostingHeadWrite *write;
    const GV_PostingWriteEntry *const *entries;
    size_t count;
    size_t vector_count;
    PostingSegmentRef ref;
    uint8_t *buf;
} PostingPiece;

typedef struct {
    PostingPiece *pieces;
    const GV_RbqCodec *codec;
    size_t dimension;
    uint64_t commit_ts;
    int sq8;
} PostingEncodeJob;

/** @brief Encode piece @p t of the job into its own buffer; buf stays NULL on failure. */
static void posting_encode_task(void *ctx, size_t t)
{
    PostingEncodeJob *job = (PostingEncodeJob *)ctx;
    PostingPiece *p = &job->pieces[t];
    size_t dim = job->dimension, bits = gv_rbq_bits(job->codec), nvec = p->vector_count;
    PostingCodedLayout l = posting_coded_layout(p->count, nvec, dim, job->sq8);
    uint8_t *buf = (uint8_t *)gv_calloc(1, l.total);
    float *rot = (float *)gv_alloc(bits * sizeof(float));
    uint8_t *codes = (uint8_t *)gv_alloc((nvec ? nvec : 1) * (bits / 8));
    if (!buf || !rot || !codes) {
        gv_free(buf);
        gv_free(rot);
        gv_free(codes);
        return;
    }
    uint64_t *ids = (uint64_t *)(void *)(buf + l.ids);
    uint32_t *versions = (uint32_t *)(void *)(buf + l.versions), *crcs = (uint32_t *)(void *)(buf + l.crcs);
    GV_RbqFactor *factors = (GV_RbqFactor *)(void *)(buf + l.factors);
    for (size_t i = 0; i < p->count; ++i) {
        ids[i] = p->entries[i]->vector_id;
        versions[i] = p->entries[i]->version;
        if (i >= nvec) continue;
        const float *vec = p->entries[i]->data;
        uint8_t *rec = buf + l.vectors + i * l.vector_bytes;
        gv_rbq_rotate(job->codec, vec, rot);
        gv_rbq_encode(job->codec, rot, p->write->rot_centroid, codes + i * (bits / 8), &factors[i]);
        if (job->sq8) posting_vector_encode_sq8(vec, dim, rec);
        else memcpy(rec, vec, dim * sizeof(float));
        crcs[i] = posting_crc32_bulk(rec, l.vector_bytes);
    }
    gv_rbq_pack(bits, codes, nvec, buf + l.codes);
    gv_free(rot);
    gv_free(codes);
    memcpy(buf, GV_POSTING_SEG_MAGIC, 4);
    gv_put_u32(buf + 4, GV_POSTING_SEG_FMT_CODED);
    gv_put_u64(buf + 8, p->ref.head_id);
    gv_put_u64(buf + 16, p->ref.sequence);
    gv_put_u32(buf + 24, (uint32_t)p->count);
    gv_put_u32(buf + 28, (uint32_t)dim);
    gv_put_u32(buf + 32, (uint32_t)nvec);
    gv_put_u32(buf + 36, job->sq8 ? 1u : 0u);
    gv_put_u64(buf + 40, job->commit_ts);
    gv_put_u64(buf + 48, gv_rbq_seed(job->codec));
    gv_put_u64(buf + 56, l.hot_len);
    gv_put_u64(buf + 64, l.total);
    if (nvec) {
        memcpy(buf + l.centroid, p->write->centroid, dim * sizeof(float));
        gv_put_u32(buf + 76, posting_crc32_bulk(p->write->centroid, dim * sizeof(float)));
    }
    gv_put_u32(buf + 72, posting_crc32_bulk(buf + GV_POSTING_CODED_HDR, l.hot_len - GV_POSTING_CODED_HDR));
    gv_put_u32(buf + 124, gv_crc32(buf, 124));
    p->buf = buf;
}

/** @brief Encode and append every piece, a bounded amount in memory at a time. Not yet durable. */
static int posting_write_pieces(GV_PostingCatalog *cat, PostingEncodeJob *job, size_t n)
{
    int rc = 0;
    PostingPiece *all = job->pieces;
    for (size_t at = 0; at < n && rc == 0;) {
        size_t end = at, bytes = 0;
        while (end < n && (end == at || bytes + all[end].ref.byte_len <= GV_POSTING_ENCODE_WINDOW)) {
            bytes += (size_t)all[end++].ref.byte_len;
        }
        job->pieces = all + at;
        gv_search_pool_run(end - at, posting_encode_task, job);
        for (size_t i = at; i < end; ++i) {
            if (rc == 0 && (!all[i].buf || posting_extent_write(cat, all[i].buf, (size_t)all[i].ref.byte_len,
                                                                &all[i].ref.extent, &all[i].ref.offset) != 0)) {
                rc = -1;
            }
            gv_free(all[i].buf);
            all[i].buf = NULL;
        }
        at = end;
    }
    job->pieces = all;
    return rc;
}

/**
 * @brief Swap in a catalog without @p dropped and with @p added; -1 leaves the old one in place.
 *
 * Both lists are sorted by (head, sequence).
 */
static int posting_catalog_swap(GV_PostingCatalog *cat, const PostingSegmentRef *dropped, size_t n_drop,
                                const PostingSegmentRef *added, size_t n_add)
{
    size_t cap = cat->segment_count + n_add, n = 0, d = 0, a = 0;
    PostingSegmentRef *next = (PostingSegmentRef *)gv_alloc((cap ? cap : 1) * sizeof(*next));
    if (!next) return -1;
    for (size_t i = 0; i < cat->segment_count; ++i) {
        if (d < n_drop && posting_segment_ref_cmp(&cat->segments[i], &dropped[d]) == 0) {
            d++;
            continue;
        }
        while (a < n_add && posting_segment_ref_cmp(&added[a], &cat->segments[i]) < 0) next[n++] = added[a++];
        next[n++] = cat->segments[i];
    }
    while (a < n_add) next[n++] = added[a++];

    PostingSegmentRef *old = cat->segments;
    size_t old_count = cat->segment_count, old_cap = cat->segment_cap;
    cat->segments = next;
    cat->segment_count = n;
    cat->segment_cap = cap ? cap : 1;
    if (posting_catalog_persist(cat, dropped, n_drop, added, n_add, NULL) != 0) {
        cat->segments = old;
        cat->segment_count = old_count;
        cat->segment_cap = old_cap;
        cat->force_snapshot = 2;
        gv_free(next);
        return -1;
    }
    gv_free(old);
    return 0;
}

static int posting_head_write_cmp(const void *a, const void *b)
{
    uint64_t x = (*(const GV_PostingHeadWrite *const *)a)->head_id, y = (*(const GV_PostingHeadWrite *const *)b)->head_id;
    return (x > y) - (x < y);
}

int posting_catalog_commit(GV_PostingCatalog *cat, const GV_PostingHeadWrite *writes, size_t n, size_t dimension,
                           const GV_RbqCodec *codec, int use_sq8)
{
    if (!cat || !codec || dimension == 0 || (n > 0 && !writes) || (dimension + 63) / 64 * 64 != gv_rbq_bits(codec)) return -1;
    size_t entries = 0, max_pieces = 0, max_drop = 0, n_drop = 0;
    const GV_PostingHeadWrite **order = (const GV_PostingHeadWrite **)gv_alloc((n ? n : 1) * sizeof(*order));
    if (!order) return -1;
    for (size_t i = 0; i < n; ++i) {
        order[i] = &writes[i];
        entries += writes[i].entry_count;
        max_pieces += writes[i].entry_count / GV_POSTING_BLOCK_MAX + 1;
        size_t lo, hi;
        posting_head_range(cat, writes[i].head_id, &lo, &hi);
        if (writes[i].replace) max_drop += hi - lo;
    }
    qsort(order, n, sizeof(*order), posting_head_write_cmp);

    const GV_PostingWriteEntry **sorted = (const GV_PostingWriteEntry **)gv_alloc((entries ? entries : 1) * sizeof(*sorted));
    PostingPiece *pieces = (PostingPiece *)gv_calloc(max_pieces ? max_pieces : 1, sizeof(*pieces));
    PostingSegmentRef *added = (PostingSegmentRef *)gv_calloc(max_pieces ? max_pieces : 1, sizeof(*added));
    PostingSegmentRef *dropped = (PostingSegmentRef *)gv_alloc((max_drop ? max_drop : 1) * sizeof(*dropped));
    int rc = -1;
    if (!sorted || !pieces || !added || !dropped) goto done;

    size_t np = 0, base = 0;
    for (size_t i = 0; i < n; ++i) {
        const GV_PostingHeadWrite *w = order[i];
        if (i > 0 && order[i - 1]->head_id == w->head_id) goto done;
        size_t lo, hi, live = 0;
        posting_head_range(cat, w->head_id, &lo, &hi);
        uint64_t seq = hi > lo ? cat->segments[hi - 1].sequence + 1 : 0;
        for (size_t j = lo; w->replace && j < hi; ++j) {
            if (cat->segments[j].sequence >= w->replace_from) dropped[n_drop++] = cat->segments[j];
        }
        for (int pass = 0, at = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < w->entry_count; ++j) {
                int del = (w->entries[j].flags & GV_POSTING_FLAG_DELETED) != 0;
                if (del != pass) continue;
                if (!del && (!w->entries[j].data || !w->centroid || !w->rot_centroid)) goto done;
                sorted[base + (size_t)at++] = &w->entries[j];
                live += !del;
            }
        }
        for (size_t at = 0; at < w->entry_count; at += GV_POSTING_BLOCK_MAX) {
            PostingPiece *p = &pieces[np++];
            p->write = w;
            p->entries = sorted + base + at;
            p->count = w->entry_count - at < GV_POSTING_BLOCK_MAX ? w->entry_count - at : GV_POSTING_BLOCK_MAX;
            p->vector_count = live <= at ? 0 : live - at < p->count ? live - at : p->count;
            PostingCodedLayout l = posting_coded_layout(p->count, p->vector_count, dimension, use_sq8);
            if (l.hot_len > UINT32_MAX) goto done;
            p->ref = (PostingSegmentRef){ .head_id = w->head_id, .sequence = seq++, .byte_len = l.total,
                                          .live_count = (uint32_t)p->vector_count, .records = (uint32_t)p->count,
                                          .hot_len = (uint32_t)l.hot_len };
        }
        base += w->entry_count;
    }
    if (np == 0 && n_drop == 0) {
        rc = 0;
        goto done;
    }
    PostingEncodeJob job = { .pieces = pieces, .codec = codec, .dimension = dimension,
                             .commit_ts = ++cat->commit_counter, .sq8 = use_sq8 };
    if (posting_write_pieces(cat, &job, np) != 0) goto done;
    for (size_t i = 0; i < np; ++i) added[i] = pieces[i].ref;
    if (posting_catalog_swap(cat, dropped, n_drop, added, np) != 0) goto done;
    for (size_t i = 0; i < np; ++i) posting_extent_find(cat, added[i].extent)->live += added[i].byte_len;
    for (size_t i = 0; i < n_drop; ++i) {
        posting_segment_forget(cat, &dropped[i], 1);
        gv_free(dropped[i].rel_path);
    }
    rc = 0;

done:
    gv_free(order);
    gv_free(sorted);
    gv_free(pieces);
    gv_free(added);
    gv_free(dropped);
    return rc;
}

void posting_catalog_tail(const GV_PostingCatalog *cat, uint64_t head_id, size_t max_bytes, GV_PostingTail *out)
{
    memset(out, 0, sizeof(*out));
    size_t lo, hi;
    posting_head_range(cat, head_id, &lo, &hi);
    for (size_t tier = GV_POSTING_FOLD_RUN; tier <= GV_POSTING_BLOCK_MAX; tier *= GV_POSTING_FOLD_RUN) {
        size_t at = hi, records = 0, bytes = 0;
        while (at > lo && cat->segments[at - 1].extent != 0 && cat->segments[at - 1].records < tier) {
            at--;
            records += cat->segments[at].records;
            bytes += (size_t)cat->segments[at].byte_len;
        }
        if (bytes > max_bytes) break;
        if (hi - at < GV_POSTING_FOLD_RUN) continue;
        *out = (GV_PostingTail){ .from = cat->segments[at].sequence, .records = records, .bytes = bytes, .whole = at == lo };
    }
}

int posting_catalog_reclaim(GV_PostingCatalog *cat, size_t max_bytes, size_t *out_freed)
{
    if (out_freed) *out_freed = 0;
    if (!cat) return -1;
    size_t copied = 0;
    for (size_t x = cat->extent_count; x-- > 0 && copied < max_bytes;) {
        if (x >= cat->extent_count) continue;
        PostingExtent *e = cat->extents[x];
        if (e == cat->write_extent || e->live * 2 >= e->size) continue;
        uint64_t id = e->id, size = e->size, live = e->live;
        size_t n = 0;
        for (size_t i = 0; i < cat->segment_count; ++i) n += cat->segments[i].extent == id;
        PostingSegmentRef *from = (PostingSegmentRef *)gv_alloc((n ? n : 1) * 2 * sizeof(*from)), *to = from + n;
        if (!from) return -1;
        n = 0;
        int rc = 0;
        for (size_t i = 0; i < cat->segment_count && rc == 0; ++i) {
            const PostingSegmentRef *r = &cat->segments[i];
            if (r->extent != id) continue;
            uint8_t *buf = posting_extent_read(cat, id, r->offset, (size_t)r->byte_len);
            from[n] = to[n] = *r;
            if (!buf || posting_coded_visit_aligned(buf, (size_t)r->byte_len, 0, NULL, NULL) != 0 ||
                posting_extent_write(cat, buf, (size_t)r->byte_len, &to[n].extent, &to[n].offset) != 0) {
                rc = -1;
            }
            gv_free(buf);
            n++;
        }
        if (rc == 0) rc = posting_catalog_swap(cat, from, n, to, n);
        for (size_t i = 0; i < n && rc == 0; ++i) {
            posting_extent_find(cat, to[i].extent)->live += to[i].byte_len;
            posting_segment_forget(cat, &from[i], 1);
        }
        gv_free(from);
        if (rc != 0) return -1;
        copied += (size_t)live;
        if (out_freed) *out_freed += (size_t)(size - live);
    }
    return 0;
}

void posting_blocks_free(GV_PostingBlock *blocks, size_t count)
{
    if (!blocks) return;
    for (size_t i = 0; i < count; ++i) gv_disk_page_ref_release(blocks[i].ref);
    gv_free(blocks);
}

/** @brief Point @p b at the pinned bytes of @p ref; @p verify is set for bytes that come straight from disk. */
static int posting_block_attach(const PostingSegmentRef *ref, const uint8_t *data, size_t len, size_t dimension,
                                uint64_t seed, int verify, GV_PostingBlock *b)
{
    PostingCodedInfo info;
    if (posting_coded_parse(data, len, dimension, verify, &info, b) != 0 || info.head_id != ref->head_id ||
        info.sequence != ref->sequence || info.dimension != dimension || info.seed != seed ||
        info.layout.total != ref->byte_len) {
        return -1;
    }
    b->extent = ref->extent;
    b->cold_offset = ref->offset + info.layout.centroid;
    return 0;
}

int posting_catalog_load_blocks(GV_PostingCatalog *cat, const uint64_t *heads, size_t nheads, size_t dimension,
                                const GV_RbqCodec *codec, GV_PostingBlock **out, size_t *out_count)
{
    *out = NULL;
    *out_count = 0;
    size_t n = 0, lo, hi, miss = 0;
    for (size_t i = 0; i < nheads; ++i) {
        posting_head_range(cat, heads[i], &lo, &hi);
        n += hi - lo;
    }
    if (n == 0) return 0;
    GV_DiskPageCache *cache = posting_active_cache(cat);
    uint64_t seed = gv_rbq_seed(codec);
    GV_PostingBlock *blocks = (GV_PostingBlock *)gv_calloc(n, sizeof(*blocks));
    GV_IoRead *reads = (GV_IoRead *)gv_alloc(n * sizeof(*reads));
    size_t *read_block = (size_t *)gv_alloc(n * sizeof(*read_block));
    const PostingSegmentRef **refs = (const PostingSegmentRef **)gv_alloc(n * sizeof(*refs));
    PostingExtent **pins = (PostingExtent **)gv_alloc(n * sizeof(*pins));
    int rc = blocks && reads && read_block && refs && pins ? 0 : -1;
    size_t at = 0;
    for (size_t i = 0; i < nheads && rc == 0; ++i) {
        posting_head_range(cat, heads[i], &lo, &hi);
        for (size_t j = lo; j < hi && rc == 0; ++j, ++at) {
            const PostingSegmentRef *r = refs[at] = &cat->segments[j];
            GV_PostingBlock *b = &blocks[at];
            if (r->extent == 0) {
                b->head_id = r->head_id;
                b->sequence = r->sequence;
                b->legacy = 1;
                continue;
            }
            PostingBlockKey key = { r->extent, r->offset };
            GV_DiskPageRef *ref = gv_disk_page_cache_acquire(cache, &key, sizeof(key));
            if (ref) {
                size_t len;
                const uint8_t *data = gv_disk_page_ref_data(ref, &len);
                rc = posting_block_attach(r, data, len, dimension, seed, 0, b);
                b->ref = ref;
                continue;
            }
            PostingExtent *e = posting_extent_pin(cat, r->extent);
            uint8_t *buf = e ? (uint8_t *)gv_alloc(r->hot_len) : NULL;
            if (e && !buf) posting_extent_unpin(cat, e);
            if (!buf) {
                rc = -1;
                break;
            }
            pins[miss] = e;
            read_block[miss] = at;
            reads[miss++] = (GV_IoRead){ .fd = e->fd, .buf = buf, .len = r->hot_len, .off = r->offset };
        }
    }
    if (rc == 0 && miss > 0) rc = gv_io_read_batch(reads, miss);
    for (size_t i = 0; i < miss; ++i) {
        posting_extent_unpin(cat, pins[i]);
        const PostingSegmentRef *r = refs[read_block[i]];
        GV_PostingBlock *b = &blocks[read_block[i]];
        if (rc != 0 || reads[i].res != (long long)r->hot_len ||
            posting_block_attach(r, (const uint8_t *)reads[i].buf, r->hot_len, dimension, seed, 1, b) != 0) {
            rc = -1;
            gv_free(reads[i].buf);
            continue;
        }
        PostingBlockKey key = { r->extent, r->offset };
        b->ref = gv_disk_page_cache_adopt(cache, &key, sizeof(key), (uint8_t *)reads[i].buf, r->hot_len);
        size_t len;
        const uint8_t *data = gv_disk_page_ref_data(b->ref, &len);
        GV_DiskPageRef *ref = b->ref;
        if (!data || posting_block_attach(r, data, len, dimension, seed, 0, b) != 0) rc = -1;
        b->ref = ref;
    }
    gv_free(reads);
    gv_free(read_block);
    gv_free(refs);
    gv_free(pins);
    if (rc != 0) {
        posting_blocks_free(blocks, blocks ? n : 0);
        return -1;
    }
    *out = blocks;
    *out_count = n;
    return 0;
}

GV_PostingVectorLoc posting_block_vector(const GV_PostingBlock *block, size_t slot, size_t dimension)
{
    size_t bytes = posting_vector_bytes(dimension, (int)block->sq8);
    return (GV_PostingVectorLoc){
        .extent = block->extent,
        .offset = block->cold_offset + posting_align_up(dimension * sizeof(float), 64) + slot * bytes,
        .crc = block->vector_crcs[slot],
        .sq8 = block->sq8
    };
}

int posting_catalog_block_centroid(GV_PostingCatalog *cat, const GV_PostingBlock *block, size_t dimension, float *out)
{
    uint8_t *buf = posting_extent_read(cat, block->extent, block->cold_offset, dimension * sizeof(float));
    if (!buf) return -1;
    int rc = posting_crc32_bulk(buf, dimension * sizeof(float)) == block->centroid_crc ? 0 : -1;
    memcpy(out, buf, dimension * sizeof(float));
    gv_free(buf);
    return rc;
}

/** @brief Turn the stored bytes of a vector into floats. */
static void posting_vector_restore(const GV_PostingVectorLoc *l, const uint8_t *bytes, size_t dimension, float *out)
{
    if (l->sq8) posting_vector_decode(bytes, dimension, 1, out);
    else if ((const uint8_t *)out != bytes) memcpy(out, bytes, dimension * sizeof(float));
}

/** @brief Restore vector @p l from the cache; 1 on a hit. */
static int posting_vector_cached(GV_DiskPageCache *cache, const GV_PostingVectorLoc *l, size_t dimension, float *out)
{
    PostingVectorKey key = { l->extent, l->offset, l->crc };
    GV_DiskPageRef *ref = gv_disk_page_cache_acquire(cache, &key, sizeof(key));
    if (!ref) return 0;
    posting_vector_restore(l, gv_disk_page_ref_data(ref, NULL), dimension, out);
    gv_disk_page_ref_release(ref);
    return 1;
}

int posting_catalog_read_vectors(GV_PostingCatalog *cat, const GV_PostingVectorLoc *locs, size_t n, size_t dimension,
                                 int cached, float *out)
{
    if (n == 0) return 0;
    size_t row = dimension * sizeof(float), sq8_row = posting_vector_bytes(dimension, 1);
    int any_sq8 = 0;
    for (size_t i = 0; i < n; ++i) any_sq8 |= locs[i].sq8 != 0;
    GV_DiskPageCache *cache = cached ? posting_active_cache(cat) : NULL;
    GV_IoRead *reads = (GV_IoRead *)gv_alloc(n * (sizeof(*reads) + sizeof(PostingExtent *) + sizeof(size_t)));
    uint8_t *packed = any_sq8 ? (uint8_t *)gv_alloc(n * sq8_row) : NULL;
    if (!reads || (any_sq8 && !packed)) {
        gv_free(reads);
        gv_free(packed);
        return -1;
    }
    PostingExtent **pins = (PostingExtent **)(void *)(reads + n);
    size_t *who = (size_t *)(void *)(pins + n), miss = 0;
    int rc = 0;
    for (size_t i = 0; i < n && rc == 0; ++i) {
        const GV_PostingVectorLoc *l = &locs[i];
        if (cache && posting_vector_cached(cache, l, dimension, out + i * dimension)) continue;
        PostingExtent *e = posting_extent_pin(cat, l->extent);
        if (!e) {
            rc = -1;
            break;
        }
        pins[miss] = e;
        who[miss] = i;
        reads[miss++] = (GV_IoRead){ .fd = e->fd, .off = l->offset, .len = l->sq8 ? sq8_row : row,
                                     .buf = l->sq8 ? packed + i * sq8_row : (uint8_t *)out + i * row };
    }
    if (rc == 0 && miss > 0) rc = gv_io_read_batch(reads, miss);
    for (size_t j = 0; j < miss; ++j) posting_extent_unpin(cat, pins[j]);
    for (size_t j = 0; j < miss && rc == 0; ++j) {
        const GV_PostingVectorLoc *l = &locs[who[j]];
        const uint8_t *bytes = (const uint8_t *)reads[j].buf;
        if (reads[j].res != (long long)reads[j].len || posting_crc32_bulk(bytes, reads[j].len) != l->crc) {
            rc = -1;
            break;
        }
        PostingVectorKey key = { l->extent, l->offset, l->crc };
        if (cache) gv_disk_page_cache_offer(cache, &key, sizeof(key), bytes, reads[j].len);
        posting_vector_restore(l, bytes, dimension, out + who[j] * dimension);
    }
    gv_free(reads);
    gv_free(packed);
    return rc;
}
