#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "storage/posting_list.h"
#include "core/id_bitmap.h"
#include "index/rabitq_code.h"
#include "core/utils.h"
#include "../test_tmp.h"

static uint32_t posting_test_crc32(const void *data, size_t len)
{
    uint32_t crc = gv_crc32_init();
    crc = gv_crc32_update(crc, data, len);
    return gv_crc32_finish(crc);
}

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int posting_test_count_visit(void *ctx, const GV_PostingEntry *entry)
{
    (void)entry;
    (*(size_t *)ctx)++;
    return 0;
}

static int test_posting_segment_encode_parse(void)
{
    GV_PostingWriteEntry entries[2];
    memset(entries, 0, sizeof(entries));
    float v0[4] = {1.f, 0.f, 0.f, 0.f};
    float v1[4] = {0.f, 1.f, 0.f, 0.f};
    entries[0].vector_id = 10;
    entries[0].version = 1;
    entries[0].flags = 0;
    entries[0].data = v0;
    entries[1].vector_id = 20;
    entries[1].version = 1;
    entries[1].flags = 0;
    entries[1].data = v1;

    uint8_t *buf = NULL;
    size_t len = 0;
    ASSERT(posting_segment_encode(7, 0, entries, 2, 4, 4096, &buf, &len) == 0, "encode");
    ASSERT(buf != NULL && len >= 4096, "encoded length sector-aligned");

    size_t visit_count = 0;
    ASSERT(posting_segment_parse_buffer(buf, len, 8, posting_test_count_visit, &visit_count) == 0, "parse");
    ASSERT(visit_count == 2, "two entries parsed");

    gv_free(buf);
    return 0;
}

static int test_posting_catalog_append_and_load(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_cat", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open catalog");

    float vec[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    GV_PostingWriteEntry e;
    memset(&e, 0, sizeof(e));
    e.vector_id = 42;
    e.version = 1;
    e.flags = 0;
    e.data = vec;

    ASSERT(posting_catalog_append_segment(cat, 0, &e, 1, 8) == 0, "append segment");
    ASSERT(posting_catalog_segment_count(cat) == 1, "one segment");
    posting_catalog_close(cat);

    cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "reopen catalog");
    ASSERT(posting_catalog_segment_count(cat) == 1, "segment persisted");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 0, &view) == 0, "materialize");
    ASSERT(view.count == 1, "one live vector");
    ASSERT(view.entries[0].vector_id == 42, "vector id");
    ASSERT(fabsf(view.entries[0].data[0] - 0.1f) < 1e-5f, "vector data");

    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_version_skip(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_ver", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float old_v[4] = {1.f, 0.f, 0.f, 0.f};
    float new_v[4] = {0.f, 1.f, 0.f, 0.f};

    GV_PostingWriteEntry e1 = { .vector_id = 100, .version = 1, .flags = 0, .data = old_v };
    GV_PostingWriteEntry e2 = { .vector_id = 100, .version = 2, .flags = 0, .data = new_v };

    ASSERT(posting_catalog_append_segment(cat, 1, &e1, 1, 4) == 0, "append v1");
    ASSERT(posting_catalog_append_segment(cat, 1, &e2, 1, 4) == 0, "append v2");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 1, &view) == 0, "materialize");
    ASSERT(view.count == 1, "dedup to one vector");
    ASSERT(view.entries[0].version == 2, "max version kept");
    ASSERT(fabsf(view.entries[0].data[1] - 1.f) < 1e-5f, "new vector data");

    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_deleted_tombstone(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_del", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float v[4] = {1.f, 2.f, 3.f, 4.f};
    GV_PostingWriteEntry live = { .vector_id = 5, .version = 1, .flags = 0, .data = v };
    GV_PostingWriteEntry del = { .vector_id = 5, .version = 2, .flags = GV_POSTING_FLAG_DELETED, .data = v };

    ASSERT(posting_catalog_append_segment(cat, 2, &live, 1, 4) == 0, "append live");
    ASSERT(posting_catalog_append_segment(cat, 2, &del, 1, 4) == 0, "append tombstone");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 2, &view) == 0, "materialize");
    ASSERT(view.count == 0, "deleted vector excluded");

    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_corrupt_segment(void)
{
    uint8_t bad[128];
    memset(bad, 0, sizeof(bad));
    memcpy(bad, "GVPS", 4);
    ASSERT(posting_segment_parse_buffer(bad, sizeof(bad), 128, NULL, NULL) != 0, "reject corrupt");
    return 0;
}

static int test_posting_bulk_append(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_bulk", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    const size_t n = 10000;
    const size_t dim = 16;
    GV_PostingWriteEntry *batch = (GV_PostingWriteEntry *)gv_calloc(n, sizeof(GV_PostingWriteEntry));
    float *data = (float *)gv_alloc(n * dim * sizeof(float));
    ASSERT(batch && data, "alloc batch");

    for (size_t i = 0; i < n; ++i) {
        batch[i].vector_id = (uint64_t)(i + 1);
        batch[i].version = 1;
        batch[i].flags = 0;
        batch[i].data = data + i * dim;
        for (size_t d = 0; d < dim; ++d) {
            data[i * dim + d] = (float)(i + d) * 0.001f;
        }
    }

    ASSERT(posting_catalog_append_segment(cat, 99, batch, n, dim) == 0, "append 10k vectors");
    ASSERT(posting_catalog_segment_count_for_head(cat, 99) == 1, "single segment");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 99, &view) == 0, "materialize 10k");
    ASSERT(view.count == n, "all vectors materialized");
    ASSERT(view.entries[0].vector_id == 1, "first id");
    ASSERT(view.entries[n - 1].vector_id == n, "last id");

    posting_head_view_free(&view);
    gv_free(batch);
    gv_free(data);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_multi_segment_merge(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_multi", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float a[4] = {1, 0, 0, 0};
    float b[4] = {0, 1, 0, 0};
    GV_PostingWriteEntry e1 = { .vector_id = 1, .version = 1, .flags = 0, .data = a };
    GV_PostingWriteEntry e2 = { .vector_id = 2, .version = 1, .flags = 0, .data = b };

    ASSERT(posting_catalog_append_segment(cat, 3, &e1, 1, 4) == 0, "seg0");
    ASSERT(posting_catalog_append_segment(cat, 3, &e2, 1, 4) == 0, "seg1");
    ASSERT(posting_catalog_segment_count_for_head(cat, 3) == 2, "two segments");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 3, &view) == 0, "merge segments");
    ASSERT(view.count == 2, "two vectors");

    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_sq8_payload(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_sq8", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float v[4] = {0.f, 0.5f, 1.f, -1.f};
    GV_PostingWriteEntry e = { .vector_id = 7, .version = 1, .flags = 0, .data = v };
    GV_PostingSegmentParams params = { .payload_type = GV_POSTING_PAYLOAD_SQ8 };

    ASSERT(posting_catalog_append_segment_ex(cat, 4, &e, 1, 4, &params) == 0, "append sq8");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 4, &view) == 0, "materialize sq8");
    ASSERT(view.count == 1, "one vector");
    ASSERT(fabsf(view.entries[0].data[1] - 0.5f) < 0.02f, "sq8 round-trip");

    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_corrupt_catalog(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_badcat", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");
    float v[4] = {1, 0, 0, 0};
    GV_PostingWriteEntry e = { .vector_id = 1, .version = 1, .flags = 0, .data = v };
    ASSERT(posting_catalog_append_segment(cat, 0, &e, 1, 4) == 0, "append");
    posting_catalog_close(cat);

    char cat_path[640];
    snprintf(cat_path, sizeof(cat_path), "%s/%s", dir, GV_POSTING_CATALOG_FILENAME);
    FILE *f = fopen(cat_path, "r+b");
    ASSERT(f != NULL, "open catalog for corrupt");
    fputc('X', f);
    fclose(f);

    cat = posting_catalog_open(dir, 4096);
    ASSERT(cat == NULL, "reject corrupt catalog");
    return 0;
}

static int test_posting_live_count_reconcile(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_live", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float old_v[4] = {1, 0, 0, 0};
    float new_v[4] = {0, 1, 0, 0};
    GV_PostingWriteEntry e1 = { .vector_id = 50, .version = 1, .flags = 0, .data = old_v };
    GV_PostingWriteEntry e2 = { .vector_id = 50, .version = 2, .flags = 0, .data = new_v };

    ASSERT(posting_catalog_append_segment(cat, 5, &e1, 1, 4) == 0, "append v1");
    ASSERT(posting_catalog_append_segment(cat, 5, &e2, 1, 4) == 0, "append v2");
    ASSERT(posting_catalog_head_live_count(cat, 5) == 1, "one live vector");

    ASSERT(posting_catalog_reconcile_live_counts(cat) == 0, "reconcile");
    ASSERT(posting_catalog_segment_count_for_head(cat, 5) == 2, "still two segments");

    posting_catalog_close(cat);
    return 0;
}

static int test_posting_segment_cache(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_cache", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");
    posting_catalog_set_cache_mb(cat, 16);

    float v[4] = {1, 2, 3, 4};
    GV_PostingWriteEntry e = { .vector_id = 1, .version = 1, .flags = 0, .data = v };
    ASSERT(posting_catalog_append_segment(cat, 6, &e, 1, 4) == 0, "append");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 6, &view) == 0, "materialize pass 1");
    posting_head_view_free(&view);

    GV_PostingCacheStats stats;
    posting_catalog_get_cache_stats(cat, &stats);
    ASSERT(stats.cache_misses >= 1, "first read misses cache");

    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 6, &view) == 0, "materialize pass 2");
    posting_head_view_free(&view);

    posting_catalog_get_cache_stats(cat, &stats);
    ASSERT(stats.cache_hits >= 1, "second read hits cache");

    posting_catalog_close(cat);
    return 0;
}

static int test_posting_v1_segment_compat(void)
{
    const size_t dim = 4, sector = 4096;
    const size_t entries_off = 4096;
    const size_t payload = dim * sizeof(float);
    const size_t stride = 16 + payload;
    const size_t total = ((entries_off + stride) + sector - 1) / sector * sector;

    uint8_t *buf = (uint8_t *)calloc(1, total);
    ASSERT(buf, "alloc v1 buffer");

    memcpy(buf, "GVPS", 4);
    uint32_t ver = 1; memcpy(buf + 4, &ver, 4);
    uint32_t ec = 1;  memcpy(buf + 24, &ec, 4);
    uint32_t d = (uint32_t)dim; memcpy(buf + 28, &d, 4);

    uint8_t *ent = buf + entries_off;
    uint64_t vid = 9; memcpy(ent, &vid, 8);
    ent[8] = 1;
    ent[9] = 0;
    memcpy(ent + 12, &d, 4);
    float v[4] = {0.25f, 0.5f, 0.75f, 1.f};
    memcpy(ent + 16, v, payload);

    uint32_t ecrc = posting_test_crc32(buf + entries_off, stride);
    memcpy(buf + 32, &ecrc, 4);
    uint32_t hcrc = posting_test_crc32(buf, 36);
    memcpy(buf + 36, &hcrc, 4);

    size_t count = 0;
    ASSERT(posting_segment_parse_buffer(buf, total, 8, posting_test_count_visit, &count) == 0,
           "parse hand-crafted v1 segment");
    ASSERT(count == 1, "v1 compat entry");

    free(buf);
    return 0;
}

static int test_posting_pq_payload(void)
{
    const size_t dim = 4;
    const uint32_t pq_m = 2;
    float codebook[1024];
    memset(codebook, 0, sizeof(codebook));
    codebook[3 * 2 + 0] = 1.f;
    codebook[3 * 2 + 1] = 2.f;
    codebook[1u * 256u * 2u + 7u * 2u + 0] = 3.f;
    codebook[1u * 256u * 2u + 7u * 2u + 1] = 4.f;
    uint8_t codes[2] = {3, 7};

    GV_PostingWriteEntry e = {
        .vector_id = 11, .version = 1, .flags = 0, .codes = codes
    };
    GV_PostingSegmentParams params = {
        .payload_type = GV_POSTING_PAYLOAD_PQ,
        .pq_m = pq_m,
        .pq_codebook = codebook
    };

    uint8_t *buf = NULL;
    size_t len = 0;
    ASSERT(posting_segment_encode_ex(0, 0, &e, 1, dim, 4096, &params, 0, &buf, &len) == 0, "encode pq");

    size_t count = 0;
    ASSERT(posting_segment_parse_buffer(buf, len, dim, posting_test_count_visit, &count) == 0,
           "parse pq");
    ASSERT(count == 1, "one pq entry");

    gv_free(buf);
    return 0;
}

static int test_posting_pq_materialize(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_pq_mat", "") != 0) return 0;

    const size_t dim = 4;
    const uint32_t pq_m = 2;
    float codebook[1024];
    memset(codebook, 0, sizeof(codebook));
    codebook[3 * 2 + 0] = 1.f;
    codebook[3 * 2 + 1] = 2.f;
    codebook[1u * 256u * 2u + 7u * 2u + 0] = 3.f;
    codebook[1u * 256u * 2u + 7u * 2u + 1] = 4.f;
    uint8_t codes[2] = {3, 7};

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    GV_PostingWriteEntry e = {
        .vector_id = 21, .version = 1, .flags = 0, .codes = codes
    };
    GV_PostingSegmentParams params = {
        .payload_type = GV_POSTING_PAYLOAD_PQ,
        .pq_m = pq_m,
        .pq_codebook = codebook
    };
    float dummy[4] = {0};
    e.data = dummy;

    ASSERT(posting_catalog_append_segment_ex(cat, 8, &e, 1, dim, &params) == 0, "append pq");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 8, &view) == 0, "materialize pq");
    ASSERT(view.count == 1, "one pq vector");
    ASSERT(fabsf(view.entries[0].data[0] - 1.f) < 1e-5f, "pq dequant d0");
    ASSERT(fabsf(view.entries[0].data[3] - 4.f) < 1e-5f, "pq dequant d3");

    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_auto_live_count_on_read(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_autolive", "") != 0) return 0;

    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");
    ASSERT(posting_catalog_get_auto_live_count(cat) == 1, "auto live default on");

    float old_v[4] = {1, 0, 0, 0};
    float new_v[4] = {0, 1, 0, 0};
    GV_PostingWriteEntry e1 = { .vector_id = 50, .version = 1, .flags = 0, .data = old_v };
    GV_PostingWriteEntry e2 = { .vector_id = 50, .version = 2, .flags = 0, .data = new_v };

    ASSERT(posting_catalog_append_segment(cat, 5, &e1, 1, 4) == 0, "append v1");
    ASSERT(posting_catalog_segment_live_count(cat, 5, 0) == 1, "append sets live_count");

    ASSERT(posting_catalog_append_segment(cat, 5, &e2, 1, 4) == 0, "append v2");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 5, &view) == 0, "materialize triggers reconcile");
    posting_head_view_free(&view);

    ASSERT(posting_catalog_segment_live_count(cat, 5, 0) == 0, "stale segment live_count");
    ASSERT(posting_catalog_segment_live_count(cat, 5, 1) == 1, "winning segment live_count");

    posting_catalog_close(cat);
    return 0;
}

static int test_posting_version_wide(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_vwide", "") != 0) return 0;
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float v[4] = {1.f, 2.f, 3.f, 4.f};
    GV_PostingWriteEntry e = { .vector_id = 7, .version = 300000u, .flags = 0, .data = v };
    ASSERT(posting_catalog_append_segment(cat, 1, &e, 1, 4) == 0, "append version 300000");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 1, &view) == 0, "materialize");
    ASSERT(view.count == 1, "one entry");
    ASSERT(view.entries[0].version == 300000u, "wide version preserved (no u8 wrap)");
    posting_head_view_free(&view);
    posting_catalog_close(cat);
    return 0;
}

static int posting_commit_ts_visit(void *ctx, const GV_PostingEntry *e)
{
    if (e->commit_ts != 0) (*(size_t *)ctx)++;
    return 0;
}
static int test_posting_commit_ts(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_cts", "") != 0) return 0;
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float v[4] = {1.f, 2.f, 3.f, 4.f};
    GV_PostingWriteEntry e = { .vector_id = 3, .version = 1, .flags = 0, .data = v };
    ASSERT(posting_catalog_append_segment(cat, 9, &e, 1, 4) == 0, "append");

    size_t stamped = 0;
    ASSERT(posting_catalog_visit_head(cat, 9, posting_commit_ts_visit, &stamped) == 0, "visit");
    ASSERT(stamped == 1, "entry carries a non-zero commit_ts");
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_segment_split(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_split", "") != 0) return 0;
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    const size_t dim = 64;
    const size_t n = 20000;
    GV_PostingWriteEntry *batch = (GV_PostingWriteEntry *)gv_calloc(n, sizeof(GV_PostingWriteEntry));
    float *data = (float *)gv_calloc(n * dim, sizeof(float));
    ASSERT(batch && data, "alloc");
    for (size_t i = 0; i < n; ++i) {
        batch[i].vector_id = (uint64_t)(i + 1);
        batch[i].version = 1;
        batch[i].data = data + i * dim;
        data[i * dim] = (float)i;
    }
    ASSERT(posting_catalog_append_segment(cat, 3, batch, n, dim) == 0, "bulk append");
    ASSERT(posting_catalog_segment_count_for_head(cat, 3) > 1, "large append split into >1 segment");

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    ASSERT(posting_catalog_materialize_head(cat, 3, &view) == 0, "materialize");
    ASSERT(view.count == n, "all entries readable across split segments");
    posting_head_view_free(&view);

    gv_free(batch);
    gv_free(data);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_incremental_rollup(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_roll", "") != 0) return 0;
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float v[4] = {1.f, 0.f, 0.f, 0.f};
    for (uint64_t id = 1; id <= 3; ++id) {
        GV_PostingWriteEntry e = { .vector_id = id, .version = 1, .flags = 0, .data = v };
        ASSERT(posting_catalog_append_segment(cat, 4, &e, 1, 4) == 0, "append");
    }
    ASSERT(posting_catalog_segment_count_for_head(cat, 4) == 3, "three delta segments");

    ASSERT(posting_catalog_compact_head(cat, 4, 4, 0) == 0, "compact");
    ASSERT(posting_catalog_segment_count_for_head(cat, 4) == 1, "rolled up to one segment");

    ASSERT(posting_catalog_compact_head(cat, 4, 4, 0) == 0, "re-compact no-op");
    ASSERT(posting_catalog_segment_count_for_head(cat, 4) == 1, "still one segment");

    GV_PostingWriteEntry e2 = { .vector_id = 9, .version = 1, .flags = 0, .data = v };
    ASSERT(posting_catalog_append_segment(cat, 4, &e2, 1, 4) == 0, "append delta");
    ASSERT(posting_catalog_maybe_rollup_head(cat, 4, 4, 0, 5) == 0, "below trigger");
    ASSERT(posting_catalog_segment_count_for_head(cat, 4) == 2, "not rolled up below trigger");
    ASSERT(posting_catalog_maybe_rollup_head(cat, 4, 4, 0, 2) == 0, "at trigger");
    ASSERT(posting_catalog_segment_count_for_head(cat, 4) == 1, "rolled up at trigger");

    posting_catalog_close(cat);
    return 0;
}

static int test_posting_live_ids_bitmap(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_bm", "") != 0) return 0;
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");

    float v[4] = {1.f, 2.f, 3.f, 4.f};
    for (uint64_t id = 1; id <= 3; ++id) {
        GV_PostingWriteEntry e = { .vector_id = id, .version = 1, .flags = 0, .data = v };
        ASSERT(posting_catalog_append_segment(cat, 1, &e, 1, 4) == 0, "append h1");
    }
    GV_PostingWriteEntry del = { .vector_id = 2, .version = 2, .flags = GV_POSTING_FLAG_DELETED, .data = v };
    ASSERT(posting_catalog_append_segment(cat, 1, &del, 1, 4) == 0, "tombstone 2");
    for (uint64_t id = 2; id <= 4; ++id) {
        GV_PostingWriteEntry e = { .vector_id = id, .version = 1, .flags = 0, .data = v };
        ASSERT(posting_catalog_append_segment(cat, 2, &e, 1, 4) == 0, "append h2");
    }

    GV_IdBitmap *b1 = NULL, *b2 = NULL;
    ASSERT(posting_catalog_head_live_ids(cat, 1, &b1) == 0 && b1, "live ids h1");
    ASSERT(posting_catalog_head_live_ids(cat, 2, &b2) == 0 && b2, "live ids h2");

    ASSERT(gv_id_bitmap_cardinality(b1) == 2, "h1 live = {1,3}");
    ASSERT(gv_id_bitmap_contains(b1, 1) && !gv_id_bitmap_contains(b1, 2) &&
           gv_id_bitmap_contains(b1, 3), "h1 membership (2 tombstoned)");
    ASSERT(gv_id_bitmap_cardinality(b2) == 3, "h2 live = {2,3,4}");

    GV_IdBitmap *inter = gv_id_bitmap_and(b1, b2);
    ASSERT(inter, "intersect");
    ASSERT(gv_id_bitmap_cardinality(inter) == 1 && gv_id_bitmap_contains(inter, 3),
           "intersection = {3}");

    gv_id_bitmap_free(b1);
    gv_id_bitmap_free(b2);
    gv_id_bitmap_free(inter);
    posting_catalog_close(cat);
    return 0;
}

static int test_posting_catalog_log(void)
{
    char dir[512];
    if (gv_test_make_temp_path(dir, sizeof(dir), "gv_posting_catlog", "") != 0) return 0;
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open catalog");
    float vec[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (uint64_t i = 0; i < 50; i++) {
        GV_PostingWriteEntry e = { .vector_id = i, .version = 1, .flags = 0, .data = vec };
        ASSERT(posting_catalog_append_segment(cat, i % 7, &e, 1, 4) == 0, "append");
    }
    posting_catalog_close(cat);

    char log_path[700];
    snprintf(log_path, sizeof(log_path), "%s/%s.log", dir, GV_POSTING_CATALOG_FILENAME);
    FILE *lf = fopen(log_path, "ab");
    ASSERT(lf != NULL, "catalog log exists after appends");
    fwrite("torn-tail", 1, 9, lf);
    fclose(lf);

    cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "reopen with a torn log tail");
    ASSERT(posting_catalog_segment_count(cat) == 50, "all appended segments recovered from snapshot + log");
    GV_PostingWriteEntry e = { .vector_id = 99, .version = 1, .flags = 0, .data = vec };
    ASSERT(posting_catalog_append_segment(cat, 3, &e, 1, 4) == 0, "append after recovery");
    posting_catalog_close(cat);
    cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL && posting_catalog_segment_count(cat) == 51, "append after torn tail persisted");
    posting_catalog_close(cat);

    for (size_t left = 0; left < 10; left += 5) {
        lf = fopen(log_path, "wb");
        ASSERT(lf != NULL && fwrite("first", 1, left, lf) == left && fclose(lf) == 0, "log cut inside its first record");
        size_t had = 0;
        for (int pass = 0; pass < 3; pass++) {
            cat = posting_catalog_open(dir, 4096);
            ASSERT(cat != NULL, "a log without a whole record opens");
            ASSERT(pass == 0 || posting_catalog_segment_count(cat) == had, "same segments on every open");
            if (pass == 1) ASSERT(posting_catalog_append_segment(cat, 3, &e, 1, 4) == 0, "append to an emptied log");
            had = posting_catalog_segment_count(cat);
            posting_catalog_close(cat);
        }
    }
    return 0;
}

/** @brief A segment whose catalog record could not be written is not visible, and neither are its live counts. */
static int test_posting_failed_persist(void)
{
    char dir[512], log[700], snap_tmp[700];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_posting_nopersist") == 0, "mkdtemp");
    snprintf(log, sizeof(log), "%s/%s.log", dir, GV_POSTING_CATALOG_FILENAME);
    snprintf(snap_tmp, sizeof(snap_tmp), "%s/%s.tmp", dir, GV_POSTING_CATALOG_FILENAME);
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");
    float vec[4] = {1.f, 2.f, 3.f, 4.f}, other[4] = {5.f, 6.f, 7.f, 8.f};
    GV_PostingWriteEntry e = { .vector_id = 1, .version = 1, .data = vec };
    ASSERT(posting_catalog_append_segment(cat, 5, &e, 1, 4) == 0, "first head");
    ASSERT(posting_catalog_append_segment(cat, 3, &e, 1, 4) == 0, "second head");

    GV_PostingWriteEntry e2 = { .vector_id = 1, .version = 2, .data = other };
    remove(log);
    ASSERT(gv_test_mkdir(log) == 0 && gv_test_mkdir(snap_tmp) == 0, "block the log and the snapshot");
    for (int i = 0; i < 2; ++i) {
        ASSERT(posting_catalog_append_segment(cat, 3, &e2, 1, 4) != 0, "append fails");
        ASSERT(posting_catalog_segment_count(cat) == 2, "failed segment is not registered");
        ASSERT(posting_catalog_segment_count_for_head(cat, 5) == 1, "other head intact");
        ASSERT(posting_catalog_segment_live_count(cat, 3, 0) == 1, "live count of the old segment restored");
    }
    ASSERT(gv_test_mkdir(snap_tmp) == 0, "block the snapshot again");
    ASSERT(posting_catalog_flush(cat) != 0, "a flush does not pass over what the files may still hold");
    gv_test_rmrf(log);
    gv_test_rmrf(snap_tmp);
    e2.data = vec;
    e2.vector_id = 2;
    ASSERT(posting_catalog_append_segment(cat, 3, &e2, 1, 4) == 0, "append once writable again");
    for (int pass = 0; pass < 2; ++pass) {
        GV_PostingHeadView view;
        ASSERT(posting_catalog_materialize_head(cat, 3, &view) == 0, "read the head");
        ASSERT(view.count == 2 && view.entries[0].version == 1 && view.entries[1].vector_id == 2, "only what succeeded");
        ASSERT(memcmp(view.entries[1].data, vec, sizeof(vec)) == 0, "with its own data");
        posting_head_view_free(&view);
        posting_catalog_close(cat);
        cat = posting_catalog_open(dir, 4096);
        ASSERT(cat != NULL, "reopen");
    }
    posting_catalog_close(cat);
    gv_test_rmrf(dir);
    return 0;
}

/** @brief A segment written under the name of one that waits to be deleted stays. */
static int test_posting_name_reused(void)
{
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_posting_reuse") == 0, "mkdtemp");
    GV_PostingCatalog *cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "open");
    float vec[4] = {1.f, 2.f, 3.f, 4.f};
    GV_RbqCodec *codec = gv_rbq_codec_create(4, 7);
    ASSERT(codec != NULL, "codec");
    GV_PostingWriteEntry e = { .vector_id = 1, .version = 1, .data = vec };
    ASSERT(posting_catalog_append_segment(cat, 4, &e, 1, 4) == 0, "keep the log going");
    ASSERT(posting_catalog_append_segment(cat, 5, &e, 1, 4) == 0, "append");
    ASSERT(posting_catalog_set_deferred(cat, 1) == 0, "defer");
    GV_PostingHeadWrite w = { .head_id = 5, .centroid = vec, .rot_centroid = vec, .replace = 1 };
    ASSERT(posting_catalog_commit(cat, &w, 1, 4, codec, 0) == 0, "empty the head");
    ASSERT(posting_catalog_segment_count_for_head(cat, 5) == 0, "no segments");
    e.version = 2;
    ASSERT(posting_catalog_append_segment(cat, 5, &e, 1, 4) == 0, "append again");
    ASSERT(posting_catalog_flush(cat) == 0, "flush");
    posting_catalog_close(cat);
    cat = posting_catalog_open(dir, 4096);
    ASSERT(cat != NULL, "reopen");
    GV_PostingHeadView view;
    ASSERT(posting_catalog_materialize_head(cat, 5, &view) == 0 && view.count == 1, "the new segment is there");
    posting_head_view_free(&view);
    posting_catalog_close(cat);
    gv_rbq_codec_destroy(codec);
    gv_test_rmrf(dir);
    return 0;
}

int main(void)
{
    struct { const char *name; int (*fn)(void); } tests[] = {
        { "segment encode/parse", test_posting_segment_encode_parse },
        { "catalog append/load", test_posting_catalog_append_and_load },
        { "catalog append log", test_posting_catalog_log },
        { "failed persist", test_posting_failed_persist },
        { "name reused", test_posting_name_reused },
        { "version skip", test_posting_version_skip },
        { "deleted tombstone", test_posting_deleted_tombstone },
        { "corrupt segment", test_posting_corrupt_segment },
        { "bulk 10k append", test_posting_bulk_append },
        { "multi segment merge", test_posting_multi_segment_merge },
        { "sq8 payload", test_posting_sq8_payload },
        { "corrupt catalog", test_posting_corrupt_catalog },
        { "live count reconcile", test_posting_live_count_reconcile },
        { "auto live count on read", test_posting_auto_live_count_on_read },
        { "segment cache", test_posting_segment_cache },
        { "v1 segment compat", test_posting_v1_segment_compat },
        { "pq payload", test_posting_pq_payload },
        { "pq materialize", test_posting_pq_materialize },
        { "version wide (>255)", test_posting_version_wide },
        { "commit_ts stamped", test_posting_commit_ts },
        { "segment split", test_posting_segment_split },
        { "incremental rollup", test_posting_incremental_rollup },
        { "live-id bitmap", test_posting_live_ids_bitmap },
    };

    int rc = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        fprintf(stderr, "Running %s...\n", tests[i].name);
        if (tests[i].fn() != 0) rc = 1;
    }
    return rc;
}
