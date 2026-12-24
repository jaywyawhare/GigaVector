#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/memory.h"
#include "core/utils.h"
#include "index/rabitq_code.h"
#include "storage/disk_page_cache.h"
#include "storage/posting_list.h"
#include "../test_tmp.h"

#define DIM 40
#define ROWS 200

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
        return -1; \
    } \
} while (0)

static GV_RbqCodec *g_codec;
static float g_rows[ROWS * DIM];
static float g_centroid[DIM], g_rot[128];
static char g_dir[512];

static void setup_rows(void)
{
    uint32_t rng = 77;
    for (size_t i = 0; i < ROWS * DIM; ++i) g_rows[i] = (float)(gv_xorshift32(&rng) % 2000) / 1000.0f - 1.0f;
    for (size_t d = 0; d < DIM; ++d) g_centroid[d] = 0.01f * (float)d;
    gv_rbq_rotate(g_codec, g_centroid, g_rot);
}

static GV_PostingCatalog *fresh(const char *stem)
{
    if (gv_test_mkdtemp(g_dir, sizeof(g_dir), stem) != 0) return NULL;
    return posting_catalog_open(g_dir, 4096);
}

/** @brief Commit rows [lo, lo + n) at @p version, or delete markers for them, to @p head. */
static int put(GV_PostingCatalog *cat, uint64_t head, size_t lo, size_t n, uint32_t version, int deleted, int replace, int sq8)
{
    GV_PostingWriteEntry *e = (GV_PostingWriteEntry *)gv_calloc(n ? n : 1, sizeof(*e));
    for (size_t i = 0; i < n; ++i) {
        e[i].vector_id = lo + i;
        e[i].version = version;
        e[i].flags = deleted ? GV_POSTING_FLAG_DELETED : 0;
        e[i].data = deleted ? NULL : g_rows + ((lo + i) % ROWS) * DIM;
    }
    GV_PostingHeadWrite w = { .head_id = head, .entries = e, .entry_count = n, .centroid = g_centroid,
                              .rot_centroid = g_rot, .replace = replace };
    int rc = posting_catalog_commit(cat, &w, 1, DIM, g_codec, sq8);
    gv_free(e);
    return rc;
}

static size_t live_in(GV_PostingCatalog *cat, uint64_t head)
{
    GV_PostingHeadView v;
    memset(&v, 0, sizeof(v));
    if (posting_catalog_materialize_head(cat, head, &v) != 0) return (size_t)-1;
    size_t n = v.count;
    posting_head_view_free(&v);
    return n;
}

/** @brief 1 when every vector of every block of @p head reads back as written. */
static int vectors_match(GV_PostingCatalog *cat, uint64_t head, float tolerance)
{
    GV_PostingBlock *b = NULL;
    size_t nb = 0;
    if (posting_catalog_load_blocks(cat, &head, 1, DIM, g_codec, &b, &nb) != 0) return 0;
    int ok = nb > 0;
    for (size_t i = 0; i < nb; ++i) {
        for (size_t j = 0; j < b[i].vector_count; ++j) {
            float out[DIM];
            GV_PostingVectorLoc at = posting_block_vector(&b[i], j, DIM);
            ok = ok && posting_catalog_read_vectors(cat, &at, 1, DIM, 0, out) == 0;
            for (size_t d = 0; ok && d < DIM; ++d) ok = fabsf(out[d] - g_rows[(b[i].ids[j] % ROWS) * DIM + d]) <= tolerance;
        }
    }
    posting_blocks_free(b, nb);
    return ok;
}

static int file_name(char *buf, size_t cap, const char *name)
{
    return snprintf(buf, cap, "%s/%s", g_dir, name) < (int)cap ? 0 : -1;
}

static int first_extent(char *buf, size_t cap)
{
    for (unsigned i = 0; i < 64; ++i) {
        char name[64];
        snprintf(name, sizeof(name), "segments/ext_%016x.gvx", i);
        if (file_name(buf, cap, name) == 0 && gv_test_file_size(buf) > 0) return 0;
    }
    return -1;
}

static int test_commit_reload(void)
{
    GV_PostingCatalog *cat = fresh("gv_coded_reload");
    ASSERT(cat != NULL, "open");
    for (int round = 0; round < 2; ++round) {
        if (round == 0) {
            ASSERT(put(cat, 3, 0, 100, 1, 0, 0, 0) == 0, "first segment");
            ASSERT(put(cat, 3, 100, 5, 1, 0, 0, 0) == 0, "short tail segment");
            ASSERT(put(cat, 9, 50, 40, 1, 0, 0, 1) == 0, "sq8 segment");
            ASSERT(put(cat, 3, 10, 7, 2, 1, 0, 0) == 0, "delete markers");
        }
        ASSERT(live_in(cat, 3) == 98, "deletes applied");
        ASSERT(live_in(cat, 9) == 40, "sq8 head");
        ASSERT(vectors_match(cat, 3, 0.0f), "floats round trip");
        ASSERT(vectors_match(cat, 9, 0.005f), "sq8 round trip");
        GV_PostingHeadSize s;
        posting_catalog_head_size(cat, 3, &s);
        ASSERT(s.segment_count == 3 && s.record_count == 112 && !s.has_legacy, "head size");
        posting_catalog_close(cat);
        cat = posting_catalog_open(g_dir, 4096);
        ASSERT(cat != NULL, "reopen");
    }
    ASSERT(put(cat, 3, 0, 20, 5, 0, 1, 0) == 0, "replace");
    ASSERT(live_in(cat, 3) == 20, "replaced content");
    ASSERT(put(cat, 9, 0, 0, 0, 0, 1, 0) == 0, "replace with nothing");
    posting_catalog_close(cat);
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat != NULL && live_in(cat, 3) == 20 && live_in(cat, 9) == 0, "replace persisted");
    ASSERT(posting_catalog_segment_count(cat) == 1, "old segments gone");
    posting_catalog_close(cat);
    return 0;
}

static int test_large_head_and_estimates(void)
{
    GV_PostingCatalog *cat = fresh("gv_coded_large");
    ASSERT(cat != NULL, "open");
    ASSERT(put(cat, 1, 0, GV_POSTING_BLOCK_MAX + 10, 1, 0, 0, 0) == 0, "more than one block");
    uint64_t head = 1;
    GV_PostingBlock *b = NULL;
    size_t nb = 0;
    ASSERT(posting_catalog_load_blocks(cat, &head, 1, DIM, g_codec, &b, &nb) == 0, "load");
    ASSERT(nb == 2 && b[0].count == GV_POSTING_BLOCK_MAX && b[1].count == 10, "split into blocks");
    float rot[128], c[DIM], *est = (float *)gv_alloc(2 * GV_POSTING_BLOCK_MAX * sizeof(float));
    GV_RbqQuery q;
    ASSERT(est && gv_rbq_query_init(&q, g_codec) == 0, "query");
    ASSERT(posting_catalog_block_centroid(cat, &b[0], DIM, c) == 0 && memcmp(c, g_centroid, sizeof(c)) == 0, "centroid");
    gv_rbq_rotate(g_codec, g_rows, rot);
    gv_rbq_query_center(&q, g_codec, rot, g_rot);
    gv_rbq_scan(&q, gv_rbq_bits(g_codec), b[0].codes, b[0].factors, b[0].vector_count, est, est + GV_POSTING_BLOCK_MAX);
    size_t broken = 0;
    for (size_t i = 0; i < b[0].vector_count; ++i) {
        float d = 0;
        for (size_t x = 0; x < DIM; ++x) {
            float t = g_rows[x] - g_rows[(b[0].ids[i] % ROWS) * DIM + x];
            d += t * t;
        }
        broken += est[GV_POSTING_BLOCK_MAX + i] > d * 1.0001f + 1e-4f;
    }
    ASSERT(broken < b[0].vector_count / 10, "stored codes bound the true distance");
    gv_rbq_query_free(&q);
    gv_free(est);
    posting_blocks_free(b, nb);
    posting_catalog_close(cat);
    return 0;
}

static int test_atomic_multi_head(void)
{
    GV_PostingCatalog *cat = fresh("gv_coded_multi");
    ASSERT(cat != NULL, "open");
    GV_PostingWriteEntry e = { .vector_id = 1, .version = 1, .data = g_rows };
    GV_PostingWriteEntry bad = { .vector_id = 2, .version = 1, .data = NULL };
    GV_PostingHeadWrite w[3] = {
        { .head_id = 8, .entries = &e, .entry_count = 1, .centroid = g_centroid, .rot_centroid = g_rot },
        { .head_id = 2, .entries = &e, .entry_count = 1, .centroid = g_centroid, .rot_centroid = g_rot },
        { .head_id = 5, .entries = &bad, .entry_count = 1, .centroid = g_centroid, .rot_centroid = g_rot },
    };
    ASSERT(posting_catalog_commit(cat, w, 3, DIM, g_codec, 0) != 0, "a vector without data is refused");
    ASSERT(posting_catalog_segment_count(cat) == 0, "and nothing of the commit is visible");
    w[2] = w[0];
    ASSERT(posting_catalog_commit(cat, w, 3, DIM, g_codec, 0) != 0, "a head named twice is refused");
    ASSERT(posting_catalog_commit(cat, w, 2, DIM, g_codec, 0) == 0, "two heads");
    ASSERT(live_in(cat, 2) == 1 && live_in(cat, 8) == 1, "both visible");

    char log[700];
    ASSERT(file_name(log, sizeof(log), GV_POSTING_CATALOG_FILENAME ".log") == 0, "log path");
    ASSERT(put(cat, 2, 10, 4, 1, 0, 0, 0) == 0, "another commit");
    posting_catalog_close(cat);
    size_t whole;
    uint8_t *bytes = gv_test_read_file(log, &whole);
    ASSERT(bytes && whole > 3, "log used");
    ASSERT(gv_test_write_file(log, bytes, whole - 3) == 0, "tear the last record");
    free(bytes);
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat != NULL, "torn tail tolerated");
    ASSERT(live_in(cat, 2) == 1 && live_in(cat, 8) == 1, "only the torn commit is lost");
    ASSERT(put(cat, 2, 10, 4, 1, 0, 0, 0) == 0, "write after recovery");
    posting_catalog_close(cat);
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat != NULL && live_in(cat, 2) == 5, "write after recovery persisted");
    posting_catalog_close(cat);
    return 0;
}

/** @brief A log that adds, replaces and deletes in many heads replays to the catalog that wrote it. */
static int test_long_log_replay(void)
{
    enum { HEADS = 7, COMMITS = 400 };
    GV_PostingCatalog *cat = fresh("gv_coded_replay");
    ASSERT(cat != NULL, "open");
    uint32_t rng = 4242;
    for (int c = 1; c <= COMMITS; ++c) {
        uint32_t r = gv_xorshift32(&rng);
        size_t n = 1 + (r >> 8) % 5, lo = (r >> 12) % (ROWS - 8);
        int kind = (int)((r >> 24) % 10);
        ASSERT(put(cat, r % HEADS, lo, n, (uint32_t)c, kind < 2, kind == 9, 0) == 0, "commit");
        if (c % 80 != 0) continue;
        size_t live[HEADS], segments = posting_catalog_segment_count(cat);
        GV_PostingHeadSize size[HEADS], got;
        for (uint64_t h = 0; h < HEADS; ++h) {
            live[h] = live_in(cat, h);
            posting_catalog_head_size(cat, h, &size[h]);
        }
        posting_catalog_close(cat);
        char log[700];
        ASSERT(file_name(log, sizeof(log), GV_POSTING_CATALOG_FILENAME ".log") == 0 && gv_test_file_size(log) > 0, "log in use");
        cat = posting_catalog_open(g_dir, 4096);
        ASSERT(cat != NULL && posting_catalog_segment_count(cat) == segments, "same segments");
        for (uint64_t h = 0; h < HEADS; ++h) {
            posting_catalog_head_size(cat, h, &got);
            ASSERT(live_in(cat, h) == live[h] && got.segment_count == size[h].segment_count &&
                   got.record_count == size[h].record_count, "same head");
        }
    }
    posting_catalog_close(cat);
    return 0;
}

static int test_failed_log_append(void)
{
    GV_PostingCatalog *cat = fresh("gv_coded_logfail");
    ASSERT(cat != NULL, "open");
    ASSERT(put(cat, 1, 0, 3, 1, 0, 0, 0) == 0, "first");
    char log[700], tmp[700];
    ASSERT(file_name(log, sizeof(log), GV_POSTING_CATALOG_FILENAME ".log") == 0, "path");
    ASSERT(file_name(tmp, sizeof(tmp), GV_POSTING_CATALOG_FILENAME ".tmp") == 0, "path");
    remove(log);
    ASSERT(gv_test_mkdir(log) == 0, "block the log");
    if (put(cat, 1, 3, 3, 1, 0, 0, 0) != 0) {
        ASSERT(live_in(cat, 1) == 3, "failed commit is not visible");
    }
    gv_test_rmrf(log);
    size_t before = live_in(cat, 1);
    ASSERT(put(cat, 1, 6, 3, 1, 0, 0, 0) == 0, "commit once writable again");
    ASSERT(live_in(cat, 1) == before + 3, "visible");
    posting_catalog_close(cat);
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat != NULL && live_in(cat, 1) == before + 3, "and durable");
    posting_catalog_close(cat);
    return 0;
}

/** @brief Writes made after a snapshot whose directory sync failed survive a reopen. */
static int test_failed_snapshot_sync(void)
{
#ifndef _WIN32
    if (geteuid() == 0) return 0;
    GV_PostingCatalog *cat = fresh("gv_coded_snapsync");
    ASSERT(cat, "open");
    ASSERT(put(cat, 1, 0, 10, 1, 0, 0, 0) == 0 && put(cat, 1, 10, 10, 1, 0, 0, 0) == 0, "writes");
    ASSERT(chmod(g_dir, 0300) == 0, "make the directory unreadable");
    int rc = posting_catalog_save(cat);
    ASSERT(chmod(g_dir, 0700) == 0, "restore the directory");
    ASSERT(rc != 0, "snapshot reports the failed sync");
    ASSERT(put(cat, 1, 20, 10, 1, 0, 0, 0) == 0, "write after the failure");
    posting_catalog_close(cat);
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat, "reopen");
    ASSERT(live_in(cat, 1) == 30, "every acknowledged write is there");
    posting_catalog_close(cat);
    gv_test_rmrf(g_dir);
#endif
    return 0;
}

static int test_corruption_refused(void)
{
    const long at[] = { 100, 140, -70 };
    for (size_t i = 0; i < sizeof(at) / sizeof(at[0]); ++i) {
        GV_PostingCatalog *cat = fresh("gv_coded_corrupt");
        ASSERT(cat != NULL && put(cat, 1, 0, 30, 1, 0, 0, 0) == 0, "write");
        posting_catalog_close(cat);
        char ext[700];
        ASSERT(first_extent(ext, sizeof(ext)) == 0, "extent");
        ASSERT(gv_test_flip_byte(ext, at[i], 0x5a) == 0, "flip");
        cat = posting_catalog_open(g_dir, 4096);
        ASSERT(cat != NULL, "open");
        ASSERT(!vectors_match(cat, 1, 0.0f), "corrupt bytes are never returned");
        ASSERT(live_in(cat, 1) == (size_t)-1, "visiting fails too");
        posting_catalog_close(cat);
    }
    char ext[700];
    ASSERT(first_extent(ext, sizeof(ext)) == 0, "extent");
    ASSERT(gv_test_write_file(ext, "", 1) == 0, "cut the extent");
    ASSERT(posting_catalog_open(g_dir, 4096) == NULL, "a segment past the end of its file is refused");
    remove(ext);
    ASSERT(posting_catalog_open(g_dir, 4096) == NULL, "a missing extent is refused");
    return 0;
}

static int test_reclaim(void)
{
    GV_PostingCatalog *cat = fresh("gv_coded_reclaim");
    ASSERT(cat != NULL, "open");
    for (uint64_t h = 0; h < 10; ++h) ASSERT(put(cat, h, h * 20, 20, 1, 0, 0, 0) == 0, "fill");
    char ext[700];
    ASSERT(first_extent(ext, sizeof(ext)) == 0, "extent");
    posting_catalog_close(cat);
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat != NULL, "reopen starts a new extent");
    for (uint64_t h = 0; h < 8; ++h) ASSERT(put(cat, h, h * 20, 20, 2, 0, 1, 0) == 0, "rewrite most heads");
    ASSERT(gv_test_file_size(ext) > 0, "old extent still holds two heads");
    size_t freed = 0;
    ASSERT(posting_catalog_reclaim(cat, 1u << 30, &freed) == 0 && freed > 0, "reclaim");
    ASSERT(gv_test_file_size(ext) < 0, "old extent deleted");
    for (int round = 0; round < 2; ++round) {
        for (uint64_t h = 0; h < 10; ++h) ASSERT(live_in(cat, h) == 20 && vectors_match(cat, h, 0.0f), "content kept");
        posting_catalog_close(cat);
        cat = posting_catalog_open(g_dir, 4096);
        ASSERT(cat != NULL, "reopen");
    }
    posting_catalog_close(cat);
    ASSERT(file_name(ext, sizeof(ext), "segments/ext_00000000000000ff.gvx") == 0, "path");
    ASSERT(gv_test_write_file(ext, "\1", 1) == 0, "leave an orphan extent");
    cat = posting_catalog_open(g_dir, 4096);
    ASSERT(cat != NULL && gv_test_file_size(ext) < 0, "orphan removed at open");
    posting_catalog_close(cat);
    return 0;
}

/** @brief Write a catalog snapshot of an old version holding one ref to @p rel. */
static int write_old_snapshot(uint32_t version, const char *rel, uint64_t bytes)
{
    uint8_t buf[256];
    size_t n = 0;
    uint64_t one = 1, zero = 0, head = 4;
    uint32_t live = 2;
    uint16_t plen = (uint16_t)strlen(rel);
#define PUT(v, l) do { memcpy(buf + n, v, l); n += (l); } while (0)
    PUT("GVPC", 4); PUT(&version, 4); PUT(&one, 8);
    if (version >= 2) PUT(&one, 8);
    if (version >= 3) PUT(&zero, 8);
    PUT(&head, 8); PUT(&zero, 8); PUT(&bytes, 8); PUT(&live, 4); PUT(&plen, 2); PUT(rel, plen);
    uint32_t crc = gv_crc32(buf, n);
    PUT(&crc, 4);
#undef PUT
    char path[700];
    if (file_name(path, sizeof(path), GV_POSTING_CATALOG_FILENAME) != 0) return -1;
    return gv_test_write_file(path, buf, n);
}

static int test_old_catalogs(void)
{
    for (uint32_t version = 1; version <= 3; ++version) {
        GV_PostingCatalog *cat = fresh("gv_coded_old");
        ASSERT(cat != NULL, "open");
        posting_catalog_close(cat);
        GV_PostingWriteEntry e[2] = { { .vector_id = 7, .version = 1, .data = g_rows + 7 * DIM },
                                      { .vector_id = 8, .version = 1, .data = g_rows + 8 * DIM } };
        uint8_t *seg = NULL;
        size_t len = 0;
        ASSERT(posting_segment_encode(4, 0, e, 2, DIM, 4096, &seg, &len) == 0, "legacy segment");
        char path[700];
        ASSERT(file_name(path, sizeof(path), "segments/old.seg") == 0, "path");
        ASSERT(gv_test_write_file(path, seg, len) == 0, "write segment");
        gv_free(seg);
        ASSERT(write_old_snapshot(version, "segments/old.seg", len) == 0, "write old snapshot");
        cat = posting_catalog_open(g_dir, 4096);
        ASSERT(cat != NULL && live_in(cat, 4) == 2, "old catalog loads");
        GV_PostingHeadSize s;
        posting_catalog_head_size(cat, 4, &s);
        ASSERT(s.has_legacy, "legacy segment recognised");
        ASSERT(put(cat, 4, 20, 3, 1, 0, 0, 0) == 0, "coded segment next to the old one");
        ASSERT(live_in(cat, 4) == 5, "both visible");
        posting_catalog_close(cat);
        cat = posting_catalog_open(g_dir, 4096);
        ASSERT(cat != NULL && live_in(cat, 4) == 5, "mixed head reloads");
        ASSERT(put(cat, 4, 20, 3, 2, 0, 1, 0) == 0, "rewrite");
        posting_catalog_head_size(cat, 4, &s);
        ASSERT(!s.has_legacy && gv_test_file_size(path) < 0, "old file removed once replaced");
        posting_catalog_close(cat);
    }
    return 0;
}

typedef struct {
    GV_PostingCatalog *cat;
    int ok;
} ReaderCtx;

static void *reader_main(void *arg)
{
    ReaderCtx *r = (ReaderCtx *)arg;
    r->ok = 1;
    for (int i = 0; i < 40; ++i) {
        for (uint64_t h = 0; h < 6; ++h) r->ok = r->ok && vectors_match(r->cat, h, 0.0f);
    }
    return NULL;
}

static int test_concurrent_readers(void)
{
    GV_PostingCatalog *cat = fresh("gv_coded_readers");
    ASSERT(cat != NULL, "open");
    GV_DiskPageCache *small = gv_disk_page_cache_create(16 * 1024);
    posting_catalog_attach_page_cache(cat, small);
    for (uint64_t h = 0; h < 6; ++h) ASSERT(put(cat, h, h * 10, 60, 1, 0, 0, 0) == 0, "fill");
    pthread_t th[4];
    ReaderCtx ctx[4];
    for (int i = 0; i < 4; ++i) {
        ctx[i].cat = cat;
        ASSERT(pthread_create(&th[i], NULL, reader_main, &ctx[i]) == 0, "thread");
    }
    int ok = 1;
    for (int i = 0; i < 4; ++i) {
        pthread_join(th[i], NULL);
        ok = ok && ctx[i].ok;
    }
    ASSERT(ok, "readers see the written vectors while the cache evicts");
    posting_catalog_close(cat);
    gv_disk_page_cache_destroy(small);
    return 0;
}

int main(void)
{
    struct { const char *name; int (*fn)(void); } tests[] = {
        { "commit/reload", test_commit_reload },
        { "large head", test_large_head_and_estimates },
        { "atomic multi head", test_atomic_multi_head },
        { "long log replay", test_long_log_replay },
        { "failed log append", test_failed_log_append },
        { "failed snapshot sync", test_failed_snapshot_sync },
        { "corruption refused", test_corruption_refused },
        { "reclaim", test_reclaim },
        { "old catalogs", test_old_catalogs },
        { "concurrent readers", test_concurrent_readers },
    };
    g_codec = gv_rbq_codec_create(DIM, 1234);
    if (!g_codec) return 1;
    setup_rows();
    int rc = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        fprintf(stderr, "Running %s...\n", tests[i].name);
        if (tests[i].fn() != 0) rc = 1;
    }
    gv_rbq_codec_destroy(g_codec);
    return rc;
}
