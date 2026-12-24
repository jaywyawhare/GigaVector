#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "gigavector.h"
#include "storage/wal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                                  \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);   \
            return -1;                                                     \
        }                                                                  \
    } while (0)

enum { DIM = 4 };

static char g_dir[512], g_path[600];

static int add(GV_WAL *w, int slot) {
    float v[DIM] = {(float)slot, 1, 2, 3};
    return wal_append_insert_at(w, (uint64_t)slot, v, DIM, NULL, NULL, 0);
}

/** @brief Slot number in the insert record at position @p pos, -1 when gone, -2 on error. */
static long slot_at(uint64_t pos) {
    uint8_t type = 0, *rec = NULL;
    size_t len = 0;
    int rc = wal_read_position(g_path, pos, &type, &rec, &len);
    long slot = rc > 0 ? -1 : -2;
    if (rc == 0 && len > 9) slot = (long)rec[1] | (long)rec[2] << 8;
    gv_free(rec);
    return slot;
}

static int rotate(GV_WAL *w) { return wal_rotate_prepare(w) == 0 && wal_rotate(w) == 0 ? 0 : -1; }

/** @brief Entries keep their positions over rotation, truncation, rollback and reopening. */
static int test_positions(void) {
    uint64_t first = 9, end = 9, gen = 0, prev = 0;
    GV_WAL *w = wal_open_gen(g_path, DIM, 5, 3);
    ASSERT(w != NULL && !wal_has_records(w), "open");
    for (int i = 0; i < 4; ++i) ASSERT(add(w, i) == 0, "append");
    uint64_t mark = wal_mark(w);
    ASSERT(add(w, 99) == 0 && wal_rollback(w, mark) == 0, "roll back");
    ASSERT(wal_rotate_prepare(w) == 0 && add(w, 4) == 0 && wal_rotate(w) == 0, "a write between the two halves is sealed too");
    ASSERT(wal_generation(w) == 4 && wal_segment_exists(g_path, 3) && !wal_segment_exists(g_path, 4), "sealed under its generation");
    ASSERT(wal_rotate(w) != 0, "no rotation while the last one is not settled");
    for (int i = 5; i < 8; ++i) ASSERT(add(w, i) == 0, "append to the new log");
    wal_positions(g_path, &first, &end);
    ASSERT(first == 0 && end == 8, "positions run on");
    for (int i = 0; i < 8; ++i) ASSERT(slot_at((uint64_t)i) == i, "every entry is where it was");
    ASSERT(slot_at(8) == -2, "no entry yet");
    ASSERT(rotate(w) == 0 && add(w, 8) == 0, "rotate again");
    ASSERT(slot_at(5) == 5 && slot_at(8) == 8, "live and last sealed log");
    ASSERT(slot_at(4) == -1, "older entries are gone, not misread");
    wal_positions(g_path, &first, &end);
    ASSERT(first == 5 && end == 9, "the sealed log before the live one counts");
    wal_close(w);

    w = wal_open_gen(g_path, DIM, 5, 0);
    ASSERT(w != NULL && wal_generation(w) == 5 && add(w, 9) == 0, "reopen");
    ASSERT(slot_at(9) == 9 && slot_at(8) == 8 && slot_at(6) == 6, "after reopening");
    ASSERT(wal_truncate_gen(w, 6) == 0, "truncate");
    wal_positions(g_path, &first, &end);
    ASSERT(first == 10 && end == 10, "truncation counts what it dropped");
    wal_close(w);
    wal_positions(g_path, &first, &end);
    ASSERT(first == 10 && end == 10, "also from the file alone");

    char seg[700];
    ASSERT(wal_segment_path(g_path, 4, seg, sizeof(seg)) == 0 && wal_segment_info(seg, &gen, &prev, NULL, &first) == 0, "header");
    ASSERT(gen == 4 && prev > 0 && first == 5, "header names what it continues");
    ASSERT(wal_segment_exists(g_path, 3) && wal_segment_exists(g_path, 4), "both sealed logs");
    wal_drop_segments(g_path, 4);
    ASSERT(!wal_segment_exists(g_path, 3) && wal_segment_exists(g_path, 4), "older ones dropped");
    wal_drop_segments(g_path, 5);
    ASSERT(!wal_segment_exists(g_path, 4), "all dropped");
    return 0;
}

typedef struct {
    uint64_t rows;
    int calls, bad;
} Seen;

static uint8_t g_drop[1000];

static int on_compact(void *ctx, uint64_t rows, const uint8_t *runs, size_t len) {
    Seen *s = (Seen *)ctx;
    uint8_t got[1000];
    s->calls++;
    s->rows = rows;
    if (rows > sizeof(got) || wal_compact_runs(runs, len, (size_t)rows, got) != 0 || memcmp(got, g_drop, (size_t)rows) != 0) s->bad = 1;
    if (rows > 1 && (wal_compact_runs(runs, len, (size_t)rows - 1, got) == 0 || (runs[len - 1] != 0 && wal_compact_runs(runs, len - 1, (size_t)rows, got) == 0)))
        s->bad = 1;
    return 0;
}

/** @brief COMPACT records come back as written, and damaged run lists are refused. */
static int test_compact_record(void) {
    static const size_t sizes[] = {1, 2, 127, 128, 129, 1000};
    GV_WALReplayOps ops = {.on_compact = on_compact};
    for (int shape = 0; shape < 4; ++shape) {
        for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); ++k) {
            for (size_t i = 0; i < sizes[k]; ++i)
                g_drop[i] = shape == 0 ? 1 : shape == 1 ? i % 2 : shape == 2 ? (i * 7919 >> 5) % 3 == 0 : i + 1 == sizes[k];
            int owed = 0;
            Seen seen = {0};
            remove(g_path);
            GV_WAL *w = wal_open_gen(g_path, DIM, 5, 0);
            ASSERT(w != NULL && wal_append_compact(w, g_drop, sizes[k], &owed) == 0, "append");
            ASSERT(!owed || wal_fsync_deferred(w) == 0, "sync");
            wal_close(w);
            ASSERT(wal_replay_ops(g_path, DIM, &ops, &seen, 5) == 0, "replay");
            ASSERT(seen.calls == 1 && seen.rows == sizes[k] && !seen.bad, "same rows");
        }
    }
    return 0;
}

int main(void) {
    int rc = gv_test_mkdtemp(g_dir, sizeof(g_dir), "gv_wal_rotate");
    snprintf(g_path, sizeof(g_path), "%s/log.wal", g_dir);
    if (rc == 0) rc = test_positions();
    if (rc == 0) rc = test_compact_record();
    if (rc == 0) gv_test_rmrf(g_dir);
    printf("%s\n", rc == 0 ? "ok" : "FAIL");
    return rc ? 1 : 0;
}
