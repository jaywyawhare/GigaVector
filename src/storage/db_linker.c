#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#include "core/atomic_file.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "index/hnsw.h"
#include "index/hnsw_bulk_link.h"
#include "index/hnsw_links.h"
#include "storage/database.h"
#include "storage/db_internal.h"

#define GV_LINKS_MIN 4096u
#define GV_LINKS_PERIOD_US 5000000u
#define GV_LINKS_CHUNK 512u

/** What the last links file covered. */
typedef struct {
    size_t linked;
    uint64_t gen;
    uint64_t at_us;
} DbLinksMark;

/** @brief Path of the links side file in @p out; 0 when @p db keeps one. Read lock held. */
static int db_links_path(const GV_Database *db, char *out, size_t size) {
    if (db->index_type != GV_INDEX_TYPE_HNSW || db->hnsw_index == NULL || db->filepath == NULL ||
        db->wal_path == NULL) return -1;
    int n = snprintf(out, size, "%s.links", db->wal_path);
    return n > 0 && (size_t)n < size ? 0 : -1;
}

/** @brief Linked node count and snapshot generation of @p db; -1 when it keeps no links file. */
static int db_links_progress(GV_Database *db, size_t *linked, uint64_t *gen) {
    char path[1100];
    pthread_rwlock_rdlock(&db->rwlock);
    int rc = db_links_path(db, path, sizeof(path));
    if (rc == 0) {
        *linked = gv_hnsw_count(db->hnsw_index) - gv_hnsw_unlinked_count(db->hnsw_index);
        *gen = __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE);
    }
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

/** @brief Write the links file, taking the read lock for a few hundred nodes at a time; 0 when published. */
static int db_links_write(GV_Database *db) {
    char path[1100];
    GV_AtomicFile af;
    GV_HNSWLinksWriter w;
    pthread_rwlock_rdlock(&db->rwlock);
    const void *index = db->hnsw_index;
    uint64_t gen = __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE);
    uint64_t epoch = db_compaction_epoch(db);
    int rc = db_links_path(db, path, sizeof(path)) == 0 && gv_atomic_open(&af, path) != NULL ? 0 : -1;
    if (rc == 0 && gv_hnsw_links_begin(&w, index, gen, af.fp) != 0) {
        gv_atomic_abort(&af);
        rc = -1;
    }
    pthread_rwlock_unlock(&db->rwlock);
    if (rc != 0) return -1;
    int more = 1;
    while (more > 0) {
        pthread_rwlock_rdlock(&db->rwlock);
        more = db->hnsw_index == index && db_compaction_epoch(db) == epoch &&
               __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE) == gen
                   ? gv_hnsw_links_copy(&w, index, GV_LINKS_CHUNK) : -1;
        pthread_rwlock_unlock(&db->rwlock);
        if (more >= 0 && gv_hnsw_links_flush(&w) != 0) more = -1;
    }
    int ok = gv_hnsw_links_end(&w, more == 0) == 0;
    return gv_atomic_commit(&af, ok);
}

/** @brief Refresh the links file once enough nodes were linked since @p mark, or when @p closing. */
static int db_links_save(GV_Database *db, DbLinksMark *mark, int closing) {
    uint64_t now = db_get_time_us();
    if (!closing && now - mark->at_us < GV_LINKS_PERIOD_US) return 0;
    size_t linked = 0;
    uint64_t gen = 0;
    if (db_links_progress(db, &linked, &gen) != 0) return 0;
    if (gen != mark->gen || linked < mark->linked) {
        mark->gen = gen;
        mark->linked = linked;
    }
    size_t fresh = linked - mark->linked;
    if (!closing) mark->at_us = now;
    if (fresh < GV_LINKS_MIN || (!closing && fresh < linked / 8)) return 0;
    int rc = db_links_write(db);
    if (rc != 0) GV_LOG_WARN("db: could not refresh the HNSW links file - a reopen will link again");
    mark->linked = linked;
    mark->at_us = db_get_time_us();
    return rc;
}

void db_links_checkpoint(GV_Database *db) {
    DbLinksMark mark = { 0 };
    size_t linked = 0;
    if (db == NULL || db_links_progress(db, &linked, &mark.gen) != 0) return;
    (void)db_links_save(db, &mark, 1);
}

void db_links_adopt(GV_Database *db, size_t snapshot_rows, const size_t *changed, size_t n_changed) {
    char path[1100];
    if (gv_hnsw_unlinked_count(db->hnsw_index) < GV_LINKS_MIN / 4 || db_links_path(db, path, sizeof(path)) != 0) return;
    FILE *in = fopen(path, "rb");
    if (in == NULL) return;
    long n = gv_hnsw_links_adopt(db->hnsw_index, in, db->checkpoint_gen, snapshot_rows, changed, n_changed);
    fclose(in);
    if (n < 0) {
        GV_LOG_WARN("db_open: '%s' is stale or damaged - linking the HNSW rows again", path);
        (void)remove(path);
    }
}

/** One round of HNSW linking shared by several threads, each holding the read lock for one node at a time. */
typedef struct {
    GV_Database *db;
    const size_t *slots; /**< Rows to link; NULL links the oldest pending nodes. */
    size_t n;            /**< Nodes to attempt; 0 without slots means until none is pending. */
    size_t next;
    size_t lanes;
    int rescue;          /**< Check in-edges of nodes [next, n) instead of linking. */
    int background;
    int fair;            /**< A snapshot waits for these nodes: do not let writers keep the lanes out. */
    int failed;
    DbLinksMark *mark;
} DbLinkRun;

#define GV_RESCUE_STEP 16
#define GV_LINK_CATCH_UP_ROUNDS 4
#define GV_LINK_CATCH_UP_LEFT 64
#define GV_LINK_STUCK_ROUNDS 5000

/** Who links new rows: the writer (0), the background thread, or for now the writer because a snapshot is catching up. */
enum { GV_LINK_ASYNC = 1, GV_LINK_WRITERS = 2 };

/** @brief Link one node of @p run, or check a few; returns 1 when there may be more, 0 when done. */
static int db_link_step(DbLinkRun *run) {
    GV_Database *db = run->db;
    if (run->background && __atomic_load_n(&db->link_stop, __ATOMIC_ACQUIRE)) return 0;
    if (run->slots == NULL && !run->rescue && __atomic_load_n(&db->link_bulk, __ATOMIC_ACQUIRE)) return 0;
    size_t i = 0, step = run->rescue ? GV_RESCUE_STEP : 1;
    if (run->n > 0 && (i = __atomic_fetch_add(&run->next, step, __ATOMIC_RELAXED)) >= run->n) return 0;
    int rc = 0;
    if (run->fair) db_maint_read_lock(db);
    else pthread_rwlock_rdlock(&db->rwlock);
    if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL && run->rescue) {
        gv_hnsw_rescue_range(db->hnsw_index, i, i + step < run->n ? i + step : run->n);
        rc = 1;
    } else if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL) {
        rc = run->slots == NULL ? gv_hnsw_link_next(db->hnsw_index)
                                : gv_hnsw_link_vector(db->hnsw_index, run->slots[i]) == 0 ? 1 : -1;
        gv_hnsw_tail_extend(db->hnsw_index);
    }
    pthread_rwlock_unlock(&db->rwlock);
    if (rc < 0) __atomic_store_n(&run->failed, 1, __ATOMIC_RELAXED);
    return rc > 0 || (rc < 0 && run->slots != NULL);
}

/** @brief Helper threads worth starting for @p work nodes when @p spare CPUs stay free. */
static size_t db_link_helpers(size_t work, size_t spare) {
    long c = gv_get_cpu_count();
    size_t most = c > (long)spare + 1 ? (size_t)c - spare - 1 : 0;
    return work / 16 < most ? work / 16 : most;
}

#define GV_LINK_YIELD_US 1000

/** @brief Pause background lane @p lane while it is past the busy share and queries, counted from @p seen, are served. */
static void db_link_yield(GV_Database *db, size_t lane, uint64_t *seen) {
    while (lane > db_link_helpers(SIZE_MAX, 2) / 2) {
        uint64_t q = __atomic_load_n(&db->total_queries, __ATOMIC_RELAXED);
        if (q == *seen || __atomic_load_n(&db->link_stop, __ATOMIC_ACQUIRE)) break;
        *seen = q;
        usleep(GV_LINK_YIELD_US);
    }
}

/** @brief Helper lane: links until the work runs out. */
static void *db_link_lane(void *arg) {
    DbLinkRun *run = (DbLinkRun *)arg;
    size_t lane = __atomic_add_fetch(&run->lanes, 1, __ATOMIC_RELAXED);
    uint64_t seen = __atomic_load_n(&run->db->total_queries, __ATOMIC_RELAXED);
    while (db_link_step(run)) {
        if (run->background) db_link_yield(run->db, lane, &seen);
    }
    return NULL;
}

/** @brief 1 when the HNSW index holds enough linked nodes for concurrent linking. */
static int db_link_seeded(GV_Database *db) {
    db_maint_read_lock(db);
    int ok = db->index_type == GV_INDEX_TYPE_HNSW && gv_hnsw_seeded(db->hnsw_index);
    pthread_rwlock_unlock(&db->rwlock);
    return ok;
}

/** @brief Run @p run's steps on the calling thread plus @p helpers more. */
static void db_link_lanes(DbLinkRun *run, size_t helpers) {
    pthread_t th[64];
    size_t spawned = 0;
    if (helpers > 64) helpers = 64;
    for (size_t t = 0; t < helpers; ++t) {
        if (pthread_create(&th[spawned], NULL, db_link_lane, run) != 0) break;
        spawned++;
    }
    while (db_link_step(run)) {
        if (run->mark != NULL) (void)db_links_save(run->db, run->mark, 0);
    }
    for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
}

/** @brief Oldest unlinked node and node count of @p db's HNSW index; zeros for other indexes. */
static void db_link_span(GV_Database *db, size_t *floor, size_t *count) {
    *floor = *count = 0;
    db_maint_read_lock(db);
    if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL) {
        *floor = gv_hnsw_link_floor(db->hnsw_index);
        *count = gv_hnsw_count(db->hnsw_index);
    }
    pthread_rwlock_unlock(&db->rwlock);
}

/** @brief Pending HNSW nodes of @p db. */
static size_t db_link_backlog(GV_Database *db) {
    db_maint_read_lock(db);
    size_t n = db->index_type == GV_INDEX_TYPE_HNSW ? gv_hnsw_unlinked_count(db->hnsw_index) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    return n;
}

#define GV_LINK_ROUND 4096u
#define GV_LINK_BULK_MIN 8192u
#define GV_LINK_BULK_NOW 65536u
#define GV_LINK_BULK_WAIT_US 100
#define GV_LINK_BULK_LOOK_US 20000

/** A bulk link job and the index state it belongs to. */
typedef struct {
    GV_Database *db;
    GV_HNSWBulk *job;
    void *index;
    uint64_t epoch;
    size_t lanes;
    int background;
    int fair;
} DbBulkRun;

/** @brief Take the next unit of the job, holding the read lock; fails once the index was replaced or the linker must stop. */
static int db_bulk_fetch(DbBulkRun *run, GV_HNSWBulkLane *lane) {
    GV_Database *db = run->db;
    if (run->fair) db_maint_read_lock(db);
    else pthread_rwlock_rdlock(&db->rwlock);
    int same = db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index == run->index && db_compaction_epoch(db) == run->epoch &&
               !(run->background && __atomic_load_n(&db->link_stop, __ATOMIC_ACQUIRE));
    int rc = same ? gv_hnsw_bulk_fetch(lane) : GV_BULK_FAILED;
    if (same) gv_hnsw_tail_extend(run->index);
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

/** @brief One thread's share of a bulk job. */
static void *db_bulk_lane(void *arg) {
    DbBulkRun *run = (DbBulkRun *)arg;
    size_t id = __atomic_fetch_add(&run->lanes, 1, __ATOMIC_RELAXED);
    uint64_t seen = __atomic_load_n(&run->db->total_queries, __ATOMIC_RELAXED);
    GV_HNSWBulkLane *lane = gv_hnsw_bulk_open(run->job);
    int rc;
    while (lane != NULL && (rc = db_bulk_fetch(run, lane)) > 0) {
        if (rc == GV_BULK_WAIT) usleep(GV_LINK_BULK_WAIT_US);
        else if (gv_hnsw_bulk_crunch(lane) && run->background) db_link_yield(run->db, id, &seen);
    }
    gv_hnsw_bulk_close(lane);
    return NULL;
}

/** @brief 1 when rows are arriving and few wait or most are linked: a bulk job now would slow the writer and soon be repeated. */
static int db_bulk_early(GV_Database *db) {
    size_t floor, before, now;
    db_link_span(db, &floor, &before);
    size_t left = db_link_backlog(db);
    if (left >= GV_LINK_BULK_NOW && left >= before / 2) return 0;
    usleep(GV_LINK_BULK_LOOK_US);
    db_link_span(db, &floor, &now);
    return now > before;
}

/** @brief Wait for the thread running a bulk job; 0 when none was. */
static int db_bulk_wait(GV_Database *db, int background) {
    int waited = 0;
    for (; __atomic_load_n(&db->link_bulk, __ATOMIC_ACQUIRE) &&
           !(background && __atomic_load_n(&db->link_stop, __ATOMIC_ACQUIRE)); waited = 1) usleep(GV_LINK_YIELD_US);
    return waited;
}

/** @brief Link a large backlog as one job on this thread plus @p helpers, or wait for the thread that is doing so. */
static void db_link_bulk(GV_Database *db, size_t helpers, int background, int fair) {
    if (db_bulk_wait(db, background) || db_link_backlog(db) < GV_LINK_BULK_MIN || (background && db_bulk_early(db))) return;
    if (__atomic_exchange_n(&db->link_bulk, 1, __ATOMIC_ACQ_REL)) {
        (void)db_bulk_wait(db, background);
        return;
    }
    DbBulkRun run = { .db = db, .background = background, .fair = fair };
    pthread_rwlock_rdlock(&db->rwlock);
    run.index = db->index_type == GV_INDEX_TYPE_HNSW ? db->hnsw_index : NULL;
    run.epoch = db_compaction_epoch(db);
    run.job = gv_hnsw_bulk_plan(run.index);
    pthread_rwlock_unlock(&db->rwlock);
    if (run.job != NULL) {
        pthread_t th[64];
        size_t spawned = 0;
        while (spawned < helpers && spawned < 64 && pthread_create(&th[spawned], NULL, db_bulk_lane, &run) == 0) spawned++;
        db_bulk_lane(&run);
        for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
        gv_hnsw_bulk_free(run.job);
    }
    __atomic_store_n(&db->link_bulk, 0, __ATOMIC_RELEASE);
}

/** @brief Link @p run's nodes on this thread plus up to @p helpers once the graph is seeded, then restore lost in-edges. */
static int db_link_run(DbLinkRun *run, size_t helpers) {
    int more = 1;
    size_t from, to;
    db_link_span(run->db, &from, &to);
    if (run->slots == NULL) {
        db_link_bulk(run->db, helpers, run->background, run->fair);
        if (run->mark != NULL) (void)db_links_save(run->db, run->mark, 0);
    }
    if (helpers > 0) {
        while (!db_link_seeded(run->db) && (more = db_link_step(run))) {
        }
    }
    if (more) db_link_lanes(run, helpers);
    size_t floor;
    db_link_span(run->db, &floor, &to);
    if (floor < to) to = floor > from ? floor : from;
    DbLinkRun check = { .db = run->db, .rescue = 1, .next = from, .n = to, .background = run->background,
                        .fair = run->fair };
    if (from < to) db_link_lanes(&check, (to - from) / 1024 < helpers ? (to - from) / 1024 : helpers);
    return run->failed ? -1 : 0;
}

/** @brief Give back the memory a large, now drained backlog needed. */
static void db_link_trim(GV_Database *db) {
    pthread_rwlock_rdlock(&db->rwlock);
    int idle = db->index_type == GV_INDEX_TYPE_HNSW && gv_hnsw_tail_idle(db->hnsw_index);
    pthread_rwlock_unlock(&db->rwlock);
    if (!idle) return;
    pthread_rwlock_wrlock(&db->rwlock);
    if (db->index_type == GV_INDEX_TYPE_HNSW && gv_hnsw_tail_idle(db->hnsw_index)) gv_hnsw_tail_release(db->hnsw_index);
    pthread_rwlock_unlock(&db->rwlock);
}

int db_hnsw_link_slots(GV_Database *db, const size_t *slots, size_t n) {
    if (db == NULL || (slots == NULL && n > 0)) return -1;
    if (n == 0) return 0;
    DbLinkRun run = { .db = db, .slots = slots, .n = n };
    return db_link_run(&run, db_link_helpers(n, 0));
}

/** @brief Background linker: links pending HNSW rows until none remain, leaving CPUs for foreground queries. */
static void *db_link_thread(void *arg) {
    GV_Database *db = (GV_Database *)arg;
    DbLinksMark mark = { .at_us = db_get_time_us() };
    (void)db_links_progress(db, &mark.linked, &mark.gen);
    pthread_mutex_lock(&db->link_mutex);
    while (!db->link_stop) {
        if (!db->link_kicked) {
            pthread_cond_wait(&db->link_cond, &db->link_mutex);
            continue;
        }
        db->link_kicked = 0;
        pthread_mutex_unlock(&db->link_mutex);
        size_t left;
        while (!__atomic_load_n(&db->link_stop, __ATOMIC_ACQUIRE) && (left = db_link_backlog(db)) > 0) {
            DbLinkRun run = { .db = db, .background = 1, .mark = &mark, .n = left < GV_LINK_ROUND ? left : GV_LINK_ROUND };
            if (db_link_run(&run, db_link_helpers(left, 2)) != 0) break;
        }
        db_link_trim(db);
        pthread_mutex_lock(&db->link_mutex);
    }
    pthread_mutex_unlock(&db->link_mutex);
    (void)db_links_save(db, &mark, 1);
    return NULL;
}

static _Thread_local int g_link_hold = 0;
static _Thread_local GV_Database *g_link_owed = NULL;

/** @brief Wake (starting on first use) the background linker; 0 when it took the work. */
static int db_link_kick(GV_Database *db) {
    pthread_mutex_lock(&db->link_mutex);
    if (!db->link_started && !db->link_stop) {
        if (pthread_create(&db->link_thread, NULL, db_link_thread, db) == 0) {
            db->link_started = 1;
        }
    }
    int started = db->link_started;
    db->link_kicked = 1;
    pthread_cond_signal(&db->link_cond);
    pthread_mutex_unlock(&db->link_mutex);
    return started ? 0 : -1;
}

void db_hnsw_link_later(GV_Database *db, const size_t *slots, size_t n) {
    if (db == NULL || n == 0) return;
    if (__atomic_load_n(&db->async_indexing, __ATOMIC_RELAXED) == GV_LINK_ASYNC) {
        if (g_link_hold > 0 && (g_link_owed == NULL || g_link_owed == db)) {
            g_link_owed = db;
            return;
        }
        if (db_link_kick(db) == 0) return;
    }
    if (db_hnsw_link_slots(db, slots, n) != 0)
        GV_LOG_ERROR("db_insert: HNSW link of %zu slot(s) failed - left pending for retry", n);
}

void db_link_hold(void) { g_link_hold++; }

void db_link_release(void) {
    if (--g_link_hold > 0 || g_link_owed == NULL) return;
    GV_Database *db = g_link_owed;
    g_link_owed = NULL;
    if (db_link_kick(db) != 0) (void)db_wait_indexed(db);
}

void db_link_resume(GV_Database *db) {
    if (db_link_backlog(db) == 0) return;
    if (__atomic_load_n(&db->async_indexing, __ATOMIC_RELAXED) && db_link_kick(db) == 0) return;
    if (db_wait_indexed(db) != 0) GV_LOG_WARN("db: some HNSW nodes stay pending for a later link");
}

void db_linker_stop(GV_Database *db) {
    if (db == NULL || !db->link_started) return;
    pthread_mutex_lock(&db->link_mutex);
    __atomic_store_n(&db->link_stop, 1, __ATOMIC_RELEASE);
    pthread_cond_signal(&db->link_cond);
    pthread_mutex_unlock(&db->link_mutex);
    pthread_join(db->link_thread, NULL);
    db->link_started = 0;
}

void db_set_async_indexing(GV_Database *db, int enabled) {
    if (db == NULL) return;
    __atomic_store_n(&db->async_indexing, enabled ? GV_LINK_ASYNC : 0, __ATOMIC_RELAXED);
    if (!enabled) (void)db_wait_indexed(db);
}

void db_link_catch_up(GV_Database *db) {
    int on = GV_LINK_ASYNC, paused = GV_LINK_WRITERS;
    int held = __atomic_compare_exchange_n(&db->async_indexing, &on, GV_LINK_WRITERS, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    for (int round = 0; round < GV_LINK_CATCH_UP_ROUNDS; ++round) {
        size_t left = db_link_backlog(db);
        if (left <= GV_LINK_CATCH_UP_LEFT) break;
        DbLinkRun run = { .db = db, .n = left, .fair = 1 };
        if (db_link_run(&run, db_link_helpers(left, 0)) != 0) break;
    }
    if (held) (void)__atomic_compare_exchange_n(&db->async_indexing, &paused, GV_LINK_ASYNC, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
}

void db_link_until(GV_Database *db, size_t nodes) {
    size_t floor, count, stuck = 0;
    for (;;) {
        db_link_span(db, &floor, &count);
        if (floor >= nodes || stuck == GV_LINK_STUCK_ROUNDS) break;
        DbLinkRun run = { .db = db, .n = nodes - floor, .fair = 1 };
        size_t before = floor;
        int rc = db_link_run(&run, db_link_helpers(nodes - floor, 2));
        db_link_span(db, &floor, &count);
        stuck = rc != 0 ? GV_LINK_STUCK_ROUNDS : floor == before ? stuck + 1 : 0;
        if (floor == before) usleep(200);
    }
    if (floor < nodes) GV_LOG_WARN("db_save: %zu HNSW node(s) could not be linked", nodes - floor);
}

int db_wait_indexed(GV_Database *db) {
    if (db == NULL) return -1;
    size_t left;
    while ((left = db_link_backlog(db)) > 0) {
        DbLinkRun run = { .db = db };
        if (db_link_run(&run, db_link_helpers(left, 0)) != 0) return -1;
        if (db_link_backlog(db) == left) usleep(200);
    }
    return 0;
}
