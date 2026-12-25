#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "gigavector.h"
#include "storage/db_internal.h"
#include "core/utils.h"
#include "multimodal/text_index.h"
#include "storage/db_index_ops.h"
#include "storage/db_text.h"
#include "storage/transaction.h"
#include "storage/wal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                                                    \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            fprintf(stderr, "FAIL %s:%d: %s [%s]\n", __FILE__, __LINE__, msg, g_case);        \
            return -1;                                                                       \
        }                                                                                    \
    } while (0)

enum { DIM = 16, BASE = 240, PER = 12, MAX_ROUNDS = 40, IDS = BASE + PER * MAX_ROUNDS };

static char g_case[160];
static unsigned g_sync_ms;    /**< Sync the log on a timer in the child, so nothing is acknowledged as durable. */
static char g_dir[512], g_path[600];

/** What the database must hold: per id the seed of its vector (-1 when absent) and its tag, plus rows without an id. */
typedef struct {
    int seed[IDS];
    int tag[IDS];
    int plain[MAX_ROUNDS]; /**< 1 when the row a transaction of that round added is live. */
    int rounds;
} Model;

static void vec_of(float *v, int id, int seed) {
    uint32_t h = (uint32_t)(id + 1) * 2654435761u ^ (uint32_t)(seed + 1) * 40503u;
    for (int d = 0; d < DIM; ++d) {
        h = h * 1664525u + 1013904223u;
        v[d] = (float)((h >> 12) % 2000u) / 1000.0f - 1.0f;
    }
}

static int put(GV_Database *db, Model *m, int id, int seed, int tag) {
    float v[DIM];
    char name[32], t[32];
    const char *k[1] = {"tag"}, *val[1] = {t};
    vec_of(v, id, seed);
    snprintf(name, sizeof(name), "id-%d", id);
    snprintf(t, sizeof(t), "t%d", tag);
    if (db != NULL && db_upsert_by_id(db, name, v, DIM, k, val, 1) != 0) return -1;
    m->seed[id] = seed;
    m->tag[id] = tag;
    return 0;
}

static int drop(GV_Database *db, Model *m, int id) {
    char name[32];
    snprintf(name, sizeof(name), "id-%d", id);
    if (m->seed[id] < 0) return 0;
    if (db != NULL && db_delete_by_id(db, name) != 0) return -1;
    m->seed[id] = -1;
    return 0;
}

static int retag(GV_Database *db, Model *m, int id, int tag) {
    char name[32], t[32];
    const char *k[1] = {"tag"}, *val[1] = {t};
    size_t at;
    if (m->seed[id] < 0) return 0;
    snprintf(name, sizeof(name), "id-%d", id);
    snprintf(t, sizeof(t), "t%d", tag);
    if (db != NULL && (db_get_index_by_id(db, name, &at) != 0 || db_update_vector_metadata(db, at, k, val, 1) != 0))
        return -1;
    m->tag[id] = tag;
    return 0;
}

static int revector(GV_Database *db, Model *m, int id, int seed) {
    char name[32];
    float v[DIM];
    size_t at;
    if (m->seed[id] < 0) return 0;
    snprintf(name, sizeof(name), "id-%d", id);
    vec_of(v, id, seed);
    if (db != NULL && (db_get_index_by_id(db, name, &at) != 0 || db_update_vector(db, at, v, DIM) != 0)) return -1;
    m->seed[id] = seed;
    return 0;
}

/** @brief Commit a transaction that adds a row without an id and deletes one with an id. */
static int commit_txn(GV_Database *db, Model *m, int round, int victim) {
    if (db != NULL) {
        float v[DIM];
        char name[32];
        size_t at;
        GV_DBTxn *t = db_begin(db);
        vec_of(v, 100000 + round, 0);
        snprintf(name, sizeof(name), "id-%d", victim);
        if (t == NULL || db_txn_add_vector(t, v, DIM) != 0) return -1;
        if (m->seed[victim] >= 0 && (db_get_index_by_id(db, name, &at) != 0 || db_txn_delete(t, at) != 0)) return -1;
        if (db_commit(t) != 0) return -1;
    }
    m->plain[round] = 1;
    m->seed[victim] = -1;
    return 0;
}

/** @brief One round of every kind of write, touching old rows, rows of earlier rounds and new ones. */
static int mutate(GV_Database *db, Model *m) {
    int r = m->rounds, first = BASE + r * PER, rc = 0, part = 0;
    if (r >= MAX_ROUNDS) return -1;
#define PART(call) if (rc == 0 && (++part, rc = (call)) != 0) fprintf(stderr, "round %d: write %d failed\n", r, part)
    for (int i = 0; i < PER; ++i) PART(put(db, m, first + i, r, r));
    PART(drop(db, m, first + 1));
    PART(drop(db, m, (r * 7 + 3) % BASE));
    PART(drop(db, m, BASE + (r * 5) % (r * PER + 1)));
    PART(revector(db, m, (r * 11 + 5) % BASE, 1000 + r));
    PART(revector(db, m, first + 2, 2000 + r));
    if (m->seed[(r * 13 + 8) % BASE] >= 0) PART(put(db, m, (r * 13 + 8) % BASE, 3000 + r, 7000 + r));
    PART(retag(db, m, (r * 17 + 9) % BASE, 8000 + r));
    PART(retag(db, m, first + 3, 9000 + r));
    PART(commit_txn(db, m, r, (r * 19 + 10) % BASE));
#undef PART
    m->rounds = r + 1;
    return rc;
}

static int populate(GV_Database *db, Model *m) {
    int rc = 0;
    memset(m, 0, sizeof(*m));
    for (int i = 0; i < IDS; ++i) m->seed[i] = -1;
    for (int i = 0; rc == 0 && i < BASE; ++i) rc = put(db, m, i, 0, i % 5);
    for (int i = 0; rc == 0 && i < BASE; i += 3) rc = drop(db, m, i);
    return rc;
}

static int is_exact(GV_IndexType t) {
    return t == GV_INDEX_TYPE_FLAT || t == GV_INDEX_TYPE_KDTREE || t == GV_INDEX_TYPE_HNSW || t == GV_INDEX_TYPE_IVFDISK;
}

/** @brief A text search for each tag returns exactly the rows that carry it. */
static int check_text(GV_Database *db, const Model *m) {
    static GV_FTResult hit[IDS];
    if (db->index_type == GV_INDEX_TYPE_IVFDISK && !db_row_store(db)) return 0;
    ASSERT(db_text_field(db, NULL, 0) == 3, "text index is on");
    for (int id = 0; id < IDS; ++id) {
        char tag[32];
        int want = 0, seen = 0;
        for (int i = 0; i < IDS; ++i) {
            if (m->tag[i] != m->tag[id] || m->seed[i] < 0) continue;
            seen |= i < id;
            want++;
        }
        if (m->seed[id] < 0 || seen) continue;
        snprintf(tag, sizeof(tag), "t%d", m->tag[id]);
        int n = db_text_search(db, tag, IDS, NULL, NULL, hit);
        if (n != want) fprintf(stderr, "text search for %s: %d rows, want %d\n", tag, n, want);
        ASSERT(n == want, "text search finds every row of the tag");
        for (int i = 0; i < n; ++i) {
            const char *have = db_get_metadata_value(db, hit[i].doc_id, "tag");
            ASSERT(have != NULL && strcmp(have, tag) == 0, "text search returns rows of the tag");
        }
    }
    return 0;
}

/** @brief The database holds exactly what the model says, in rows, ids, metadata, filters and search. */
static int check(GV_Database *db, const Model *m) {
    size_t live = 0;
    float want[DIM], got[DIM];
    GV_SearchResult hit[1];
    ASSERT(db_wait_indexed(db) == 0, "indexed");
    for (int id = 0; id < IDS; ++id) {
        char name[32], back[32], tag[32];
        size_t at = 0;
        snprintf(name, sizeof(name), "id-%d", id);
        int found = db_get_index_by_id(db, name, &at) == 0;
        if (m->seed[id] < 0) {
            ASSERT(!found || db_get_vector_copy(db, at, got, DIM, NULL) != 0, "deleted id stays gone");
            continue;
        }
        live++;
        ASSERT(found, name);
        vec_of(want, id, m->seed[id]);
        ASSERT(db_get_vector_copy(db, at, got, DIM, NULL) == 0 && memcmp(want, got, sizeof(got)) == 0, "vector of the id");
        ASSERT(db_get_id_by_index_copy(db, at, back, sizeof(back)) == 0 && strcmp(back, name) == 0, "id of the row");
        snprintf(tag, sizeof(tag), "t%d", m->tag[id]);
        const char *have = db_get_metadata_value(db, at, "tag");
        ASSERT(have != NULL && strcmp(have, tag) == 0, "tag of the id");
        if (is_exact(db->index_type)) {
            ASSERT(db_search_ids(db, want, 1, hit, GV_DISTANCE_EUCLIDEAN) == 1 && hit[0].id == at, "search finds the row");
            if (id % 7 == 0) {
                char f[64];
                snprintf(f, sizeof(f), "tag == \"%s\"", tag);
                ASSERT(db_search_ids_with_filter_expr(db, want, 1, hit, GV_DISTANCE_EUCLIDEAN, f) == 1 && hit[0].id == at,
                       "filtered search finds the row");
            }
        }
    }
    for (int r = 0; r < m->rounds; ++r) {
        if (!m->plain[r]) continue;
        live++;
        vec_of(want, 100000 + r, 0);
        if (is_exact(db->index_type))
            ASSERT(db_search_ids(db, want, 1, hit, GV_DISTANCE_EUCLIDEAN) == 1 && fabsf(hit[0].distance) < 1e-3f,
                   "row of a transaction");
    }
    (void)db_txn_gc_auto(db);
    ASSERT(database_live_count(db) == live, "live rows");
    return check_text(db, m);
}

/** @brief Open the database at g_path; an empty one gets a text index over "tag", which later openings must find. */
static GV_Database *open_db(GV_IndexType type) {
    GV_IVFDiskConfig c;
    ivfdisk_config_init(&c);
    c.nlist = c.nprobe = 8;
    c.train_iters = 4;
    c.cache_size_mb = 1;
    GV_Database *db = type == GV_INDEX_TYPE_IVFDISK ? db_open_with_ivfdisk_config(g_path, DIM, type, &c)
                                                   : db_open(g_path, DIM, type);
    if (db != NULL && db_slot_count(db) == 0 && db_text_field(db, NULL, 0) < 0 && db_text_enable(db, "tag", NULL) != 0) {
        db_close(db);
        return NULL;
    }
    return db;
}

static int train(GV_Database *db) {
    float t[128 * DIM];
    if (db->index_type != GV_INDEX_TYPE_IVFDISK || ivfdisk_is_trained((GV_IVFDiskIndex *)db->hnsw_index)) return 0;
    for (int i = 0; i < 128; ++i) vec_of(t + i * DIM, i, 5);
    return db_ivfdisk_train(db, t, 128, DIM);
}

static int fresh(const char *stem) {
    if (gv_test_mkdtemp(g_dir, sizeof(g_dir), stem) != 0) return -1;
    snprintf(g_path, sizeof(g_path), "%s/db.gv", g_dir);
    return 0;
}

static int exists(const char *suffix) {
    char p[700];
    snprintf(p, sizeof(p), "%s%s", g_path, suffix);
    return gv_test_file_exists(p);
}

/** What the hook does while a snapshot or compaction of the main thread is under way. */
static struct {
    GV_Database *db;
    Model *m;
    const char *die_at;
    int seen, failed;
    Model taken;           /**< What the running snapshot has to hold. */
} g_hook;

static void on_step(const char *step) {
    if (g_hook.db == NULL) return;
    g_hook.seen++;
    if (strcmp(step, "taken") == 0) g_hook.taken = *g_hook.m;
    if (mutate(g_hook.db, g_hook.m) != 0) {
        fprintf(stderr, "writes at step %s failed [%s]\n", step, g_case);
        g_hook.failed = 1;
    }
#ifndef _WIN32
    if (g_hook.die_at != NULL && strcmp(step, g_hook.die_at) == 0) _exit(g_hook.failed ? 4 : 9);
#else
    (void)step;
#endif
}

/** @brief Run a save or compaction with writes at every step, dying at @p die_at when given. */
static int run_op(GV_Database *db, Model *m, int compact, const char *die_at) {
    g_hook.db = db;
    g_hook.m = m;
    g_hook.die_at = die_at;
    g_hook.seen = g_hook.failed = 0;
    int rc = compact ? db_compact_now(db) : db_save(db, NULL);
    g_hook.db = NULL;
    return rc != 0 || g_hook.failed ? -1 : g_hook.seen;
}

static const GV_IndexType g_types[] = {GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_FLAT, GV_INDEX_TYPE_KDTREE,
                                       GV_INDEX_TYPE_LSH,  GV_INDEX_TYPE_RABITQ, GV_INDEX_TYPE_IVFDISK};

static int can_compact(GV_IndexType t) { return t != GV_INDEX_TYPE_IVFDISK; }

/** @brief Writes at every step survive a snapshot or compaction that finishes, live and after reopening. */
static int test_writes_during(void) {
    for (size_t t = 0; t < sizeof(g_types) / sizeof(g_types[0]); ++t) {
        for (int compact = 0; compact < 2; ++compact) {
            if (compact && !can_compact(g_types[t])) continue;
            Model m;
            snprintf(g_case, sizeof(g_case), "type %d %s", (int)g_types[t], compact ? "compact" : "save");
            ASSERT(fresh("gv_online_live") == 0, "dir");
            GV_Database *db = open_db(g_types[t]);
            ASSERT(db != NULL && train(db) == 0 && populate(db, &m) == 0, "populate");
            for (int again = 0; again < 2; ++again) {
                size_t before = db_slot_count(db);
                ASSERT(run_op(db, &m, compact, NULL) >= 4, "runs with writes at every step");
                ASSERT(check(db, &m) == 0, "live");
                if (compact) ASSERT(db_slot_count(db) < before + PER * 12, "slots reclaimed");
            }
            ASSERT(!exists(".wal.next") && !exists(".wal.g0") && !exists(".wal.g1"), "no log files left behind");
            db_close(db);
            for (int pass = 0; pass < 2; ++pass) {
                db = open_db(g_types[t]);
                ASSERT(db != NULL && check(db, &m) == 0, "reopened");
                ASSERT(mutate(db, &m) == 0, "writes go on");
                if (pass) ASSERT(db_save(db, NULL) == 0, "save again");
                db_close(db);
            }
            db = open_db(g_types[t]);
            ASSERT(db != NULL && check(db, &m) == 0, "reopened again");
            db_close(db);
            gv_test_rmrf(g_dir);
        }
    }
    return 0;
}

/** @brief A snapshot written elsewhere holds the moment it was taken and leaves the log alone. */
static int test_export(void) {
    for (size_t t = 0; t < 2; ++t) {
        Model m, then;
        char out[620], home[600];
        snprintf(g_case, sizeof(g_case), "export type %d", (int)g_types[t]);
        ASSERT(fresh("gv_online_export") == 0, "dir");
        snprintf(out, sizeof(out), "%s/copy.gv", g_dir);
        GV_Database *db = open_db(g_types[t]);
        ASSERT(db != NULL && populate(db, &m) == 0 && mutate(db, &m) == 0, "populate");
        then = m;
        ASSERT(db_save(db, out) == 0 && !exists(".wal.g0"), "export");
        ASSERT(mutate(db, &m) == 0, "write on");
        db_close(db);
        memcpy(home, g_path, sizeof(home));
        memcpy(g_path, out, sizeof(g_path));
        db = open_db(g_types[t]);
        ASSERT(db != NULL && check(db, &then) == 0, "the copy");
        db_close(db);
        memcpy(g_path, home, sizeof(g_path));
        db = open_db(g_types[t]);
        ASSERT(db != NULL && check(db, &m) == 0, "the original");
        db_close(db);
        gv_test_rmrf(g_dir);
    }
    return 0;
}

static int copy_as(const char *to, const char *suffix) {
    char from[700], dest[700];
    snprintf(from, sizeof(from), "%s%s", g_path, suffix);
    snprintf(dest, sizeof(dest), "%s%s", to, suffix);
    return gv_test_copy_file(from, dest);
}

/** @brief 1 when the text file next to @p path carries documents and names the snapshot there. */
static int text_file_fits(const char *path) {
    char file[700];
    const void *owner = NULL;
    size_t len = 0;
    snprintf(file, sizeof(file), "%s.text", path);
    FILE *f = fopen(file, "rb"), *snap = fopen(path, "rb");
    GV_FTIndex *ft = f != NULL ? gv_ft_open(f, file, &owner, &len) : NULL;
    int ok = ft != NULL && snap != NULL && len > 24 && fseek(snap, 0, SEEK_END) == 0;
    ok = ok && (gv_get_u32((const uint8_t *)owner + 4) & 1u) != 0 && gv_get_u64((const uint8_t *)owner + 8) == (uint64_t)ftell(snap);
    ft_destroy(ft);
    if (f != NULL) fclose(f);
    if (snap != NULL) fclose(snap);
    return ok;
}

/** @brief The text file of a snapshot holds the rows of that snapshot, not those written while it was saved. */
static int test_text_file(void) {
    for (size_t t = 0; t < 5; ++t) {
        for (int compact = 0; compact < 2; ++compact) {
            Model m;
            char out[620], home[600];
            snprintf(g_case, sizeof(g_case), "text file, type %d %s", (int)g_types[t], compact ? "compact" : "save");
            ASSERT(fresh("gv_online_text") == 0, "dir");
            snprintf(out, sizeof(out), "%s/copy.gv", g_dir);
            GV_Database *db = open_db(g_types[t]);
            ASSERT(db != NULL && populate(db, &m) == 0 && mutate(db, &m) == 0, "populate");
            ASSERT(run_op(db, &m, compact, NULL) > 0 && check(db, &m) == 0, "run");
            ASSERT(text_file_fits(g_path) && !exists(".text.copy"), "text file of this snapshot");
            ASSERT(copy_as(out, "") == 0 && copy_as(out, ".text") == 0 && (!exists(".ids") || copy_as(out, ".ids") == 0),
                   "copy");
            db_close(db);
            memcpy(home, g_path, sizeof(home));
            memcpy(g_path, out, sizeof(g_path));
            db = open_db(g_types[t]);
            ASSERT(db != NULL && check(db, &g_hook.taken) == 0, "the snapshot alone");
            db_close(db);
            memcpy(g_path, home, sizeof(g_path));
            gv_test_rmrf(g_dir);
        }
    }
    return 0;
}

/** @brief A database without a log keeps compactions and snapshots correct on its own. */
static int test_without_log(void) {
    Model m;
    snprintf(g_case, sizeof(g_case), "no log");
    ASSERT(fresh("gv_online_nolog") == 0, "dir");
    GV_Database *db = open_db(GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL, "open");
    db_disable_wal(db);
    ASSERT(populate(db, &m) == 0 && run_op(db, &m, 1, NULL) > 0 && check(db, &m) == 0, "compact");
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);
    db = open_db(GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL && check(db, &m) == 0, "reopened");
    db_close(db);
    db = db_open(NULL, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL && db_text_enable(db, "tag", NULL) == 0 && populate(db, &m) == 0 && run_op(db, &m, 1, NULL) > 0 &&
               check(db, &m) == 0, "in memory");
    db_close(db);
    gv_test_rmrf(g_dir);
    return 0;
}

#ifndef _WIN32
static const char *const g_save_steps[] = {"prepared", "taken", "written", "renamed", "published", "text-saved"};
static const char *const g_compact_steps[] = {"compact-begun",   "compact-copied", "compact-built",
                                              "compact-caught-up", "compact-swapped"};
enum { SAVE_STEPS = 6, COMPACT_STEPS = 5 };

/** @brief Rounds of writes a child has made when it dies at step @p at. */
static const char *step_name(int compact, int at, int *rounds) {
    *rounds = at + 1;
    if (!compact) return at < SAVE_STEPS ? g_save_steps[at] : NULL;
    if (at < COMPACT_STEPS) return g_compact_steps[at];
    return at - COMPACT_STEPS < SAVE_STEPS ? g_save_steps[at - COMPACT_STEPS] : NULL;
}

/** @brief Open, optionally fill, and run one operation in a child that dies at @p die_at; 0 when it died there. */
static int die_during(GV_IndexType type, const Model *start, int compact, const char *die_at) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        Model m;
        GV_Database *db = open_db(type);
        if (db == NULL || train(db) != 0) _exit(5);
        if (g_sync_ms != 0 && db_set_wal_sync_period_ms(db, g_sync_ms) != 0) _exit(5);
        if (start == NULL) {
            if (populate(db, &m) != 0 || db_save(db, NULL) != 0 || mutate(db, &m) != 0) _exit(6);
        } else {
            m = *start;
        }
        (void)run_op(db, &m, compact, die_at);
        _exit(7);
    }
    int st = 0;
    return pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 9 ? 0 : -1;
}

/** @brief Kill the process at every step, twice in a row at different steps, and find every acknowledged write. */
static int crash_matrix(GV_IndexType type, int compact) {
    int rounds;
    for (int at = 0; step_name(compact, at, &rounds) != NULL; ++at) {
        const char *first = step_name(compact, at, &rounds);
        Model m;
        ASSERT(populate(NULL, &m) == 0 && mutate(NULL, &m) == 0, "model");
        for (int i = 0; i < rounds; ++i) ASSERT(mutate(NULL, &m) == 0, "model");
        snprintf(g_case, sizeof(g_case), "type %d %s dies at %s", (int)type, compact ? "compact" : "save", first);
        ASSERT(fresh("gv_online_crash") == 0, "dir");
        ASSERT(die_during(type, NULL, compact, first) == 0, "child died where asked");
        if (at % 2 == 0) {
            const char *second = step_name(0, (at + 1) % SAVE_STEPS, &rounds);
            snprintf(g_case, sizeof(g_case), "type %d %s dies at %s, then a save at %s", (int)type,
                     compact ? "compact" : "save", first, second);
            ASSERT(die_during(type, &m, 0, second) == 0, "second child died where asked");
            for (int i = 0; i < rounds; ++i) ASSERT(mutate(NULL, &m) == 0, "model");
        }
        for (int pass = 0; pass < 2; ++pass) {
            GV_Database *db = open_db(type);
            ASSERT(db != NULL && check(db, &m) == 0, "recovered");
            ASSERT(mutate(db, &m) == 0, "writes go on");
            if (pass == 0) ASSERT(run_op(db, &m, compact, NULL) > 0 && check(db, &m) == 0, "operation succeeds next time");
            db_close(db);
        }
        ASSERT(!exists(".wal.next"), "no prepared log left behind");
        GV_Database *db = open_db(type);
        ASSERT(db != NULL && check(db, &m) == 0, "reopened");
        db_close(db);
        gv_test_rmrf(g_dir);
    }
    return 0;
}

static int test_crash_save(void) {
    for (size_t t = 0; t < sizeof(g_types) / sizeof(g_types[0]); ++t)
        if (crash_matrix(g_types[t], 0) != 0) return -1;
    return 0;
}

static int test_crash_compact(void) {
    for (size_t t = 0; t < sizeof(g_types) / sizeof(g_types[0]); ++t)
        if (can_compact(g_types[t]) && crash_matrix(g_types[t], 1) != 0) return -1;
    return 0;
}

/** @brief Take the last bytes of the last record off the sealed log, whose end the live log's header names. */
static int cut_sealed(void) {
    char seg[700], live[700];
    uint64_t end = 0;
    snprintf(seg, sizeof(seg), "%s.wal.g1", g_path);
    snprintf(live, sizeof(live), "%s.wal", g_path);
    return wal_segment_info(live, NULL, &end, NULL, NULL) == 0 && end > 100 ? truncate(seg, (off_t)end - 9) : -1;
}

/** @brief The log a snapshot sealed is damaged: refused when later writes were acknowledged, never skipped quietly. */
static int test_damaged_sealed_log(void) {
    Model m;
    snprintf(g_case, sizeof(g_case), "damaged sealed log");
    ASSERT(fresh("gv_online_sealed") == 0, "dir");
    ASSERT(die_during(GV_INDEX_TYPE_FLAT, NULL, 0, "written") == 0, "child died");
    ASSERT(exists(".wal.g1"), "the sealed log is there");
    ASSERT(cut_sealed() == 0, "cut");
    ASSERT(open_db(GV_INDEX_TYPE_FLAT) == NULL, "refused");
    gv_test_rmrf(g_dir);

    snprintf(g_case, sizeof(g_case), "missing sealed log");
    ASSERT(fresh("gv_online_missing") == 0, "dir");
    ASSERT(die_during(GV_INDEX_TYPE_FLAT, NULL, 0, "written") == 0, "child died");
    char p[700];
    snprintf(p, sizeof(p), "%s.wal.g1", g_path);
    ASSERT(remove(p) == 0, "removed");
    ASSERT(open_db(GV_INDEX_TYPE_FLAT) == NULL, "refused");
    gv_test_rmrf(g_dir);
    (void)m;
    return 0;
}
/** @brief Nothing of a crashed snapshot is left to be replayed into another database at the same path. */
static int test_remove_sidecars(void) {
    snprintf(g_case, sizeof(g_case), "remove sidecars");
    for (int at = 0; at < SAVE_STEPS; ++at) {
        ASSERT(fresh("gv_online_remove") == 0, "dir");
        ASSERT(die_during(GV_INDEX_TYPE_FLAT, NULL, 0, g_save_steps[at]) == 0, "child died");
        ASSERT(db_remove_sidecars(g_path) == 0 && remove(g_path) == 0, "remove");
        ASSERT(!exists(".wal") && !exists(".wal.next") && !exists(".wal.g0") && !exists(".wal.g1") && !exists(".ids") &&
               !exists(".ids.g1") && !exists(".ids.g2"), "all gone");
        GV_Database *db = open_db(GV_INDEX_TYPE_FLAT);
        ASSERT(db != NULL && database_count(db) == 0, "a new database starts empty");
        db_close(db);
        gv_test_rmrf(g_dir);
    }
    return 0;
}

/** @brief Power fails before anything after the last sync was acknowledged: the intact part of the logs is what is left. */
static int test_power_loss(void) {
    for (int state = 0; state < 2; ++state) {
        Model m;
        char live[700], next[700];
        snprintf(g_case, sizeof(g_case), "power loss, %s", state ? "second rename missing" : "end of the sealed log missing");
        ASSERT(fresh("gv_online_power") == 0, "dir");
        g_sync_ms = 60000;
        int died = die_during(GV_INDEX_TYPE_FLAT, NULL, 0, "taken");
        g_sync_ms = 0;
        ASSERT(died == 0 && exists(".wal.g1"), "child died with a sealed log");
        snprintf(live, sizeof(live), "%s.wal", g_path);
        snprintf(next, sizeof(next), "%s.wal.next", g_path);
        if (state == 0) ASSERT(cut_sealed() == 0, "cut");
        if (state == 1) ASSERT(rename(live, next) == 0, "undo the rename");
        int rc = populate(NULL, &m) != 0 || mutate(NULL, &m) != 0 || mutate(NULL, &m) != 0;
        ASSERT(rc == 0, "model");
        for (int pass = 0; pass < 3; ++pass) {
            GV_Database *db = open_db(GV_INDEX_TYPE_FLAT);
            ASSERT(db != NULL && check(db, &m) == 0, "what was synced is there and nothing else");
            ASSERT(mutate(db, &m) == 0 && (pass != 1 || db_save(db, NULL) == 0), "writes go on");
            db_close(db);
        }
        gv_test_rmrf(g_dir);
    }
    return 0;
}
#endif

/** Shared by the threads of the concurrent test. */
static struct {
    GV_Database *db;
    int stop;
    int bad;
    long reads, writes;
} g_run;

enum { STABLE = 300, CHURN = 60, WRITERS = 3 };

/** @brief 1 when a search for row @p id finds it, asking for two seconds because a search may miss a row while its neighbours are linked. */
static int finds(GV_Database *db, int id) {
    float v[DIM];
    int hit = 0;
    vec_of(v, id, 0);
    for (int i = 0; !hit && i < 2000; ++i) {
        if (i > 5) usleep(1000);
        GV_SearchResult r[2];
        memset(r, 0, sizeof(r));
        int n = db_search(db, v, 1, r, GV_DISTANCE_EUCLIDEAN);
        hit = n == 1 && fabsf(r[0].distance) <= 1e-3f;
        if (n > 0) gv_search_results_free(r, (size_t)n);
    }
    return hit;
}

/** @brief 1 when a text search finds @p name in exactly @p want rows. */
static int text_finds(GV_Database *db, const char *name, int want) {
    GV_FTResult r[4];
    return db_text_search(db, name, 4, NULL, NULL, r) == want;
}

static void *reader(void *arg) {
    unsigned at = (unsigned)(uintptr_t)arg * 97u;
    while (!__atomic_load_n(&g_run.stop, __ATOMIC_ACQUIRE)) {
        int id = (int)(at++ % STABLE);
        if (!finds(g_run.db, id)) {
            fprintf(stderr, "s-%d not found\n", id);
            __atomic_store_n(&g_run.bad, 1, __ATOMIC_RELAXED);
        }
        char name[32];
        snprintf(name, sizeof(name), "s%d", id);
        if (!text_finds(g_run.db, name, 1)) {
            fprintf(stderr, "text %s not found\n", name);
            __atomic_store_n(&g_run.bad, 3, __ATOMIC_RELAXED);
        }
        __atomic_add_fetch(&g_run.reads, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

/** One writer and the ids only it touches. */
typedef struct {
    int w;
    int seed[CHURN];
} Writer;

static void *writer(void *arg) {
    Writer *w = (Writer *)arg;
    char name[32], tag[32];
    const char *key[1] = {"tag"}, *val[1] = {tag};
    float v[DIM];
    for (int i = 0; !__atomic_load_n(&g_run.stop, __ATOMIC_ACQUIRE); ++i) {
        int k = (i * 7) % CHURN, id = 10000 * (w->w + 1) + k, rc;
        snprintf(name, sizeof(name), "w%d-%d", w->w, k);
        snprintf(tag, sizeof(tag), "w%dx%d", w->w, k);
        if (i % 5 == 4) {
            rc = w->seed[k] >= 0 ? db_delete_by_id(g_run.db, name) : 0;
            w->seed[k] = -1;
        } else {
            vec_of(v, id, i);
            rc = db_upsert_by_id(g_run.db, name, v, DIM, key, val, 1);
            w->seed[k] = i;
        }
        if (rc != 0) {
            fprintf(stderr, "writing %s failed at step %d\n", name, i);
            __atomic_store_n(&g_run.bad, 2, __ATOMIC_RELAXED);
        }
        __atomic_add_fetch(&g_run.writes, 1, __ATOMIC_RELAXED);
        usleep(200);
    }
    return NULL;
}

static int check_concurrent(GV_Database *db, const Writer *w) {
    float want[DIM], got[DIM];
    char name[32];
    size_t at, live = STABLE;
    for (int i = 0; i < STABLE; ++i) {
        snprintf(name, sizeof(name), "s-%d", i);
        vec_of(want, i, 0);
        ASSERT(db_get_index_by_id(db, name, &at) == 0 && db_get_vector_copy(db, at, got, DIM, NULL) == 0 &&
               memcmp(got, want, sizeof(got)) == 0, "a row nobody changed");
        ASSERT(finds(db, i), "search finds a row nobody changed");
    }
    for (int k = 0; k < WRITERS * CHURN; ++k) {
        int seed = w[k / CHURN].seed[k % CHURN];
        snprintf(name, sizeof(name), "w%d-%d", k / CHURN, k % CHURN);
        int found = db_get_index_by_id(db, name, &at) == 0 && db_get_vector_copy(db, at, got, DIM, NULL) == 0;
        ASSERT(found == (seed >= 0), "present exactly when the last write put it there");
        snprintf(name, sizeof(name), "w%dx%d", k / CHURN, k % CHURN);
        ASSERT(text_finds(db, name, found), "text search follows the last write");
        if (!found) continue;
        live++;
        vec_of(want, 10000 * (k / CHURN + 1) + k % CHURN, seed);
        ASSERT(memcmp(got, want, sizeof(got)) == 0, "last written vector");
    }
    ASSERT(database_live_count(db) == live, "live rows");
    return 0;
}

/** @brief Readers and writers keep going, and stay right, while snapshots and compactions follow each other. */
static int test_concurrent(void) {
    static const GV_IndexType types[] = {GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_FLAT, GV_INDEX_TYPE_KDTREE};
    for (size_t t = 0; t < 3; ++t) {
        for (int group = 0; group < 2; ++group) {
            pthread_t th[2 + WRITERS];
            Writer w[WRITERS];
            snprintf(g_case, sizeof(g_case), "concurrent type %d group %d", (int)types[t], group);
            ASSERT(fresh("gv_online_threads") == 0, "dir");
            memset(&g_run, 0, sizeof(g_run));
            GV_Database *db = g_run.db = open_db(types[t]);
            ASSERT(db != NULL, "open");
            if (group) (void)db_set_wal_sync_period_ms(db, 2);
            float v[DIM];
            char name[32];
            for (int i = 0; i < STABLE; ++i) {
                char tag[32];
                const char *key[1] = {"tag"}, *val[1] = {tag};
                snprintf(name, sizeof(name), "s-%d", i);
                snprintf(tag, sizeof(tag), "s%d", i);
                vec_of(v, i, 0);
                ASSERT(db_add_vector_with_id_meta(db, name, v, DIM, key, val, 1) == 0, "add");
            }
            memset(w, 0xff, sizeof(w));
            for (int i = 0; i < 2; ++i) pthread_create(&th[i], NULL, reader, (void *)(uintptr_t)(i + 1));
            for (int i = 0; i < WRITERS; ++i) {
                w[i].w = i;
                pthread_create(&th[2 + i], NULL, writer, &w[i]);
            }
            int rc = 0;
            for (int i = 0; rc == 0 && i < 8; ++i) rc = i % 2 ? db_save(db, NULL) : db_compact_now(db);
            for (int i = 0; i < 10000 && !(__atomic_load_n(&g_run.reads, __ATOMIC_RELAXED) > 0 &&
                                           __atomic_load_n(&g_run.writes, __ATOMIC_RELAXED) > 0); ++i) usleep(1000);
            __atomic_store_n(&g_run.stop, 1, __ATOMIC_RELEASE);
            for (int i = 0; i < 2 + WRITERS; ++i) pthread_join(th[i], NULL);
            ASSERT(rc == 0, "maintenance succeeds");
            ASSERT(g_run.bad == 0, "no reader or writer saw anything wrong");
            ASSERT(g_run.reads > 0 && g_run.writes > 0, "work was done");
            ASSERT(check_concurrent(db, w) == 0, "live");
            db_close(db);
            db = open_db(types[t]);
            ASSERT(db != NULL && check_concurrent(db, w) == 0, "reopened");
            db_close(db);
            gv_test_rmrf(g_dir);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    static const struct {
        const char *name;
        int (*run)(void);
    } tests[] = {{"writes_during", test_writes_during},
                 {"export", test_export},
                 {"text_file", test_text_file},
                 {"without_log", test_without_log},
#ifndef _WIN32
                 {"crash_save", test_crash_save},
                 {"crash_compact", test_crash_compact},
                 {"damaged_sealed_log", test_damaged_sealed_log},
                 {"power_loss", test_power_loss},
                 {"remove_sidecars", test_remove_sidecars},
#endif
                 {"concurrent", test_concurrent}};
    int failed = 0;
    db_maint_step_hook = on_step;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        if (argc > 1 && strcmp(argv[1], tests[i].name) != 0) continue;
        int rc = tests[i].run();
        printf("%s %s\n", rc == 0 ? "ok  " : "FAIL", tests[i].name);
        fflush(stdout);
        failed += rc != 0;
    }
    return failed ? 1 : 0;
}
