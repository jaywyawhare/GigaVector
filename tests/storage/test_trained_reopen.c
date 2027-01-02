/** Databases whose index needs training reopen with every acknowledged row, whether they were closed, killed or never saved. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/transaction.h"
#include "storage/wal.h"
#include "../test_tmp.h"

static int g_type, g_failed;
static const char *g_case = "";

#define CHECK(c)                                                                                          \
    do {                                                                                                  \
        if (!(c)) {                                                                                       \
            fprintf(stderr, "FAIL line %d (index type %d, %s): %s\n", __LINE__, g_type, g_case, #c);      \
            g_failed++;                                                                                   \
            return;                                                                                       \
        }                                                                                                 \
    } while (0)
#define MUST(c)                                                                                           \
    do {                                                                                                  \
        if (!(c)) {                                                                                       \
            fprintf(stderr, "FAIL line %d (index type %d, %s): %s\n", __LINE__, g_type, g_case, #c);      \
            exit(3);                                                                                      \
        }                                                                                                 \
    } while (0)

#define DIM 16
#define TRAIN 512
#define ROWS 120

static char g_base[480], g_path[512];
static float g_train[TRAIN * DIM], g_rows[ROWS * DIM];

static const int TRAINED[] = {GV_INDEX_TYPE_IVFPQ, GV_INDEX_TYPE_IVFFLAT, GV_INDEX_TYPE_PQ, GV_INDEX_TYPE_IVFSQ8,
                              GV_INDEX_TYPE_IVFTURBOQUANT, GV_INDEX_TYPE_IVFDISK};
#define NTRAINED (sizeof(TRAINED) / sizeof(TRAINED[0]))

/** Remove the last database and move on to a path no failed case can still hold open. */
static void clean(void) {
    static int n;
    char p[600];
    gv_test_remove_db(g_path);
    snprintf(p, sizeof(p), "%s.ivfdisk", g_path);
    gv_test_rmrf(p);
    snprintf(g_path, sizeof(g_path), "%s.%d", g_base, n++);
}

static GV_Database *open_db(void) { return db_open(g_path, DIM, (GV_IndexType)g_type); }

static int train(GV_Database *db) {
    switch (g_type) {
        case GV_INDEX_TYPE_IVFPQ:         return db_ivfpq_train(db, g_train, TRAIN, DIM);
        case GV_INDEX_TYPE_IVFFLAT:       return db_ivfflat_train(db, g_train, TRAIN, DIM);
        case GV_INDEX_TYPE_PQ:            return db_pq_train(db, g_train, TRAIN, DIM);
        case GV_INDEX_TYPE_IVFSQ8:        return db_ivfsq8_train(db, g_train, TRAIN, DIM);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return db_ivfturboquant_train(db, g_train, TRAIN, DIM);
        case GV_INDEX_TYPE_IVFDISK:       return db_ivfdisk_train(db, g_train, TRAIN, DIM);
        default:                          return 0;
    }
}

static int add(GV_Database *db, int from, int to) {
    for (int i = from; i < to; i++) {
        char id[16];
        snprintf(id, sizeof(id), "r%d", i);
        if (db_add_vector_with_id(db, id, g_rows + i * DIM, DIM) != 0) return -1;
    }
    return 0;
}

/** Rows [0, @p n) are all there under their ids and are found by searching for them; @p gone is not. */
static int holds(GV_Database *db, int n, int gone) {
    if (db == NULL) return 0;
    /* IVF-PQ counts deleted rows too. */
    if (!(gone >= 0 && g_type == GV_INDEX_TYPE_IVFPQ) && database_live_count(db) != (size_t)(n - (gone >= 0))) return 0;
    for (int i = 0; i < n; i++) {
        GV_SearchResult r[10];
        char id[16];
        size_t at = 0;
        int seen = 0;
        snprintf(id, sizeof(id), "r%d", i);
        if ((db_get_index_by_id(db, id, &at) != 0) != (i == gone)) return 0;
        memset(r, 0, sizeof(r));
        int got = db_search(db, g_rows + i * DIM, 10, r, GV_DISTANCE_EUCLIDEAN);
        for (int k = 0; k < got; k++) {
            if (db_get_id_by_index(db, r[k].id) == NULL) return 0;
            seen |= r[k].id == at;
        }
        if (got > 0) gv_search_results_free(r, (size_t)got);
        if (i == gone) continue;
        if (!seen) {
            fprintf(stderr, "row %d (slot %zu) is not found by its own vector\n", i, at);
            return 0;
        }
    }
    return 1;
}

/** Run @p work in a child that kills itself afterwards, as a crash would; 1 when it got that far. */
static int crashed(void (*work)(void)) {
#ifdef _WIN32
    (void)work;
    return 0;
#else
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        work();
        kill(getpid(), SIGKILL);
    }
    int st = 0;
    return pid > 0 && waitpid(pid, &st, 0) == pid && WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL;
#endif
}

static void work_insert(void) {
    GV_Database *db = open_db();
    MUST(db != NULL && train(db) == 0 && add(db, 0, ROWS) == 0);
}

static void test_close(void) {
    g_case = "clean close";
    clean();
    GV_Database *db = open_db();
    CHECK(db != NULL && train(db) == 0 && add(db, 0, ROWS) == 0);
    db_close(db);
    db = open_db();
    CHECK(holds(db, ROWS, -1));
    CHECK(add(db, 0, 1) == 0 && db_delete_by_id(db, "r0") == 0);
    db_close(db);
    db = open_db();
    CHECK(db != NULL);
    db_close(db);
}

#ifndef _WIN32
static void test_kill(void) {
    g_case = "kill -9";
    clean();
    CHECK(crashed(work_insert));
    for (int again = 0; again < 2; again++) {
        GV_Database *db = open_db();
        CHECK(holds(db, ROWS, -1));
        if (again == 1) CHECK(db_save(db, NULL) == 0);
        db_close(db);
    }
    GV_Database *db = open_db();
    CHECK(holds(db, ROWS, -1));
    db_close(db);
}

/** Every kind of logged change after training. */
static void work_changes(void) {
    GV_Database *db = open_db();
    MUST(db != NULL && train(db) == 0 && add(db, 0, 100) == 0);
    size_t at = 0;
    MUST(db_upsert_by_id(db, "r5", g_rows + 9 * DIM, DIM, NULL, NULL, 0) == 0);
    MUST(db_upsert_by_id(db, "r5", g_rows + 5 * DIM, DIM, NULL, NULL, 0) == 0);
    MUST(db_get_index_by_id(db, "r6", &at) == 0 && db_update_vector(db, at, g_rows + 8 * DIM, DIM) == 0);
    MUST(db_update_vector(db, at, g_rows + 6 * DIM, DIM) == 0);
    MUST(db_delete_by_id(db, "r7") == 0);
}

static void test_changes(void) {
    g_case = "kill -9 after every kind of change";
    clean();
    CHECK(crashed(work_changes));
    GV_Database *db = open_db();
    CHECK(holds(db, 100, 7));
    db_close(db);
}

static const char *g_step;

static void die_at(const char *step) {
    if (strcmp(step, g_step) == 0) kill(getpid(), SIGKILL);
}

static void work_train_dies(void) {
    db_maint_step_hook = die_at;
    GV_Database *db = open_db();
    MUST(db != NULL);
    (void)train(db);
    MUST(0 && "training never reached the step");
}

/** A crash inside training leaves a database that opens, and that works once it is trained. */
static void test_train_crash(void) {
    static const char *const steps[] = {"prepared", "taken", "written", "renamed", "published", "text-saved"};
    for (size_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
        g_case = g_step = steps[s];
        clean();
        CHECK(crashed(work_train_dies));
        GV_Database *db = open_db();
        CHECK(db != NULL && database_count(db) == 0);
        CHECK(train(db) == 0 && add(db, 0, 50) == 0);
        db_close(db);
        db = open_db();
        CHECK(holds(db, 50, -1));
        db_close(db);
    }
}

static GV_Database *g_live;
static int g_early;

static void insert_early(const char *step) {
    (void)step;
    g_early += db_add_vector(g_live, g_rows, DIM) == 0;
}

/** No row is accepted before the training it depends on is on disk; IVFDISK keeps its heads elsewhere and may accept some. */
static void test_early_insert(void) {
    g_case = "insert while training";
    clean();
    g_live = open_db();
    CHECK(g_live != NULL);
    g_early = 0;
    db_maint_step_hook = insert_early;
    int rc = train(g_live);
    db_maint_step_hook = NULL;
    CHECK(rc == 0 && (g_early == 0 || g_type == GV_INDEX_TYPE_IVFDISK));
    CHECK(add(g_live, 0, 20) == 0);
    db_close(g_live);
    GV_Database *db = open_db();
    CHECK(db != NULL && database_live_count(db) == (size_t)(20 + g_early));
    CHECK(g_early > 0 || holds(db, 20, -1));
    db_close(db);
}

/** Training that cannot be saved fails, and so do inserts until it is repeated. */
static void test_save_fails(void) {
    char dir[512], keep[512];
    if (geteuid() == 0) return;
    g_case = "training cannot be saved";
    clean();
    snprintf(keep, sizeof(keep), "%s", g_path);
    CHECK(gv_test_mkdtemp(dir, sizeof(dir), "gv_trained_ro") == 0);
    snprintf(g_path, sizeof(g_path), "%s/db", dir);
    GV_Database *db = open_db();
    CHECK(db != NULL && chmod(dir, 0500) == 0);
    int rc = train(db), early = db_add_vector(db, g_rows, DIM);
    (void)chmod(dir, 0700);
    CHECK(rc != 0 && (early != 0 || g_type == GV_INDEX_TYPE_IVFDISK));
    if (early != 0) CHECK(train(db) == 0);
    CHECK(add(db, 0, 20) == 0);
    db_close(db);
    db = open_db();
    CHECK(db != NULL && database_live_count(db) == (size_t)(20 + (early == 0)));
    CHECK(early == 0 || holds(db, 20, -1));
    db_close(db);
    gv_test_rmrf(dir);
    snprintf(g_path, sizeof(g_path), "%s", keep);
}

static void work_retrain(void) {
    GV_Database *db = open_db();
    MUST(db != NULL && train(db) == 0 && add(db, 0, 90) == 0 && db_save(db, NULL) == 0);
    int can = g_type == GV_INDEX_TYPE_IVFFLAT || g_type == GV_INDEX_TYPE_IVFSQ8 || g_type == GV_INDEX_TYPE_IVFTURBOQUANT;
    MUST((train(db) == 0) == can);
    MUST(add(db, 90, ROWS) == 0);
}

static void test_retrain(void) {
    g_case = "retraining after a save";
    clean();
    CHECK(crashed(work_retrain));
    GV_Database *db = open_db();
    CHECK(holds(db, ROWS, -1));
    db_close(db);
}
#endif

/** Write what older versions left behind: @p n rows in a log, and no training anywhere. */
static int write_stuck(int n, int sealed) {
    char wal[600];
    const char *key = GV_ID_META_KEY;
    clean();
    snprintf(wal, sizeof(wal), "%s.wal", g_path);
    GV_WAL *w = wal_open_gen(wal, DIM, (uint32_t)g_type, 0);
    int rc = w != NULL ? 0 : -1;
    for (int i = 0; rc == 0 && i < n; i++) {
        char id[16];
        const char *value = id;
        snprintf(id, sizeof(id), "r%d", i);
        if (sealed && i == n / 2) rc = wal_rotate_prepare(w) == 0 && wal_rotate(w) == 0 ? 0 : -1;
        if (rc == 0 && wal_append_insert_at_deferred(w, (uint64_t)i, g_rows + i * DIM, DIM, &key, &value, 1) < 0) rc = -1;
    }
    wal_close(w);
    return rc;
}

/** A database that older versions could not reopen gets its rows back, however few there are. */
static void test_stuck(void) {
    static const int counts[] = {1, 5, ROWS};
    if (g_type == GV_INDEX_TYPE_IVFDISK) return;
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        for (int sealed = 0; sealed < 2; sealed++) {
            int n = counts[c];
            g_case = sealed ? "stuck, two logs" : "stuck";
            CHECK(write_stuck(n, sealed) == 0);
            GV_Database *db = open_db();
            CHECK(holds(db, n, -1));
            db_close(db);
            db = open_db();
            CHECK(holds(db, n, -1));
            CHECK(n >= ROWS || add(db, n, n + 1) == 0);
            CHECK(db_save(db, NULL) == 0);
            db_close(db);
            db = open_db();
            CHECK(holds(db, n + (n < ROWS), -1));
            db_close(db);
        }
    }
}

/** The same with more lists asked for than there are rows, and a snapshot saved before training. */
static void test_stuck_config(void) {
    if (g_type != GV_INDEX_TYPE_IVFFLAT) return;
    g_case = "stuck, 300 lists for 20 rows";
    GV_IVFFlatConfig cfg = {.nlist = 300, .nprobe = 300, .train_iters = 5};
    CHECK(write_stuck(20, 0) == 0);
    GV_Database *db = db_open_with_ivfflat_config(g_path, DIM, GV_INDEX_TYPE_IVFFLAT, &cfg);
    CHECK(holds(db, 20, -1));
    db_close(db);
}

static void test_untrained(void) {
    g_case = "never trained";
    clean();
    GV_Database *db = open_db();
    CHECK(db != NULL && add(db, 0, 1) != 0 && db_save(db, NULL) == 0);
    db_close(db);
    db = open_db();
    CHECK(db != NULL && add(db, 0, 1) != 0);
    CHECK(train(db) == 0 && add(db, 0, 30) == 0);
    db_close(db);
    db = open_db();
    CHECK(holds(db, 30, -1));
    db_close(db);
}

int main(void) {
    unsigned s = 11;
    for (int i = 0; i < TRAIN * DIM; i++) g_train[i] = (float)((s = s * 1664525u + 1013904223u) >> 16) / 65536.0f;
    for (int i = 0; i < ROWS * DIM; i++) g_rows[i] = (float)((s = s * 1664525u + 1013904223u) >> 16) / 65536.0f;
    gv_test_make_temp_path(g_base, sizeof(g_base), "gv_trained_reopen", ".gvdb");
    for (size_t t = 0; t < NTRAINED; t++) {
        g_type = TRAINED[t];
#ifndef _WIN32
        test_kill();
        test_changes();
        test_train_crash();
        test_early_insert();
        test_save_fails();
        test_retrain();
#endif
        test_close();
        test_untrained();
        test_stuck();
        test_stuck_config();
    }
#ifndef _WIN32
    g_type = GV_INDEX_TYPE_RABITQ;
    test_kill();
    g_type = GV_INDEX_TYPE_LSH;
    test_kill();
#endif
    clean();
    if (g_failed == 0) printf("test_trained_reopen: all passed\n");
    return g_failed != 0;
}
