#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#include "core/crc32.h"
#include "core/utils.h"
#include "index/ivfdisk.h"
#include "storage/backup.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/page_file.h"
#include "storage/soa_storage.h"
#include "storage/transaction.h"
#include "storage/wal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
        return -1; \
    } \
} while (0)

#define DIM 16
#define NLIST 8
#define MAXROWS 700

static char g_dir[512];
static char g_path[600];

/** @brief Start a test in a fresh directory. */
static int fresh(const char *stem)
{
    if (gv_test_mkdtemp(g_dir, sizeof(g_dir), stem) != 0) return -1;
    return snprintf(g_path, sizeof(g_path), "%s/t.db", g_dir) < (int)sizeof(g_path) ? 0 : -1;
}

/** @brief Deterministic value of component @p d of version @p v of row @p id, in one of a few clusters. */
static float value(size_t id, unsigned v, size_t d)
{
    uint64_t h = (id * 1000003u + v * 7919u + d * 104729u + 12345u) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 31;
    float centre = (float)(((id + v) % NLIST) * ((d % 3) + 1)) * 2.0f;
    return centre + (float)(h % 1000u) / 1000.0f;
}

static void fill(float *out, size_t id, unsigned v)
{
    for (size_t d = 0; d < DIM; ++d) out[d] = value(id, v, d);
}

static GV_Database *open_db(void)
{
    GV_IVFDiskConfig c;
    ivfdisk_config_init(&c);
    c.nlist = NLIST;
    c.nprobe = NLIST;
    c.train_iters = 4;
    c.cache_size_mb = 1;
    return db_open_with_ivfdisk_config(g_path, DIM, GV_INDEX_TYPE_IVFDISK, &c);
}

static int train_db(GV_Database *db)
{
    float t[128 * DIM];
    for (size_t i = 0; i < 128; ++i) fill(t + i * DIM, i, 9);
    return db_ivfdisk_train(db, t, 128, DIM);
}

/** What the database must hold: per row the version of its vector, or -1 when deleted. */
typedef struct {
    size_t n;
    int v[MAXROWS];
} Model;

static int add_rows(GV_Database *db, Model *m, size_t n)
{
    float *rows = (float *)malloc(n * DIM * sizeof(float));
    if (!rows) return -1;
    for (size_t i = 0; i < n; ++i) fill(rows + i * DIM, m->n + i, 0);
    int rc = !db ? 0 : n == 1 ? db_add_vector(db, rows, DIM) : db_add_vectors(db, rows, n, DIM);
    free(rows);
    for (size_t i = 0; i < n; ++i) m->v[m->n + i] = 0;
    m->n += n;
    return rc;
}

static int update_row(GV_Database *db, Model *m, size_t id)
{
    float x[DIM];
    fill(x, id, (unsigned)m->v[id] + 1);
    m->v[id]++;
    return db ? db_update_vector(db, id, x, DIM) : 0;
}

static int delete_row(GV_Database *db, Model *m, size_t id)
{
    m->v[id] = -1;
    return db ? db_delete_vector_by_index(db, id) : 0;
}

static int txn_rows(GV_Database *db, Model *m, size_t del)
{
    float x[2][DIM];
    fill(x[0], m->n, 0);
    fill(x[1], m->n + 1, 0);
    m->v[m->n] = m->v[m->n + 1] = 0;
    m->n += 2;
    m->v[del] = -1;
    if (!db) return 0;
    GV_DBTxn *t = db_begin(db);
    if (!t) return -1;
    if (db_txn_add_vector(t, x[0], DIM) != 0 || db_txn_add_vector(t, x[1], DIM) != 0 || db_txn_delete(t, del) != 0) {
        db_rollback(t);
        return -1;
    }
    return db_commit(t);
}

#define STEPS 17

/** @brief Run step @p s of the workload on @p db (NULL: only on the model); 0 or -1. */
static int step(GV_Database *db, Model *m, int s)
{
    switch (s) {
        case 0:  return db ? train_db(db) : 0;
        case 1:  return add_rows(db, m, 60);
        case 2:  return update_row(db, m, 3);
        case 3:  return delete_row(db, m, 4);
        case 4:  return add_rows(db, m, 1);
        case 5:  return txn_rows(db, m, 7);
        case 6:  return db ? db_save(db, NULL) : 0;
        case 7:  return update_row(db, m, 3);
        case 8:  return update_row(db, m, 11);
        case 9:  return delete_row(db, m, 12);
        case 10: return add_rows(db, m, 1);
        case 11: return add_rows(db, m, 300);
        case 12: return db ? db_compact(db) : 0;
        case 13: return update_row(db, m, 200);
        case 14: return db ? db_save(db, NULL) : 0;
        case 15: return delete_row(db, m, 201);
        default: return update_row(db, m, 61);
    }
}

/** @brief 1 when row @p id of @p db holds what @p m says. */
static int row_is(GV_Database *db, const Model *m, size_t id)
{
    size_t count = database_count(db);
    if (id >= m->n) return id >= count || database_is_deleted(db, id) == 1;
    if (m->v[id] < 0) return id < count && database_is_deleted(db, id) == 1;
    float want[DIM], got[DIM];
    fill(want, id, (unsigned)m->v[id]);
    return db_get_vector_copy(db, id, got, DIM, NULL) == 0 && memcmp(want, got, sizeof(got)) == 0;
}

/** @brief The index must return exactly the live rows, each at its true distance. */
static int index_matches_rows(GV_Database *db)
{
    size_t count = database_count(db), live = database_live_count(db);
    if (live == 0) return 0;
    GV_SearchResult *r = (GV_SearchResult *)calloc(count + 8, sizeof(*r));
    char *seen = (char *)calloc(count + 1, 1);
    float q[DIM], x[DIM];
    fill(q, 5, 3);
    ivfdisk_set_nprobe((GV_IVFDiskIndex *)db->hnsw_index, 1u << 20);
    int n = r && seen ? ivfdisk_search((GV_IVFDiskIndex *)db->hnsw_index, q, count + 8, r, GV_DISTANCE_EUCLIDEAN) : -1;
    int rc = n == (int)live ? 0 : -1;
    if (rc) fprintf(stderr, "index holds %d rows, database %zu\n", n, live);
    for (int i = 0; i < n && rc == 0; ++i) {
        double d2 = 0;
        if (r[i].id >= count || seen[r[i].id]++ || db_get_vector_copy(db, r[i].id, x, DIM, NULL) != 0) {
            rc = -1;
            break;
        }
        for (size_t d = 0; d < DIM; ++d) d2 += (double)(q[d] - x[d]) * (q[d] - x[d]);
        if (fabs(sqrt(d2) - r[i].distance) > 1e-3) rc = -1;
        if (rc) fprintf(stderr, "row %zu: index distance %f, true %f\n", r[i].id, r[i].distance, sqrt(d2));
    }
    free(r);
    free(seen);
    return rc;
}

/** @brief Every row matches @p before, or @p after where the two differ; the index matches the rows. */
static int check_state(GV_Database *db, const Model *before, const Model *after)
{
    size_t top = database_count(db);
    if (top < after->n) top = after->n;
    for (size_t i = 0; i < top; ++i) {
        if (row_is(db, before, i) || row_is(db, after, i)) continue;
        fprintf(stderr, "row %zu holds neither its old nor its new state\n", i);
        return -1;
    }
    return index_matches_rows(db);
}

/** @brief Write a snapshot the way version 8 did and put it in place of the current one. */
static int write_v8(GV_Database *db, const char *path, uint64_t gen)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int rc = db_write_header(f, DIM, database_count(db), 8, gen) || write_u32(f, GV_INDEX_TYPE_IVFDISK) ||
             ivfdisk_save((GV_IVFDiskIndex *)db->hnsw_index, f, 8) || soa_storage_save(db_row_store(db), f, 8) ||
             write_u64(f, 0);
    if (fclose(f) != 0 || rc) return -1;
    f = fopen(path, "rb+");
    if (!f) return -1;
    uint32_t crc = gv_crc32_init();
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) crc = gv_crc32_update_bulk(crc, buf, n);
    rc = fseek(f, 0, SEEK_END) || write_u32(f, gv_crc32_finish(crc));
    return fclose(f) != 0 || rc ? -1 : 0;
}

/** @brief A version 8 snapshot with a log that still carries posting records opens with the same rows. */
static int test_old_snapshot_and_log(void)
{
    ASSERT(fresh("gv_ivfrec_v8") == 0, "dir");
    Model m = {0};
    GV_Database *db = open_db();
    ASSERT(db != NULL, "open");
    for (int s = 0; s < 5; ++s) ASSERT(step(db, &m, s) == 0, "step");
    char v8[700];
    snprintf(v8, sizeof(v8), "%s.v8", g_path);
    ASSERT(db_save(db, NULL) == 0, "save");
    ASSERT(write_v8(db, v8, db->checkpoint_gen) == 0, "write v8");
    float x[DIM];
    size_t id = m.n;
    fill(x, id, 0);
    ASSERT(wal_append_ivfdisk_append(db->wal, 0, id, x, DIM) == 0, "old posting record");
    ASSERT(add_rows(db, &m, 1) == 0, "insert");
    ASSERT(update_row(db, &m, 9) == 0, "update");
    db_close(db);
    ASSERT(rename(v8, g_path) == 0 || (remove(g_path) == 0 && rename(v8, g_path) == 0), "swap");
    for (int pass = 0; pass < 2; ++pass) {
        db = open_db();
        ASSERT(db != NULL, "open old files");
        ASSERT(check_state(db, &m, &m) == 0, "same rows and answers");
        ASSERT(db_save(db, NULL) == 0, "convert");
        db_close(db);
    }
    gv_test_rmrf(g_dir);
    return 0;
}

/** @brief A database that an older build trained and wrote but never saved opens from its log. */
static int test_trained_never_saved(void)
{
    ASSERT(fresh("gv_ivfrec_nosave") == 0, "dir");
    Model m = {0};
    GV_Database *db = open_db();
    ASSERT(db != NULL && train_db(db) == 0, "train");
    ASSERT(add_rows(db, &m, 300) == 0 && update_row(db, &m, 5) == 0 && delete_row(db, &m, 6) == 0, "writes");
    db_close(db);
    db = open_db();
    ASSERT(db != NULL && check_state(db, &m, &m) == 0, "training is in the snapshot");
    db_close(db);
    ASSERT(remove(g_path) == 0, "as an older build left it");
    db = open_db();
    ASSERT(db != NULL, "open without a snapshot");
    ASSERT(check_state(db, &m, &m) == 0, "rows and index recovered");
    ASSERT(add_rows(db, &m, 1) == 0, "still writable");
    db_close(db);
    gv_test_rmrf(g_dir);
    return 0;
}

/** @brief Postings that a crash left without their row, or a row without its postings, are repaired at open. */
static int test_postings_reconciled(void)
{
    ASSERT(fresh("gv_ivfrec_rec") == 0, "dir");
    Model m = {0};
    GV_Database *db = open_db();
    ASSERT(db != NULL && train_db(db) == 0 && add_rows(db, &m, 80) == 0 && db_save(db, NULL) == 0, "setup");
    GV_IVFDiskIndex *ix = (GV_IVFDiskIndex *)db->hnsw_index;
    float x[DIM];
    fill(x, 80, 5);
    ASSERT(ivfdisk_insert(ix, x, DIM, 80) == 0 && ivfdisk_insert(ix, x, DIM, 95) == 0, "postings without rows");
    ASSERT(ivfdisk_delete(ix, 10, NULL) == 0, "row without postings");
    ASSERT(index_matches_rows(db) != 0, "the index is off now");
    db_close(db);
    for (int pass = 0; pass < 2; ++pass) {
        db = open_db();
        ASSERT(db != NULL && check_state(db, &m, &m) == 0, "repaired");
        db_close(db);
    }
    db = open_db();
    ASSERT(db != NULL && add_rows(db, &m, 1) == 0 && check_state(db, &m, &m) == 0, "id of a dropped row is reusable");
    db_close(db);
    gv_test_rmrf(g_dir);
    return 0;
}

/** @brief A flipped byte anywhere in the row sections is refused, and older builds refuse the version. */
static int test_damaged_snapshot(void)
{
    ASSERT(fresh("gv_ivfrec_bad") == 0, "dir");
    Model m = {0};
    GV_Database *db = open_db();
    ASSERT(db != NULL && train_db(db) == 0 && add_rows(db, &m, 200) == 0 && db_save(db, NULL) == 0, "setup");
    db_close(db);
    FILE *f = fopen(g_path, "rb+");
    ASSERT(f != NULL && fseek(f, 0, SEEK_END) == 0, "snapshot");
    long size = ftell(f);
    uint8_t head[8];
    ASSERT(fseek(f, 0, SEEK_SET) == 0 && fread(head, 1, 8, f) == 8 && gv_get_u32(head + 4) == 9, "paged version");
    for (long at = 100; at < size; at += size / 9) {
        ASSERT(fseek(f, at, SEEK_SET) == 0, "seek");
        int c = fgetc(f);
        ASSERT(c != EOF && fseek(f, at, SEEK_SET) == 0 && fputc(c ^ 0x40, f) != EOF && fflush(f) == 0, "flip");
        db = open_db();
        ASSERT(db == NULL, "damage refused");
        ASSERT(fseek(f, at, SEEK_SET) == 0 && fputc(c, f) != EOF && fflush(f) == 0, "restore");
    }
    fclose(f);
    db = open_db();
    ASSERT(db != NULL && check_state(db, &m, &m) == 0, "intact again");
    db_close(db);
    gv_test_rmrf(g_dir);
    return 0;
}

/** @brief 0 when result @p r carries its row's vector and that vector's distance to @p q. */
static int row_is_at(GV_Database *db, const GV_SearchResult *r, const float *q)
{
    float x[DIM];
    double d2 = 0;
    if (db_get_vector_copy(db, r->id, x, DIM, NULL) != 0 || memcmp(x, r->vector->data, sizeof(x)) != 0) return -1;
    for (size_t d = 0; d < DIM; ++d) d2 += (double)(q[d] - x[d]) * (q[d] - x[d]);
    return fabs(sqrt(d2) - r->distance) < 1e-3 ? 0 : -1;
}

/** @brief The same calls on an IVFDISK and a FLAT database give the same answers, before and after reopening. */
static int test_same_as_flat(void)
{
    ASSERT(fresh("gv_ivfrec_flat") == 0, "dir");
    char flat_path[700], json[2][700], bak[700], restored[700];
    snprintf(flat_path, sizeof(flat_path), "%s/flat.db", g_dir);
    snprintf(json[0], sizeof(json[0]), "%s/a.json", g_dir);
    snprintf(json[1], sizeof(json[1]), "%s/b.json", g_dir);
    snprintf(bak, sizeof(bak), "%s/t.bak", g_dir);
    snprintf(restored, sizeof(restored), "%s/r.db", g_dir);
    GV_Database *db[2] = { open_db(), db_open(flat_path, DIM, GV_INDEX_TYPE_FLAT) };
    ASSERT(db[0] && db[1] && train_db(db[0]) == 0, "open");
    enum { N = 1200 };
    float x[DIM];
    for (size_t i = 0; i < N; ++i) {
        fill(x, i, 0);
        const char *key = "g", *val = i % 10 == 0 ? "a" : "b";
        for (int k = 0; k < 2; ++k) ASSERT(db_add_vector_with_metadata(db[k], x, DIM, key, val) == 0, "insert");
    }
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < 40; ++i) {
            size_t id = (i * 29 + (size_t)pass * 7) % N;
            if (database_is_deleted(db[0], id) == 1) continue;
            fill(x, id, (unsigned)pass + 2);
            for (int k = 0; k < 2; ++k)
                ASSERT((i % 4 == 0 ? db_delete_vector_by_index(db[k], id) : db_update_vector(db[k], id, x, DIM)) == 0, "write");
        }
        size_t want = 0, hit = 0;
        for (size_t q = 0; q < 10; ++q) {
            fill(x, q * 97, 1);
            GV_SearchResult a[N], b[N];
            for (int kind = 0; kind < 2; ++kind) {
                int n[2];
                GV_SearchResult *r[2] = { a, b };
                memset(a, 0, sizeof(a));
                memset(b, 0, sizeof(b));
                for (int k = 0; k < 2; ++k)
                    n[k] = kind == 0 ? db_search(db[k], x, 10, r[k], GV_DISTANCE_EUCLIDEAN)
                                     : db_search_filtered(db[k], x, 10, r[k], GV_DISTANCE_EUCLIDEAN, "g", "a");
                ASSERT(n[0] == n[1] && n[0] >= 0, "same number of results");
                for (int i = 0, j = 0; i < n[1]; ++i, ++want) {
                    ASSERT(a[i].vector && a[i].vector->data && row_is_at(db[0], &a[i], x) == 0, "true distance and vector");
                    ASSERT(kind == 0 || a[i].id % 10 == 0, "filter honoured");
                    if (j < n[0] && fabsf(a[j].distance - b[i].distance) < 1e-3f) {
                        ++j;
                        ++hit;
                    }
                }
                gv_search_results_free(a, (size_t)n[0]);
                gv_search_results_free(b, (size_t)n[1]);
            }
        }
        ASSERT(want == 200 && hit >= 194, "same nearest rows but for the code's rare misses");
        for (size_t i = 0; i < N; ++i) {
            float g[2][DIM];
            int rc0 = db_get_vector_copy(db[0], i, g[0], DIM, NULL), rc1 = db_get_vector_copy(db[1], i, g[1], DIM, NULL);
            ASSERT(rc0 == rc1 && (rc0 != 0 || memcmp(g[0], g[1], sizeof(g[0])) == 0), "same vector");
        }
        ASSERT(db_export_json(db[0], json[0]) == db_export_json(db[1], json[1]), "same export");
        if (pass == 0) {
            GV_BackupResult *res = backup_create(db[0], bak, NULL, NULL, NULL);
            ASSERT(res && res->success, "backup");
            backup_result_free(res);
            res = backup_restore(bak, restored, NULL, NULL, NULL);
            ASSERT(res && res->success, "restore");
            backup_result_free(res);
            GV_Database *r = db_open(restored, DIM, GV_INDEX_TYPE_IVFDISK);
            ASSERT(r != NULL && database_live_count(r) == database_live_count(db[0]), "restored rows");
            ASSERT(index_matches_rows(r) == 0, "restored index");
            db_close(r);
        }
        if (pass == 1) for (int k = 0; k < 2; ++k) ASSERT(db_save(db[k], NULL) == 0, "save");
        ASSERT(index_matches_rows(db[0]) == 0, "index matches the rows");
        db_close(db[0]);
        db_close(db[1]);
        if (pass == 1) {
            GV_Database *mm = db_open_mmap(g_path, DIM, GV_INDEX_TYPE_IVFDISK);
            ASSERT(mm != NULL && index_matches_rows(mm) == 0, "read-only open");
            db_close(mm);
            FILE *f = fopen(g_path, "rb");
            char *blob = (char *)malloc(1u << 22);
            size_t len = f && blob ? fread(blob, 1, 1u << 22, f) : 0;
            if (f) fclose(f);
            char dir[700];
            snprintf(dir, sizeof(dir), "%s.ivfdisk", g_path);
            mm = db_open_from_memory_ivfdisk(blob, len, DIM, dir);
            free(blob);
            ASSERT(mm != NULL && index_matches_rows(mm) == 0, "open from memory");
            fill(x, 1, 6);
            ASSERT(database_is_deleted(mm, 1) == 0 && soa_storage_update_data(db_row_store(mm), 1, x) == 0 &&
                   memcmp(database_get_vector(mm, 1), x, sizeof(x)) == 0, "rows on the heap can be changed");
            db_close(mm);
        }
        db[0] = open_db();
        db[1] = db_open(flat_path, DIM, GV_INDEX_TYPE_FLAT);
        ASSERT(db[0] && db[1], "reopen");
    }
    db_close(db[0]);
    db_close(db[1]);
    gv_test_rmrf(g_dir);
    return 0;
}

#ifndef _WIN32

static int g_kill_at;
static int g_calls;

#ifdef __linux__
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>

/** @brief Count a file call and die in front of the chosen one. */
static void crash_point(void)
{
    if (g_kill_at > 0 && ++g_calls == g_kill_at) (void)kill(getpid(), SIGKILL);
}

/** Bytes of the log that survive a power loss, tracked while @c ino names it. */
typedef struct {
    ino_t ino;
    off_t synced;
} LogTail;
static LogTail *g_tail;

static int g_disk_full;

/** @brief 1 when the disk is full and @p fd is a posting file. */
static int refused(int fd)
{
    char link[64], name[900];
    if (!g_disk_full) return 0;
    snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    ssize_t len = readlink(link, name, sizeof(name) - 1);
    name[len > 0 ? len : 0] = '\0';
    if (strstr(name, ".ivfdisk/") == NULL || strstr(name, "/rows.tmp") != NULL) return 0;
    g_disk_full++;
    errno = ENOSPC;
    return 1;
}

static int note_sync(int fd)
{
    struct stat st;
    crash_point();
    if (refused(fd)) return -1;
    if (g_tail && fstat(fd, &st) == 0 && st.st_ino == g_tail->ino) g_tail->synced = st.st_size;
    return 0;
}

int fsync(int fd) { return note_sync(fd); }
int fdatasync(int fd) { return note_sync(fd); }
int rename(const char *a, const char *b) { crash_point(); return renameat(AT_FDCWD, a, AT_FDCWD, b); }
int ftruncate(int fd, off_t n) { crash_point(); return (int)syscall(SYS_ftruncate, fd, n); }
ssize_t pwrite(int fd, const void *p, size_t n, off_t at) { crash_point(); return syscall(SYS_pwrite64, fd, p, n, at); }
int fflush(FILE *f)
{
    static int (*real)(FILE *);
    if (!real) *(void **)&real = dlsym(RTLD_NEXT, "fflush");
    crash_point();
    return f != NULL && refused(fileno(f)) ? EOF : real(f);
}
#endif

typedef struct {
    int done;
    int calls;
} Shared;

/** @brief Run the workload in a child that dies in front of file call @p at; 1 when it was killed. */
static int run_child(Shared *sh, int at, useconds_t after)
{
    sh->done = 0;
    pid_t pid = fork();
    if (pid == 0) {
        Model m = {0};
        g_kill_at = at;
        GV_Database *db = open_db();
        for (int s = 0; s < STEPS; ++s) {
            if (!db || step(db, &m, s) != 0) _exit(3);
            __atomic_store_n(&sh->done, s + 1, __ATOMIC_SEQ_CST);
        }
        db_close(db);
        sh->calls = g_calls;
        _exit(0);
    }
    if (after) {
        usleep(after);
        (void)kill(pid, SIGKILL);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(st) && WEXITSTATUS(st) != 0) return -1;
    return WIFSIGNALED(st);
}

/** @brief After a kill, every acknowledged step is there and the one in flight is all, part or none. */
static int check_after_kill(const Shared *sh)
{
    Model before = {0};
    int s = 0;
    for (; s < sh->done; ++s) (void)step(NULL, &before, s);
    Model after = before;
    if (s < STEPS) (void)step(NULL, &after, s);
    for (int pass = 0; pass < 2; ++pass) {
        GV_Database *db = open_db();
        ASSERT(db != NULL, "opens after the kill");
        if (check_state(db, &before, &after) != 0) {
            db_close(db);
            return -1;
        }
        db_close(db);
    }
    GV_Database *db = open_db();
    ASSERT(db != NULL, "open again");
    if (sh->done == 0) ASSERT(ivfdisk_is_trained((GV_IVFDiskIndex *)db->hnsw_index) || train_db(db) == 0, "train");
    float x[DIM];
    size_t id = database_count(db);
    fill(x, id, 0);
    ASSERT(db_add_vector(db, x, DIM) == 0 && index_matches_rows(db) == 0, "writes go on");
    db_close(db);
    return 0;
}

#ifdef __linux__
/** @brief Rows of a batch that failed on a full disk do not come back after a crash. */
static int test_failed_batch_stays_failed(void)
{
    ASSERT(fresh("gv_ivfrec_full") == 0, "dir");
    Model m = {0};
    pid_t pid = fork();
    if (pid == 0) {
        GV_Database *db = open_db();
        if (!db || train_db(db) != 0 || add_rows(db, &m, 60) != 0) _exit(3);
        g_disk_full = 1;
        Model lost = m;
        if (add_rows(db, &lost, 20) == 0) _exit(4);
        if (g_disk_full == 1) _exit(5);
        g_disk_full = 0;
        _exit(delete_row(db, &m, 5) == 0 ? 0 : 6);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0, "the batch fails, the delete after it does not");
    for (int pass = 0; pass < 2; ++pass) {
        GV_Database *db = open_db();
        ASSERT(db != NULL, "open");
        size_t live = 0;
        for (size_t i = 0; i < database_count(db); ++i) live += database_is_deleted(db, i) == 0;
        if (live != 59) fprintf(stderr, "  %zu live rows\n", live);
        ASSERT(live == 59 && index_matches_rows(db) == 0, "only the acknowledged rows");
        db_close(db);
    }
    gv_test_rmrf(g_dir);
    return 0;
}

/** @brief With group commit, losing the unsynced end of the log must not leave postings newer than their rows. */
static int test_group_commit_power_loss(void)
{
    ASSERT(fresh("gv_ivfrec_power") == 0, "dir");
    Model m = {0};
    GV_Database *db = open_db();
    ASSERT(db != NULL && train_db(db) == 0 && add_rows(db, &m, 80) == 0 && db_save(db, NULL) == 0, "setup");
    db_close(db);
    LogTail *tail = (LogTail *)mmap(NULL, sizeof(*tail), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    ASSERT(tail != MAP_FAILED, "shared page");
    char wal[700];
    snprintf(wal, sizeof(wal), "%s.wal", g_path);
    Model after = m;
    pid_t pid = fork();
    if (pid == 0) {
        struct stat st;
        db = open_db();
        if (!db || stat(wal, &st) != 0) _exit(3);
        tail->ino = st.st_ino;
        tail->synced = st.st_size;
        g_tail = tail;
        db_set_bulk_load(db, 1);
        for (size_t id = 3; id < 60; id += 7) if (update_row(db, &m, id) != 0) _exit(3);
        if (delete_row(db, &m, 5) != 0 || add_rows(db, &m, 1) != 0) _exit(3);
        _exit(0);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0, "writes");
    for (size_t id = 3; id < 60; id += 7) (void)update_row(NULL, &after, id);
    (void)delete_row(NULL, &after, 5);
    (void)add_rows(NULL, &after, 1);
    ASSERT(truncate(wal, tail->synced) == 0, "lose the unsynced end of the log");
    for (int pass = 0; pass < 2; ++pass) {
        db = open_db();
        ASSERT(db != NULL && check_state(db, &m, &after) == 0, "rows and postings agree");
        db_close(db);
    }
    munmap(tail, sizeof(*tail));
    gv_test_rmrf(g_dir);
    return 0;
}
#endif

/** @brief Kill the process in front of every flush, write, sync, truncate and rename of a mixed workload (Linux), and at moments spread over it. */
static int test_kill_anywhere(void)
{
    Shared *sh = (Shared *)mmap(NULL, sizeof(*sh), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    ASSERT(sh != MAP_FAILED, "shared page");
    int killed = 0;
#ifdef __linux__
    for (int at = 1;; ++at) {
        ASSERT(fresh("gv_ivfrec_kill") == 0, "dir");
        int rc = run_child(sh, at, 0);
        ASSERT(rc >= 0, "workload runs until it is killed");
        if (check_after_kill(sh) != 0) {
            fprintf(stderr, "killed in front of file call %d, %d steps acknowledged\n", at, sh->done);
            return -1;
        }
        gv_test_rmrf(g_dir);
        if (rc == 0) break;
        killed++;
    }
    fprintf(stderr, "  killed in front of %d file calls\n", killed);
    ASSERT(killed > 40, "the fault points were reached");
    killed = 0;
#endif
    ASSERT(fresh("gv_ivfrec_time") == 0, "dir");
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    ASSERT(run_child(sh, 0, 0) == 0, "whole workload");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ASSERT(check_after_kill(sh) == 0, "state after the whole workload");
    gv_test_rmrf(g_dir);
    double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
    if (us > 500000.0) us = 500000.0;
    for (int i = 0; i < 60; ++i) {
        ASSERT(fresh("gv_ivfrec_time") == 0, "dir");
        int rc = run_child(sh, 0, (useconds_t)(us * (i + 1) / 60.0) + 1);
        ASSERT(rc >= 0, "workload");
        killed += rc;
        if (check_after_kill(sh) != 0) {
            fprintf(stderr, "killed after %d acknowledged steps\n", sh->done);
            return -1;
        }
        gv_test_rmrf(g_dir);
    }
    fprintf(stderr, "  killed at %d moments\n", killed);
    ASSERT(killed > 0, "some runs were killed");
    munmap(sh, sizeof(*sh));
    return 0;
}
#endif

/** @brief Vectors live in files, not on the heap; snapshot rows can be changed and stay exact. */
static int test_rows_in_file(void)
{
#ifndef _WIN32
    enum { BIG = 256, ROWS = 6000 };
    ASSERT(fresh("gv_ivfrec_file") == 0, "dir");
    float *rows = (float *)malloc((size_t)ROWS * BIG * sizeof(float)), x[BIG];
    ASSERT(rows != NULL, "rows");
    for (size_t i = 0; i < (size_t)ROWS * BIG; ++i) rows[i] = value(i / BIG, 0, i % BIG);
    GV_IVFDiskConfig c;
    ivfdisk_config_init(&c);
    c.nlist = 16;
    c.nprobe = 16;
    c.use_sq8 = 1;
    GV_Database *db = db_open_with_ivfdisk_config(g_path, BIG, GV_INDEX_TYPE_IVFDISK, &c);
    ASSERT(db != NULL && soa_storage_file_backed(db_row_store(db)), "row file in use");
    ASSERT(db_ivfdisk_train(db, rows, 1000, BIG) == 0 && db_add_vectors(db, rows, ROWS, BIG) == 0, "load");
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t i = (size_t)pass; i < ROWS; i += 97) {
            for (size_t d = 0; d < BIG; ++d) rows[i * BIG + d] = value(i, (unsigned)pass + 1, d);
            const float *held = database_get_vector(db, i);
            ASSERT(db_update_vector(db, i, rows + i * BIG, BIG) == 0, "update");
            ASSERT(held && memcmp(held, rows + i * BIG, sizeof(x)) == 0, "a held pointer stays valid");
        }
        for (size_t i = 0; i < ROWS; ++i) {
            const float *v = database_get_vector(db, i);
            ASSERT(v && memcmp(v, rows + i * BIG, sizeof(x)) == 0, "exact vector, mapped");
            ASSERT(soa_storage_read_rows(db_row_store(db), i, 1, x) == 0 && memcmp(x, rows + i * BIG, sizeof(x)) == 0,
                   "exact vector, read");
        }
        if (pass == 1) ASSERT(db_save(db, NULL) == 0, "save over the mapped snapshot");
        db_close(db);
        db = db_open_with_ivfdisk_config(g_path, BIG, GV_INDEX_TYPE_IVFDISK, &c);
        ASSERT(db != NULL, "reopen");
        ASSERT(database_count(db) == ROWS, "all rows");
    }
    db_close(db);
    free(rows);
    gv_test_rmrf(g_dir);
#endif
    return 0;
}

int main(void)
{
    struct { const char *name; int (*fn)(void); } tests[] = {
#ifndef _WIN32
        { "kill anywhere", test_kill_anywhere },
#endif
#ifdef __linux__
        { "failed batch stays failed", test_failed_batch_stays_failed },
        { "group commit power loss", test_group_commit_power_loss },
#endif
        { "old snapshot and log", test_old_snapshot_and_log },
        { "trained but never saved", test_trained_never_saved },
        { "postings reconciled", test_postings_reconciled },
        { "damaged snapshot", test_damaged_snapshot },
        { "same as flat", test_same_as_flat },
        { "rows in a file", test_rows_in_file },
    };
    int failed = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        int rc = tests[i].fn();
        printf("%s %s\n", rc == 0 ? "ok  " : "FAIL", tests[i].name);
        failed += rc != 0;
    }
    return failed ? 1 : 0;
}
