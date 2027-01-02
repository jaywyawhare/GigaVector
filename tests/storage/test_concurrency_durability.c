#ifdef __linux__
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#include "storage/database.h"
#include "storage/transaction.h"
#include "storage/db_internal.h"
#include "admin/cdc.h"
#include "api/grpc.h"
#include "api/server.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while (0)

#define DIM 4u
#define N_PLAIN_THREADS 4
#define PLAIN_PER_THREAD 50
#define N_TXN_THREADS 2
#define TXN_PER_THREAD 10
#define N_READ_THREADS 4
#define READS_PER_THREAD 64
#define N_SEED 4

typedef struct { GV_Database *db; int tid; int ok; } Arg;

static void mkvec(float *v, int tid, int i) {
    v[0] = (float)(tid * 1000 + i);
    v[1] = (float)tid;
    v[2] = (float)i;
    v[3] = 1.0f;
}

static void *plain_writer(void *p) {
    Arg *a = (Arg *)p;
    a->ok = 0;
    for (int i = 0; i < PLAIN_PER_THREAD; i++) {
        float v[DIM];
        mkvec(v, a->tid, i);
        if (db_add_vector(a->db, v, DIM) != 0) { a->ok = -1; return NULL; }
    }
    return NULL;
}

static void *txn_writer(void *p) {
    Arg *a = (Arg *)p;
    a->ok = 0;
    for (int t = 0; t < TXN_PER_THREAD; t++) {
        GV_DBTxn *tx = db_begin(a->db);
        if (!tx) { a->ok = -1; return NULL; }
        float v0[DIM], v1[DIM];
        mkvec(v0, a->tid, t * 2);
        mkvec(v1, a->tid, t * 2 + 1);
        if (db_txn_add_vector(tx, v0, DIM) != 0 || db_txn_add_vector(tx, v1, DIM) != 0) {
            db_rollback(tx); a->ok = -1; return NULL;
        }
        if (db_commit(tx) != GV_TXN_OK) { a->ok = -1; return NULL; }
    }
    return NULL;
}

static void *reader(void *p) {
    Arg *a = (Arg *)p;
    a->ok = 0;
    for (int i = 0; i < READS_PER_THREAD; i++) {
        float q[DIM] = {(float)i, 0, 0, 1.0f};
        GV_SearchResult res[5];
        int n = db_search(a->db, q, 5, res, GV_DISTANCE_EUCLIDEAN);
        for (int j = 0; j < n; j++) {
            if (!(res[j].distance >= 0.0f) || res[j].distance != res[j].distance) a->ok = -1;
        }
        gv_search_results_free(res, (size_t)(n > 0 ? n : 0));
    }
    return NULL;
}

static int test_concurrent_durability(void) {
    char db_path[256], wal_path[512];
    ASSERT(gv_test_make_temp_path(db_path, sizeof(db_path), "gv_conc_dur", ".bin") == 0, "db path");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", db_path);
    remove(db_path); remove(wal_path);

    GV_Database *db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open db");
    ASSERT(db_set_wal(db, wal_path) == 0, "enable wal");

    for (int i = 0; i < N_SEED; i++) {
        float v[DIM]; mkvec(v, 999, i);
        { int _r = db_add_vector(db, v, DIM); (void)_r; }
    }

    pthread_t pt[N_PLAIN_THREADS], tt[N_TXN_THREADS], rt[N_READ_THREADS];
    Arg pa[N_PLAIN_THREADS], ta[N_TXN_THREADS], ra[N_READ_THREADS];

    for (int i = 0; i < N_PLAIN_THREADS; i++) { pa[i].db = db; pa[i].tid = i; pthread_create(&pt[i], NULL, plain_writer, &pa[i]); }
    for (int i = 0; i < N_TXN_THREADS; i++)   { ta[i].db = db; ta[i].tid = 100 + i; pthread_create(&tt[i], NULL, txn_writer, &ta[i]); }
    for (int i = 0; i < N_READ_THREADS; i++)  { ra[i].db = db; ra[i].tid = i; pthread_create(&rt[i], NULL, reader, &ra[i]); }

    for (int i = 0; i < N_PLAIN_THREADS; i++) pthread_join(pt[i], NULL);
    for (int i = 0; i < N_TXN_THREADS; i++)   pthread_join(tt[i], NULL);
    for (int i = 0; i < N_READ_THREADS; i++)  pthread_join(rt[i], NULL);

    for (int i = 0; i < N_PLAIN_THREADS; i++) ASSERT(pa[i].ok == 0, "plain writer ok");
    for (int i = 0; i < N_TXN_THREADS; i++)   ASSERT(ta[i].ok == 0, "txn writer ok");
    for (int i = 0; i < N_READ_THREADS; i++)  ASSERT(ra[i].ok == 0, "reader saw only valid results");

    size_t expected = (size_t)N_SEED
                    + (size_t)N_PLAIN_THREADS * PLAIN_PER_THREAD
                    + (size_t)N_TXN_THREADS * TXN_PER_THREAD * 2;
    ASSERT(database_count(db) == expected, "all concurrent writes accounted for");

    db_close(db);
    GV_Database *db2 = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "reopen db");
    ASSERT(database_count(db2) == expected, "WAL replay reconstructs every committed write");

    float probe[DIM]; mkvec(probe, 0, 0);
    GV_SearchResult r[1];
    int n = db_search(db2, probe, 1, r, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1 && r[0].distance == 0.0f, "a known vector survives recovery exactly");
    gv_search_results_free(r, (size_t)(n > 0 ? n : 0));

    db_close(db2);
    remove(db_path); remove(wal_path);
    return 0;
}

static int g_ckpt_stop = 0;

static void *checkpoint_thread(void *p) {
    Arg *a = (Arg *)p;
    a->ok = 0;
    while (!__atomic_load_n(&g_ckpt_stop, __ATOMIC_SEQ_CST)) {
        int rc = db_wal_checkpoint(a->db);
        if (rc != 0) { a->ok = -1; return NULL; }
        struct timespec ts = {0, 2 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    return NULL;
}

static int test_checkpoint_races_writes(void) {
    char db_path[256], wal_path[512];
    ASSERT(gv_test_make_temp_path(db_path, sizeof(db_path), "gv_ckpt_race", ".bin") == 0, "db path");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", db_path);
    remove(db_path); remove(wal_path);

    GV_Database *db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open db");
    ASSERT(db_set_wal(db, wal_path) == 0, "enable wal");

    __atomic_store_n(&g_ckpt_stop, 0, __ATOMIC_SEQ_CST);
    pthread_t pt[N_PLAIN_THREADS], ck;
    Arg pa[N_PLAIN_THREADS], ca;
    for (int i = 0; i < N_PLAIN_THREADS; i++) { pa[i].db = db; pa[i].tid = i; pthread_create(&pt[i], NULL, plain_writer, &pa[i]); }
    ca.db = db; ca.tid = -1; pthread_create(&ck, NULL, checkpoint_thread, &ca);

    for (int i = 0; i < N_PLAIN_THREADS; i++) pthread_join(pt[i], NULL);
    __atomic_store_n(&g_ckpt_stop, 1, __ATOMIC_SEQ_CST);
    pthread_join(ck, NULL);

    for (int i = 0; i < N_PLAIN_THREADS; i++) ASSERT(pa[i].ok == 0, "writer ok under concurrent checkpoints");
    ASSERT(ca.ok == 0, "checkpoint thread ok");

    size_t expected = (size_t)N_PLAIN_THREADS * PLAIN_PER_THREAD;
    ASSERT(database_count(db) == expected, "all inserts present with checkpoints racing");

    db_close(db);
    GV_Database *db2 = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "reopen db");
    ASSERT(database_count(db2) == expected, "no acked write lost across checkpoint+recovery");
    db_close(db2);
    remove(db_path); remove(wal_path);
    return 0;
}

static int g_switch_stop = 0;

static void *switching_writer(void *p) {
    Arg *a = (Arg *)p;
    a->ok = 0;
    for (int i = 0; !__atomic_load_n(&g_switch_stop, __ATOMIC_SEQ_CST); i++) {
        float v[DIM];
        mkvec(v, a->tid, i);
        if (db_add_vector(a->db, v, DIM) != 0) a->ok = -1;
        GV_DBTxn *t = db_begin(a->db);
        if (t == NULL || db_txn_add_vector(t, v, DIM) != 0 || db_txn_delete(t, (size_t)(a->tid * 8 + i % 8)) != 0 ||
            db_commit(t) == -1) a->ok = -1;
    }
    return NULL;
}

/** @brief Writers keep syncing logs that db_set_wal() closes, replaces and reopens under them. */
static int test_log_switched_under_writers(void) {
    char db_path[256], path[2][512];
    ASSERT(gv_test_make_temp_path(db_path, sizeof(db_path), "gv_switch", ".bin") == 0, "db path");
    for (int i = 0; i < 2; i++) snprintf(path[i], sizeof(path[i]), "%s.log%d", db_path, i);
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL && db_set_wal(db, path[0]) == 0, "open");
    pthread_t th[N_PLAIN_THREADS];
    Arg a[N_PLAIN_THREADS];
    for (int i = 0; i < N_PLAIN_THREADS; i++) {
        a[i] = (Arg){ db, i, 0 };
        pthread_create(&th[i], NULL, switching_writer, &a[i]);
    }
    for (int i = 0; i < 60; i++) {
        ASSERT(db_set_wal(db, i % 3 == 2 ? NULL : path[i % 2]) == 0, "switch the log");
        ASSERT(db_set_wal_sync_period_ms(db, i % 5 == 4 ? 1 : 0) == 0, "switch the sync period");
        struct timespec ts = {0, 2 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    __atomic_store_n(&g_switch_stop, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < N_PLAIN_THREADS; i++) {
        pthread_join(th[i], NULL);
        ASSERT(a[i].ok == 0, "every write succeeded while the log changed");
    }
    db_close(db);
    for (int i = 0; i < 2; i++) remove(path[i]);
    return 0;
}

#ifdef __linux__
static pthread_mutex_t g_disk = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_disk_cond = PTHREAD_COND_INITIALIZER;
static int g_hold, g_held, g_refuse, g_syncs;
static long g_slow_ms;

/** @brief Count a log flush; it can be held, slowed down or refused. */
int fdatasync(int fd) {
    pthread_mutex_lock(&g_disk);
    g_syncs++;
    while (g_hold) {
        g_held++;
        pthread_cond_broadcast(&g_disk_cond);
        pthread_cond_wait(&g_disk_cond, &g_disk);
        g_held--;
    }
    int refuse = g_refuse;
    struct timespec ts = {0, g_slow_ms * 1000 * 1000};
    pthread_mutex_unlock(&g_disk);
    nanosleep(&ts, NULL);
    if (refuse) {
        errno = EIO;
        return -1;
    }
    return (int)syscall(SYS_fdatasync, fd);
}

static void disk_set(int hold, int refuse, long slow_ms) {
    pthread_mutex_lock(&g_disk);
    g_hold = hold;
    g_refuse = refuse;
    g_slow_ms = slow_ms;
    g_syncs = 0;
    pthread_cond_broadcast(&g_disk_cond);
    pthread_mutex_unlock(&g_disk);
}

static void disk_wait_held(void) {
    pthread_mutex_lock(&g_disk);
    while (g_held == 0) pthread_cond_wait(&g_disk_cond, &g_disk);
    pthread_mutex_unlock(&g_disk);
}

static void nap_ms(long ms) {
    struct timespec ts = {ms / 1000, ms % 1000 * 1000 * 1000};
    nanosleep(&ts, NULL);
}

static GV_Database *open_logged(char *path, size_t size, GV_IndexType type) {
    if (gv_test_make_temp_path(path, size, "gv_group", ".bin") != 0) return NULL;
    return db_open(path, DIM, type);
}

static void close_logged(GV_Database *db, const char *path) {
    char wal[512];
    db_close(db);
    snprintf(wal, sizeof(wal), "%s.wal", path);
    remove(path);
    remove(wal);
}

static int g_closed;
static void *close_log(void *p) {
    Arg *a = (Arg *)p;
    a->ok = db_set_wal(a->db, NULL);
    __atomic_store_n(&g_closed, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

static void *one_insert(void *p) {
    Arg *a = (Arg *)p;
    float v[DIM];
    mkvec(v, a->tid, 0);
    a->ok = db_add_vector(a->db, v, DIM);
    return NULL;
}

/** @brief A log is not taken away from a writer that is syncing it. */
static int test_log_outlives_its_flush(void) {
    char path[256];
    GV_Database *db = open_logged(path, sizeof(path), GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    pthread_t w, c;
    Arg wa = {db, 1, -1}, ca = {db, 0, -1};
    disk_set(1, 0, 0);
    pthread_create(&w, NULL, one_insert, &wa);
    disk_wait_held();
    pthread_create(&c, NULL, close_log, &ca);
    nap_ms(100);
    int early = __atomic_load_n(&g_closed, __ATOMIC_SEQ_CST);
    disk_set(0, 0, 0);
    pthread_join(w, NULL);
    pthread_join(c, NULL);
    ASSERT(!early, "the log stays open while a flush runs on it");
    ASSERT(wa.ok == 0 && ca.ok == 0, "both calls succeed");
    close_logged(db, path);
    return 0;
}

#define GROUP_THREADS 16
#define GROUP_WRITES 8
typedef struct { GV_Database *db; int kind; int tid; int bad; } GroupArg;

static int group_write(GV_Database *db, int kind, int tid, int i) {
    float v[DIM];
    mkvec(v, tid, i);
    if (kind == 1) {
        uint32_t at[1] = {(uint32_t)i % DIM};
        return db_add_sparse_vector(db, at, v, 1, DIM, NULL, NULL);
    }
    GV_DBTxn *t = db_begin(db);
    if (t == NULL || db_txn_add_vector(t, v, DIM) != 0) return -1;
    if (i > 0 && db_txn_delete(t, (size_t)tid) != 0) return -1;
    return db_commit(t);
}

static void *group_writer(void *p) {
    GroupArg *a = (GroupArg *)p;
    for (int i = 0; i < GROUP_WRITES; i++) a->bad += group_write(a->db, a->kind, a->tid, i) != 0;
    return NULL;
}

/** @brief Concurrent transactions and sparse inserts share flushes, and a lone commit takes one. */
static int test_commits_share_flushes(void) {
    for (int kind = 0; kind < 2; kind++) {
        char path[256];
        GV_Database *db = open_logged(path, sizeof(path), kind == 1 ? GV_INDEX_TYPE_SPARSE : GV_INDEX_TYPE_FLAT);
        ASSERT(db != NULL, "open");
        disk_set(0, 0, 0);
        for (int i = 0; i < GROUP_THREADS; i++) ASSERT(group_write(db, kind, i, 0) == 0, "lone write");
        ASSERT(g_syncs == GROUP_THREADS, "a lone write takes one flush");
        disk_set(0, 0, 0);
        ASSERT(group_write(db, kind, 0, 1) == 0 && g_syncs == 1, "a commit with a delete takes one flush");
        disk_set(0, 0, 10);
        pthread_t th[GROUP_THREADS];
        GroupArg a[GROUP_THREADS];
        for (int i = 0; i < GROUP_THREADS; i++) {
            a[i] = (GroupArg){ db, kind, i, 0 };
            pthread_create(&th[i], NULL, group_writer, &a[i]);
        }
        for (int i = 0; i < GROUP_THREADS; i++) {
            pthread_join(th[i], NULL);
            ASSERT(a[i].bad == 0, "every write succeeded");
        }
        ASSERT(g_syncs <= GROUP_THREADS * GROUP_WRITES / 3, "concurrent writers share flushes");
        disk_set(0, 0, 0);
        close_logged(db, path);
    }
    return 0;
}

static int g_events;
static void count_event(const GV_CDCEvent *e, void *ctx) {
    (void)e;
    (void)ctx;
    __atomic_add_fetch(&g_events, 1, __ATOMIC_SEQ_CST);
}

static void *one_commit(void *p) {
    Arg *a = (Arg *)p;
    float v[DIM];
    mkvec(v, a->tid, 0);
    GV_DBTxn *t = db_begin(a->db);
    if (t != NULL && db_txn_add_vector(t, v, DIM) == 0 && db_txn_delete(t, (size_t)a->tid) == 0) a->ok = db_commit(t);
    return NULL;
}

/** @brief A refused flush fails every writer it covered, publishes nothing and takes the transactions back. */
static int test_refused_flush(void) {
    char path[256];
    GV_Database *db = open_logged(path, sizeof(path), GV_INDEX_TYPE_FLAT);
    GV_CDCConfig cc;
    cdc_config_init(&cc);
    GV_CDCStream *cdc = cdc_create(&cc);
    ASSERT(db != NULL && cdc != NULL && cdc_subscribe(cdc, GV_CDC_ALL, count_event, NULL) >= 0, "open");
    db_set_cdc_stream(db, cdc);
    disk_set(0, 0, 0);
    for (int i = 0; i < GROUP_THREADS; i++) ASSERT(group_write(db, 0, i, 0) == 0, "seed");
    int before = __atomic_load_n(&g_events, __ATOMIC_SEQ_CST);
    pthread_t th[GROUP_THREADS];
    Arg a[GROUP_THREADS];
    disk_set(1, 1, 0);
    for (int i = 0; i < GROUP_THREADS; i++) {
        a[i] = (Arg){ db, i, 1 };
        pthread_create(&th[i], NULL, i % 2 ? one_insert : one_commit, &a[i]);
    }
    disk_wait_held();
    nap_ms(50);
    disk_set(0, 1, 0);
    for (int i = 0; i < GROUP_THREADS; i++) {
        pthread_join(th[i], NULL);
        ASSERT(a[i].ok == -1, "a writer whose flush failed hears of it");
    }
    ASSERT(__atomic_load_n(&g_events, __ATOMIC_SEQ_CST) == before, "no event for a row that is not durable");
    ASSERT(db->soa_storage->version_deleted == 0, "the deletes of failed transactions are taken back");
    for (size_t i = 0; i < GROUP_THREADS; i++) ASSERT(soa_storage_is_deleted(db->soa_storage, i) == 0, "rows are back");
    ASSERT(db->txn_active_count == 0, "no transaction is left behind");
    ASSERT(db_wal_failed(db), "the log refuses writes");
    disk_set(0, 0, 0);
    ASSERT(db_save(db, NULL) == 0 && group_write(db, 0, 1, 0) == 0, "a checkpoint heals the log");
    db_set_cdc_stream(db, NULL);
    close_logged(db, path);
    cdc_destroy(cdc);
    return 0;
}

static int dial(uint16_t port) {
    struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct timeval tv = {20, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    return connect(fd, (struct sockaddr *)&to, sizeof(to)) == 0 ? fd : -1;
}

/** @brief Send one insert over REST or the binary protocol. */
static int ask_insert(int fd, int rest) {
    static const char body[] = "{\"data\":[1,2,3,4]}";
    unsigned char m[13 + DIM * 4] = {0, 0, 0, 5 + 4 + DIM * 4, GV_MSG_ADD_VECTOR, 0, 0, 0, 7, 0, 0, 0, DIM, 0x3f, 0x80};
    char http[256];
    int n = snprintf(http, sizeof(http), "POST /vectors HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\n\r\n%s", sizeof(body) - 1, body);
    return rest ? send(fd, http, (size_t)n, 0) == n : send(fd, m, sizeof(m), 0) == (ssize_t)sizeof(m);
}

/** @brief 1 when the server answered with success, 0 with an error, -1 not at all. */
static int hear_answer(int fd, int rest) {
    unsigned char b[2048];
    ssize_t n = recv(fd, b, sizeof(b), 0);
    if (rest) return n > 12 ? b[9] == '2' : -1;
    return n >= 13 ? (b[9] | b[10] | b[11] | b[12]) == 0 && b[8] == 7 : -1;
}

/** @brief One worker thread of each server serves other requests while writes wait for the disk, and answers after it. */
static int test_servers_do_not_block_on_the_log(void) {
    enum { CLIENTS = 12 };
    char path[256];
    GV_Database *db = open_logged(path, sizeof(path), GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    GV_ServerConfig sc;
    server_config_init(&sc);
    sc.port = (uint16_t)(20000 + getpid() % 20000);
    sc.bind_address = "127.0.0.1";
    sc.thread_pool_size = 1;
    sc.allow_unauthenticated = 1;
    sc.enable_logging = 0;
    GV_Server *http = server_create(db, &sc);
    int has_http = http != NULL && server_start(http) == GV_SERVER_OK;
    GV_GrpcConfig gc;
    grpc_config_init(&gc);
    gc.port = (uint16_t)(sc.port + 1);
    gc.bind_address = "127.0.0.1";
    gc.thread_pool_size = 1;
    gc.allow_unauthenticated = 1;
    GV_GrpcServer *bin = grpc_create(db, &gc);
    ASSERT(bin != NULL && grpc_start(bin) == GV_GRPC_OK, "start the binary server");
    for (int rest = 0; rest <= has_http; rest++) {
        int fd[CLIENTS];
        size_t rows = database_count(db);
        for (int turn = 0; turn < 4; turn++) {
            int refuse = turn % 2;
            size_t clients = turn < 2 ? CLIENTS : 1;
            for (size_t i = 0; i < clients; i++) ASSERT((fd[i] = dial(rest ? sc.port : gc.port)) >= 0, "connect");
            disk_set(1, refuse, 0);
            for (size_t i = 0; i < clients; i++) ASSERT(ask_insert(fd[i], rest), "send");
            for (int i = 0; i < 2000 && database_count(db) < rows + clients; i++) nap_ms(5);
            ASSERT(database_count(db) == rows + clients, "one worker takes every write while the disk is busy");
            unsigned char b[1];
            for (size_t i = 0; i < clients; i++)
                ASSERT(recv(fd[i], b, 1, MSG_DONTWAIT) < 0, "nothing is acknowledged before the flush");
            disk_set(0, refuse, 0);
            for (size_t i = 0; i < clients; i++) {
                ASSERT(hear_answer(fd[i], rest) == !refuse, "the answer tells whether the row is durable");
                close(fd[i]);
            }
            rows += clients;
            disk_set(0, 0, 0);
            if (refuse) ASSERT(db_save(db, NULL) == 0, "heal the log");
        }
    }
    int fd = dial(gc.port), web = has_http ? dial(sc.port) : -1;
    disk_set(0, 0, 50);
    size_t rows = database_count(db);
    ASSERT(ask_insert(fd, 0) && (!has_http || ask_insert(web, 1)), "send");
    while (database_count(db) < rows + 1 + (size_t)has_http) nap_ms(1);
    ASSERT(grpc_stop(bin) == GV_GRPC_OK && (!has_http || server_stop(http) == GV_SERVER_OK), "stop with writes pending");
    ASSERT(hear_answer(fd, 0) == 1, "a stopping server still answers");
    close(fd);
    if (web >= 0) close(web);
    disk_set(0, 0, 0);
    grpc_destroy(bin);
    server_destroy(http);
    close_logged(db, path);
    return 0;
}

static int say(int fd, const char *line, const char *body) {
    char m[512];
    int n = snprintf(m, sizeof(m), "%s HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s", line, strlen(body), body);
    return send(fd, m, (size_t)n, 0) == n;
}

/** @brief A collection dropped while its write waits for the disk stays open until that write is answered. */
static int test_dropped_collection_outlives_its_writes(void) {
    char dir[256], path[256];
    ASSERT(gv_test_make_temp_path(dir, sizeof(dir), "gv_coll", "") == 0, "path");
    GV_Database *db = open_logged(path, sizeof(path), GV_INDEX_TYPE_FLAT);
    GV_ServerConfig sc;
    server_config_init(&sc);
    sc.port = (uint16_t)(20002 + getpid() % 20000);
    sc.bind_address = "127.0.0.1";
    sc.thread_pool_size = 1;
    sc.allow_unauthenticated = 1;
    sc.enable_logging = 0;
    GV_Server *http = server_create(db, &sc);
    GV_ServerCollections cc = {.dir = dir, .max_open = 2};
    ASSERT(db != NULL && http != NULL && server_set_collections(http, &cc) == 0, "create");
    if (server_start(http) == GV_SERVER_OK) {
        for (int round = 0; round < 3; round++) {
            int w = dial(sc.port), d = dial(sc.port);
            ASSERT(w >= 0 && d >= 0 && say(d, "PUT /collections/c", "{\"dimension\":4,\"index\":\"flat\"}") &&
                   hear_answer(d, 1) == 1, "make the collection");
            disk_set(1, round == 2, 0);
            ASSERT(say(w, "POST /collections/c/vectors", "{\"data\":[1,2,3,4]}"), "send");
            disk_wait_held();
            ASSERT(say(d, "DELETE /collections/c", "") && hear_answer(d, 1) == 1, "drop it meanwhile");
            disk_set(0, round == 2, 0);
            ASSERT(hear_answer(w, 1) == (round != 2), "the write is still answered");
            disk_set(0, 0, 0);
            close(w);
            close(d);
            nap_ms(50);
        }
        ASSERT(server_stop(http) == GV_SERVER_OK, "stop");
    }
    server_destroy(http);
    close_logged(db, path);
    rmdir(dir);
    return 0;
}

#define CRASH_THREADS 8
#define CRASH_ROWS 4000

typedef struct { GV_Database *db; int out; int tid; } CrashArg;

/** @brief Insert by call and by transaction, reporting each row once it is acknowledged. */
static void *crash_writer(void *p) {
    CrashArg *a = (CrashArg *)p;
    for (int i = 0; i < CRASH_ROWS / CRASH_THREADS; i++) {
        float v[DIM];
        mkvec(v, a->tid, i);
        int rc;
        if (a->tid % 2) {
            rc = db_add_vector(a->db, v, DIM);
        } else {
            GV_DBTxn *t = db_begin(a->db);
            rc = db_txn_add_vector(t, v, DIM) == 0 ? db_commit(t) : -1;
        }
        int id = a->tid * 1000 + i;
        if (rc != 0 || write(a->out, &id, sizeof(id)) != (ssize_t)sizeof(id)) _exit(3);
    }
    return NULL;
}

/** @brief Concurrent writers are killed; every row they were told is durable comes back. */
static int test_killed_writers_lose_nothing(void) {
    for (int round = 0; round < 5; round++) {
        static unsigned char told[CRASH_THREADS * 1000], back[CRASH_THREADS * 1000];
        static GV_ScrollResult rows[CRASH_ROWS];
        char path[256];
        int ends[2];
        memset(told, 0, sizeof(told));
        memset(back, 0, sizeof(back));
        ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_kill", ".bin") == 0 && pipe(ends) == 0, "setup");
        pid_t pid = fork();
        ASSERT(pid >= 0, "fork");
        if (pid == 0) {
            GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_FLAT);
            pthread_t th[CRASH_THREADS];
            CrashArg a[CRASH_THREADS];
            if (db == NULL) _exit(2);
            for (int i = 0; i < CRASH_THREADS; i++) {
                a[i] = (CrashArg){ db, ends[1], i };
                pthread_create(&th[i], NULL, crash_writer, &a[i]);
            }
            for (int i = 0; i < CRASH_THREADS; i++) pthread_join(th[i], NULL);
            for (;;) pause();
        }
        close(ends[1]);
        int id, n = 0;
        while (n < 100 + round * 150 && read(ends[0], &id, sizeof(id)) == (ssize_t)sizeof(id)) told[id] = 1, n++;
        kill(pid, SIGKILL);
        while (read(ends[0], &id, sizeof(id)) == (ssize_t)sizeof(id)) told[id] = 1;
        close(ends[0]);
        waitpid(pid, NULL, 0);
        GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_FLAT);
        ASSERT(db != NULL, "reopen");
        int got = db_scroll(db, 0, CRASH_ROWS, rows);
        for (int i = 0; i < got; i++) {
            id = (int)rows[i].data[0];
            ASSERT(id >= 0 && id < CRASH_THREADS * 1000 && !back[id], "a recovered row is whole and comes back once");
            back[id] = 1;
        }
        for (int i = 0; i < CRASH_THREADS * 1000; i++) ASSERT(!told[i] || back[i], "an acknowledged row survives");
        close_logged(db, path);
    }
    return 0;
}
#endif

int main(void) {
    if (test_log_switched_under_writers() != 0) return 1;
#ifdef __linux__
    if (test_log_outlives_its_flush() != 0 || test_commits_share_flushes() != 0 || test_refused_flush() != 0 ||
        test_servers_do_not_block_on_the_log() != 0 ||
        test_dropped_collection_outlives_its_writes() != 0 || test_killed_writers_lose_nothing() != 0) return 1;
#endif
    if (test_concurrent_durability() != 0) {
        printf("\nCONCURRENCY/DURABILITY TEST FAILED\n");
        return 1;
    }
    if (test_checkpoint_races_writes() != 0) {
        printf("\nCHECKPOINT-RACE TEST FAILED\n");
        return 1;
    }
    printf("\nCONCURRENCY/DURABILITY TESTS PASSED\n");
    return 0;
}
