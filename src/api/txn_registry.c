/**
 * @file txn_registry.c
 * @brief Thread-safe registry mapping opaque tokens to live GV_DBTxn handles.
 */
#include "api/txn_registry.h"
#include "admin/tracing.h"
#include "core/memory.h"
#include "security/auth.h"
#include "security/crypto.h"
#include "core/utils.h"

#include <errno.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#define TXN_REGISTRY_MAX 4096
#define TXN_SLOTS (TXN_REGISTRY_MAX * 2)
#define TXN_SLOT_EMPTY 0
#define TXN_SLOT_TOMB  UINT16_MAX
#define TXN_REAP_MAX_INTERVAL_MS 1000u

typedef struct TxnEntry {
    char            token[GV_TXN_TOKEN_SIZE];
    GV_DBTxn       *txn;
    pthread_mutex_t op;
    uint32_t        refs;
    int             linked;
    uint64_t        last_used_ms;
    size_t          staged_inserts;
    size_t          staged_deletes;
    const GV_Database *db;
    void           *owner;
    void          (*release)(void *);
} TxnEntry;

struct GV_TxnRegistry {
    TxnEntry      **entries;
    size_t          count;
    size_t          cap;
    uint16_t        slots[TXN_SLOTS];
    size_t          tombstones;
    pthread_mutex_t mutex;

    uint64_t        ttl_ms;
    pthread_t       reaper;
    pthread_cond_t  reaper_cond;
    int             reaper_running;
    int             reaper_stop;
};

static uint64_t txn_now_ms(void) {
    return trace_get_time_us() / 1000u;
}

/** @brief Slot position holding @p token, or -1. Caller holds the mutex. */
static long slot_find_locked(const GV_TxnRegistry *reg, const char *token) {
    uint32_t h = gv_fnv1a(token, strlen(token));
    for (size_t probe = 0; probe < TXN_SLOTS; probe++) {
        size_t pos = (h + probe) & (TXN_SLOTS - 1);
        uint16_t v = reg->slots[pos];
        if (v == TXN_SLOT_EMPTY) return -1;
        if (v != TXN_SLOT_TOMB && strcmp(reg->entries[v - 1]->token, token) == 0) return (long)pos;
    }
    return -1;
}

/** @brief Point a free slot for entries[@p i] at it. Caller holds the mutex. */
static void slot_insert_locked(GV_TxnRegistry *reg, size_t i) {
    uint32_t h = gv_fnv1a(reg->entries[i]->token, strlen(reg->entries[i]->token));
    for (size_t probe = 0; probe < TXN_SLOTS; probe++) {
        size_t pos = (h + probe) & (TXN_SLOTS - 1);
        uint16_t v = reg->slots[pos];
        if (v == TXN_SLOT_EMPTY || v == TXN_SLOT_TOMB) {
            if (v == TXN_SLOT_TOMB) reg->tombstones--;
            reg->slots[pos] = (uint16_t)(i + 1);
            return;
        }
    }
}

/** @brief Find the entry for a token, or NULL. Caller holds the mutex. */
static TxnEntry *find_locked(GV_TxnRegistry *reg, const char *token) {
    long pos = slot_find_locked(reg, token);
    return pos < 0 ? NULL : reg->entries[reg->slots[pos] - 1];
}

/** @brief Unlink @p e from the table (swap with last). Caller holds the mutex. */
static void unlink_locked(GV_TxnRegistry *reg, TxnEntry *e) {
    if (!e->linked) return;
    long pos = slot_find_locked(reg, e->token);
    if (pos < 0) return;
    size_t i = (size_t)reg->slots[pos] - 1;
    reg->slots[pos] = TXN_SLOT_TOMB;
    reg->tombstones++;
    size_t last = reg->count - 1;
    if (i != last) {
        long lpos = slot_find_locked(reg, reg->entries[last]->token);
        reg->entries[i] = reg->entries[last];
        if (lpos >= 0) reg->slots[lpos] = (uint16_t)(i + 1);
    }
    reg->count--;
    e->linked = 0;
    if (reg->tombstones > TXN_REGISTRY_MAX / 2) {
        memset(reg->slots, 0, sizeof(reg->slots));
        reg->tombstones = 0;
        for (size_t j = 0; j < reg->count; j++) slot_insert_locked(reg, j);
    }
}

static void entry_free(TxnEntry *e) {
    pthread_mutex_destroy(&e->op);
    if (e->release) e->release(e->owner);
    gv_free(e);
}

/** @brief Drop one reference; frees the entry once unlinked and unreferenced. */
static void entry_release(GV_TxnRegistry *reg, TxnEntry *e) {
    pthread_mutex_lock(&reg->mutex);
    e->refs--;
    e->last_used_ms = txn_now_ms();
    int dead = (e->refs == 0 && !e->linked);
    pthread_mutex_unlock(&reg->mutex);
    if (dead) entry_free(e);
}

/** @brief Pin the entry for @p token and take its operation lock; NULL if unknown or finished. */
static TxnEntry *entry_acquire(GV_TxnRegistry *reg, const char *token) {
    pthread_mutex_lock(&reg->mutex);
    TxnEntry *e = find_locked(reg, token);
    if (e) e->refs++;
    pthread_mutex_unlock(&reg->mutex);
    if (!e) return NULL;
    pthread_mutex_lock(&e->op);
    if (e->txn == NULL) {
        pthread_mutex_unlock(&e->op);
        entry_release(reg, e);
        return NULL;
    }
    return e;
}

size_t txn_registry_reap(GV_TxnRegistry *reg, uint64_t max_idle_ms) {
    if (!reg) return 0;
    uint64_t now = txn_now_ms();
    TxnEntry *victims[64];
    size_t nvict = 0;

    pthread_mutex_lock(&reg->mutex);
    for (size_t i = 0; i < reg->count && nvict < 64;) {
        TxnEntry *e = reg->entries[i];
        if (e->refs == 0 && now - e->last_used_ms >= max_idle_ms) {
            unlink_locked(reg, e);
            victims[nvict++] = e;
            continue;
        }
        i++;
    }
    pthread_mutex_unlock(&reg->mutex);

    for (size_t i = 0; i < nvict; i++) {
        if (victims[i]->txn) db_rollback(victims[i]->txn);
        victims[i]->txn = NULL;
        entry_free(victims[i]);
    }
    return nvict;
}

static void *reaper_main(void *arg) {
    GV_TxnRegistry *reg = (GV_TxnRegistry *)arg;
    uint64_t interval = reg->ttl_ms / 4;
    if (interval == 0) interval = 1;
    if (interval > TXN_REAP_MAX_INTERVAL_MS) interval = TXN_REAP_MAX_INTERVAL_MS;

    pthread_mutex_lock(&reg->mutex);
    while (!reg->reaper_stop) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += (time_t)(interval / 1000);
        ts.tv_nsec += (long)((interval % 1000) * 1000000L);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }
        int rc = pthread_cond_timedwait(&reg->reaper_cond, &reg->mutex, &ts);
        if (reg->reaper_stop) break;
        if (rc == ETIMEDOUT) {
            pthread_mutex_unlock(&reg->mutex);
            while (txn_registry_reap(reg, reg->ttl_ms) == 64) {
            }
            pthread_mutex_lock(&reg->mutex);
        }
    }
    pthread_mutex_unlock(&reg->mutex);
    return NULL;
}

GV_TxnRegistry *txn_registry_create_ttl(uint64_t ttl_ms) {
    GV_TxnRegistry *reg = (GV_TxnRegistry *)gv_calloc(1, sizeof(*reg));
    if (!reg) return NULL;
    if (pthread_mutex_init(&reg->mutex, NULL) != 0) {
        gv_free(reg);
        return NULL;
    }
    if (pthread_cond_init(&reg->reaper_cond, NULL) != 0) {
        pthread_mutex_destroy(&reg->mutex);
        gv_free(reg);
        return NULL;
    }
    reg->ttl_ms = ttl_ms;
    if (ttl_ms > 0 && pthread_create(&reg->reaper, NULL, reaper_main, reg) == 0) {
        reg->reaper_running = 1;
    }
    return reg;
}

GV_TxnRegistry *txn_registry_create(void) {
    return txn_registry_create_ttl(GV_TXN_DEFAULT_TTL_MS);
}

void txn_registry_destroy(GV_TxnRegistry *reg) {
    if (!reg) return;
    if (reg->reaper_running) {
        pthread_mutex_lock(&reg->mutex);
        reg->reaper_stop = 1;
        pthread_cond_broadcast(&reg->reaper_cond);
        pthread_mutex_unlock(&reg->mutex);
        pthread_join(reg->reaper, NULL);
    }
    for (size_t i = 0; i < reg->count; i++) {
        TxnEntry *e = reg->entries[i];
        if (e->txn) db_rollback(e->txn);
        entry_free(e);
    }
    gv_free(reg->entries);
    pthread_cond_destroy(&reg->reaper_cond);
    pthread_mutex_destroy(&reg->mutex);
    gv_free(reg);
}

int txn_registry_begin(GV_TxnRegistry *reg, GV_Database *db,
                       char *token_out, size_t token_size) {
    return txn_registry_begin_owned(reg, db, NULL, NULL, token_out, token_size);
}

int txn_registry_serves(GV_TxnRegistry *reg, const char *token, const GV_Database *db) {
    if (!reg || !token) return 0;
    pthread_mutex_lock(&reg->mutex);
    const TxnEntry *e = find_locked(reg, token);
    int serves = e != NULL && e->db == db;
    pthread_mutex_unlock(&reg->mutex);
    return serves;
}

/** @brief Give @p owner back after a failed begin. */
static int txn_begin_refused(void *owner, void (*release)(void *)) {
    if (release) release(owner);
    return -1;
}

int txn_registry_begin_owned(GV_TxnRegistry *reg, GV_Database *db, void *owner,
                             void (*release)(void *), char *token_out, size_t token_size) {
    if (!reg || !db || !token_out || token_size < GV_TXN_TOKEN_SIZE) return txn_begin_refused(owner, release);

    pthread_mutex_lock(&reg->mutex);
    int full = (reg->count >= TXN_REGISTRY_MAX);
    pthread_mutex_unlock(&reg->mutex);
    if (full) return txn_begin_refused(owner, release);

    TxnEntry *e = (TxnEntry *)gv_calloc(1, sizeof(*e));
    if (!e) return txn_begin_refused(owner, release);
    if (pthread_mutex_init(&e->op, NULL) != 0) {
        gv_free(e);
        return txn_begin_refused(owner, release);
    }
    e->db = db;
    e->owner = owner;
    e->release = release;
    unsigned char raw[16];
    if (gv_secure_random_bytes(raw, sizeof(raw)) != 0) {
        entry_free(e);
        return -1;
    }
    auth_to_hex(raw, sizeof(raw), e->token);

    e->txn = db_begin(db);
    if (!e->txn) {
        entry_free(e);
        return -1;
    }

    pthread_mutex_lock(&reg->mutex);
    int ok = reg->count < TXN_REGISTRY_MAX;
    if (ok && reg->count == reg->cap) {
        size_t nc = reg->cap ? reg->cap * 2 : 8;
        TxnEntry **ne = (TxnEntry **)gv_realloc(reg->entries, nc * sizeof(TxnEntry *));
        if (ne) {
            reg->entries = ne;
            reg->cap = nc;
        } else {
            ok = 0;
        }
    }
    if (ok) {
        e->linked = 1;
        e->last_used_ms = txn_now_ms();
        reg->entries[reg->count] = e;
        slot_insert_locked(reg, reg->count);
        reg->count++;
        memcpy(token_out, e->token, GV_TXN_TOKEN_SIZE);
    }
    pthread_mutex_unlock(&reg->mutex);

    if (!ok) {
        db_rollback(e->txn);
        entry_free(e);
        return -1;
    }
    return 0;
}

GV_DBTxn *txn_registry_get(GV_TxnRegistry *reg, const char *token) {
    if (!reg || !token) return NULL;
    TxnEntry *e = entry_acquire(reg, token);
    return e ? e->txn : NULL;
}

/** @brief Entry for a handle the caller already holds via txn_registry_get(), or NULL. */
static TxnEntry *entry_held(GV_TxnRegistry *reg, const char *token) {
    if (!reg || !token) return NULL;
    pthread_mutex_lock(&reg->mutex);
    TxnEntry *e = find_locked(reg, token);
    pthread_mutex_unlock(&reg->mutex);
    return e;
}

void txn_registry_put(GV_TxnRegistry *reg, const char *token) {
    TxnEntry *e = entry_held(reg, token);
    if (!e) return;
    pthread_mutex_unlock(&e->op);
    entry_release(reg, e);
}

void txn_registry_add_staged(GV_TxnRegistry *reg, const char *token, size_t inserts,
                             size_t deletes) {
    TxnEntry *e = entry_held(reg, token);
    if (!e) return;
    e->staged_inserts += inserts;
    e->staged_deletes += deletes;
}

void txn_registry_staged(GV_TxnRegistry *reg, const char *token, size_t *inserts,
                         size_t *deletes) {
    TxnEntry *e = entry_held(reg, token);
    if (inserts) *inserts = e ? e->staged_inserts : 0;
    if (deletes) *deletes = e ? e->staged_deletes : 0;
}

/** @brief Unlink, finish with @p finish and release an entry whose operation lock the caller holds. */
static int txn_entry_finish(GV_TxnRegistry *reg, TxnEntry *e, int (*finish)(GV_DBTxn *)) {
    pthread_mutex_lock(&reg->mutex);
    unlink_locked(reg, e);
    pthread_mutex_unlock(&reg->mutex);
    GV_DBTxn *txn = e->txn;
    e->txn = NULL;
    int rc = finish(txn);
    pthread_mutex_unlock(&e->op);
    entry_release(reg, e);
    return rc;
}

/** @brief Unlink and finish the transaction for @p token with @p finish (commit or rollback). */
static int txn_registry_finish(GV_TxnRegistry *reg, const char *token, int (*finish)(GV_DBTxn *)) {
    if (!reg || !token) return -1;
    TxnEntry *e = entry_acquire(reg, token);
    return e ? txn_entry_finish(reg, e, finish) : -2;
}

/** @brief Finish the transaction the caller already holds for @p token. */
static int txn_registry_finish_held(GV_TxnRegistry *reg, const char *token, int (*finish)(GV_DBTxn *)) {
    TxnEntry *e = entry_held(reg, token);
    return e ? txn_entry_finish(reg, e, finish) : -2;
}

int txn_registry_commit(GV_TxnRegistry *reg, const char *token) {
    return txn_registry_finish(reg, token, db_commit);
}

int txn_registry_commit_held(GV_TxnRegistry *reg, const char *token) {
    return txn_registry_finish_held(reg, token, db_commit);
}

int txn_registry_rollback_held(GV_TxnRegistry *reg, const char *token) {
    return txn_registry_finish_held(reg, token, db_rollback);
}

int txn_registry_rollback(GV_TxnRegistry *reg, const char *token) {
    return txn_registry_finish(reg, token, db_rollback);
}

size_t txn_registry_count(GV_TxnRegistry *reg) {
    if (!reg) return 0;
    pthread_mutex_lock(&reg->mutex);
    size_t n = reg->count;
    pthread_mutex_unlock(&reg->mutex);
    return n;
}
