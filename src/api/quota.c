#define _POSIX_C_SOURCE 200809L

/**
 * @file quota.c
 * @brief Per-tenant limits on vectors, memory, storage and token-bucket rates.
 */

#include "api/quota.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include "core/compat.h"

#define QUOTA_MAX_TENANTS   256
#define TENANT_ID_MAX_LEN   128

/** @brief Token bucket refilled at the configured rate, holding at most two seconds of it. */
typedef struct {
    double tokens;          /**< Current number of tokens available. */
    double max_tokens;      /**< Burst capacity (max_rate * 2). */
    double refill_rate;     /**< Tokens added per second. */
    double last_refill;     /**< Timestamp (seconds) of last refill. */
} TokenBucket;

static void token_bucket_init(TokenBucket *tb, double max_rate) {
    if (max_rate <= 0.0) {
        tb->tokens      = 0.0;
        tb->max_tokens   = 0.0;
        tb->refill_rate  = 0.0;
        tb->last_refill  = 0.0;
        return;
    }
    tb->max_tokens   = max_rate * 2.0;
    tb->tokens       = tb->max_tokens;
    tb->refill_rate  = max_rate;
    tb->last_refill  = 0.0;
}

/** @brief Return current monotonic time in seconds (fractional). */
static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/** @brief Refill the bucket for the elapsed time, then consume @p count tokens; 0 if it holds too few. */
static int token_bucket_try_consume(TokenBucket *tb, double count) {
    if (tb->refill_rate <= 0.0) {
        return 1;
    }

    double now = monotonic_seconds();

    if (tb->last_refill == 0.0) {
        tb->last_refill = now;
    }

    double elapsed = now - tb->last_refill;
    if (elapsed > 0.0) {
        tb->tokens += elapsed * tb->refill_rate;
        if (tb->tokens > tb->max_tokens) {
            tb->tokens = tb->max_tokens;
        }
        tb->last_refill = now;
    }

    if (tb->tokens >= count) {
        tb->tokens -= count;
        return 1;
    }
    return 0;
}

/** @brief Tokens missing from the bucket, a rough recent rate for reporting only. */
static double token_bucket_current_rate(const TokenBucket *tb) {
    if (tb->refill_rate <= 0.0) {
        return 0.0;
    }
    double used = tb->max_tokens - tb->tokens;
    if (used < 0.0) used = 0.0;
    return used;
}

typedef struct {
    char tenant_id[TENANT_ID_MAX_LEN];
    int  active;                         /**< 1 if slot is in use. */
    int  used;

    GV_QuotaConfig config;
    GV_QuotaUsage  usage;

    size_t reserved_vectors;

    TokenBucket qps_bucket;              /**< Query rate limiter. */
    TokenBucket ips_bucket;              /**< Insert rate limiter. */
} QuotaTenantEntry;

struct GV_QuotaManager {
    QuotaTenantEntry tenants[QUOTA_MAX_TENANTS];
    size_t           tenant_count;
    pthread_mutex_t  mutex;
};

/** @brief Slot of @p tenant_id, or -1. Caller holds the mutex. */
static int find_tenant(const GV_QuotaManager *mgr, const char *tenant_id) {
    size_t h = gv_fnv1a(tenant_id, strlen(tenant_id));
    for (size_t probe = 0; probe < QUOTA_MAX_TENANTS; probe++) {
        size_t i = (h + probe) & (QUOTA_MAX_TENANTS - 1);
        if (!mgr->tenants[i].used) return -1;
        if (mgr->tenants[i].active &&
            strncmp(mgr->tenants[i].tenant_id, tenant_id, TENANT_ID_MAX_LEN) == 0) {
            return (int)i;
        }
    }
    return -1;
}

/** @brief First unused slot on @p tenant_id's probe sequence, or -1 if full. Caller holds the mutex. */
static int find_free_slot(const GV_QuotaManager *mgr, const char *tenant_id) {
    size_t h = gv_fnv1a(tenant_id, strlen(tenant_id));
    for (size_t probe = 0; probe < QUOTA_MAX_TENANTS; probe++) {
        size_t i = (h + probe) & (QUOTA_MAX_TENANTS - 1);
        if (!mgr->tenants[i].active) {
            return (int)i;
        }
    }
    return -1;
}

static void quota_unlock(const GV_QuotaManager *mgr) {
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
}

/** @brief Entry of @p tenant_id with the mutex held, or NULL with it released. */
static QuotaTenantEntry *quota_lock_tenant(const GV_QuotaManager *mgr, const char *tenant_id) {
    if (!mgr || !tenant_id) return NULL;
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    int idx = find_tenant(mgr, tenant_id);
    if (idx >= 0) return (QuotaTenantEntry *)&mgr->tenants[idx];
    quota_unlock(mgr);
    return NULL;
}

/** @brief Store @p config and start both rate limiters full. */
static void quota_apply_config(QuotaTenantEntry *entry, const GV_QuotaConfig *config) {
    entry->config = *config;
    token_bucket_init(&entry->qps_bucket, config->max_qps);
    token_bucket_init(&entry->ips_bucket, config->max_ips);
}

void gv_quota_config_init(GV_QuotaConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
}

GV_QuotaManager *gv_quota_create(void) {
    GV_QuotaManager *mgr = gv_calloc(1, sizeof(GV_QuotaManager));
    if (!mgr) return NULL;

    if (pthread_mutex_init(&mgr->mutex, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

void gv_quota_destroy(GV_QuotaManager *mgr) {
    if (!mgr) return;
    pthread_mutex_destroy(&mgr->mutex);
    gv_free(mgr);
}

int gv_quota_set(GV_QuotaManager *mgr, const char *tenant_id,
                 const GV_QuotaConfig *config) {
    if (!mgr || !tenant_id || !config) return -1;
    if (strlen(tenant_id) == 0 || strlen(tenant_id) >= TENANT_ID_MAX_LEN) return -1;

    pthread_mutex_lock(&mgr->mutex);

    int idx = find_tenant(mgr, tenant_id);
    if (idx >= 0) {
        quota_apply_config(&mgr->tenants[idx], config);
        pthread_mutex_unlock(&mgr->mutex);
        return 0;
    }

    idx = find_free_slot(mgr, tenant_id);
    if (idx < 0) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    QuotaTenantEntry *entry = &mgr->tenants[idx];
    memset(entry, 0, sizeof(*entry));
    strncpy(entry->tenant_id, tenant_id, TENANT_ID_MAX_LEN - 1);
    entry->tenant_id[TENANT_ID_MAX_LEN - 1] = '\0';
    entry->active = 1;
    entry->used = 1;
    quota_apply_config(entry, config);

    mgr->tenant_count++;

    pthread_mutex_unlock(&mgr->mutex);
    return 0;
}

int gv_quota_get(const GV_QuotaManager *mgr, const char *tenant_id,
                 GV_QuotaConfig *config) {
    QuotaTenantEntry *entry = config ? quota_lock_tenant(mgr, tenant_id) : NULL;
    if (!entry) return -1;
    *config = entry->config;
    quota_unlock(mgr);
    return 0;
}

int gv_quota_remove(GV_QuotaManager *mgr, const char *tenant_id) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    memset(entry, 0, sizeof(*entry));
    entry->used = 1;
    mgr->tenant_count--;
    quota_unlock(mgr);
    return 0;
}

/** @brief Charge @p vector_count inserts against the limits, counting a refusal. Caller holds the mutex. */
static GV_QuotaResult quota_admit_insert(QuotaTenantEntry *entry, size_t vector_count) {
    const GV_QuotaConfig *cfg = &entry->config;
    GV_QuotaUsage *u = &entry->usage;

    if ((cfg->max_vectors > 0 &&
         u->current_vectors + entry->reserved_vectors + vector_count > cfg->max_vectors) ||
        (cfg->max_memory_bytes > 0 && u->current_memory_bytes >= cfg->max_memory_bytes) ||
        (cfg->max_storage_bytes > 0 && u->current_storage_bytes >= cfg->max_storage_bytes)) {
        u->total_rejected++;
        return GV_QUOTA_EXCEEDED;
    }
    if (cfg->max_ips > 0.0 &&
        !token_bucket_try_consume(&entry->ips_bucket, (double)vector_count)) {
        u->total_throttled++;
        return GV_QUOTA_THROTTLED;
    }
    return GV_QUOTA_OK;
}

GV_QuotaResult gv_quota_check_insert(GV_QuotaManager *mgr, const char *tenant_id,
                                     size_t vector_count) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return GV_QUOTA_ERROR;
    GV_QuotaResult rc = quota_admit_insert(entry, vector_count);
    quota_unlock(mgr);
    return rc;
}

GV_QuotaResult gv_quota_check_query(GV_QuotaManager *mgr, const char *tenant_id) {
    return gv_quota_check_queries(mgr, tenant_id, 1);
}

GV_QuotaResult gv_quota_check_queries(GV_QuotaManager *mgr, const char *tenant_id, size_t count) {
    if (!mgr || !tenant_id) return GV_QUOTA_ERROR;
    if (count == 0) return GV_QUOTA_OK;

    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return GV_QUOTA_ERROR;

    GV_QuotaResult rc = GV_QUOTA_OK;
    if (entry->config.max_qps > 0.0) {
        double need = (double)count;
        if (need > entry->qps_bucket.max_tokens) need = entry->qps_bucket.max_tokens;
        if (!token_bucket_try_consume(&entry->qps_bucket, need)) {
            entry->usage.total_throttled++;
            rc = GV_QUOTA_THROTTLED;
        }
    }
    quota_unlock(mgr);
    return rc;
}

/** @brief Add @p count stored vectors of @p bytes to the usage. Caller holds the mutex. */
static void quota_add_usage(QuotaTenantEntry *entry, size_t count, size_t bytes) {
    entry->usage.current_vectors += count;
    entry->usage.current_memory_bytes += bytes;
    entry->usage.current_storage_bytes += bytes;
    entry->usage.current_ips = token_bucket_current_rate(&entry->ips_bucket);
}

int gv_quota_record_insert(GV_QuotaManager *mgr, const char *tenant_id,
                           size_t count, size_t bytes) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    quota_add_usage(entry, count, bytes);
    quota_unlock(mgr);
    return 0;
}

int gv_quota_record_query(GV_QuotaManager *mgr, const char *tenant_id) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    entry->usage.current_qps = token_bucket_current_rate(&entry->qps_bucket);
    quota_unlock(mgr);
    return 0;
}

/** @brief Subtract @p n from @p v, stopping at zero. */
static void quota_sub(size_t *v, size_t n) {
    *v -= n < *v ? n : *v;
}

int gv_quota_record_delete(GV_QuotaManager *mgr, const char *tenant_id,
                           size_t count, size_t bytes) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    quota_sub(&entry->usage.current_vectors, count);
    quota_sub(&entry->usage.current_memory_bytes, bytes);
    quota_sub(&entry->usage.current_storage_bytes, bytes);
    quota_unlock(mgr);
    return 0;
}

int gv_quota_get_usage(const GV_QuotaManager *mgr, const char *tenant_id,
                       GV_QuotaUsage *usage) {
    QuotaTenantEntry *entry = usage ? quota_lock_tenant(mgr, tenant_id) : NULL;
    if (!entry) return -1;
    *usage = entry->usage;
    usage->current_qps = token_bucket_current_rate(&entry->qps_bucket);
    usage->current_ips = token_bucket_current_rate(&entry->ips_bucket);
    quota_unlock(mgr);
    return 0;
}

int gv_quota_reset_usage(GV_QuotaManager *mgr, const char *tenant_id) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    memset(&entry->usage, 0, sizeof(GV_QuotaUsage));
    token_bucket_init(&entry->qps_bucket, entry->config.max_qps);
    token_bucket_init(&entry->ips_bucket, entry->config.max_ips);
    quota_unlock(mgr);
    return 0;
}

GV_QuotaResult gv_quota_reserve_insert(GV_QuotaManager *mgr, const char *tenant_id,
                                       size_t vector_count) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return GV_QUOTA_ERROR;
    GV_QuotaResult rc = quota_admit_insert(entry, vector_count);
    if (rc == GV_QUOTA_OK) entry->reserved_vectors += vector_count;
    quota_unlock(mgr);
    return rc;
}

int gv_quota_commit_insert(GV_QuotaManager *mgr, const char *tenant_id,
                           size_t count, size_t bytes) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    quota_sub(&entry->reserved_vectors, count);
    quota_add_usage(entry, count, bytes);
    quota_unlock(mgr);
    return 0;
}

int gv_quota_release_insert(GV_QuotaManager *mgr, const char *tenant_id, size_t count) {
    QuotaTenantEntry *entry = quota_lock_tenant(mgr, tenant_id);
    if (!entry) return -1;
    quota_sub(&entry->reserved_vectors, count);
    quota_unlock(mgr);
    return 0;
}
