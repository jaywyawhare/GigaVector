/**
 * @file consistency.c
 * @brief Per-query configurable consistency levels implementation.
 *
 * Supports STRONG, EVENTUAL, BOUNDED_STALENESS, and SESSION consistency
 * levels.  The manager maintains a default level and a session table that
 * maps session tokens to the last observed write position so that SESSION
 * consistency can guarantee read-your-writes semantics.
 */

#include "search/consistency.h"
#include "core/memory.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

/**
 * @brief Maximum number of concurrent sessions tracked by the manager.
 */
#define GV_MAX_SESSIONS 1024

/**
 * @brief A single entry in the session table.
 *
 * A token value of 0 indicates an unused slot.
 */
typedef struct {
    uint64_t token;
    uint64_t write_position;
} GV_SessionEntry;

/**
 * @brief Consistency manager internal structure.
 */
struct GV_ConsistencyManager {
    GV_ConsistencyLevel default_level;

    GV_SessionEntry sessions[GV_MAX_SESSIONS];
    size_t session_count;

    _Atomic uint64_t next_token;

    pthread_mutex_t mutex;
};

GV_ConsistencyManager *consistency_create(GV_ConsistencyLevel default_level)
{
    GV_ConsistencyManager *mgr = gv_calloc(1, sizeof(*mgr));
    if (!mgr) {
        return NULL;
    }

    mgr->default_level = default_level;
    mgr->session_count = 0;
    atomic_store(&mgr->next_token, 1);

    if (pthread_mutex_init(&mgr->mutex, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

void consistency_destroy(GV_ConsistencyManager *mgr)
{
    if (!mgr) {
        return;
    }
    pthread_mutex_destroy(&mgr->mutex);
    gv_free(mgr);
}

int consistency_set_default(GV_ConsistencyManager *mgr, GV_ConsistencyLevel level)
{
    if (!mgr) {
        return -1;
    }
    if (level < GV_CONSISTENCY_STRONG || level > GV_CONSISTENCY_SESSION) {
        return -1;
    }

    pthread_mutex_lock(&mgr->mutex);
    mgr->default_level = level;
    pthread_mutex_unlock(&mgr->mutex);

    return 0;
}

GV_ConsistencyLevel consistency_get_default(const GV_ConsistencyManager *mgr)
{
    if (!mgr) {
        return GV_CONSISTENCY_STRONG;
    }
    pthread_mutex_t *mu = (pthread_mutex_t *)&mgr->mutex;
    pthread_mutex_lock(mu);
    GV_ConsistencyLevel level = mgr->default_level;
    pthread_mutex_unlock(mu);
    return level;
}

/**
 * @brief Look up the write position recorded for a session token.
 *
 * Must be called with mgr->mutex held.
 *
 * @return The write position, or 0 if the token is not found.
 */
static uint64_t session_lookup_locked(const GV_ConsistencyManager *mgr,
                                      uint64_t session_token,
                                      int *found_out)
{
    for (size_t i = 0; i < mgr->session_count; i++) {
        if (mgr->sessions[i].token == session_token) {
            if (found_out) *found_out = 1;
            return mgr->sessions[i].write_position;
        }
    }
    if (found_out) *found_out = 0;
    return 0;
}

int consistency_check(const GV_ConsistencyManager *mgr,
                          const GV_ConsistencyConfig *config,
                          uint64_t replica_lag_ms,
                          uint64_t replica_position)
{
    if (!mgr || !config) {
        return -1;
    }

    GV_ConsistencyLevel level = config->level;

    switch (level) {
    case GV_CONSISTENCY_STRONG:
        return 0;

    case GV_CONSISTENCY_EVENTUAL:
        return 1;

    case GV_CONSISTENCY_BOUNDED_STALENESS:
        return (replica_lag_ms <= config->max_staleness_ms) ? 1 : 0;

    case GV_CONSISTENCY_SESSION: {
        GV_ConsistencyManager *mutable_mgr = (GV_ConsistencyManager *)mgr;
        pthread_mutex_lock(&mutable_mgr->mutex);
        int found = 0;
        uint64_t required_pos =
            session_lookup_locked(mgr, config->session_token, &found);
        pthread_mutex_unlock(&mutable_mgr->mutex);

        if (!found) {
            return 0;
        }
        if (required_pos == 0) {
            return 1;
        }
        return (replica_position >= required_pos) ? 1 : 0;
    }

    default:
        return -1;
    }
}

uint64_t consistency_new_session(GV_ConsistencyManager *mgr)
{
    if (!mgr) {
        return 0;
    }

    uint64_t token = atomic_fetch_add(&mgr->next_token, 1);

    pthread_mutex_lock(&mgr->mutex);

    if (mgr->session_count < GV_MAX_SESSIONS) {
        mgr->sessions[mgr->session_count].token = token;
        mgr->sessions[mgr->session_count].write_position = 0;
        mgr->session_count++;
    } else {
        memmove(&mgr->sessions[0], &mgr->sessions[1],
                (GV_MAX_SESSIONS - 1) * sizeof(GV_SessionEntry));
        mgr->sessions[GV_MAX_SESSIONS - 1].token = token;
        mgr->sessions[GV_MAX_SESSIONS - 1].write_position = 0;
    }

    pthread_mutex_unlock(&mgr->mutex);

    return token;
}

int consistency_update_session(GV_ConsistencyManager *mgr,
                                   uint64_t session_token,
                                   uint64_t write_position)
{
    if (!mgr || session_token == 0) {
        return -1;
    }

    pthread_mutex_lock(&mgr->mutex);

    for (size_t i = 0; i < mgr->session_count; i++) {
        if (mgr->sessions[i].token == session_token) {
            if (write_position > mgr->sessions[i].write_position) {
                mgr->sessions[i].write_position = write_position;
            }
            pthread_mutex_unlock(&mgr->mutex);
            return 0;
        }
    }

    pthread_mutex_unlock(&mgr->mutex);
    return -1;
}

uint64_t consistency_get_session_position(const GV_ConsistencyManager *mgr,
                                              uint64_t session_token)
{
    if (!mgr || session_token == 0) {
        return 0;
    }

    GV_ConsistencyManager *mutable_mgr = (GV_ConsistencyManager *)mgr;
    pthread_mutex_lock(&mutable_mgr->mutex);
    int found = 0;
    uint64_t pos = session_lookup_locked(mgr, session_token, &found);
    pthread_mutex_unlock(&mutable_mgr->mutex);

    return found ? pos : 0;
}

void consistency_config_init(GV_ConsistencyConfig *config)
{
    if (!config) {
        return;
    }
    memset(config, 0, sizeof(*config));
    config->level = GV_CONSISTENCY_STRONG;
}

GV_ConsistencyConfig consistency_strong(void)
{
    GV_ConsistencyConfig config;
    memset(&config, 0, sizeof(config));
    config.level = GV_CONSISTENCY_STRONG;
    return config;
}

GV_ConsistencyConfig consistency_eventual(void)
{
    GV_ConsistencyConfig config;
    memset(&config, 0, sizeof(config));
    config.level = GV_CONSISTENCY_EVENTUAL;
    return config;
}

GV_ConsistencyConfig consistency_bounded(uint64_t max_staleness_ms)
{
    GV_ConsistencyConfig config;
    memset(&config, 0, sizeof(config));
    config.level = GV_CONSISTENCY_BOUNDED_STALENESS;
    config.max_staleness_ms = max_staleness_ms;
    return config;
}

GV_ConsistencyConfig consistency_session(uint64_t token)
{
    GV_ConsistencyConfig config;
    memset(&config, 0, sizeof(config));
    config.level = GV_CONSISTENCY_SESSION;
    config.session_token = token;
    return config;
}
