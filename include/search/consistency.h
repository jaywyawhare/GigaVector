#ifndef GIGAVECTOR_GV_CONSISTENCY_H
#define GIGAVECTOR_GV_CONSISTENCY_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_CONSISTENCY_STRONG = 0,
    GV_CONSISTENCY_EVENTUAL = 1,
    GV_CONSISTENCY_BOUNDED_STALENESS = 2,
    GV_CONSISTENCY_SESSION = 3
} GV_ConsistencyLevel;

typedef struct {
    GV_ConsistencyLevel level;
    uint64_t max_staleness_ms;
    uint64_t session_token;
} GV_ConsistencyConfig;

typedef struct GV_ConsistencyManager GV_ConsistencyManager;

GV_ConsistencyManager *consistency_create(GV_ConsistencyLevel default_level);
/**
 * @brief Destroy an instance and free associated resources.
 *
 * @param mgr Manager instance.
 */
void consistency_destroy(GV_ConsistencyManager *mgr);

/** @brief Set the level used when a query names none. Returns 0 or -1. */
int consistency_set_default(GV_ConsistencyManager *mgr, GV_ConsistencyLevel level);
/** @brief The default level, GV_CONSISTENCY_STRONG for a NULL manager. */
GV_ConsistencyLevel consistency_get_default(const GV_ConsistencyManager *mgr);

int consistency_check(const GV_ConsistencyManager *mgr, const GV_ConsistencyConfig *config,
                          uint64_t replica_lag_ms, uint64_t replica_position);

/** @brief Open a session and return its token, 0 for a NULL manager; the oldest session is dropped when full. */
uint64_t consistency_new_session(GV_ConsistencyManager *mgr);
/** @brief Raise the write position a session has seen. Returns 0, or -1 for an unknown token. */
int consistency_update_session(GV_ConsistencyManager *mgr, uint64_t session_token, uint64_t write_position);
/**
 * @brief Get a value.
 *
 * @param mgr Manager instance.
 * @return Value.
 */
uint64_t consistency_get_session_position(const GV_ConsistencyManager *mgr, uint64_t session_token);

/**
 * @brief Initialize a configuration structure with default values.
 *
 * @param config Configuration to apply/output.
 */
void consistency_config_init(GV_ConsistencyConfig *config);
/** @brief Configuration for strong reads. */
GV_ConsistencyConfig consistency_strong(void);
/** @brief Configuration for eventual reads. */
GV_ConsistencyConfig consistency_eventual(void);
/** @brief Configuration for reads at most @p max_staleness_ms behind. */
GV_ConsistencyConfig consistency_bounded(uint64_t max_staleness_ms);
/** @brief Configuration for reads that see the writes of session @p token. */
GV_ConsistencyConfig consistency_session(uint64_t token);

#ifdef __cplusplus
}
#endif
#endif
