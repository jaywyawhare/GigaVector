/**
 * @file txn_registry.h
 * @brief Server-side registry of in-flight client transactions.
 *
 * Maps an opaque token to a live GV_DBTxn so a stateful transaction can span
 * multiple REST requests (BEGIN -> stage -> COMMIT/ROLLBACK). Thread-safe.
 */
#ifndef GIGAVECTOR_GV_TXN_REGISTRY_H
#define GIGAVECTOR_GV_TXN_REGISTRY_H

#include <stddef.h>
#include <stdint.h>

#include "storage/database.h"
#include "storage/transaction.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_TxnRegistry GV_TxnRegistry;

/** Token buffer size: 32 hex chars + NUL. */
#define GV_TXN_TOKEN_SIZE 33

#define GV_TXN_DEFAULT_TTL_MS 60000u

/**
 * @brief Create an empty transaction registry with the default idle TTL.
 * @return Registry, or NULL on allocation failure.
 */
GV_TxnRegistry *txn_registry_create(void);

/**
 * @brief Create a registry whose reaper rolls back transactions idle for @p ttl_ms.
 * @param ttl_ms Idle TTL in milliseconds; 0 disables the reaper thread.
 * @return Registry, or NULL on allocation failure.
 */
GV_TxnRegistry *txn_registry_create_ttl(uint64_t ttl_ms);

/**
 * @brief Roll back and drop every unreferenced transaction idle for at least @p max_idle_ms.
 * @return Number of transactions reaped (at most 64 per call).
 */
size_t txn_registry_reap(GV_TxnRegistry *reg, uint64_t max_idle_ms);

/**
 * @brief Destroy the registry, rolling back any still-open transactions.
 */
void txn_registry_destroy(GV_TxnRegistry *reg);

/**
 * @brief Begin a transaction on @p db and register it under a fresh token.
 *
 * @param reg Registry.
 * @param db Database.
 * @param token_out Buffer receiving the NUL-terminated token (>= GV_TXN_TOKEN_SIZE).
 * @param token_size Size of @p token_out.
 * @return 0 on success, -1 on error.
 */
int txn_registry_begin(GV_TxnRegistry *reg, GV_Database *db,
                       char *token_out, size_t token_size);

/**
 * @brief Pin and lock the live transaction for @p token; release with txn_registry_put().
 * @return The transaction, or NULL if the token is unknown or already finished.
 */
GV_DBTxn *txn_registry_get(GV_TxnRegistry *reg, const char *token);

/** @brief txn_registry_begin keeping @p owner until the transaction ends; @p release then gets it (also on failure). */
int txn_registry_begin_owned(GV_TxnRegistry *reg, GV_Database *db, void *owner,
                             void (*release)(void *), char *token_out, size_t token_size);

/** @brief 1 when @p token names an open transaction of @p db. */
int txn_registry_serves(GV_TxnRegistry *reg, const char *token, const GV_Database *db);

/** @brief Release a handle obtained with txn_registry_get() and refresh its idle timer. */
void txn_registry_put(GV_TxnRegistry *reg, const char *token);

/**
 * @brief Commit and remove the transaction identified by @p token.
 * @return GV_TXN_OK (0), GV_TXN_CONFLICT (1), -1 (commit error), or -2 (unknown token).
 */
int txn_registry_commit(GV_TxnRegistry *reg, const char *token);

/**
 * @brief Roll back and remove the transaction identified by @p token.
 * @return 0 on success, -2 if the token is unknown, -1 on error.
 */
int txn_registry_rollback(GV_TxnRegistry *reg, const char *token);

/** @brief Count @p inserts / @p deletes staged on a transaction the caller holds via txn_registry_get(). */
void txn_registry_add_staged(GV_TxnRegistry *reg, const char *token, size_t inserts,
                             size_t deletes);

/** @brief Read the staged insert / delete counts of a transaction the caller holds. */
void txn_registry_staged(GV_TxnRegistry *reg, const char *token, size_t *inserts,
                         size_t *deletes);

/** @brief Commit and remove a transaction the caller holds via txn_registry_get() (replaces txn_registry_put). */
int txn_registry_commit_held(GV_TxnRegistry *reg, const char *token);

/** @brief Roll back and remove a transaction the caller holds via txn_registry_get() (replaces txn_registry_put). */
int txn_registry_rollback_held(GV_TxnRegistry *reg, const char *token);

/**
 * @brief Number of currently open (registered) transactions.
 */
size_t txn_registry_count(GV_TxnRegistry *reg);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_TXN_REGISTRY_H */
