/**
 * @file api_keys.h
 * @brief API keys, their permissions per collection and their quotas, read from one JSON file.
 *
 * {"keys": [{"id": "search", "sha256": "<64 hex>", "expires_at": 0,
 *            "permissions": {"docs": "read", "logs-*": "write", "*": "admin"},
 *            "quota": {"max_vectors": 0, "max_memory_bytes": 0, "max_qps": 0, "max_ips": 0}}]}
 *
 * The file holds hashes, never keys. "write" includes reading and deleting rows;
 * "admin" includes everything.
 */
#ifndef GIGAVECTOR_GV_API_KEYS_H
#define GIGAVECTOR_GV_API_KEYS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct GV_AuthManager;
struct GV_RBACManager;
struct GV_QuotaManager;

/** Managers for GV_ServerConfig and GV_GrpcConfig; owned by the caller. */
typedef struct {
    struct GV_AuthManager *auth;
    struct GV_RBACManager *rbac;
    struct GV_QuotaManager *quota;
    size_t count;
} GV_ApiKeys;

/** @brief Load @p path; 0, or -1 with nothing allocated and the reason in @p why. */
int api_keys_load(const char *path, GV_ApiKeys *out, char *why, size_t why_size);

/** @brief Destroy the managers of @p keys (NULL-safe). */
void api_keys_free(GV_ApiKeys *keys);

#ifdef __cplusplus
}
#endif

#endif
