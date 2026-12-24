/**
 * @file api_policy.h
 * @brief Shared authentication, authorization, rate-limit and quota policy for the API servers.
 */
#ifndef GIGAVECTOR_GV_API_POLICY_H
#define GIGAVECTOR_GV_API_POLICY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct sockaddr;
struct GV_AuthManager;
struct GV_RBACManager;
struct GV_QuotaManager;

#define GV_API_PERM_READ   1u
#define GV_API_PERM_WRITE  2u
#define GV_API_PERM_DELETE 4u
#define GV_API_PERM_ADMIN  8u
#define GV_API_PERM_ALL    15u

typedef struct {
    const char *api_key;                 /**< Shared secret granting every permission. */
    struct GV_AuthManager *auth_manager; /**< Optional API key / JWT auth. */
    struct GV_RBACManager *rbac;         /**< Optional RBAC checks. */
    struct GV_QuotaManager *quota;       /**< Optional per-principal quotas. */
    int allow_unauthenticated;           /**< Admit everyone when no credentials are configured. */
    int read_only;                       /**< Reject write/delete/admin operations. */
    double max_requests_per_second;      /**< Per-client rate limit (0 = unlimited). */
    size_t rate_limit_burst;             /**< Rate-limit burst (0 -> 10). */
    const char *trusted_proxies;         /**< Comma-separated proxy IPs trusted for X-Forwarded-For. */
    const char *rbac_namespace;          /**< RBAC resource of the served database (NULL = "*": only wildcard rules match). */
} GV_ApiPolicyConfig;

typedef enum {
    GV_API_PRINCIPAL_NONE = 0,
    GV_API_PRINCIPAL_SHARED_KEY = 1,
    GV_API_PRINCIPAL_AUTH_MANAGER = 2
} GV_ApiPrincipalKind;

typedef struct GV_ApiPrincipal {
    char subject[128];                   /**< Principal id. */
    uint32_t permissions;                /**< GV_API_PERM_* granted by the credential. */
    GV_ApiPrincipalKind kind;
} GV_ApiPrincipal;

typedef enum {
    GV_API_ALLOW = 0,
    GV_API_UNAUTHENTICATED = 1,
    GV_API_FORBIDDEN = 2,
    GV_API_READ_ONLY = 3,
    GV_API_RATE_LIMITED = 4,
    GV_API_QUOTA_EXCEEDED = 5,
    GV_API_ERROR = 6
} GV_ApiDecision;

typedef struct GV_ApiPolicy GV_ApiPolicy;

/** @brief Create a policy; the config's pointers are borrowed and must outlive it. */
GV_ApiPolicy *api_policy_create(const GV_ApiPolicyConfig *config);

/** @brief Destroy a policy (NULL-safe). */
void api_policy_destroy(GV_ApiPolicy *policy);

/** @brief Also accept @p key (borrowed, NULL = none) as a credential with every permission, next to an auth_manager. */
void api_policy_set_admin_key(GV_ApiPolicy *policy, const char *key);

/** @brief 1 when some credential source (api_key or auth_manager) is configured. */
int api_policy_has_credentials(const GV_ApiPolicy *policy);

/**
 * @brief Validate @p credential (may be NULL) and describe the principal.
 * @return GV_API_ALLOW with @p out filled, or GV_API_UNAUTHENTICATED.
 */
GV_ApiDecision api_policy_authenticate(const GV_ApiPolicy *policy, const char *credential,
                                       GV_ApiPrincipal *out);

/** @brief Check that @p principal may perform @p required (GV_API_PERM_*) on namespace @p ns (NULL = the configured rbac_namespace). */
GV_ApiDecision api_policy_authorize_ns(const GV_ApiPolicy *policy, const GV_ApiPrincipal *principal,
                                       uint32_t required, const char *ns);

/** @brief Check that @p principal may perform an operation needing @p required (GV_API_PERM_*). */
GV_ApiDecision api_policy_authorize(const GV_ApiPolicy *policy, const GV_ApiPrincipal *principal,
                                    uint32_t required);

/**
 * @brief Rate-limit key for a client peer, honouring X-Forwarded-For from trusted proxies.
 * @return Non-zero client key.
 */
uint64_t api_policy_client_key(const GV_ApiPolicy *policy, const struct sockaddr *peer,
                               const char *forwarded_for);

/** @brief Consume one token for @p client_key; GV_API_RATE_LIMITED when exhausted. */
GV_ApiDecision api_policy_rate_limit(GV_ApiPolicy *policy, uint64_t client_key);

/** @brief Admit one query against the principal's quota (unknown tenants are unlimited). */
GV_ApiDecision api_policy_quota_query(const GV_ApiPolicy *policy, const char *principal);

/** @brief Charge @p count queries (a batch) against @p principal's quota. */
GV_ApiDecision api_policy_quota_queries(const GV_ApiPolicy *policy, const char *principal,
                                        size_t count);

/**
 * @brief Reserve quota for inserting @p count vectors.
 * @param reserved_out number of vectors reserved (0 when no quota applies)
 * @return GV_API_ALLOW or GV_API_QUOTA_EXCEEDED.
 */
GV_ApiDecision api_policy_quota_reserve_insert(const GV_ApiPolicy *policy, const char *principal,
                                               size_t count, size_t *reserved_out);

/** @brief Settle a reservation: commit @p inserted vectors (@p bytes total) and release the rest. */
void api_policy_quota_finish_insert(const GV_ApiPolicy *policy, const char *principal,
                                    size_t reserved, size_t inserted, size_t bytes);

/** @brief Record @p count deleted vectors (@p bytes total) against the principal. */
void api_policy_quota_record_delete(const GV_ApiPolicy *policy, const char *principal,
                                    size_t count, size_t bytes);

/** @brief Short human-readable reason for a decision. */
const char *api_policy_decision_string(GV_ApiDecision decision);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_API_POLICY_H */
