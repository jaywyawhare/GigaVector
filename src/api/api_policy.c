/**
 * @file api_policy.c
 * @brief Shared authentication / authorization / rate-limit / quota policy for the API servers.
 */

#include "api/api_policy.h"
#include "admin/tracing.h"
#include "api/quota.h"
#include "core/memory.h"
#include "security/auth.h"
#include "security/authz.h"
#include "security/crypto.h"
#include "security/rbac.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#define GV_RATE_BUCKETS 4096u
#define GV_RATE_PROBE 16u
#define GV_MAX_TRUSTED_PROXIES 16u

typedef struct {
    uint64_t key;
    double tokens;
    uint64_t last_refill_us;
} GV_RateBucket;

typedef struct {
    unsigned char addr[16];
    size_t len;
} GV_ProxyAddr;

struct GV_ApiPolicy {
    GV_ApiPolicyConfig config;
    const char *admin_key;
    GV_RateBucket *buckets;
    double max_tokens;
    double refill_rate;
    pthread_mutex_t rate_mutex;
    GV_ProxyAddr proxies[GV_MAX_TRUSTED_PROXIES];
    size_t proxy_count;
};

/** @brief Store a 16-byte IPv6 address in @p out, folding v4-mapped addresses to IPv4. */
static void policy_set_addr6(const unsigned char *b, GV_ProxyAddr *out) {
    static const unsigned char mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    if (memcmp(b, mapped, 12) == 0) {
        memcpy(out->addr, b + 12, 4);
        out->len = 4;
    } else {
        memcpy(out->addr, b, 16);
        out->len = 16;
    }
}

/** @brief Parse a literal IPv4/IPv6 address into @p out; -1 if invalid. */
static int policy_parse_addr(const char *text, GV_ProxyAddr *out) {
    struct in_addr a4;
    struct in6_addr a6;
    if (inet_pton(AF_INET, text, &a4) == 1) {
        memcpy(out->addr, &a4, 4);
        out->len = 4;
        return 0;
    }
    if (inet_pton(AF_INET6, text, &a6) == 1) {
        policy_set_addr6((const unsigned char *)&a6, out);
        return 0;
    }
    return -1;
}

/** @brief Fill @p out from a socket address; -1 for families other than IPv4/IPv6. */
static int policy_sockaddr_addr(const struct sockaddr *sa, GV_ProxyAddr *out) {
    if (!sa) return -1;
    if (sa->sa_family == AF_INET) {
        memcpy(out->addr, &((const struct sockaddr_in *)sa)->sin_addr, 4);
        out->len = 4;
        return 0;
    }
    if (sa->sa_family == AF_INET6) {
        policy_set_addr6((const unsigned char *)&((const struct sockaddr_in6 *)sa)->sin6_addr, out);
        return 0;
    }
    return -1;
}

/** @brief 1 when @p a is a configured trusted proxy. */
static int policy_is_trusted_proxy(const GV_ApiPolicy *p, const GV_ProxyAddr *a) {
    for (size_t i = 0; i < p->proxy_count; i++) {
        if (p->proxies[i].len == a->len && memcmp(p->proxies[i].addr, a->addr, a->len) == 0) {
            return 1;
        }
    }
    return 0;
}

static void policy_parse_proxies(GV_ApiPolicy *p, const char *list) {
    if (!list) return;
    const char *s = list;
    while (*s && p->proxy_count < GV_MAX_TRUSTED_PROXIES) {
        while (*s == ' ' || *s == ',') s++;
        const char *e = s;
        while (*e && *e != ',' && *e != ' ') e++;
        size_t n = (size_t)(e - s);
        if (n > 0 && n < 64) {
            char buf[64];
            memcpy(buf, s, n);
            buf[n] = '\0';
            if (policy_parse_addr(buf, &p->proxies[p->proxy_count]) == 0) {
                p->proxy_count++;
            } else {
                fprintf(stderr, "[GV_ApiPolicy] ignoring invalid trusted proxy '%s'\n", buf);
            }
        }
        s = e;
    }
}

GV_ApiPolicy *api_policy_create(const GV_ApiPolicyConfig *config) {
    GV_ApiPolicy *p = gv_calloc(1, sizeof(*p));
    if (!p) return NULL;
    if (config) p->config = *config;
    if (pthread_mutex_init(&p->rate_mutex, NULL) != 0) {
        gv_free(p);
        return NULL;
    }
    if (p->config.max_requests_per_second > 0) {
        p->buckets = gv_calloc(GV_RATE_BUCKETS, sizeof(GV_RateBucket));
        if (!p->buckets) {
            pthread_mutex_destroy(&p->rate_mutex);
            gv_free(p);
            return NULL;
        }
        p->max_tokens = (double)(p->config.rate_limit_burst ? p->config.rate_limit_burst : 10);
        p->refill_rate = p->config.max_requests_per_second;
    }
    policy_parse_proxies(p, p->config.trusted_proxies);
    return p;
}

void api_policy_destroy(GV_ApiPolicy *policy) {
    if (!policy) return;
    pthread_mutex_destroy(&policy->rate_mutex);
    gv_free(policy->buckets);
    gv_free(policy);
}

void api_policy_set_admin_key(GV_ApiPolicy *policy, const char *key) {
    if (policy) policy->admin_key = key && key[0] ? key : NULL;
}

/** @brief Admit @p credential as the shared secret @p key, compared in constant time. */
static GV_ApiDecision policy_shared_key(const char *key, const char *credential, GV_ApiPrincipal *out) {
    if (!credential) return GV_API_UNAUTHENTICATED;
    size_t key_len = strlen(key);
    if (strlen(credential) != key_len ||
        crypto_constant_time_compare((const unsigned char *)credential, (const unsigned char *)key, key_len) != 0) {
        return GV_API_UNAUTHENTICATED;
    }
    snprintf(out->subject, sizeof(out->subject), "api_key");
    out->permissions = GV_API_PERM_ALL;
    out->kind = GV_API_PRINCIPAL_SHARED_KEY;
    return GV_API_ALLOW;
}

int api_policy_has_credentials(const GV_ApiPolicy *policy) {
    return policy && (policy->config.auth_manager != NULL || policy->admin_key != NULL ||
                      (policy->config.api_key != NULL && policy->config.api_key[0] != '\0'));
}

GV_ApiDecision api_policy_authenticate(const GV_ApiPolicy *policy, const char *credential,
                                       GV_ApiPrincipal *out) {
    if (!policy || !out) return GV_API_ERROR;
    memset(out, 0, sizeof(*out));
    const GV_ApiPolicyConfig *c = &policy->config;

    if (policy->admin_key && policy_shared_key(policy->admin_key, credential, out) == GV_API_ALLOW) {
        return GV_API_ALLOW;
    }
    if (c->auth_manager) {
        if (!credential || credential[0] == '\0') return GV_API_UNAUTHENTICATED;
        GV_Identity id;
        if (auth_authenticate(c->auth_manager, credential, &id) != GV_AUTH_SUCCESS) {
            return GV_API_UNAUTHENTICATED;
        }
        snprintf(out->subject, sizeof(out->subject), "%s", id.subject ? id.subject : "unknown");
        out->permissions = (uint32_t)authz_scope_permissions(id.scope);
        out->kind = GV_API_PRINCIPAL_AUTH_MANAGER;
        auth_free_identity(&id);
        return GV_API_ALLOW;
    }

    if (c->api_key && c->api_key[0] != '\0') return policy_shared_key(c->api_key, credential, out);

    if (policy->admin_key) return GV_API_UNAUTHENTICATED;
    if (c->allow_unauthenticated) {
        snprintf(out->subject, sizeof(out->subject), "anonymous");
        out->permissions = GV_API_PERM_ALL;
        out->kind = GV_API_PRINCIPAL_NONE;
        return GV_API_ALLOW;
    }
    return GV_API_UNAUTHENTICATED;
}

GV_ApiDecision api_policy_authorize(const GV_ApiPolicy *policy, const GV_ApiPrincipal *principal,
                                    uint32_t required) {
    return api_policy_authorize_ns(policy, principal, required, NULL);
}

GV_ApiDecision api_policy_authorize_ns(const GV_ApiPolicy *policy, const GV_ApiPrincipal *principal,
                                       uint32_t required, const char *ns) {
    if (!policy || !principal) return GV_API_ERROR;
    if (!ns || !ns[0]) ns = policy->config.rbac_namespace;
    if (!ns || !ns[0]) ns = "*";
    if (policy->config.read_only &&
        (required & (GV_API_PERM_WRITE | GV_API_PERM_DELETE | GV_API_PERM_ADMIN))) {
        return GV_API_READ_ONLY;
    }
    if ((principal->permissions & required) != required) return GV_API_FORBIDDEN;
    if (policy->config.rbac && principal->kind == GV_API_PRINCIPAL_AUTH_MANAGER && required != 0 &&
        !rbac_check(policy->config.rbac, principal->subject, ns, (GV_Permission)required)) {
        return GV_API_FORBIDDEN;
    }
    return GV_API_ALLOW;
}

/** @brief Rightmost X-Forwarded-For hop that is not itself a trusted proxy; 0 on success. */
static int policy_forwarded_client(const GV_ApiPolicy *p, const char *xff, GV_ProxyAddr *out) {
    size_t len = strlen(xff);
    while (len > 0) {
        size_t end = len;
        while (end > 0 && (xff[end - 1] == ' ' || xff[end - 1] == ',')) end--;
        size_t start = end;
        while (start > 0 && xff[start - 1] != ',') start--;
        size_t s = start;
        while (s < end && xff[s] == ' ') s++;
        size_t n = end - s;
        if (n == 0 || n >= 64) return -1;
        char buf[64];
        memcpy(buf, xff + s, n);
        buf[n] = '\0';
        GV_ProxyAddr hop;
        if (policy_parse_addr(buf, &hop) != 0) return -1;
        if (!policy_is_trusted_proxy(p, &hop)) {
            *out = hop;
            return 0;
        }
        len = start;
    }
    return -1;
}

uint64_t api_policy_client_key(const GV_ApiPolicy *policy, const struct sockaddr *peer,
                               const char *forwarded_for) {
    GV_ProxyAddr a;
    memset(&a, 0, sizeof(a));
    int have = policy_sockaddr_addr(peer, &a) == 0;

    if (have && policy && forwarded_for && policy_is_trusted_proxy(policy, &a)) {
        GV_ProxyAddr fwd;
        if (policy_forwarded_client(policy, forwarded_for, &fwd) == 0) a = fwd;
    }

    size_t n = have ? (a.len == 16 ? 8 : a.len) : 0;
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)a.len;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ a.addr[i]) * 1099511628211ULL;
    }
    return h ? h : 1;
}

/** @brief Find @p key's bucket in its probe window, else claim an empty slot, else evict the LRU one. */
static GV_RateBucket *policy_bucket(GV_ApiPolicy *p, uint64_t key, uint64_t now) {
    size_t home = (size_t)(key % GV_RATE_BUCKETS);
    GV_RateBucket *empty = NULL;
    GV_RateBucket *oldest = NULL;
    for (size_t i = 0; i < GV_RATE_PROBE; i++) {
        GV_RateBucket *b = &p->buckets[(home + i) % GV_RATE_BUCKETS];
        if (b->key == key) return b;
        if (b->key == 0) {
            if (!empty) empty = b;
            continue;
        }
        if (!oldest || b->last_refill_us < oldest->last_refill_us) oldest = b;
    }
    GV_RateBucket *b = empty ? empty : oldest;
    b->key = key;
    b->tokens = p->max_tokens;
    b->last_refill_us = now;
    return b;
}

GV_ApiDecision api_policy_rate_limit(GV_ApiPolicy *policy, uint64_t client_key) {
    if (!policy || !policy->buckets) return GV_API_ALLOW;
    if (client_key == 0) client_key = 1;
    pthread_mutex_lock(&policy->rate_mutex);
    uint64_t now = trace_get_time_us();
    GV_RateBucket *b = policy_bucket(policy, client_key, now);
    double elapsed = now > b->last_refill_us ? (double)(now - b->last_refill_us) / 1000000.0 : 0.0;
    b->last_refill_us = now;
    b->tokens += elapsed * policy->refill_rate;
    if (b->tokens > policy->max_tokens) b->tokens = policy->max_tokens;
    int allowed = b->tokens >= 1.0;
    if (allowed) b->tokens -= 1.0;
    pthread_mutex_unlock(&policy->rate_mutex);
    return allowed ? GV_API_ALLOW : GV_API_RATE_LIMITED;
}

GV_ApiDecision api_policy_quota_query(const GV_ApiPolicy *policy, const char *principal) {
    return api_policy_quota_queries(policy, principal, 1);
}

GV_ApiDecision api_policy_quota_queries(const GV_ApiPolicy *policy, const char *principal,
                                        size_t count) {
    if (!policy || !policy->config.quota || !principal || count == 0) return GV_API_ALLOW;
    GV_QuotaResult r = gv_quota_check_queries(policy->config.quota, principal, count);
    if (r == GV_QUOTA_THROTTLED || r == GV_QUOTA_EXCEEDED) return GV_API_QUOTA_EXCEEDED;
    if (r == GV_QUOTA_OK) gv_quota_record_query(policy->config.quota, principal);
    return GV_API_ALLOW;
}

GV_ApiDecision api_policy_quota_reserve_insert(const GV_ApiPolicy *policy, const char *principal,
                                               size_t count, size_t *reserved_out) {
    if (reserved_out) *reserved_out = 0;
    if (!policy || !policy->config.quota || !principal || count == 0) return GV_API_ALLOW;
    GV_QuotaResult r = gv_quota_reserve_insert(policy->config.quota, principal, count);
    if (r == GV_QUOTA_THROTTLED || r == GV_QUOTA_EXCEEDED) return GV_API_QUOTA_EXCEEDED;
    if (r == GV_QUOTA_OK && reserved_out) *reserved_out = count;
    return GV_API_ALLOW;
}

void api_policy_quota_finish_insert(const GV_ApiPolicy *policy, const char *principal,
                                    size_t reserved, size_t inserted, size_t bytes) {
    if (!policy || !policy->config.quota || !principal || reserved == 0) return;
    if (inserted > reserved) inserted = reserved;
    if (inserted > 0) gv_quota_commit_insert(policy->config.quota, principal, inserted, bytes);
    if (reserved > inserted) gv_quota_release_insert(policy->config.quota, principal, reserved - inserted);
}

void api_policy_quota_record_delete(const GV_ApiPolicy *policy, const char *principal,
                                    size_t count, size_t bytes) {
    if (!policy || !policy->config.quota || !principal || count == 0) return;
    gv_quota_record_delete(policy->config.quota, principal, count, bytes);
}

const char *api_policy_decision_string(GV_ApiDecision decision) {
    switch (decision) {
        case GV_API_ALLOW:           return "allowed";
        case GV_API_UNAUTHENTICATED: return "invalid or missing credentials";
        case GV_API_FORBIDDEN:       return "credential lacks the required permission";
        case GV_API_READ_ONLY:       return "server is in read-only mode";
        case GV_API_RATE_LIMITED:    return "rate limit exceeded";
        case GV_API_QUOTA_EXCEEDED:  return "quota exceeded";
        default:                     return "policy error";
    }
}
