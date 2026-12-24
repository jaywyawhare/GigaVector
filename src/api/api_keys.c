/**
 * @file api_keys.c
 * @brief Turn a keys file into the auth, RBAC and quota managers the API servers check.
 */
#include "api/api_keys.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "api/api_policy.h"
#include "api/quota.h"
#include "core/memory.h"
#include "features/json.h"
#include "security/auth.h"
#include "security/rbac.h"

#define KEYS_FILE_MAX ((size_t)1 << 20)
#define KEYS_RULES_MAX 256u

/** @brief The whole of @p path as text, or NULL when unreadable or larger than KEYS_FILE_MAX. */
static char *keys_read(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = (char *)gv_alloc(KEYS_FILE_MAX + 1);
    size_t n = buf ? fread(buf, 1, KEYS_FILE_MAX + 1, f) : 0;
    int ok = buf && !ferror(f) && n <= KEYS_FILE_MAX && !memchr(buf, '\0', n);
    fclose(f);
    if (!ok) {
        gv_free(buf);
        return NULL;
    }
    buf[n] = '\0';
    return buf;
}

/** @brief GV_API_PERM_* bits of a permission word; 0 when unknown. */
static uint32_t keys_permission(const char *word) {
    if (!word) return 0;
    if (strcmp(word, "read") == 0) return GV_API_PERM_READ;
    if (strcmp(word, "write") == 0) return GV_API_PERM_READ | GV_API_PERM_WRITE | GV_API_PERM_DELETE;
    return strcmp(word, "admin") == 0 ? GV_API_PERM_ALL : 0;
}

/** @brief 1 for "*", a collection name, or a name prefix followed by '*'. */
static int keys_resource_ok(const char *r) {
    size_t n = strspn(r, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-");
    if (n > 63) return 0;
    return r[n] == '\0' ? n > 0 : r[n] == '*' && r[n + 1] == '\0';
}

/** @brief Read non-negative number @p key; -1 when present but invalid. */
static int keys_number(const GV_JsonValue *obj, const char *key, double *out) {
    const GV_JsonValue *v = gv_json_object_get(obj, key);
    *out = 0;
    if (!v) return 0;
    return gv_json_get_number(v, out) == GV_JSON_OK && *out >= 0 && *out <= 9007199254740991.0 ? 0 : -1;
}

/** @brief Give key @p id the rules of @p perms through a role of its own; NULL or what is wrong. */
static const char *keys_add_rules(GV_ApiKeys *k, const char *id, const GV_JsonValue *perms, GV_AuthScope *scope) {
    GV_RBACRule rules[KEYS_RULES_MAX];
    size_t n = perms && gv_json_is_object(perms) ? gv_json_object_length(perms) : 0;
    uint32_t all = 0;
    if (n == 0 || n > KEYS_RULES_MAX) return "'permissions' must be an object of 1 to 256 entries";
    for (size_t i = 0; i < n; i++) {
        rules[i].resource = (char *)gv_json_object_key_at(perms, i);
        rules[i].permissions = keys_permission(gv_json_get_string(gv_json_object_value_at(perms, i)));
        if (!keys_resource_ok(rules[i].resource)) return "a permission must name a collection, a prefix* or *";
        if (!rules[i].permissions) return "a permission must be read, write or admin";
        all |= rules[i].permissions;
    }
    *scope = all & GV_API_PERM_ADMIN   ? GV_SCOPE_ADMIN
             : all & GV_API_PERM_WRITE ? GV_SCOPE_READ_WRITE
                                       : GV_SCOPE_READ_ONLY;
    if (rbac_replace_rules(k->rbac, id, rules, n, 1) != 0 || rbac_assign_role(k->rbac, id, id) != 0) {
        return "the permissions could not be stored";
    }
    return NULL;
}

/** @brief Register the "quota" of key @p id; NULL or what is wrong. */
static const char *keys_add_quota(GV_ApiKeys *k, const char *id, const GV_JsonValue *quota) {
    if (!quota) return NULL;
    double vectors, bytes;
    GV_QuotaConfig q;
    gv_quota_config_init(&q);
    if (!gv_json_is_object(quota) || keys_number(quota, "max_vectors", &vectors) != 0 ||
        keys_number(quota, "max_memory_bytes", &bytes) != 0 || keys_number(quota, "max_qps", &q.max_qps) != 0 ||
        keys_number(quota, "max_ips", &q.max_ips) != 0) {
        return "'quota' values must be non-negative numbers";
    }
    q.max_vectors = (size_t)vectors;
    q.max_memory_bytes = (size_t)bytes;
    return gv_quota_set(k->quota, id, &q) == 0 ? NULL : "the quota could not be stored";
}

/** @brief Add one entry of the "keys" array; NULL or what is wrong. */
static const char *keys_add(GV_ApiKeys *k, const GV_JsonValue *entry) {
    const char *id = gv_json_get_string(gv_json_object_get(entry, "id"));
    const char *hash = gv_json_get_string(gv_json_object_get(entry, "sha256"));
    double expires;
    if (!id || !keys_resource_ok(id) || strchr(id, '*') || strlen(id) > 32 || strcmp(id, "api_key") == 0) {
        return "'id' must be 1 to 32 characters of [A-Za-z0-9_-], other than api_key";
    }
    if (!hash || strspn(hash, "0123456789abcdefABCDEF") != 64 || hash[64]) return "'sha256' must be 64 hex characters";
    if (keys_number(entry, "expires_at", &expires) != 0) return "'expires_at' must be a Unix time";
    GV_AuthScope scope = GV_SCOPE_READ_ONLY;
    const char *why = keys_add_rules(k, id, gv_json_object_get(entry, "permissions"), &scope);
    if (!why) why = keys_add_quota(k, id, gv_json_object_get(entry, "quota"));
    if (why) return why;
    return auth_add_api_key_scoped(k->auth, id, hash, NULL, (uint64_t)expires, scope) == 0
               ? NULL : "the id or hash is used twice, or there are too many keys (256)";
}

void api_keys_free(GV_ApiKeys *keys) {
    if (!keys) return;
    if (keys->auth) auth_destroy(keys->auth);
    if (keys->rbac) rbac_destroy(keys->rbac);
    if (keys->quota) gv_quota_destroy(keys->quota);
    memset(keys, 0, sizeof(*keys));
}

int api_keys_load(const char *path, GV_ApiKeys *out, char *why, size_t why_size) {
    memset(out, 0, sizeof(*out));
    char *text = keys_read(path);
    GV_JsonValue *doc = text ? gv_json_parse(text, NULL) : NULL;
    const GV_JsonValue *list = gv_json_object_get(doc, "keys");
    size_t n = list && gv_json_is_array(list) ? gv_json_array_length(list) : 0;
    const char *bad = !text ? "cannot be read, or is larger than 1 MiB" : !doc ? "is not JSON"
                      : n == 0 ? "needs a non-empty \"keys\" array" : NULL;
    snprintf(why, why_size, "%s", bad ? bad : "");
    if (!bad) {
        GV_AuthConfig cfg;
        auth_config_init(&cfg);
        cfg.type = GV_AUTH_API_KEY;
        out->auth = auth_create(&cfg);
        out->rbac = rbac_create();
        out->quota = gv_quota_create();
        if (!out->auth || !out->rbac || !out->quota) bad = "ran out of memory";
        if (bad) snprintf(why, why_size, "%s", bad);
    }
    for (size_t i = 0; !bad && i < n; i++) {
        bad = keys_add(out, gv_json_array_get(list, i));
        if (bad) snprintf(why, why_size, "key %zu: %s", i, bad);
    }
    out->count = n;
    gv_json_free(doc);
    gv_free(text);
    if (bad) api_keys_free(out);
    return bad ? -1 : 0;
}
