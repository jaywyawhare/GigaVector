/**
 * @file authz.c
 * @brief Authorization API implemented as an adapter over the RBAC engine.
 */

#include "security/authz.h"
#include "security/rbac.h"
#include "core/memory.h"
#include "core/utils.h"

#include <string.h>

struct GV_AuthzManager {
    GV_RBACManager *rbac;
};

GV_AuthzManager *authz_create(void) {
    GV_AuthzManager *authz = gv_calloc(1, sizeof(GV_AuthzManager));
    if (!authz) return NULL;
    authz->rbac = rbac_create();
    if (!authz->rbac) {
        gv_free(authz);
        return NULL;
    }
    return authz;
}

void authz_destroy(GV_AuthzManager *authz) {
    if (!authz) return;
    rbac_destroy(authz->rbac);
    gv_free(authz);
}

GV_RBACManager *authz_get_rbac(GV_AuthzManager *authz) {
    return authz ? authz->rbac : NULL;
}

int authz_define_role(GV_AuthzManager *authz, const char *name,
                          uint32_t permissions, const char **namespaces,
                          size_t namespace_count) {
    if (!authz || !name || (namespace_count > 0 && !namespaces)) return -1;

    GV_RBACRule wildcard = { (char *)"*", permissions };
    if (namespace_count == 0) {
        return rbac_replace_rules(authz->rbac, name, &wildcard, 1, 1);
    }
    GV_RBACRule *rules = gv_calloc(namespace_count, sizeof(GV_RBACRule));
    if (!rules) return -1;
    for (size_t i = 0; i < namespace_count; i++) {
        rules[i].resource = (char *)namespaces[i];
        rules[i].permissions = permissions;
    }
    int rc = rbac_replace_rules(authz->rbac, name, rules, namespace_count, 1);
    gv_free(rules);
    return rc;
}

int authz_remove_role(GV_AuthzManager *authz, const char *name) {
    if (!authz || !name) return -1;
    return rbac_delete_role(authz->rbac, name);
}

/** @brief Fill @p role from the RBAC rules of @p name; 0 on success. */
static int authz_role_from_rbac(GV_AuthzManager *authz, const char *name, GV_Role *role) {
    GV_RBACRule *rules = NULL;
    size_t count = 0;
    memset(role, 0, sizeof(*role));
    if (rbac_get_role_rules(authz->rbac, name, &rules, &count) != 0) return -1;

    role->name = gv_dup_cstr(name);
    if (!role->name) {
        rbac_free_rules(rules, count);
        return -1;
    }
    int unrestricted = 0;
    for (size_t i = 0; i < count; i++) {
        role->permissions |= rules[i].permissions;
        if (strcmp(rules[i].resource, "*") == 0) unrestricted = 1;
    }
    if (!unrestricted && count > 0) {
        role->allowed_namespaces = gv_calloc(count, sizeof(char *));
        if (!role->allowed_namespaces) {
            rbac_free_rules(rules, count);
            authz_free_role(role);
            return -1;
        }
        for (size_t i = 0; i < count; i++) {
            role->allowed_namespaces[i] = rules[i].resource;
            rules[i].resource = NULL;
        }
        role->namespace_count = count;
    }
    rbac_free_rules(rules, count);
    return 0;
}

int authz_get_role(GV_AuthzManager *authz, const char *name, GV_Role *role) {
    if (!authz || !name || !role) return -1;
    return authz_role_from_rbac(authz, name, role);
}

int authz_list_roles(GV_AuthzManager *authz, GV_Role **roles, size_t *count) {
    if (!authz || !roles || !count) return -1;
    *roles = NULL;
    *count = 0;

    char **names = NULL;
    size_t n = 0;
    if (rbac_list_roles(authz->rbac, &names, &n) != 0) return -1;
    if (n == 0) return 0;

    GV_Role *out = gv_calloc(n, sizeof(GV_Role));
    if (!out) {
        rbac_free_string_list(names, n);
        return -1;
    }
    size_t filled = 0;
    for (size_t i = 0; i < n; i++) {
        if (authz_role_from_rbac(authz, names[i], &out[filled]) == 0) filled++;
    }
    rbac_free_string_list(names, n);
    *roles = out;
    *count = filled;
    return 0;
}

void authz_free_role(GV_Role *role) {
    if (!role) return;
    gv_free(role->name);
    for (size_t i = 0; i < role->namespace_count; i++) {
        gv_free(role->allowed_namespaces[i]);
    }
    gv_free(role->allowed_namespaces);
    memset(role, 0, sizeof(*role));
}

void authz_free_roles(GV_Role *roles, size_t count) {
    if (!roles) return;
    for (size_t i = 0; i < count; i++) {
        authz_free_role(&roles[i]);
    }
    gv_free(roles);
}

int authz_assign_role(GV_AuthzManager *authz, const char *subject,
                          const char *role_name) {
    if (!authz || !subject || !role_name) return -1;
    return rbac_assign_role(authz->rbac, subject, role_name);
}

int authz_revoke_role(GV_AuthzManager *authz, const char *subject,
                          const char *role_name) {
    if (!authz || !subject || !role_name) return -1;
    return rbac_revoke_role(authz->rbac, subject, role_name);
}

int authz_get_user_roles(GV_AuthzManager *authz, const char *subject,
                             char ***roles, size_t *count) {
    if (!authz || !subject || !roles || !count) return -1;
    return rbac_get_user_roles(authz->rbac, subject, roles, count);
}

void authz_free_user_roles(char **roles, size_t count) {
    rbac_free_string_list(roles, count);
}

int authz_check(GV_AuthzManager *authz, const GV_Identity *identity,
                    GV_Permission permission, GV_ResourceType resource_type,
                    const char *resource_name, GV_AuthzResult *result) {
    if (!authz || !identity || !result) return -1;

    result->allowed = 0;
    result->denied_reason = "No matching role";
    result->matched_role[0] = '\0';

    if (!identity->subject) {
        result->denied_reason = "No subject in identity";
        return 0;
    }

    const char *resource = (resource_type == GV_RESOURCE_GLOBAL || !resource_name)
                               ? "*" : resource_name;
    if (rbac_check_matched(authz->rbac, identity->subject, resource, permission,
                           result->matched_role, sizeof(result->matched_role))) {
        result->allowed = 1;
        result->denied_reason = NULL;
    }
    return 0;
}

/** @brief Shared body of the authz_can_* convenience checks. */
static int authz_allowed(GV_AuthzManager *authz, const GV_Identity *identity,
                         GV_Permission permission, GV_ResourceType type,
                         const char *namespace_name) {
    GV_AuthzResult result;
    if (authz_check(authz, identity, permission, type, namespace_name, &result) != 0) {
        return 0;
    }
    return result.allowed;
}

int authz_can_read(GV_AuthzManager *authz, const GV_Identity *identity,
                       const char *namespace_name) {
    return authz_allowed(authz, identity, GV_PERM_READ, GV_RESOURCE_NAMESPACE, namespace_name);
}

int authz_can_write(GV_AuthzManager *authz, const GV_Identity *identity,
                        const char *namespace_name) {
    return authz_allowed(authz, identity, GV_PERM_WRITE, GV_RESOURCE_NAMESPACE, namespace_name);
}

int authz_can_delete(GV_AuthzManager *authz, const GV_Identity *identity,
                         const char *namespace_name) {
    return authz_allowed(authz, identity, GV_PERM_DELETE, GV_RESOURCE_NAMESPACE, namespace_name);
}

int authz_is_admin(GV_AuthzManager *authz, const GV_Identity *identity) {
    return authz_allowed(authz, identity, GV_PERM_ADMIN, GV_RESOURCE_GLOBAL, NULL);
}

int authz_init_builtin_roles(GV_AuthzManager *authz) {
    if (!authz) return -1;
    if (authz_define_role(authz, "admin", GV_PERM_ALL, NULL, 0) != 0) return -1;
    if (authz_define_role(authz, "writer", GV_PERM_READ | GV_PERM_WRITE, NULL, 0) != 0) return -1;
    return authz_define_role(authz, "reader", GV_PERM_READ, NULL, 0);
}

const char *authz_permission_string(GV_Permission permission) {
    switch (permission) {
        case GV_PERM_NONE: return "none";
        case GV_PERM_READ: return "read";
        case GV_PERM_WRITE: return "write";
        case GV_PERM_DELETE: return "delete";
        case GV_PERM_ADMIN: return "admin";
        case GV_PERM_ALL: return "all";
        default: return "unknown";
    }
}

GV_Permission authz_scope_permissions(GV_AuthScope scope) {
    switch (scope) {
        case GV_SCOPE_ADMIN:     return GV_PERM_ALL;
        case GV_SCOPE_READ_ONLY: return GV_PERM_READ;
        case GV_SCOPE_READ_WRITE:
        default:                 return (GV_Permission)(GV_PERM_READ | GV_PERM_WRITE | GV_PERM_DELETE);
    }
}
