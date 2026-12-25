/**
 * @file rbac.c
 * @brief Fine-grained RBAC: collection-level and field-level permissions,
 *        custom roles with inheritance, save/load as JSON.
 */

#include "security/rbac.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/atomic_file.h"
#include "features/json.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>

#define MAX_ROLES 64
#define MAX_RULES_PER_ROLE 32
#define MAX_USERS 256
#define MAX_ROLES_PER_USER 16
#define MAX_INHERITANCE_DEPTH 16
#define USER_INDEX_SLOTS 512

/**
 * @brief Internal rule entry for a single resource-permission pair.
 */
typedef struct {
    char *resource;
    uint32_t permissions;
} RuleEntry;

/**
 * @brief Internal role entry stored in the manager.
 */
typedef struct {
    char *name;
    RuleEntry rules[MAX_RULES_PER_ROLE];
    size_t rule_count;
    int parent_index;
} RoleEntry;

/**
 * @brief Internal user entry stored in the manager.
 */
typedef struct {
    char *user_id;
    char *role_names[MAX_ROLES_PER_USER];
    size_t role_count;
} UserEntry;

/**
 * @brief Opaque RBAC manager.
 */
struct GV_RBACManager {
    RoleEntry roles[MAX_ROLES];
    size_t role_count;

    UserEntry users[MAX_USERS];
    size_t user_count;
    uint32_t user_hash[MAX_USERS];
    uint16_t user_index[USER_INDEX_SLOTS];

    pthread_rwlock_t rwlock;
};

/**
 * @brief Find a role by name (caller must hold at least a read lock).
 */
static int find_role_index(const GV_RBACManager *mgr, const char *name) {
    for (size_t i = 0; i < mgr->role_count; i++) {
        if (strcmp(mgr->roles[i].name, name) == 0) {
            return (int)i;
        }
    }
    return -1;
}

/** @brief Take the write lock and find a role; -1 when absent, with the lock released. */
static int wrlock_role(GV_RBACManager *mgr, const char *name) {
    pthread_rwlock_wrlock(&mgr->rwlock);
    int idx = find_role_index(mgr, name);
    if (idx < 0) pthread_rwlock_unlock(&mgr->rwlock);
    return idx;
}

/**
 * @brief Find a user by id (caller must hold at least a read lock).
 */
static UserEntry *find_user(const GV_RBACManager *mgr, const char *user_id) {
    uint32_t h = gv_fnv1a(user_id, strlen(user_id));
    for (size_t probe = 0; probe < USER_INDEX_SLOTS; probe++) {
        uint16_t slot = mgr->user_index[(h + probe) & (USER_INDEX_SLOTS - 1)];
        if (slot == 0) break;
        size_t i = (size_t)slot - 1;
        if (mgr->user_hash[i] == h && strcmp(mgr->users[i].user_id, user_id) == 0) {
            return (UserEntry *)&mgr->users[i];
        }
    }
    return NULL;
}

/** @brief Register users[@p ui] in the hash index (caller holds the write lock). */
static void index_user(GV_RBACManager *mgr, size_t ui) {
    uint32_t h = gv_fnv1a(mgr->users[ui].user_id, strlen(mgr->users[ui].user_id));
    mgr->user_hash[ui] = h;
    for (size_t probe = 0; probe < USER_INDEX_SLOTS; probe++) {
        uint16_t *slot = &mgr->user_index[(h + probe) & (USER_INDEX_SLOTS - 1)];
        if (*slot == 0) {
            *slot = (uint16_t)(ui + 1);
            return;
        }
    }
}

/** @brief Rule "*" matches everything, "prefix*" matches names starting with prefix, else exact; target "*" (global) only matches "*". */
static int resource_matches(const char *rule_resource, const char *target) {
    if (strcmp(rule_resource, "*") == 0) return 1;
    if (target == NULL || strcmp(target, "*") == 0) return 0;
    size_t rlen = strlen(rule_resource);
    if (rlen > 1 && rule_resource[rlen - 1] == '*') {
        return strncmp(rule_resource, target, rlen - 1) == 0;
    }
    return strcmp(rule_resource, target) == 0;
}

/**
 * @brief 1 when the role grants @p required on the resource, itself or through at most
 * MAX_INHERITANCE_DEPTH parents.
 */
static int role_grants(const GV_RBACManager *mgr, int role_idx,
                       const char *resource, uint32_t required, int depth) {
    if (role_idx < 0 || role_idx >= (int)mgr->role_count) return 0;
    if (depth > MAX_INHERITANCE_DEPTH) return 0;

    const RoleEntry *role = &mgr->roles[role_idx];

    for (size_t i = 0; i < role->rule_count; i++) {
        if (resource_matches(role->rules[i].resource, resource)) {
            if ((role->rules[i].permissions & required) == required) {
                return 1;
            }
        }
    }

    if (role->parent_index >= 0) {
        return role_grants(mgr, role->parent_index, resource, required, depth + 1);
    }

    return 0;
}

/**
 * @brief Write a JSON-escaped string to file.
 */
static void write_json_string(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const char *p = s; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', fp);
        if ((unsigned char)*p < 0x20) fprintf(fp, "\\u%04x", (unsigned)*p);
        else fputc(*p, fp);
    }
    fputc('"', fp);
}

static void free_strings(char **list, size_t count) {
    for (size_t i = 0; i < count; i++) gv_free(list[i]);
}

GV_RBACManager *rbac_create(void) {
    GV_RBACManager *mgr = gv_calloc(1, sizeof(GV_RBACManager));
    if (!mgr) return NULL;

    if (pthread_rwlock_init(&mgr->rwlock, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

void rbac_destroy(GV_RBACManager *mgr) {
    if (!mgr) return;

    for (size_t i = 0; i < mgr->role_count; i++) {
        gv_free(mgr->roles[i].name);
        for (size_t j = 0; j < mgr->roles[i].rule_count; j++) {
            gv_free(mgr->roles[i].rules[j].resource);
        }
    }

    for (size_t i = 0; i < mgr->user_count; i++) {
        gv_free(mgr->users[i].user_id);
        for (size_t j = 0; j < mgr->users[i].role_count; j++) {
            gv_free(mgr->users[i].role_names[j]);
        }
    }

    pthread_rwlock_destroy(&mgr->rwlock);
    gv_free(mgr);
}

int rbac_create_role(GV_RBACManager *mgr, const char *role_name) {
    if (!mgr || !role_name) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    if (find_role_index(mgr, role_name) >= 0) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    if (mgr->role_count >= MAX_ROLES) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    RoleEntry *role = &mgr->roles[mgr->role_count];
    role->name = gv_dup_cstr(role_name);
    if (!role->name) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }
    role->rule_count = 0;
    role->parent_index = -1;
    mgr->role_count++;

    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

int rbac_delete_role(GV_RBACManager *mgr, const char *role_name) {
    if (!mgr || !role_name) return -1;

    int idx = wrlock_role(mgr, role_name);
    if (idx < 0) return -1;

    for (size_t u = 0; u < mgr->user_count; u++) {
        UserEntry *user = &mgr->users[u];
        size_t kept = 0;
        for (size_t r = 0; r < user->role_count; r++) {
            if (strcmp(user->role_names[r], role_name) == 0) {
                gv_free(user->role_names[r]);
            } else {
                user->role_names[kept++] = user->role_names[r];
            }
        }
        for (size_t r = kept; r < user->role_count; r++) user->role_names[r] = NULL;
        user->role_count = kept;
    }

    gv_free(mgr->roles[idx].name);
    for (size_t j = 0; j < mgr->roles[idx].rule_count; j++) {
        gv_free(mgr->roles[idx].rules[j].resource);
    }

    for (size_t i = 0; i < mgr->role_count; i++) {
        if ((int)i == idx) continue;
        if (mgr->roles[i].parent_index == idx) {
            mgr->roles[i].parent_index = -1;
        } else if (mgr->roles[i].parent_index > idx) {
            mgr->roles[i].parent_index--;
        }
    }

    for (size_t k = (size_t)idx; k < mgr->role_count - 1; k++) {
        mgr->roles[k] = mgr->roles[k + 1];
    }
    mgr->role_count--;

    memset(&mgr->roles[mgr->role_count], 0, sizeof(RoleEntry));

    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

int rbac_add_rule(GV_RBACManager *mgr, const char *role_name,
                      const char *resource, uint32_t permissions) {
    if (!mgr || !role_name || !resource) return -1;

    int idx = wrlock_role(mgr, role_name);
    if (idx < 0) return -1;

    RoleEntry *role = &mgr->roles[idx];

    for (size_t i = 0; i < role->rule_count; i++) {
        if (strcmp(role->rules[i].resource, resource) == 0) {
            role->rules[i].permissions = permissions;
            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    char *copy = role->rule_count < MAX_RULES_PER_ROLE ? gv_dup_cstr(resource) : NULL;
    if (copy) role->rules[role->rule_count++] = (RuleEntry){copy, permissions};

    pthread_rwlock_unlock(&mgr->rwlock);
    return copy ? 0 : -1;
}

int rbac_remove_rule(GV_RBACManager *mgr, const char *role_name,
                         const char *resource) {
    if (!mgr || !role_name || !resource) return -1;

    int idx = wrlock_role(mgr, role_name);
    if (idx < 0) return -1;

    RoleEntry *role = &mgr->roles[idx];

    for (size_t i = 0; i < role->rule_count; i++) {
        if (strcmp(role->rules[i].resource, resource) == 0) {
            gv_free(role->rules[i].resource);
            for (size_t k = i; k < role->rule_count - 1; k++) {
                role->rules[k] = role->rules[k + 1];
            }
            role->rule_count--;
            memset(&role->rules[role->rule_count], 0, sizeof(RuleEntry));
            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return -1;
}

int rbac_set_inheritance(GV_RBACManager *mgr, const char *role_name,
                             const char *parent_role) {
    if (!mgr || !role_name) return -1;

    int child_idx = wrlock_role(mgr, role_name);
    if (child_idx < 0) return -1;

    if (!parent_role) {
        mgr->roles[child_idx].parent_index = -1;
        pthread_rwlock_unlock(&mgr->rwlock);
        return 0;
    }

    int parent_idx = find_role_index(mgr, parent_role);
    if (parent_idx < 0 || child_idx == parent_idx) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    int cur = parent_idx;
    int depth = 0;
    while (cur >= 0 && depth < MAX_INHERITANCE_DEPTH) {
        if (cur == child_idx) {
            pthread_rwlock_unlock(&mgr->rwlock);
            return -1;
        }
        cur = mgr->roles[cur].parent_index;
        depth++;
    }

    mgr->roles[child_idx].parent_index = parent_idx;

    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

int rbac_assign_role(GV_RBACManager *mgr, const char *user_id,
                         const char *role_name) {
    if (!mgr || !user_id || !role_name) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    if (find_role_index(mgr, role_name) < 0) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    UserEntry *user = find_user(mgr, user_id);
    if (!user) {
        if (mgr->user_count >= MAX_USERS) {
            pthread_rwlock_unlock(&mgr->rwlock);
            return -1;
        }
        user = &mgr->users[mgr->user_count];
        user->user_id = gv_dup_cstr(user_id);
        if (!user->user_id) {
            pthread_rwlock_unlock(&mgr->rwlock);
            return -1;
        }
        user->role_count = 0;
        index_user(mgr, mgr->user_count);
        mgr->user_count++;
    }

    for (size_t i = 0; i < user->role_count; i++) {
        if (strcmp(user->role_names[i], role_name) == 0) {
            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    if (user->role_count >= MAX_ROLES_PER_USER) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    user->role_names[user->role_count] = gv_dup_cstr(role_name);
    if (!user->role_names[user->role_count]) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }
    user->role_count++;

    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

int rbac_revoke_role(GV_RBACManager *mgr, const char *user_id,
                         const char *role_name) {
    if (!mgr || !user_id || !role_name) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    UserEntry *user = find_user(mgr, user_id);
    if (!user) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    for (size_t i = 0; i < user->role_count; i++) {
        if (strcmp(user->role_names[i], role_name) == 0) {
            gv_free(user->role_names[i]);
            for (size_t k = i; k < user->role_count - 1; k++) {
                user->role_names[k] = user->role_names[k + 1];
            }
            user->role_count--;
            user->role_names[user->role_count] = NULL;
            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return -1;
}

int rbac_get_user_roles(const GV_RBACManager *mgr, const char *user_id,
                            char ***out_roles, size_t *out_count) {
    if (!mgr || !user_id || !out_roles || !out_count) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&mgr->rwlock);

    const UserEntry *user = find_user(mgr, user_id);
    if (!user || user->role_count == 0) {
        *out_roles = NULL;
        *out_count = 0;
        pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
        return 0;
    }

    *out_count = user->role_count;
    *out_roles = gv_alloc(user->role_count * sizeof(char *));
    if (!*out_roles) {
        *out_count = 0;
        pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
        return -1;
    }

    for (size_t i = 0; i < user->role_count; i++) {
        (*out_roles)[i] = gv_dup_cstr(user->role_names[i]);
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
    return 0;
}

int rbac_check(const GV_RBACManager *mgr, const char *user_id,
                   const char *resource, GV_Permission required) {
    return rbac_check_matched(mgr, user_id, resource, required, NULL, 0);
}

int rbac_list_roles(const GV_RBACManager *mgr, char ***out_names,
                        size_t *out_count) {
    if (!mgr || !out_names || !out_count) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&mgr->rwlock);

    *out_count = mgr->role_count;
    if (mgr->role_count == 0) {
        *out_names = NULL;
        pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
        return 0;
    }

    *out_names = gv_alloc(mgr->role_count * sizeof(char *));
    if (!*out_names) {
        *out_count = 0;
        pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
        return -1;
    }

    for (size_t i = 0; i < mgr->role_count; i++) {
        (*out_names)[i] = gv_dup_cstr(mgr->roles[i].name);
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
    return 0;
}

void rbac_free_string_list(char **list, size_t count) {
    if (!list) return;
    free_strings(list, count);
    gv_free(list);
}

int rbac_init_defaults(GV_RBACManager *mgr) {
    if (!mgr) return -1;

    if (rbac_create_role(mgr, "admin") != 0) return -1;
    if (rbac_add_rule(mgr, "admin", "*", GV_PERM_ALL) != 0) return -1;

    if (rbac_create_role(mgr, "writer") != 0) return -1;
    if (rbac_add_rule(mgr, "writer", "*", GV_PERM_READ | GV_PERM_WRITE) != 0) return -1;

    if (rbac_create_role(mgr, "reader") != 0) return -1;
    if (rbac_add_rule(mgr, "reader", "*", GV_PERM_READ) != 0) return -1;

    return 0;
}

int rbac_save(const GV_RBACManager *mgr, const char *filepath) {
    if (!mgr || !filepath) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&mgr->rwlock);

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, filepath);
    if (!fp) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
        return -1;
    }

    fprintf(fp, "{\n");

    fprintf(fp, "  \"roles\": [\n");
    for (size_t i = 0; i < mgr->role_count; i++) {
        const RoleEntry *role = &mgr->roles[i];
        fprintf(fp, "    {\n");
        fprintf(fp, "      \"name\": ");
        write_json_string(fp, role->name);
        fprintf(fp, ",\n");

        fprintf(fp, "      \"inherits\": ");
        if (role->parent_index >= 0 && role->parent_index < (int)mgr->role_count) {
            write_json_string(fp, mgr->roles[role->parent_index].name);
        } else {
            fprintf(fp, "\"none\"");
        }
        fprintf(fp, ",\n");

        fprintf(fp, "      \"rules\": [\n");
        for (size_t j = 0; j < role->rule_count; j++) {
            fprintf(fp, "        { \"resource\": ");
            write_json_string(fp, role->rules[j].resource);
            fprintf(fp, ", \"permissions\": %u }", role->rules[j].permissions);
            if (j + 1 < role->rule_count) fprintf(fp, ",");
            fprintf(fp, "\n");
        }
        fprintf(fp, "      ]\n");

        fprintf(fp, "    }");
        if (i + 1 < mgr->role_count) fprintf(fp, ",");
        fprintf(fp, "\n");
    }
    fprintf(fp, "  ],\n");

    fprintf(fp, "  \"users\": [\n");
    for (size_t i = 0; i < mgr->user_count; i++) {
        const UserEntry *user = &mgr->users[i];
        fprintf(fp, "    {\n");
        fprintf(fp, "      \"user_id\": ");
        write_json_string(fp, user->user_id);
        fprintf(fp, ",\n");

        fprintf(fp, "      \"roles\": [");
        for (size_t j = 0; j < user->role_count; j++) {
            if (j > 0) fprintf(fp, ", ");
            write_json_string(fp, user->role_names[j]);
        }
        fprintf(fp, "]\n");

        fprintf(fp, "    }");
        if (i + 1 < mgr->user_count) fprintf(fp, ",");
        fprintf(fp, "\n");
    }
    fprintf(fp, "  ]\n");

    fprintf(fp, "}\n");

    int rc = gv_atomic_commit(&af, !ferror(fp));

    pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
    return rc;
}

/** @brief 1 when @p value is an array or absent. */
static int is_list(const GV_JsonValue *value) {
    return value == NULL || gv_json_is_array(value);
}

/** @brief Add a saved role and its rules; 0, or -1 when the entry is malformed. */
static int load_role(GV_RBACManager *mgr, const GV_JsonValue *role) {
    const char *name = gv_json_get_string_path(role, "name");
    const GV_JsonValue *rules = gv_json_object_get(role, "rules");
    if (!is_list(rules) || rbac_create_role(mgr, name) != 0) return -1;
    for (size_t i = 0; i < gv_json_array_length(rules); i++) {
        const GV_JsonValue *rule = gv_json_array_get(rules, i);
        double permissions = 0;
        if (gv_json_get_number(gv_json_object_get(rule, "permissions"), &permissions) != GV_JSON_OK ||
            !(permissions >= 0 && permissions <= UINT32_MAX) ||
            rbac_add_rule(mgr, name, gv_json_get_string_path(rule, "resource"), (uint32_t)permissions) != 0) return -1;
    }
    return 0;
}

/** @brief Assign a saved user the roles that exist; 0, or -1 when the entry is malformed. */
static int load_user(GV_RBACManager *mgr, const GV_JsonValue *user) {
    const char *user_id = gv_json_get_string_path(user, "user_id");
    const GV_JsonValue *roles = gv_json_object_get(user, "roles");
    if (!user_id || !is_list(roles)) return -1;
    for (size_t i = 0; i < gv_json_array_length(roles); i++) {
        const char *role = gv_json_get_string(gv_json_array_get(roles, i));
        if (!role || (find_role_index(mgr, role) >= 0 && rbac_assign_role(mgr, user_id, role) != 0)) return -1;
    }
    return 0;
}

GV_RBACManager *rbac_load(const char *filepath) {
    if (!filepath) return NULL;

    FILE *fp = fopen(filepath, "r");
    if (!fp) return NULL;

    (void)fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    if (fsize <= 0) { fclose(fp); return NULL; }
    (void)fseek(fp, 0, SEEK_SET);

    char *data = gv_alloc((size_t)fsize + 1);
    if (!data) { fclose(fp); return NULL; }

    size_t nread = fread(data, 1, (size_t)fsize, fp);
    fclose(fp);
    data[nread] = '\0';

    GV_JsonValue *doc = gv_json_parse(data, NULL);
    gv_free(data);
    const GV_JsonValue *roles = gv_json_object_get(doc, "roles"), *users = gv_json_object_get(doc, "users");
    GV_RBACManager *mgr = gv_json_is_object(doc) && is_list(roles) && is_list(users) ? rbac_create() : NULL;

    int rc = mgr ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < gv_json_array_length(roles); i++) {
        rc = load_role(mgr, gv_json_array_get(roles, i));
    }
    for (size_t i = 0; rc == 0 && i < gv_json_array_length(roles); i++) {
        const char *parent = gv_json_get_string_path(gv_json_array_get(roles, i), "inherits");
        if (parent && strcmp(parent, "none") != 0) (void)rbac_set_inheritance(mgr, mgr->roles[i].name, parent);
    }
    for (size_t i = 0; rc == 0 && i < gv_json_array_length(users); i++) {
        rc = load_user(mgr, gv_json_array_get(users, i));
    }
    gv_json_free(doc);
    if (rc == 0) return mgr;
    rbac_destroy(mgr);
    return NULL;
}

int rbac_check_matched(const GV_RBACManager *mgr, const char *user_id,
                       const char *resource, GV_Permission required,
                       char *matched_role, size_t matched_size) {
    if (matched_role && matched_size > 0) matched_role[0] = '\0';
    if (!mgr || !user_id || !resource) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&mgr->rwlock);
    const UserEntry *user = find_user(mgr, user_id);
    int granted = 0;
    for (size_t i = 0; user && i < user->role_count && !granted; i++) {
        int role_idx = find_role_index(mgr, user->role_names[i]);
        if (role_idx >= 0 && role_grants(mgr, role_idx, resource, (uint32_t)required, 0)) {
            granted = 1;
            if (matched_role && matched_size > 0) {
                snprintf(matched_role, matched_size, "%s", mgr->roles[role_idx].name);
            }
        }
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
    return granted;
}

int rbac_has_role(const GV_RBACManager *mgr, const char *role_name) {
    if (!mgr || !role_name) return 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&mgr->rwlock);
    int found = find_role_index(mgr, role_name) >= 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
    return found;
}

int rbac_clear_rules(GV_RBACManager *mgr, const char *role_name) {
    if (!mgr || !role_name) return -1;
    int idx = wrlock_role(mgr, role_name);
    if (idx < 0) return -1;
    RoleEntry *role = &mgr->roles[idx];
    for (size_t i = 0; i < role->rule_count; i++) {
        gv_free(role->rules[i].resource);
        role->rules[i].resource = NULL;
    }
    role->rule_count = 0;
    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

int rbac_replace_rules(GV_RBACManager *mgr, const char *role_name,
                       const GV_RBACRule *rules, size_t count, int create) {
    if (!mgr || !role_name || (count > 0 && !rules) || count > MAX_RULES_PER_ROLE) return -1;

    RuleEntry fresh[MAX_RULES_PER_ROLE];
    size_t n = 0;
    char *name_copy = NULL;
    int rc = -1;
    for (size_t i = 0; i < count; i++) {
        if (!rules[i].resource) goto out;
        size_t dup = n;
        for (size_t j = 0; j < n; j++) {
            if (strcmp(fresh[j].resource, rules[i].resource) == 0) { dup = j; break; }
        }
        if (dup < n) {
            fresh[dup].permissions = rules[i].permissions;
            continue;
        }
        fresh[n].resource = gv_dup_cstr(rules[i].resource);
        if (!fresh[n].resource) goto out;
        fresh[n].permissions = rules[i].permissions;
        n++;
    }
    if (create && !(name_copy = gv_dup_cstr(role_name))) goto out;

    pthread_rwlock_wrlock(&mgr->rwlock);
    int idx = find_role_index(mgr, role_name);
    if (idx < 0 && create && mgr->role_count < MAX_ROLES) {
        idx = (int)mgr->role_count++;
        memset(&mgr->roles[idx], 0, sizeof(RoleEntry));
        mgr->roles[idx].name = name_copy;
        mgr->roles[idx].parent_index = -1;
        name_copy = NULL;
    }
    if (idx >= 0) {
        RoleEntry *role = &mgr->roles[idx];
        for (size_t i = 0; i < role->rule_count; i++) gv_free(role->rules[i].resource);
        memset(role->rules, 0, sizeof(role->rules));
        memcpy(role->rules, fresh, n * sizeof(RuleEntry));
        role->rule_count = n;
        n = 0;
        rc = 0;
    }
    pthread_rwlock_unlock(&mgr->rwlock);

out:
    for (size_t i = 0; i < n; i++) gv_free(fresh[i].resource);
    gv_free(name_copy);
    return rc;
}

int rbac_get_role_rules(const GV_RBACManager *mgr, const char *role_name,
                        GV_RBACRule **out_rules, size_t *out_count) {
    if (!mgr || !role_name || !out_rules || !out_count) return -1;
    *out_rules = NULL;
    *out_count = 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&mgr->rwlock);
    int idx = find_role_index(mgr, role_name);
    if (idx < 0) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
        return -1;
    }
    const RoleEntry *role = &mgr->roles[idx];
    int rc = 0;
    if (role->rule_count > 0) {
        GV_RBACRule *rules = gv_calloc(role->rule_count, sizeof(GV_RBACRule));
        if (!rules) {
            rc = -1;
        } else {
            for (size_t i = 0; i < role->rule_count; i++) {
                rules[i].resource = gv_dup_cstr(role->rules[i].resource);
                rules[i].permissions = role->rules[i].permissions;
                if (!rules[i].resource) rc = -1;
            }
            if (rc == 0) {
                *out_rules = rules;
                *out_count = role->rule_count;
            } else {
                rbac_free_rules(rules, role->rule_count);
            }
        }
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&mgr->rwlock);
    return rc;
}

void rbac_free_rules(GV_RBACRule *rules, size_t count) {
    if (!rules) return;
    for (size_t i = 0; i < count; i++) gv_free(rules[i].resource);
    gv_free(rules);
}
