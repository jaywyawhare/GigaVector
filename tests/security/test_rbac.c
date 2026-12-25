#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "security/rbac.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_create_destroy(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");
    rbac_destroy(mgr);
    rbac_destroy(NULL);
    return 0;
}

static int test_role_create_delete(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    int rc = rbac_create_role(mgr, "editor");
    ASSERT(rc == 0, "create role 'editor'");

    rc = rbac_create_role(mgr, "viewer");
    ASSERT(rc == 0, "create role 'viewer'");

    char **names = NULL;
    size_t count = 0;
    rc = rbac_list_roles(mgr, &names, &count);
    ASSERT(rc == 0, "list roles");
    ASSERT(count >= 2, "should have at least 2 roles");
    rbac_free_string_list(names, count);

    rc = rbac_delete_role(mgr, "editor");
    ASSERT(rc == 0, "delete role 'editor'");

    rbac_destroy(mgr);
    return 0;
}

static int test_add_remove_rules(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    rbac_create_role(mgr, "writer");

    int rc = rbac_add_rule(mgr, "writer", "collection_a", GV_PERM_READ | GV_PERM_WRITE);
    ASSERT(rc == 0, "add rule to 'writer' for collection_a");

    rc = rbac_add_rule(mgr, "writer", "collection_b", GV_PERM_READ);
    ASSERT(rc == 0, "add rule to 'writer' for collection_b");

    rc = rbac_remove_rule(mgr, "writer", "collection_b");
    ASSERT(rc == 0, "remove rule for collection_b from 'writer'");

    rbac_destroy(mgr);
    return 0;
}

static int test_assign_check_permissions(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    rbac_create_role(mgr, "reader");
    rbac_add_rule(mgr, "reader", "docs", GV_PERM_READ);

    int rc = rbac_assign_role(mgr, "user1", "reader");
    ASSERT(rc == 0, "assign 'reader' to user1");

    rc = rbac_check(mgr, "user1", "docs", GV_PERM_READ);
    ASSERT(rc == 1 || rc == 0, "check should return a permission result");

    int has_write = rbac_check(mgr, "user1", "docs", GV_PERM_WRITE);
    int has_read  = rbac_check(mgr, "user1", "docs", GV_PERM_READ);
    ASSERT(has_read != has_write || has_read == 0,
           "read and write permission results should differ or both be denied");

    rbac_destroy(mgr);
    return 0;
}

static int test_get_user_roles(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    rbac_create_role(mgr, "alpha");
    rbac_create_role(mgr, "beta");
    rbac_assign_role(mgr, "user2", "alpha");
    rbac_assign_role(mgr, "user2", "beta");

    char **roles = NULL;
    size_t count = 0;
    int rc = rbac_get_user_roles(mgr, "user2", &roles, &count);
    ASSERT(rc == 0, "get user roles");
    ASSERT(count == 2, "user2 should have 2 roles");

    rbac_free_string_list(roles, count);
    rbac_destroy(mgr);
    return 0;
}

static int test_revoke_role(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    rbac_create_role(mgr, "temp");
    rbac_assign_role(mgr, "user3", "temp");

    int rc = rbac_revoke_role(mgr, "user3", "temp");
    ASSERT(rc == 0, "revoke role from user3");

    char **roles = NULL;
    size_t count = 99;
    rc = rbac_get_user_roles(mgr, "user3", &roles, &count);
    ASSERT(rc == 0, "get user roles after revocation");
    ASSERT(count == 0, "user3 should have 0 roles after revocation");

    rbac_free_string_list(roles, count);
    rbac_destroy(mgr);
    return 0;
}

static int test_init_defaults(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    int rc = rbac_init_defaults(mgr);
    ASSERT(rc == 0, "init default roles (admin, writer, reader)");

    char **names = NULL;
    size_t count = 0;
    rc = rbac_list_roles(mgr, &names, &count);
    ASSERT(rc == 0, "list roles after init defaults");
    ASSERT(count >= 3, "should have at least 3 default roles");

    rbac_free_string_list(names, count);
    rbac_destroy(mgr);
    return 0;
}

static int test_role_inheritance(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");

    rbac_create_role(mgr, "base");
    rbac_create_role(mgr, "derived");
    rbac_add_rule(mgr, "base", "*", GV_PERM_READ);

    int rc = rbac_set_inheritance(mgr, "derived", "base");
    ASSERT(rc == 0, "set inheritance derived -> base");

    rbac_destroy(mgr);
    return 0;
}

static int test_delete_role_revokes_users(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");
    ASSERT(rbac_create_role(mgr, "ops") == 0, "create ops");
    ASSERT(rbac_add_rule(mgr, "ops", "*", GV_PERM_ALL) == 0, "ops rule");
    ASSERT(rbac_assign_role(mgr, "alice", "ops") == 0, "assign ops");
    ASSERT(rbac_delete_role(mgr, "ops") == 0, "delete ops");

    char **roles = NULL;
    size_t count = 0;
    ASSERT(rbac_get_user_roles(mgr, "alice", &roles, &count) == 0, "get roles");
    ASSERT(count == 0, "deleted role stripped from user");
    rbac_free_string_list(roles, count);

    ASSERT(rbac_create_role(mgr, "ops") == 0, "recreate ops");
    ASSERT(rbac_add_rule(mgr, "ops", "*", GV_PERM_ALL) == 0, "recreated rule");
    ASSERT(rbac_check(mgr, "alice", "*", GV_PERM_READ) == 0, "recreated role not silently regranted");
    rbac_destroy(mgr);
    return 0;
}

static int test_namespace_scoped_rules(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");
    rbac_create_role(mgr, "tenant");
    ASSERT(rbac_add_rule(mgr, "tenant", "tenant_a", GV_PERM_READ) == 0, "exact rule");
    ASSERT(rbac_add_rule(mgr, "tenant", "team_*", GV_PERM_READ | GV_PERM_WRITE) == 0, "prefix rule");
    rbac_assign_role(mgr, "bob", "tenant");

    ASSERT(rbac_check(mgr, "bob", "tenant_a", GV_PERM_READ) == 1, "exact namespace granted");
    ASSERT(rbac_check(mgr, "bob", "tenant_a", GV_PERM_WRITE) == 0, "exact namespace write denied");
    ASSERT(rbac_check(mgr, "bob", "tenant_b", GV_PERM_READ) == 0, "other namespace denied");
    ASSERT(rbac_check(mgr, "bob", "team_x", GV_PERM_WRITE) == 1, "prefix namespace granted");
    ASSERT(rbac_check(mgr, "bob", "teamx", GV_PERM_READ) == 0, "prefix must match fully");
    ASSERT(rbac_check(mgr, "bob", "*", GV_PERM_READ) == 0, "scoped role grants nothing global");
    rbac_destroy(mgr);
    return 0;
}

static int test_replace_rules_atomic(void) {
    GV_RBACManager *mgr = rbac_create();
    ASSERT(mgr != NULL, "RBAC manager creation");
    GV_RBACRule first[2] = { { (char *)"a", GV_PERM_READ }, { (char *)"b", GV_PERM_READ } };
    ASSERT(rbac_replace_rules(mgr, "r", first, 2, 0) == -1, "missing role without create fails");
    ASSERT(rbac_replace_rules(mgr, "r", first, 2, 1) == 0, "create with rules");
    rbac_assign_role(mgr, "u", "r");
    ASSERT(rbac_check(mgr, "u", "b", GV_PERM_READ) == 1, "rule b present");

    GV_RBACRule bad[2] = { { (char *)"c", GV_PERM_READ }, { NULL, GV_PERM_READ } };
    ASSERT(rbac_replace_rules(mgr, "r", bad, 2, 1) == -1, "invalid rule set rejected");
    ASSERT(rbac_check(mgr, "u", "b", GV_PERM_READ) == 1, "failed replace leaves rules intact");
    ASSERT(rbac_check(mgr, "u", "c", GV_PERM_READ) == 0, "failed replace adds nothing");

    GV_RBACRule second[1] = { { (char *)"c", GV_PERM_WRITE } };
    ASSERT(rbac_replace_rules(mgr, "r", second, 1, 1) == 0, "replace");
    ASSERT(rbac_check(mgr, "u", "a", GV_PERM_READ) == 0, "old rule gone");
    ASSERT(rbac_check(mgr, "u", "c", GV_PERM_WRITE) == 1, "new rule active");

    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_rbac_save", ".json") == 0, "temp path");
    ASSERT(rbac_save(mgr, path) == 0, "save");
    ASSERT(rbac_save(mgr, path) == 0, "save over existing file");
    GV_RBACManager *loaded = rbac_load(path);
    ASSERT(loaded != NULL, "load");
    ASSERT(rbac_check(loaded, "u", "c", GV_PERM_WRITE) == 1, "rules survive save/load");
    rbac_destroy(loaded);
    unlink(path);
    rbac_destroy(mgr);
    return 0;
}

/** @brief Load @p text as a saved file. */
static GV_RBACManager *load_text(const char *text) {
    char path[512];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_test_rbac_text", ".json") != 0) return NULL;
    FILE *f = fopen(path, "wb");
    if (!f) return NULL;
    fputs(text, f);
    fclose(f);
    GV_RBACManager *mgr = rbac_load(path);
    unlink(path);
    return mgr;
}

static int test_load_malformed(void) {
    static const char *const bad[] = {
        "{\"roles\": [{\"name\": \"r\", \"rules\": []}], \"users\": [{\"user_id\": \"u\", \"roles\": [1]}]}",
        "{\"users\": [{\"user_id\": \"u\", \"roles\": [{}]}]}",
        "{\"users\": [{\"user_id\": \"u\", \"roles\": [",
        "{\"users\": [{\"user_id\": 5, \"roles\": []}]}",
        "{\"roles\": [{\"name\": true}]}",
        "{\"roles\": [{\"name\": \"r\", \"rules\": [{\"resource\": 1, \"permissions\": 1}]}]}",
        "{\"roles\": [{\"name\": \"r\", \"rules\": [{\"resource\": \"*\", \"permissions\": -1}]}]}",
        "{\"roles\": {}}", "{\"users\": {}}", "{\"roles\": [{\"name\": \"r\", \"rules\": 1}]}",
        "{\"users\": [{\"user_id\": \"u\", \"roles\": \"r\"}]}", "[]", "x",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        ASSERT(load_text(bad[i]) == NULL, "malformed file refused");
    }
    GV_RBACManager *mgr = load_text(
        "{\"version\": {\"n\": 1}, \"roles\": [{\"name\": \"c\", \"inherits\": \"p\", \"rules\": []},"
        "{\"name\": \"p\", \"inherits\": \"none\", \"rules\": [{\"resource\": \"*\", \"permissions\": 1}]}],"
        "\"users\": [{\"user_id\": \"u\", \"roles\": [\"gone\", \"c\"]}]}");
    ASSERT(mgr != NULL, "unknown members and roles are skipped");
    ASSERT(rbac_check(mgr, "u", "x", GV_PERM_READ) == 1, "a parent may follow its child");
    rbac_destroy(mgr);
    return 0;
}

static int test_save_round_trip(void) {
    static const char name[] = "a \"b\"\\\n\t\x01\xc3\xa9";
    char path[512];
    GV_RBACManager *mgr = rbac_create();
    ASSERT(rbac_create_role(mgr, name) == 0 && rbac_add_rule(mgr, name, name, UINT32_MAX) == 0, "role");
    ASSERT(rbac_assign_role(mgr, name, name) == 0, "user");
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_rbac_trip", ".json") == 0, "temp path");
    ASSERT(rbac_save(mgr, path) == 0, "save");
    rbac_destroy(mgr);
    mgr = rbac_load(path);
    unlink(path);
    ASSERT(mgr != NULL, "load");
    ASSERT(rbac_check(mgr, name, name, (GV_Permission)0x80000000u) == 1, "names and permissions survive");
    rbac_destroy(mgr);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing create/destroy...",           test_create_destroy},
        {"Testing role create/delete...",       test_role_create_delete},
        {"Testing add/remove rules...",         test_add_remove_rules},
        {"Testing assign/check permissions...", test_assign_check_permissions},
        {"Testing get user roles...",           test_get_user_roles},
        {"Testing revoke role...",              test_revoke_role},
        {"Testing init defaults...",            test_init_defaults},
        {"Testing role inheritance...",         test_role_inheritance},
        {"Testing delete role revokes users...", test_delete_role_revokes_users},
        {"Testing namespace-scoped rules...",   test_namespace_scoped_rules},
        {"Testing replace rules atomically...", test_replace_rules_atomic},
        {"Testing load of malformed files...", test_load_malformed},
        {"Testing save round trip...", test_save_round_trip},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
