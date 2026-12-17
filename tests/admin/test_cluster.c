#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "admin/cluster.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_config_init(void) {
    GV_ClusterConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    cluster_config_init(&cfg);

    /* Verify defaults are set (non-garbage) */
    ASSERT(cfg.heartbeat_interval_ms > 0, "heartbeat_interval_ms should be positive");
    ASSERT(cfg.failure_timeout_ms > 0, "failure_timeout_ms should be positive");
    ASSERT(cfg.role == GV_NODE_DATA || cfg.role == GV_NODE_COORDINATOR || cfg.role == GV_NODE_QUERY,
           "role should be a valid GV_NodeRole");
    return 0;
}

static int test_create_destroy(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "test-node-1";
    cfg.listen_address = "127.0.0.1:7000";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "cluster_create should succeed");

    cluster_destroy(cluster);
    return 0;
}

static int test_destroy_null(void) {
    cluster_destroy(NULL);
    return 0;
}

static int test_create_coordinator(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "coordinator-1";
    cfg.listen_address = "127.0.0.1:7001";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_COORDINATOR;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create coordinator node should succeed");

    cluster_destroy(cluster);
    return 0;
}

static int test_create_query_node(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "query-1";
    cfg.listen_address = "127.0.0.1:7002";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_QUERY;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create query node should succeed");

    cluster_destroy(cluster);
    return 0;
}

static int test_get_local_node(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "local-node";
    cfg.listen_address = "127.0.0.1:7003";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    GV_NodeInfo info;
    memset(&info, 0, sizeof(info));
    int rc = cluster_get_local_node(cluster, &info);
    ASSERT(rc == 0, "cluster_get_local_node should succeed");

    if (info.node_id != NULL) {
        ASSERT(strcmp(info.node_id, "local-node") == 0, "local node_id should match config");
    }

    ASSERT(info.role == GV_NODE_DATA, "local node role should be DATA");

    cluster_free_node_info(&info);
    cluster_destroy(cluster);
    return 0;
}

static int test_get_stats(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "stats-node";
    cfg.listen_address = "127.0.0.1:7004";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    GV_ClusterStats stats;
    memset(&stats, 0xFF, sizeof(stats));
    int rc = cluster_get_stats(cluster, &stats);
    ASSERT(rc == 0, "cluster_get_stats should succeed");

    ASSERT(stats.total_nodes >= 1, "total_nodes should be at least 1");
    ASSERT((int64_t)stats.active_nodes >= 0, "active_nodes should be non-negative");

    cluster_destroy(cluster);
    return 0;
}

static int test_is_healthy(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "health-node";
    cfg.listen_address = "127.0.0.1:7005";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    int healthy = cluster_is_healthy(cluster);
    ASSERT(healthy == 0 || healthy == 1, "is_healthy should return 0 or 1");

    cluster_destroy(cluster);
    return 0;
}

static int test_list_nodes(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "list-node";
    cfg.listen_address = "127.0.0.1:7006";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    GV_NodeInfo *nodes = NULL;
    size_t count = 0;
    int rc = cluster_list_nodes(cluster, &nodes, &count);
    ASSERT(rc == 0, "cluster_list_nodes should succeed");
    ASSERT(count >= 1, "should have at least 1 node (self)");
    ASSERT(nodes != NULL, "nodes pointer should not be NULL");

    cluster_free_node_list(nodes, count);
    cluster_destroy(cluster);
    return 0;
}

static int test_free_node_list_null(void) {
    cluster_free_node_list(NULL, 0);
    return 0;
}

static int test_get_shard_manager(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "shard-node";
    cfg.listen_address = "127.0.0.1:7007";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    GV_ShardManager *sm = cluster_get_shard_manager(cluster);
    ASSERT(sm != NULL, "cluster_get_shard_manager should return non-NULL");

    cluster_destroy(cluster);
    return 0;
}

static int test_start_stop(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "lifecycle-node";
    cfg.listen_address = "127.0.0.1:7008";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    int rc = cluster_start(cluster);
    ASSERT(rc == 0, "cluster_start should succeed");

    rc = cluster_stop(cluster);
    ASSERT(rc == 0, "cluster_stop should succeed");

    cluster_destroy(cluster);
    return 0;
}

static int test_get_node_by_id(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "lookup-node";
    cfg.listen_address = "127.0.0.1:7009";
    cfg.seed_nodes = NULL;
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");

    GV_NodeInfo info;
    memset(&info, 0, sizeof(info));

    int rc = cluster_get_node(cluster, "lookup-node", &info);
    ASSERT(rc == 0, "cluster_get_node for local node should succeed");

    GV_NodeInfo info2;
    memset(&info2, 0, sizeof(info2));
    rc = cluster_get_node(cluster, "nonexistent-node-xyz", &info2);
    ASSERT(rc != 0, "cluster_get_node for unknown node should fail");

    cluster_free_node_info(&info);
    cluster_destroy(cluster);
    return 0;
}

static int test_config_with_seeds(void) {
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    cfg.node_id = "seeded-node";
    cfg.listen_address = "127.0.0.1:7010";
    cfg.seed_nodes = "127.0.0.1:7000,127.0.0.1:7001";
    cfg.role = GV_NODE_DATA;

    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create with seed nodes should succeed");

    cluster_destroy(cluster);
    return 0;
}

/* Without a cluster secret a node with a listen address refuses to start unless
 * allow_unauthenticated is set; a secret (env or cluster_set_secret) enables it. */
static int test_start_requires_secret(void) {
    unsetenv("GV_CLUSTER_SECRET");
    GV_ClusterConfig cfg;
    cluster_config_init(&cfg);
    ASSERT(cfg.allow_unauthenticated == 0, "secure by default");
    cfg.node_id = "secret-node";
    cfg.listen_address = "127.0.0.1:0";
    GV_Cluster *cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create");
    ASSERT(cluster_start(cluster) != 0, "start without a secret refused");
    ASSERT(cluster_set_secret(cluster, "explicit-secret") == 0, "set secret");
    ASSERT(cluster_start(cluster) == 0, "start with an explicit secret");
    ASSERT(cluster_rpc_port(cluster) != 0, "listener running");
    ASSERT(cluster_set_secret(cluster, "other") != 0, "secret is fixed while the listener runs");
    cluster_stop(cluster);
    cluster_destroy(cluster);

    cfg.allow_unauthenticated = 1;
    cluster = cluster_create(&cfg);
    ASSERT(cluster != NULL, "create insecure");
    ASSERT(cluster_start(cluster) == 0, "allow_unauthenticated starts without a secret");
    cluster_stop(cluster);
    cluster_destroy(cluster);
    setenv("GV_CLUSTER_SECRET", "test-cluster-secret", 1);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    setenv("GV_CLUSTER_SECRET", "test-cluster-secret", 1);
    TestCase tests[] = {
        {"Testing start_requires_secret...", test_start_requires_secret},
        {"Testing config_init...",         test_config_init},
        {"Testing create_destroy...",      test_create_destroy},
        {"Testing destroy_null...",        test_destroy_null},
        {"Testing create_coordinator...",  test_create_coordinator},
        {"Testing create_query_node...",   test_create_query_node},
        {"Testing get_local_node...",      test_get_local_node},
        {"Testing get_stats...",           test_get_stats},
        {"Testing is_healthy...",          test_is_healthy},
        {"Testing list_nodes...",          test_list_nodes},
        {"Testing free_node_list_null...", test_free_node_list_null},
        {"Testing get_shard_manager...",   test_get_shard_manager},
        {"Testing start_stop...",          test_start_stop},
        {"Testing get_node_by_id...",      test_get_node_by_id},
        {"Testing config_with_seeds...",   test_config_with_seeds},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
        else fprintf(stderr, "%s FAILED\n", tests[i].name);
    }
    return passed == n ? 0 : 1;
}
