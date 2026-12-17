/**
 * @file shard.c
 * @brief Shard management implementation.
 */

#include "admin/shard.h"
#include "core/memory.h"
#include "storage/database.h"
#include "schema/metadata.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#define VIRTUAL_NODES_DEFAULT 150

typedef struct {
    uint32_t shard_id;
    char *node_address;
    GV_ShardState state;
    uint64_t vector_count;
    uint64_t capacity;
    uint32_t replica_count;
    uint64_t last_heartbeat;
    GV_Database *local_db;
} ShardEntry;

typedef struct {
    uint32_t hash;
    uint32_t shard_id;
} VirtualNode;

struct GV_ShardManager {
    GV_ShardConfig config;
    ShardEntry *shards;
    size_t shard_count;
    size_t shard_cap;

    /* Consistent hashing ring */
    VirtualNode *ring;
    size_t ring_size;

    /* Rebalancing state */
    int rebalancing;
    double rebalance_progress;
    _Atomic uint64_t cancel_gen;

    pthread_rwlock_t rwlock;
    pthread_mutex_t migrate_mutex;
};

static const GV_ShardConfig DEFAULT_CONFIG = {
    .shard_count = 8,
    .virtual_nodes = VIRTUAL_NODES_DEFAULT,
    .strategy = GV_SHARD_CONSISTENT,
    .replication_factor = 1
};

void shard_config_init(GV_ShardConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}


static uint32_t hash_shard_vnode(uint32_t shard_id, uint32_t vnode) {
    uint64_t val = ((uint64_t)shard_id << 32) | vnode;
    return gv_fnv1a(&val, sizeof(val));
}

static int compare_vnodes(const void *a, const void *b) {
    const VirtualNode *va = (const VirtualNode *)a;
    const VirtualNode *vb = (const VirtualNode *)b;
    if (va->hash < vb->hash) return -1;
    if (va->hash > vb->hash) return 1;
    return 0;
}

static void rebuild_ring(GV_ShardManager *mgr) {
    gv_free(mgr->ring);
    mgr->ring = NULL;
    mgr->ring_size = 0;

    if (mgr->shard_count == 0) return;

    size_t total_vnodes = mgr->shard_count * mgr->config.virtual_nodes;
    mgr->ring = gv_alloc(total_vnodes * sizeof(VirtualNode));
    if (!mgr->ring) return;

    size_t idx = 0;
    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].state == GV_SHARD_OFFLINE) continue;

        for (uint32_t v = 0; v < mgr->config.virtual_nodes; v++) {
            mgr->ring[idx].hash = hash_shard_vnode(mgr->shards[i].shard_id, v);
            mgr->ring[idx].shard_id = mgr->shards[i].shard_id;
            idx++;
        }
    }

    mgr->ring_size = idx;
    qsort(mgr->ring, mgr->ring_size, sizeof(VirtualNode), compare_vnodes);
}

static uint32_t find_shard_in_ring(GV_ShardManager *mgr, uint32_t hash) {
    if (mgr->ring_size == 0) return 0;

    /* Binary search for first node >= hash */
    size_t lo = 0, hi = mgr->ring_size;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (mgr->ring[mid].hash < hash) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    /* Wrap around if past end */
    if (lo >= mgr->ring_size) lo = 0;

    return mgr->ring[lo].shard_id;
}

GV_ShardManager *shard_manager_create(const GV_ShardConfig *config) {
    GV_ShardManager *mgr = gv_calloc(1, sizeof(GV_ShardManager));
    if (!mgr) return NULL;

    mgr->config = config ? *config : DEFAULT_CONFIG;
    /* Guard against a caller-supplied shard_count of 0, which would make the
     * GV_SHARD_HASH modulo (vector_id % shard_count) a division by zero. */
    if (mgr->config.shard_count == 0) mgr->config.shard_count = 1;

    if (pthread_rwlock_init(&mgr->rwlock, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }
    if (pthread_mutex_init(&mgr->migrate_mutex, NULL) != 0) {
        pthread_rwlock_destroy(&mgr->rwlock);
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

void shard_manager_destroy(GV_ShardManager *mgr) {
    if (!mgr) return;

    for (size_t i = 0; i < mgr->shard_count; i++) {
        gv_free(mgr->shards[i].node_address);
    }

    gv_free(mgr->shards);
    gv_free(mgr->ring);
    pthread_mutex_destroy(&mgr->migrate_mutex);
    pthread_rwlock_destroy(&mgr->rwlock);
    gv_free(mgr);
}

int shard_add(GV_ShardManager *mgr, uint32_t shard_id, const char *node_address) {
    if (!mgr || !node_address) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == shard_id) {
            pthread_rwlock_unlock(&mgr->rwlock);
            return -1;
        }
    }

    if (mgr->shard_count == mgr->shard_cap) {
        size_t nc = mgr->shard_cap ? mgr->shard_cap * 2 : 16;
        ShardEntry *ns = (ShardEntry *)gv_realloc(mgr->shards, nc * sizeof(ShardEntry));
        if (!ns) {
            pthread_rwlock_unlock(&mgr->rwlock);
            return -1;
        }
        mgr->shards = ns;
        mgr->shard_cap = nc;
    }

    ShardEntry *entry = &mgr->shards[mgr->shard_count];
    entry->shard_id = shard_id;
    entry->node_address = gv_dup_cstr(node_address);
    entry->state = GV_SHARD_ACTIVE;
    entry->vector_count = 0;
    entry->capacity = 0;
    entry->replica_count = mgr->config.replication_factor;
    entry->last_heartbeat = (uint64_t)time(NULL);
    entry->local_db = NULL;

    mgr->shard_count++;

    rebuild_ring(mgr);

    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

int shard_remove(GV_ShardManager *mgr, uint32_t shard_id) {
    if (!mgr) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == shard_id) {
            gv_free(mgr->shards[i].node_address);

            for (size_t j = i; j < mgr->shard_count - 1; j++) {
                mgr->shards[j] = mgr->shards[j + 1];
            }
            mgr->shard_count--;

            rebuild_ring(mgr);

            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return -1;
}

int shard_for_vector(GV_ShardManager *mgr, uint64_t vector_id) {
    if (!mgr) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    int shard_id;
    if (mgr->config.strategy == GV_SHARD_HASH) {
        /* Simple modulo */
        shard_id = vector_id % mgr->config.shard_count;
    } else {
        /* Consistent hashing */
        uint32_t hash = gv_fnv1a(&vector_id, sizeof(vector_id));
        shard_id = find_shard_in_ring(mgr, hash);
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return shard_id;
}

int shard_for_key(GV_ShardManager *mgr, const void *key, size_t key_len) {
    if (!mgr || !key) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    uint32_t hash = gv_fnv1a(key, key_len);
    int shard_id = find_shard_in_ring(mgr, hash);

    pthread_rwlock_unlock(&mgr->rwlock);
    return shard_id;
}

int shard_get_info(GV_ShardManager *mgr, uint32_t shard_id, GV_ShardInfo *info) {
    if (!mgr || !info) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == shard_id) {
            info->shard_id = mgr->shards[i].shard_id;
            info->node_address = mgr->shards[i].node_address ? gv_dup_cstr(mgr->shards[i].node_address) : NULL;
            info->state = mgr->shards[i].state;
            info->vector_count = mgr->shards[i].vector_count;
            info->capacity = mgr->shards[i].capacity;
            info->replica_count = mgr->shards[i].replica_count;
            info->last_heartbeat = mgr->shards[i].last_heartbeat;

            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return -1;
}

int shard_list(GV_ShardManager *mgr, GV_ShardInfo **shards, size_t *count) {
    if (!mgr || !shards || !count) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    *count = mgr->shard_count;
    if (*count == 0) {
        *shards = NULL;
        pthread_rwlock_unlock(&mgr->rwlock);
        return 0;
    }

    *shards = gv_alloc(*count * sizeof(GV_ShardInfo));
    if (!*shards) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    for (size_t i = 0; i < *count; i++) {
        (*shards)[i].shard_id = mgr->shards[i].shard_id;
        (*shards)[i].node_address = mgr->shards[i].node_address ? gv_dup_cstr(mgr->shards[i].node_address) : NULL;
        (*shards)[i].state = mgr->shards[i].state;
        (*shards)[i].vector_count = mgr->shards[i].vector_count;
        (*shards)[i].capacity = mgr->shards[i].capacity;
        (*shards)[i].replica_count = mgr->shards[i].replica_count;
        (*shards)[i].last_heartbeat = mgr->shards[i].last_heartbeat;
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return 0;
}

void shard_free_list(GV_ShardInfo *shards, size_t count) {
    if (!shards) return;
    for (size_t i = 0; i < count; i++) {
        gv_free(shards[i].node_address);
    }
    gv_free(shards);
}

int shard_set_state(GV_ShardManager *mgr, uint32_t shard_id, GV_ShardState state) {
    if (!mgr) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == shard_id) {
            mgr->shards[i].state = state;

            /* Rebuild ring if state changed to/from offline */
            rebuild_ring(mgr);

            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return -1;
}

/** @brief Move one vector with its metadata from @p from_db to @p to_db. */
static int migrate_vector_at_index(GV_Database *from_db, GV_Database *to_db, size_t idx,
                                   size_t *out_new_index) {
    if (!from_db || !to_db) return -1;
    size_t dim = database_dimension(from_db);
    if (dim == 0 || dim != database_dimension(to_db)) return -1;

    float *vec = (float *)gv_alloc(dim * sizeof(float));
    if (!vec) return -1;
    GV_Metadata *meta = NULL;
    if (db_get_vector_copy(from_db, idx, vec, dim, &meta) != 0) {
        gv_free(vec);
        metadata_free(meta);
        return -1;
    }

    size_t meta_count = 0;
    for (GV_Metadata *cur = meta; cur; cur = cur->next)
        if (cur->key && cur->value) meta_count++;

    const char **keys = NULL;
    const char **values = NULL;
    int rc = 0;
    if (meta_count > 0) {
        keys = (const char **)gv_calloc(meta_count, sizeof(const char *));
        values = (const char **)gv_calloc(meta_count, sizeof(const char *));
        if (!keys || !values) {
            rc = -1;
        } else {
            size_t i = 0;
            for (GV_Metadata *cur = meta; cur; cur = cur->next) {
                if (cur->key && cur->value) {
                    keys[i] = cur->key;
                    values[i] = cur->value;
                    i++;
                }
            }
        }
    }

    size_t dest_before = database_count(to_db);
    if (rc == 0)
        rc = db_add_vector_with_rich_metadata(to_db, vec, dim, keys, values, meta_count) == 0 ? 0 : -1;
    gv_free(keys);
    gv_free(values);
    gv_free(vec);
    metadata_free(meta);
    if (rc != 0) return -1;

    if (out_new_index != NULL) {
        size_t after = database_count(to_db);
        *out_new_index = after > dest_before ? after - 1 : dest_before;
    }
    return db_delete_vector_by_index(from_db, idx);
}

/** @brief Resolve both shards' local databases under the manager read lock; 0 if usable for migration. */
static int lookup_migration_dbs(GV_ShardManager *mgr, uint32_t from_shard, uint32_t to_shard,
                                GV_Database **from_db, GV_Database **to_db) {
    *from_db = NULL;
    *to_db = NULL;
    pthread_rwlock_rdlock(&mgr->rwlock);
    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == from_shard) *from_db = mgr->shards[i].local_db;
        if (mgr->shards[i].shard_id == to_shard) *to_db = mgr->shards[i].local_db;
    }
    pthread_rwlock_unlock(&mgr->rwlock);
    if (!*from_db || !*to_db || *from_db == *to_db ||
        database_dimension(*from_db) != database_dimension(*to_db)) {
        return -1;
    }
    return 0;
}

/** @brief Refresh the cached live vector counts of two shards under the write lock. */
static void refresh_shard_counts(GV_ShardManager *mgr, uint32_t a, uint32_t b) {
    pthread_rwlock_wrlock(&mgr->rwlock);
    for (size_t i = 0; i < mgr->shard_count; i++) {
        ShardEntry *e = &mgr->shards[i];
        if ((e->shard_id == a || e->shard_id == b) && e->local_db) {
            e->vector_count = database_live_count(e->local_db);
        }
    }
    pthread_rwlock_unlock(&mgr->rwlock);
}

int shard_migrate_vector_at(GV_ShardManager *mgr, uint32_t from_shard, uint32_t to_shard,
                            size_t vector_index, size_t *out_new_index) {
    if (!mgr) return -1;

    GV_Database *from_db, *to_db;
    if (lookup_migration_dbs(mgr, from_shard, to_shard, &from_db, &to_db) != 0) return -1;

    /* migrate_mutex serializes movers so one slot is never copied twice; searches only need rwlock. */
    pthread_mutex_lock(&mgr->migrate_mutex);
    int rc = -1;
    if (database_is_deleted(from_db, vector_index) == 0) {
        rc = migrate_vector_at_index(from_db, to_db, vector_index, out_new_index);
    }
    pthread_mutex_unlock(&mgr->migrate_mutex);

    refresh_shard_counts(mgr, from_shard, to_shard);
    return rc;
}

/** @brief Move up to @p count live vectors, newest slot first; stops early when the cancel generation moves past @p gen. */
static int migrate_vectors_gen(GV_ShardManager *mgr, uint32_t from_shard, uint32_t to_shard,
                               size_t count, int check_cancel, uint64_t gen) {
    GV_Database *from_db, *to_db;
    if (lookup_migration_dbs(mgr, from_shard, to_shard, &from_db, &to_db) != 0) return -1;

    size_t migrated = 0;
    pthread_mutex_lock(&mgr->migrate_mutex);
    size_t slot = database_count(from_db);
    while (migrated < count && slot > 0) {
        if (check_cancel && atomic_load(&mgr->cancel_gen) != gen) break;
        slot--;
        int deleted = database_is_deleted(from_db, slot);
        if (deleted < 0) {
            size_t n = database_count(from_db);
            if (n > slot) break;
            slot = n;
            continue;
        }
        if (deleted) continue;
        if (migrate_vector_at_index(from_db, to_db, slot, NULL) != 0) break;
        migrated++;
    }
    pthread_mutex_unlock(&mgr->migrate_mutex);

    refresh_shard_counts(mgr, from_shard, to_shard);
    return (int)migrated;
}

int shard_migrate_vectors(GV_ShardManager *mgr, uint32_t from_shard, uint32_t to_shard, size_t count) {
    if (!mgr) return -1;
    return migrate_vectors_gen(mgr, from_shard, to_shard, count, 0, 0);
}

int shard_rebalance_start(GV_ShardManager *mgr) {
    if (!mgr) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    if (mgr->rebalancing) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    mgr->rebalancing = 1;
    mgr->rebalance_progress = 0.0;
    uint64_t gen = atomic_load(&mgr->cancel_gen);

    uint64_t total_vectors = 0;
    size_t active_shards = 0;

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].local_db) {
            mgr->shards[i].vector_count = database_live_count(mgr->shards[i].local_db);
        }
        if (mgr->shards[i].state == GV_SHARD_ACTIVE) {
            total_vectors += mgr->shards[i].vector_count;
            active_shards++;
        }
    }

    if (active_shards == 0) {
        mgr->rebalancing = 0;
        pthread_rwlock_unlock(&mgr->rwlock);
        return 0;  /* Nothing to rebalance */
    }

    uint64_t target_per_shard = total_vectors / active_shards;
    uint64_t tolerance = target_per_shard / 10;  /* 10% tolerance */
    if (tolerance < 10) tolerance = 10;

    /* Identify overloaded and underloaded shards */
    size_t *overloaded = gv_calloc(mgr->shard_count, sizeof(size_t));
    size_t *underloaded = gv_calloc(mgr->shard_count, sizeof(size_t));
    int64_t *excess = gv_calloc(mgr->shard_count, sizeof(int64_t));
    uint32_t *ids = gv_calloc(mgr->shard_count, sizeof(uint32_t));

    if (!overloaded || !underloaded || !excess || !ids) {
        gv_free(overloaded);
        gv_free(underloaded);
        gv_free(excess);
        gv_free(ids);
        mgr->rebalancing = 0;
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    size_t over_count = 0, under_count = 0;

    for (size_t i = 0; i < mgr->shard_count; i++) ids[i] = mgr->shards[i].shard_id;
    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].state != GV_SHARD_ACTIVE) continue;

        int64_t diff = (int64_t)mgr->shards[i].vector_count - (int64_t)target_per_shard;
        excess[i] = diff;

        if (diff > (int64_t)tolerance) {
            overloaded[over_count++] = i;
        } else if (diff < -(int64_t)tolerance) {
            underloaded[under_count++] = i;
        }
    }

    size_t total_moves = 0;
    size_t completed_moves = 0;

    /* Calculate total moves needed */
    for (size_t i = 0; i < over_count; i++) {
        if (excess[overloaded[i]] > (int64_t)tolerance) {
            total_moves += (size_t)(excess[overloaded[i]] - (int64_t)tolerance);
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);

    /* Perform actual migrations (outside lock for long operations) */
    int cancelled = 0;
    for (size_t o = 0; o < over_count && under_count > 0 && !cancelled; o++) {
        size_t over_idx = overloaded[o];
        int64_t to_move = excess[over_idx] - (int64_t)tolerance;

        for (size_t u = 0; u < under_count && to_move > 0; u++) {
            size_t under_idx = underloaded[u];
            int64_t can_receive = (int64_t)tolerance - excess[under_idx];

            if (can_receive <= 0) continue;

            size_t move_count = (size_t)(to_move < can_receive ? to_move : can_receive);

            int migrated = migrate_vectors_gen(mgr, ids[over_idx], ids[under_idx], move_count, 1, gen);
            if (atomic_load(&mgr->cancel_gen) != gen) cancelled = 1;

            if (migrated > 0) {
                excess[over_idx] -= migrated;
                excess[under_idx] += migrated;
                to_move -= migrated;
                completed_moves += migrated;

                /* Update progress */
                pthread_rwlock_wrlock(&mgr->rwlock);
                if (total_moves > 0) {
                    mgr->rebalance_progress = (double)completed_moves / (double)total_moves;
                }
                pthread_rwlock_unlock(&mgr->rwlock);
            }
        }
    }

    /* Mark rebalancing complete */
    pthread_rwlock_wrlock(&mgr->rwlock);
    mgr->rebalancing = 0;
    if (!cancelled) mgr->rebalance_progress = 1.0;
    pthread_rwlock_unlock(&mgr->rwlock);

    gv_free(overloaded);
    gv_free(underloaded);
    gv_free(excess);
    gv_free(ids);

    return 0;
}

int shard_rebalance_status(GV_ShardManager *mgr, double *progress) {
    if (!mgr || !progress) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);
    *progress = mgr->rebalance_progress;
    int running = mgr->rebalancing;
    pthread_rwlock_unlock(&mgr->rwlock);

    return running;
}

int shard_rebalance_cancel(GV_ShardManager *mgr) {
    if (!mgr) return -1;

    atomic_fetch_add(&mgr->cancel_gen, 1);
    return 0;
}

int shard_attach_local(GV_ShardManager *mgr, uint32_t shard_id, GV_Database *db) {
    if (!mgr || !db) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == shard_id) {
            mgr->shards[i].local_db = db;
            mgr->shards[i].vector_count = database_live_count(db);
            pthread_rwlock_unlock(&mgr->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return -1;
}

GV_Database *shard_get_local_db(GV_ShardManager *mgr, uint32_t shard_id) {
    if (!mgr) return NULL;

    pthread_rwlock_rdlock(&mgr->rwlock);

    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].shard_id == shard_id) {
            GV_Database *db = mgr->shards[i].local_db;
            pthread_rwlock_unlock(&mgr->rwlock);
            return db;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return NULL;
}

size_t shard_manager_dimension(GV_ShardManager *mgr) {
    if (!mgr) return 0;
    pthread_rwlock_rdlock(&mgr->rwlock);
    size_t dim = 0;
    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].local_db) {
            dim = database_dimension(mgr->shards[i].local_db);
            break;
        }
    }
    pthread_rwlock_unlock(&mgr->rwlock);
    return dim;
}

/** @brief Ascending distance order for the distributed top-k merge. */
static int shard_result_cmp(const void *a, const void *b) {
    float da = ((const GV_SearchResult *)a)->distance;
    float db = ((const GV_SearchResult *)b)->distance;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

/** @brief Restore the max-heap (by distance) property of @p h[0..n) below node @p i. */
static void shard_topk_sift_down(GV_SearchResult *h, size_t n, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && h[l].distance > h[m].distance) m = l;
        if (r < n && h[r].distance > h[m].distance) m = r;
        if (m == i) return;
        GV_SearchResult t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

size_t shard_merge_topk(GV_SearchResult *all, size_t total, size_t k,
                        GV_SearchResult *out) {
    if (total == 0) return 0;
    size_t kept = total < k ? total : k;
    for (size_t i = kept / 2; i-- > 0;) shard_topk_sift_down(all, kept, i);
    for (size_t i = kept; i < total; i++) {
        if (all[i].distance >= all[0].distance) continue;
        GV_SearchResult t = all[0]; all[0] = all[i]; all[i] = t;
        shard_topk_sift_down(all, kept, 0);
    }
    qsort(all, kept, sizeof(GV_SearchResult), shard_result_cmp);
    /* Shallow copy transfers each kept result's owned .vector to the caller; the
     * discarded tail is released so no candidate result leaks. */
    memcpy(out, all, kept * sizeof(GV_SearchResult));
    if (total > kept) gv_search_results_free(all + kept, total - kept);
    return kept;
}

int shard_search(GV_ShardManager *mgr, const float *query_data, size_t k,
                 GV_SearchResult *results, GV_DistanceType distance_type) {
    if (!mgr || !query_data || !results || k == 0) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    size_t online = 0;
    for (size_t i = 0; i < mgr->shard_count; i++) {
        if (mgr->shards[i].local_db && mgr->shards[i].state != GV_SHARD_OFFLINE)
            online++;
    }
    if (online == 0) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return 0;
    }

    /* Each online shard can contribute up to k candidates before the merge. */
    GV_SearchResult *all =
        (GV_SearchResult *)gv_alloc(online * k * sizeof(GV_SearchResult));
    if (!all) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    size_t total = 0;
    for (size_t i = 0; i < mgr->shard_count; i++) {
        ShardEntry *e = &mgr->shards[i];
        if (!e->local_db || e->state == GV_SHARD_OFFLINE) continue;
        int n = db_search(e->local_db, query_data, k, all + total, distance_type);
        if (n > 0) total += (size_t)n;
    }

    pthread_rwlock_unlock(&mgr->rwlock);

    size_t kept = shard_merge_topk(all, total, k, results);
    gv_free(all);
    return (int)kept;
}
