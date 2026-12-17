/**
  * @file graph_db_persist.c
  * @brief Graph WAL attach/checkpoint/replay and binary snapshot save/load
  *        (split from graph_db.c).
  */
#define _POSIX_C_SOURCE 200112L

#include "features/graph_db_internal.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/atomic_file.h"
#include "gv_graph_persist.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <limits.h>

int graph_wal_attach(GV_GraphDB *g, const char *snapshot_path)
{
    if (!g || !snapshot_path) return -1;

    char *path = gv_gp_wal_path(snapshot_path);
    if (!path) return -1;
    FILE *f = fopen(path, "ab");
    if (!f) {
        gv_free(path);
        return -1;
    }
    pthread_rwlock_wrlock(&g->rwlock);
    gdb_graph_wal_close(g);
    g->wal_file = f;
    g->wal_path = path;
    pthread_rwlock_unlock(&g->rwlock);
    return 0;
}

int graph_wal_checkpoint(GV_GraphDB *g)
{
    if (!g) return -1;

    pthread_rwlock_wrlock(&g->rwlock);
    int rc = g->wal_file ? gv_gp_wal_truncate(g->wal_file) : -1;
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

/* Decode one record from buf[0..len): [1B op][4B plen][payload].
 * Applies it to @p g and returns bytes consumed, or 0 if more data is needed
 * (incomplete tail after a crash mid-append). */
size_t gdb_gwal_parse_record(GV_GraphDB *g, const uint8_t *buf, size_t len)
{
    if (len < 5) return 0;
    uint32_t plen = 0;
    for (int i = 0; i < 4; i++) plen |= (uint32_t)buf[1 + i] << (8 * i);
    if (len < 5u + (size_t)plen) return 0;
    gdb_gwal_apply_record(g, buf[0], buf + 5, buf + 5 + plen);
    return 5u + (size_t)plen;
}

static void graph_wal_apply_cb(void *ctx, uint8_t op, const uint8_t *p,
                               const uint8_t *end)
{
    gdb_gwal_apply_record((GV_GraphDB *)ctx, op, p, end);
}

int gdb_wal_replay_attach(GV_GraphDB *g, const char *snapshot_path, GV_GdbApplyFn apply,
                          void *ctx, int *had_log)
{
    FILE *af = NULL;
    char *path = NULL;
    pthread_rwlock_wrlock(&g->rwlock);
    int prev = gdb_wal_suppress(g, 1);
    int rc = gv_gp_wal_recover(snapshot_path, apply ? apply : graph_wal_apply_cb,
                               apply ? ctx : (void *)g, &af, &path);
    gdb_wal_suppress(g, prev);
    if (rc == 0 && af) {
        gdb_graph_wal_close(g);
        g->wal_file = af;
        g->wal_path = path;
    }
    gdb_journal_break_locked(g);
    pthread_rwlock_unlock(&g->rwlock);
    if (had_log) *had_log = rc == 0 && af != NULL;
    return rc;
}

/** @brief Write a property list as u32 count + (str key, u8 type, str repr)*. */
static int write_props_typed(FILE *f, const GV_GraphProp *props, size_t count)
{
    if (write_u32(f, (uint32_t)count) != 0) return -1;
    for (const GV_GraphProp *prop = props; prop; prop = prop->next) {
        if (write_string(f, prop->key) != 0) return -1;
        if (write_u8(f, (uint8_t)prop->value.type) != 0) return -1;
        char *vstr = gv_prop_to_string(prop->value);
        int bad = vstr == NULL || write_string(f, vstr) != 0;
        gv_free(vstr);
        if (bad) return -1;
    }
    return 0;
}

/** @brief Read @p count props (v2 typed or v1 string-only) into a list; 0 on success. */
static int read_props(FILE *f, uint32_t version, uint32_t count,
                      GV_GraphProp **head, size_t *n)
{
    for (uint32_t p = 0; p < count; p++) {
        uint8_t type = GV_PROP_STRING;
        char *key = read_string(f);
        if (!key) return -1;
        if (version >= 2 && read_u8(f, &type) != 0) { gv_free(key); return -1; }
        char *val = read_string(f);
        if (!val) { gv_free(key); return -1; }
        GV_PropValue v = type == GV_PROP_STRING ? gv_prop_string(val)
                                                : gv_prop_parse(val, (GV_PropType)type);
        gv_free(val);
        GV_GraphProp *prop = (GV_GraphProp *)gv_calloc(1, sizeof(GV_GraphProp));
        if (!prop || (v.type == GV_PROP_STRING && !v.as.s)) {
            gv_free(prop); gv_free(key); gv_prop_free(&v);
            return -1;
        }
        prop->key = key;
        prop->value = v;
        prop->next = *head;
        *head = prop;
        (*n)++;
    }
    return 0;
}

/** @brief Write the labels after the primary one as u32 count + str*. */
static int write_extra_labels(FILE *f, char *const *labels, size_t count)
{
    uint32_t n = count > 1 ? (uint32_t)(count - 1) : 0;
    if (write_u32(f, n) != 0) return -1;
    for (uint32_t i = 0; i < n; i++)
        if (write_string(f, labels[i + 1]) != 0) return -1;
    return 0;
}

/** @brief Read u32 count + str* extra labels into a label array seeded with the primary label. */
static int read_extra_labels(FILE *f, char ***labels, size_t *count, size_t *cap,
                             GV_GraphDB *g, uint64_t node_id, int is_node)
{
    uint32_t n;
    if (read_u32(f, &n) != 0) return -1;
    for (uint32_t i = 0; i < n; i++) {
        char *l = read_string(f);
        if (!l) return -1;
        int rc = gdb_labels_add(labels, count, cap, l);
        if (rc == 0 && is_node && gdb_label_index_add(g, l, node_id) != 0) rc = -1;
        gv_free(l);
        if (rc < 0) return -1;
    }
    return 0;
}

/** @brief Serialize @p g (GVGR v3) into @p f. Caller holds a lock. Returns 0 on success. */
static int graph_write_snapshot(const GV_GraphDB *g, FILE *f, const GV_GdbExtWriter *ext)
{
    if (fwrite(GV_GRAPH_MAGIC, 1, GV_GRAPH_MAGIC_LEN, f) != GV_GRAPH_MAGIC_LEN)
        return -1;
    if (write_u32(f, GV_GRAPH_VERSION) != 0) return -1;

    if (write_u64(f, (uint64_t)g->node_count) != 0) return -1;
    if (write_u64(f, (uint64_t)g->edge_count) != 0) return -1;
    if (write_u64(f, g->next_node_id) != 0) return -1;
    if (write_u64(f, g->next_edge_id) != 0) return -1;

    for (size_t b = 0; b < g->node_bucket_count; b++) {
        for (NodeEntry *e = g->node_buckets[b]; e; e = e->next) {
            if (write_u64(f, e->node.node_id) != 0) return -1;
            if (write_string(f, e->node.label) != 0) return -1;
            if (write_props_typed(f, e->node.properties, e->node.prop_count) != 0) return -1;
            if (write_extra_labels(f, e->node.labels, e->node.label_count) != 0) return -1;
        }
    }

    for (size_t b = 0; b < g->edge_bucket_count; b++) {
        for (EdgeEntry *e = g->edge_buckets[b]; e; e = e->next) {
            if (write_u64(f, e->edge.edge_id) != 0) return -1;
            if (write_u64(f, e->edge.source_id) != 0) return -1;
            if (write_u64(f, e->edge.target_id) != 0) return -1;
            if (write_string(f, e->edge.label) != 0) return -1;
            if (write_f32(f, e->edge.weight) != 0) return -1;
            if (write_props_typed(f, e->edge.properties, e->edge.prop_count) != 0) return -1;
            if (write_extra_labels(f, e->edge.labels, e->edge.label_count) != 0) return -1;
        }
    }

    int has_ext = ext && ext->tag && ext->write;
    if (write_u32(f, has_ext ? 1u : 0u) != 0) return -1;
    if (has_ext) {
        if (write_u32(f, ext->tag) != 0) return -1;
        long len_pos = ftell(f);
        if (len_pos < 0 || write_u64(f, 0) != 0) return -1;
        if (ext->write(ext->ctx, f) != 0) return -1;
        long end_pos = ftell(f);
        if (end_pos < 0 || fseek(f, len_pos, SEEK_SET) != 0 ||
            write_u64(f, (uint64_t)(end_pos - len_pos - 8)) != 0 ||
            fseek(f, end_pos, SEEK_SET) != 0)
            return -1;
    }
    return 0;
}

/** @brief Atomically write a snapshot of @p g to @p path; caller holds a lock. Returns 0 when durable. */
static int snapshot_to(const GV_GraphDB *g, const char *path, const GV_GdbExtWriter *ext)
{
    GV_AtomicFile af;
    FILE *f = gv_atomic_open(&af, path);
    if (!f) return -1;
    return gv_atomic_commit(&af, graph_write_snapshot(g, f, ext) == 0);
}

/** @brief Current size of an attached WAL stream, or -1. */
static long wal_size(FILE *f)
{
    if (!f || fseek(f, 0, SEEK_END) != 0) return -1;
    return ftell(f);
}

int gdb_save_ex(const GV_GraphDB *g, const char *path, const GV_GdbExtWriter *ext)
{
    if (!g || !path) return -1;
    GV_GraphDB *mg = (GV_GraphDB *)g;

    /* Serialize under the read lock only; the fsync and rename run unlocked. */
    GV_AtomicFile af;
    graph_read_lock(g);
    FILE *f = gv_atomic_open(&af, path);
    int ok = f != NULL && graph_write_snapshot(g, f, ext) == 0;
    int is_wal_base = gv_gp_is_wal_of(g->wal_path, path);
    FILE *wal = g->wal_file;
    long covered = is_wal_base ? wal_size(wal) : -1;
    graph_read_unlock(g);
    if (!f) return -1;
    if (gv_atomic_commit(&af, ok) != 0) return -1;
    if (!is_wal_base || !wal) return 0;

    /* Checkpoint: drop the WAL only if nothing was appended since the snapshot was
     * taken; otherwise re-snapshot under the write lock so no logged record is lost. */
    pthread_rwlock_wrlock(&mg->rwlock);
    int rc = 0;
    if (mg->wal_file && gv_gp_is_wal_of(mg->wal_path, path)) {
        if (mg->wal_file != wal || covered < 0 || wal_size(mg->wal_file) != covered)
            rc = snapshot_to(g, path, ext);
        if (rc == 0 && gv_gp_wal_truncate(mg->wal_file) != 0) rc = -1;
    }
    pthread_rwlock_unlock(&mg->rwlock);
    return rc;
}

int graph_save(const GV_GraphDB *g, const char *path)
{
    return gdb_save_ex(g, path, NULL);
}

/** @brief Read a length-prefixed string and return @p g's shared copy of it; NULL on error. */
static char *read_interned(FILE *f, GV_GraphDB *g)
{
    char buf[256];
    uint32_t len;
    if (read_u32(f, &len) != 0) return NULL;
    if (len >= sizeof(buf)) {
        if (fseek(f, -4, SEEK_CUR) != 0) return NULL;
        char *raw = read_string(f);
        char *s = raw ? gdb_intern(g, raw) : NULL;
        gv_free(raw);
        return s;
    }
    if (len > 0 && fread(buf, 1, len, f) != len) return NULL;
    buf[len] = '\0';
    return gdb_intern(g, buf);
}

/** @brief Make @p label (interned) the only entry of a fresh label array; -1 on OOM. */
static int labels_start(char ***labels, size_t *count, size_t *cap, char *label)
{
    *labels = (char **)gv_alloc(sizeof(char *));
    if (!*labels) return -1;
    (*labels)[0] = label;
    *count = 1;
    *cap = 1;
    return 0;
}

GV_GraphDB *gdb_snapshot_read(FILE *f, const GV_GdbLoadOps *ops)
{
    uint32_t version;
    if (read_u32(f, &version) != 0 ||
        (version != GV_GRAPH_VERSION && version != GV_GRAPH_VERSION_V2 &&
         version != GV_GRAPH_VERSION_V1))
        return NULL;

    uint64_t node_count, edge_count, next_node_id, next_edge_id;
    if (read_u64(f, &node_count) != 0 || read_u64(f, &edge_count) != 0 ||
        read_u64(f, &next_node_id) != 0 || read_u64(f, &next_edge_id) != 0)
        return NULL;

    GV_GraphDBConfig cfg;
    graph_config_init(&cfg);
    cfg.enforce_referential_integrity = 0;
    long here = ftell(f);
    uint64_t remain = (uint64_t)1 << 20;
    if (here >= 0 && fseek(f, 0, SEEK_END) == 0) {
        long end = ftell(f);
        if (end >= here) remain = (uint64_t)(end - here);
        if (fseek(f, here, SEEK_SET) != 0) return NULL;
    }
    if (node_count > remain / 16 || edge_count > remain / 32) return NULL;
    while (cfg.node_bucket_count < node_count * 2 && cfg.node_bucket_count < ((size_t)1 << 30))
        cfg.node_bucket_count *= 2;
    while (cfg.edge_bucket_count < edge_count * 2 && cfg.edge_bucket_count < ((size_t)1 << 30))
        cfg.edge_bucket_count *= 2;

    GV_GraphDB *g = graph_create(&cfg);
    if (!g) return NULL;
    if (ops) gdb_set_ext_hooks(g, ops->on_node_free, ops->on_edge_free, ops->hook_ctx);

    for (uint64_t i = 0; i < node_count; i++) {
        uint64_t nid;
        uint32_t prop_count;
        if (read_u64(f, &nid) != 0) goto load_fail;
        char *label = read_interned(f, g);
        if (!label || read_u32(f, &prop_count) != 0 || gdb_find_node_entry(g, nid)) goto load_fail;

        NodeEntry *entry = gdb_node_pool_alloc(g);
        if (!entry) goto load_fail;
        entry->node.node_id = nid;
        entry->node.label = label;
        if (labels_start(&entry->node.labels, &entry->node.label_count, &entry->node.label_cap, label) != 0 ||
            gdb_label_index_add(g, label, nid) != 0 ||
            read_props(f, version, prop_count, &entry->node.properties,
                       &entry->node.prop_count) != 0 ||
            (version >= 3 &&
             read_extra_labels(f, &entry->node.labels, &entry->node.label_count,
                               &entry->node.label_cap, g, nid, 1) != 0)) {
            gdb_node_pool_free(g, entry);
            goto load_fail;
        }

        size_t idx = hash_u64(nid, g->node_bucket_count);
        entry->next = g->node_buckets[idx];
        g->node_buckets[idx] = entry;
        g->node_count++;
    }
    g->next_node_id = next_node_id;

    for (uint64_t i = 0; i < edge_count; i++) {
        uint64_t eid, src_id, tgt_id;
        uint32_t prop_count;
        float weight;
        if (read_u64(f, &eid) != 0 || read_u64(f, &src_id) != 0 ||
            read_u64(f, &tgt_id) != 0) goto load_fail;
        char *label = read_interned(f, g);
        if (!label || read_f32(f, &weight) != 0 || read_u32(f, &prop_count) != 0 ||
            gdb_find_edge_entry(g, eid))
            goto load_fail;

        EdgeEntry *entry = gdb_edge_pool_alloc(g);
        if (!entry) goto load_fail;
        entry->edge.edge_id = eid;
        entry->edge.source_id = src_id;
        entry->edge.target_id = tgt_id;
        entry->edge.label = label;
        entry->edge.weight = weight;
        if (labels_start(&entry->edge.labels, &entry->edge.label_count, &entry->edge.label_cap, label) != 0 ||
            read_props(f, version, prop_count, &entry->edge.properties,
                       &entry->edge.prop_count) != 0 ||
            (version >= 3 &&
             read_extra_labels(f, &entry->edge.labels, &entry->edge.label_count,
                               &entry->edge.label_cap, g, eid, 0) != 0)) {
            gdb_edge_pool_free(g, entry);
            goto load_fail;
        }

        size_t idx = hash_u64(eid, g->edge_bucket_count);
        entry->next = g->edge_buckets[idx];
        g->edge_buckets[idx] = entry;
        g->edge_count++;

        NodeEntry *src_node = gdb_find_node_entry(g, src_id);
        NodeEntry *tgt_node = gdb_find_node_entry(g, tgt_id);
        /* Abort the load on adjacency OOM rather than build a graph whose edge
         * table and adjacency lists disagree. `entry` is already linked into the
         * bucket, so graph_destroy() (via load_fail) frees it. */
        if (src_node &&
            gdb_adj_add(&src_node->node.out_edges, &src_node->node.out_count,
                    &src_node->node.out_cap, eid, tgt_id) != 0) {
            goto load_fail;
        }
        if (tgt_node &&
            gdb_adj_add(&tgt_node->node.in_edges, &tgt_node->node.in_count,
                    &tgt_node->node.in_cap, eid, src_id) != 0) {
            goto load_fail;
        }
    }
    g->next_edge_id = next_edge_id;

    if (version >= 2) {
        uint32_t n_ext;
        if (read_u32(f, &n_ext) != 0) goto load_fail;
        for (uint32_t i = 0; i < n_ext; i++) {
            uint32_t tag;
            uint64_t len;
            if (read_u32(f, &tag) != 0 || read_u64(f, &len) != 0) goto load_fail;
            long start = ftell(f);
            if (start < 0 || len > (uint64_t)LONG_MAX - (uint64_t)start) goto load_fail;
            if (ops && ops->read && ops->read(ops->ctx, g, tag, f, len) != 0)
                goto load_fail;
            if (fseek(f, start + (long)len, SEEK_SET) != 0) goto load_fail;
        }
    }

    g->enforce_referential_integrity = 1;
    return g;

load_fail:
    graph_destroy(g);
    return NULL;
}

GV_GraphDB *graph_load(const char *path)
{
    if (!path) return NULL;

    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    char magic[GV_GRAPH_MAGIC_LEN];
    GV_GraphDB *g = NULL;
    if (fread(magic, 1, GV_GRAPH_MAGIC_LEN, f) == GV_GRAPH_MAGIC_LEN &&
        memcmp(magic, GV_GRAPH_MAGIC, GV_GRAPH_MAGIC_LEN) == 0)
        g = gdb_snapshot_read(f, NULL);
    fclose(f);
    if (!g) return NULL;

    /* Crash recovery: replay any WAL left over from mutations after the last
     * save, and keep it attached for future appends. */
    if (gdb_wal_replay_attach(g, path, NULL, NULL, NULL) != 0) {
        graph_destroy(g);
        return NULL;
    }
    return g;
}

int graph_get_all_node_ids(const GV_GraphDB *g, uint64_t *out_ids, size_t max_count) {
    if (!g || !out_ids) return -1;
    graph_read_lock(g);
    if (g->node_count > max_count) {
        graph_read_unlock(g);
        return -1;
    }
    size_t n = 0;
    uint64_t *ids = gdb_collect_all_node_ids(g, &n);
    if (!ids && n > 0) {
        graph_read_unlock(g);
        return -1;
    }
    for (size_t i = 0; i < n; i++) out_ids[i] = ids[i];
    gv_free(ids);
    graph_read_unlock(g);
    return (int)n;
}

int graph_get_all_node_ids_unlocked(const GV_GraphDB *g, uint64_t *out_ids,
                                    size_t max_count)
{
    if (!g || !out_ids) return -1;
    if (g->node_count > max_count) return -1;
    size_t n = 0;
    uint64_t *ids = gdb_collect_all_node_ids(g, &n);
    if (!ids && n > 0) return -1;
    for (size_t i = 0; i < n; i++) out_ids[i] = ids[i];
    gv_free(ids);
    return (int)n;
}
