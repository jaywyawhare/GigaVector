/**
  * @file knowledge_graph_persist.c
  * @brief KG persistence through the graph-DB snapshot/WAL: the KG extension
  *        section ("KGX1": config, embeddings, timestamps), the KG-only WAL
  *        record, and load-time migration of legacy "GVKG" snapshots and logs.
  */
#define _POSIX_C_SOURCE 200112L

#include "features/knowledge_graph.h"
#include "features/knowledge_graph_internal.h"
#include "gv_wal_codec.h"
#include "gv_graph_persist.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>

int kg_wal_attach(GV_KnowledgeGraph *kg, const char *snapshot_path) {
    if (!kg || !snapshot_path) return -1;
    if (kg->legacy_path && strcmp(kg->legacy_path, snapshot_path) == 0) {
        if (kg_save(kg, snapshot_path) != 0) return -1;
        gv_free(kg->legacy_path);
        kg->legacy_path = NULL;
    }
    return graph_wal_attach(kg->g, snapshot_path);
}

int kg_wal_checkpoint(GV_KnowledgeGraph *kg) {
    return kg ? graph_wal_checkpoint(kg->g) : -1;
}

static int kg_ext_write(const void *ctx, FILE *f) {
    const GV_KnowledgeGraph *kg = (const GV_KnowledgeGraph *)ctx;
    const GV_GraphDB *g = kg->g;
    if (write_u32(f, (uint32_t)kg->config.embedding_dimension) != 0 ||
        write_f32(f, kg->config.similarity_threshold) != 0 ||
        write_f32(f, kg->config.link_prediction_threshold) != 0 ||
        write_u64(f, (uint64_t)kg->config.max_entities) != 0)
        return -1;

    uint64_t n = 0;
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *e = g->node_buckets[b]; e; e = e->next) n += e->ext != NULL;
    if (write_u64(f, n) != 0) return -1;
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *e = g->node_buckets[b]; e; e = e->next) {
            const KG_EntityExt *x = (const KG_EntityExt *)e->ext;
            if (!x) continue;
            uint32_t dim = x->view.embedding ? (uint32_t)x->view.dimension : 0;
            if (write_u64(f, e->node.node_id) != 0 ||
                write_u64(f, x->view.created_at) != 0 ||
                write_f32(f, x->view.confidence) != 0 ||
                write_u32(f, dim) != 0 ||
                (dim && write_bytes(f, x->view.embedding, dim * sizeof(float)) != 0))
                return -1;
        }

    n = 0;
    for (size_t b = 0; b < g->edge_bucket_count; b++)
        for (EdgeEntry *e = g->edge_buckets[b]; e; e = e->next) n += e->ext != NULL;
    if (write_u64(f, n) != 0) return -1;
    for (size_t b = 0; b < g->edge_bucket_count; b++)
        for (EdgeEntry *e = g->edge_buckets[b]; e; e = e->next) {
            const KG_RelationExt *x = (const KG_RelationExt *)e->ext;
            if (x && (write_u64(f, e->edge.edge_id) != 0 ||
                      write_u64(f, x->view.created_at) != 0))
                return -1;
        }
    return 0;
}

static int kg_ext_read(void *ctx, GV_GraphDB *g, uint32_t tag, FILE *f, uint64_t len) {
    GV_KnowledgeGraph *kg = (GV_KnowledgeGraph *)ctx;
    if (tag != KG_EXT_TAG) return 0;
    uint64_t used = 4 + 4 + 4 + 8 + 8;
    if (len < used) return -1;
    uint32_t dim32;
    uint64_t max_ent, n;
    if (read_u32(f, &dim32) != 0 ||
        read_f32(f, &kg->config.similarity_threshold) != 0 ||
        read_f32(f, &kg->config.link_prediction_threshold) != 0 ||
        read_u64(f, &max_ent) != 0 || read_u64(f, &n) != 0)
        return -1;
    kg->config.embedding_dimension = dim32;
    kg->config.max_entities = (size_t)max_ent;

    for (uint64_t i = 0; i < n; i++) {
        uint64_t id, created;
        float conf;
        uint32_t dim;
        if (read_u64(f, &id) != 0 || read_u64(f, &created) != 0 ||
            read_f32(f, &conf) != 0 || read_u32(f, &dim) != 0)
            return -1;
        used += 8 + 8 + 4 + 4;
        if (used > len || (uint64_t)dim * sizeof(float) > len - used ||
            (dim && dim32 && dim != dim32))
            return -1;
        used += (uint64_t)dim * sizeof(float);
        float *emb = dim ? (float *)gv_alloc((size_t)dim * sizeof(float)) : NULL;
        if (dim && (!emb || read_bytes(f, emb, (size_t)dim * sizeof(float)) != 0)) {
            gv_free(emb);
            return -1;
        }
        NodeEntry *ne = gdb_find_node_entry(g, id);
        KG_EntityExt *x = ne ? kg_entity_ext_ensure(kg, ne) : NULL;
        if (x) {
            x->view.created_at = created;
            x->view.confidence = conf;
            if (emb) kg_embedding_set(kg, x, emb, dim);
        }
        gv_free(emb);
    }

    if (read_u64(f, &n) != 0) return -1;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t id, created;
        if (read_u64(f, &id) != 0 || read_u64(f, &created) != 0) return -1;
        EdgeEntry *ee = gdb_find_edge_entry(g, id);
        KG_RelationExt *x = ee ? kg_relation_ext_ensure(kg, ee) : NULL;
        if (x) x->view.created_at = created;
    }
    return 0;
}

int kg_save(const GV_KnowledgeGraph *kg, const char *path) {
    if (!kg || !path) return -1;
    GV_GdbExtWriter w = { KG_EXT_TAG, kg_ext_write, kg };
    return gdb_save_ex(kg->g, path, &w);
}

/** @brief Decode "u32 dim, dim*f32" into an aligned heap copy; NULL on truncation/OOM. */
static const uint8_t *kg_wal_get_embedding(const uint8_t *p, const uint8_t *end,
                                           float **emb, uint32_t *dim) {
    *emb = NULL;
    if ((p = gv_wal_get_u32(p, end, dim)) == NULL ||
        (size_t)(end - p) < (size_t)*dim * sizeof(float))
        return NULL;
    if (*dim) {
        *emb = (float *)gv_alloc((size_t)*dim * sizeof(float));
        if (!*emb) return NULL;
        memcpy(*emb, p, (size_t)*dim * sizeof(float));
    }
    return p + (size_t)*dim * sizeof(float);
}

static void kg_wal_apply_cb(void *ctx, uint8_t op, const uint8_t *p, const uint8_t *end) {
    GV_KnowledgeGraph *kg = (GV_KnowledgeGraph *)ctx;
    if (op != KG_WAL_OP_SET_EMBEDDING) {
        gdb_gwal_apply_record(kg->g, op, p, end);
        return;
    }
    uint64_t id;
    uint32_t dim;
    float *emb = NULL;
    if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
        kg_wal_get_embedding(p, end, &emb, &dim) != NULL && emb) {
        NodeEntry *ne = gdb_find_node_entry(kg->g, id);
        KG_EntityExt *x = ne ? kg_entity_ext_ensure(kg, ne) : NULL;
        if (x) kg_embedding_set(kg, x, emb, dim);
    }
    gv_free(emb);
}

/** @brief Apply one legacy (GVKG-era) WAL record onto the unified storage. */
static void kg_legacy_apply_cb(void *ctx, uint8_t op, const uint8_t *p, const uint8_t *end) {
    GV_KnowledgeGraph *kg = (GV_KnowledgeGraph *)ctx;
    GV_GraphDB *g = kg->g;
    char *s1 = NULL, *s2 = NULL;
    float *emb = NULL;
    uint64_t id, a, b;
    uint32_t dim = 0;
    uint8_t has_emb = 0;
    float w;

    switch (op) {
    case KG_LWAL_ADD_ENTITY:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL &&
            (p = gv_wal_get_str(p, end, &s2)) != NULL &&
            (p = gv_wal_get_u8(p, end, &has_emb)) != NULL &&
            (!has_emb || kg_wal_get_embedding(p, end, &emb, &dim) != NULL) &&
            !gdb_find_node_entry(g, id))
            kg_insert_entity_with_id(kg, id, s1, s2, emb, emb ? dim : 0);
        break;
    case KG_LWAL_REMOVE_ENTITY:
        if (gv_wal_get_u64(p, end, &id)) gdb_node_remove_locked(g, id);
        break;
    case KG_LWAL_ADD_RELATION:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_u64(p, end, &a)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL &&
            (p = gv_wal_get_u64(p, end, &b)) != NULL &&
            gv_wal_get_f32(p, end, &w) != NULL && !gdb_find_edge_entry(g, id))
            kg_insert_relation_with_id(kg, id, a, s1, b, w);
        break;
    case KG_LWAL_REMOVE_RELATION:
        if (gv_wal_get_u64(p, end, &id)) gdb_edge_remove_locked(g, id);
        break;
    case KG_LWAL_SET_ENTITY_PROP:
    case KG_LWAL_SET_RELATION_PROP:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL &&
            gv_wal_get_str(p, end, &s2) != NULL) {
            if (op == KG_LWAL_SET_RELATION_PROP)
                gdb_edge_prop_set_locked(g, id, s1, gv_prop_string(s2));
            else if (strcmp(s1, KG_NAME_KEY) != 0)
                gdb_node_prop_set_locked(g, id, s1, gv_prop_string(s2));
        }
        break;
    case KG_LWAL_REMOVE_ENTITY_PROP:
    case KG_LWAL_REMOVE_RELATION_PROP:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            gv_wal_get_str(p, end, &s1) != NULL) {
            if (op == KG_LWAL_REMOVE_RELATION_PROP) gdb_edge_prop_remove_locked(g, id, s1);
            else if (strcmp(s1, KG_NAME_KEY) != 0) gdb_node_prop_remove_locked(g, id, s1);
        }
        break;
    case KG_LWAL_MERGE_ENTITIES:
        if ((p = gv_wal_get_u64(p, end, &a)) != NULL && gv_wal_get_u64(p, end, &b) != NULL)
            kg_merge_entities_internal(kg, a, b);
        break;
    default:
        break;
    }
    gv_free(s1);
    gv_free(s2);
    gv_free(emb);
}

/** @brief Read @p count legacy string props onto node/edge @p id (legacy entity "name" props are dropped). */
static int kg_legacy_read_props(FILE *fp, uint32_t count, GV_GraphDB *g, uint64_t id,
                                int is_rel) {
    for (uint32_t i = 0; i < count; i++) {
        char *key = read_string(fp);
        char *val = read_string(fp);
        if (!key || !val) {
            gv_free(key);
            gv_free(val);
            return -1;
        }
        if (is_rel) gdb_edge_prop_set_locked(g, id, key, gv_prop_string(val));
        else if (strcmp(key, KG_NAME_KEY) != 0) gdb_node_prop_set_locked(g, id, key, gv_prop_string(val));
        gv_free(key);
        gv_free(val);
    }
    return 0;
}

/** @brief Load a legacy GVKG v1 body (after the magic) into a fresh unified KG. */
static GV_KnowledgeGraph *kg_load_legacy(FILE *fp) {
    uint32_t version, emb_dim;
    float sim_thresh, lp_thresh;
    uint64_t entity_count, relation_count, next_eid, next_rid;
    if (read_u32(fp, &version) != 0 || version != KG_LEGACY_VERSION ||
        read_u32(fp, &emb_dim) != 0 || read_f32(fp, &sim_thresh) != 0 ||
        read_f32(fp, &lp_thresh) != 0 || read_u64(fp, &entity_count) != 0 ||
        read_u64(fp, &relation_count) != 0 || read_u64(fp, &next_eid) != 0 ||
        read_u64(fp, &next_rid) != 0 || emb_dim > (1u << 16))
        return NULL;

    GV_KGConfig cfg;
    kg_config_init(&cfg);
    cfg.embedding_dimension = (size_t)emb_dim;
    cfg.similarity_threshold = sim_thresh;
    cfg.link_prediction_threshold = lp_thresh;
    GV_KnowledgeGraph *kg = kg_create(&cfg);
    if (!kg) return NULL;
    kg->indexing = 0;
    GV_GraphDB *g = kg->g;

    for (uint64_t i = 0; i < entity_count; i++) {
        uint64_t eid, created_at;
        uint8_t has_emb;
        float confidence;
        uint32_t prop_count;
        if (read_u64(fp, &eid) != 0) goto fail;
        char *name = read_string(fp);
        char *type = read_string(fp);
        float *emb = NULL;
        int ok = name && type && read_u8(fp, &has_emb) == 0;
        if (ok && has_emb && emb_dim > 0) {
            emb = (float *)gv_alloc(emb_dim * sizeof(float));
            ok = emb && read_bytes(fp, emb, emb_dim * sizeof(float)) == 0;
        }
        ok = ok && read_f32(fp, &confidence) == 0 && read_u64(fp, &created_at) == 0 &&
             read_u32(fp, &prop_count) == 0 &&
             kg_insert_entity_with_id(kg, eid, name, type, emb, emb ? emb_dim : 0) == 0;
        gv_free(name);
        gv_free(type);
        gv_free(emb);
        if (!ok || kg_legacy_read_props(fp, prop_count, g, eid, 0) != 0) goto fail;
        KG_EntityExt *x = kg_entity_ext(kg, eid);
        if (x) {
            x->view.created_at = created_at;
            x->view.confidence = confidence;
        }
    }

    for (uint64_t i = 0; i < relation_count; i++) {
        uint64_t rid, sid, oid, created_at;
        float weight;
        uint32_t prop_count;
        if (read_u64(fp, &rid) != 0 || read_u64(fp, &sid) != 0 || read_u64(fp, &oid) != 0)
            goto fail;
        char *predicate = read_string(fp);
        int ok = predicate && read_f32(fp, &weight) == 0 &&
                 read_u64(fp, &created_at) == 0 && read_u32(fp, &prop_count) == 0;
        int inserted = ok && kg_insert_relation_with_id(kg, rid, sid, predicate, oid, weight) == 0;
        gv_free(predicate);
        if (!ok) goto fail;
        if (inserted) {
            if (kg_legacy_read_props(fp, prop_count, g, rid, 1) != 0) goto fail;
            KG_RelationExt *x = kg_relation_ext(kg, rid);
            if (x) x->view.created_at = created_at;
        } else {
            for (uint32_t k = 0; k < 2 * prop_count; k++) {
                char *s = read_string(fp);
                if (!s) goto fail;
                gv_free(s);
            }
        }
    }
    if (next_eid > g->next_node_id) g->next_node_id = next_eid;
    if (next_rid > g->next_edge_id) g->next_edge_id = next_rid;
    return kg;

fail:
    kg_destroy(kg);
    return NULL;
}

GV_KnowledgeGraph *kg_load(const char *path) {
    if (!path) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    char magic[4];
    GV_KnowledgeGraph *kg = NULL;
    int legacy = 0;
    if (read_bytes(fp, magic, sizeof(magic)) == 0) {
        if (memcmp(magic, GV_GRAPH_MAGIC, GV_GRAPH_MAGIC_LEN) == 0) {
            kg = kg_alloc_shell(NULL);
            if (kg) {
                GV_GdbLoadOps ops = { kg_ext_read, kg, kg_on_node_free, kg_on_edge_free, kg };
                kg->g = gdb_snapshot_read(fp, &ops);
                if (!kg->g) {
                    kg_destroy(kg);
                    kg = NULL;
                }
            }
        } else if (memcmp(magic, KG_LEGACY_MAGIC, KG_LEGACY_MAGIC_LEN) == 0) {
            kg = kg_load_legacy(fp);
            legacy = 1;
        }
    }
    fclose(fp);
    if (!kg) return NULL;

    /* Crash recovery: replay any WAL left over from mutations after the last
     * save, then keep it attached for future appends. */
    int had_log = 0;
    if (gdb_wal_replay_attach(kg->g, path, legacy ? kg_legacy_apply_cb : kg_wal_apply_cb,
                              kg, &had_log) != 0) {
        kg_destroy(kg);
        return NULL;
    }
    kg_rebuild_indexes(kg);

    if (legacy && kg_save(kg, path) != 0) {
        if (had_log) {
            kg_destroy(kg);
            return NULL;
        }
        kg->legacy_path = gv_dup_cstr(path);
    }
    return kg;
}
