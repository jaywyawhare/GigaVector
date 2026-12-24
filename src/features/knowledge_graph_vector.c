/**
 * @file knowledge_graph_vector.c
 * @brief Vector indexes over text vector properties of a knowledge graph, searched alone or within a set of entities.
 */
#include "features/knowledge_graph_internal.h"
#include "features/cypher_vector.h"
#include "core/compat.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/utils.h"
#include "index/hnsw.h"
#include "index/hnsw_filtered.h"
#include "storage/soa_storage.h"

#include <math.h>
#include <string.h>

/** Replaced or removed rows kept before an index is rebuilt. */
#define KG_VINDEX_MIN_DEAD 1024u

struct KG_VecIndex {
    char *name, *label, *prop;
    GV_DistanceType metric;
    size_t want_dim;             /**< declared dimension, or 0 to take the first vector's */
    size_t dim;                  /**< 0 while no vector has been seen */
    void *hnsw;
    GV_SoAStorage *soa;
    uint64_t *ids; size_t cap;   /**< entity of each storage row */
    GV_IdMap rows;               /**< live storage row of each entity */
    int stale;                   /**< an update failed: rebuild before the next use */
    struct KG_VecIndex *next;
};

/** @brief Drop the vectors of @p ix and keep its definition. */
static void vindex_reset(KG_VecIndex *ix) {
    gv_hnsw_destroy(ix->hnsw);
    soa_storage_destroy(ix->soa);
    gv_free(ix->ids);
    gv_id_map_free(&ix->rows);
    ix->hnsw = NULL;
    ix->soa = NULL;
    ix->ids = NULL;
    ix->cap = 0;
    ix->dim = ix->want_dim;
}

static void vindex_free(KG_VecIndex *ix) {
    if (!ix) return;
    vindex_reset(ix);
    gv_free(ix->name);
    gv_free(ix->label);
    gv_free(ix->prop);
    gv_free(ix);
}

/** @brief Give the next storage row to entity @p id; the row, or SIZE_MAX on OOM. */
static size_t vindex_row_for(KG_VecIndex *ix, uint64_t id) {
    if (!ix->soa && !(ix->soa = soa_storage_create(ix->dim, 1024))) return SIZE_MAX;
    size_t row = ix->soa->count;
    if (gv_array_reserve(&ix->ids, sizeof(uint64_t), row, &ix->cap) != 0) return SIZE_MAX;
    ix->ids[row] = id;
    if (gv_id_map_reserve(&ix->rows, ix->rows.count + 1) != 0) return SIZE_MAX;
    return row;
}

/** @brief Vector in the property text @p text when it fits @p ix, for the caller to free; else NULL. */
static float *vindex_parse(KG_VecIndex *ix, const char *text) {
    float *v = NULL;
    size_t n = cypher_parse_vector(text, &v);
    int ok = n > 0 && (ix->dim == 0 || n == ix->dim);
    for (size_t i = 0; ok && i < n; i++) ok = isfinite(v[i]);
    if (!ok) { gv_free(v); return NULL; }
    ix->dim = n;
    return v;
}

static int vindex_open(KG_VecIndex *ix) {
    GV_HNSWConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.distance_type = ix->metric;
    if (!ix->hnsw) ix->hnsw = gv_hnsw_create(ix->dim, &cfg, ix->soa);
    return ix->hnsw ? 0 : -1;
}

/** @brief Read every entity of the label again and link them on all cores; 0 or -1. */
static int vindex_build(const GV_KnowledgeGraph *kg, KG_VecIndex *ix) {
    const GV_GraphDB *g = kg->g;
    int rc = 0;
    vindex_reset(ix);
    ix->stale = 1;
    for (size_t b = 0; b < g->node_bucket_count && rc == 0; b++)
        for (const NodeEntry *n = g->node_buckets[b]; n && rc == 0; n = n->next) {
            if (!n->node.label || strcmp(n->node.label, ix->label) != 0) continue;
            const GV_GraphProp *p = gdb_prop_find(n->node.properties, ix->prop);
            float *v = p && p->value.type == GV_PROP_STRING ? vindex_parse(ix, p->value.as.s) : NULL;
            if (!v) continue;
            size_t row = vindex_row_for(ix, n->node.node_id);
            if (row == SIZE_MAX || soa_storage_add(ix->soa, v, NULL) != row) rc = -1;
            else (void)gv_id_map_put(&ix->rows, n->node.node_id, row);
            gv_free(v);
        }
    if (rc == 0 && ix->soa) {
        long cores = gv_get_cpu_count();
        rc = vindex_open(ix) == 0 ? gv_hnsw_build_parallel(ix->hnsw, cores > 0 ? (size_t)cores : 1) : -1;
    }
    if (rc != 0) vindex_reset(ix);
    ix->stale = rc != 0;
    return rc;
}

/** @brief Forget the vector of entity @p id. */
static void vindex_remove(KG_VecIndex *ix, uint64_t id) {
    size_t row = gv_id_map_get(&ix->rows, id);
    if (row == GV_ID_MAP_NONE) return;
    if (gv_hnsw_delete_by_vector_index(ix->hnsw, row) != 0) ix->stale = 1;
    gv_id_map_remove(&ix->rows, id);
}

void kg_vindex_update(GV_KnowledgeGraph *kg, const GV_GraphNode *n, const char *key, const char *text) {
    for (KG_VecIndex *ix = kg->vec_index; ix; ix = ix->next) {
        if ((key && strcmp(ix->prop, key) != 0) || !n->label || strcmp(ix->label, n->label) != 0) continue;
        float *v = key && text && !ix->stale ? vindex_parse(ix, text) : NULL;
        size_t had = v ? gv_id_map_get(&ix->rows, n->node_id) : GV_ID_MAP_NONE;
        if (had != GV_ID_MAP_NONE && memcmp(soa_storage_row(ix->soa, had), v, ix->dim * sizeof(float)) == 0) {
            gv_free(v);
            continue;
        }
        if (!ix->stale) vindex_remove(ix, n->node_id);
        if (!key) continue;
        if (v) {
            size_t row = vindex_row_for(ix, n->node_id);
            if (row == SIZE_MAX || vindex_open(ix) != 0 || gv_hnsw_insert_raw(ix->hnsw, v, ix->dim) != 0) ix->stale = 1;
            else (void)gv_id_map_put(&ix->rows, n->node_id, row);
            gv_free(v);
        }
        size_t dead = ix->soa ? ix->soa->count - ix->rows.count : 0;
        if (ix->stale || (dead > KG_VINDEX_MIN_DEAD && dead > ix->rows.count)) (void)vindex_build(kg, ix);
    }
}

void kg_vindex_rebuild(GV_KnowledgeGraph *kg) {
    for (KG_VecIndex *ix = kg->vec_index; ix; ix = ix->next) (void)vindex_build(kg, ix);
}

void kg_vindex_free_all(GV_KnowledgeGraph *kg) {
    while (kg->vec_index) {
        KG_VecIndex *ix = kg->vec_index;
        kg->vec_index = ix->next;
        vindex_free(ix);
    }
}

KG_VecIndex *kg_vindex_named_locked(const GV_KnowledgeGraph *kg, const char *name) {
    KG_VecIndex *ix = kg->vec_index;
    while (ix && strcmp(ix->name, name) != 0) ix = ix->next;
    return ix;
}

KG_VecIndex *kg_vindex_find_locked(const GV_KnowledgeGraph *kg, const char *label, const char *prop, GV_DistanceType metric) {
    KG_VecIndex *ix = kg->vec_index;
    while (ix && (strcmp(ix->label, label) != 0 || strcmp(ix->prop, prop) != 0 || ix->metric != metric)) ix = ix->next;
    return ix;
}

KG_VecIndex *kg_vindex_next_locked(const GV_KnowledgeGraph *kg, const KG_VecIndex *ix) {
    return ix ? ix->next : kg->vec_index;
}

void kg_vindex_info(const KG_VecIndex *ix, KG_VecIndexInfo *out) {
    *out = (KG_VecIndexInfo){ix->name, ix->label, ix->prop, ix->metric, ix->dim, ix->rows.count, ix->stale};
}

int kg_create_vector_index_locked(GV_KnowledgeGraph *kg, const char *name, const char *label, const char *prop,
                                  GV_DistanceType metric, size_t dimension) {
    if (!kg || !label || !*label || !prop || !*prop) return -1;
    if (metric != GV_DISTANCE_EUCLIDEAN && metric != GV_DISTANCE_COSINE && metric != GV_DISTANCE_DOT_PRODUCT) return -1;
    KG_VecIndex *same = kg_vindex_find_locked(kg, label, prop, metric);
    if (same) return (!name || strcmp(name, same->name) == 0) && (!dimension || dimension == same->dim) ? 0 : -1;
    if (name && kg_vindex_named_locked(kg, name)) return -1;
    KG_VecIndex *ix = (KG_VecIndex *)gv_calloc(1, sizeof(*ix));
    if (!ix) return -1;
    ix->label = gv_dup_cstr(label);
    ix->prop = gv_dup_cstr(prop);
    ix->metric = metric;
    ix->want_dim = dimension;
    if (name) ix->name = gv_dup_cstr(name);
    else {
        static const char *const kinds[] = {"l2", "cosine", "dot"};
        const char *kind = kinds[metric == GV_DISTANCE_COSINE ? 1 : metric == GV_DISTANCE_DOT_PRODUCT ? 2 : 0];
        size_t len = strlen(label) + strlen(prop) + strlen(kind) + 3;
        ix->name = (char *)gv_alloc(len);
        if (ix->name) snprintf(ix->name, len, "%s_%s_%s", label, prop, kind);
    }
    if (!ix->label || !ix->prop || !ix->name || kg_vindex_named_locked(kg, ix->name) || vindex_build(kg, ix) != 0) {
        vindex_free(ix);
        return -1;
    }
    ix->next = kg->vec_index;
    kg->vec_index = ix;
    return 0;
}

int kg_drop_vector_index_locked(GV_KnowledgeGraph *kg, const char *name) {
    KG_VecIndex *ix = kg && name ? kg_vindex_named_locked(kg, name) : NULL;
    if (!ix) return -1;
    KG_VecIndex **at = &kg->vec_index;
    while (*at != ix) at = &(*at)->next;
    *at = ix->next;
    vindex_free(ix);
    return 0;
}

size_t kg_vindex_row(const KG_VecIndex *ix, uint64_t entity_id) {
    return gv_id_map_get(&ix->rows, entity_id);
}

int kg_vindex_scan_wins(const KG_VecIndex *ix, size_t k, uint64_t rows) {
    return !ix->hnsw || gv_hnsw_scan_wins(ix->hnsw, k, rows);
}

size_t kg_vindex_spread(const KG_VecIndex *ix, uint64_t *ids, size_t n) {
    size_t got = 0, total = ix->soa ? ix->soa->count : 0;
    for (size_t i = 0; i < n && total; i++) {
        size_t row = (size_t)(((double)i + 0.5) / (double)n * (double)total);
        if (row < total && gv_id_map_get(&ix->rows, ix->ids[row]) == row) ids[got++] = ix->ids[row];
    }
    return got;
}

int kg_vindex_search_locked(const KG_VecIndex *ix, const float *query, size_t dim, size_t k, size_t ef,
                            const GV_IdBitmap *rows, uint64_t *ids, float *dists) {
    if (ix->stale) return -1;
    if (!ix->hnsw || ix->rows.count == 0) return 0;
    if (dim != ix->dim) return -1;
    if (k > ix->rows.count) k = ix->rows.count;
    if (k == 0) return 0;
    GV_IdBitmap *all = NULL;
    if (!rows && gv_hnsw_scan_wins(ix->hnsw, k, ix->rows.count)) {
        GV_IdBits bits = {0};
        int ok = 1;
        for (size_t i = 0; ok && i < ix->rows.cap; i++)
            if (ix->rows.slots[i].val != GV_ID_MAP_NONE) ok = gv_id_bits_add(&bits, ix->rows.slots[i].val) == 0;
        rows = all = gv_id_bits_finish(&bits, ok);
        if (!all) return -1;
    }
    GV_SearchResult *res = (GV_SearchResult *)gv_alloc(k * sizeof(*res));
    int n = res ? gv_hnsw_search_ids(ix->hnsw, query, dim, k, ef, ix->metric, rows, res) : -1;
    for (int i = 0; i < n; i++) {
        ids[i] = ix->ids[res[i].id];
        if (dists && cypher_vector_distance(soa_storage_row(ix->soa, res[i].id), dim, query, dim,
                                            ix->metric == GV_DISTANCE_COSINE ? GV_VECDIST_COSINE
                                            : ix->metric == GV_DISTANCE_DOT_PRODUCT ? GV_VECDIST_DOT : GV_VECDIST_L2,
                                            &dists[i]) != 0) dists[i] = 0;
    }
    gv_free(res);
    gv_id_bitmap_free(all);
    return n;
}

int kg_create_vector_index(GV_KnowledgeGraph *kg, const char *name, const char *label, const char *prop,
                           GV_DistanceType metric, size_t dimension) {
    if (!kg) return -1;
    KG_WRLOCK(kg);
    int rc = kg_create_vector_index_locked(kg, name, label, prop, metric, dimension);
    KG_WRUNLOCK(kg);
    return rc;
}

int kg_drop_vector_index(GV_KnowledgeGraph *kg, const char *name) {
    if (!kg) return -1;
    KG_WRLOCK(kg);
    int rc = kg_drop_vector_index_locked(kg, name);
    KG_WRUNLOCK(kg);
    return rc;
}

int kg_vector_search(const GV_KnowledgeGraph *kg, const char *name, const float *query, size_t dimension, size_t k,
                     const uint64_t *within, size_t within_count, uint64_t *out_ids, float *out_distances) {
    if (!kg || !name || !query || !out_ids || (within_count && !within)) return -1;
    KG_RDLOCK(kg);
    const KG_VecIndex *ix = kg_vindex_named_locked(kg, name);
    int n = -1;
    if (ix && !within) {
        n = kg_vindex_search_locked(ix, query, dimension, k, 0, NULL, out_ids, out_distances);
    } else if (ix) {
        GV_IdBits bits = {0};
        int ok = 1;
        for (size_t i = 0; ok && i < within_count; i++) {
            size_t row = kg_vindex_row(ix, within[i]);
            if (row != GV_ID_MAP_NONE) ok = gv_id_bits_add(&bits, row) == 0;
        }
        GV_IdBitmap *rows = gv_id_bits_finish(&bits, ok);
        if (rows) n = kg_vindex_search_locked(ix, query, dimension, k, 0, rows, out_ids, out_distances);
        gv_id_bitmap_free(rows);
    }
    KG_RDUNLOCK(kg);
    return n;
}
