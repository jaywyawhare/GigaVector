#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivfturboquant.h"
#include "index/ivf_base.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/utils.h"

typedef struct {
    GV_IVFTurboQuantConfig config;
    GV_IVFEntrySet set;
    GV_TurboQuantizer *quantizer;
    int trained;
} GV_IVFTurboQuantIndex;

/** @brief Payload destructor for the entry set. */
static void ivfturboquant_code_free(void *p) {
    turboquant_code_destroy((GV_TurboQuantCode *)p);
}

static void ivfturboquant_default_config(size_t dimension, GV_IVFTurboQuantConfig *cfg) {
    cfg->nlist = 64;
    cfg->nprobe = GV_IVF_DEFAULT_NPROBE;
    cfg->train_iters = 15;
    cfg->use_cosine = 0;
    cfg->default_rerank = 200;
    cfg->turbo.bits = 8;
    cfg->turbo.projections = dimension / 4;
    if (cfg->turbo.projections == 0) cfg->turbo.projections = 2;
    cfg->turbo.seed = 42;
    cfg->turbo.use_qjl = 1;
    cfg->turbo.rotation = GV_TURBOQUANT_ROTATION_AUTO;
}

typedef struct {
    const GV_IVFTurboQuantIndex *idx;
    const float *q;
    GV_DistanceType dt;
    const GV_TurboQuantQuery *prepared;
} TqQuery;

/** @brief Code-based distance for EUCLIDEAN/COSINE/DOT, exact float distance for other metrics. */
static float ivfturboquant_approx(void *ctx, const GV_IVFEntry *e) {
    const TqQuery *c = (const TqQuery *)ctx;
    if (c->dt == GV_DISTANCE_EUCLIDEAN || c->dt == GV_DISTANCE_COSINE || c->dt == GV_DISTANCE_DOT_PRODUCT) {
        float d = turboquant_distance_prepared(c->idx->quantizer, (const GV_TurboQuantCode *)e->payload,
                                               c->prepared, c->dt);
        if (c->dt == GV_DISTANCE_EUCLIDEAN) d = sqrtf(d > 0.0f ? d : 0.0f);
        return d;
    }
    return gv_distance_raw(c->q, e->vector->data, c->idx->set.dim, c->dt);
}

void *ivfturboquant_create(size_t dimension, const GV_IVFTurboQuantConfig *config) {
    if (dimension == 0 || dimension % 2 != 0) return NULL;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)gv_calloc(1, sizeof(GV_IVFTurboQuantIndex));
    if (!idx) return NULL;
    if (config) idx->config = *config;
    else ivfturboquant_default_config(dimension, &idx->config);
    if (idx->config.nlist == 0 ||
        ivf_set_init(&idx->set, dimension, idx->config.nlist, idx->config.use_cosine,
                     ivfturboquant_code_free) != 0) {
        gv_free(idx);
        return NULL;
    }
    idx->config.nprobe = ivf_resolve_nprobe(idx->config.nprobe, idx->config.nlist);
    idx->quantizer = turboquant_create(dimension, &idx->config.turbo);
    if (!idx->quantizer) {
        ivf_set_free(&idx->set);
        gv_free(idx);
        return NULL;
    }
    return idx;
}

int ivfturboquant_train(void *index, const float *data, size_t count) {
    if (!index || !data || count == 0) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    const size_t dim = idx->set.dim, nlist = idx->config.nlist;
    if (count < nlist) return -1;
    float *train_buf = ivf_prepare_training_buffer(data, count, dim, idx->config.use_cosine);
    float *centroids = (float *)gv_alloc(nlist * dim * sizeof(float));
    int rc = (train_buf && centroids)
                 ? ivf_train_centroids(train_buf, count, dim, nlist, idx->config.train_iters, centroids)
                 : -1;
    gv_free(train_buf);
    if (rc == 0 && idx->set.next_id > 0) {
        rc = ivf_set_apply_centroids(&idx->set, centroids);
    } else if (rc == 0) {
        memcpy(idx->set.centroids, centroids, nlist * dim * sizeof(float));
    }
    gv_free(centroids);
    if (rc == 0) idx->trained = 1;
    return rc;
}

int ivfturboquant_insert(void *index, GV_Vector *vector) {
    if (!index || !vector || !vector->data) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || vector->dimension != idx->set.dim) return -1;
    GV_TurboQuantCode *code = turboquant_encode(idx->quantizer, vector->data);
    if (!code) return -1;
    size_t list = ivf_set_assign(&idx->set, idx->set.centroids, vector->data);
    if (ivf_set_add(&idx->set, list, vector, code, idx->set.next_id, 0) != 0) {
        turboquant_code_destroy(code);
        return -1;
    }
    return 0;
}

int ivfturboquant_search(void *index, const GV_Vector *query, size_t k,
                         GV_SearchResult *results, GV_DistanceType distance_type,
                         const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || query->dimension != idx->set.dim) return -1;
    if (k == 0 || idx->set.live == 0) return 0;
    GV_TurboQuantQuery prepared;
    if (turboquant_prepare_query(idx->quantizer, query->data, &prepared) != 0) return -1;
    TqQuery c = {.idx = idx, .q = query->data, .dt = distance_type, .prepared = &prepared};
    int n = ivf_set_search(&idx->set, query->data, k, idx->config.nprobe, idx->config.default_rerank,
                           distance_type, filter_key, filter_value, ivfturboquant_approx, &c, results);
    turboquant_query_destroy(&prepared);
    return n;
}

int ivfturboquant_range_search(void *index, const GV_Vector *query, float radius,
                               GV_SearchResult *results, size_t max_results,
                               GV_DistanceType distance_type,
                               const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results || isnan(radius)) return -1;
    if (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || query->dimension != idx->set.dim) return -1;
    return ivf_set_range_search(&idx->set, query->data, radius, max_results, idx->config.nprobe,
                                distance_type, filter_key, filter_value, results);
}

int ivfturboquant_is_trained(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->trained : 0;
}

void ivfturboquant_destroy(void *index) {
    if (!index) return;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    ivf_set_free(&idx->set);
    if (idx->quantizer) turboquant_destroy(idx->quantizer);
    gv_free(idx);
}

size_t ivfturboquant_count(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->set.live : 0;
}

void ivfturboquant_set_nprobe(void *index, size_t nprobe) {
    if (!index) return;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    idx->config.nprobe = ivf_resolve_nprobe(nprobe, idx->config.nlist);
}

size_t ivfturboquant_get_nprobe(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->config.nprobe : 0;
}

int ivfturboquant_delete(void *index, size_t entry_index) {
    if (!index) return -1;
    return ivf_set_delete(&((GV_IVFTurboQuantIndex *)index)->set, entry_index);
}

int ivfturboquant_update(void *index, size_t entry_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (dimension != idx->set.dim) return -1;
    GV_IVFEntry *e = ivf_set_find(&idx->set, entry_index, NULL);
    if (!e || e->deleted) return -1;
    GV_TurboQuantCode *code = turboquant_encode(idx->quantizer, new_data);
    if (!code) return -1;
    if (idx->trained) {
        size_t target = ivf_set_assign(&idx->set, idx->set.centroids, new_data);
        if (ivf_set_move(&idx->set, entry_index, target) != 0) {
            turboquant_code_destroy(code);
            return -1;
        }
        e = ivf_set_find(&idx->set, entry_index, NULL);
    }
    memcpy(e->vector->data, new_data, dimension * sizeof(float));
    turboquant_code_destroy((GV_TurboQuantCode *)e->payload);
    e->payload = code;
    return 0;
}

int ivfturboquant_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) return -1;
    (void)version;
    const GV_IVFTurboQuantIndex *idx = (const GV_IVFTurboQuantIndex *)index;
    const GV_IVFTurboQuantConfig *c = &idx->config;
    if (write_u32(out, (uint32_t)idx->set.dim) != 0) return -1;
    if (write_u32(out, (uint32_t)c->nlist) != 0) return -1;
    if (write_u32(out, (uint32_t)c->nprobe) != 0) return -1;
    if (write_u32(out, (uint32_t)c->train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)c->use_cosine) != 0) return -1;
    if (write_u32(out, (uint32_t)c->default_rerank) != 0) return -1;
    if (write_u32(out, (uint32_t)c->turbo.bits) != 0) return -1;
    if (write_u32(out, (uint32_t)c->turbo.projections) != 0) return -1;
    if (write_u32(out, (uint32_t)(c->turbo.seed & 0xFFFFFFFFu)) != 0) return -1;
    if (write_u32(out, (uint32_t)(c->turbo.seed >> 32)) != 0) return -1;
    if (write_u32(out, (uint32_t)c->turbo.use_qjl) != 0) return -1;
    if (write_u32(out, (uint32_t)c->turbo.rotation) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->set.next_id) != 0) return -1;
    if (idx->trained) {
        size_t nf = c->nlist * idx->set.dim;
        if (fwrite(idx->set.centroids, sizeof(float), nf, out) != nf) return -1;
    }
    return ivf_set_save_lists(&idx->set, out, NULL, NULL);
}

/** @brief Rebuild an entry's code from its stored floats. */
static int ivfturboquant_payload_read(void *ctx, FILE *in, const float *data, void **payload) {
    (void)in;
    GV_TurboQuantCode *code = turboquant_encode((const GV_TurboQuantizer *)ctx, data);
    if (!code) return -1;
    *payload = code;
    return 0;
}

int ivfturboquant_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (!index_ptr || !in) return -1;
    (void)version;
    uint32_t file_dim = 0, nlist = 0, nprobe = 0, train_iters = 0, use_cosine = 0, default_rerank = 0;
    uint32_t turbo_bits = 0, turbo_projections = 0, turbo_seed_lo = 0, turbo_seed_hi = 0;
    uint32_t turbo_use_qjl = 0, turbo_rotation = 0, trained = 0, next_id = 0;
    if (read_u32(in, &file_dim) != 0 || read_u32(in, &nlist) != 0 || read_u32(in, &nprobe) != 0 ||
        read_u32(in, &train_iters) != 0 || read_u32(in, &use_cosine) != 0 ||
        read_u32(in, &default_rerank) != 0 || read_u32(in, &turbo_bits) != 0 ||
        read_u32(in, &turbo_projections) != 0 || read_u32(in, &turbo_seed_lo) != 0 ||
        read_u32(in, &turbo_seed_hi) != 0 || read_u32(in, &turbo_use_qjl) != 0 ||
        read_u32(in, &turbo_rotation) != 0 || read_u32(in, &trained) != 0 ||
        read_u32(in, &next_id) != 0) return -1;
    if (dimension != 0 && dimension != (size_t)file_dim) return -1;
    if (file_dim == 0 || nlist == 0 || trained > 1 || use_cosine > 1 || turbo_use_qjl > 1 ||
        turbo_bits < 2 || turbo_bits > 16 || turbo_rotation > (uint32_t)GV_TURBOQUANT_ROTATION_QR) return -1;
    size_t centroid_bytes;
    if (ivf_mul3_size(nlist, file_dim, sizeof(float), &centroid_bytes) != 0) return -1;
    if (!ivf_load_sizes_plausible(in, nlist, centroid_bytes, (int)trained)) return -1;

    GV_IVFTurboQuantConfig config = {
        .nlist = nlist, .nprobe = nprobe, .train_iters = train_iters, .use_cosine = (int)use_cosine,
        .default_rerank = default_rerank,
        .turbo = {.bits = (uint8_t)turbo_bits, .projections = turbo_projections,
                  .seed = ((uint64_t)turbo_seed_hi << 32) | turbo_seed_lo, .use_qjl = (int)turbo_use_qjl,
                  .rotation = (GV_TurboQuantRotation)turbo_rotation}};
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)ivfturboquant_create((size_t)file_dim, &config);
    if (!idx) return -1;
    idx->trained = (int)trained;
    if (trained) {
        size_t nf = centroid_bytes / sizeof(float);
        if (fread(idx->set.centroids, sizeof(float), nf, in) != nf) goto fail;
    }
    if (ivf_set_load_lists(&idx->set, in, ivfturboquant_payload_read, idx->quantizer) != 0) goto fail;
    if ((size_t)next_id > idx->set.next_id) idx->set.next_id = next_id;
    *index_ptr = idx;
    return 0;
fail:
    ivfturboquant_destroy(idx);
    return -1;
}

size_t ivfturboquant_nlist(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->config.nlist : 0;
}

float *ivfturboquant_snapshot_live(const void *index, size_t *out_count) {
    if (!index || !((const GV_IVFTurboQuantIndex *)index)->trained) return NULL;
    return ivf_set_snapshot_live(&((const GV_IVFTurboQuantIndex *)index)->set, out_count);
}

int ivfturboquant_apply_centroids(void *index, const float *centroids, size_t nlist) {
    if (!index || !centroids) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || nlist != idx->config.nlist) return -1;
    return ivf_set_apply_centroids(&idx->set, centroids);
}

float ivfturboquant_compute_inertia(const void *index) {
    if (!index || !((const GV_IVFTurboQuantIndex *)index)->trained) return -1.0f;
    return ivf_set_inertia(&((const GV_IVFTurboQuantIndex *)index)->set);
}

size_t ivfturboquant_next_id(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->set.next_id : 0;
}
