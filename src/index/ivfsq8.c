#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivfsq8.h"
#include "index/ivf_base.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/utils.h"

typedef struct {
    GV_IVFSQ8Config config;
    GV_IVFEntrySet set;
    GV_ScalarQuantVector *scalar_quant_template;
    float *sq_min;    /**< Per-dimension decode offset. */
    float *sq_scale;  /**< Per-dimension decode step: value = sq_min + code * sq_scale. */
    int trained;
} GV_IVFSQ8Index;

/** @brief Expand @p tmpl's (global or per-dimension) ranges into dim-long offset/step arrays. */
static int ivfsq8_decode_tables(size_t dim, const GV_ScalarQuantVector *tmpl, float **mn, float **sc) {
    float *a = (float *)gv_alloc(dim * sizeof(float));
    float *b = (float *)gv_alloc(dim * sizeof(float));
    if (!a || !b) { gv_free(a); gv_free(b); return -1; }
    for (size_t i = 0; i < dim; ++i) {
        float lo = tmpl->per_dimension ? tmpl->min_vals[i] : tmpl->min_vals[0];
        float hi = tmpl->per_dimension ? tmpl->max_vals[i] : tmpl->max_vals[0];
        a[i] = lo;
        b[i] = (hi - lo) / 255.0f;
    }
    *mn = a;
    *sc = b;
    return 0;
}

/** @brief Install @p tmpl as the trained template, rebuilding the decode tables; frees the old one. */
static int ivfsq8_set_template(GV_IVFSQ8Index *idx, GV_ScalarQuantVector *tmpl) {
    float *mn = NULL, *sc = NULL;
    if (ivfsq8_decode_tables(idx->set.dim, tmpl, &mn, &sc) != 0) return -1;
    scalar_quant_vector_destroy(idx->scalar_quant_template);
    gv_free(idx->sq_min);
    gv_free(idx->sq_scale);
    idx->scalar_quant_template = tmpl;
    idx->sq_min = mn;
    idx->sq_scale = sc;
    return 0;
}

/** @brief Quantize @p data into @p code (dim bytes) with the template's ranges. */
static void ivfsq8_encode(const GV_IVFSQ8Index *idx, const float *data, uint8_t *code) {
    for (size_t i = 0; i < idx->set.dim; ++i) {
        float step = idx->sq_scale[i];
        if (step <= 0.0f) { code[i] = 0; continue; }
        float q = (data[i] - idx->sq_min[i]) / step + 0.5f;
        code[i] = (uint8_t)(q <= 0.0f ? 0.0f : (q >= 255.0f ? 255.0f : q));
    }
}

/** An entry's payload: its code and the squared norm of the vector the code decodes to. */
typedef struct {
    float norm2;
    uint8_t code[];
} Sq8Code;

/** @brief Set the squared norm that belongs to @p c's code. */
static void ivfsq8_set_norm(const GV_IVFSQ8Index *idx, Sq8Code *c) {
    float acc = 0.0f;
    for (size_t i = 0; i < idx->set.dim; ++i) {
        float v = idx->sq_min[i] + idx->sq_scale[i] * (float)c->code[i];
        acc += v * v;
    }
    c->norm2 = acc;
}

/** @brief Fill @p c from @p data. */
static void ivfsq8_fill(const GV_IVFSQ8Index *idx, const float *data, Sq8Code *c) {
    ivfsq8_encode(idx, data, c->code);
    ivfsq8_set_norm(idx, c);
}

/** @brief Allocate and fill the payload for @p data; NULL on OOM. */
static Sq8Code *ivfsq8_code_new(const GV_IVFSQ8Index *idx, const float *data) {
    Sq8Code *c = (Sq8Code *)gv_alloc(idx->set.code_size);
    if (c) ivfsq8_fill(idx, data, c);
    return c;
}

/** @brief Payload destructor for the entry set. */
static void ivfsq8_code_free(void *p) {
    gv_free(p);
}

typedef struct {
    const GV_IVFSQ8Index *idx;
    const float *q;
    GV_DistanceType dt;
    float qnorm2;
    float base;       /**< Squared distance over the dimensions whose step is zero. */
    float *units;     /**< The query in code steps, then the squared steps, then room for one decoded vector. */
    uint8_t *qcode;   /**< The query rounded to a code, NULL when rounding would cost accuracy. */
    GV_SQ8Kernel kernel;
    GV_SQ8IntKernel full;
} Sq8Query;

/** @brief Prepare @p c to score codes; @p rough allows a rounded query, for distances that only rank. */
static int ivfsq8_query_init(Sq8Query *c, const GV_IVFSQ8Index *idx, const float *q, GV_DistanceType dt, int rough) {
    const size_t dim = idx->set.dim;
    *c = (Sq8Query){.idx = idx, .q = q, .dt = dt, .kernel = gv_sq8_kernel(), .full = gv_sq8_full_kernel()};
    c->units = (float *)gv_alloc(dim * (3 * sizeof(float) + 1));
    if (!c->units) return -1;
    float *w = c->units + dim, err = 0.0f;
    uint8_t *code = (uint8_t *)(w + 2 * dim);
    for (size_t i = 0; i < dim; ++i) {
        float d = q[i] - idx->sq_min[i], sc = idx->sq_scale[i];
        w[i] = sc * sc;
        c->units[i] = w[i] > 0.0f ? d / sc : 0.0f;
        if (!(w[i] > 0.0f)) c->base += d * d;
        c->qnorm2 += q[i] * q[i];
        float u = c->units[i] + 0.5f;
        code[i] = !(u > 0.0f) ? 0 : u >= 255.0f ? 255 : (uint8_t)u;
        err += (c->units[i] - (float)code[i]) * (c->units[i] - (float)code[i]);
    }
    if (rough && !idx->config.per_dimension && err <= 0.25f * (float)dim) c->qcode = code;
    return 0;
}

/** @brief Asymmetric distances from the float query to the 8-bit codes of @p n entries. */
static void ivfsq8_approx(void *ctx, const GV_IVFEntry *const *e, size_t n, float *out) {
    const Sq8Query *c = (const Sq8Query *)ctx;
    const float *mn = c->idx->sq_min, *sc = c->idx->sq_scale;
    const size_t dim = c->idx->set.dim;
    if (c->dt != GV_DISTANCE_EUCLIDEAN && c->dt != GV_DISTANCE_DOT_PRODUCT && c->dt != GV_DISTANCE_COSINE) {
        float *row = c->units + 2 * dim;
        for (size_t k = 0; k < n; ++k) {
            const uint8_t *code = ((const Sq8Code *)e[k]->payload)->code;
            for (size_t i = 0; i < dim; ++i) row[i] = mn[i] + sc[i] * (float)code[i];
            out[k] = gv_distance_raw(c->q, row, dim, c->dt);
        }
        return;
    }
    const uint8_t *codes[64];
    for (size_t at = 0; at < n; at += 64) {
        size_t m = n - at < 64 ? n - at : 64;
        for (size_t k = 0; k < m; ++k) codes[k] = ((const Sq8Code *)e[at + k]->payload)->code;
        if (c->qcode) c->full(c->qcode, c->units[dim], codes, m, dim, out + at);
        else c->kernel(c->units, c->units + dim, codes, m, dim, out + at);
    }
    for (size_t k = 0; k < n; ++k) {
        float l2 = out[k] + c->base, norm2 = ((const Sq8Code *)e[k]->payload)->norm2;
        float dot = 0.5f * (c->qnorm2 + norm2 - l2);
        if (c->dt == GV_DISTANCE_EUCLIDEAN) out[k] = sqrtf(l2);
        else if (c->dt == GV_DISTANCE_DOT_PRODUCT) out[k] = -dot;
        else out[k] = c->qnorm2 > 0.0f && norm2 > 0.0f ? 1.0f - dot / sqrtf(c->qnorm2 * norm2) : 1.0f;
    }
}

void *ivfsq8_create(size_t dimension, const GV_IVFSQ8Config *config) {
    if (dimension == 0) return NULL;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)gv_calloc(1, sizeof(GV_IVFSQ8Index));
    if (!idx) return NULL;
    if (config) {
        idx->config = *config;
    } else {
        idx->config.train_iters = 15;
        idx->config.default_rerank = 200;
    }
    if (ivf_set_init(&idx->set, dimension, idx->config.nlist, idx->config.use_cosine, ivfsq8_code_free) != 0) {
        gv_free(idx);
        return NULL;
    }
    idx->set.code_size = (sizeof(Sq8Code) + dimension + sizeof(float) - 1) & ~(sizeof(float) - 1);
    idx->config.nprobe = ivf_resolve_nprobe(idx->config.nprobe, idx->config.nlist);
    return idx;
}

int ivfsq8_train(void *index, const float *data, size_t count) {
    if (!index || !data || count == 0) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    const size_t dim = idx->set.dim, nlist = idx->config.nlist ? idx->config.nlist : ivf_auto_nlist(count);
    if (count < nlist) return -1;

    GV_ScalarQuantConfig sq_cfg = {.bits = 8, .per_dimension = idx->config.per_dimension ? 1 : 0};
    float *centroids = ivf_train_coarse(data, count, dim, nlist, idx->config.train_iters, idx->config.use_cosine);
    int rc = centroids ? 0 : -1;
    GV_ScalarQuantVector *tmpl = rc == 0 ? scalar_quantize_train(data, count, dim, &sq_cfg) : NULL;
    if (!tmpl) rc = -1;
    if (rc == 0) rc = ivf_set_install_centroids(&idx->set, centroids, nlist);
    if (rc == 0) {
        idx->config.nlist = nlist;
        idx->config.nprobe = ivf_resolve_nprobe(idx->config.nprobe, nlist);
    }
    if (rc == 0 && ivfsq8_set_template(idx, tmpl) != 0) rc = -1;
    else if (rc == 0) tmpl = NULL;
    if (rc == 0) {
        for (size_t c = 0; c < nlist; ++c) {
            GV_IVFEntryList *l = &idx->set.lists[c];
            for (size_t j = 0; j < l->size; ++j) ivfsq8_fill(idx, l->items[j].vector->data, (Sq8Code *)l->items[j].payload);
        }
        idx->trained = 1;
    }
    scalar_quant_vector_destroy(tmpl);
    gv_free(centroids);
    return rc;
}

int ivfsq8_insert(void *index, GV_Vector *vector) {
    if (!index || !vector || !vector->data) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || vector->dimension != idx->set.dim) return -1;
    Sq8Code *code = ivfsq8_code_new(idx, vector->data);
    if (!code) return -1;
    size_t list = ivf_set_assign(&idx->set, idx->set.centroids, vector->data);
    if (ivf_set_add(&idx->set, list, vector, code, idx->set.next_id, 0) != 0) {
        gv_free(code);
        return -1;
    }
    return 0;
}

int ivfsq8_search(void *index, const GV_Vector *query, size_t k,
                  GV_SearchResult *results, GV_DistanceType distance_type,
                  const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || query->dimension != idx->set.dim) return -1;
    if (k == 0 || idx->set.live == 0) return 0;
    Sq8Query c;
    if (ivfsq8_query_init(&c, idx, query->data, distance_type, idx->config.default_rerank > 0) != 0) return -1;
    int n = ivf_set_search(&idx->set, query->data, k, idx->config.nprobe, idx->config.default_rerank,
                           distance_type, filter_key, filter_value, ivfsq8_approx, &c, results);
    gv_free(c.units);
    return n;
}

int ivfsq8_range_search(void *index, const GV_Vector *query, float radius,
                        GV_SearchResult *results, size_t max_results,
                        GV_DistanceType distance_type,
                        const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results || isnan(radius)) return -1;
    if (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || query->dimension != idx->set.dim) return -1;
    return ivf_set_range_search(&idx->set, query->data, radius, max_results, idx->config.nprobe,
                                distance_type, filter_key, filter_value, results);
}

int ivfsq8_is_trained(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->trained : 0;
}

void ivfsq8_destroy(void *index) {
    if (!index) return;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    ivf_set_free(&idx->set);
    scalar_quant_vector_destroy(idx->scalar_quant_template);
    gv_free(idx->sq_min);
    gv_free(idx->sq_scale);
    gv_free(idx);
}

size_t ivfsq8_count(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->set.live : 0;
}

void ivfsq8_set_nprobe(void *index, size_t nprobe) {
    if (!index) return;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    idx->config.nprobe = ivf_resolve_nprobe(nprobe, idx->config.nlist);
}

size_t ivfsq8_get_nprobe(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->config.nprobe : 0;
}

int ivfsq8_delete(void *index, size_t entry_index) {
    if (!index) return -1;
    return ivf_set_delete(&((GV_IVFSQ8Index *)index)->set, entry_index);
}

int ivfsq8_update(void *index, size_t entry_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || dimension != idx->set.dim) return -1;
    GV_IVFEntry *e = ivf_set_find(&idx->set, entry_index, NULL);
    if (!e || e->deleted) return -1;
    size_t target = ivf_set_assign(&idx->set, idx->set.centroids, new_data);
    if (ivf_set_move(&idx->set, entry_index, target) != 0) return -1;
    e = ivf_set_find(&idx->set, entry_index, NULL);
    memcpy(e->vector->data, new_data, dimension * sizeof(float));
    ivfsq8_fill(idx, new_data, (Sq8Code *)e->payload);
    return 0;
}

/** @brief Write the trained template's header and ranges. */
static int ivfsq8_write_scalar_template(FILE *out, const GV_ScalarQuantVector *tmpl) {
    if (write_u32(out, (uint32_t)tmpl->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)tmpl->bits) != 0) return -1;
    if (write_u32(out, (uint32_t)tmpl->per_dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)tmpl->bytes_per_vector) != 0) return -1;
    size_t nvals = tmpl->per_dimension ? tmpl->dimension : 1;
    if (fwrite(tmpl->min_vals, sizeof(float), nvals, out) != nvals) return -1;
    if (fwrite(tmpl->max_vals, sizeof(float), nvals, out) != nvals) return -1;
    return 0;
}

/** @brief Read an 8-bit template written by ivfsq8_write_scalar_template. */
static int ivfsq8_read_scalar_template(FILE *in, GV_ScalarQuantVector **out) {
    uint32_t dim = 0, bits = 0, per_dim = 0, bytes = 0;
    if (read_u32(in, &dim) != 0 || read_u32(in, &bits) != 0 ||
        read_u32(in, &per_dim) != 0 || read_u32(in, &bytes) != 0) return -1;
    if (bits != 8 || per_dim > 1 || bytes != dim || dim == 0) return -1;
    GV_ScalarQuantVector *tmpl = (GV_ScalarQuantVector *)gv_calloc(1, sizeof(GV_ScalarQuantVector));
    if (!tmpl) return -1;
    tmpl->dimension = dim;
    tmpl->bits = 8;
    tmpl->per_dimension = (int)per_dim;
    tmpl->bytes_per_vector = bytes;
    size_t nvals = per_dim ? dim : 1;
    tmpl->min_vals = (float *)gv_alloc(nvals * sizeof(float));
    tmpl->max_vals = (float *)gv_alloc(nvals * sizeof(float));
    if (!tmpl->min_vals || !tmpl->max_vals ||
        fread(tmpl->min_vals, sizeof(float), nvals, in) != nvals ||
        fread(tmpl->max_vals, sizeof(float), nvals, in) != nvals) {
        scalar_quant_vector_destroy(tmpl);
        return -1;
    }
    *out = tmpl;
    return 0;
}

/** @brief Write an entry's code bytes. */
static int ivfsq8_payload_write(void *ctx, FILE *out, const GV_IVFEntry *e) {
    size_t dim = *(const size_t *)ctx;
    return fwrite(((const Sq8Code *)e->payload)->code, 1, dim, out) == dim ? 0 : -1;
}

/** @brief Read an entry's code bytes. */
static int ivfsq8_payload_read(void *ctx, FILE *in, const float *data, void **payload) {
    (void)data;
    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)ctx;
    Sq8Code *code = (Sq8Code *)gv_alloc(idx->set.code_size);
    if (!code) return -1;
    if (fread(code->code, 1, idx->set.dim, in) != idx->set.dim) { gv_free(code); return -1; }
    ivfsq8_set_norm(idx, code);
    *payload = code;
    return 0;
}

int ivfsq8_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) return -1;
    (void)version;
    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)index;
    if (write_u32(out, (uint32_t)idx->set.dim) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nprobe) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.use_cosine) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.per_dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.default_rerank) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->set.next_id) != 0) return -1;
    if (idx->trained) {
        size_t nf = idx->config.nlist * idx->set.dim;
        if (fwrite(idx->set.centroids, sizeof(float), nf, out) != nf) return -1;
        if (!idx->scalar_quant_template || ivfsq8_write_scalar_template(out, idx->scalar_quant_template) != 0)
            return -1;
    }
    size_t dim = idx->set.dim;
    return ivf_set_save_lists(&idx->set, out, ivfsq8_payload_write, &dim);
}

int ivfsq8_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (!index_ptr || !in) return -1;
    (void)version;
    uint32_t file_dim = 0, nlist = 0, nprobe = 0, train_iters = 0;
    uint32_t use_cosine = 0, per_dimension = 0, default_rerank = 0, trained = 0, next_id = 0;
    if (read_u32(in, &file_dim) != 0 || read_u32(in, &nlist) != 0 || read_u32(in, &nprobe) != 0 ||
        read_u32(in, &train_iters) != 0 || read_u32(in, &use_cosine) != 0 ||
        read_u32(in, &per_dimension) != 0 || read_u32(in, &default_rerank) != 0 ||
        read_u32(in, &trained) != 0 || read_u32(in, &next_id) != 0) return -1;
    if (dimension != 0 && dimension != (size_t)file_dim) return -1;
    if (file_dim == 0 || (nlist == 0 && trained) || trained > 1 || use_cosine > 1 || per_dimension > 1) return -1;
    size_t centroid_bytes;
    if (ivf_mul3_size(nlist, file_dim, sizeof(float), &centroid_bytes) != 0) return -1;
    if (!ivf_load_sizes_plausible(in, nlist, centroid_bytes, (int)trained)) return -1;

    GV_IVFSQ8Config config = {.nlist = nlist, .nprobe = nprobe, .train_iters = train_iters,
                              .use_cosine = (int)use_cosine, .per_dimension = (int)per_dimension,
                              .default_rerank = default_rerank};
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)ivfsq8_create((size_t)file_dim, &config);
    if (!idx) return -1;
    if (trained) {
        GV_ScalarQuantVector *tmpl = NULL;
        size_t nf = centroid_bytes / sizeof(float);
        if (fread(idx->set.centroids, sizeof(float), nf, in) != nf ||
            ivfsq8_read_scalar_template(in, &tmpl) != 0) goto fail;
        if (tmpl->dimension != file_dim || tmpl->per_dimension != (int)per_dimension ||
            ivfsq8_set_template(idx, tmpl) != 0) {
            scalar_quant_vector_destroy(tmpl);
            goto fail;
        }
        idx->trained = 1;
    }
    if (ivf_set_load_lists(&idx->set, in, trained ? ivfsq8_payload_read : NULL, idx) != 0) goto fail;
    if (!trained && idx->set.next_id > 0) goto fail;
    if ((size_t)next_id > idx->set.next_id) idx->set.next_id = next_id;
    *index_ptr = idx;
    return 0;
fail:
    ivfsq8_destroy(idx);
    return -1;
}

size_t ivfsq8_nlist(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->config.nlist : 0;
}

float *ivfsq8_snapshot_live(const void *index, size_t *out_count) {
    if (!index || !((const GV_IVFSQ8Index *)index)->trained) return NULL;
    return ivf_set_snapshot_live(&((const GV_IVFSQ8Index *)index)->set, out_count);
}

int ivfsq8_apply_centroids(void *index, const float *centroids, size_t nlist) {
    if (!index || !centroids) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || nlist != idx->config.nlist) return -1;
    return ivf_set_apply_centroids(&idx->set, centroids);
}

float ivfsq8_compute_inertia(const void *index) {
    if (!index || !((const GV_IVFSQ8Index *)index)->trained) return -1.0f;
    return ivf_set_inertia(&((const GV_IVFSQ8Index *)index)->set);
}

size_t ivfsq8_next_id(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->set.next_id : 0;
}
