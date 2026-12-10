#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#include "specialized/quantization.h"
#include "core/utils.h"

/* File format constants */
#define GV_QUANT_MAGIC_0 'G'
#define GV_QUANT_MAGIC_1 'V'
#define GV_QUANT_MAGIC_2 'Q'
#define GV_QUANT_MAGIC_3 'T'
#define GV_QUANT_FILE_VERSION 1

/* Internal codebook structure */
struct GV_QuantCodebook {
    GV_QuantType type;
    GV_QuantMode mode;
    size_t       dimension;

    /* Per-dimension statistics used for scalar quantization.
     * Asymmetric mode: min_vals / max_vals  (range mapping).
     * Symmetric mode:  mean_vals / std_vals (zero-centred mapping).       */
    float *min_vals;
    float *max_vals;
    float *mean_vals;
    float *std_vals;

    /* Ternary threshold (fraction of standard deviation). */
    float ternary_threshold;

    /* RaBitQ rotation matrix (dimension * dimension floats), stored
     * row-major.  NULL when use_rabitq == 0. */
    float *rotation;
    int    use_rabitq;
    uint64_t rabitq_seed;
};

/* Simple xorshift64 PRNG (deterministic, no global state) */
static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

/* RaBitQ: generate a random orthogonal matrix via Householder */
/* reflections.  Produces a dimension x dimension rotation matrix. */
static float *rabitq_generate_rotation(size_t dimension, uint64_t seed) {
    float *R = (float *)gv_alloc(dimension * dimension * sizeof(float));
    if (!R) return NULL;

    /* Start with identity. */
    memset(R, 0, dimension * dimension * sizeof(float));
    for (size_t i = 0; i < dimension; i++) {
        R[i * dimension + i] = 1.0f;
    }

    uint64_t rng = seed ? seed : 0x123456789ABCULL;

    float *v = (float *)gv_alloc(dimension * sizeof(float));
    float *tmp_row = (float *)gv_alloc(dimension * sizeof(float));
    if (!v || !tmp_row) {
        gv_free(v);
        gv_free(tmp_row);
        gv_free(R);
        return NULL;
    }

    /* Apply (dimension - 1) random Householder reflections.
     * Each reflection H_k = I - 2 v v^T is applied to the current matrix
     * from the left:  R <- H_k R.  The resulting product is a uniformly
     * random orthogonal matrix (Stewart's algorithm). */
    for (size_t k = 0; k < dimension - 1; k++) {
        /* Generate a random vector of length (dimension - k) and normalise. */
        float norm_sq = 0.0f;
        for (size_t i = k; i < dimension; i++) {
            /* Map PRNG output to a float in roughly [-1, 1]. */
            uint64_t r = xorshift64(&rng);
            float f = (float)((int64_t)(r & 0x7FFFFFFFULL) - 0x3FFFFFFFLL)
                      / (float)0x3FFFFFFFLL;
            v[i] = f;
            norm_sq += f * f;
        }
        for (size_t i = 0; i < k; i++) {
            v[i] = 0.0f;
        }

        if (norm_sq < 1e-12f) continue;

        float inv_norm = 1.0f / sqrtf(norm_sq);
        for (size_t i = k; i < dimension; i++) {
            v[i] *= inv_norm;
        }

        /* Apply H = I - 2 v v^T to R from the left.
         * For each column j of R:  R[:,j] -= 2 v (v^T R[:,j])  */
        for (size_t j = 0; j < dimension; j++) {
            float dot = 0.0f;
            for (size_t i = k; i < dimension; i++) {
                dot += v[i] * R[i * dimension + j];
            }
            dot *= 2.0f;
            for (size_t i = k; i < dimension; i++) {
                R[i * dimension + j] -= dot * v[i];
            }
        }
    }

    gv_free(v);
    gv_free(tmp_row);
    return R;
}

/* Helper: apply rotation matrix to a vector (out = R * in). */
static void apply_rotation(const float *R, const float *in, float *out,
                           size_t dimension) {
    for (size_t i = 0; i < dimension; i++) {
        float sum = 0.0f;
        for (size_t j = 0; j < dimension; j++) {
            sum += R[i * dimension + j] * in[j];
        }
        out[i] = sum;
    }
}

/* Helper: apply transpose of rotation matrix (out = R^T * in). */
static void apply_rotation_transpose(const float *R, const float *in,
                                     float *out, size_t dimension) {
    for (size_t i = 0; i < dimension; i++) {
        float sum = 0.0f;
        for (size_t j = 0; j < dimension; j++) {
            sum += R[j * dimension + i] * in[j];
        }
        out[i] = sum;
    }
}

/* Bits-per-value for each quantization type */
static size_t bits_per_value(GV_QuantType type) {
    switch (type) {
        case GV_QUANT_BINARY:  return 1;
        case GV_QUANT_TERNARY: return 2; /* stored as 2 bits */
        case GV_QUANT_2BIT:    return 2;
        case GV_QUANT_4BIT:    return 4;
        case GV_QUANT_8BIT:    return 8;
    }
    return 0;
}

/* Number of quantization levels for scalar types */
static size_t quant_levels(GV_QuantType type) {
    switch (type) {
        case GV_QUANT_BINARY:  return 2;
        case GV_QUANT_TERNARY: return 3;
        case GV_QUANT_2BIT:    return 4;
        case GV_QUANT_4BIT:    return 16;
        case GV_QUANT_8BIT:    return 256;
    }
    return 0;
}

void quant_config_init(GV_QuantConfig *config) {
    if (!config) return;
    config->type        = GV_QUANT_8BIT;
    config->mode        = GV_QUANT_SYMMETRIC;
    config->use_rabitq  = 0;
    config->rabitq_seed = 0;
}

size_t quant_code_size(const GV_QuantCodebook *cb, size_t dimension) {
    if (!cb || dimension == 0) return 0;
    size_t bpv = bits_per_value(cb->type);
    if (bpv == 0) return 0;
    return (dimension * bpv + 7) / 8;
}

float quant_memory_ratio(const GV_QuantCodebook *cb, size_t dimension) {
    if (!cb || dimension == 0) return 0.0f;
    size_t code_bytes = quant_code_size(cb, dimension);
    if (code_bytes == 0) return 0.0f;
    return (float)(dimension * sizeof(float)) / (float)code_bytes;
}

GV_QuantCodebook *quant_train(const float *vectors, size_t count,
                                 size_t dimension,
                                 const GV_QuantConfig *config) {
    if (!vectors || count == 0 || dimension == 0 || !config) return NULL;

    GV_QuantCodebook *cb = (GV_QuantCodebook *)gv_calloc(1, sizeof(GV_QuantCodebook));
    if (!cb) return NULL;

    cb->type      = config->type;
    cb->mode      = config->mode;
    cb->dimension = dimension;
    cb->ternary_threshold = 0.5f; /* default: half a std-dev */

    cb->min_vals  = (float *)gv_alloc(dimension * sizeof(float));
    cb->max_vals  = (float *)gv_alloc(dimension * sizeof(float));
    cb->mean_vals = (float *)gv_alloc(dimension * sizeof(float));
    cb->std_vals  = (float *)gv_alloc(dimension * sizeof(float));
    if (!cb->min_vals || !cb->max_vals || !cb->mean_vals || !cb->std_vals) {
        quant_codebook_destroy(cb);
        return NULL;
    }

    for (size_t d = 0; d < dimension; d++) {
        cb->min_vals[d]  = FLT_MAX;
        cb->max_vals[d]  = -FLT_MAX;
        cb->mean_vals[d] = 0.0f;
    }

    /* First pass: min, max, mean. */
    for (size_t i = 0; i < count; i++) {
        const float *v = &vectors[i * dimension];
        for (size_t d = 0; d < dimension; d++) {
            float val = v[d];
            if (val < cb->min_vals[d]) cb->min_vals[d] = val;
            if (val > cb->max_vals[d]) cb->max_vals[d] = val;
            cb->mean_vals[d] += val;
        }
    }

    float inv_count = 1.0f / (float)count;
    for (size_t d = 0; d < dimension; d++) {
        cb->mean_vals[d] *= inv_count;
    }

    /* Second pass: standard deviation. */
    for (size_t d = 0; d < dimension; d++) {
        cb->std_vals[d] = 0.0f;
    }
    for (size_t i = 0; i < count; i++) {
        const float *v = &vectors[i * dimension];
        for (size_t d = 0; d < dimension; d++) {
            float diff = v[d] - cb->mean_vals[d];
            cb->std_vals[d] += diff * diff;
        }
    }
    for (size_t d = 0; d < dimension; d++) {
        cb->std_vals[d] = sqrtf(cb->std_vals[d] * inv_count);
        if (cb->std_vals[d] < 1e-9f) {
            cb->std_vals[d] = 1e-9f;
        }
    }

    /* RaBitQ rotation (binary mode only) */
    cb->use_rabitq  = 0;
    cb->rabitq_seed = 0;
    cb->rotation    = NULL;

    if (config->type == GV_QUANT_BINARY && config->use_rabitq) {
        cb->use_rabitq  = 1;
        cb->rabitq_seed = config->rabitq_seed;
        cb->rotation = rabitq_generate_rotation(dimension, config->rabitq_seed);
        if (!cb->rotation) {
            quant_codebook_destroy(cb);
            return NULL;
        }
    }

    return cb;
}

/**
 * Quantise a single scalar value to an integer code [0, levels-1]
 * using the per-dimension min/max (asymmetric) or mean/std (symmetric).
 */
static uint8_t scalar_quantize_value(float val, float lo, float hi,
                                     size_t levels) {
    if (hi <= lo) return 0;
    float norm = (val - lo) / (hi - lo);
    if (norm < 0.0f) norm = 0.0f;
    if (norm > 1.0f) norm = 1.0f;
    size_t q = (size_t)(norm * (float)(levels - 1) + 0.5f);
    if (q >= levels) q = levels - 1;
    return (uint8_t)q;
}

/**
 * Dequantise an integer code back to a float value.
 */
static float scalar_dequantize_value(uint8_t code, float lo, float hi,
                                     size_t levels) {
    if (levels <= 1) return lo;
    return lo + (float)code / (float)(levels - 1) * (hi - lo);
}

/**
 * Get effective lo/hi for a given dimension from the codebook.
 */
static void get_quant_range(const GV_QuantCodebook *cb, size_t d,
                            float *lo, float *hi) {
    if (cb->mode == GV_QUANT_ASYMMETRIC) {
        *lo = cb->min_vals[d];
        *hi = cb->max_vals[d];
    } else {
        /* Symmetric: centre on mean, span +/- 3 standard deviations. */
        float half = 3.0f * cb->std_vals[d];
        *lo = cb->mean_vals[d] - half;
        *hi = cb->mean_vals[d] + half;
    }
}

int quant_encode(const GV_QuantCodebook *cb, const float *vector,
                    size_t dimension, uint8_t *codes) {
    if (!cb || !vector || !codes) return -1;
    if (dimension != cb->dimension) return -1;

    size_t code_bytes = quant_code_size(cb, dimension);
    memset(codes, 0, code_bytes);

    /* Optional scratch buffer for rotated vector (RaBitQ). */
    float *rotated = NULL;
    const float *src = vector;

    if (cb->use_rabitq && cb->rotation) {
        rotated = (float *)gv_alloc(dimension * sizeof(float));
        if (!rotated) return -1;
        apply_rotation(cb->rotation, vector, rotated, dimension);
        src = rotated;
    }

    switch (cb->type) {

    case GV_QUANT_BINARY: {
        /* 1-bit: sign of each component, packed MSB-first. */
        for (size_t d = 0; d < dimension; d++) {
            if (src[d] >= 0.0f) {
                codes[d / 8] |= (uint8_t)(1U << (7 - (d % 8)));
            }
        }
        break;
    }

    case GV_QUANT_TERNARY: {
        /* 1.5-bit stored as 2 bits per value.
         * Encoding:  00 = -1,  01 = 0,  10 = +1.
         * Values within [-threshold*std, +threshold*std] map to 0. */
        for (size_t d = 0; d < dimension; d++) {
            float thresh = cb->ternary_threshold * cb->std_vals[d];
            uint8_t code;
            if (vector[d] > thresh) {
                code = 2; /* +1 */
            } else if (vector[d] < -thresh) {
                code = 0; /* -1 */
            } else {
                code = 1; /*  0 */
            }
            size_t bit_pos = d * 2;
            size_t byte_idx = bit_pos / 8;
            size_t shift = 6 - (bit_pos % 8);
            codes[byte_idx] |= (uint8_t)(code << shift);
        }
        break;
    }

    case GV_QUANT_2BIT: {
        /* 4 levels, 4 values per byte, packed MSB-first (2 bits each). */
        size_t levels = quant_levels(GV_QUANT_2BIT);
        for (size_t d = 0; d < dimension; d++) {
            float lo, hi;
            get_quant_range(cb, d, &lo, &hi);
            uint8_t q = scalar_quantize_value(vector[d], lo, hi, levels);
            size_t bit_pos = d * 2;
            size_t byte_idx = bit_pos / 8;
            size_t shift = 6 - (bit_pos % 8);
            codes[byte_idx] |= (uint8_t)(q << shift);
        }
        break;
    }

    case GV_QUANT_4BIT: {
        /* 16 levels, 2 values per byte, high nibble first. */
        size_t levels = quant_levels(GV_QUANT_4BIT);
        for (size_t d = 0; d < dimension; d++) {
            float lo, hi;
            get_quant_range(cb, d, &lo, &hi);
            uint8_t q = scalar_quantize_value(vector[d], lo, hi, levels);
            size_t byte_idx = d / 2;
            if (d % 2 == 0) {
                codes[byte_idx] |= (uint8_t)(q << 4);
            } else {
                codes[byte_idx] |= q;
            }
        }
        break;
    }

    case GV_QUANT_8BIT: {
        /* 256 levels, one byte per dimension. */
        size_t levels = quant_levels(GV_QUANT_8BIT);
        for (size_t d = 0; d < dimension; d++) {
            float lo, hi;
            get_quant_range(cb, d, &lo, &hi);
            codes[d] = scalar_quantize_value(vector[d], lo, hi, levels);
        }
        break;
    }
    }

    gv_free(rotated);
    return 0;
}

/** @brief Dequantize dimension @p d of a scalar (non-binary) code. */
static float quant_decode_scalar(const GV_QuantCodebook *cb, const uint8_t *codes, size_t d) {
    uint8_t q;
    switch (cb->type) {
    case GV_QUANT_TERNARY:
        q = (codes[d / 4] >> (6 - (d * 2) % 8)) & 0x03;
        if (q == 2) return cb->std_vals[d];
        if (q == 0) return -cb->std_vals[d];
        return 0.0f;
    case GV_QUANT_2BIT:
        q = (codes[d / 4] >> (6 - (d * 2) % 8)) & 0x03;
        break;
    case GV_QUANT_4BIT:
        q = (d % 2 == 0) ? (codes[d / 2] >> 4) & 0x0F : codes[d / 2] & 0x0F;
        break;
    case GV_QUANT_8BIT:
        q = codes[d];
        break;
    default:
        return 0.0f;
    }
    float lo, hi;
    get_quant_range(cb, d, &lo, &hi);
    return scalar_dequantize_value(q, lo, hi, quant_levels(cb->type));
}

int quant_decode(const GV_QuantCodebook *cb, const uint8_t *codes,
                    size_t dimension, float *output) {
    if (!cb || !codes || !output) return -1;
    if (dimension != cb->dimension) return -1;

    switch (cb->type) {

    case GV_QUANT_BINARY: {
        /* Decode to +1 / -1. */
        for (size_t d = 0; d < dimension; d++) {
            int bit = (codes[d / 8] >> (7 - (d % 8))) & 1;
            output[d] = bit ? 1.0f : -1.0f;
        }
        /* If RaBitQ was used, apply the inverse (transpose) rotation. */
        if (cb->use_rabitq && cb->rotation) {
            float *tmp = (float *)gv_alloc(dimension * sizeof(float));
            if (!tmp) return -1;
            memcpy(tmp, output, dimension * sizeof(float));
            apply_rotation_transpose(cb->rotation, tmp, output, dimension);
            gv_free(tmp);
        }
        break;
    }

    case GV_QUANT_TERNARY:
    case GV_QUANT_2BIT:
    case GV_QUANT_4BIT:
    case GV_QUANT_8BIT:
        for (size_t d = 0; d < dimension; d++) {
            output[d] = quant_decode_scalar(cb, codes, d);
        }
        break;
    }

    return 0;
}

/** @brief Hamming distance between two packed MSB-first bit codes of @p dimension bits. */
static size_t quant_hamming(const uint8_t *a_codes, const uint8_t *b_codes,
                            size_t code_bytes, size_t dimension) {
    size_t hamming = 0;
    size_t full_u64 = code_bytes / 8;
    for (size_t i = 0; i < full_u64; i++) {
        uint64_t a, b;
        memcpy(&a, a_codes + i * 8, sizeof(a));
        memcpy(&b, b_codes + i * 8, sizeof(b));
        hamming += gv_popcount64(a ^ b);
    }
    for (size_t i = full_u64 * 8; i < code_bytes; i++) {
        hamming += gv_popcount64((uint64_t)(a_codes[i] ^ b_codes[i]));
    }

    size_t tail_bits = dimension % 8;
    if (tail_bits > 0 && code_bytes > 0) {
        uint8_t mask = (uint8_t)(0xFF << (8 - tail_bits));
        uint8_t last_xor = (a_codes[code_bytes - 1] ^ b_codes[code_bytes - 1]);
        hamming = hamming - gv_popcount64((uint64_t)last_xor) + gv_popcount64((uint64_t)(last_xor & mask));
    }
    return hamming;
}

/** @brief Level index of dimension @p d inside a packed code of @p type. */
static inline size_t quant_code_level(GV_QuantType type, const uint8_t *codes, size_t d) {
    switch (type) {
    case GV_QUANT_BINARY:  return (codes[d / 8] >> (7 - (d % 8))) & 1u;
    case GV_QUANT_TERNARY:
    case GV_QUANT_2BIT:    return (codes[d / 4] >> (6 - (d * 2) % 8)) & 0x03u;
    case GV_QUANT_4BIT:    return (d % 2 == 0) ? (codes[d / 2] >> 4) & 0x0Fu : codes[d / 2] & 0x0Fu;
    case GV_QUANT_8BIT:    return codes[d];
    }
    return 0;
}

/** @brief Reconstructed value of level @p l in dimension @p d (binary: +-1/sqrt(dim) in the rotated space). */
static float quant_level_value(const GV_QuantCodebook *cb, size_t d, size_t l, size_t levels) {
    if (cb->type == GV_QUANT_BINARY) {
        float mag = 1.0f / sqrtf((float)cb->dimension);
        return l ? mag : -mag;
    }
    if (cb->type == GV_QUANT_TERNARY) {
        if (l == 2) return cb->std_vals[d];
        if (l == 0) return -cb->std_vals[d];
        return 0.0f;
    }
    float lo, hi;
    get_quant_range(cb, d, &lo, &hi);
    return scalar_dequantize_value((uint8_t)l, lo, hi, levels);
}

int quant_prepare_query_metric(const GV_QuantCodebook *cb, const float *query, size_t dimension,
                               GV_DistanceType metric, GV_QuantQuery *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!cb || !query || dimension != cb->dimension) return -1;

    out->cb = cb;
    out->dimension = dimension;
    out->levels = quant_levels(cb->type);
    out->metric = metric;

    if (cb->type == GV_QUANT_BINARY &&
        (metric == GV_DISTANCE_EUCLIDEAN || metric == GV_DISTANCE_HAMMING)) {
        out->qcodes = (uint8_t *)gv_calloc(quant_code_size(cb, dimension), sizeof(uint8_t));
        if (!out->qcodes || quant_encode(cb, query, dimension, out->qcodes) != 0) {
            quant_query_destroy(out);
            return -1;
        }
        return 0;
    }

    const float *q = query;
    float *rotated = NULL;
    if (cb->type == GV_QUANT_BINARY && cb->use_rabitq && cb->rotation) {
        rotated = (float *)gv_alloc(dimension * sizeof(float));
        if (!rotated) return -1;
        apply_rotation(cb->rotation, query, rotated, dimension);
        q = rotated;
    }

    size_t levels = out->levels;
    int need_aux = metric == GV_DISTANCE_COSINE || metric == GV_DISTANCE_JACCARD;
    out->dist_table = (float *)gv_alloc(dimension * levels * sizeof(float));
    out->aux_table = need_aux ? (float *)gv_alloc(dimension * levels * sizeof(float)) : NULL;
    if (!out->dist_table || (need_aux && !out->aux_table)) {
        gv_free(rotated);
        quant_query_destroy(out);
        return -1;
    }

    double qn = 0.0;
    for (size_t d = 0; d < dimension; d++) {
        float x = q[d];
        qn += (double)x * x;
        for (size_t l = 0; l < levels; l++) {
            float r = quant_level_value(cb, d, l, levels);
            float t;
            switch (metric) {
            case GV_DISTANCE_MANHATTAN:   t = fabsf(x - r); break;
            case GV_DISTANCE_DOT_PRODUCT:
            case GV_DISTANCE_COSINE:
            case GV_DISTANCE_JACCARD:     t = x * r; break;
            case GV_DISTANCE_HAMMING:     t = ((x > 0.0f) != (r > 0.0f)) ? 1.0f : 0.0f; break;
            case GV_DISTANCE_EUCLIDEAN:
            default:                      t = (x - r) * (x - r); break;
            }
            out->dist_table[d * levels + l] = t;
            if (need_aux) out->aux_table[d * levels + l] = r * r;
        }
    }
    out->query_norm_sq = (float)qn;
    gv_free(rotated);
    return 0;
}

int quant_prepare_query(const GV_QuantCodebook *cb, const float *query,
                        size_t dimension, GV_QuantQuery *out) {
    return quant_prepare_query_metric(cb, query, dimension, GV_DISTANCE_EUCLIDEAN, out);
}

void quant_query_destroy(GV_QuantQuery *query) {
    if (!query) return;
    gv_free(query->qcodes);
    gv_free(query->dist_table);
    gv_free(query->aux_table);
    query->qcodes = NULL;
    query->dist_table = NULL;
    query->aux_table = NULL;
}

float quant_distance_prepared(const GV_QuantQuery *query, const uint8_t *codes) {
    if (!query || !query->cb || !codes) return NAN;
    const GV_QuantCodebook *cb = query->cb;
    size_t dimension = query->dimension;

    if (query->qcodes) {
        return (float)quant_hamming(query->qcodes, codes,
                                    quant_code_size(cb, dimension), dimension);
    }
    const float *table = query->dist_table;
    if (!table) return NAN;
    size_t levels = query->levels;
    float sum = 0.0f, aux = 0.0f;
    if (cb->type == GV_QUANT_8BIT) {
        for (size_t d = 0; d < dimension; d++) sum += table[d * levels + codes[d]];
        if (query->aux_table)
            for (size_t d = 0; d < dimension; d++) aux += query->aux_table[d * levels + codes[d]];
    } else {
        for (size_t d = 0; d < dimension; d++) {
            size_t l = quant_code_level(cb->type, codes, d);
            if (l >= levels) l = levels - 1;
            sum += table[d * levels + l];
            if (query->aux_table) aux += query->aux_table[d * levels + l];
        }
    }

    switch (query->metric) {
    case GV_DISTANCE_DOT_PRODUCT:
        return -sum;
    case GV_DISTANCE_COSINE: {
        float denom = sqrtf(query->query_norm_sq) * sqrtf(aux);
        return denom > 0.0f ? 1.0f - sum / denom : 1.0f;
    }
    case GV_DISTANCE_JACCARD: {
        float denom = query->query_norm_sq + aux - sum;
        if (denom <= 0.0f) return 0.0f;
        float t = sum / denom;
        if (t > 1.0f) t = 1.0f; else if (t < 0.0f) t = 0.0f;
        return 1.0f - t;
    }
    case GV_DISTANCE_MANHATTAN:
    case GV_DISTANCE_HAMMING:
        return sum;
    case GV_DISTANCE_EUCLIDEAN:
    default:
        return sqrtf(sum);
    }
}

float quant_distance_metric(const GV_QuantCodebook *cb, const float *query, size_t dimension,
                            const uint8_t *codes, GV_DistanceType metric) {
    if (!codes) return NAN;
    GV_QuantQuery prepared;
    if (quant_prepare_query_metric(cb, query, dimension, metric, &prepared) != 0) return NAN;
    float dist = quant_distance_prepared(&prepared, codes);
    quant_query_destroy(&prepared);
    return dist;
}

float quant_distance(const GV_QuantCodebook *cb, const float *query,
                        size_t dimension, const uint8_t *codes) {
    float d = quant_distance_metric(cb, query, dimension, codes, GV_DISTANCE_EUCLIDEAN);
    return isnan(d) ? -1.0f : d;
}

/* Symmetric distance(both quantized) */

float quant_distance_qq(const GV_QuantCodebook *cb,
                           const uint8_t *codes_a, const uint8_t *codes_b,
                           size_t dimension) {
    if (!cb || !codes_a || !codes_b) return -1.0f;
    if (dimension != cb->dimension) return -1.0f;

    if (cb->type == GV_QUANT_BINARY) {
        return (float)quant_hamming(codes_a, codes_b, quant_code_size(cb, dimension), dimension);
    }

    float dist_sq = 0.0f;
    for (size_t d = 0; d < dimension; d++) {
        float diff = quant_decode_scalar(cb, codes_a, d) - quant_decode_scalar(cb, codes_b, d);
        dist_sq += diff * diff;
    }

    return sqrtf(dist_sq);
}

int quant_codebook_save(const GV_QuantCodebook *cb, const char *path) {
    if (!cb || !path) return -1;

    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    if (write_u8(f, GV_QUANT_MAGIC_0) != 0) goto fail;
    if (write_u8(f, GV_QUANT_MAGIC_1) != 0) goto fail;
    if (write_u8(f, GV_QUANT_MAGIC_2) != 0) goto fail;
    if (write_u8(f, GV_QUANT_MAGIC_3) != 0) goto fail;

    if (write_u32(f, GV_QUANT_FILE_VERSION) != 0) goto fail;

    if (write_u32(f, (uint32_t)cb->type)      != 0) goto fail;
    if (write_u32(f, (uint32_t)cb->mode)       != 0) goto fail;
    if (write_u32(f, (uint32_t)cb->dimension)  != 0) goto fail;
    if (write_u32(f, (uint32_t)cb->use_rabitq) != 0) goto fail;
    if (write_u64(f, cb->rabitq_seed)          != 0) goto fail;
    if (write_f32(f, cb->ternary_threshold)    != 0) goto fail;

    size_t dim = cb->dimension;
    if (fwrite(cb->min_vals,  sizeof(float), dim, f) != dim) goto fail;
    if (fwrite(cb->max_vals,  sizeof(float), dim, f) != dim) goto fail;
    if (fwrite(cb->mean_vals, sizeof(float), dim, f) != dim) goto fail;
    if (fwrite(cb->std_vals,  sizeof(float), dim, f) != dim) goto fail;

    if (cb->use_rabitq && cb->rotation) {
        size_t n = dim * dim;
        if (fwrite(cb->rotation, sizeof(float), n, f) != n) goto fail;
    }

    if (fclose(f) != 0) return -1;
    return 0;

fail:
    fclose(f);
    return -1;
}

GV_QuantCodebook *quant_codebook_load(const char *path) {
    if (!path) return NULL;

    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    uint8_t mag[4];
    if (read_u8(f, &mag[0]) != 0) goto fail;
    if (read_u8(f, &mag[1]) != 0) goto fail;
    if (read_u8(f, &mag[2]) != 0) goto fail;
    if (read_u8(f, &mag[3]) != 0) goto fail;
    if (mag[0] != GV_QUANT_MAGIC_0 || mag[1] != GV_QUANT_MAGIC_1 ||
        mag[2] != GV_QUANT_MAGIC_2 || mag[3] != GV_QUANT_MAGIC_3)
        goto fail;

    uint32_t version = 0;
    if (read_u32(f, &version) != 0) goto fail;
    if (version != GV_QUANT_FILE_VERSION) goto fail;

    uint32_t type_u32 = 0, mode_u32 = 0, dim_u32 = 0, rabitq_u32 = 0;
    uint64_t seed_u64 = 0;
    float    thresh_f = 0.0f;

    if (read_u32(f, &type_u32)   != 0) goto fail;
    if (read_u32(f, &mode_u32)   != 0) goto fail;
    if (read_u32(f, &dim_u32)    != 0) goto fail;
    if (read_u32(f, &rabitq_u32) != 0) goto fail;
    if (read_u64(f, &seed_u64)   != 0) goto fail;
    if (read_f32(f, &thresh_f)   != 0) goto fail;

    size_t dim = (size_t)dim_u32;
    if (dim == 0) goto fail;

    GV_QuantCodebook *cb = (GV_QuantCodebook *)gv_calloc(1, sizeof(GV_QuantCodebook));
    if (!cb) goto fail;

    cb->type               = (GV_QuantType)type_u32;
    cb->mode               = (GV_QuantMode)mode_u32;
    cb->dimension          = dim;
    cb->use_rabitq         = (int)rabitq_u32;
    cb->rabitq_seed        = seed_u64;
    cb->ternary_threshold  = thresh_f;

    cb->min_vals  = (float *)gv_alloc(dim * sizeof(float));
    cb->max_vals  = (float *)gv_alloc(dim * sizeof(float));
    cb->mean_vals = (float *)gv_alloc(dim * sizeof(float));
    cb->std_vals  = (float *)gv_alloc(dim * sizeof(float));
    if (!cb->min_vals || !cb->max_vals || !cb->mean_vals || !cb->std_vals) {
        quant_codebook_destroy(cb);
        goto fail;
    }

    if (fread(cb->min_vals,  sizeof(float), dim, f) != dim) { quant_codebook_destroy(cb); goto fail; }
    if (fread(cb->max_vals,  sizeof(float), dim, f) != dim) { quant_codebook_destroy(cb); goto fail; }
    if (fread(cb->mean_vals, sizeof(float), dim, f) != dim) { quant_codebook_destroy(cb); goto fail; }
    if (fread(cb->std_vals,  sizeof(float), dim, f) != dim) { quant_codebook_destroy(cb); goto fail; }

    cb->rotation = NULL;
    if (cb->use_rabitq) {
        /* Guard dim*dim and *sizeof(float) against overflow (dim is file-read):
         * an undersized alloc would be overrun by the fread below. */
        if (dim != 0 && dim > SIZE_MAX / dim) { quant_codebook_destroy(cb); goto fail; }
        size_t n = dim * dim;
        if (n > SIZE_MAX / sizeof(float)) { quant_codebook_destroy(cb); goto fail; }
        cb->rotation = (float *)gv_alloc(n * sizeof(float));
        if (!cb->rotation) { quant_codebook_destroy(cb); goto fail; }
        if (fread(cb->rotation, sizeof(float), n, f) != n) {
            quant_codebook_destroy(cb);
            goto fail;
        }
    }

    fclose(f);
    return cb;

fail:
    fclose(f);
    return NULL;
}

void quant_codebook_destroy(GV_QuantCodebook *cb) {
    if (!cb) return;
    gv_free(cb->min_vals);
    gv_free(cb->max_vals);
    gv_free(cb->mean_vals);
    gv_free(cb->std_vals);
    gv_free(cb->rotation);
    gv_free(cb);
}
