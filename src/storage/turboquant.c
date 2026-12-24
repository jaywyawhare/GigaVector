#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "storage/turboquant.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/** One block: this header, then dim / 2 radii, dim / 2 angle indices and the QJL signs. */
struct GV_TurboQuantCode {
    size_t dim;
    size_t projections;
    float residual_norm;
    float norm_sq;
    float radii[];
};

struct GV_TurboQuantizer {
    size_t dim;
    uint8_t bits;
    uint8_t polar_bits;
    size_t projections;
    uint64_t seed;
    int use_qjl;
    int use_fhwt;
    float *rotation;
    float *fhwt_signs;
    float *qjl_matrix;
    float *angles;  /**< Cosine and sine of every quantized angle, in pairs. */
};

/** @brief Angle indices of @p code. */
static uint16_t *tq_code_angles(const GV_TurboQuantCode *code) {
    return (uint16_t *)(uintptr_t)(code->radii + code->dim / 2);
}

/** @brief QJL signs of @p code. */
static int8_t *tq_code_signs(const GV_TurboQuantCode *code) {
    return (int8_t *)(tq_code_angles(code) + code->dim / 2);
}

static uint64_t tq_rng(uint64_t *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return *state * 0x2545F4914F6CDD1DULL;
}

static float tq_uniform01(uint64_t *state) {
    return (float)(tq_rng(state) >> 11) * (1.0f / 9007199254740992.0f);
}

static float tq_gaussian(uint64_t *state) {
    float u1 = tq_uniform01(state);
    if (u1 < 1e-10f) {
        u1 = 1e-10f;
    }
    float u2 = tq_uniform01(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

static int tq_is_power_of_two(size_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

static void tq_fwht(float *values, size_t n) {
    size_t step = 1;
    while (step < n) {
        size_t block = step * 2;
        for (size_t start = 0; start < n; start += block) {
            for (size_t offset = 0; offset < step; offset++) {
                float a = values[start + offset];
                float b = values[start + offset + step];
                values[start + offset] = a + b;
                values[start + offset + step] = a - b;
            }
        }
        step = block;
    }
    float scale = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i++) {
        values[i] *= scale;
    }
}

static int tq_build_fhwt_signs(size_t dim, uint64_t seed, float **out_signs) {
    float *signs = (float *)gv_alloc(dim * sizeof(float));
    if (!signs) {
        return -1;
    }
    uint64_t rng = seed ^ 0xA11CE55ED5A5EED5ULL;
    for (size_t i = 0; i < dim; i++) {
        signs[i] = (tq_rng(&rng) & 1) ? 1.0f : -1.0f;
    }
    *out_signs = signs;
    return 0;
}

static int tq_build_rotation_qr(size_t dim, uint64_t seed, float **out_matrix) {
    float *matrix = (float *)gv_calloc(dim * dim, sizeof(float));
    float *col = (float *)gv_alloc(dim * sizeof(float));
    float *tmp = (float *)gv_alloc(dim * sizeof(float));
    if (!matrix || !col || !tmp) {
        gv_free(matrix);
        gv_free(col);
        gv_free(tmp);
        return -1;
    }

    uint64_t rng = seed;
    for (size_t j = 0; j < dim; j++) {
        for (size_t i = 0; i < dim; i++) {
            col[i] = tq_gaussian(&rng);
        }
        for (size_t k = 0; k < j; k++) {
            float dot = 0.0f;
            for (size_t i = 0; i < dim; i++) {
                dot += matrix[i * dim + k] * col[i];
            }
            for (size_t i = 0; i < dim; i++) {
                col[i] -= dot * matrix[i * dim + k];
            }
        }
        float norm = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            norm += col[i] * col[i];
        }
        if (norm <= 0.0f) {
            gv_free(matrix);
            gv_free(col);
            gv_free(tmp);
            return -1;
        }
        norm = 1.0f / sqrtf(norm);
        for (size_t i = 0; i < dim; i++) {
            matrix[i * dim + j] = col[i] * norm;
        }
    }

    gv_free(col);
    gv_free(tmp);
    *out_matrix = matrix;
    return 0;
}

static void tq_rotate_apply(const GV_TurboQuantizer *q, const float *input, float *output) {
    size_t d = q->dim;
    if (q->use_fhwt) {
        for (size_t i = 0; i < d; i++) {
            output[i] = input[i] * q->fhwt_signs[i];
        }
        tq_fwht(output, d);
        return;
    }
    gv_distance_rows(input, q->rotation, d, d, GV_DISTANCE_DOT_PRODUCT, output);
    for (size_t i = 0; i < d; i++) {
        output[i] = -output[i];
    }
}

static void tq_rotate_inverse(const GV_TurboQuantizer *q, const float *input, float *output) {
    size_t d = q->dim;
    if (q->use_fhwt) {
        memcpy(output, input, d * sizeof(float));
        tq_fwht(output, d);
        for (size_t i = 0; i < d; i++) {
            output[i] *= q->fhwt_signs[i];
        }
        return;
    }
    memset(output, 0, d * sizeof(float));
    for (size_t i = 0; i < d; i++) {
        const float *row = q->rotation + i * d;
        float x = input[i];
        for (size_t j = 0; j < d; j++) {
            output[j] += row[j] * x;
        }
    }
}

static int tq_build_qjl_matrix(size_t dim, size_t projections, uint64_t seed, float **out_matrix) {
    if (projections == 0) {
        *out_matrix = NULL;
        return 0;
    }
    float *matrix = (float *)gv_alloc(projections * dim * sizeof(float));
    if (!matrix) {
        return -1;
    }
    uint64_t rng = seed ^ 0xDEADBEEF12345678ULL;
    for (size_t i = 0; i < projections * dim; i++) {
        matrix[i] = tq_gaussian(&rng);
    }
    *out_matrix = matrix;
    return 0;
}

static void tq_encode_pair(float a, float b, uint8_t bits, float *radius_out, uint16_t *index_out) {
    float r = sqrtf(a * a + b * b);
    float theta = atan2f(b, a);
    uint32_t levels = 1u << bits;
    float normalized = (theta + (float)M_PI) / (2.0f * (float)M_PI);
    uint32_t idx = (uint32_t)floorf(normalized * (float)levels);
    if (idx >= levels) {
        idx = levels - 1;
    }
    *radius_out = r;
    *index_out = (uint16_t)idx;
}

static float tq_dequantize_angle(uint16_t index, uint8_t bits) {
    uint32_t levels = 1u << bits;
    float idx = (float)index;
    return (idx / (float)levels) * (2.0f * (float)M_PI) - (float)M_PI;
}

/** @brief Tabulate the cosine and sine of every angle of @p bits; NULL on OOM. */
static float *tq_build_angles(uint8_t bits) {
    size_t levels = (size_t)1 << bits;
    float *angles = (float *)gv_alloc(2 * levels * sizeof(float));
    for (size_t i = 0; angles && i < levels; i++) {
        float theta = tq_dequantize_angle((uint16_t)i, bits);
        angles[2 * i] = cosf(theta);
        angles[2 * i + 1] = sinf(theta);
    }
    return angles;
}

/** @brief Inner product of the pairs of @p code and the rotated query. */
static float tq_polar_inner_product(const float *angles, const GV_TurboQuantCode *code, const float *rotated_query) {
    const uint16_t *index = tq_code_angles(code);
    size_t pairs = code->dim / 2, whole = pairs & ~(size_t)3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#define TQ_PAIR(i) (code->radii[i] * (rotated_query[2 * (i)] * angles[2 * (size_t)index[i]] + \
                                      rotated_query[2 * (i) + 1] * angles[2 * (size_t)index[i] + 1]))
    for (size_t i = 0; i < whole; i += 4) {
        s0 += TQ_PAIR(i);
        s1 += TQ_PAIR(i + 1);
        s2 += TQ_PAIR(i + 2);
        s3 += TQ_PAIR(i + 3);
    }
    for (size_t i = whole; i < pairs; i++) {
        s0 += TQ_PAIR(i);
    }
#undef TQ_PAIR
    return (s0 + s1) + (s2 + s3);
}

static float tq_qjl_inner_product(const GV_TurboQuantCode *code, const float *qjl_projected) {
    if (code->projections == 0 || qjl_projected == NULL) {
        return 0.0f;
    }
    const int8_t *signs = tq_code_signs(code);
    float part[8] = {0.0f}, sum = 0.0f;
    size_t whole = code->projections & ~(size_t)7;
    for (size_t i = 0; i < whole; i += 8) {
        for (size_t j = 0; j < 8; j++) {
            part[j] += (float)signs[i + j] * qjl_projected[i + j];
        }
    }
    for (size_t i = whole; i < code->projections; i++) {
        part[i - whole] += (float)signs[i] * qjl_projected[i];
    }
    for (size_t j = 0; j < 8; j++) {
        sum += part[j];
    }
    float scale = sqrtf((float)M_PI / 2.0f) * code->residual_norm / (float)code->projections;
    return scale * sum;
}

GV_TurboQuantizer *turboquant_create(size_t dimension, const GV_TurboQuantConfig *config) {
    if (dimension == 0 || dimension % 2 != 0) {
        return NULL;
    }

    GV_TurboQuantConfig cfg = {
        .bits = 8,
        .projections = dimension / 4,
        .seed = 42,
        .use_qjl = 1,
        .rotation = GV_TURBOQUANT_ROTATION_AUTO
    };
    if (config) {
        cfg = *config;
    }
    if (cfg.bits < 1 || cfg.bits > 16) {
        return NULL;
    }
    if (cfg.use_qjl) {
        if (cfg.bits < 2) {
            return NULL;
        }
        if (cfg.projections == 0) {
            return NULL;
        }
    } else if (cfg.projections > 0) {
        cfg.projections = 0;
    }

    GV_TurboQuantizer *q = (GV_TurboQuantizer *)gv_calloc(1, sizeof(GV_TurboQuantizer));
    if (!q) {
        return NULL;
    }

    q->dim = dimension;
    q->bits = cfg.bits;
    q->polar_bits = cfg.use_qjl ? (uint8_t)(cfg.bits - 1) : cfg.bits;
    q->projections = cfg.use_qjl ? cfg.projections : 0;
    q->seed = cfg.seed;
    q->use_qjl = cfg.use_qjl ? 1 : 0;

    int want_fhwt = 0;
    if (cfg.rotation == GV_TURBOQUANT_ROTATION_FHWT ||
        (cfg.rotation == GV_TURBOQUANT_ROTATION_AUTO && tq_is_power_of_two(dimension))) {
        want_fhwt = 1;
    }
    q->use_fhwt = want_fhwt;

    if (q->use_fhwt) {
        if (!tq_is_power_of_two(dimension)) {
            turboquant_destroy(q);
            return NULL;
        }
        if (tq_build_fhwt_signs(dimension, cfg.seed, &q->fhwt_signs) != 0) {
            turboquant_destroy(q);
            return NULL;
        }
    } else {
        if (tq_build_rotation_qr(dimension, cfg.seed, &q->rotation) != 0) {
            turboquant_destroy(q);
            return NULL;
        }
    }

    q->angles = tq_build_angles(q->polar_bits);
    if (!q->angles) {
        turboquant_destroy(q);
        return NULL;
    }

    if (q->use_qjl) {
        uint64_t qjl_seed = cfg.seed ^ 0xCAFEBABE00000001ULL;
        if (tq_build_qjl_matrix(dimension, q->projections, qjl_seed, &q->qjl_matrix) != 0) {
            turboquant_destroy(q);
            return NULL;
        }
    }

    return q;
}

void turboquant_destroy(GV_TurboQuantizer *quantizer) {
    if (!quantizer) {
        return;
    }
    gv_free(quantizer->rotation);
    gv_free(quantizer->fhwt_signs);
    gv_free(quantizer->qjl_matrix);
    gv_free(quantizer->angles);
    gv_free(quantizer);
}

size_t turboquant_dimension(const GV_TurboQuantizer *quantizer) {
    return quantizer ? quantizer->dim : 0;
}

/** @brief Dot products of the QJL projection rows and @p v. */
static void tq_qjl_project(const GV_TurboQuantizer *quantizer, const float *v, float *out) {
    gv_distance_rows(v, quantizer->qjl_matrix, quantizer->projections, quantizer->dim, GV_DISTANCE_DOT_PRODUCT, out);
    for (size_t p = 0; p < quantizer->projections; p++) {
        out[p] = -out[p];
    }
}

size_t turboquant_code_size(const GV_TurboQuantizer *quantizer) {
    if (!quantizer) {
        return 0;
    }
    size_t bytes = sizeof(GV_TurboQuantCode) + quantizer->dim / 2 * (sizeof(float) + sizeof(uint16_t)) +
                   quantizer->projections;
    return (bytes + sizeof(size_t) - 1) & ~(sizeof(size_t) - 1);
}

/** @brief Set the QJL signs and residual norm of @p code; @p work holds two vectors and the projections. */
static void tq_encode_residual(const GV_TurboQuantizer *quantizer, const float *vector, GV_TurboQuantCode *code,
                               float *work) {
    size_t dim = quantizer->dim;
    float *residual = work + dim, *projected = residual + dim;
    const uint16_t *index = tq_code_angles(code);
    int8_t *signs = tq_code_signs(code);
    for (size_t i = 0; i < dim / 2; i++) {
        const float *cs = quantizer->angles + 2 * (size_t)index[i];
        work[2 * i] = code->radii[i] * cs[0];
        work[2 * i + 1] = code->radii[i] * cs[1];
    }
    tq_rotate_inverse(quantizer, work, residual);
    float norm_sq = 0.0f;
    for (size_t i = 0; i < dim; i++) {
        residual[i] = vector[i] - residual[i];
        norm_sq += residual[i] * residual[i];
    }
    code->residual_norm = sqrtf(norm_sq);
    tq_qjl_project(quantizer, residual, projected);
    for (size_t p = 0; p < quantizer->projections; p++) {
        signs[p] = projected[p] >= 0.0f ? 1 : -1;
    }
}

GV_TurboQuantCode *turboquant_encode(const GV_TurboQuantizer *quantizer, const float *vector) {
    if (!quantizer || !vector) {
        return NULL;
    }

    size_t dim = quantizer->dim;
    float *work = (float *)gv_alloc((2 * dim + quantizer->projections) * sizeof(float));
    GV_TurboQuantCode *code = (GV_TurboQuantCode *)gv_calloc(1, turboquant_code_size(quantizer));
    if (!work || !code) {
        gv_free(work);
        gv_free(code);
        return NULL;
    }
    code->dim = dim;
    code->projections = quantizer->projections;
    tq_rotate_apply(quantizer, vector, work);
    uint16_t *index = tq_code_angles(code);
    for (size_t i = 0; i < dim / 2; i++) {
        tq_encode_pair(work[2 * i], work[2 * i + 1], quantizer->polar_bits, &code->radii[i], &index[i]);
        code->norm_sq += code->radii[i] * code->radii[i];
    }
    if (quantizer->projections > 0) {
        tq_encode_residual(quantizer, vector, code, work);
    }
    gv_free(work);
    return code;
}

void turboquant_code_destroy(GV_TurboQuantCode *code) {
    gv_free(code);
}

int turboquant_prepare_query(const GV_TurboQuantizer *quantizer, const float *query,
                             GV_TurboQuantQuery *out) {
    if (!quantizer || !query || !out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->projections = quantizer->projections;
    out->rotated_query = (float *)gv_alloc(quantizer->dim * sizeof(float));
    if (!out->rotated_query) {
        return -1;
    }
    tq_rotate_apply(quantizer, query, out->rotated_query);
    for (size_t i = 0; i < quantizer->dim; i++) {
        out->norm_sq += out->rotated_query[i] * out->rotated_query[i];
    }

    if (quantizer->use_qjl && quantizer->projections > 0) {
        out->qjl_projected = (float *)gv_alloc(quantizer->projections * sizeof(float));
        if (!out->qjl_projected) {
            turboquant_query_destroy(out);
            return -1;
        }
        tq_qjl_project(quantizer, query, out->qjl_projected);
    }
    return 0;
}

void turboquant_query_destroy(GV_TurboQuantQuery *query) {
    if (!query) {
        return;
    }
    gv_free(query->rotated_query);
    gv_free(query->qjl_projected);
    query->rotated_query = NULL;
    query->qjl_projected = NULL;
    query->projections = 0;
}

float turboquant_inner_product(const GV_TurboQuantizer *quantizer, const GV_TurboQuantCode *code,
                               const GV_TurboQuantQuery *query) {
    if (!quantizer || !code || !query || !query->rotated_query) {
        return -1.0f;
    }
    float ip = tq_polar_inner_product(quantizer->angles, code, query->rotated_query);
    ip += tq_qjl_inner_product(code, query->qjl_projected);
    return ip;
}

float turboquant_l2_squared(const GV_TurboQuantizer *quantizer, const GV_TurboQuantCode *code,
                            const GV_TurboQuantQuery *query) {
    if (!quantizer || !code || !query || !query->rotated_query) {
        return -1.0f;
    }
    float ip = turboquant_inner_product(quantizer, code, query);
    float dist = query->norm_sq + code->norm_sq - 2.0f * ip;
    return dist < 0.0f ? 0.0f : dist;
}

float turboquant_distance_prepared(const GV_TurboQuantizer *quantizer,
                                   const GV_TurboQuantCode *code,
                                   const GV_TurboQuantQuery *query,
                                   GV_DistanceType distance_type) {
    if (!quantizer || !code || !query) {
        return -1.0f;
    }
    switch (distance_type) {
    case GV_DISTANCE_EUCLIDEAN:
        return turboquant_l2_squared(quantizer, code, query);
    case GV_DISTANCE_COSINE: {
        float ip = turboquant_inner_product(quantizer, code, query);
        float denom = sqrtf(query->norm_sq * code->norm_sq);
        if (denom <= 0.0f) {
            return 1.0f;
        }
        float cos_sim = ip / denom;
        if (cos_sim > 1.0f) {
            cos_sim = 1.0f;
        }
        if (cos_sim < -1.0f) {
            cos_sim = -1.0f;
        }
        return 1.0f - cos_sim;
    }
    case GV_DISTANCE_DOT_PRODUCT:
        return -turboquant_inner_product(quantizer, code, query);
    case GV_DISTANCE_MANHATTAN:
    case GV_DISTANCE_HAMMING:
    default:
        return -1.0f;
    }
}

float turboquant_distance(const GV_TurboQuantizer *quantizer, const GV_TurboQuantCode *code,
                          const float *query, GV_DistanceType distance_type) {
    GV_TurboQuantQuery prepared;
    if (turboquant_prepare_query(quantizer, query, &prepared) != 0) {
        return -1.0f;
    }
    float dist = turboquant_distance_prepared(quantizer, code, &prepared, distance_type);
    turboquant_query_destroy(&prepared);
    return dist;
}
