#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#include "core/config.h"
#include "core/simd_target.h"
#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif
#include "index/codebook.h"
#include "core/utils.h"

#define GV_CODEBOOK_MAGIC_0 'G'
#define GV_CODEBOOK_MAGIC_1 'V'
#define GV_CODEBOOK_MAGIC_2 'C'
#define GV_CODEBOOK_MAGIC_3 'B'
#define GV_CODEBOOK_VERSION  1

typedef float (*subvec_dist_fn)(const float *a, const float *b, size_t len);

/** Scalar squared L2 between two sub-vectors. */
static float subvec_dist_sq_scalar(const float *a, const float *b, size_t len) {
    float sum = 0.0f;
    for (size_t i = 0; i < len; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

#if GV_HAVE_TARGET_AVX2
/** AVX2/FMA squared L2 between two sub-vectors. */
GV_TARGET_AVX2 static float subvec_dist_sq_avx2(const float *a, const float *b, size_t len) {
    size_t i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= len; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    __m128 lo = _mm256_extractf128_ps(acc, 0), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < len; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#endif

/** Pick the sub-vector distance kernel for this CPU and sub-vector length. */
static subvec_dist_fn subvec_dist_resolve(size_t len) {
#if GV_HAVE_TARGET_AVX2
    if (len >= 8 && gv_cpu_has_avx2_fma()) return subvec_dist_sq_avx2;
#endif
    (void)len;
    return subvec_dist_sq_scalar;
}

/* Simple xorshift32 PRNG (deterministic, no global state) */
static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/**
 * Train one sub-quantizer codebook in-place.
 *
 * @param codebook   Output: ksub * dsub floats (overwritten).
 * @param subvecs    Row-major sub-vectors extracted from training data
 *                   (count * dsub floats).
 * @param count      Number of training sub-vectors.
 * @param dsub       Sub-vector dimensionality.
 * @param ksub       Number of centroids.
 * @param iters      K-means iterations.
 * @param rng_state  Pointer to PRNG state (modified in place).
 */
static void kmeans_subspace(float *codebook, const float *subvecs,
                            size_t count, size_t dsub, size_t ksub,
                            size_t iters, uint32_t *rng_state) {
    if (count == 0 || ksub == 0 || dsub == 0) return;

    size_t init_k = ksub < count ? ksub : count;

    /* Fisher-Yates partial shuffle to pick init_k unique indices. */
    size_t *perm = (size_t *)gv_alloc(count * sizeof(size_t));
    if (!perm) return;
    for (size_t i = 0; i < count; i++) perm[i] = i;

    for (size_t i = 0; i < init_k; i++) {
        size_t j = i + (xorshift32(rng_state) % (uint32_t)(count - i));
        size_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
        memcpy(&codebook[i * dsub], &subvecs[perm[i] * dsub],
               dsub * sizeof(float));
    }
    gv_free(perm);

    /* If fewer vectors than centroids, zero-fill the rest. */
    for (size_t k = init_k; k < ksub; k++) {
        memset(&codebook[k * dsub], 0, dsub * sizeof(float));
    }

    uint32_t *assignments = (uint32_t *)gv_alloc(count * sizeof(uint32_t));
    float    *accum       = (float *)gv_alloc(ksub * dsub * sizeof(float));
    uint32_t *counts      = (uint32_t *)gv_alloc(ksub * sizeof(uint32_t));
    if (!assignments || !accum || !counts) {
        gv_free(assignments);
        gv_free(accum);
        gv_free(counts);
        return;
    }

    subvec_dist_fn subvec_dist_sq = subvec_dist_resolve(dsub);
    for (size_t it = 0; it < iters; it++) {

        for (size_t i = 0; i < count; i++) {
            float best_d = FLT_MAX;
            uint32_t best_k = 0;
            const float *vec = &subvecs[i * dsub];
            for (size_t k = 0; k < ksub; k++) {
                float d = subvec_dist_sq(vec, &codebook[k * dsub], dsub);
                if (d < best_d) {
                    best_d = d;
                    best_k = (uint32_t)k;
                }
            }
            assignments[i] = best_k;
        }

        memset(accum,  0, ksub * dsub * sizeof(float));
        memset(counts, 0, ksub * sizeof(uint32_t));

        for (size_t i = 0; i < count; i++) {
            uint32_t k = assignments[i];
            counts[k]++;
            const float *vec = &subvecs[i * dsub];
            float *dst = &accum[k * dsub];
            for (size_t d = 0; d < dsub; d++) {
                dst[d] += vec[d];
            }
        }

        for (size_t k = 0; k < ksub; k++) {
            if (counts[k] > 0) {
                float inv = 1.0f / (float)counts[k];
                for (size_t d = 0; d < dsub; d++) {
                    codebook[k * dsub + d] = accum[k * dsub + d] * inv;
                }
            } else {
                /* Empty cluster: reinitialise from a random training vector. */
                size_t rand_idx = xorshift32(rng_state) % (uint32_t)count;
                memcpy(&codebook[k * dsub], &subvecs[rand_idx * dsub],
                       dsub * sizeof(float));
            }
        }
    }

    gv_free(assignments);
    gv_free(accum);
    gv_free(counts);
}

GV_Codebook *codebook_create(size_t dimension, size_t m, uint8_t nbits) {
    if (dimension == 0 || m == 0 || nbits == 0 || nbits > 8) return NULL;
    if (dimension % m != 0) return NULL;

    GV_Codebook *cb = (GV_Codebook *)gv_calloc(1, sizeof(GV_Codebook));
    if (!cb) return NULL;

    cb->dimension = dimension;
    cb->m         = m;
    cb->nbits     = nbits;
    cb->ksub      = (size_t)1 << nbits;
    cb->dsub      = dimension / m;
    cb->trained   = 0;

    size_t total_floats = cb->m * cb->ksub * cb->dsub;
    cb->centroids = (float *)gv_calloc(total_floats, sizeof(float));
    if (!cb->centroids) {
        gv_free(cb);
        return NULL;
    }

    return cb;
}

void codebook_destroy(GV_Codebook *cb) {
    if (!cb) return;
    gv_free(cb->centroids);
    gv_free(cb);
}

int codebook_train(GV_Codebook *cb, const float *data, size_t count,
                      size_t train_iters) {
    if (!cb || !data || count == 0 || train_iters == 0) return -1;

    float *subvecs = (float *)gv_alloc(count * cb->dsub * sizeof(float));
    if (!subvecs) return -1;

    /* Seed the PRNG with something that varies across runs. */
    uint32_t rng_state = (uint32_t)(count * 2654435761u + cb->m * 40503u + 1);

    for (size_t mi = 0; mi < cb->m; mi++) {
        for (size_t i = 0; i < count; i++) {
            memcpy(&subvecs[i * cb->dsub],
                   &data[i * cb->dimension + mi * cb->dsub],
                   cb->dsub * sizeof(float));
        }

        float *sub_codebook = &cb->centroids[mi * cb->ksub * cb->dsub];
        kmeans_subspace(sub_codebook, subvecs, count, cb->dsub, cb->ksub,
                        train_iters, &rng_state);
    }

    gv_free(subvecs);
    cb->trained = 1;
    return 0;
}

int codebook_encode(const GV_Codebook *cb, const float *vector,
                       uint8_t *codes) {
    if (!cb || !vector || !codes) return -1;
    if (!cb->trained) return -1;

    subvec_dist_fn subvec_dist_sq = subvec_dist_resolve(cb->dsub);
    for (size_t mi = 0; mi < cb->m; mi++) {
        const float *subvec = &vector[mi * cb->dsub];
        const float *sub_codebook = &cb->centroids[mi * cb->ksub * cb->dsub];

        float   best_d = FLT_MAX;
        uint8_t best_c = 0;

        for (size_t k = 0; k < cb->ksub; k++) {
            float d = subvec_dist_sq(subvec, &sub_codebook[k * cb->dsub],
                                     cb->dsub);
            if (d < best_d) {
                best_d = d;
                best_c = (uint8_t)k;
            }
        }
        codes[mi] = best_c;
    }
    return 0;
}

int codebook_decode(const GV_Codebook *cb, const uint8_t *codes,
                       float *output) {
    if (!cb || !codes || !output) return -1;
    if (!cb->trained) return -1;

    for (size_t mi = 0; mi < cb->m; mi++) {
        /* Guard against an out-of-range code (nbits<8 with corrupt/external
         * input) that would index past the sub-codebook. */
        size_t code = codes[mi] < cb->ksub ? codes[mi] : 0;
        const float *centroid =
            &cb->centroids[mi * cb->ksub * cb->dsub + code * cb->dsub];
        memcpy(&output[mi * cb->dsub], centroid, cb->dsub * sizeof(float));
    }
    return 0;
}

float codebook_distance_adc(const GV_Codebook *cb, const float *query,
                               const uint8_t *codes) {
    if (!cb || !query || !codes) return -1.0f;
    if (!cb->trained) return -1.0f;

    /*
     * Build a distance look-up table: for every subspace mi and every
     * centroid k, store the squared distance from the query sub-vector
     * to that centroid.  Then accumulate the entry corresponding to
     * each code.
     */
    float *table = (float *)gv_alloc(cb->m * cb->ksub * sizeof(float));
    if (!table) return -1.0f;

    subvec_dist_fn subvec_dist_sq = subvec_dist_resolve(cb->dsub);
    for (size_t mi = 0; mi < cb->m; mi++) {
        const float *q_sub = &query[mi * cb->dsub];
        const float *sub_codebook = &cb->centroids[mi * cb->ksub * cb->dsub];
        for (size_t k = 0; k < cb->ksub; k++) {
            table[mi * cb->ksub + k] =
                subvec_dist_sq(q_sub, &sub_codebook[k * cb->dsub], cb->dsub);
        }
    }

    float dist_sq = 0.0f;
    for (size_t mi = 0; mi < cb->m; mi++) {
        size_t code = codes[mi] < cb->ksub ? codes[mi] : 0;
        dist_sq += table[mi * cb->ksub + code];
    }

    gv_free(table);
    return sqrtf(dist_sq);
}

int codebook_save_fp(const GV_Codebook *cb, FILE *out) {
    if (!cb || !out) return -1;

    if (write_u8(out, GV_CODEBOOK_MAGIC_0) != 0) return -1;
    if (write_u8(out, GV_CODEBOOK_MAGIC_1) != 0) return -1;
    if (write_u8(out, GV_CODEBOOK_MAGIC_2) != 0) return -1;
    if (write_u8(out, GV_CODEBOOK_MAGIC_3) != 0) return -1;

    if (write_u32(out, GV_CODEBOOK_VERSION) != 0) return -1;

    if (write_u32(out, (uint32_t)cb->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)cb->m)         != 0) return -1;
    if (write_u8(out, cb->nbits)                 != 0) return -1;
    if (write_u32(out, (uint32_t)cb->trained)    != 0) return -1;

    size_t n_floats = cb->m * cb->ksub * cb->dsub;
    if (fwrite(cb->centroids, sizeof(float), n_floats, out) != n_floats)
        return -1;

    return 0;
}

GV_Codebook *codebook_load_fp(FILE *in) {
    if (!in) return NULL;

    uint8_t mag[4];
    if (read_u8(in, &mag[0]) != 0) return NULL;
    if (read_u8(in, &mag[1]) != 0) return NULL;
    if (read_u8(in, &mag[2]) != 0) return NULL;
    if (read_u8(in, &mag[3]) != 0) return NULL;

    if (mag[0] != GV_CODEBOOK_MAGIC_0 || mag[1] != GV_CODEBOOK_MAGIC_1 ||
        mag[2] != GV_CODEBOOK_MAGIC_2 || mag[3] != GV_CODEBOOK_MAGIC_3)
        return NULL;

    uint32_t version = 0;
    if (read_u32(in, &version) != 0) return NULL;
    if (version != GV_CODEBOOK_VERSION) return NULL;

    uint32_t dimension = 0, m = 0, trained = 0;
    uint8_t  nbits = 0;

    if (read_u32(in, &dimension) != 0) return NULL;
    if (read_u32(in, &m)         != 0) return NULL;
    if (read_u8(in, &nbits)      != 0) return NULL;
    if (read_u32(in, &trained)   != 0) return NULL;
    if (trained > 1) return NULL;

    GV_Codebook *cb = codebook_create((size_t)dimension, (size_t)m, nbits);
    if (!cb) return NULL;

    size_t n_floats = cb->m * cb->ksub * cb->dsub;
    if (fread(cb->centroids, sizeof(float), n_floats, in) != n_floats) {
        codebook_destroy(cb);
        return NULL;
    }

    cb->trained = (int)trained;
    return cb;
}

int codebook_save(const GV_Codebook *cb, const char *filepath) {
    if (!cb || !filepath) return -1;

    FILE *f = fopen(filepath, "wb");
    if (!f) return -1;

    int rc = codebook_save_fp(cb, f);
    if (fclose(f) != 0) rc = -1;
    return rc;
}

GV_Codebook *codebook_load(const char *filepath) {
    if (!filepath) return NULL;

    FILE *f = fopen(filepath, "rb");
    if (!f) return NULL;

    GV_Codebook *cb = codebook_load_fp(f);
    fclose(f);
    return cb;
}

GV_Codebook *codebook_copy(const GV_Codebook *cb) {
    if (!cb) return NULL;

    GV_Codebook *copy = codebook_create(cb->dimension, cb->m, cb->nbits);
    if (!copy) return NULL;

    size_t n_floats = cb->m * cb->ksub * cb->dsub;
    memcpy(copy->centroids, cb->centroids, n_floats * sizeof(float));
    copy->trained = cb->trained;

    return copy;
}
