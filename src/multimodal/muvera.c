/**
 * @file muvera.c
 * @brief MUVERA encoding: converts variable-length multi-vector embeddings
 *        into fixed-size single vectors.
 *
 * Algorithm overview (MUVERA -- MUlti-Vector Encoding via Random Accumulation):
 *   1. Generate `num_projections` random sign vectors (+1/-1) of length
 *      token_dimension, seeded deterministically via xoshiro256**.
 *   2. Generate a random projection matrix to reduce token_dimension down to
 *      a reduced dimension (token_dimension / (num_buckets * some factor))
 *      so that the concatenated output stays within output_dimension.
 *   3. For each projection i, compute the dot product of the sign vector with
 *      each token.  Hash the token to bucket 0 (dot <= 0) or bucket 1 (dot > 0).
 *   4. Average the (reduced) tokens in each bucket.
 *   5. Concatenate all bucket averages across all projections.
 *   6. Optionally L2-normalize the output.
 *
 * Thread safety: the encoder is immutable after creation.  All encode
 * functions operate only on const state plus caller-owned buffers.
 */

#include "multimodal/muvera.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/atomic_file.h"
#include "search/distance.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define GV_MUVERA_MAGIC       "GV_MUVR"
#define GV_MUVERA_MAGIC_LEN   7
#define GV_MUVERA_VERSION     1
#define GV_MUVERA_NUM_BUCKETS 2   /* Binary hashing: bucket 0 and bucket 1. */

/**
 * @brief xoshiro256** state: 4 x uint64_t.
 */
typedef struct {
    uint64_t s[4];
} GV_Xoshiro256;

static inline uint64_t xoshiro_rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

/**
 * @brief Seed the xoshiro256** generator from a single 64-bit seed using
 *        SplitMix64 to fill the state array.
 */
static void xoshiro_seed(GV_Xoshiro256 *rng, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9E3779B97F4A7C15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        rng->s[i] = z;
    }
}

/**
 * @brief Generate the next uint64_t from xoshiro256**.
 */
static uint64_t xoshiro_next(GV_Xoshiro256 *rng) {
    const uint64_t result = xoshiro_rotl(rng->s[1] * 5, 7) * 9;
    const uint64_t t = rng->s[1] << 17;

    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];

    rng->s[2] ^= t;
    rng->s[3] = xoshiro_rotl(rng->s[3], 45);

    return result;
}

/**
 * @brief Generate a random sign: +1.0f or -1.0f.
 */
static float xoshiro_random_sign(GV_Xoshiro256 *rng) {
    return (xoshiro_next(rng) & 1) ? 1.0f : -1.0f;
}

/**
 * @brief Generate a uniform float in (-1, 1) for random projection matrices.
 */
static float xoshiro_uniform(GV_Xoshiro256 *rng) {
    uint64_t v = xoshiro_next(rng);
    /* [0,1) -> (-1,1): scale by 2 before subtracting 1. The previous form only
     * subtracted 1, yielding [-1,0) - an all-non-positive projection matrix that
     * destroys the zero-mean Johnson-Lindenstrauss property. */
    return ((float)(v >> 40) / (float)(1ULL << 24)) * 2.0f - 1.0f;
}

struct GV_MuveraEncoder {
    GV_MuveraConfig config;

    size_t reduced_dim;   /**< Reduced per-token dimension after random projection. */

    /**
     * Sign vectors for hashing: num_projections x token_dimension floats.
     * Each element is +1.0f or -1.0f.
     * Layout: sign_vectors[i * token_dimension + d]
     */
    float *sign_vectors;

    /**
     * Random projection matrix to reduce token_dimension -> reduced_dim.
     * Layout: proj_matrix[r * token_dimension + d]
     * where r in [0, reduced_dim), d in [0, token_dimension).
     * Scaled by 1/sqrt(reduced_dim) for approximate norm preservation.
     */
    float *proj_matrix;
};

/** @brief Project one token to reduced_dim: reduced[r] = dot(proj_matrix row r, token). */
static void muvera_project_token(const GV_MuveraEncoder *enc,
                                 const float *token,
                                 float *reduced) {
    size_t rd = enc->reduced_dim;
    gv_distance_rows(token, enc->proj_matrix, rd, enc->config.token_dimension,
                     GV_DISTANCE_DOT_PRODUCT, reduced);
    for (size_t r = 0; r < rd; r++) reduced[r] = -reduced[r];
}

static int muvera_encode_single(const GV_MuveraEncoder *enc,
                                   const float *tokens, size_t num_tokens,
                                   float *output) {
    size_t td  = enc->config.token_dimension;
    size_t np  = enc->config.num_projections;
    size_t rd  = enc->reduced_dim;
    size_t od  = enc->config.output_dimension;

    memset(output, 0, od * sizeof(float));

    if (num_tokens == 0) {
        return 0;
    }

    /* reduced_tokens: num_tokens x reduced_dim */
    float *reduced_tokens = (float *)gv_alloc(num_tokens * rd * sizeof(float));
    if (!reduced_tokens) return -1;

    for (size_t t = 0; t < num_tokens; t++) {
        muvera_project_token(enc, tokens + t * td, reduced_tokens + t * rd);
    }

    /* Output layout: for projection i, bucket b:
     *   output[(i * NUM_BUCKETS + b) * reduced_dim ... + reduced_dim - 1]
     */
    size_t *bucket_counts = (size_t *)gv_calloc(np * GV_MUVERA_NUM_BUCKETS, sizeof(size_t));
    float *neg_dots = (float *)gv_alloc(np * sizeof(float));
    if (!bucket_counts || !neg_dots) {
        gv_free(bucket_counts);
        gv_free(neg_dots);
        gv_free(reduced_tokens);
        return -1;
    }

    for (size_t t = 0; t < num_tokens; t++) {
        gv_distance_rows(tokens + t * td, enc->sign_vectors, np, td,
                         GV_DISTANCE_DOT_PRODUCT, neg_dots);
        for (size_t i = 0; i < np; i++) {
            size_t bucket = (neg_dots[i] < 0.0f) ? 1 : 0;

            size_t out_offset = (i * GV_MUVERA_NUM_BUCKETS + bucket) * rd;
            const float *rtok = reduced_tokens + t * rd;
            for (size_t d = 0; d < rd; d++) {
                output[out_offset + d] += rtok[d];
            }
            bucket_counts[i * GV_MUVERA_NUM_BUCKETS + bucket]++;
        }
    }

    for (size_t i = 0; i < np; i++) {
        for (size_t b = 0; b < GV_MUVERA_NUM_BUCKETS; b++) {
            size_t cnt = bucket_counts[i * GV_MUVERA_NUM_BUCKETS + b];
            if (cnt > 0) {
                size_t out_offset = (i * GV_MUVERA_NUM_BUCKETS + b) * rd;
                float inv = 1.0f / (float)cnt;
                for (size_t d = 0; d < rd; d++) {
                    output[out_offset + d] *= inv;
                }
            }
        }
    }

    gv_free(neg_dots);
    gv_free(bucket_counts);
    gv_free(reduced_tokens);

    if (enc->config.normalize) {
        float norm_sq = -gv_distance_raw(output, output, od, GV_DISTANCE_DOT_PRODUCT);
        if (norm_sq > 0.0f) {
            float inv_norm = 1.0f / sqrtf(norm_sq);
            for (size_t d = 0; d < od; d++) {
                output[d] *= inv_norm;
            }
        }
    }

    return 0;
}


static const GV_MuveraConfig DEFAULT_CONFIG = {
    .token_dimension  = 128,
    .num_projections  = 64,
    .output_dimension = 0,    /* 0 = auto-compute */
    .seed             = 42,
    .normalize        = 1
};

void muvera_config_init(GV_MuveraConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_MuveraEncoder *muvera_create(const GV_MuveraConfig *config) {
    GV_MuveraConfig cfg = config ? *config : DEFAULT_CONFIG;

    if (cfg.token_dimension == 0) cfg.token_dimension = 128;
    if (cfg.num_projections == 0) cfg.num_projections = 64;
    if (cfg.seed == 0)            cfg.seed = 42;

    /* output_dim = np * NUM_BUCKETS * rd; when unset, default output_dim = np * td / 4. */
    size_t np = cfg.num_projections;
    size_t td = cfg.token_dimension;

    if (cfg.output_dimension == 0) {
        cfg.output_dimension = np * td / 4;
    }

    size_t od = cfg.output_dimension;
    size_t reduced_dim = od / (np * GV_MUVERA_NUM_BUCKETS);
    if (reduced_dim == 0) reduced_dim = 1;

    cfg.output_dimension = np * GV_MUVERA_NUM_BUCKETS * reduced_dim;

    GV_MuveraEncoder *enc = (GV_MuveraEncoder *)gv_calloc(1, sizeof(GV_MuveraEncoder));
    if (!enc) return NULL;

    enc->config      = cfg;
    enc->reduced_dim = reduced_dim;

    enc->sign_vectors = (float *)gv_alloc(np * td * sizeof(float));
    if (!enc->sign_vectors) {
        gv_free(enc);
        return NULL;
    }

    enc->proj_matrix = (float *)gv_alloc(reduced_dim * td * sizeof(float));
    if (!enc->proj_matrix) {
        gv_free(enc->sign_vectors);
        gv_free(enc);
        return NULL;
    }

    GV_Xoshiro256 rng;
    xoshiro_seed(&rng, cfg.seed);

    for (size_t i = 0; i < np * td; i++) {
        enc->sign_vectors[i] = xoshiro_random_sign(&rng);
    }

    float scale = 1.0f / sqrtf((float)reduced_dim);
    for (size_t i = 0; i < reduced_dim * td; i++) {
        enc->proj_matrix[i] = xoshiro_uniform(&rng) * scale;
    }

    return enc;
}

void muvera_destroy(GV_MuveraEncoder *enc) {
    if (!enc) return;

    gv_free(enc->sign_vectors);
    gv_free(enc->proj_matrix);
    gv_free(enc);
}

int muvera_encode(const GV_MuveraEncoder *enc,
                     const float *tokens, size_t num_tokens,
                     float *output) {
    if (!enc || !output) return -1;
    if (num_tokens > 0 && !tokens) return -1;

    return muvera_encode_single(enc, tokens, num_tokens, output);
}

size_t muvera_output_dimension(const GV_MuveraEncoder *enc) {
    if (!enc) return 0;
    return enc->config.output_dimension;
}

int muvera_encode_batch(const GV_MuveraEncoder *enc,
                           const float **token_sets,
                           const size_t *token_counts,
                           size_t batch_size,
                           float *outputs) {
    if (!enc || !token_sets || !token_counts || !outputs) return -1;
    if (batch_size == 0) return 0;

    size_t od = enc->config.output_dimension;

    for (size_t i = 0; i < batch_size; i++) {
        if (token_counts[i] > 0 && !token_sets[i]) return -1;

        int rc = muvera_encode_single(enc, token_sets[i], token_counts[i],
                                         outputs + i * od);
        if (rc != 0) return -1;
    }

    return 0;
}

int muvera_save(const GV_MuveraEncoder *enc, const char *path) {
    if (!enc || !path) return -1;

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, path);
    if (!fp) return -1;

    if (fwrite(GV_MUVERA_MAGIC, 1, GV_MUVERA_MAGIC_LEN, fp) != GV_MUVERA_MAGIC_LEN) goto fail;
    if (write_u32(fp, GV_MUVERA_VERSION) != 0) goto fail;

    if (write_u64(fp, (uint64_t)enc->config.token_dimension) != 0) goto fail;
    if (write_u64(fp, (uint64_t)enc->config.num_projections) != 0) goto fail;
    if (write_u64(fp, (uint64_t)enc->config.output_dimension) != 0) goto fail;
    if (write_u64(fp, enc->config.seed) != 0) goto fail;
    if (write_u32(fp, (uint32_t)enc->config.normalize) != 0) goto fail;

    if (write_u64(fp, (uint64_t)enc->reduced_dim) != 0) goto fail;

    {
        size_t count = enc->config.num_projections * enc->config.token_dimension;
        if (fwrite(enc->sign_vectors, sizeof(float), count, fp) != count) goto fail;
    }

    {
        size_t count = enc->reduced_dim * enc->config.token_dimension;
        if (fwrite(enc->proj_matrix, sizeof(float), count, fp) != count) goto fail;
    }

    return gv_atomic_commit(&af, 1);

fail:
    gv_atomic_abort(&af);
    return -1;
}

GV_MuveraEncoder *muvera_load(const char *path) {
    if (!path) return NULL;

    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    char magic[GV_MUVERA_MAGIC_LEN];
    if (fread(magic, 1, GV_MUVERA_MAGIC_LEN, fp) != GV_MUVERA_MAGIC_LEN ||
        memcmp(magic, GV_MUVERA_MAGIC, GV_MUVERA_MAGIC_LEN) != 0) {
        fclose(fp);
        return NULL;
    }

    uint32_t version = 0;
    if (read_u32(fp, &version) != 0 || version != GV_MUVERA_VERSION) {
        fclose(fp);
        return NULL;
    }

    uint64_t td = 0, np = 0, od = 0, seed = 0;
    uint32_t norm = 0;

    if (read_u64(fp, &td) != 0)   { fclose(fp); return NULL; }
    if (read_u64(fp, &np) != 0)    { fclose(fp); return NULL; }
    if (read_u64(fp, &od) != 0)    { fclose(fp); return NULL; }
    if (read_u64(fp, &seed) != 0)  { fclose(fp); return NULL; }
    if (read_u32(fp, &norm) != 0)  { fclose(fp); return NULL; }

    uint64_t rd = 0;
    if (read_u64(fp, &rd) != 0) { fclose(fp); return NULL; }

    if (td == 0 || np == 0 || od == 0 || rd == 0) {
        fclose(fp);
        return NULL;
    }

    /* Sanity-bound the individual fields before doing any allocation sized
     * from them, and reject corrupt files whose declared output_dimension is
     * inconsistent with num_projections * NUM_BUCKETS * reduced_dim.  Without
     * this check a corrupt header could make muvera_encode write past the
     * caller-supplied output buffer (which is sized to output_dimension). */
    {
        const uint64_t GV_MUVERA_MAX_FIELD = (uint64_t)1 << 24; /* 16M cap */
        if (td > GV_MUVERA_MAX_FIELD || np > GV_MUVERA_MAX_FIELD ||
            od > GV_MUVERA_MAX_FIELD || rd > GV_MUVERA_MAX_FIELD) {
            fclose(fp);
            return NULL;
        }
        /* np * NUM_BUCKETS * rd cannot overflow given the caps above. */
        if (od != np * (uint64_t)GV_MUVERA_NUM_BUCKETS * rd) {
            fclose(fp);
            return NULL;
        }
    }

    GV_MuveraEncoder *enc = (GV_MuveraEncoder *)gv_calloc(1, sizeof(GV_MuveraEncoder));
    if (!enc) { fclose(fp); return NULL; }

    enc->config.token_dimension  = (size_t)td;
    enc->config.num_projections  = (size_t)np;
    enc->config.output_dimension = (size_t)od;
    enc->config.seed             = seed;
    enc->config.normalize        = (int)norm;
    enc->reduced_dim             = (size_t)rd;

    {
        size_t count = (size_t)(np * td);
        enc->sign_vectors = (float *)gv_alloc(count * sizeof(float));
        if (!enc->sign_vectors) {
            gv_free(enc);
            fclose(fp);
            return NULL;
        }
        if (fread(enc->sign_vectors, sizeof(float), count, fp) != count) {
            gv_free(enc->sign_vectors);
            gv_free(enc);
            fclose(fp);
            return NULL;
        }
    }

    {
        size_t count = (size_t)(rd * td);
        enc->proj_matrix = (float *)gv_alloc(count * sizeof(float));
        if (!enc->proj_matrix) {
            gv_free(enc->sign_vectors);
            gv_free(enc);
            fclose(fp);
            return NULL;
        }
        if (fread(enc->proj_matrix, sizeof(float), count, fp) != count) {
            gv_free(enc->proj_matrix);
            gv_free(enc->sign_vectors);
            gv_free(enc);
            fclose(fp);
            return NULL;
        }
    }

    fclose(fp);
    return enc;
}
