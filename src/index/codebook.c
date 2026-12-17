#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#include "core/atomic_file.h"
#include "index/codebook.h"
#include "index/ivf_base.h"
#include "search/distance.h"
#include "core/utils.h"

#define GV_CODEBOOK_MAGIC_0 'G'
#define GV_CODEBOOK_MAGIC_1 'V'
#define GV_CODEBOOK_MAGIC_2 'C'
#define GV_CODEBOOK_MAGIC_3 'B'
#define GV_CODEBOOK_VERSION  1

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

    size_t n_floats = cb->m * cb->ksub * cb->dsub;
    float *fresh = (float *)gv_alloc(n_floats * sizeof(float));
    if (!fresh) return -1;
    if (ivf_train_codebooks(data, count, cb->dimension, cb->m, cb->ksub, train_iters, fresh) != 0) {
        gv_free(fresh);
        return -1;
    }
    gv_free(cb->centroids);
    cb->centroids = fresh;
    cb->trained = 1;
    return 0;
}

int codebook_encode(const GV_Codebook *cb, const float *vector,
                       uint8_t *codes) {
    if (!cb || !vector || !codes) return -1;
    if (!cb->trained) return -1;

    for (size_t mi = 0; mi < cb->m; mi++) {
        codes[mi] = (uint8_t)ivf_nearest_codeword(&vector[mi * cb->dsub],
                                                  &cb->centroids[mi * cb->ksub * cb->dsub],
                                                  cb->ksub, cb->dsub);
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

    float *table = (float *)gv_alloc(cb->m * cb->ksub * sizeof(float));
    if (!table) return -1.0f;

    for (size_t mi = 0; mi < cb->m; mi++) {
        gv_l2sq_rows(&query[mi * cb->dsub], &cb->centroids[mi * cb->ksub * cb->dsub],
                     cb->ksub, cb->dsub, table + mi * cb->ksub);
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

    GV_AtomicFile af;
    FILE *f = gv_atomic_open(&af, filepath);
    if (!f) return -1;
    return gv_atomic_commit(&af, codebook_save_fp(cb, f) == 0);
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
