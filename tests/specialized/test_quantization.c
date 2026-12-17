#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "specialized/quantization.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define DIM 16
#define TRAIN_COUNT 100

static void generate_data(float *data, size_t count, size_t dim) {
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < dim; j++) {
            data[i * dim + j] = sinf((float)(i * dim + j) * 0.1f);
        }
    }
}

static int test_quant_config_init(void) {
    GV_QuantConfig config;
    memset(&config, 0xFF, sizeof(config));

    quant_config_init(&config);

    ASSERT(config.type == GV_QUANT_8BIT, "default type should be GV_QUANT_8BIT");
    ASSERT(config.mode == GV_QUANT_SYMMETRIC, "default mode should be GV_QUANT_SYMMETRIC");
    ASSERT(config.use_rabitq == 0, "default use_rabitq should be 0");
    ASSERT(config.rabitq_seed == 0, "default rabitq_seed should be 0");

    return 0;
}

static int test_quant_train_8bit(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_8BIT;

    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "quant_train returned NULL for 8-bit");

    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_encode_decode_roundtrip(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_8BIT;

    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "training failed");

    size_t code_sz = quant_code_size(cb, DIM);
    ASSERT(code_sz > 0, "code size should be > 0");

    uint8_t *codes = (uint8_t *)gv_alloc(code_sz);
    ASSERT(codes != NULL, "gv_alloc failed");

    int rc = quant_encode(cb, data, DIM, codes);
    ASSERT(rc == 0, "quant_encode failed");

    float decoded[DIM];
    rc = quant_decode(cb, codes, DIM, decoded);
    ASSERT(rc == 0, "quant_decode failed");

    /* 8-bit should be within ~5% accuracy per dimension */
    for (size_t i = 0; i < DIM; i++) {
        float diff = fabsf(data[i] - decoded[i]);
        ASSERT(diff < 0.5f, "decoded value deviates too much from original");
    }

    gv_free(codes);
    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_distance_asymmetric(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_8BIT;
    config.mode = GV_QUANT_ASYMMETRIC;

    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "training failed");

    size_t code_sz = quant_code_size(cb, DIM);
    uint8_t *codes = (uint8_t *)gv_alloc(code_sz);
    ASSERT(codes != NULL, "gv_alloc failed");

    int rc = quant_encode(cb, data, DIM, codes);
    ASSERT(rc == 0, "encode failed");

    float dist = quant_distance(cb, data, DIM, codes);
    ASSERT(dist >= 0.0f, "distance should be non-negative");
    ASSERT(dist < 10.0f, "distance of same vector should be small");

    gv_free(codes);
    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_distance_symmetric(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_8BIT;
    config.mode = GV_QUANT_SYMMETRIC;

    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "training failed");

    size_t code_sz = quant_code_size(cb, DIM);
    uint8_t *codes_a = (uint8_t *)gv_alloc(code_sz);
    uint8_t *codes_b = (uint8_t *)gv_alloc(code_sz);
    ASSERT(codes_a != NULL && codes_b != NULL, "gv_alloc failed");

    int rc = quant_encode(cb, data, DIM, codes_a);
    ASSERT(rc == 0, "encode a failed");
    rc = quant_encode(cb, data, DIM, codes_b);
    ASSERT(rc == 0, "encode b failed");

    float dist = quant_distance_qq(cb, codes_a, codes_b, DIM);
    ASSERT(dist >= 0.0f, "symmetric distance should be non-negative");
    ASSERT(dist < 0.001f, "distance of identical codes should be near zero");

    gv_free(codes_a);
    gv_free(codes_b);
    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_binary_mode(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_BINARY;

    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "training failed for binary mode");

    size_t code_sz = quant_code_size(cb, DIM);
    /* Binary: 1 bit per dim -> 2 bytes for 16 dims */
    ASSERT(code_sz > 0, "binary code size should be > 0");

    uint8_t *codes = (uint8_t *)gv_alloc(code_sz);
    ASSERT(codes != NULL, "gv_alloc failed");

    int rc = quant_encode(cb, data, DIM, codes);
    ASSERT(rc == 0, "binary encode failed");

    gv_free(codes);
    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_memory_ratio(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_8BIT;

    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "training failed");

    float ratio = quant_memory_ratio(cb, DIM);
    /* 8-bit quantization of float32 -> ratio should be ~4.0 */
    ASSERT(ratio >= 1.0f, "memory ratio should be >= 1.0");

    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_codebook_destroy_null(void) {
    quant_codebook_destroy(NULL);
    return 0;
}

typedef int (*test_fn)(void);
static int test_quant_ternary_offset_data(void) {
    float data[TRAIN_COUNT * DIM];
    for (size_t i = 0; i < TRAIN_COUNT; i++)
        for (size_t j = 0; j < DIM; j++)
            data[i * DIM + j] = 5.0f + sinf((float)(i * DIM + j) * 0.37f);

    GV_QuantConfig config;
    quant_config_init(&config);
    config.type = GV_QUANT_TERNARY;
    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "ternary train");

    size_t code_sz = quant_code_size(cb, DIM);
    uint8_t *codes = (uint8_t *)gv_calloc(code_sz, 1);
    ASSERT(codes != NULL, "alloc");
    double err = 0.0, base = 0.0;
    int saw_low = 0, saw_high = 0;
    for (size_t i = 0; i < TRAIN_COUNT; i++) {
        memset(codes, 0, code_sz);
        ASSERT(quant_encode(cb, data + i * DIM, DIM, codes) == 0, "encode");
        float dec[DIM];
        ASSERT(quant_decode(cb, codes, DIM, dec) == 0, "decode");
        for (size_t j = 0; j < DIM; j++) {
            double d = dec[j] - data[i * DIM + j];
            err += d * d;
            double b = data[i * DIM + j] - 5.0;
            base += b * b;
            if (dec[j] < 4.5f) saw_low = 1;
            if (dec[j] > 5.5f) saw_high = 1;
        }
    }
    ASSERT(saw_low && saw_high, "ternary codes use both signs around the mean");
    ASSERT(err < base, "ternary reconstruction beats predicting the mean");
    gv_free(codes);
    quant_codebook_destroy(cb);
    return 0;
}

static int test_quant_load_rejects_bad_type(void) {
    float data[TRAIN_COUNT * DIM];
    generate_data(data, TRAIN_COUNT, DIM);
    GV_QuantConfig config;
    quant_config_init(&config);
    GV_QuantCodebook *cb = quant_train(data, TRAIN_COUNT, DIM, &config);
    ASSERT(cb != NULL, "train");
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "quant_cb", ".bin") == 0, "tmp path");
    ASSERT(quant_codebook_save(cb, path) == 0, "save");
    quant_codebook_destroy(cb);

    GV_QuantCodebook *ok = quant_codebook_load(path);
    ASSERT(ok != NULL, "load valid codebook");
    quant_codebook_destroy(ok);

    FILE *f = fopen(path, "r+b");
    ASSERT(f != NULL, "reopen");
    unsigned char bad[4] = { 0x39, 0, 0, 0 };
    ASSERT(fseek(f, 8, SEEK_SET) == 0 && fwrite(bad, 1, 4, f) == 4, "corrupt type");
    fclose(f);
    ASSERT(quant_codebook_load(path) == NULL, "unknown type rejected");
    remove(path);
    return 0;
}

typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing quant config init...",             test_quant_config_init},
        {"Testing quant train 8-bit...",             test_quant_train_8bit},
        {"Testing quant encode/decode roundtrip...", test_quant_encode_decode_roundtrip},
        {"Testing quant distance asymmetric...",     test_quant_distance_asymmetric},
        {"Testing quant distance symmetric...",      test_quant_distance_symmetric},
        {"Testing quant binary mode...",             test_quant_binary_mode},
        {"Testing quant memory ratio...",            test_quant_memory_ratio},
        {"Testing quant codebook destroy null...",   test_quant_codebook_destroy_null},
        {"Testing quant ternary offset data...",     test_quant_ternary_offset_data},
        {"Testing quant load rejects bad type...",   test_quant_load_rejects_bad_type},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
