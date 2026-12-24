#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "index/rabitq_code.h"
#include "core/utils.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); return -1; } \
} while (0)

static uint32_t g_rng = 12345;
static float rnd(void) {
    return (float)(gv_xorshift32(&g_rng) >> 8) / 8388608.0f - 1.0f;
}

static float dot(const float *a, const float *b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += (double)a[i] * b[i];
    return (float)s;
}

static int test_rotation_keeps_products(size_t dim) {
    GV_RbqCodec *c = gv_rbq_codec_create(dim, 42);
    ASSERT(c, "codec");
    size_t bits = gv_rbq_bits(c);
    ASSERT(bits >= dim && bits % 64 == 0 && bits < dim + 64, "bits");
    float *v = malloc((2 * dim + 2 * bits) * sizeof(float)), *w = v + dim, *rv = w + dim, *rw = rv + bits;
    for (size_t i = 0; i < 2 * dim; i++) v[i] = rnd();
    gv_rbq_rotate(c, v, rv);
    gv_rbq_rotate(c, w, rw);
    ASSERT(fabsf(dot(v, v, dim) - dot(rv, rv, bits)) < 1e-3f * dot(v, v, dim) + 1e-6f, "norm kept");
    ASSERT(fabsf(dot(v, w, dim) - dot(rv, rw, bits)) < 1e-3f * dot(v, v, dim) + 1e-6f, "product kept");
    free(v);
    gv_rbq_codec_destroy(c);
    return 0;
}

static int test_scan(size_t dim, size_t n) {
    GV_RbqCodec *c = gv_rbq_codec_create(dim, 7);
    ASSERT(c, "codec");
    size_t bits = gv_rbq_bits(c), bytes = bits / 8, size = gv_rbq_codes_size(bits, n);
    float *rot = malloc((n + 2) * bits * sizeof(float)), *raw = malloc((n + 2) * dim * sizeof(float));
    uint8_t *codes = malloc(n * bytes), *packed = malloc(size), one[4096 / 8];
    GV_RbqFactor *f = malloc(n * sizeof(*f));
    float *est = malloc(4 * n * sizeof(float)), *low = est + n, *est2 = low + n, *low2 = est2 + n;
    for (size_t i = 0; i < n + 2; i++) {
        for (size_t d = 0; d < dim; d++) raw[i * dim + d] = rnd();
        gv_rbq_rotate(c, raw + i * dim, rot + i * bits);
    }
    const float *cent = rot + n * bits, *query = cent + bits;
    for (size_t i = 0; i < n; i++) gv_rbq_encode(c, rot + i * bits, cent, codes + i * bytes, &f[i]);
    gv_rbq_pack(bits, codes, n, packed);
    for (size_t i = 0; i < n; i++) {
        gv_rbq_unpack(bits, packed, n, i, one);
        ASSERT(memcmp(one, codes + i * bytes, bytes) == 0, "unpack");
    }
    GV_RbqQuery q;
    ASSERT(gv_rbq_query_init(&q, c) == 0, "query");
    gv_rbq_query_center(&q, c, query, cent);
    gv_rbq_scan(&q, bits, packed, f, n, est, low);
    gv_rbq_scan_scalar(&q, bits, packed, f, n, est2, low2);
    size_t broken = 0;
    double err = 0;
    for (size_t i = 0; i < n; i++) {
        float tol = 1e-5f * (f[i].add + q.dist2);
        ASSERT(fabsf(est[i] - est2[i]) <= tol && fabsf(low[i] - low2[i]) <= tol, "simd equals scalar");
        float d = 0;
        for (size_t j = 0; j < dim; j++) {
            float t = raw[(n + 1) * dim + j] - raw[i * dim + j];
            d += t * t;
        }
        broken += low[i] > d;
        err += fabsf(est[i] - d) / d;
    }
    if (getenv("GV_RBQ_VERBOSE")) printf("dim %zu n %zu: broken bounds %zu, mean error %.4f\n", dim, n, broken, err / (double)n);
    if (dim >= 128 && n >= 300) {
        ASSERT(broken <= n / 10, "lower bound holds");
        ASSERT(err / (double)n < 0.12, "estimate is close");
    }
    gv_rbq_query_free(&q);
    free(est); free(f); free(packed); free(codes); free(raw); free(rot);
    gv_rbq_codec_destroy(c);
    return 0;
}

static int test_vector_on_centroid(void) {
    GV_RbqCodec *c = gv_rbq_codec_create(100, 1);
    float v[100], r[128], est, low;
    for (int i = 0; i < 100; i++) v[i] = rnd();
    gv_rbq_rotate(c, v, r);
    uint8_t code[16], packed[16];
    GV_RbqFactor f;
    gv_rbq_encode(c, r, r, code, &f);
    gv_rbq_pack(128, code, 1, packed);
    GV_RbqQuery q;
    ASSERT(gv_rbq_query_init(&q, c) == 0, "query");
    gv_rbq_query_center(&q, c, r, r);
    gv_rbq_scan(&q, 128, packed, &f, 1, &est, &low);
    ASSERT(est == 0.0f && low <= 0.0f, "zero residuals give zero distance");
    gv_rbq_query_free(&q);
    gv_rbq_codec_destroy(c);
    ASSERT(gv_rbq_codec_create(0, 1) == NULL, "zero dimension refused");
    return 0;
}

int main(void) {
    static const size_t dims[] = { 1, 2, 63, 64, 65, 100, 128, 200, 384, 768, 1000, 1024, 1536, 4096 };
    static const size_t counts[] = { 1, 7, 8, 31, 32, 33, 40, 300 };
    int failed = 0;
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++) {
        failed |= test_rotation_keeps_products(dims[i]);
        for (size_t j = 0; j < sizeof(counts) / sizeof(counts[0]); j++) failed |= test_scan(dims[i], counts[j]);
    }
    failed |= test_vector_on_centroid();
    if (!failed) printf("rabitq code tests passed\n");
    return failed ? 1 : 0;
}
