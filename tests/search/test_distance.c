#include <stdio.h>
#include <math.h>
#include "search/distance.h"
#include "core/types.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

static GV_Vector V(float *d, size_t n) { GV_Vector v; v.data = d; v.dimension = n; v.metadata = NULL; return v; }

int main(void) {
    float a[] = {1, 1, 1, 0}, b[] = {0, 1, 1, 1};
    GV_Vector va = V(a, 4), vb = V(b, 4);

    ASSERT(fabsf(distance(&va, &vb, GV_DISTANCE_JACCARD) - 0.5f) < 1e-5f, "binary jaccard = 0.5");
    ASSERT(fabsf(distance(&va, &va, GV_DISTANCE_JACCARD)) < 1e-6f, "identical -> 0");
    ASSERT(fabsf(distance_scalar(&va, &vb, GV_DISTANCE_JACCARD) - 0.5f) < 1e-5f, "scalar path matches");

    float z[] = {0, 0, 0, 0}; GV_Vector vz = V(z, 4);
    ASSERT(fabsf(distance(&vz, &vz, GV_DISTANCE_JACCARD)) < 1e-6f, "both-zero (empty sets) -> 0");

    float c[] = {0, 0, 0, 1}, e[] = {1, 0, 0, 0}; GV_Vector vc = V(c, 4), ve = V(e, 4);
    ASSERT(fabsf(distance(&vc, &ve, GV_DISTANCE_JACCARD) - 1.0f) < 1e-5f, "disjoint -> 1");

    float p[] = {1.0f, 2.0f}, q[] = {2.0f, 1.0f}; GV_Vector vp = V(p, 2), vq = V(q, 2);
    ASSERT(fabsf(distance(&vp, &vq, GV_DISTANCE_JACCARD) - (1.0f - 4.0f / 6.0f)) < 1e-5f, "continuous tanimoto");

    ASSERT(isnan(distance_jaccard(NULL, &vb)), "null -> NAN");
    ASSERT(isnan(distance(&va, &vb, (GV_DistanceType)99)), "unknown metric -> NAN");
    ASSERT(isnan(distance(NULL, &vb, GV_DISTANCE_DOT_PRODUCT)), "dot error is NAN, not a valid -1");
    ASSERT(distance_scalar(&va, &vb, GV_DISTANCE_HAMMING) == 2.0f, "scalar hamming = 2");

    {
        static float x[768], y[4][768];
        for (int i = 0; i < 768; i++) {
            x[i] = (float)((i * 37) % 101) / 50.0f - 1.0f;
            for (int r = 0; r < 4; r++) y[r][i] = (float)((i * 53 + r * 17) % 97) / 48.0f - 1.0f;
        }
        size_t dims[] = {3, 8, 17, 64, 768};
        int same = 1;
        for (size_t di = 0; di < 5; di++) {
            size_t d = dims[di];
            GV_L2sqKernel k = gv_l2sq_kernel(d);
            for (int r = 0; r < 4; r++)
                if (k == NULL || fabsf(k(x, y[r], d) - gv_l2sq_raw(x, y[r], d)) > 1e-3f) same = 0;
            float o[4];
            gv_distance_batch4_sq(x, y[0], y[1], y[2], y[3], d, GV_DISTANCE_EUCLIDEAN, &o[0], &o[1], &o[2], &o[3]);
            for (int r = 0; r < 4; r++)
                if (fabsf(o[r] - gv_l2sq_raw(x, y[r], d)) > 1e-3f * (1.0f + o[r])) same = 0;
            gv_distance_batch4_sq(x, y[0], y[1], y[2], y[3], d, GV_DISTANCE_DOT_PRODUCT, &o[0], &o[1], &o[2], &o[3]);
            if (fabsf(o[1] - gv_distance_raw(x, y[1], d, GV_DISTANCE_DOT_PRODUCT)) > 1e-3f * (1.0f + fabsf(o[1]))) same = 0;
        }
        ASSERT(same, "resolved l2sq kernel and squared batch4 match gv_l2sq_raw");
    }

    {
        static float qn[100], w[100];
        static uint8_t codes[7][100];
        for (int i = 0; i < 100; i++) {
            qn[i] = (float)((i * 29) % 255) + 0.25f;
            w[i] = 0.001f * (float)(1 + i % 5);
            for (int r = 0; r < 7; r++) codes[r][i] = (uint8_t)((i * 31 + r * 7) % 256);
        }
        GV_SQ8Kernel k = gv_sq8_kernel();
        size_t dims[] = {5, 8, 64, 100};
        int same = k != NULL;
        for (size_t di = 0; same && di < 4; di++) {
            for (size_t n = 1; n <= 7; n++) {
                const uint8_t *ptrs[7];
                float out[7];
                for (size_t r = 0; r < n; r++) ptrs[r] = codes[r];
                k(qn, w, ptrs, n, dims[di], out);
                for (size_t r = 0; r < n; r++) {
                    double ref = 0;
                    for (size_t i = 0; i < dims[di]; i++) {
                        double e = (double)qn[i] - codes[r][i];
                        ref += w[i] * e * e;
                    }
                    if (fabs(out[r] - ref) > 1e-4 * (1.0 + ref)) same = 0;
                }
            }
        }
        ASSERT(same, "8-bit code kernel matches the weighted reference for 1-7 codes");
        for (int i = 0; i < 100; i++) {
            codes[0][i] = (uint8_t)(i % 2 ? 255 : 0);
            codes[1][i] = (uint8_t)(i % 2 ? 0 : 255);
        }
        const uint8_t *full[2] = {codes[1], codes[2]};
        for (size_t di = 0; same && di < 4; di++) {
            float out[2];
            gv_sq8_full_kernel()(codes[0], 0.5f, full, 2, dims[di], out);
            for (int r = 0; r < 2; r++) {
                double ref = 0;
                for (size_t i = 0; i < dims[di]; i++) ref += 0.5 * pow((double)codes[0][i] - full[r][i], 2);
                if (fabs(out[r] - ref) > 1e-5 * (1.0 + ref)) same = 0;
            }
        }
        ASSERT(same, "full-range code kernel matches the reference at the extremes");
    }

    ASSERT(distance(&va, &vb, GV_DISTANCE_EUCLIDEAN) >= 0.0f, "euclidean routes");
    ASSERT(distance(&va, &vb, GV_DISTANCE_HAMMING) == 2.0f, "hamming = 2");

    {
        enum { N = 7, D = 37 };
        float rows[N * D], qv[D], out[N], l2[N], cosr[N], dotr[N];
        for (size_t i = 0; i < D; i++) qv[i] = sinf((float)i * 0.37f) + 0.1f;
        for (size_t r = 0; r < N; r++)
            for (size_t i = 0; i < D; i++) rows[r * D + i] = cosf((float)(r * D + i) * 0.11f);
        gv_l2sq_rows(qv, rows, N, D, out);
        gv_distance_rows(qv, rows, N, D, GV_DISTANCE_EUCLIDEAN, l2);
        gv_distance_rows(qv, rows, N, D, GV_DISTANCE_COSINE, cosr);
        int ok_sq = 1, ok_raw = 1, ok_cos = 1;
        for (size_t r = 0; r < N; r++) {
            float ref = 0.0f;
            for (size_t i = 0; i < D; i++) { float t = qv[i] - rows[r * D + i]; ref += t * t; }
            if (fabsf(out[r] - ref) > 1e-3f * (1.0f + ref)) ok_sq = 0;
            if (fabsf(gv_l2sq_raw(qv, rows + r * D, D) - ref) > 1e-3f * (1.0f + ref)) ok_raw = 0;
            if (fabsf(sqrtf(out[r]) - l2[r]) > 1e-3f) ok_sq = 0;
            float c = gv_distance_raw(qv, rows + r * D, D, GV_DISTANCE_COSINE);
            if (fabsf(c - cosr[r]) > 1e-4f) ok_cos = 0;
        }
        ASSERT(ok_sq, "gv_l2sq_rows matches scalar squared L2 and sqrt matches EUCLIDEAN rows");
        ASSERT(ok_raw, "gv_l2sq_raw matches scalar squared L2");
        ASSERT(ok_cos, "cosine rows with hoisted query norm match per-pair cosine");

        float qn = 0.0f;
        for (size_t i = 0; i < D; i++) qn += qv[i] * qv[i];
        qn = sqrtf(qn);
        for (size_t i = 0; i < D; i++) qv[i] /= qn;
        for (size_t r = 0; r < N; r++) {
            float rn = 0.0f;
            for (size_t i = 0; i < D; i++) rn += rows[r * D + i] * rows[r * D + i];
            rn = sqrtf(rn);
            for (size_t i = 0; i < D; i++) rows[r * D + i] /= rn;
        }
        gv_distance_rows(qv, rows, N, D, GV_DISTANCE_DOT_PRODUCT, dotr);
        int ok_unit = 1;
        for (size_t r = 0; r < N; r++) {
            float c = gv_distance_raw(qv, rows + r * D, D, GV_DISTANCE_COSINE);
            if (fabsf(gv_distance_cosine_unit(qv, rows + r * D, D) - c) > 1e-4f) ok_unit = 0;
            if (fabsf(dotr[r] + 1.0f - c) > 1e-4f) ok_unit = 0;
        }
        ASSERT(ok_unit, "unit cosine equals 1 - dot and DOT rows + 1");
        ASSERT(isnan(gv_distance_cosine_unit(NULL, qv, D)), "unit cosine NULL -> NAN");
    }

    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL DISTANCE TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
