/**
 * @file cold_format.c
 * @brief Cold segment blocks and the 1-bit residual codec.
 */

#include "cold_internal.h"

#include <inttypes.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/crc32.h"
#include "core/half.h"
#include "core/memory.h"
#include "core/utils.h"
#include "security/crypto.h"

#define COLD_ROUNDS       4
#define COLD_RUN_BYTES    24
#define COLD_ROOT_HEADER  24

uint32_t gv_cold_crc(const void *data, size_t len) {
    return gv_crc32_finish(gv_crc32_update_bulk(gv_crc32_init(), data, len));
}

int gv_cold_id_new(ColdId *id) {
    return gv_secure_random_bytes((unsigned char *)id, sizeof(*id));
}

char *gv_cold_key(const char *prefix, ColdId id, const char *suffix) {
    size_t n = strlen(prefix) + strlen(suffix) + 40;
    char *key = (char *)gv_alloc(n);
    if (key) snprintf(key, n, "%s/%016" PRIx64 "%016" PRIx64 "%s", prefix, id.hi, id.lo, suffix);
    return key;
}

char *gv_cold_part_key(const char *prefix, ColdId id, uint32_t part) {
    char suffix[24];
    snprintf(suffix, sizeof(suffix), ".%c%06u", part & COLD_PART_VECTORS ? 'v' : part & COLD_PART_DOCS ? 'd' : 'c',
             part & ~(COLD_PART_VECTORS | COLD_PART_DOCS));
    return gv_cold_key(prefix, id, suffix);
}

int gv_cold_cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int gv_cold_has_id(const uint64_t *ids, size_t n, uint64_t id) {
    return n && bsearch(&id, ids, n, sizeof(*ids), gv_cold_cmp_u64) != NULL;
}

int gv_cold_codec_init(ColdCodec *c, size_t dim) {
    c->dim = dim;
    c->bits = (dim + 63) & ~(size_t)63;
    c->span = 64;
    while (c->span * 2 <= c->bits) c->span *= 2;
    c->signs = (float *)gv_alloc(COLD_ROUNDS * c->bits * sizeof(float));
    if (!c->signs) return -1;
    for (size_t i = 0; i < COLD_ROUNDS * c->bits; i++) c->signs[i] = gv_mix64(COLD_SEED + i) >> 63 ? 1.0f : -1.0f;
    return 0;
}

void gv_cold_codec_free(ColdCodec *c) {
    gv_free(c->signs);
    c->signs = NULL;
}

/** @brief In-place orthonormal Walsh-Hadamard transform, @p n a power of two. */
static void cold_wht(float *x, size_t n) {
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += len << 1) {
            for (size_t j = i; j < i + len; j++) {
                float u = x[j], v = x[j + len];
                x[j] = u + v;
                x[j + len] = u - v;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void gv_cold_rotate(const ColdCodec *c, const float *src, float *dst) {
    size_t d = c->bits, half = d / 2;
    memcpy(dst, src, c->dim * sizeof(float));
    memset(dst + c->dim, 0, (d - c->dim) * sizeof(float));
    for (size_t r = 0; r < COLD_ROUNDS; r++) {
        const float *sg = c->signs + r * d;
        for (size_t i = 0; i < d; i++) dst[i] *= sg[i];
        cold_wht(r & 1 ? dst + (d - c->span) : dst, c->span);
        if (c->span == d) continue;
        for (size_t i = 0; i < half; i++) {
            float a = dst[i], b = dst[i + half];
            dst[i] = (a + b) * 0.70710678f;
            dst[i + half] = (a - b) * 0.70710678f;
        }
    }
}

void gv_cold_encode(const ColdCodec *c, const float *rot_residual, const float *rot_center, uint8_t *code,
                    float *add, float *scale) {
    float l1 = 0.0f, sq = 0.0f, center = 0.0f;
    memset(code, 0, c->bits / 8);
    for (size_t i = 0; i < c->bits; i++) {
        float v = rot_residual[i];
        l1 += fabsf(v);
        sq += v * v;
        if (v >= 0.0f) {
            code[i >> 3] |= (uint8_t)(1u << (i & 7));
            center += rot_center[i];
        } else {
            center -= rot_center[i];
        }
    }
    *scale = l1 > 0.0f ? -2.0f * sq / l1 : 0.0f;
    *add = sq - *scale * center;
}

float gv_cold_build_lut(const ColdCodec *c, const float *rot_query, float *lut) {
    float sum = 0.0f;
    for (size_t g = 0; g < c->bits / 8; g++) {
        float *t = lut + g * 256;
        const float *q = rot_query + g * 8;
        t[0] = 0.0f;
        for (unsigned v = 1; v < 256; v++) t[v] = t[v & (v - 1)] + q[__builtin_ctz(v)];
        sum += t[255];
    }
    return sum;
}

/** @brief Little-endian float at element @p i of column @p p. */
static inline float cold_f32(const uint8_t *p, size_t i) {
    float v;
    memcpy(&v, p + i * sizeof(v), sizeof(v));
    return v;
}

void gv_cold_score(const ColdCodec *c, const ColdCodes *b, const float *lut, float sum, float center_l2, float *out) {
    size_t w = c->bits / 8;
    for (size_t r = 0; r < b->rows; r++) {
        const uint8_t *code = b->codes + r * w;
        const float *t = lut;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (size_t g = 0; g < w; g += 8, t += 2048) {
            s0 += t[code[g]] + t[1024 + code[g + 4]];
            s1 += t[256 + code[g + 1]] + t[1280 + code[g + 5]];
            s2 += t[512 + code[g + 2]] + t[1536 + code[g + 6]];
            s3 += t[768 + code[g + 3]] + t[1792 + code[g + 7]];
        }
        out[r] = center_l2 + cold_f32(b->add, r) + cold_f32(b->scale, r) * (2.0f * (s0 + s1 + s2 + s3) - sum);
    }
}

size_t gv_cold_auto_rows(uint64_t rows) {
    double n = COLD_LIST_ROWS * sqrt((double)rows / 1e6);
    return n >= COLD_LIST_ROWS ? COLD_LIST_ROWS : n <= COLD_LIST_LEAST ? COLD_LIST_LEAST : (size_t)n;
}

/** @brief Level of @p v on a grid of @p step centred on zero, @p top being the highest level. */
static inline float wide_level(float v, float step, float top) {
    float u = floorf(v / step + 0.5f * (top + 1.0f));
    return !(u > 0.0f) ? 0.0f : u > top ? top : u;
}

/** @brief Best of eight grid steps from @p base deviations up for the residual @p r; its factor goes to *@p scale. */
static float wide_step(const float *r, size_t n, float top, float base, float *scale) {
    float sq = 0.0f, best_step = 1.0f, best_dot = 0.0f;
    double best = -1.0;
    for (size_t i = 0; i < n; i++) sq += r[i] * r[i];
    float dev = sqrtf(sq / (float)n);
    for (int t = 0; dev > 0.0f && t < 8; t++) {
        float step = dev * base * (1.0f + (float)t / 6.0f), dot = 0.0f, norm = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float v = wide_level(r[i], step, top) - 0.5f * top;
            dot += v * r[i];
            norm += v * v;
        }
        if ((double)dot * dot <= best * norm) continue;
        best = (double)dot * dot / norm;
        best_step = step;
        best_dot = dot;
    }
    *scale = best_dot > 0.0f ? -2.0f * sq / best_dot : 0.0f;
    return best_step;
}

void gv_cold_encode_wide(const ColdCodec *c, const float *rot_residual, const float *rot_center, uint8_t *code, float *add,
                         float *scale) {
    const float top = (float)((1 << COLD_LIST_WIDE) - 1);
    size_t half = c->bits / 2;
    float step = wide_step(rot_residual, c->bits, top, 0.24f, scale), sq = 0.0f, center = 0.0f;
    memset(code, 0, half);
    for (size_t i = 0; i < c->bits; i++) {
        float u = wide_level(rot_residual[i], step, top);
        code[i % half] |= (uint8_t)((unsigned)u << (i < half ? 0 : 4));
        center += (u - 0.5f * top) * rot_center[i];
        sq += rot_residual[i] * rot_residual[i];
    }
    *add = sq - *scale * center;
}

void gv_cold_wide_query(const ColdCodec *c, const float *rot_query, int16_t *q, ColdWideQuery *out) {
    float top = 0.0f, sum = 0.0f;
    for (size_t i = 0; i < c->bits; i++) top = fmaxf(top, fabsf(rot_query[i]));
    float step = top > 0.0f ? top / 2047.0f : 1.0f;
    for (size_t i = 0; i < c->bits; i++) {
        q[i] = (int16_t)lrintf(rot_query[i] / step);
        sum += (float)q[i];
    }
    *out = (ColdWideQuery){q, step, 0.5f * (float)((1 << COLD_LIST_WIDE) - 1) * sum * step};
}

/** @brief gv_cold_score() of the centroid code @p slot against the group center at squared distance @p center_l2. */
static float score_wide(const ColdCodec *c, const uint8_t *slot, const ColdWideQuery *q, float center_l2) {
    const uint8_t *code = slot + COLD_SLOT_HEAD;
    size_t half = c->bits / 2;
    const int16_t *lo = q->q, *hi = q->q + half;
    int32_t dot = 0;
    for (size_t i = 0; i < half; i++) dot += (int32_t)((int16_t)(code[i] & 15) * lo[i]) + (int32_t)((int16_t)(code[i] >> 4) * hi[i]);
    return center_l2 + cold_f32(slot, 3) + cold_f32(slot, 4) * ((float)dot * q->step - q->sum);
}

void gv_cold_encode_fine(const ColdCodec *c, const float *rot_residual, const float *rot_center, float less, uint8_t *fine) {
    float scale, step = wide_step(rot_residual, c->bits, 3.0f, 0.78f, &scale), add = -less, center = 0.0f;
    memset(fine, 0, cold_fine_bytes(c->bits));
    for (size_t i = 0; i < c->bits; i++) {
        float u = wide_level(rot_residual[i], step, 3.0f);
        if (rot_residual[i] >= 0.0f && u < 2.0f) u = 2.0f;
        fine[8 + (i >> 3)] |= (uint8_t)(((unsigned)u & 1u) << (i & 7));
        center += (u - 1.5f) * rot_center[i];
        add += rot_residual[i] * rot_residual[i];
    }
    add -= scale * center;
    memcpy(fine, &add, 4);
    memcpy(fine + 4, &scale, 4);
}

float gv_cold_score_fine(const ColdCodec *c, const uint8_t *signs, const uint8_t *fine, const float *lut, float sum,
                         float center_l2) {
    float hi = 0.0f, lo = 0.0f;
    for (size_t g = 0; g < c->bits / 8; g++, lut += 256) {
        hi += lut[signs[g]];
        lo += lut[fine[8 + g]];
    }
    return center_l2 + cold_f32(fine, 0) + cold_f32(fine, 1) * (2.0f * hi + lo - 1.5f * sum);
}

size_t gv_cold_codes_size(size_t rows, size_t bits) {
    return rows * (8 + 4 + 4 + 4 + bits / 8) + 4;
}

void gv_cold_codes_map(ColdCodes *b, const uint8_t *buf, size_t rows) {
    b->rows = rows;
    b->ids = buf;
    b->add = b->ids + rows * 8;
    b->scale = b->add + rows * 4;
    b->vec_crc = b->scale + rows * 4;
    b->codes = b->vec_crc + rows * 4;
}

int gv_cold_row_fits(const float *v, size_t dim) {
    double sq = 0.0;
    for (size_t i = 0; i < dim; i++) sq += (double)v[i] * v[i];
    return sq <= (double)FLT_MAX / 16.0;
}

/** @brief Power of two that brings @p v within half precision; storing what it was rounded to by it loses nothing. */
static float row_scale(const float *v, size_t dim) {
    float top = 0.0f;
    int e = 0;
    for (size_t i = 0; i < dim; i++) top = fmaxf(top, fabsf(v[i]));
    if (top > 0.0f) (void)frexpf(top * (1.0f + 0x1p-11f), &e);
    return ldexpf(1.0f, e < -126 ? -126 : e);
}

void gv_cold_round_f16(float *v, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; r++, v += dim) {
        float scale = row_scale(v, dim);
        for (size_t i = 0; i < dim; i++) v[i] = gv_f16_to_f32(gv_f32_to_f16(v[i] / scale)) * scale;
    }
}

/** @brief Write @p n floats divided by @p scale as half precision. */
static void put_f16(uint8_t *p, const float *v, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) {
        uint16_t h = gv_f32_to_f16(v[i] / scale);
        p[2 * i] = (uint8_t)h;
        p[2 * i + 1] = (uint8_t)(h >> 8);
    }
}

/** @brief Read @p n half-precision floats. */
static void get_f16(const uint8_t *p, float *v, size_t n) {
    for (size_t i = 0; i < n; i++) v[i] = gv_f16_to_f32((uint16_t)(p[2 * i] | p[2 * i + 1] << 8));
}

/** @brief Bytes of a group block written by format @p version. */
static size_t group_size(size_t lists, size_t dim, size_t bits, uint32_t version) {
    return 4 + lists * (COLD_LIST_BYTES + (version > 2 ? cold_centroid_bytes(bits) : dim * 2)) + 4;
}

void gv_cold_lists_encode(uint8_t *p, const ColdList *lists, size_t count) {
    for (size_t i = 0; i < count; i++, p += COLD_LIST_BYTES) {
        cold_put_addr(p, lists[i].codes);
        gv_put_u32(p + 12, lists[i].rows);
        gv_put_u32(p + 16, lists[i].vec_part);
        gv_put_u32(p + 20, lists[i].vec_off);
    }
}

int gv_cold_lists_decode(const uint8_t *p, ColdList *lists, size_t count, size_t dim, size_t bits) {
    for (size_t i = 0; i < count; i++, p += COLD_LIST_BYTES) {
        ColdList *l = &lists[i];
        *l = (ColdList){.codes = cold_get_addr(p), .rows = gv_get_u32(p + 12), .vec_part = gv_get_u32(p + 16), .vec_off = gv_get_u32(p + 20)};
        if (l->rows == 0 || (l->codes.part & (COLD_PART_VECTORS | COLD_PART_DOCS)) || !(l->vec_part & COLD_PART_VECTORS)) return 0;
        if (bits && (gv_cold_codes_size(l->rows, bits) != l->codes.len ||
                     (uint64_t)l->vec_off + (uint64_t)l->rows * dim * 4 > UINT32_MAX))
            return 0;
    }
    return 1;
}

int gv_cold_group_encode(const ColdCodec *c, ColdOut *out, const ColdList *lists, const float *centroids, const float *center,
                         size_t count) {
    size_t start = out->len, slot = cold_centroid_bytes(c->bits);
    uint8_t *p = cold_out(out, group_size(count, c->dim, c->bits, 3) - 4);
    float *rot = (float *)gv_alloc((c->dim + 2 * c->bits) * sizeof(float));
    if (!p || !rot) {
        gv_free(rot);
        return -1;
    }
    float *rot_center = rot + c->bits, *res = rot_center + c->bits;
    gv_put_u32(p, (uint32_t)count);
    gv_cold_lists_encode(p + 4, lists, count);
    p += 4 + count * COLD_LIST_BYTES;
    gv_cold_rotate(c, center, rot_center);
    for (size_t i = 0; i < count; i++, p += slot) {
        const float *v = centroids + i * c->dim;
        float head[5] = {0.0f, lists[i].spread, 0.0f, 0.0f, 0.0f};
        for (size_t j = 0; j < c->dim; j++) {
            head[0] += v[j] * v[j];
            res[j] = v[j] - center[j];
        }
        gv_cold_rotate(c, res, rot);
        gv_cold_encode_wide(c, rot, rot_center, p + COLD_SLOT_HEAD, &head[3], &head[4]);
        memcpy(p, head, COLD_SLOT_HEAD);
    }
    gv_free(rot);
    cold_out_u32(out, gv_cold_crc(out->buf + start, out->len - start));
    return out->failed ? -1 : 0;
}

ColdGroup *gv_cold_group_decode(const uint8_t *buf, size_t len, size_t dim, size_t bits, uint32_t version) {
    if (len < 8) return NULL;
    size_t count = gv_get_u32(buf), codes = version > 2 ? count * cold_centroid_bytes(bits) : 0;
    if (count > len / COLD_LIST_BYTES || group_size(count, dim, bits, version) != len) return NULL;
    ColdGroup *g = (ColdGroup *)gv_calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->count = (uint32_t)count;
    g->lists = (ColdList *)gv_alloc((count ? count : 1) * sizeof(ColdList));
    if (version > 2) g->codes = (uint8_t *)gv_alloc(codes + 1);
    else g->centroids = (float *)gv_alloc((count ? count : 1) * dim * sizeof(float));
    const uint8_t *p = buf + 4;
    int ok = g->lists && (g->codes || g->centroids) && gv_cold_lists_decode(p, g->lists, count, dim, bits);
    p += count * COLD_LIST_BYTES;
    if (ok && g->centroids) get_f16(p, g->centroids, count * dim);
    if (ok && g->codes) memcpy(g->codes, p, codes);
    for (size_t i = 0; ok && g->codes && i < count; i++) {
        const uint8_t *slot = g->codes + i * cold_centroid_bytes(bits);
        g->lists[i].spread = cold_f32(slot, 1);
        for (size_t j = 0; j < 5; j++) ok &= isfinite(cold_f32(slot, j)) != 0;
        if (g->lists[i].spread < 0.0f) ok = 0;
    }
    if (ok) return g;
    gv_cold_group_free(g);
    return NULL;
}

float gv_cold_group_l2(const ColdCodec *c, const ColdGroup *g, size_t i, const float *query, const ColdWideQuery *wide,
                       float center_l2, float *norm) {
    if (g->codes) {
        const uint8_t *slot = g->codes + i * cold_centroid_bytes(c->bits);
        float l2 = score_wide(c, slot, wide, center_l2);
        *norm = cold_f32(slot, 0);
        return l2 > 0.0f ? l2 : 0.0f;
    }
    const float *v = g->centroids + i * c->dim;
    *norm = -gv_distance_raw(v, v, c->dim, GV_DISTANCE_DOT_PRODUCT);
    return gv_l2sq_raw(query, v, c->dim);
}

void gv_cold_group_free(ColdGroup *g) {
    if (!g) return;
    gv_free(g->lists);
    gv_free(g->centroids);
    gv_free(g->codes);
    gv_free(g);
}

/** @brief Bytes of a root of format @p version with these counts. */
static size_t root_size(size_t ngroups, size_t nruns, size_t dim, uint32_t version) {
    return COLD_ROOT_HEADER + ngroups * (COLD_ADDR_BYTES + dim * 2 + (version > 2 ? 4 : 0)) + nruns * COLD_RUN_BYTES;
}

uint8_t *gv_cold_root_encode(const ColdRoot *r, size_t dim, size_t *len) {
    *len = root_size(r->ngroups, r->nruns, dim, 3) + COLD_ADDR_BYTES;
    uint8_t *buf = (uint8_t *)gv_calloc(1, *len);
    if (!buf) return NULL;
    gv_put_u64(buf, r->rows);
    gv_put_u32(buf + 8, r->nlist);
    gv_put_u32(buf + 12, r->ngroups);
    gv_put_u32(buf + 16, r->nruns);
    uint8_t *p = buf + COLD_ROOT_HEADER;
    for (size_t i = 0; i < r->ngroups; i++, p += COLD_ADDR_BYTES) cold_put_addr(p, r->groups[i]);
    for (size_t i = 0; i < r->nruns; i++, p += COLD_RUN_BYTES) {
        gv_put_u64(p, r->runs[i].first_id);
        gv_put_u32(p + 8, r->runs[i].count);
        cold_put_addr(p + 12, r->runs[i].addr);
    }
    for (size_t g = 0; g < r->ngroups; g++, p += 4 + dim * 2) {
        float scale = row_scale(r->centers + g * dim, dim);
        memcpy(p, &scale, 4);
        put_f16(p + 4, r->centers + g * dim, dim, scale);
    }
    cold_put_addr(buf + *len - COLD_ADDR_BYTES, r->aux);
    return buf;
}

int gv_cold_root_decode(ColdRoot *r, const uint8_t *buf, size_t len, size_t dim, uint32_t version) {
    memset(r, 0, sizeof(*r));
    if (version > 1) {
        if (len < COLD_ADDR_BYTES) return -1;
        len -= COLD_ADDR_BYTES;
        r->aux = cold_get_addr(buf + len);
        if (r->aux.len > COLD_MAX_BLOCK) return -1;
    }
    if (len < COLD_ROOT_HEADER) return -1;
    r->rows = gv_get_u64(buf);
    r->nlist = gv_get_u32(buf + 8);
    r->ngroups = gv_get_u32(buf + 12);
    r->nruns = gv_get_u32(buf + 16);
    if (r->rows == 0 || r->nlist == 0 || r->ngroups == 0 || r->ngroups > len / COLD_ADDR_BYTES || r->nruns > len / COLD_RUN_BYTES ||
        root_size(r->ngroups, r->nruns, dim, version) != len)
        return -1;
    r->groups = (ColdAddr *)gv_alloc(r->ngroups * sizeof(ColdAddr));
    r->runs = (ColdIdRun *)gv_alloc((r->nruns ? r->nruns : 1) * sizeof(ColdIdRun));
    r->centers = (float *)gv_alloc(r->ngroups * dim * sizeof(float));
    int ok = r->groups && r->runs && r->centers;
    const uint8_t *p = buf + COLD_ROOT_HEADER;
    for (size_t i = 0; ok && i < r->ngroups; i++, p += COLD_ADDR_BYTES) {
        r->groups[i] = cold_get_addr(p);
        ok = r->groups[i].len <= COLD_MAX_BLOCK;
    }
    for (size_t i = 0; ok && i < r->nruns; i++, p += COLD_RUN_BYTES) {
        r->runs[i] = (ColdIdRun){gv_get_u64(p), gv_get_u32(p + 8), cold_get_addr(p + 12)};
        ok = r->runs[i].addr.len == (uint64_t)r->runs[i].count * 8 + 4;
    }
    if (ok && version <= 2) get_f16(p, r->centers, r->ngroups * dim);
    for (size_t g = 0; ok && version > 2 && g < r->ngroups; g++, p += 4 + dim * 2) {
        float *center = r->centers + g * dim, scale = cold_f32(p, 0);
        get_f16(p + 4, center, dim);
        for (size_t i = 0; i < dim; i++) {
            center[i] *= scale;
            if (!isfinite(center[i])) ok = 0;
        }
    }
    if (ok) return 0;
    gv_cold_root_free(r);
    return -1;
}

void gv_cold_root_free(ColdRoot *r) {
    gv_free(r->centers);
    gv_free(r->groups);
    gv_free(r->runs);
    memset(r, 0, sizeof(*r));
}
