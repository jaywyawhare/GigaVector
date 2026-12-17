#include "features/cypher_vector.h"
#include "search/distance.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/numfmt.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdio.h>

/** @brief Distance between two equal-dimension vectors through the shared SIMD kernels; -1 on bad input or dimension mismatch. */
int cypher_vector_distance(const float *stored, size_t stored_dim,
                           const float *query, size_t query_dim,
                           GV_CypherVecDistType type, float *out) {
    if (!out) return -1;
    if (!stored || !query || stored_dim == 0 || stored_dim != query_dim) return -1;
    GV_DistanceType dt;
    switch (type) {
        case GV_VECDIST_L2:      dt = GV_DISTANCE_EUCLIDEAN; break;
        case GV_VECDIST_COSINE:  dt = GV_DISTANCE_COSINE; break;
        case GV_VECDIST_DOT:     dt = GV_DISTANCE_DOT_PRODUCT; break;
        case GV_VECDIST_HAMMING: dt = GV_DISTANCE_HAMMING; break;
        default: return -1;
    }
    float d = gv_distance_raw(stored, query, stored_dim, dt);
    if (isnan(d)) return -1;
    if (dt == GV_DISTANCE_COSINE) {
        if (d < 0.0f) d = 0.0f;
        else if (d > 2.0f) d = 2.0f;
    }
    *out = d;
    return 0;
}

GV_CypherVecDistType cypher_parse_vecdist_type(const char *s) {
    if (!s) return GV_VECDIST_L2;
    if (strcasecmp(s, "l2") == 0 || strcasecmp(s, "euclidean") == 0)
        return GV_VECDIST_L2;
    if (strcasecmp(s, "cosine") == 0)
        return GV_VECDIST_COSINE;
    if (strcasecmp(s, "dot") == 0 || strcasecmp(s, "dotproduct") == 0)
        return GV_VECDIST_DOT;
    if (strcasecmp(s, "hamming") == 0)
        return GV_VECDIST_HAMMING;
    return GV_VECDIST_L2;
}

/* Parse a comma-separated float vector string into a float array.
 * Returns the number of floats parsed, or 0 on error.
 * Caller must free *out with gv_free(). */
static size_t parse_float_vector(const char *s, float **out) {
    *out = NULL;
    if (!s || !*s) return 0;
    size_t cap = 64, n = 0;
    float *v = (float *)gv_alloc(cap * sizeof(float));
    if (!v) return 0;
    const char *p = s;
    while (*p) {
        /* Skip any separators (whitespace, commas, and [] / () brackets) up to
         * the start of the next number so "[1, 0, 0]" parses like "1 0 0". */
        while (*p && !((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.')) p++;
        if (!*p) break;
        char *end;
        float val = gv_strtof_c(p, &end);
        if (end == p) break;
        if (n == cap) {
            cap *= 2;
            float *nv = (float *)gv_realloc(v, cap * sizeof(float));
            if (!nv) { gv_free(v); *out = NULL; return 0; }
            v = nv;
        }
        v[n++] = val;
        p = end;
    }
    if (n == 0) { gv_free(v); *out = NULL; return 0; }
    *out = v;
    return n;
}

/* Internal function called by cypher.c OPD_FUNC handler for vector_distance.
 * `stored_str` is the comma-separated stored vector property value.
 * `query_str` is the comma-separated query vector (from $param or literal).
 * `metric` is the distance metric string (NULL or empty for L2 default).
 * Returns a heap-allocated string representation of the distance float. */
char *cypher_eval_vector_distance(const char *stored_str, const char *query_str,
                                  const char *metric) {
    if (!stored_str || !query_str) return gv_dup_cstr("");
    float *stored_vec = NULL, *query_vec = NULL;
    size_t sd = parse_float_vector(stored_str, &stored_vec);
    size_t qd = parse_float_vector(query_str, &query_vec);
    if (sd == 0 || qd == 0) {
        gv_free(stored_vec); gv_free(query_vec);
        return gv_dup_cstr("");
    }
    GV_CypherVecDistType type = cypher_parse_vecdist_type(metric);
    float dist = 0.0f;
    int rc = cypher_vector_distance(stored_vec, sd, query_vec, qd, type, &dist);
    gv_free(stored_vec); gv_free(query_vec);
    if (rc != 0) return gv_dup_cstr("");
    /* Use %g for compact representation (matches cypher.c fmt_num style) */
    char buf[48];
    if (dist < 1e15f && dist > -1e15f && dist == (float)(long long)dist)
        snprintf(buf, sizeof(buf), "%lld", (long long)dist);
    else
        gv_snprintf_c(buf, sizeof(buf), "%g", dist);
    return gv_dup_cstr(buf);
}
