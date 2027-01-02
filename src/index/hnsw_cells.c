/**
 * @file hnsw_cells.c
 * @brief Batch k-NN that scans clusters of short codes, reading each row once for every query that wants it.
 *
 * Rows are projected on their main directions, rounded to 7 bits and stored cluster by cluster. A batch multiplies
 * blocks of queries with blocks of rows, measures the survivors on the index's 8-bit codes, and the last few exactly.
 */
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "core/config.h"
#include "core/memory.h"
#include "core/scope.h"
#include "core/utils.h"
#include "hnsw_cells.h"
#include "hnsw_internal.h"
#include "index/hnsw_filtered.h"
#include "storage/db_index_ops.h"

#define CELLS_MIN_ROWS 10000u
#define CELLS_MAX_DIM 32768u
#define CELLS_DIM 192u          /* projected length, for vectors up to CELLS_WIDE_FROM */
#define CELLS_DIM_WIDE 256u
#define CELLS_WIDE_FROM 1024u
#define CELLS_PER_ROOT 3.2
#define CELLS_TRAIN_ROWS 32u
#define CELLS_TRAIN_ROUNDS 5u
#define CELLS_AXES_ROWS 4096u
#define CELLS_AXES_ROUNDS 4u
#define CELLS_SAMPLE 256u
#define CELLS_SAMPLE_DEEP 64u
#define CELLS_KEEP_MAX 1024u
#define CELLS_KEEP_LOSS 0.001
#define CELLS_BINS 1024u
#define CELLS_QUERY_TASK 12u
#define CELLS_ROW_TASK 768u
#define CELLS_BLOCK 128u
#define CELLS_NO_ROW UINT32_MAX
#define CELLS_NO_NORM 0x7fffffffu
#define CELLS_MISS_SHARE 0.8

/* Costs in units of scanning one short code for one query, about 13 cycles on an Apple M5 with 768 dimensions. */
#define CELLS_WALK_PER_EF 18u
#define CELLS_WALK_COST 33u
#define CELLS_OUTSIDE_COST 8u
#define CELLS_QUERY_COST 10000u
#define CELLS_ROW_COST 2u
#define CELLS_PROJECT_COST 3000u

enum { CELLS_K = 2, CELLS_EF = 6 };
static const size_t cells_k[CELLS_K] = {10, 100};
static const size_t cells_ef[CELLS_K][CELLS_EF] = {{10, 20, 40, 80, 160, 320}, {100, 140, 200, 280, 400, 560}};

/** Recent batch queries, the sample that budgets are measured on. */
typedef struct GV_HNSWSeen {
    pthread_mutex_t mu;
    size_t total;
    uint32_t seed;
    float v[];             /**< CELLS_SAMPLE vectors. */
} GV_HNSWSeen;

typedef struct GV_HNSWCells {
    size_t n;              /**< Nodes [0, n) are filed in cells; later ones are measured by every query. */
    size_t ncells;
    size_t dim, stride;    /**< Projected length, and the same padded to a multiple of 32. */
    float *axes;           /**< dim rows of the index's dimension, orthonormal, in code space; NULL for the identity. */
    float *mean, *lo;      /**< Mean code, and projected origin. */
    float inv;             /**< Projected codes per unit. */
    uint8_t *centers;      /**< Packed center codes, padded with empty ones to a multiple of 8. */
    uint32_t *center_norm;
    uint32_t *off;         /**< Cell j holds slots off[j]..off[j + 1], a multiple of 8 of them. */
    uint32_t *size;        /**< Rows filed in each cell. */
    uint8_t *rows;         /**< Packed codes by slot. */
    uint32_t *norm;        /**< Squared code length plus what the projection left out; CELLS_NO_NORM for an empty slot. */
    uint32_t *ids;         /**< Node of each slot. */
    uint32_t *slot;        /**< Slot of each node; CELLS_NO_ROW once it moved to loose. */
    uint32_t *loose;       /**< Nodes whose vector changed after filing. */
    size_t nloose, loose_cap;
    size_t budget[CELLS_K][CELLS_EF]; /**< Rows to scan to match the recall of a walk with that ef. */
    size_t keep[CELLS_K];  /**< Rows to measure again on full codes; 0 when projected codes rank too poorly. */
    struct GV_HNSWCells *older;       /**< Replaced clusters that a reader may still hold. */
} GV_HNSWCells;

static uint32_t cell_norm(const uint8_t *c, size_t dim) {
    uint32_t sum = 0;
    for (size_t j = 0; j < dim; ++j) sum += (uint32_t)c[j] * c[j];
    return sum;
}

static void cells_release(GV_HNSWCells *c) {
    while (c) {
        GV_HNSWCells *older = c->older;
        gv_free(c->axes);
        gv_free(c->mean);
        gv_free(c->lo);
        gv_aligned_free(c->centers);
        gv_free(c->center_norm);
        gv_free(c->off);
        gv_free(c->size);
        gv_aligned_free(c->rows);
        gv_free(c->norm);
        gv_free(c->ids);
        gv_free(c->slot);
        gv_free(c->loose);
        gv_free(c);
        c = older;
    }
}

void gv_hnsw_cells_free(GV_HNSWIndex *ix) {
    cells_release(ix->cells);
    ix->cells = NULL;
    if (ix->cells_seen) pthread_mutex_destroy(&ix->cells_seen->mu);
    gv_free(ix->cells_seen);
    ix->cells_seen = NULL;
}

void gv_hnsw_cells_trim(GV_HNSWIndex *ix) {
    if (!ix->cells || !ix->cells->older) return;
    cells_release(ix->cells->older);
    ix->cells->older = NULL;
}

void gv_hnsw_cells_moved(GV_HNSWIndex *ix, size_t node) {
    GV_HNSWCells *c = ix->cells;
    if (!c) return;
    gv_hnsw_cells_trim(ix);
    if (node >= c->n || c->slot[node] == CELLS_NO_ROW) return;
    if (c->nloose == c->loose_cap) {
        size_t cap = c->loose_cap ? 2 * c->loose_cap : 64;
        uint32_t *more = (uint32_t *)gv_realloc(c->loose, cap * sizeof(uint32_t));
        if (!more) {
            cells_release(c);
            ix->cells = NULL;
            return;
        }
        c->loose = more;
        c->loose_cap = cap;
    }
    c->norm[c->slot[node]] = CELLS_NO_NORM;
    c->slot[node] = CELLS_NO_ROW;
    c->loose[c->nloose++] = (uint32_t)node;
}

/** @brief Keep a uniform sample of batch queries until clusters are built. */
static void cells_note(GV_HNSWIndex *ix, const float *queries, size_t nq) {
    GV_HNSWSeen *seen = __atomic_load_n(&ix->cells_seen, __ATOMIC_ACQUIRE);
    const size_t dim = ix->dimension;
    if (!seen) {
        GV_HNSWSeen *fresh = (GV_HNSWSeen *)gv_calloc(1, sizeof(*fresh) + CELLS_SAMPLE * dim * sizeof(float));
        if (!fresh) return;
        pthread_mutex_init(&fresh->mu, NULL);
        if (__atomic_compare_exchange_n(&ix->cells_seen, &seen, fresh, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            seen = fresh;
        } else {
            pthread_mutex_destroy(&fresh->mu);
            gv_free(fresh);
        }
    }
    pthread_mutex_lock(&seen->mu);
    for (size_t i = 0; i < nq; ++i) {
        size_t at = seen->total < CELLS_SAMPLE ? seen->total : gv_xorshift32(&seen->seed) % (seen->total + 1);
        seen->total++;
        if (at < CELLS_SAMPLE) memcpy(seen->v + at * dim, queries + i * dim, dim * sizeof(float));
    }
    pthread_mutex_unlock(&seen->mu);
}

/* ---- projection ---- */

/** @brief Inner products of @p x with the @p n rows of @p m. */
static void cell_mul(const float *m, size_t n, const float *x, size_t dim, float *out) {
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        gv_distance_batch4_sq(x, m + j * dim, m + (j + 1) * dim, m + (j + 2) * dim, m + (j + 3) * dim, dim,
                              GV_DISTANCE_DOT_PRODUCT, &out[j], &out[j + 1], &out[j + 2], &out[j + 3]);
    }
    for (; j < n; ++j) out[j] = gv_distance_raw(x, m + j * dim, dim, GV_DISTANCE_DOT_PRODUCT);
    for (j = 0; j < n; ++j) out[j] = -out[j];
}

/** @brief Full code @p code less the mean code, and its squared length. */
static float cell_center_code(const GV_HNSWCells *c, const uint8_t *code, size_t full, float *x) {
    float len;
    for (size_t j = 0; j < full; ++j) x[j] = (float)code[j] - c->mean[j];
    cell_mul(x, 1, x, full, &len);
    return len;
}

/** @brief Project @p code of @p full bytes to a short code at @p out; returns its norm. @p x holds full + dim floats. */
static uint32_t cell_project(const GV_HNSWCells *c, const uint8_t *code, size_t full, float *x, uint8_t *out) {
    float *y = x, left = 0.0f;
    if (c->axes) {
        y = x + full;
        left = cell_center_code(c, code, full, x);
        cell_mul(c->axes, c->dim, x, full, y);
        for (size_t j = 0; j < c->dim; ++j) left -= y[j] * y[j];
        for (size_t j = 0; j < c->dim; ++j) {
            float v = (y[j] - c->lo[j]) * c->inv + 0.5f;
            v = v > 0.0f ? v : 0.0f;
            out[j] = (uint8_t)(int)(v < 127.0f ? v : 127.0f);
        }
        left = left > 0.0f ? left * c->inv * c->inv : 0.0f;
    } else {
        memcpy(out, code, c->dim);
    }
    return cell_norm(out, c->dim) + (uint32_t)(left < 5e8f ? left : 5e8f);
}

typedef struct {
    GV_HNSWIndex *ix;
    GV_HNSWCells *c;
    const uint32_t *nodes; /**< Sample rows, NULL for all. */
    size_t n;
    float *sums;           /**< Axes pass: dim x dimension floats per task. */
    float *lo, *hi;        /**< Range pass: dim floats per task. */
    uint8_t *codes;        /**< Coding pass: short codes and norms of every node. */
    uint32_t *norm;
    int failed;
} CellProject;

static inline void cell_fail(int *failed) { __atomic_store_n(failed, 1, __ATOMIC_RELAXED); }
static inline int cell_ok(const int *failed) { return !__atomic_load_n(failed, __ATOMIC_RELAXED); }

#define CELLS_AXES_TASKS 16u

/** @brief Pool task: a share of one subspace iteration, or of the range of the projected sample when sums is NULL. */
static void cell_axes_task(void *arg, size_t t) {
    CellProject *p = (CellProject *)arg;
    const size_t full = p->ix->dimension, d = p->c->dim;
    float *x = (float *)gv_alloc((full + d) * sizeof(float));
    if (!x) {
        cell_fail(&p->failed);
        return;
    }
    float *y = x + full;
    for (size_t i = p->n * t / CELLS_AXES_TASKS; i < p->n * (t + 1) / CELLS_AXES_TASKS; ++i) {
        (void)cell_center_code(p->c, gv_hnsw_node_code(p->ix, p->nodes[i]), full, x);
        cell_mul(p->c->axes, d, x, full, y);
        for (size_t j = 0; j < d; ++j) {
            if (p->sums) {
                float *s = p->sums + (t * d + j) * full, w = y[j];
                for (size_t k = 0; k < full; ++k) s[k] += w * x[k];
            } else {
                float *lo = p->lo + t * d, *hi = p->hi + t * d;
                lo[j] = y[j] < lo[j] ? y[j] : lo[j];
                hi[j] = y[j] > hi[j] ? y[j] : hi[j];
            }
        }
    }
    gv_free(x);
}

/** @brief Make the @p d rows of @p m orthonormal; a row that vanishes becomes zero. */
static void cell_orthonormal(float *m, size_t d, size_t full) {
    for (size_t i = 0; i < d; ++i) {
        float *v = m + i * full, len;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < i; ++j) {
                const float *u = m + j * full;
                float w;
                cell_mul(u, 1, v, full, &w);
                for (size_t k = 0; k < full; ++k) v[k] -= w * u[k];
            }
            cell_mul(v, 1, v, full, &len);
            float f = len > 1e-12f ? 1.0f / sqrtf(len) : 0.0f;
            for (size_t k = 0; k < full; ++k) v[k] *= f;
        }
    }
}

/** @brief Find the main directions of the codes by subspace iteration, and the range of the codes along them. */
static int cell_axes(GV_HNSWIndex *ix, GV_HNSWCells *c, uint32_t *seed) {
    const size_t full = ix->dimension, d = c->dim, n = c->n < CELLS_AXES_ROWS ? c->n : CELLS_AXES_ROWS;
    uint32_t nodes[CELLS_AXES_ROWS];
    for (size_t i = 0; i < n; ++i) nodes[i] = (uint32_t)(i * c->n / n);
    c->axes = (float *)gv_alloc(d * full * sizeof(float));
    c->mean = (float *)gv_calloc(full, sizeof(float));
    c->lo = (float *)gv_alloc(d * sizeof(float));
    float *sums = (float *)gv_alloc(CELLS_AXES_TASKS * d * full * sizeof(float));
    float *range = (float *)gv_alloc(2 * CELLS_AXES_TASKS * d * sizeof(float));
    CellProject p = {.ix = ix, .c = c, .nodes = nodes, .n = n, .sums = sums, .lo = range,
                     .hi = range ? range + CELLS_AXES_TASKS * d : NULL};
    int rc = c->axes && c->mean && c->lo && sums && range ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < n; ++i) {
        const uint8_t *code = gv_hnsw_node_code(ix, nodes[i]);
        for (size_t k = 0; k < full; ++k) c->mean[k] += (float)code[k];
    }
    for (size_t k = 0; rc == 0 && k < full; ++k) c->mean[k] /= (float)n;
    for (size_t k = 0; rc == 0 && k < d * full; ++k) c->axes[k] = (float)(gv_xorshift32(seed) >> 8) / 8388608.0f - 1.0f;
    for (size_t round = 0; rc == 0 && round < CELLS_AXES_ROUNDS; ++round) {
        cell_orthonormal(c->axes, d, full);
        memset(sums, 0, CELLS_AXES_TASKS * d * full * sizeof(float));
        gv_search_pool_run(CELLS_AXES_TASKS, cell_axes_task, &p);
        memcpy(c->axes, sums, d * full * sizeof(float));
        for (size_t t = 1; t < CELLS_AXES_TASKS; ++t)
            for (size_t k = 0; k < d * full; ++k) c->axes[k] += sums[t * d * full + k];
    }
    if (rc == 0) {
        cell_orthonormal(c->axes, d, full);
        for (size_t k = 0; k < CELLS_AXES_TASKS * d; ++k) {
            p.lo[k] = INFINITY;
            p.hi[k] = -INFINITY;
        }
        p.sums = NULL;
        gv_search_pool_run(CELLS_AXES_TASKS, cell_axes_task, &p);
        float widest = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            for (size_t t = 1; t < CELLS_AXES_TASKS; ++t) {
                if (p.lo[t * d + j] < p.lo[j]) p.lo[j] = p.lo[t * d + j];
                if (p.hi[t * d + j] > p.hi[j]) p.hi[j] = p.hi[t * d + j];
            }
            if (p.hi[j] - p.lo[j] > widest) widest = p.hi[j] - p.lo[j];
        }
        if (!(widest > 0.0f) || !isfinite(widest)) rc = -1;
        c->inv = 127.0f / widest;
        for (size_t j = 0; rc == 0 && j < d; ++j) c->lo[j] = (p.lo[j] + p.hi[j] - widest) / 2;
    }
    gv_free(sums);
    gv_free(range);
    return rc == 0 && cell_ok(&p.failed) ? 0 : -1;
}

/** @brief Pool task: short codes of a run of nodes. */
static void cell_project_task(void *arg, size_t t) {
    CellProject *p = (CellProject *)arg;
    const size_t full = p->ix->dimension, d = p->c->dim;
    float *x = (float *)gv_alloc((full + d) * sizeof(float));
    if (!x) {
        cell_fail(&p->failed);
        return;
    }
    for (size_t i = t * CELLS_ROW_TASK; i < (t + 1) * CELLS_ROW_TASK && i < p->n; ++i)
        p->norm[i] = cell_project(p->c, gv_hnsw_node_code(p->ix, i), full, x, p->codes + i * d);
    gv_free(x);
}

/* ---- clustering ---- */

/** @brief Pack @p m codes of @p dim bytes at @p from, picked by @p idx unless NULL, in groups of @p tile padded with zeros. */
static void cell_pack(const uint8_t *from, const uint32_t *idx, size_t m, size_t tile, size_t dim, size_t stride, uint8_t *out) {
    static const uint8_t none[CELLS_DIM_WIDE];
    for (size_t at = 0; at < m; at += tile, out += (tile + (tile & 1)) * stride) {
        const uint8_t *rows[8];
        for (size_t i = 0; i < tile; ++i) rows[i] = at + i < m ? from + (idx ? idx[at + i] : at + i) * dim : none;
        gv_cell_kernel()->pack(rows, tile, dim, stride, out);
    }
}

typedef struct {
    const GV_HNSWCells *c;
    const uint8_t *codes;
    const uint32_t *nodes; /**< Rows to assign, NULL for all. */
    size_t n;
    uint32_t *cell;        /**< Out: nearest center of each row. */
    int failed;
} CellAssign;

/** @brief Pool task: nearest center of a run of rows. */
static void cell_assign_task(void *arg, size_t t) {
    CellAssign *a = (CellAssign *)arg;
    const GV_HNSWCells *c = a->c;
    const GV_CellKernel *kern = gv_cell_kernel();
    const size_t tile = kern->queries, nc = (c->ncells + 7) & ~(size_t)7;
    const size_t to = (t + 1) * CELLS_ROW_TASK < a->n ? (t + 1) * CELLS_ROW_TASK : a->n;
    int32_t *dot = (int32_t *)gv_alloc(tile * nc * sizeof(int32_t));
    uint8_t pack[8 * CELLS_DIM_WIDE];
    if (!dot) cell_fail(&a->failed);
    for (size_t at = t * CELLS_ROW_TASK; dot && at < to; at += tile) {
        uint32_t idx[GV_CELL_MAX_QUERIES];
        size_t m = to - at < tile ? to - at : tile;
        for (size_t i = 0; i < m; ++i) idx[i] = a->nodes ? a->nodes[at + i] : (uint32_t)(at + i);
        cell_pack(a->codes, idx, m, tile, c->dim, c->stride, pack);
        kern->dots(pack, c->centers, nc, c->stride, dot);
        for (size_t i = 0; i < m; ++i) {
            const int32_t *di = dot + i * nc;
            int32_t best = INT32_MAX;
            for (size_t j = 0; j < c->ncells; ++j) {
                int32_t d = (int32_t)c->center_norm[j] - 2 * di[j];
                best = d < best ? d : best;
            }
            uint32_t j = 0;
            while ((int32_t)c->center_norm[j] - 2 * di[j] != best) ++j;
            a->cell[at + i] = j;
        }
    }
    gv_free(dot);
}

static int cell_assign(const GV_HNSWCells *c, const uint8_t *codes, const uint32_t *nodes, size_t n, uint32_t *cell) {
    CellAssign a = {.c = c, .codes = codes, .nodes = nodes, .n = n, .cell = cell};
    gv_search_pool_run((n + CELLS_ROW_TASK - 1) / CELLS_ROW_TASK, cell_assign_task, &a);
    return cell_ok(&a.failed) ? 0 : -1;
}

/** @brief Use the plain center codes @p plain. */
static void cell_set_centers(GV_HNSWCells *c, const uint8_t *plain) {
    cell_pack(plain, NULL, c->ncells, 8, c->dim, c->stride, c->centers);
    for (size_t j = 0; j < c->ncells; ++j) c->center_norm[j] = cell_norm(plain + j * c->dim, c->dim);
}

/** @brief Move each center to the mean of the sample rows filed under it; an empty one takes a random row. */
static void cell_move_centers(const GV_HNSWCells *c, const uint8_t *codes, const uint32_t *nodes, const uint32_t *cell,
                              size_t n, uint32_t *sum, uint32_t *count, uint32_t *seed, uint8_t *plain) {
    const size_t d = c->dim;
    memset(sum, 0, c->ncells * d * sizeof(uint32_t));
    memset(count, 0, c->ncells * sizeof(uint32_t));
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *row = codes + nodes[i] * d;
        uint32_t *s = sum + cell[i] * d;
        for (size_t j = 0; j < d; ++j) s[j] += row[j];
        count[cell[i]]++;
    }
    for (size_t k = 0; k < c->ncells; ++k) {
        if (count[k] == 0) {
            memcpy(plain + k * d, codes + nodes[gv_xorshift32(seed) % n] * d, d);
            continue;
        }
        for (size_t j = 0; j < d; ++j) plain[k * d + j] = (uint8_t)((sum[k * d + j] + count[k] / 2) / count[k]);
    }
}

/** @brief k-means over a sample of the short codes. */
static int cell_train(GV_HNSWCells *c, const uint8_t *codes, uint32_t *seed) {
    const size_t d = c->dim, n = c->ncells * CELLS_TRAIN_ROWS < c->n ? c->ncells * CELLS_TRAIN_ROWS : c->n;
    uint32_t *nodes = (uint32_t *)gv_alloc(n * sizeof(uint32_t)), *cell = (uint32_t *)gv_alloc(n * sizeof(uint32_t));
    uint32_t *sum = (uint32_t *)gv_alloc(c->ncells * d * sizeof(uint32_t));
    uint32_t *count = (uint32_t *)gv_alloc(c->ncells * sizeof(uint32_t));
    uint8_t *plain = (uint8_t *)gv_alloc(c->ncells * d);
    int rc = nodes && cell && sum && count && plain ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < n; ++i) {
        size_t lo = i * c->n / n, hi = (i + 1) * c->n / n;
        nodes[i] = (uint32_t)(lo + gv_xorshift32(seed) % (hi - lo));
    }
    for (size_t j = 0; rc == 0 && j < c->ncells; ++j) memcpy(plain + j * d, codes + nodes[j * n / c->ncells] * d, d);
    if (rc == 0) cell_set_centers(c, plain);
    for (size_t round = 0; rc == 0 && round < CELLS_TRAIN_ROUNDS; ++round) {
        rc = cell_assign(c, codes, nodes, n, cell);
        if (rc != 0) break;
        cell_move_centers(c, codes, nodes, cell, n, sum, count, seed, plain);
        cell_set_centers(c, plain);
    }
    gv_free(nodes);
    gv_free(cell);
    gv_free(sum);
    gv_free(count);
    gv_free(plain);
    return rc;
}

/** @brief Store every row in the slots of its nearest center. */
static int cell_file(GV_HNSWCells *c, const uint8_t *codes, const uint32_t *norm) {
    uint32_t *cell = (uint32_t *)gv_alloc(c->n * sizeof(uint32_t)), *at = (uint32_t *)gv_alloc(c->ncells * sizeof(uint32_t));
    int rc = cell && at ? cell_assign(c, codes, NULL, c->n, cell) : -1;
    for (size_t i = 0; rc == 0 && i < c->n; ++i) c->size[cell[i]]++;
    for (size_t j = 0; rc == 0 && j < c->ncells; ++j) {
        at[j] = c->off[j];
        c->off[j + 1] = c->off[j] + ((c->size[j] + 7) & ~7u);
    }
    if (rc == 0) {
        const size_t slots = c->off[c->ncells];
        c->rows = (uint8_t *)gv_aligned_alloc((slots + 8) * c->stride, 64);
        c->norm = (uint32_t *)gv_alloc((slots + 1) * sizeof(uint32_t));
        c->ids = (uint32_t *)gv_alloc((slots + 1) * sizeof(uint32_t));
        rc = c->rows && c->norm && c->ids ? 0 : -1;
        for (size_t s = 0; rc == 0 && s < slots; ++s) {
            c->norm[s] = CELLS_NO_NORM;
            c->ids[s] = 0;
        }
    }
    for (size_t i = 0; rc == 0 && i < c->n; ++i) {
        uint32_t s = at[cell[i]]++;
        c->ids[s] = (uint32_t)i;
        c->norm[s] = norm[i];
        c->slot[i] = s;
    }
    for (size_t j = 0; rc == 0 && j < c->ncells; ++j)
        cell_pack(codes, c->ids + c->off[j], c->size[j], 8, c->dim, c->stride, c->rows + c->off[j] * c->stride);
    gv_free(cell);
    gv_free(at);
    return rc;
}

/* ---- scanning ---- */

/** Nearest rows of one query so far: up to twice keep of them, cut back to keep when full. Keys are distance << 32 | slot. */
typedef struct {
    pthread_mutex_t mu;
    uint32_t limit;        /**< Distance a row must beat; also read without the lock, as a hint. */
    size_t n;
    uint64_t *key;
} CellNear;

typedef struct {
    GV_HNSWIndex *ix;
    const GV_HNSWCells *c;
    const float *queries;
    size_t nq, keep, budget;
    uint8_t *full;         /**< The index's codes of the queries. */
    uint8_t *codes;        /**< Their short codes, norms and distances to the centers. */
    uint32_t *norm;
    uint32_t *to_center;   /**< Kept only when asked for. */
    CellNear *near;
    uint64_t *keys;
    uint32_t **want;       /**< Visits chosen by each task of queries: pairs of visit, query. */
    size_t *nwant;
    uint32_t *by_visit;    /**< Queries of visit v at by_visit[start[v]..start[v + 1]). */
    size_t *start;         /**< Visit j is cell j for the queries it is among the nearest of, visit ncells + j for the others. */
    size_t per_task;       /**< Visits in one scan task. */
    size_t first;          /**< Visit that the running scan tasks count from. */
    int failed;
} CellScan;

static size_t cell_query_tasks(const CellScan *s) { return (s->nq + CELLS_QUERY_TASK - 1) / CELLS_QUERY_TASK; }

static void cell_scan_free(CellScan *s) {
    for (size_t i = 0; s->want && i < cell_query_tasks(s); ++i) gv_free(s->want[i]);
    for (size_t i = 0; s->near && i < s->nq; ++i) pthread_mutex_destroy(&s->near[i].mu);
    gv_free(s->full);
    gv_free(s->codes);
    gv_free(s->norm);
    gv_free(s->to_center);
    gv_free(s->near);
    gv_free(s->keys);
    gv_free(s->want);
    gv_free(s->nwant);
    gv_free(s->by_visit);
    gv_free(s->start);
}

static int cell_scan_init(CellScan *s, int centers) {
    const size_t nq = s->nq;
    s->full = (uint8_t *)gv_alloc(nq * s->ix->dimension);
    s->codes = (uint8_t *)gv_alloc(nq * s->c->dim);
    s->norm = (uint32_t *)gv_alloc(nq * sizeof(uint32_t));
    s->to_center = centers ? (uint32_t *)gv_alloc(nq * s->c->ncells * sizeof(uint32_t)) : NULL;
    s->near = (CellNear *)gv_calloc(nq, sizeof(CellNear));
    s->keys = (uint64_t *)gv_alloc(nq * 2 * s->keep * sizeof(uint64_t));
    s->want = (uint32_t **)gv_calloc(cell_query_tasks(s), sizeof(uint32_t *));
    s->nwant = (size_t *)gv_calloc(cell_query_tasks(s), sizeof(size_t));
    for (size_t i = 0; s->near && i < nq; ++i) {
        pthread_mutex_init(&s->near[i].mu, NULL);
        s->near[i].limit = CELLS_NO_NORM / 2;
        s->near[i].key = s->keys + 2 * i * s->keep;
    }
    return s->full && s->codes && s->norm && (s->to_center || !centers) && s->near && s->keys && s->want && s->nwant ? 0 : -1;
}

/** @brief Reorder @p a so its @p k smallest of @p n keys come first. */
static void cell_select(uint64_t *a, size_t n, size_t k) {
    size_t lo = 0, hi = n;
    while (hi - lo > 1) {
        const uint64_t pivot = a[lo + (hi - lo - 1) / 2];
        size_t i = lo, j = hi - 1;
        for (;;) {
            while (a[i] < pivot) ++i;
            while (a[j] > pivot) --j;
            if (i >= j) break;
            uint64_t tmp = a[i];
            a[i++] = a[j];
            a[j--] = tmp;
        }
        size_t cut = j + 1;
        if (k == cut) return;
        if (k < cut) hi = cut;
        else lo = cut;
    }
}

/** @brief Add @p n rows to the nearest of query @p i. */
static void cell_offer(CellScan *s, size_t i, const uint64_t *key, size_t n) {
    CellNear *b = &s->near[i];
    pthread_mutex_lock(&b->mu);
    for (size_t r = 0; r < n; ++r) {
        if ((uint32_t)(key[r] >> 32) >= b->limit) continue;
        b->key[b->n++] = key[r];
        if (b->n < 2 * s->keep) continue;
        cell_select(b->key, b->n, s->keep);
        b->n = s->keep;
        uint64_t worst = 0;
        for (size_t j = 0; j < s->keep; ++j) worst = b->key[j] > worst ? b->key[j] : worst;
        __atomic_store_n(&b->limit, (uint32_t)(worst >> 32), __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&b->mu);
}

/** @brief Largest distance of the nearest cells that together hold @p budget rows, to within one histogram bin. */
static uint32_t cell_reach(const GV_HNSWCells *c, const uint32_t *d, size_t budget) {
    uint32_t lo = UINT32_MAX, hi = 0;
    for (size_t j = 0; j < c->ncells; ++j) {
        lo = d[j] < lo ? d[j] : lo;
        hi = d[j] > hi ? d[j] : hi;
    }
    uint32_t rows[CELLS_BINS] = {0}, width = (hi - lo) / CELLS_BINS + 1;
    for (size_t j = 0; j < c->ncells; ++j) rows[(d[j] - lo) / width] += c->size[j];
    size_t sum = 0, b = 0;
    for (; b + 1 < CELLS_BINS; ++b) {
        sum += rows[b];
        if (sum >= budget) break;
    }
    return lo + (uint32_t)(b + 1) * width - 1;
}

/** @brief Pool task: code a group of queries and choose their cells. */
static void cell_choose_task(void *arg, size_t t) {
    CellScan *s = (CellScan *)arg;
    const GV_HNSWCells *c = s->c;
    const GV_CellKernel *kern = gv_cell_kernel();
    const size_t tile = kern->queries, nc = (c->ncells + 7) & ~(size_t)7, full = s->ix->dimension;
    const size_t from = t * CELLS_QUERY_TASK, to = from + CELLS_QUERY_TASK < s->nq ? from + CELLS_QUERY_TASK : s->nq;
    int32_t *dot = (int32_t *)gv_alloc(tile * nc * sizeof(int32_t));
    uint32_t *d = (uint32_t *)gv_alloc(c->ncells * sizeof(uint32_t));
    uint32_t *want = (uint32_t *)gv_alloc(2 * (to - from) * c->ncells * sizeof(uint32_t));
    float *x = (float *)gv_alloc((full + c->dim) * sizeof(float));
    uint8_t pack[8 * CELLS_DIM_WIDE];
    size_t nw = 0;
    s->want[t] = want;
    if (!dot || !d || !want || !x) {
        cell_fail(&s->failed);
        goto out;
    }
    for (size_t i = from; i < to; ++i) {
        gv_hnsw_query_code(s->ix, s->queries + i * full, s->full + i * full);
        s->norm[i] = cell_project(c, s->full + i * full, full, x, s->codes + i * c->dim);
    }
    for (size_t at = from; at < to; at += tile) {
        const size_t m = to - at < tile ? to - at : tile;
        cell_pack(s->codes + at * c->dim, NULL, m, tile, c->dim, c->stride, pack);
        kern->dots(pack, c->centers, nc, c->stride, dot);
        for (size_t i = 0; i < m; ++i) {
            const uint32_t qn = s->norm[at + i];
            for (size_t j = 0; j < c->ncells; ++j) d[j] = qn + c->center_norm[j] - 2u * (uint32_t)dot[i * nc + j];
            if (s->to_center) memcpy(s->to_center + (at + i) * c->ncells, d, c->ncells * sizeof(uint32_t));
            const uint32_t reach = s->budget >= c->n ? UINT32_MAX : cell_reach(c, d, s->budget);
            const uint32_t nearby = cell_reach(c, d, 2 * s->keep);
            for (size_t j = 0; j < c->ncells; ++j) {
                want[2 * nw] = (uint32_t)(d[j] <= nearby ? j : c->ncells + j);
                want[2 * nw + 1] = (uint32_t)(at + i);
                nw += d[j] <= reach;
            }
        }
    }
out:
    s->nwant[t] = nw;
    gv_free(dot);
    gv_free(d);
    gv_free(x);
}

/** @brief Turn the chosen visits of all queries into the queries of each visit. */
static int cell_invert(CellScan *s) {
    const size_t nv = 2 * s->c->ncells, tasks = cell_query_tasks(s);
    s->start = (size_t *)gv_calloc(nv + 2, sizeof(size_t));
    if (!s->start) return -1;
    for (size_t t = 0; t < tasks; ++t)
        for (size_t i = 0; i < s->nwant[t]; ++i) s->start[s->want[t][2 * i] + 2]++;
    for (size_t j = 2; j < nv + 2; ++j) s->start[j] += s->start[j - 1];
    s->by_visit = (uint32_t *)gv_alloc((s->start[nv + 1] + 1) * sizeof(uint32_t));
    if (!s->by_visit) return -1;
    for (size_t t = 0; t < tasks; ++t)
        for (size_t i = 0; i < s->nwant[t]; ++i) s->by_visit[s->start[s->want[t][2 * i] + 1]++] = s->want[t][2 * i + 1];
    return 0;
}

/** @brief Measure the rows of cell @p j against the @p m queries @p qs; @p pack holds their packed tiles. */
static void cell_scan_one(CellScan *s, size_t j, const uint32_t *qs, size_t m, uint8_t *pack) {
    const GV_HNSWCells *c = s->c;
    const GV_CellKernel *kern = gv_cell_kernel();
    const size_t tile = kern->queries, bytes = (tile + (tile & 1)) * c->stride;
    int32_t dot[GV_CELL_MAX_QUERIES * CELLS_BLOCK];
    uint32_t d[CELLS_BLOCK];
    uint64_t hit[CELLS_BLOCK];
    cell_pack(s->codes, qs, m, tile, c->dim, c->stride, pack);
    for (size_t at = c->off[j]; at < c->off[j + 1]; at += CELLS_BLOCK) {
        const size_t nr = c->off[j + 1] - at < CELLS_BLOCK ? c->off[j + 1] - at : CELLS_BLOCK;
        const uint32_t *rn = c->norm + at;
        for (size_t t = 0; t * tile < m; ++t) {
            kern->dots(pack + t * bytes, c->rows + at * c->stride, nr, c->stride, dot);
            for (size_t i = 0; i < tile && t * tile + i < m; ++i) {
                const uint32_t q = qs[t * tile + i], qn = s->norm[q];
                const uint32_t limit = __atomic_load_n(&s->near[q].limit, __ATOMIC_RELAXED);
                const int32_t *di = dot + i * nr;
                uint32_t low = UINT32_MAX;
                for (size_t r = 0; r < nr; ++r) {
                    d[r] = qn + rn[r] - 2u * (uint32_t)di[r];
                    low = d[r] < low ? d[r] : low;
                }
                if (low >= limit) continue;
                size_t n = 0;
                for (size_t r = 0; r < nr; ++r) {
                    hit[n] = (uint64_t)d[r] << 32 | (uint32_t)(at + r);
                    n += d[r] < limit;
                }
                cell_offer(s, q, hit, n);
            }
        }
    }
}

/** @brief Pool task: make a run of visits. */
static void cell_scan_task(void *arg, size_t t) {
    CellScan *s = (CellScan *)arg;
    const size_t tile = gv_cell_kernel()->queries, nc = s->c->ncells, from = s->first + t * s->per_task;
    const size_t to = from + s->per_task < s->first + nc ? from + s->per_task : s->first + nc;
    size_t most = 0;
    for (size_t v = from; v < to; ++v)
        if (s->start[v + 1] - s->start[v] > most) most = s->start[v + 1] - s->start[v];
    if (most == 0) return;
    uint8_t *pack = (uint8_t *)gv_aligned_alloc((most / tile + 1) * (tile + (tile & 1)) * s->c->stride, 64);
    if (!pack) {
        cell_fail(&s->failed);
        return;
    }
    for (size_t v = from; v < to; ++v)
        if (s->start[v + 1] > s->start[v])
            cell_scan_one(s, v - s->first, s->by_visit + s->start[v], s->start[v + 1] - s->start[v], pack);
    gv_aligned_free(pack);
}

/** @brief Scan the nearest cells of every query, leaving its keep nearest rows, in no order, at the front of its keys. */
static int cell_scan(CellScan *s) {
    gv_search_pool_run(cell_query_tasks(s), cell_choose_task, s);
    if (!cell_ok(&s->failed) || cell_invert(s) != 0) return -1;
    const size_t lanes = (size_t)gv_get_cpu_count();
    s->per_task = s->c->ncells / (lanes * 8) + 1;
    for (s->first = 0; s->first < 2 * s->c->ncells; s->first += s->c->ncells)
        gv_search_pool_run((s->c->ncells + s->per_task - 1) / s->per_task, cell_scan_task, s);
    for (size_t i = 0; i < s->nq; ++i) {
        if (s->near[i].n <= s->keep) continue;
        cell_select(s->near[i].key, s->near[i].n, s->keep);
        s->near[i].n = s->keep;
    }
    return cell_ok(&s->failed) ? 0 : -1;
}

/* ---- matching the recall of a walk ---- */

typedef struct {
    const CellScan *s;
    uint32_t *need;        /**< Per query and true neighbour: rows scanned once its cell is done. */
    uint32_t *rank;        /**< Likewise: its rank among projected distances. */
    uint32_t *hits;        /**< Per class and ef: true neighbours a walk found. */
    uint32_t *cell_of;     /**< Cell of each node. */
    int failed;
} CellTune;

static int cell_u64_cmp(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int cell_u32_cmp(const void *a, const void *b) {
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/** @brief Pool task: one query's true neighbours, what a scan needs to reach them, and what walks find. */
static void cell_tune_task(void *arg, size_t i) {
    CellTune *t = (CellTune *)arg;
    const CellScan *s = t->s;
    const GV_HNSWCells *c = s->c;
    GV_HNSWIndex *ix = s->ix;
    const size_t deep = cells_k[CELLS_K - 1], got = s->near[i].n, walks = i < CELLS_SAMPLE_DEEP ? CELLS_K : 1;
    const float *v = s->queries + i * ix->dimension;
    uint64_t *key = s->near[i].key, *order = (uint64_t *)gv_alloc(c->ncells * sizeof(uint64_t));
    uint32_t *before = (uint32_t *)gv_alloc(c->ncells * sizeof(uint32_t));
    GV_HNSWPair *best = (GV_HNSWPair *)gv_alloc((got + deep) * sizeof(GV_HNSWPair));
    GV_SearchResult *res = (GV_SearchResult *)gv_calloc(CELLS_K * CELLS_EF * deep, sizeof(GV_SearchResult));
    int found[CELLS_K][CELLS_EF];
    if (!order || !before || !best || !res) {
        cell_fail(&t->failed);
        goto out;
    }
    for (size_t kc = 0; kc < walks; ++kc) {
        for (size_t e = 0; e < CELLS_EF; ++e) {
            found[kc][e] = gv_hnsw_search_ids(ix, v, ix->dimension, cells_k[kc], cells_ef[kc][e], ix->distance_type, NULL,
                                              res + (kc * CELLS_EF + e) * deep);
            if (found[kc][e] < 0) cell_fail(&t->failed);
        }
    }
    if (!cell_ok(&t->failed)) goto out;
    qsort(key, got, sizeof(uint64_t), cell_u64_cmp);
    size_t n = 0;
    for (size_t j = 0; j < got; ++j) {
        uint32_t id = c->ids[(uint32_t)key[j]];
        if (!ix->nodes[id].deleted) best[n++].id = id;
    }
    const GV_SearchResult *widest = res + ((walks - 1) * CELLS_EF + CELLS_EF - 1) * deep;
    const size_t scanned = n;
    for (int r = 0; r < found[walks - 1][CELLS_EF - 1]; ++r) {
        size_t node = gv_hnsw_node_of(ix, widest[r].id), j = 0;
        while (j < scanned && best[j].id != node) ++j;
        if (j == scanned && node < c->n) best[n++].id = node;
    }
    gv_hnsw_rescore(ix, v, best, n);
    for (size_t j = 0; j < c->ncells; ++j) order[j] = (uint64_t)s->to_center[i * c->ncells + j] << 32 | j;
    qsort(order, c->ncells, sizeof(uint64_t), cell_u64_cmp);
    uint32_t rows = 0;
    for (size_t j = 0; j < c->ncells; ++j) before[(uint32_t)order[j]] = rows += c->size[(uint32_t)order[j]];
    for (size_t j = 0; j < deep && j < n; ++j) {
        size_t r = 0;
        while (r < got && c->ids[(uint32_t)key[r]] != best[j].id) ++r;
        t->need[i * deep + j] = before[t->cell_of[best[j].id]];
        t->rank[i * deep + j] = r < got ? (uint32_t)r + 1 : UINT32_MAX;
    }
    for (size_t kc = 0; kc < walks; ++kc) {
        for (size_t e = 0; e < CELLS_EF; ++e) {
            const GV_SearchResult *w = res + (kc * CELLS_EF + e) * deep;
            uint32_t hit = 0;
            for (int r = 0; r < found[kc][e]; ++r)
                for (size_t j = 0; j < cells_k[kc] && j < n; ++j) hit += ix->nodes[best[j].id].vector_index == w[r].id;
            __atomic_fetch_add(&t->hits[kc * CELLS_EF + e], hit, __ATOMIC_RELAXED);
        }
    }
out:
    gv_free(order);
    gv_free(before);
    gv_free(best);
    gv_free(res);
}

/** @brief Collect the first @p k of each of @p m rows of @p from, sorted; returns how many. */
static size_t cell_gather(const uint32_t *from, size_t m, size_t k, uint32_t *out) {
    size_t n = 0;
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < k; ++j) out[n++] = from[i * cells_k[CELLS_K - 1] + j];
    qsort(out, n, sizeof(uint32_t), cell_u32_cmp);
    return n;
}

/** @brief Measure on recent queries how many rows a scan must read and keep to find what a walk finds. */
static int cell_tune(GV_HNSWIndex *ix, GV_HNSWCells *c) {
    GV_HNSWSeen *seen = __atomic_load_n(&ix->cells_seen, __ATOMIC_ACQUIRE);
    const size_t dim = ix->dimension, deep = cells_k[CELLS_K - 1];
    size_t m = 0;
    float *queries = (float *)gv_alloc(CELLS_SAMPLE * dim * sizeof(float));
    if (seen && queries) {
        pthread_mutex_lock(&seen->mu);
        m = seen->total < CELLS_SAMPLE ? seen->total : CELLS_SAMPLE;
        memcpy(queries, seen->v, m * dim * sizeof(float));
        pthread_mutex_unlock(&seen->mu);
    }
    CellScan s = {.ix = ix, .c = c, .queries = queries, .nq = m, .keep = CELLS_KEEP_MAX, .budget = SIZE_MAX};
    uint32_t hits[CELLS_K * CELLS_EF] = {0};
    CellTune t = {.s = &s, .hits = hits};
    t.need = (uint32_t *)gv_calloc((m + 1) * deep, sizeof(uint32_t));
    t.rank = (uint32_t *)gv_calloc((m + 1) * deep, sizeof(uint32_t));
    t.cell_of = (uint32_t *)gv_alloc(c->n * sizeof(uint32_t));
    uint32_t *sorted = (uint32_t *)gv_alloc((m + 1) * deep * sizeof(uint32_t));
    int rc = m >= CELLS_SAMPLE_DEEP && t.need && t.rank && t.cell_of && sorted && cell_scan_init(&s, 1) == 0 ? cell_scan(&s) : -1;
    if (rc == 0) {
        for (size_t j = 0; j < c->ncells; ++j)
            for (size_t i = 0; i < c->size[j]; ++i) t.cell_of[c->ids[c->off[j] + i]] = (uint32_t)j;
        gv_search_pool_run(m, cell_tune_task, &t);
        rc = cell_ok(&t.failed) ? 0 : -1;
    }
    for (size_t kc = 0; rc == 0 && kc < CELLS_K; ++kc) {
        const size_t rows = kc > 0 && m > CELLS_SAMPLE_DEEP ? CELLS_SAMPLE_DEEP : m;
        size_t n = cell_gather(t.rank, rows, cells_k[kc], sorted);
        uint32_t rank = sorted[n - 1 - (size_t)((double)n * CELLS_KEEP_LOSS)];
        c->keep[kc] = rank <= CELLS_KEEP_MAX ? rank + rank / 4 + cells_k[kc] : 0;
        n = cell_gather(t.need, rows, cells_k[kc], sorted);
        for (size_t e = 0; e < CELLS_EF; ++e) {
            size_t hit = hits[kc * CELLS_EF + e] < n ? hits[kc * CELLS_EF + e] : n;
            size_t want = sorted[n - 1 - (size_t)((double)(n - hit) * CELLS_MISS_SHARE)];
            c->budget[kc][e] = e > 0 && want < c->budget[kc][e - 1] ? c->budget[kc][e - 1] : want;
        }
    }
    cell_scan_free(&s);
    gv_free(queries);
    gv_free(t.need);
    gv_free(t.rank);
    gv_free(t.cell_of);
    gv_free(sorted);
    return rc;
}

static size_t cells_count_for(size_t n) { return (size_t)(CELLS_PER_ROOT * sqrt((double)n)); }

/** @brief Cluster the nodes of @p ix; NULL on failure. Shared access. */
static GV_HNSWCells *cells_build(GV_HNSWIndex *ix) {
    GV_HNSWCells *c = (GV_HNSWCells *)gv_calloc(1, sizeof(*c));
    if (!c) return NULL;
    uint32_t seed = 0x9e3779b1u;
    const size_t full = ix->dimension;
    c->n = ix->count;
    c->ncells = cells_count_for(c->n);
    c->dim = full <= CELLS_DIM ? full : full <= CELLS_WIDE_FROM ? CELLS_DIM : CELLS_DIM_WIDE;
    c->stride = (c->dim + 31) & ~(size_t)31;
    c->centers = (uint8_t *)gv_aligned_alloc(((c->ncells + 7) & ~(size_t)7) * c->stride, 64);
    c->center_norm = (uint32_t *)gv_alloc(c->ncells * sizeof(uint32_t));
    c->off = (uint32_t *)gv_calloc(c->ncells + 1, sizeof(uint32_t));
    c->size = (uint32_t *)gv_calloc(c->ncells, sizeof(uint32_t));
    c->slot = (uint32_t *)gv_alloc(c->n * sizeof(uint32_t));
    CellProject p = {.ix = ix, .c = c, .n = c->n, .codes = (uint8_t *)gv_alloc(c->n * c->dim),
                     .norm = (uint32_t *)gv_alloc(c->n * sizeof(uint32_t))};
    int rc = c->centers && c->center_norm && c->off && c->size && c->slot && p.codes && p.norm ? 0 : -1;
    if (rc == 0 && c->dim < full) rc = cell_axes(ix, c, &seed);
    if (rc == 0) gv_search_pool_run((c->n + CELLS_ROW_TASK - 1) / CELLS_ROW_TASK, cell_project_task, &p);
    if (rc == 0 && !cell_ok(&p.failed)) rc = -1;
    if (rc == 0) rc = cell_train(c, p.codes, &seed);
    if (rc == 0) rc = cell_file(c, p.codes, p.norm);
    gv_free(p.codes);
    gv_free(p.norm);
    if (rc == 0) rc = cell_tune(ix, c);
    if (rc == 0 && !gv_pf_damaged(ix->pf)) return c;
    cells_release(c);
    return NULL;
}

/** @brief Cost of clustering @p n rows. */
static size_t cells_build_cost(size_t n) {
    const size_t nc = cells_count_for(n), sample = nc * CELLS_TRAIN_ROWS < n ? nc * CELLS_TRAIN_ROWS : n;
    size_t walks = 0;
    for (size_t e = 0; e < CELLS_EF; ++e) walks += CELLS_SAMPLE * cells_ef[0][e] + CELLS_SAMPLE_DEEP * cells_ef[1][e];
    return (2 * CELLS_AXES_ROUNDS * CELLS_AXES_ROWS + n) * CELLS_PROJECT_COST + nc * (sample * CELLS_TRAIN_ROUNDS + n) +
           CELLS_SAMPLE * n + walks * CELLS_WALK_PER_EF * CELLS_WALK_COST;
}

/** @brief Rows of @p ix that @p c does not hold. */
static size_t cells_outside(const GV_HNSWIndex *ix, const GV_HNSWCells *c) { return ix->count - c->n + c->nloose; }

/**
 * @brief Clusters to scan for a batch, or NULL. They are built, and built again once rows were added or changed, when
 *        batches have spent as much without them as a build costs.
 */
static const GV_HNSWCells *cells_get(GV_HNSWIndex *ix, const float *queries, size_t nq, size_t walk) {
    GV_HNSWCells *c = __atomic_load_n(&ix->cells, __ATOMIC_ACQUIRE);
    const size_t waste = c ? nq * cells_outside(ix, c) * CELLS_OUTSIDE_COST : walk;
    if (waste == 0) return c;
    cells_note(ix, queries, nq);
    if (__atomic_add_fetch(&ix->cells_credit, waste < walk ? waste : walk, __ATOMIC_RELAXED) < cells_build_cost(ix->count)) return c;
    int idle = 0;
    if (!__atomic_compare_exchange_n(&ix->cells_busy, &idle, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return c;
    if (__atomic_load_n(&ix->cells_credit, __ATOMIC_RELAXED) >= cells_build_cost(ix->count)) {
        GV_HNSWCells *fresh = cells_build(ix);
        if (fresh) {
            fresh->older = __atomic_load_n(&ix->cells, __ATOMIC_RELAXED);
            __atomic_store_n(&ix->cells, fresh, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&ix->cells_credit, 0, __ATOMIC_RELAXED);
    }
    c = __atomic_load_n(&ix->cells, __ATOMIC_ACQUIRE);
    __atomic_store_n(&ix->cells_busy, 0, __ATOMIC_RELEASE);
    return c;
}

/** @brief Rows to scan for the recall of a walk with class @p kc of k and @p ef. */
static size_t cells_budget(const GV_HNSWCells *c, size_t kc, size_t ef) {
    const size_t *efs = cells_ef[kc], *rows = c->budget[kc];
    if (ef <= efs[0]) return rows[0];
    for (size_t e = 1; e < CELLS_EF; ++e) {
        if (ef > efs[e]) continue;
        double at = log((double)ef / (double)efs[e - 1]) / log((double)efs[e] / (double)efs[e - 1]);
        return rows[e - 1] + (size_t)(at * (double)(rows[e] - rows[e - 1]));
    }
    return (size_t)((double)rows[CELLS_EF - 1] * (double)ef / (double)efs[CELLS_EF - 1]);
}

/* ---- answering ---- */

typedef struct {
    CellScan *s;
    size_t k;
    GV_SearchResult *out;
    int *counts;
} CellAnswer;

#define CELLS_GROUP 32u

/** Nearest rows of one query on full codes: a max-heap. */
typedef struct {
    GV_HNSWPair *p;
    size_t n, cap;
} CellBest;

static void cell_best_push(CellBest *b, float d, size_t id) {
    size_t i;
    if (b->n < b->cap) {
        for (i = b->n++; i > 0 && b->p[(i - 1) / 2].d < d; i = (i - 1) / 2) b->p[i] = b->p[(i - 1) / 2];
    } else {
        if (d >= b->p[0].d) return;
        for (i = 0;;) {
            size_t c = 2 * i + 1;
            if (c >= b->n) break;
            if (c + 1 < b->n && b->p[c + 1].d > b->p[c].d) ++c;
            if (b->p[c].d <= d) break;
            b->p[i] = b->p[c];
            i = c;
        }
    }
    b->p[i] = (GV_HNSWPair){.d = d, .id = id};
}

/** @brief Measure @p n nodes on full codes. */
static void cell_best_group(const GV_HNSWIndex *ix, const uint8_t *q, const uint32_t *ids, size_t n, CellBest *b) {
    const uint8_t *codes[CELLS_GROUP];
    float d[CELLS_GROUP];
    for (size_t j = 0; j < n; ++j) codes[j] = gv_hnsw_node_code(ix, ids[j]);
    ix->sq_int(q, ix->sq_step2, codes, n, ix->dimension, d);
    for (size_t j = 0; j < n; ++j) cell_best_push(b, d[j], ids[j]);
}

/** @brief Measure row number @p at of query @p i's candidates: kept slots, then loose nodes, then nodes after the cells. */
static uint32_t cell_candidate(const CellScan *s, size_t i, size_t at) {
    const GV_HNSWCells *c = s->c;
    if (at < s->near[i].n) return c->ids[(uint32_t)s->near[i].key[at]];
    at -= s->near[i].n;
    return at < c->nloose ? c->loose[at] : (uint32_t)(c->n + at - c->nloose);
}

/** @brief Pool task: turn the kept rows of a group of queries into answers. */
static void cell_answer_task(void *arg, size_t t) {
    CellAnswer *a = (CellAnswer *)arg;
    CellScan *s = a->s;
    const GV_HNSWIndex *ix = s->ix;
    const size_t dim = ix->dimension;
    CellBest b = {.cap = a->k + a->k / 2 + 10};
    b.p = (GV_HNSWPair *)gv_alloc(b.cap * sizeof(GV_HNSWPair));
    if (!b.p) {
        cell_fail(&s->failed);
        return;
    }
    for (size_t i = t * CELLS_QUERY_TASK; i < (t + 1) * CELLS_QUERY_TASK && i < s->nq; ++i) {
        const size_t total = s->near[i].n + cells_outside(ix, s->c);
        uint32_t ids[CELLS_GROUP];
        size_t n = 0;
        b.n = 0;
        for (size_t j = 0; j < total; ++j) {
            if (j + CELLS_GROUP < total) {
                const uint8_t *ahead = ix->sq + cell_candidate(s, i, j + CELLS_GROUP) * dim;
                for (size_t o = 0; o < dim; o += 64) __builtin_prefetch(ahead + o, 0, 3);
            }
            uint32_t id = cell_candidate(s, i, j);
            if (ix->nodes[id].deleted) continue;
            ids[n++] = id;
            if (n < CELLS_GROUP) continue;
            cell_best_group(ix, s->full + i * dim, ids, n, &b);
            n = 0;
        }
        if (n > 0) cell_best_group(ix, s->full + i * dim, ids, n, &b);
        for (size_t j = 0; j < b.n; ++j) {
            const char *v = (const char *)ix->nodes[b.p[j].id].vec;
            for (size_t o = 0; o < dim * sizeof(float); o += 64) __builtin_prefetch(v + o, 0, 3);
        }
        gv_hnsw_rescore(ix, s->queries + i * dim, b.p, b.n);
        const size_t found = b.n < a->k ? b.n : a->k;
        for (size_t j = 0; j < found; ++j) {
            a->out[i * a->k + j].id = ix->nodes[b.p[j].id].vector_index;
            a->out[i * a->k + j].distance = gv_hnsw_reported(ix, b.p[j].d);
        }
        a->counts[i] = (int)found;
    }
    gv_free(b.p);
}

/** @brief 1 when scanning @p budget rows for each of @p nq queries costs less than walking the graph. */
static int cells_win(const GV_HNSWIndex *ix, const GV_HNSWCells *c, size_t nq, size_t budget, size_t walk) {
    if (budget >= c->n) return 0;
    const double n = (double)c->n, each = (double)budget + (double)c->ncells + CELLS_QUERY_COST +
                                          (double)cells_outside(ix, c) * CELLS_OUTSIDE_COST;
    const double touched = n * (1.0 - pow(1.0 - (double)budget / n, (double)nq));
    return (double)nq * each + touched * CELLS_ROW_COST < (double)walk;
}

int gv_hnsw_search_batch_ids(void *index_ptr, const float *queries, size_t nq, size_t k, size_t ef,
                             GV_DistanceType metric, GV_SearchResult *out, int *counts) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index_ptr;
    if (!ix || !queries || !out || !counts) return -1;
    if (ix->count < CELLS_MIN_ROWS || ix->count >= CELLS_NO_ROW / 2 || ix->dimension > CELLS_MAX_DIM || ix->bulk || nq < 2 ||
        nq > UINT32_MAX || k == 0 || k > cells_k[CELLS_K - 1] || metric != ix->distance_type ||
        !__atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE) || !(ix->sq_step2 > 0.0f))
        return 1;
    if (ef == 0) ef = gv_search_override_ef();
    if (ef == 0) ef = __atomic_load_n(&ix->efSearch, __ATOMIC_RELAXED);
    if (ef < k) ef = k;
    const size_t walk = nq * ef * CELLS_WALK_PER_EF * CELLS_WALK_COST;
    const GV_HNSWCells *c = cells_get(ix, queries, nq, walk);
    if (!c) return 1;
    size_t kc = 0;
    while (k > cells_k[kc]) ++kc;
    const size_t budget = cells_budget(c, kc, ef);
    if (c->keep[kc] == 0 || !cells_win(ix, c, nq, budget, walk)) return 1;
    CellScan s = {.ix = ix, .c = c, .queries = queries, .nq = nq, .keep = c->keep[kc], .budget = budget};
    CellAnswer a = {.s = &s, .k = k, .out = out, .counts = counts};
    int rc = cell_scan_init(&s, 0) == 0 ? cell_scan(&s) : -1;
    if (rc == 0) {
        gv_search_pool_run(cell_query_tasks(&s), cell_answer_task, &a);
        gv_search_work_add(nq * (k + k / 2 + 10), nq * (budget + s.keep + cells_outside(ix, c)));
        if (!cell_ok(&s.failed) || gv_pf_damaged(ix->pf)) rc = -1;
    }
    cell_scan_free(&s);
    return rc;
}
