/**
 * @file ivf_parallel.c
 * @brief Coarse centroid training for large lists on the shared worker pool.
 */

#include "index/ivf_parallel.h"

#include <math.h>
#include <string.h>

#include "core/memory.h"
#include "index/ivf_base.h"
#include "storage/db_index_ops.h"

#define IVF_PAR_MIN_NLIST 128u
#define IVF_PAR_BLOCK     1024u
#define IVF_PAR_SMALL_BLOCK 16u
#define IVF_PAR_SUB_ITERS 6u

typedef struct {
    const float *data;
    size_t count;
    size_t dim;
    const float *centroids;
    size_t nlist;
    int *assign;
    size_t block;
} AssignJob;

static void assign_task(void *ctx, size_t t)
{
    const AssignJob *j = (const AssignJob *)ctx;
    size_t lo = t * j->block, n = j->count - lo < j->block ? j->count - lo : j->block;
    ivf_assign_to_list(j->data + lo * j->dim, n, j->dim, j->centroids, j->nlist, j->assign + lo);
}

void ivf_assign_parallel(const float *data, size_t count, size_t dim, const float *centroids, size_t nlist,
                         int *assign)
{
    AssignJob job = { data, count, dim, centroids, nlist, assign, count < IVF_PAR_BLOCK ? IVF_PAR_SMALL_BLOCK : IVF_PAR_BLOCK };
    gv_search_pool_run((count + job.block - 1) / job.block, assign_task, &job);
}

static _Thread_local GV_IVFBatch *t_batch = NULL;

void ivf_set_batch(GV_IVFBatch *batch) { t_batch = batch; }

int ivf_batch_list(const float *vec, const float *centroids, size_t nlist, size_t dim, int use_cosine, size_t *list)
{
    GV_IVFBatch *b = t_batch;
    if (b == NULL || b->dim != dim || nlist == 0) return 0;
    if (b->centroids == NULL) {
        for (size_t i = 0; use_cosine && i < b->count; ++i) ivf_normalize(b->rows + i * dim, dim);
        ivf_assign_parallel(b->rows, b->count, dim, centroids, nlist, b->lists);
        b->centroids = centroids;
    }
    if (b->centroids != centroids) return 0;
    for (size_t i = b->next; i < b->count; ++i) {
        if (memcmp(b->rows + i * dim, vec, dim * sizeof(float)) != 0) continue;
        *list = (size_t)b->lists[i];
        b->next = i + 1;
        return 1;
    }
    return 0;
}

/** @brief Counting sort of the row numbers by list; start gets nlist + 1 offsets into order. */
static void group_rows(const int *assign, size_t count, size_t nlist, size_t *start, size_t *order)
{
    memset(start, 0, (nlist + 1) * sizeof(*start));
    for (size_t i = 0; i < count; ++i) start[(size_t)assign[i] + 1]++;
    for (size_t c = 0; c < nlist; ++c) start[c + 1] += start[c];
    for (size_t i = 0; i < count; ++i) order[start[assign[i]]++] = i;
    for (size_t c = nlist; c > 0; --c) start[c] = start[c - 1];
    start[0] = 0;
}

typedef struct {
    const float *data;
    size_t dim;
    const size_t *start;
    const size_t *order;
    const size_t *first;
    float *centroids;
    int failed;
} GroupJob;

/** @brief Cluster the rows of one coarse list into its share of the final centroids. */
static void sub_cluster_task(void *ctx, size_t c)
{
    GroupJob *j = (GroupJob *)ctx;
    size_t n = j->start[c + 1] - j->start[c], k = j->first[c + 1] - j->first[c], dim = j->dim;
    if (k == 0) return;
    float *rows = (float *)gv_alloc(n * dim * sizeof(float));
    int ok = rows != NULL;
    for (size_t i = 0; ok && i < n; ++i) {
        memcpy(rows + i * dim, j->data + j->order[j->start[c] + i] * dim, dim * sizeof(float));
    }
    ok = ok && ivf_train_centroids(rows, n, dim, k, IVF_PAR_SUB_ITERS, j->centroids + j->first[c] * dim) == 0;
    if (!ok) __atomic_store_n(&j->failed, 1, __ATOMIC_RELAXED);
    gv_free(rows);
}

/** @brief Move one centroid to the mean of its rows; an empty list keeps its centroid. */
static void mean_task(void *ctx, size_t c)
{
    GroupJob *j = (GroupJob *)ctx;
    size_t n = j->start[c + 1] - j->start[c];
    if (n == 0) return;
    float *out = j->centroids + c * j->dim, part[256];
    for (size_t d = 0; d < j->dim; d += 256) {
        size_t w = j->dim - d < 256 ? j->dim - d : 256;
        memset(part, 0, sizeof(part));
        for (size_t i = 0; i < n; ++i) {
            const float *row = j->data + j->order[j->start[c] + i] * j->dim + d;
            for (size_t x = 0; x < w; ++x) part[x] += row[x];
        }
        for (size_t x = 0; x < w; ++x) out[d + x] = part[x] / (float)n;
    }
}

/** @brief Share @p nlist centroids between the coarse lists by size, at least one row for each centroid. */
static void share_centroids(const size_t *start, size_t coarse, size_t count, size_t nlist, size_t *first)
{
    size_t given = 0;
    first[0] = 0;
    for (size_t c = 0; c < coarse; ++c) {
        size_t n = start[c + 1] - start[c];
        size_t k = (size_t)((double)nlist * (double)n / (double)count);
        if (k == 0 && n > 0) k = 1;
        if (k > nlist - given) k = nlist - given;
        first[c + 1] = k;
        given += k;
    }
    while (given < nlist) {
        size_t best = 0;
        double most = -1.0;
        for (size_t c = 0; c < coarse; ++c) {
            size_t n = start[c + 1] - start[c], k = first[c + 1];
            double load = (double)n / (double)(k + 1);
            if (k < n && load > most) {
                most = load;
                best = c;
            }
        }
        first[best + 1]++;
        given++;
    }
    for (size_t c = 0; c < coarse; ++c) first[c + 1] += first[c];
}

int ivf_train_centroids_parallel(const float *data, size_t count, size_t dim, size_t nlist, size_t iters,
                                 float *out_centroids)
{
    if (nlist < IVF_PAR_MIN_NLIST || count < nlist * 4) {
        return ivf_train_centroids(data, count, dim, nlist, iters, out_centroids);
    }
    if (!data || !out_centroids || dim == 0) return -1;
    size_t coarse = (size_t)sqrt((double)nlist), sample = coarse * 64 < count ? coarse * 64 : count, bytes;
    if (ivf_mul3_size(coarse + sample, dim, sizeof(float), &bytes) != 0) return -1;
    float *tmp = (float *)gv_alloc(bytes);
    int *assign = (int *)gv_alloc(count * 2 * sizeof(int));
    size_t *start = (size_t *)gv_alloc((nlist + 1) * 2 * sizeof(size_t));
    size_t *order = (size_t *)gv_alloc(count * sizeof(size_t));
    int rc = tmp && assign && start && order ? 0 : -1;
    if (rc == 0) {
        float *rows = tmp + coarse * dim;
        for (size_t i = 0; i < sample; ++i) {
            memcpy(rows + i * dim, data + (size_t)((double)i * (double)count / (double)sample) * dim, dim * sizeof(float));
        }
        rc = ivf_train_centroids(rows, sample, dim, coarse, IVF_PAR_SUB_ITERS, tmp);
    }
    if (rc == 0) {
        size_t *first = start + nlist + 1;
        ivf_assign_parallel(data, count, dim, tmp, coarse, assign);
        group_rows(assign, count, coarse, start, order);
        share_centroids(start, coarse, count, nlist, first);
        GroupJob job = { data, dim, start, order, first, out_centroids, 0 };
        gv_search_pool_run(coarse, sub_cluster_task, &job);
        rc = job.failed ? -1 : 0;
    }
    int *prev = assign ? assign + count : NULL;
    for (size_t it = 0; it < iters && rc == 0; ++it) {
        ivf_assign_parallel(data, count, dim, out_centroids, nlist, assign);
        size_t changed = 0;
        for (size_t i = 0; i < count; ++i) changed += it == 0 || assign[i] != prev[i];
        if (changed < count / 50) break;
        memcpy(prev, assign, count * sizeof(int));
        group_rows(assign, count, nlist, start, order);
        GroupJob job = { data, dim, start, order, NULL, out_centroids, 0 };
        gv_search_pool_run(nlist, mean_task, &job);
    }
    gv_free(tmp);
    gv_free(assign);
    gv_free(start);
    gv_free(order);
    return rc;
}
