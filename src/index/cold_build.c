/**
 * @file cold_build.c
 * @brief Builds an immutable cold segment from a row stream in bounded memory.
 */

#include "cold_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "core/compat.h"
#include "core/io_batch.h"
#include "core/memory.h"
#include "core/utils.h"
#include "index/ivf_base.h"

#define BUILD_CHUNK_ROWS   1024
#define BUILD_TRAIN_ITERS  8
#define BUILD_ASSIGN_BEAM  4
#define BUILD_SPLIT_SAMPLE 128
#define BUILD_SPLIT_STEPS  4
#define BUILD_SPLIT_BATCH  256
#define BUILD_MAX_STRETCH  4
#define BUILD_BATCH_BYTES  ((size_t)128 << 20)
#define BUILD_IDS_PER_RUN  65536
#define BUILD_MAX_THREADS  64
#define BUILD_DOCS_BYTES   ((size_t)1 << 20)
#define BUILD_INVERT_BYTES ((size_t)256 << 20)

typedef struct {
    int (*fn)(void *arg, size_t i);
    void *arg;
    size_t n;
    atomic_size_t next;
    atomic_int failed;
} ParallelJob;

static void *parallel_main(void *p) {
    ParallelJob *j = (ParallelJob *)p;
    size_t i;
    while (!atomic_load_explicit(&j->failed, memory_order_relaxed) &&
           (i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->n) {
        if (j->fn(j->arg, i) != 0) atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
    }
    return NULL;
}

int gv_cold_parallel(size_t threads, size_t n, int (*fn)(void *arg, size_t i), void *arg) {
    ParallelJob j = {.fn = fn, .arg = arg, .n = n};
    pthread_t t[BUILD_MAX_THREADS];
    size_t started = 0;
    if (threads > n) threads = n;
    if (threads > BUILD_MAX_THREADS) threads = BUILD_MAX_THREADS;
    while (started + 1 < threads && pthread_create(&t[started], NULL, parallel_main, &j) == 0) started++;
    parallel_main(&j);
    for (size_t i = 0; i < started; i++) pthread_join(t[i], NULL);
    return atomic_load(&j.failed) ? -1 : 0;
}

/** One stream of parts being uploaded. */
typedef struct {
    uint8_t *buf;
    size_t used;
    size_t cap;
    uint32_t part;
    uint32_t tag;
} PartStream;

typedef struct {
    const ColdBuildSpec *spec;
    ColdCodec codec;
    ColdBuilt *out;
    size_t dim;
    size_t row_bytes;
    size_t rows;
    size_t rows_cap;
    uint64_t *ids;
    FILE *spool;
    char *spool_path;
    float *sample;
    size_t sample_rows;
    size_t sample_cap;
    float *centers;
    size_t ngroups;
    size_t *group_first;
    float *centroids;
    size_t nlist;
    uint32_t *assign;
    size_t *list_first;
    uint64_t *order;
    PartStream codes;
    PartStream vecs;
    PartStream docs;
    FILE *rec_spool;
    char *rec_path;
    uint64_t *rec_off;
    uint32_t *rec_len;
    FILE *slot_spool;
    char *slot_path;
    size_t slot_bytes;
    size_t rows_per_list;
    ColdInverter *inverter;
    uint32_t row;
    ColdOut doc_block;
    uint32_t doc_rows;
    ColdOut doc_table;
    ColdOut info;
    ColdOut info_table;
    uint32_t *group_lists;
    double spread_sum;
} Build;

/** @brief Upload the buffered part, if any; 0 or -1. */
static int stream_flush(Build *b, PartStream *s) {
    if (s->used == 0) return 0;
    char *key = b->spec->alive(b->spec->arg) == 0 ? gv_cold_part_key(b->spec->prefix, b->out->id, s->part | s->tag) : NULL;
    int rc = key ? object_store_put(b->spec->store, key, s->buf, s->used) : -1;
    gv_free(key);
    s->used = 0;
    s->part++;
    b->out->parts[s->tag == 0 ? 0 : s->tag == COLD_PART_VECTORS ? 1 : 2] = s->part;
    return rc == 0 ? 0 : -1;
}

/** @brief Append a block that will not straddle two parts; its address goes to *@p at. 0 or -1. */
static int stream_add(Build *b, PartStream *s, const void *data, size_t len, ColdAddr *at) {
    if (len > COLD_MAX_BLOCK) return -1;
    if (s->used && s->used + len > COLD_PART_BYTES && stream_flush(b, s) != 0) return -1;
    if (s->used + len > s->cap) {
        size_t cap = s->cap ? s->cap * 2 : (size_t)1 << 20;
        while (cap < s->used + len) cap *= 2;
        uint8_t *nb = (uint8_t *)gv_realloc(s->buf, cap);
        if (!nb) return -1;
        s->buf = nb;
        s->cap = cap;
    }
    memcpy(s->buf + s->used, data, len);
    *at = (ColdAddr){s->part | s->tag, (uint32_t)s->used, (uint32_t)len};
    s->used += len;
    return 0;
}

int gv_cold_spool_open(const char *tmp_dir, FILE **f, char **path) {
    ColdId id;
    *f = NULL;
    *path = gv_cold_id_new(&id) == 0 ? gv_cold_key(tmp_dir, id, ".cold-build") : NULL;
    if (*path) *f = fopen(*path, "w+b");
    return *f ? 0 : -1;
}

void gv_cold_spool_close(FILE *f, char *path) {
    if (f) fclose(f);
    if (path) remove(path);
    gv_free(path);
}

/** @brief Spool the records of @p n new rows; the files only exist once a row has one. 0 or -1. */
static int build_spool_records(Build *b, const ColdOut *rec, const uint32_t *len, size_t n, uint64_t *at) {
    if (rec->failed) return -1;
    for (size_t i = 0; i < n; i++) {
        b->rec_len[b->rows + i] = len[i];
        b->rec_off[b->rows + i] = *at;
        *at += len[i];
    }
    if (rec->len == 0) return 0;
    if (!b->rec_spool && gv_cold_spool_open(b->spec->tmp_dir, &b->rec_spool, &b->rec_path) != 0) return -1;
    return fwrite(rec->buf, 1, rec->len, b->rec_spool) == rec->len ? 0 : -1;
}

/** @brief Offer @p n rows to the reservoir sample. */
static void build_sample(Build *b, const float *v, size_t n, uint64_t *rng) {
    for (size_t i = 0; i < n; i++) {
        size_t slot = b->rows + i;
        if (slot >= b->sample_cap) {
            *rng = gv_mix64(*rng + 1);
            slot = (size_t)(*rng % (b->rows + i + 1));
            if (slot >= b->sample_cap) continue;
        } else {
            b->sample_rows = slot + 1;
        }
        memcpy(b->sample + slot * b->dim, v + i * b->dim, b->row_bytes);
    }
}

/** @brief Copy the source into the spool, collecting ids and a training sample; 0 or -1. */
static int build_spool(Build *b) {
    size_t cap = BUILD_CHUNK_ROWS;
    float *chunk = (float *)gv_alloc(cap * b->row_bytes);
    int rc = chunk ? 0 : -1;
    b->sample_cap = ((size_t)256 << 20) / b->row_bytes;
    if (b->sample_cap > 131072) b->sample_cap = 131072;
    size_t sample_alloc = 0;
    uint64_t rng = 1, rec_at = 0;
    ColdOut rec = {0};
    uint32_t len[BUILD_CHUNK_ROWS];
    while (rc == 0) {
        if (b->rows + cap > b->rows_cap) {
            size_t nc = b->rows_cap ? b->rows_cap * 2 : cap * 4;
            uint64_t *ni = (uint64_t *)gv_realloc(b->ids, nc * sizeof(*ni));
            if (ni) b->ids = ni;
            uint64_t *no = ni ? (uint64_t *)gv_realloc(b->rec_off, nc * sizeof(*no)) : NULL;
            if (no) b->rec_off = no;
            uint32_t *nl = no ? (uint32_t *)gv_realloc(b->rec_len, nc * sizeof(*nl)) : NULL;
            if (!nl) { rc = -1; break; }
            b->rec_len = nl;
            b->rows_cap = nc;
        }
        size_t want = b->rows + cap < b->sample_cap ? b->rows + cap : b->sample_cap;
        if (want > sample_alloc) {
            sample_alloc = want * 2 < b->sample_cap ? want * 2 : b->sample_cap;
            float *ns = (float *)gv_realloc(b->sample, sample_alloc * b->row_bytes);
            if (!ns) { rc = -1; break; }
            b->sample = ns;
        }
        long n = b->spec->next(b->spec->arg, cap, b->ids + b->rows, chunk, (rec.len = 0, &rec), len);
        if (n == 0) break;
        if (n < 0 || (size_t)n > cap || build_spool_records(b, &rec, len, (size_t)n, &rec_at) != 0) { rc = -1; break; }
        for (size_t i = 0; rc == 0 && i < (size_t)n; i++) {
            if (!gv_cold_row_fits(chunk + i * b->dim, b->dim)) rc = -1;
        }
        if (rc != 0 || fwrite(chunk, b->row_bytes, (size_t)n, b->spool) != (size_t)n) { rc = -1; break; }
        if (b->spec->metric == GV_DISTANCE_COSINE) {
            for (long i = 0; i < n; i++) ivf_normalize(chunk + (size_t)i * b->dim, b->dim);
        }
        build_sample(b, chunk, (size_t)n, &rng);
        b->rows += (size_t)n;
        if (b->rows >= UINT32_MAX) rc = -1;
    }
    gv_free(chunk);
    gv_free(rec.buf);
    if (rc == 0 && (fflush(b->spool) != 0 || (b->rec_spool && fflush(b->rec_spool) != 0))) rc = -1;
    return rc;
}

typedef struct {
    Build *b;
    size_t *first;
    uint32_t *member;
    size_t *k;
} GroupTrain;

/** @brief Train the lists of group @p g on its share of the sample. */
static int train_group(void *arg, size_t g) {
    GroupTrain *t = (GroupTrain *)arg;
    Build *b = t->b;
    size_t n = t->first[g + 1] - t->first[g], k = t->k[g];
    float *out = b->centroids + b->group_first[g] * b->dim;
    if (n == 0) {
        memcpy(out, b->centers + g * b->dim, b->row_bytes);
        return 0;
    }
    float *rows = (float *)gv_alloc(n * b->row_bytes);
    if (!rows) return -1;
    for (size_t i = 0; i < n; i++)
        memcpy(rows + i * b->dim, b->sample + (size_t)t->member[t->first[g] + i] * b->dim, b->row_bytes);
    int rc = ivf_train_centroids(rows, n, b->dim, k, BUILD_TRAIN_ITERS, out);
    gv_free(rows);
    return rc;
}

typedef struct {
    Build *b;
    uint32_t *group;
} SampleAssign;

/** @brief Nearest group of one block of sample rows. */
static int assign_sample(void *arg, size_t block) {
    SampleAssign *a = (SampleAssign *)arg;
    Build *b = a->b;
    size_t end = (block + 1) * 256 < b->sample_rows ? (block + 1) * 256 : b->sample_rows;
    for (size_t i = block * 256; i < end; i++)
        a->group[i] = (uint32_t)ivf_nearest_centroid(b->sample + i * b->dim, b->centers, b->ngroups, b->dim);
    return 0;
}

/** @brief Two-level k-means on the sample: group centers, then lists inside each group; 0 or -1. */
static int build_train(Build *b) {
    b->rows_per_list = b->spec->rows_per_list ? b->spec->rows_per_list : gv_cold_auto_rows(b->rows);
    size_t want = (b->rows + b->rows_per_list - 1) / b->rows_per_list;
    if (want > b->sample_rows / 2) want = b->sample_rows / 2;
    if (want == 0) want = 1;
    b->ngroups = (size_t)lround(sqrt((double)want));
    if (b->ngroups == 0) b->ngroups = 1;
    b->centers = (float *)gv_alloc(b->ngroups * b->row_bytes);
    b->group_first = (size_t *)gv_calloc(b->ngroups + 1, sizeof(size_t));
    size_t *first = (size_t *)gv_calloc(b->ngroups + 2, sizeof(size_t));
    size_t *k = (size_t *)gv_calloc(b->ngroups, sizeof(size_t));
    uint32_t *group = (uint32_t *)gv_alloc(b->sample_rows * sizeof(uint32_t));
    uint32_t *member = (uint32_t *)gv_alloc(b->sample_rows * sizeof(uint32_t));
    int rc = -1;
    if (!b->centers || !b->group_first || !first || !k || !group || !member) goto out;
    size_t top = b->ngroups * 256 < b->sample_rows ? b->ngroups * 256 : b->sample_rows;
    if (ivf_train_centroids(b->sample, top, b->dim, b->ngroups, BUILD_TRAIN_ITERS, b->centers) != 0) goto out;
    gv_cold_round_f16(b->centers, b->ngroups, b->dim);

    SampleAssign sa = {b, group};
    if (gv_cold_parallel(b->spec->threads, (b->sample_rows + 255) / 256, assign_sample, &sa) != 0) goto out;
    for (size_t i = 0; i < b->sample_rows; i++) first[group[i] + 2]++;
    for (size_t g = 0; g < b->ngroups; g++) {
        size_t n = first[g + 2];
        k[g] = (size_t)lround((double)n * (double)want / (double)b->sample_rows);
        if (k[g] == 0) k[g] = 1;
        b->group_first[g + 1] = b->group_first[g] + k[g];
        first[g + 2] += first[g + 1];
    }
    for (size_t i = 0; i < b->sample_rows; i++) member[first[group[i] + 1]++] = (uint32_t)i;
    b->nlist = b->group_first[b->ngroups];
    b->centroids = (float *)gv_alloc(b->nlist * b->row_bytes);
    if (!b->centroids) goto out;
    GroupTrain t = {b, first, member, k};
    if (gv_cold_parallel(b->spec->threads, b->ngroups, train_group, &t) != 0) goto out;
    gv_cold_round_f16(b->centroids, b->nlist, b->dim);
    rc = 0;
out:
    gv_free(first);
    gv_free(k);
    gv_free(group);
    gv_free(member);
    return rc;
}

/** @brief Do @p n reads, none of which may come up short; 0 or -1. */
static int read_full(GV_IoRead *io, size_t n) {
    int rc = gv_io_read_batch(io, n);
    for (size_t i = 0; rc == 0 && i < n; i++) if (io[i].res != (long long)io[i].len) rc = -1;
    return rc;
}

/** @brief Read @p n spooled rows starting at @p row into @p out; 0 or -1. */
static int spool_read(const Build *b, size_t row, size_t n, float *out) {
    GV_IoRead r = {.fd = fileno(b->spool), .buf = out, .len = n * b->row_bytes, .off = (uint64_t)row * b->row_bytes};
    return read_full(&r, 1);
}

/** @brief Pick the list of every row in one spool chunk. */
static int assign_chunk(void *arg, size_t chunk) {
    Build *b = (Build *)arg;
    size_t row = chunk * BUILD_CHUNK_ROWS;
    size_t n = b->rows - row < BUILD_CHUNK_ROWS ? b->rows - row : BUILD_CHUNK_ROWS;
    float *v = (float *)gv_alloc(n * b->row_bytes);
    if (!v || spool_read(b, row, n, v) != 0) {
        gv_free(v);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        if (b->assign[row + i] == UINT32_MAX) continue;
        float *x = v + i * b->dim;
        if (b->spec->metric == GV_DISTANCE_COSINE) ivf_normalize(x, b->dim);
        size_t nearby[BUILD_ASSIGN_BEAM];
        size_t m = ivf_select_probes(x, b->centers, b->ngroups, b->dim, BUILD_ASSIGN_BEAM, nearby);
        float best = INFINITY;
        for (size_t j = 0; j < m; j++) {
            size_t f = b->group_first[nearby[j]], cnt = b->group_first[nearby[j] + 1] - f;
            size_t l = f + ivf_nearest_centroid(x, b->centroids + f * b->dim, cnt, b->dim);
            float d = gv_l2sq_raw(x, b->centroids + l * b->dim, b->dim);
            if (d < best) {
                best = d;
                b->assign[row + i] = (uint32_t)l;
            }
        }
    }
    gv_free(v);
    return 0;
}

typedef struct {
    uint64_t id;
    uint64_t row;
} IdRow;

static int cmp_id_row(const void *a, const void *b) {
    const IdRow *x = (const IdRow *)a, *y = (const IdRow *)b;
    if (x->id != y->id) return x->id < y->id ? -1 : 1;
    return (x->row > y->row) - (x->row < y->row);
}

/** @brief Mark all but the last row of every id as skipped and record the sorted ids; 0 or -1. */
static int build_dedupe(Build *b) {
    IdRow *s = (IdRow *)gv_alloc(b->rows * sizeof(*s));
    b->out->ids = (uint64_t *)gv_alloc(b->rows * sizeof(uint64_t));
    b->assign = (uint32_t *)gv_calloc(b->rows, sizeof(uint32_t));
    if (!s || !b->out->ids || !b->assign) {
        gv_free(s);
        return -1;
    }
    for (size_t i = 0; i < b->rows; i++) s[i] = (IdRow){b->ids[i], i};
    qsort(s, b->rows, sizeof(*s), cmp_id_row);
    size_t n = 0;
    for (size_t i = 0; i < b->rows; i++) {
        if (i + 1 < b->rows && s[i + 1].id == s[i].id) b->assign[s[i].row] = UINT32_MAX;
        else b->out->ids[n++] = s[i].id;
    }
    b->out->rows = n;
    gv_free(s);
    return 0;
}

/** @brief Counting sort of the kept rows by list; 0 or -1. */
static int build_order(Build *b) {
    b->list_first = (size_t *)gv_calloc(b->nlist + 2, sizeof(size_t));
    b->order = (uint64_t *)gv_alloc(b->out->rows * sizeof(uint64_t));
    if (!b->list_first || !b->order) return -1;
    for (size_t i = 0; i < b->rows; i++) {
        if (b->assign[i] != UINT32_MAX) b->list_first[b->assign[i] + 2]++;
    }
    for (size_t l = 0; l < b->nlist; l++) b->list_first[l + 2] += b->list_first[l + 1];
    for (size_t i = 0; i < b->rows; i++) {
        if (b->assign[i] != UINT32_MAX) b->order[b->list_first[b->assign[i] + 1]++] = i;
    }
    return 0;
}

/** Oversized lists being split. */
typedef struct {
    Build *b;
    size_t *first;      /**< First new list of each old one, plus the new count. */
    float *centroids;
} SplitJob;

/** @brief Read rows @p order[0..n) of the spool as the index compares them; 0 or -1. */
static int read_rows(const Build *b, const uint64_t *order, size_t step, size_t n, float *out) {
    GV_IoRead *io = (GV_IoRead *)gv_calloc(n + 1, sizeof(*io));
    if (!io) return -1;
    for (size_t i = 0; i < n; i++) {
        io[i] = (GV_IoRead){.fd = fileno(b->spool), .buf = out + i * b->dim, .len = b->row_bytes, .off = order[i * step] * b->row_bytes};
    }
    int rc = read_full(io, n);
    for (size_t i = 0; rc == 0 && b->spec->metric == GV_DISTANCE_COSINE && i < n; i++) ivf_normalize(out + i * b->dim, b->dim);
    gv_free(io);
    return rc;
}

/** A row and its place along the direction being cut. */
typedef struct {
    float at;
    uint32_t row;
} SplitRow;

static int cmp_split(const void *a, const void *b) {
    float x = ((const SplitRow *)a)->at, y = ((const SplitRow *)b)->at;
    return (x > y) - (x < y);
}

/** @brief Cut rows @p r of @p v into @p k equal parts, each across the direction it varies most in, and average them. */
static void split_rows(const float *v, SplitRow *r, size_t n, size_t k, size_t dim, float *dir, float *out) {
    float *next = dir + dim;
    memset(out, 0, dim * sizeof(float));
    for (size_t i = 0; i < n; i++) for (size_t j = 0; j < dim; j++) out[j] += v[(size_t)r[i].row * dim + j];
    for (size_t j = 0; j < dim; j++) out[j] /= (float)n;
    if (k == 1) return;
    for (size_t j = 0; j < dim; j++) dir[j] = v[(size_t)r[0].row * dim + j] - out[j];
    for (int step = 0; step <= BUILD_SPLIT_STEPS; step++) {
        float norm = 0.0f, top = 0.0f;
        for (size_t j = 0; j < dim; j++) top = fmaxf(top, fabsf(dir[j]));
        for (size_t j = 0; j < dim && top > 0.0f; j++) dir[j] /= top;
        for (size_t j = 0; j < dim; j++) norm += dir[j] * dir[j];
        norm = norm > 0.0f ? 1.0f / sqrtf(norm) : 0.0f;
        for (size_t j = 0; j < dim; j++) dir[j] *= norm;
        memset(next, 0, dim * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            const float *x = v + (size_t)r[i].row * dim;
            float dot = 0.0f;
            for (size_t j = 0; j < dim; j++) dot += (x[j] - out[j]) * dir[j];
            r[i].at = dot;
            for (size_t j = 0; j < dim; j++) next[j] += dot * (x[j] - out[j]);
        }
        if (step < BUILD_SPLIT_STEPS) memcpy(dir, next, dim * sizeof(float));
    }
    qsort(r, n, sizeof(*r), cmp_split);
    size_t left = k / 2, cut = n * left / k;
    split_rows(v, r, cut, left, dim, dir, out);
    split_rows(v, r + cut, n - cut, k - left, dim, dir, out + left * dim);
}

/** @brief Give list @p l its new centroids, and its rows their new lists when it is split. */
static int split_list(void *arg, size_t l) {
    SplitJob *j = (SplitJob *)arg;
    Build *b = j->b;
    const uint64_t *order = b->order + b->list_first[l];
    size_t n = b->list_first[l + 1] - b->list_first[l], first = j->first[l], k = j->first[l + 1] - first;
    float *out = j->centroids + first * b->dim;
    if (k == 1) {
        memcpy(out, b->centroids + l * b->dim, b->row_bytes);
        for (size_t i = 0; i < n; i++) b->assign[order[i]] = (uint32_t)first;
        return 0;
    }
    size_t step = n / (k * BUILD_SPLIT_SAMPLE) + 1, m = n / step;
    float *v = (float *)gv_alloc(((m > BUILD_SPLIT_BATCH ? m : BUILD_SPLIT_BATCH) + 2) * b->row_bytes);
    SplitRow *r = (SplitRow *)gv_alloc(m * sizeof(*r));
    int rc = v && r ? read_rows(b, order, step, m, v) : -1;
    for (size_t i = 0; rc == 0 && i < m; i++) r[i].row = (uint32_t)i;
    if (rc == 0) split_rows(v, r, m, k, b->dim, v + m * b->dim, out);
    gv_free(r);
    if (rc == 0) gv_cold_round_f16(out, k, b->dim);
    for (size_t at = 0; rc == 0 && at < n; at += BUILD_SPLIT_BATCH) {
        size_t c = n - at < BUILD_SPLIT_BATCH ? n - at : BUILD_SPLIT_BATCH;
        rc = read_rows(b, order + at, 1, c, v);
        for (size_t i = 0; rc == 0 && i < c; i++)
            b->assign[order[at + i]] = (uint32_t)(first + (size_t)ivf_nearest_centroid(v + i * b->dim, out, k, b->dim));
    }
    gv_free(v);
    return rc;
}

/** @brief Reorder the @p n vectors at @p v so that each follows its nearest predecessor; their old positions go to @p from. 0 or -1. */
static int chain_order(float *v, size_t n, size_t dim, uint32_t *from) {
    float *old = (float *)gv_alloc((n + 1) * dim * sizeof(float));
    if (!old) return -1;
    memcpy(old, v, n * dim * sizeof(float));
    for (size_t i = 0; i < n; i++) from[i] = (uint32_t)i;
    for (size_t i = 1; i < n; i++) {
        size_t best = i;
        float least = INFINITY;
        for (size_t j = i; j < n; j++) {
            float d = gv_l2sq_raw(old + (size_t)from[i - 1] * dim, old + (size_t)from[j] * dim, dim);
            if (d < least) {
                least = d;
                best = j;
            }
        }
        uint32_t t = from[i];
        from[i] = from[best];
        from[best] = t;
    }
    for (size_t i = 0; i < n; i++) memcpy(v + i * dim, old + (size_t)from[i] * dim, dim * sizeof(float));
    gv_free(old);
    return 0;
}

/** @brief Put groups, and lists within a group, next to near ones, so that a query's reads join up; 0 or -1. */
static int build_chain(Build *b) {
    uint32_t *from = (uint32_t *)gv_alloc((b->ngroups + b->nlist + 1) * sizeof(*from)), *lists = from ? from + b->ngroups : NULL;
    uint32_t *moved = (uint32_t *)gv_alloc((b->nlist + 1) * sizeof(*moved));
    size_t *first = (size_t *)gv_calloc(b->ngroups + 1, sizeof(size_t)), at = 0;
    float *cent = (float *)gv_alloc((b->nlist + 1) * b->row_bytes);
    int rc = from && moved && first && cent ? chain_order(b->centers, b->ngroups, b->dim, from) : -1;
    for (size_t g = 0; rc == 0 && g < b->ngroups; g++) {
        size_t start = b->group_first[from[g]], n = b->group_first[from[g] + 1] - start;
        memcpy(cent + at * b->dim, b->centroids + start * b->dim, n * b->row_bytes);
        rc = chain_order(cent + at * b->dim, n, b->dim, lists);
        for (size_t i = 0; rc == 0 && i < n; i++) moved[start + lists[i]] = (uint32_t)(at + i);
        first[g + 1] = at += n;
    }
    if (rc == 0) {
        for (size_t i = 0; i < b->rows; i++) if (b->assign[i] != UINT32_MAX) b->assign[i] = moved[b->assign[i]];
        float *cents = b->centroids;
        size_t *firsts = b->group_first;
        b->centroids = cent;
        b->group_first = first;
        cent = cents;
        first = firsts;
    }
    gv_free(from);
    gv_free(moved);
    gv_free(first);
    gv_free(cent);
    return rc;
}

/** @brief Split groups with many more lists than most, renumbering the lists; 0 or -1. */
static int build_regroup(Build *b) {
    size_t target = (size_t)lround(sqrt((double)b->nlist)), n = 0, at = 0, most = 0;
    size_t *lists = (size_t *)gv_alloc((b->ngroups + 1) * sizeof(size_t));
    if (!lists) return -1;
    for (size_t g = 0; g < b->ngroups; g++) {
        size_t have = b->group_first[g + 1] - b->group_first[g];
        lists[g] = have > target + target / 2 ? (have + target - 1) / target : 1;
        n += lists[g];
        if (have > most) most = have;
    }
    float *centers = (float *)gv_alloc((n + 2) * b->row_bytes), *cent = (float *)gv_alloc(b->nlist * b->row_bytes);
    size_t *first = (size_t *)gv_calloc(n + 1, sizeof(size_t));
    uint32_t *moved = (uint32_t *)gv_alloc(b->nlist * sizeof(uint32_t)), *home = (uint32_t *)gv_alloc((most + 1) * sizeof(uint32_t));
    SplitRow *r = (SplitRow *)gv_alloc((most + 1) * sizeof(*r));
    int rc = centers && cent && first && moved && home && r ? 0 : -1;
    n = 0;
    for (size_t g = 0; rc == 0 && g < b->ngroups; g++) {
        const float *v = b->centroids + b->group_first[g] * b->dim;
        size_t have = b->group_first[g + 1] - b->group_first[g], k = lists[g];
        float *out = centers + n * b->dim;
        if (k == 1) memcpy(out, b->centers + g * b->dim, b->row_bytes);
        else {
            for (size_t i = 0; i < have; i++) r[i].row = (uint32_t)i;
            float *dir = (float *)gv_alloc(2 * b->row_bytes);
            if (dir) split_rows(v, r, have, k, b->dim, dir, out);
            else rc = -1;
            gv_free(dir);
            gv_cold_round_f16(out, k, b->dim);
        }
        for (size_t i = 0; rc == 0 && i < have; i++) home[i] = (uint32_t)ivf_nearest_centroid(v + i * b->dim, out, k, b->dim);
        for (size_t j = 0; rc == 0 && j < k; j++) {
            for (size_t i = 0; i < have; i++) {
                if (home[i] != j) continue;
                memcpy(cent + at * b->dim, v + i * b->dim, b->row_bytes);
                moved[b->group_first[g] + i] = (uint32_t)at++;
            }
            first[++n] = at;
        }
    }
    for (size_t i = 0; rc == 0 && i < b->rows; i++) if (b->assign[i] != UINT32_MAX) b->assign[i] = moved[b->assign[i]];
    if (rc == 0) {
        gv_free(b->centers);
        gv_free(b->centroids);
        gv_free(b->group_first);
        b->centers = centers;
        b->centroids = cent;
        b->group_first = first;
        b->ngroups = n;
        centers = cent = NULL;
        first = NULL;
    }
    gv_free(lists);
    gv_free(centers);
    gv_free(cent);
    gv_free(first);
    gv_free(moved);
    gv_free(home);
    gv_free(r);
    return rc;
}

/** @brief Split lists much longer than the target by clustering their rows, and order the rows again; 0 or -1. */
static int build_split(Build *b) {
    size_t target = b->rows_per_list, extra = 0;
    SplitJob j = {.b = b, .first = (size_t *)gv_calloc(b->nlist + 1, sizeof(size_t))};
    if (!j.first) return -1;
    for (size_t l = 0; l < b->nlist; l++) {
        size_t n = b->list_first[l + 1] - b->list_first[l], k = n > target + target / 2 ? (n + target - 1) / target : 1;
        j.first[l + 1] = j.first[l] + k;
        extra += k - 1;
    }
    j.centroids = extra ? (float *)gv_alloc(j.first[b->nlist] * b->row_bytes) : NULL;
    int rc = extra && !j.centroids ? -1 : 0;
    if (rc == 0 && extra) {
        rc = gv_cold_parallel(b->spec->threads, b->nlist, split_list, &j);
        for (size_t g = 0; g <= b->ngroups; g++) b->group_first[g] = j.first[b->group_first[g]];
        b->nlist = j.first[b->nlist];
        gv_free(b->centroids);
        b->centroids = j.centroids;
        gv_free(b->list_first);
        gv_free(b->order);
        b->list_first = NULL;
        b->order = NULL;
        if (rc == 0) rc = build_regroup(b);
        if (rc == 0) rc = build_chain(b);
        if (rc == 0) rc = build_order(b);
    }
    gv_free(j.first);
    return rc;
}

/** A list, or a slice of an oversized one, being encoded. */
typedef struct {
    size_t list;
    size_t group;
    size_t first;
    size_t rows;
    float *vecs;
    uint8_t *codes;
    uint8_t *slots;
    uint8_t *recs;
    float spread;
    float spread_sd;
} Piece;

typedef struct {
    Build *b;
    Piece *pieces;
} EncodeJob;

static void piece_free(Piece *p) {
    gv_free(p->vecs);
    gv_free(p->codes);
    gv_free(p->slots);
    gv_free(p->recs);
    p->vecs = NULL;
    p->codes = p->slots = p->recs = NULL;
}

/** @brief Read the records of @p p's rows, back to back; 0 or -1. */
static int read_records(const Build *b, Piece *p) {
    size_t bytes = 0;
    for (size_t i = 0; i < p->rows; i++) bytes += b->rec_len[b->order[p->first + i]];
    p->recs = (uint8_t *)gv_alloc(bytes + 1);
    GV_IoRead *io = (GV_IoRead *)gv_calloc(p->rows, sizeof(*io));
    size_t at = 0, n = 0;
    int rc = p->recs && io ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < p->rows; i++) {
        uint64_t row = b->order[p->first + i];
        if (!b->rec_len[row]) continue;
        io[n++] = (GV_IoRead){.fd = fileno(b->rec_spool), .buf = p->recs + at, .len = b->rec_len[row], .off = b->rec_off[row]};
        at += b->rec_len[row];
    }
    if (rc == 0) rc = read_full(io, n);
    gv_free(io);
    return rc;
}

/** @brief Gather and encode one piece. */
static int encode_piece(void *arg, size_t at) {
    EncodeJob *job = (EncodeJob *)arg;
    Build *b = job->b;
    Piece *p = &job->pieces[at];
    size_t dim = b->dim, bits = b->codec.bits, size = gv_cold_codes_size(p->rows, bits);
    int cosine = b->spec->metric == GV_DISTANCE_COSINE;
    p->vecs = (float *)gv_alloc(p->rows * b->row_bytes);
    p->codes = (uint8_t *)gv_alloc(size);
    p->slots = b->slot_spool ? (uint8_t *)gv_alloc(p->rows * b->slot_bytes) : NULL;
    float *tmp = (float *)gv_alloc((2 * dim + 3 * bits) * sizeof(float));
    GV_IoRead *io = (GV_IoRead *)gv_calloc(p->rows, sizeof(*io));
    int rc = p->vecs && p->codes && (p->slots || !b->slot_spool) && tmp && io ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < p->rows; i++) {
        io[i] = (GV_IoRead){.fd = fileno(b->spool), .buf = p->vecs + i * dim, .len = b->row_bytes,
                            .off = b->order[p->first + i] * b->row_bytes};
    }
    if (rc == 0) rc = read_full(io, p->rows);
    if (rc == 0 && b->rec_spool) rc = read_records(b, p);
    const float *center = b->centroids + p->list * dim, *wide_center = b->centers + p->group * dim;
    float *res = tmp, *rot = tmp + dim, *rot_center = rot + bits, *rot_wide = rot_center + bits, *wide = rot_wide + bits;
    if (rc == 0) gv_cold_rotate(&b->codec, center, rot_center);
    if (rc == 0 && p->slots) gv_cold_rotate(&b->codec, wide_center, rot_wide);
    ColdCodes col;
    if (rc == 0) gv_cold_codes_map(&col, p->codes, p->rows);
    double sum = 0.0, sum2 = 0.0;
    for (size_t i = 0; rc == 0 && i < p->rows; i++) {
        const float *v = p->vecs + i * dim;
        gv_put_u64(p->codes + i * 8, b->ids[b->order[p->first + i]]);
        gv_put_u32(p->codes + (col.vec_crc - p->codes) + i * 4, gv_cold_crc(v, b->row_bytes));
        memcpy(res, v, b->row_bytes);
        if (cosine) ivf_normalize(res, dim);
        float norm = 0.0f, spread = 0.0f, add, scale;
        for (size_t j = 0; j < dim; j++) {
            norm += res[j] * res[j];
            wide[j] = res[j] - wide_center[j];
            res[j] -= center[j];
            spread += res[j] * res[j];
        }
        sum += spread;
        sum2 += (double)spread * spread;
        gv_cold_rotate(&b->codec, res, rot);
        gv_cold_encode(&b->codec, rot, rot_center, p->codes + (col.codes - p->codes) + i * (bits / 8), &add, &scale);
        if (b->spec->metric == GV_DISTANCE_DOT_PRODUCT) add -= norm;
        if (!isfinite(add) || !isfinite(scale)) rc = -1;
        memcpy(p->codes + (col.add - p->codes) + i * 4, &add, 4);
        memcpy(p->codes + (col.scale - p->codes) + i * 4, &scale, 4);
        if (!p->slots) continue;
        uint8_t *slot = p->slots + i * b->slot_bytes;
        gv_cold_rotate(&b->codec, wide, rot);
        float less = b->spec->metric == GV_DISTANCE_DOT_PRODUCT ? norm : 0.0f;
        gv_cold_encode(&b->codec, rot, rot_wide, slot + COLD_SLOT_HEAD, &add, &scale);
        gv_cold_encode_fine(&b->codec, rot, rot_wide, less, slot + COLD_SLOT_HEAD + bits / 8);
        add -= less;
        memcpy(slot, col.ids + i * 8, 8);
        memcpy(slot + 8, &add, 4);
        memcpy(slot + 12, &scale, 4);
        memcpy(slot + 16, col.vec_crc + i * 4, 4);
    }
    p->spread = (float)(sum / (double)p->rows);
    p->spread_sd = (float)sqrt(fmax(0.0, sum2 / (double)p->rows - (double)p->spread * p->spread));
    if (rc == 0) gv_put_u32(p->codes + size - 4, gv_cold_crc(p->codes, size - 4));
    gv_free(io);
    gv_free(tmp);
    return rc;
}

/** @brief Split every list into pieces no longer than @p limit rows; NULL on failure. */
static Piece *build_pieces(const Build *b, size_t limit, size_t *count, size_t *group_pieces) {
    size_t n = 0;
    for (size_t l = 0; l < b->nlist; l++) n += (b->list_first[l + 1] - b->list_first[l] + limit - 1) / limit;
    Piece *p = (Piece *)gv_calloc(n ? n : 1, sizeof(*p));
    if (!p) return NULL;
    n = 0;
    for (size_t g = 0; g < b->ngroups; g++) {
        for (size_t l = b->group_first[g]; l < b->group_first[g + 1]; l++) {
            for (size_t r = b->list_first[l]; r < b->list_first[l + 1]; r += limit) {
                size_t left = b->list_first[l + 1] - r;
                p[n++] = (Piece){.list = l, .group = g, .first = r, .rows = left < limit ? left : limit};
            }
        }
        group_pieces[g] = n;
    }
    *count = n;
    return p;
}

/** @brief ColdSink into the document stream. */
static int build_sink(void *arg, const void *data, size_t len, ColdAddr *at) {
    Build *b = (Build *)arg;
    return stream_add(b, &b->docs, data, len, at);
}

/** @brief Add @p o to the document stream and append its address to @p table; 0 or -1. */
static int docs_flush(Build *b, ColdOut *o, ColdOut *table) {
    if (o->len == 0) return o->failed ? -1 : 0;
    ColdAddr at;
    if (o->failed || stream_add(b, &b->docs, o->buf, o->len, &at) != 0) return -1;
    cold_out_addr(table, at);
    o->len = 0;
    return 0;
}

/** @brief Close the current block of stored records; 0 or -1. */
static int records_flush(Build *b) {
    if (b->doc_rows == 0) return 0;
    cold_out_u32(&b->doc_block, gv_cold_crc(b->doc_block.buf, b->doc_block.len));
    cold_out_u32(&b->doc_table, b->doc_rows);
    b->doc_rows = 0;
    return docs_flush(b, &b->doc_block, &b->doc_table);
}

/** @brief End a block of COLD_INFO_ROWS ids and vector checksums with its own checksum. */
static void info_seal(ColdOut *info) {
    cold_out_u32(info, info->failed ? 0 : gv_cold_crc(info->buf + info->len - COLD_INFO_ROWS * 12, COLD_INFO_ROWS * 12));
}

/** @brief Store and index the records of one piece, and its rows' ids and vector checksums; 0 or -1. */
static int emit_records(Build *b, const Piece *p) {
    ColdCodes col;
    gv_cold_codes_map(&col, p->codes, p->rows);
    const uint8_t *rec = p->recs;
    for (size_t i = 0; i < p->rows; i++, b->row++) {
        uint32_t len = b->rec_len[b->order[p->first + i]];
        cold_out_varint(&b->doc_block, len);
        cold_out_bytes(&b->doc_block, rec, len);
        b->doc_rows++;
        if (b->doc_block.len >= BUILD_DOCS_BYTES && records_flush(b) != 0) return -1;
        if (gv_cold_inverter_add(b->inverter, b->row, rec, len) != 0) return -1;
        rec += len;
        cold_out_bytes(&b->info, col.ids + i * 8, 8);
        cold_out_bytes(&b->info, col.vec_crc + i * 4, 4);
        if (b->row % COLD_INFO_ROWS != COLD_INFO_ROWS - 1) continue;
        info_seal(&b->info);
        if (b->info.len == (size_t)COLD_INFO_CHUNK * COLD_INFO_BYTES && docs_flush(b, &b->info, &b->info_table) != 0) return -1;
    }
    return b->info.failed || b->doc_block.failed ? -1 : 0;
}

/** @brief ColdSlotSource read callback over the slot spool. */
static int read_slots(void *arg, const uint32_t *rows, size_t n, uint8_t *out) {
    Build *b = (Build *)arg;
    GV_IoRead *io = (GV_IoRead *)gv_calloc(n + 1, sizeof(*io));
    if (!io) return -1;
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (m && rows[i] == rows[i - 1] + 1) io[m - 1].len += b->slot_bytes;
        else io[m++] = (GV_IoRead){.fd = fileno(b->slot_spool), .buf = out + i * b->slot_bytes, .len = b->slot_bytes,
                                   .off = (uint64_t)rows[i] * b->slot_bytes};
    }
    int rc = read_full(io, m);
    gv_free(io);
    return rc;
}

/** @brief Pad and write what emit_records() left open, then the indexes and their directory; 0 or -1. */
static int build_aux(Build *b, const ColdList *lists, ColdRoot *root) {
    uint32_t tail = b->row % COLD_INFO_ROWS;
    if (tail) {
        uint8_t *pad = cold_out(&b->info, (COLD_INFO_ROWS - tail) * 12);
        if (!pad) return -1;
        memset(pad, 0, (COLD_INFO_ROWS - tail) * 12);
        info_seal(&b->info);
    }
    ColdAddr docs = {0, 0, 0};
    if (docs_flush(b, &b->info, &b->info_table) != 0 || records_flush(b) != 0 || b->doc_table.failed) return -1;
    cold_out_u32(&b->doc_table, gv_cold_crc(b->doc_table.buf, b->doc_table.len));
    if (b->doc_table.failed || b->info_table.failed || stream_add(b, &b->docs, b->doc_table.buf, b->doc_table.len, &docs) != 0)
        return -1;
    uint32_t n = (uint32_t)(b->info_table.len / COLD_ADDR_BYTES);
    ColdAddr *info = (ColdAddr *)gv_alloc((n + 1) * sizeof(*info));
    if (!info) return -1;
    ColdIn in = {b->info_table.buf, b->info_table.buf + b->info_table.len, 0};
    for (uint32_t i = 0; i < n; i++) info[i] = cold_in_addr(&in);
    ColdOut dir = {0};
    gv_cold_aux_begin(&dir, b->row, lists, root->nlist, (float)(b->spread_sum / (double)b->row), b->group_lists,
                      root->ngroups, info, n, docs);
    ColdSlotSource slots = {b->codec.bits, (uint64_t)b->spec->filter_copies * b->row, read_slots, b};
    int rc = b->slot_spool && fflush(b->slot_spool) != 0 ? -1 : 0;
    if (rc == 0) rc = gv_cold_inverter_finish(b->inverter, b->row, build_sink, b, b->slot_spool ? &slots : NULL, &dir);
    if (rc == 0) rc = stream_add(b, &b->docs, dir.buf, dir.len, &root->aux);
    gv_free(dir.buf);
    gv_free(info);
    return rc;
}

/** @brief Encode and upload every list, filling @p lists in piece order; 0 or -1. */
static int build_emit(Build *b, Piece *pieces, size_t count, ColdList *lists) {
    int rc = 0;
    for (size_t at = 0; rc == 0 && at < count;) {
        size_t n = 0, bytes = 0;
        while (at + n < count && (n == 0 || bytes < BUILD_BATCH_BYTES)) bytes += pieces[at + n++].rows * b->row_bytes;
        EncodeJob job = {b, pieces + at};
        rc = gv_cold_parallel(b->spec->threads, n, encode_piece, &job);
        for (size_t i = 0; i < n; i++) {
            Piece *p = &pieces[at + i];
            ColdAddr v = {0, 0, 0};
            ColdList *l = &lists[at + i];
            if (rc == 0) rc = stream_add(b, &b->vecs, p->vecs, p->rows * b->row_bytes, &v);
            if (rc == 0) rc = stream_add(b, &b->codes, p->codes, gv_cold_codes_size(p->rows, b->codec.bits), &l->codes);
            if (rc == 0 && b->rec_spool) rc = emit_records(b, p);
            if (rc == 0 && p->slots && fwrite(p->slots, b->slot_bytes, p->rows, b->slot_spool) != p->rows) rc = -1;
            l->rows = (uint32_t)p->rows;
            l->spread = p->spread;
            b->spread_sum += (double)p->spread_sd * (double)p->rows;
            l->vec_part = v.part;
            l->vec_off = v.off;
            piece_free(p);
        }
        at += n;
    }
    return rc;
}

/** @brief Write one block per non-empty group, compacting the group table; 0 or -1. */
static int build_groups(Build *b, const Piece *pieces, const size_t *group_end, const ColdList *lists, ColdRoot *root) {
    int rc = 0;
    size_t start = 0;
    for (size_t g = 0; rc == 0 && g < b->ngroups; g++) {
        size_t n = group_end[g] - start;
        if (n) {
            ColdOut buf = {0};
            float *cent = (float *)gv_alloc(n * b->row_bytes);
            if (cent) {
                for (size_t i = 0; i < n; i++)
                    memcpy(cent + i * b->dim, b->centroids + pieces[start + i].list * b->dim, b->row_bytes);
                rc = gv_cold_group_encode(&b->codec, &buf, lists + start, cent, b->centers + g * b->dim, n);
                ColdGroup *back = rc == 0 ? gv_cold_group_decode(buf.buf, buf.len, b->dim, b->codec.bits, 3) : NULL;
                rc = back ? stream_add(b, &b->codes, buf.buf, buf.len, &root->groups[root->ngroups]) : -1;
                gv_cold_group_free(back);
                memmove(b->centers + root->ngroups * b->dim, b->centers + g * b->dim, b->row_bytes);
                b->group_lists[root->ngroups] = (uint32_t)n;
                root->ngroups++;
            } else {
                rc = -1;
            }
            gv_free(buf.buf);
            gv_free(cent);
        }
        start = group_end[g];
    }
    return rc;
}

/** @brief Write the sorted ids in checksummed runs; 0 or -1. */
static int build_id_runs(Build *b, ColdRoot *root) {
    size_t n = (size_t)b->out->rows;
    root->runs = (ColdIdRun *)gv_calloc(n / BUILD_IDS_PER_RUN + 1, sizeof(ColdIdRun));
    uint8_t *buf = (uint8_t *)gv_alloc(BUILD_IDS_PER_RUN * 8 + 4);
    int rc = root->runs && buf ? 0 : -1;
    for (size_t at = 0; rc == 0 && at < n; at += BUILD_IDS_PER_RUN) {
        size_t m = n - at < BUILD_IDS_PER_RUN ? n - at : BUILD_IDS_PER_RUN;
        for (size_t i = 0; i < m; i++) gv_put_u64(buf + i * 8, b->out->ids[at + i]);
        gv_put_u32(buf + m * 8, gv_cold_crc(buf, m * 8));
        ColdIdRun *r = &root->runs[root->nruns++];
        r->first_id = b->out->ids[at];
        r->count = (uint32_t)m;
        rc = stream_add(b, &b->codes, buf, m * 8 + 4, &r->addr);
    }
    gv_free(buf);
    return rc;
}

/** @brief Everything after the lists are assigned: encode, upload and describe them; 0 or -1. */
static int build_write(Build *b) {
    size_t limit = b->rows_per_list * BUILD_MAX_STRETCH, count = 0;
    size_t by_bytes = COLD_PART_BYTES / 4 / b->row_bytes;
    if (limit > by_bytes) limit = by_bytes ? by_bytes : 1;
    size_t *group_end = (size_t *)gv_calloc(b->ngroups, sizeof(size_t));
    Piece *pieces = group_end ? build_pieces(b, limit, &count, group_end) : NULL;
    ColdList *lists = (ColdList *)gv_calloc(count ? count : 1, sizeof(ColdList));
    ColdRoot root = {.rows = b->out->rows, .nlist = (uint32_t)count};
    root.groups = (ColdAddr *)gv_calloc(b->ngroups, sizeof(ColdAddr));
    b->group_lists = (uint32_t *)gv_calloc(b->ngroups, sizeof(uint32_t));
    int rc = pieces && lists && root.groups && b->group_lists ? 0 : -1;
    if (rc == 0 && b->rec_spool && !(b->inverter = gv_cold_inverter_new(b->spec->tmp_dir, BUILD_INVERT_BYTES))) rc = -1;
    b->slot_bytes = cold_slot_bytes(b->codec.bits);
    if (rc == 0 && b->rec_spool && b->spec->filter_copies) rc = gv_cold_spool_open(b->spec->tmp_dir, &b->slot_spool, &b->slot_path);
    if (rc == 0) rc = build_emit(b, pieces, count, lists);
    if (rc == 0) rc = build_groups(b, pieces, group_end, lists, &root);
    if (rc == 0) rc = build_id_runs(b, &root);
    if (rc == 0 && b->rec_spool) rc = build_aux(b, lists, &root);
    if (rc == 0) rc = stream_flush(b, &b->docs);
    if (rc == 0) rc = stream_flush(b, &b->vecs);
    if (rc == 0) rc = stream_flush(b, &b->codes);
    if (rc == 0) {
        root.centers = b->centers;
        b->out->root = gv_cold_root_encode(&root, b->dim, &b->out->root_len);
        rc = b->out->root ? 0 : -1;
    }
    for (size_t i = 0; pieces && i < count; i++) piece_free(&pieces[i]);
    gv_free(root.groups);
    gv_free(root.runs);
    gv_free(lists);
    gv_free(pieces);
    gv_free(group_end);
    return rc;
}

int gv_cold_build(const ColdBuildSpec *s, ColdBuilt *out) {
    memset(out, 0, sizeof(*out));
    Build b = {.spec = s, .out = out, .dim = s->dim, .row_bytes = s->dim * sizeof(float)};
    b.vecs.tag = COLD_PART_VECTORS;
    b.docs.tag = COLD_PART_DOCS;
    int rc = gv_cold_id_new(&out->id);
    if (rc == 0) rc = gv_cold_codec_init(&b.codec, s->dim);
    if (rc == 0) rc = gv_cold_spool_open(s->tmp_dir, &b.spool, &b.spool_path);
    if (rc == 0) rc = build_spool(&b);
    if (rc == 0 && b.rows > 0) {
        rc = build_dedupe(&b);
        if (rc == 0) rc = build_train(&b);
        gv_free(b.sample);
        b.sample = NULL;
        if (rc == 0) rc = gv_cold_parallel(s->threads, (b.rows + BUILD_CHUNK_ROWS - 1) / BUILD_CHUNK_ROWS, assign_chunk, &b);
        if (rc == 0) rc = build_order(&b);
        if (rc == 0) rc = build_split(&b);
        if (rc == 0) rc = build_write(&b);
    }
    gv_cold_spool_close(b.spool, b.spool_path);
    gv_cold_spool_close(b.rec_spool, b.rec_path);
    gv_cold_spool_close(b.slot_spool, b.slot_path);
    gv_free(b.rec_off);
    gv_free(b.rec_len);
    gv_cold_inverter_free(b.inverter);
    gv_free(b.doc_block.buf);
    gv_free(b.doc_table.buf);
    gv_free(b.info.buf);
    gv_free(b.info_table.buf);
    gv_free(b.group_lists);
    gv_free(b.docs.buf);
    gv_cold_codec_free(&b.codec);
    gv_free(b.ids);
    gv_free(b.sample);
    gv_free(b.centers);
    gv_free(b.group_first);
    gv_free(b.centroids);
    gv_free(b.assign);
    gv_free(b.list_first);
    gv_free(b.order);
    gv_free(b.codes.buf);
    gv_free(b.vecs.buf);
    if (rc != 0) {
        gv_cold_built_discard(s, out);
        gv_cold_built_free(out);
    }
    return rc == 0 ? 0 : -1;
}

void gv_cold_built_free(ColdBuilt *b) {
    gv_free(b->root);
    gv_free(b->ids);
    b->root = NULL;
    b->ids = NULL;
}

void gv_cold_built_discard(const ColdBuildSpec *s, const ColdBuilt *b) {
    static const uint32_t tag[] = {0, COLD_PART_VECTORS, COLD_PART_DOCS};
    for (uint32_t kind = 0; kind < 3; kind++) {
        for (uint32_t p = 0; p < b->parts[kind]; p++) {
            char *key = gv_cold_part_key(s->prefix, b->id, p | tag[kind]);
            if (key) (void)object_store_delete(s->store, key);
            gv_free(key);
        }
    }
}
