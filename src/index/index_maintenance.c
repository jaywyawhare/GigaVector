/**
 * @file index_maintenance.c
 * @brief SPFresh-lite maintenance for IVFDisk: split, reassign, merge, defrag.
 */

#include "index/index_maintenance.h"
#include "core/memory.h"

#include <stdlib.h>
#include <string.h>

#include "storage/posting_list.h"
#include "storage/db_index_ops.h"
#include "index/ivf_base.h"
#include "index/rabitq_code.h"

#define MAINT_DEFAULT_JOBS  64u
#define MAINT_GROUP_HEADS   64u
#define MAINT_GROUP_BYTES   (64u * 1024u * 1024u)
#define MAINT_RECLAIM_BYTES (512u * 1024u * 1024u)

typedef struct {
    GV_MaintenanceJobType type;
    uint64_t head_id;
    int priority;
} MaintJob;

static int maint_job_cmp(const void *a, const void *b)
{
    const MaintJob *ja = (const MaintJob *)a;
    const MaintJob *jb = (const MaintJob *)b;
    if (ja->priority != jb->priority) return jb->priority - ja->priority;
    if (ja->head_id < jb->head_id) return -1;
    if (ja->head_id > jb->head_id) return 1;
    return 0;
}

/** One head of a group of splits or rewrites. */
typedef struct {
    uint64_t head;
    size_t k;
    size_t primary;
    float *centroids;
    int *assign;
    size_t *counts;
    uint64_t *cluster_head;
} SplitPlan;

typedef struct {
    const GV_IVFDiskRows *rows;
    SplitPlan *plans;
    size_t dim;
    size_t iters;
} SplitJob;

/** @brief Cluster one head's rows; leaves k below 2 when they do not separate. */
static void maint_plan_task(void *ctx, size_t t)
{
    SplitJob *job = (SplitJob *)ctx;
    SplitPlan *p = &job->plans[t];
    size_t lo = job->rows->start[t], n = job->rows->start[t + 1] - lo, dim = job->dim, k = p->k, used = 0;
    if (k < 2) return;
    const float *data = job->rows->rows + lo * dim;
    p->k = 1;
    p->centroids = (float *)gv_alloc(k * dim * sizeof(float));
    p->assign = (int *)gv_alloc(n * sizeof(int));
    p->counts = (size_t *)gv_calloc(k, sizeof(size_t));
    p->cluster_head = (uint64_t *)gv_calloc(k, sizeof(uint64_t));
    if (!p->centroids || !p->assign || !p->counts || !p->cluster_head ||
        ivf_train_centroids(data, n, dim, k, job->iters, p->centroids) != 0) {
        return;
    }
    ivf_assign_to_list(data, n, dim, p->centroids, k, p->assign);
    for (size_t i = 0; i < n; ++i) p->counts[p->assign[i]]++;
    for (size_t c = 0; c < k; ++c) {
        used += p->counts[c] > 0;
        if (p->counts[c] > p->counts[p->primary]) p->primary = c;
    }
    if (used >= 2) p->k = k;
}

/** @brief Add the heads of the new clusters and write every plan of the group in one commit. */
static int maint_apply_plans(GV_IVFDiskIndex *index, const GV_IVFDiskRows *rows, SplitPlan *plans, size_t n)
{
    struct GV_PostingCatalog *cat = ivfdisk_catalog(index);
    const GV_RbqCodec *codec = ivfdisk_codec(index);
    size_t dim = ivfdisk_dimension(index), bits = gv_rbq_bits(codec), clusters = 0, nw = 0, ne = 0;
    for (size_t i = 0; i < n; ++i) clusters += plans[i].k < 2 ? 1 : plans[i].k;
    GV_PostingHeadWrite *writes = (GV_PostingHeadWrite *)gv_calloc(clusters, sizeof(*writes));
    GV_PostingWriteEntry *entries = (GV_PostingWriteEntry *)gv_calloc(rows->count ? rows->count : 1, sizeof(*entries));
    float *rot = (float *)gv_alloc(clusters * bits * sizeof(float));
    int rc = writes && entries && rot ? 0 : -1;
    for (size_t i = 0; i < n && rc == 0; ++i) {
        SplitPlan *p = &plans[i];
        for (size_t c = 0; c < (p->k < 2 ? 1 : p->k) && rc == 0; ++c) {
            int split = p->k >= 2, stays = !split || c == p->primary;
            if (split && p->counts[c] == 0) continue;
            GV_PostingHeadWrite *w = &writes[nw];
            w->head_id = p->head;
            w->replace = stays;
            w->entries = entries + ne;
            w->centroid = split ? p->centroids + c * dim : NULL;
            for (size_t r = rows->start[i]; r < rows->start[i + 1]; ++r) {
                if (split && (size_t)p->assign[r - rows->start[i]] != c) continue;
                entries[ne++] = (GV_PostingWriteEntry){ .vector_id = rows->ids[r], .version = rows->versions[r],
                                                        .data = rows->rows + r * dim };
                w->entry_count++;
            }
            if (!stays) rc = ivfdisk_add_centroid(index, w->centroid, &w->head_id);
            if (split) p->cluster_head[c] = w->head_id;
            nw++;
        }
    }
    for (size_t w = 0; w < nw && rc == 0; ++w) {
        if (!writes[w].centroid) writes[w].centroid = ivfdisk_centroid(index, writes[w].head_id);
        gv_rbq_rotate(codec, writes[w].centroid, rot + w * bits);
        writes[w].rot_centroid = rot + w * bits;
    }
    if (rc == 0) rc = posting_catalog_commit(cat, writes, nw, dim, codec, ivfdisk_get_config(index)->use_sq8);
    for (size_t i = 0; i < n && rc == 0; ++i) {
        const SplitPlan *p = &plans[i];
        if (p->k < 2) continue;
        for (size_t r = rows->start[i]; r < rows->start[i + 1]; ++r) {
            uint64_t to = p->cluster_head[p->assign[r - rows->start[i]]];
            if (to != p->head) ivfdisk_maint_move_loc(index, (size_t)rows->ids[r], p->head, to);
        }
    }
    for (size_t i = 0; i < n && rc == 0; ++i) {
        if (plans[i].k >= 2) rc = ivfdisk_set_centroid(index, plans[i].head, plans[i].centroids + plans[i].primary * dim);
    }
    gv_free(writes);
    gv_free(entries);
    gv_free(rot);
    return rc;
}

/** @brief Bytes one stored vector takes in a coded segment, headers aside. */
static size_t maint_row_bytes(const GV_IVFDiskIndex *index)
{
    size_t dim = ivfdisk_dimension(index);
    return (ivfdisk_get_config(index)->use_sq8 ? dim + 8 : dim * sizeof(float)) +
           gv_rbq_bits(ivfdisk_codec(index)) / 8 + sizeof(GV_RbqFactor) + 16;
}

/** @brief Rewrite the heads of @p jobs in one commit, splitting those whose live data exceeds the list limit. */
static int maint_run_group(GV_IVFDiskIndex *index, const MaintJob *jobs, size_t n, GV_IVFDiskMaintenanceStats *stats)
{
    const GV_IVFDiskConfig *cfg = ivfdisk_get_config(index);
    size_t row_bytes = maint_row_bytes(index);
    uint64_t heads[MAINT_GROUP_HEADS];
    SplitPlan plans[MAINT_GROUP_HEADS];
    GV_IVFDiskRows rows;
    memset(plans, 0, sizeof(plans));
    for (size_t i = 0; i < n; ++i) heads[i] = jobs[i].head_id;
    /* cppcheck-suppress uninitvar */
    if (ivfdisk_maint_load(index, heads, n, &rows) != 0) return -1;
    for (size_t i = 0; i < n; ++i) {
        size_t live = rows.start[i + 1] - rows.start[i];
        plans[i].head = heads[i];
        plans[i].k = 1;
        if (jobs[i].type == GV_MAINT_JOB_SPLIT && live >= 2 && live * row_bytes >= cfg->max_list_bytes) {
            size_t k = live * row_bytes / cfg->max_list_bytes + 1;
            plans[i].k = k > live ? live : k > 64 ? 64 : k;
        }
    }
    SplitJob job = { &rows, plans, ivfdisk_dimension(index), cfg->train_iters ? cfg->train_iters : 8 };
    gv_search_pool_run(n, maint_plan_task, &job);
    int rc = maint_apply_plans(index, &rows, plans, n);
    for (size_t i = 0; i < n; ++i) {
        if (rc == 0 && plans[i].k >= 2) {
            stats->splits++;
            ivfdisk_maint_inc_split(index);
        } else if (rc == 0 && jobs[i].type == GV_MAINT_JOB_DEFRAG) {
            stats->defrags++;
            ivfdisk_maint_inc_defrag(index);
        } else if (rc == 0) {
            stats->merges++;
            ivfdisk_maint_inc_merge(index);
        }
        gv_free(plans[i].centroids);
        gv_free(plans[i].assign);
        gv_free(plans[i].counts);
        gv_free(plans[i].cluster_head);
    }
    ivfdisk_maint_rows_free(&rows);
    if (rc == 0) stats->jobs_run += n;
    return rc;
}

/** @brief Re-home vectors of @p n heads whose nearest head changed. */
static int maint_reassign(GV_IVFDiskIndex *index, const uint64_t *heads, size_t n, GV_IVFDiskMaintenanceStats *stats)
{
    for (size_t at = 0; at < n;) {
        size_t m = 0, bytes = 0;
        while (at + m < n && m < MAINT_GROUP_HEADS && (m == 0 || bytes < MAINT_GROUP_BYTES)) {
            bytes += ivfdisk_head_live_count(index, heads[at + m]) * ivfdisk_dimension(index) * sizeof(float);
            m++;
        }
        GV_IVFDiskRows rows;
        size_t moved = 0;
        if (ivfdisk_maint_load(index, heads + at, m, &rows) != 0) return -1;
        int rc = ivfdisk_maint_reassign(index, &rows, &moved);
        ivfdisk_maint_rows_free(&rows);
        if (rc != 0) return -1;
        stats->reassigns += moved;
        at += m;
    }
    return 0;
}

/** @brief The job a head needs now; returns 0 when it needs none. */
static int maint_head_job(const GV_IVFDiskIndex *index, const GV_IVFDiskMaintenanceConfig *config,
                          const struct GV_PostingCatalog *cat, uint64_t head, MaintJob *job)
{
    const GV_IVFDiskConfig *cfg = ivfdisk_get_config(index);
    size_t live = ivfdisk_head_live_count(index, head);
    GV_PostingHeadSize size;
    posting_catalog_head_size(cat, head, &size);
    *job = (MaintJob){ .head_id = head };
    if (size.segment_count == 0) return 0;
    int dead = size.record_count > live;
    if (cfg->max_list_bytes > 0 && live > 1 && live * maint_row_bytes(index) >= cfg->max_list_bytes) {
        job->type = GV_MAINT_JOB_SPLIT;
        job->priority = 4;
        return 1;
    }
    if (live == 0 || (dead && (float)live < config->live_ratio_threshold * (float)size.record_count)) {
        job->type = GV_MAINT_JOB_MERGE;
        job->priority = 2;
        return 1;
    }
    job->type = GV_MAINT_JOB_DEFRAG;
    job->priority = 1;
    return size.has_legacy || size.segment_count > config->segment_count_max;
}

void ivfdisk_maintenance_config_init(GV_IVFDiskMaintenanceConfig *config)
{
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->live_ratio_threshold = 0.5f;
    config->segment_count_max = 4;
    config->max_jobs_per_run = MAINT_DEFAULT_JOBS;
}

int ivfdisk_maintenance_run(GV_IVFDiskIndex *index,
                            const GV_IVFDiskMaintenanceConfig *config,
                            GV_IVFDiskMaintenanceStats *stats)
{
    if (!index || !ivfdisk_is_trained(index)) return -1;

    GV_IVFDiskMaintenanceConfig local;
    ivfdisk_maintenance_config_init(&local);
    if (config) local = *config;
    if (local.max_jobs_per_run == 0) local.max_jobs_per_run = MAINT_DEFAULT_JOBS;

    struct GV_PostingCatalog *cat = ivfdisk_catalog(index);
    const GV_IVFDiskConfig *cfg = ivfdisk_get_config(index);
    if (!cat || !cfg) return -1;
    int deferred = posting_catalog_deferred(cat);
    if (posting_catalog_set_deferred(cat, 0) != 0) return -1;

    size_t nheads = ivfdisk_nlist(index), job_n = 0, nsplit = 0;
    GV_IVFDiskMaintenanceStats done;
    memset(&done, 0, sizeof(done));
    MaintJob *jobs = (MaintJob *)gv_alloc((nheads ? nheads : 1) * sizeof(MaintJob));
    if (!jobs) {
        (void)posting_catalog_set_deferred(cat, deferred);
        return -1;
    }
    for (size_t h = 0; h < nheads; ++h) job_n += (size_t)maint_head_job(index, &local, cat, h, &jobs[job_n]);
    qsort(jobs, job_n, sizeof(MaintJob), maint_job_cmp);
    if (job_n > local.max_jobs_per_run) job_n = local.max_jobs_per_run;

    int rc = 0;
    size_t row = ivfdisk_dimension(index) * sizeof(float);
    for (size_t at = 0; at < job_n && rc == 0;) {
        size_t n = 0, bytes = 0;
        while (at + n < job_n && n < MAINT_GROUP_HEADS && (n == 0 || bytes < MAINT_GROUP_BYTES)) {
            bytes += ivfdisk_head_live_count(index, jobs[at + n].head_id) * row;
            n++;
        }
        rc = maint_run_group(index, jobs + at, n, &done);
        at += n;
    }
    while (nsplit < job_n && jobs[nsplit].type == GV_MAINT_JOB_SPLIT) nsplit++;
    size_t grown = ivfdisk_nlist(index) - nheads;
    if (nsplit > 0) (void)ivfdisk_rebuild_head_graph(index);
    if (rc == 0 && grown > 0) {
        uint64_t *changed = (uint64_t *)gv_alloc((nsplit + grown) * sizeof(uint64_t));
        for (size_t i = 0; changed && i < nsplit; ++i) changed[i] = jobs[i].head_id;
        for (size_t i = 0; changed && i < grown; ++i) changed[nsplit + i] = nheads + i;
        rc = changed ? maint_reassign(index, changed, nsplit + grown, &done) : -1;
        gv_free(changed);
    }
    gv_free(jobs);
    if (rc == 0) rc = posting_catalog_reclaim(cat, MAINT_RECLAIM_BYTES, NULL);
    (void)ivfdisk_head_checkpoint_if_needed(index);
    (void)posting_catalog_set_deferred(cat, deferred);
    if (stats) *stats = done;
    return rc;
}
