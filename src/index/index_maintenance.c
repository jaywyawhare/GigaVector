/**
 * @file index_maintenance.c
 * @brief SPFresh-lite maintenance for IVFDisk: split, reassign, merge, defrag.
 */

#include "index/index_maintenance.h"
#include "core/memory.h"

#include <stdlib.h>
#include <string.h>

#include "core/scope.h"
#include "core/utils.h"
#include "storage/posting_list.h"
#include "search/distance.h"
#include "index/ivf_base.h"

typedef struct {
    GV_MaintenanceJobType type;
    uint64_t head_id;
    int priority;
} MaintJob;

typedef struct {
    float *centroids;
    int *assign;
    size_t k;
    size_t dim;
    size_t iters;
} SplitKMeans;

/** @brief Train k split centroids with the shared IVF k-means and assign each row to its nearest. */
static int split_kmeans_run(SplitKMeans *km, const float *data, size_t count)
{
    if (!km || !data || count < km->k || km->k == 0) return -1;
    if (ivf_train_centroids(data, count, km->dim, km->k, km->iters, km->centroids) != 0) return -1;
    for (size_t i = 0; i < count; ++i) {
        size_t c = 0;
        if (ivf_select_probes(data + i * km->dim, km->centroids, km->k, km->dim, 1, &c) != 1) return -1;
        km->assign[i] = (int)c;
    }
    return 0;
}

static int maint_job_cmp(const void *a, const void *b)
{
    const MaintJob *ja = (const MaintJob *)a;
    const MaintJob *jb = (const MaintJob *)b;
    if (ja->priority != jb->priority) return jb->priority - ja->priority;
    if (ja->head_id < jb->head_id) return -1;
    if (ja->head_id > jb->head_id) return 1;
    return 0;
}

static size_t maint_split_k(size_t byte_total, size_t live_count, size_t max_list_bytes)
{
    if (max_list_bytes == 0 || live_count < 2) return 2;
    size_t k = (byte_total + max_list_bytes - 1) / max_list_bytes;
    if (k < 2) k = 2;
    if (k > live_count) k = live_count;
    if (k > 64) k = 64;
    return k;
}

/** @brief Scratch buffers of one split; released together by maint_split_free. */
typedef struct {
    size_t *keep;
    float *rows;
    size_t *counts;
    uint64_t *cluster_head;
    GV_PostingWriteEntry *writes;
    size_t *offsets;
    SplitKMeans km;
} SplitScratch;

static void maint_split_free(SplitScratch *s)
{
    gv_free(s->keep);
    gv_free(s->rows);
    gv_free(s->counts);
    gv_free(s->cluster_head);
    gv_free(s->writes);
    gv_free(s->offsets);
    gv_free(s->km.centroids);
    gv_free(s->km.assign);
}

/**
 * @brief Split an oversized head into k clusters, keeping the largest in place.
 *
 * Failure-atomic order: new heads are added and filled first, the source head is
 * rewritten with only its remaining cluster last, and its centroid moves after
 * that. A failure or crash at any step leaves every live vector reachable, at
 * worst as an extra copy of the same version that the location map treats as a
 * replica. Copies superseded elsewhere are dropped rather than carried over.
 */
static int maint_split_head(GV_IVFDiskIndex *index, uint64_t head_id)
{
    const GV_IVFDiskConfig *cfg = ivfdisk_get_config(index);
    struct GV_PostingCatalog *cat = ivfdisk_catalog(index);
    size_t dim = ivfdisk_dimension(index);
    if (!cfg || !cat || cfg->max_list_bytes == 0 || dim == 0) return -1;

    GV_PostingHeadStats st;
    if (posting_catalog_head_stats(cat, head_id, &st) != 0) return -1;

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    if (posting_catalog_materialize_head(cat, head_id, &view) != 0) return -1;

    SplitScratch s;
    memset(&s, 0, sizeof(s));
    int rc = -1;
    s.keep = (size_t *)gv_alloc((view.count ? view.count : 1) * sizeof(size_t));
    if (!s.keep) goto done;
    size_t n = 0;
    for (size_t i = 0; i < view.count; ++i) {
        if (ivfdisk_maint_is_current(index, (size_t)view.entries[i].vector_id,
                                     view.entries[i].version)) {
            s.keep[n++] = i;
        }
    }
    if (n < 2) {
        rc = 0;
        goto done;
    }

    size_t k = maint_split_k(st.byte_total, n, cfg->max_list_bytes);
    s.rows = (float *)gv_alloc(n * dim * sizeof(float));
    s.counts = (size_t *)gv_calloc(k, sizeof(size_t));
    s.cluster_head = (uint64_t *)gv_calloc(k, sizeof(uint64_t));
    s.writes = (GV_PostingWriteEntry *)gv_alloc(n * sizeof(GV_PostingWriteEntry));
    s.offsets = (size_t *)gv_calloc(k + 1, sizeof(size_t));
    s.km = (SplitKMeans){
        .centroids = (float *)gv_alloc(k * dim * sizeof(float)),
        .assign = (int *)gv_alloc(n * sizeof(int)),
        .k = k,
        .dim = dim,
        .iters = cfg->train_iters ? cfg->train_iters : 8
    };
    if (!s.rows || !s.counts || !s.cluster_head || !s.writes || !s.offsets ||
        !s.km.centroids || !s.km.assign) {
        goto done;
    }
    for (size_t j = 0; j < n; ++j) {
        memcpy(s.rows + j * dim, view.entries[s.keep[j]].data, dim * sizeof(float));
    }
    if (split_kmeans_run(&s.km, s.rows, n) != 0) goto done;

    for (size_t j = 0; j < n; ++j) s.counts[(size_t)s.km.assign[j]]++;
    size_t nonempty = 0, primary = 0;
    for (size_t c = 0; c < k; ++c) {
        if (s.counts[c] > 0) nonempty++;
        if (s.counts[c] > s.counts[primary]) primary = c;
    }
    if (nonempty < 2) {
        rc = 0;
        goto done;
    }

    for (size_t c = 0; c < k; ++c) s.offsets[c + 1] = s.offsets[c] + s.counts[c];
    memset(s.counts, 0, k * sizeof(size_t));
    for (size_t j = 0; j < n; ++j) {
        size_t c = (size_t)s.km.assign[j];
        const GV_PostingEntry *e = &view.entries[s.keep[j]];
        s.writes[s.offsets[c] + s.counts[c]++] = (GV_PostingWriteEntry){
            .vector_id = e->vector_id,
            .version = e->version,
            .flags = 0,
            .data = e->data,
            .codes = NULL
        };
    }

    GV_PostingSegmentParams params = { .payload_type = GV_POSTING_PAYLOAD_FLOAT };
    if (cfg->use_sq8) params.payload_type = GV_POSTING_PAYLOAD_SQ8;

    s.cluster_head[primary] = head_id;
    for (size_t c = 0; c < k; ++c) {
        if (c == primary || s.counts[c] == 0) continue;
        if (ivfdisk_add_centroid(index, s.km.centroids + c * dim, &s.cluster_head[c]) != 0) {
            goto done;
        }
        int arc = params.payload_type == GV_POSTING_PAYLOAD_FLOAT
            ? posting_catalog_append_segment(cat, s.cluster_head[c], s.writes + s.offsets[c],
                                             s.counts[c], dim)
            : posting_catalog_append_segment_ex(cat, s.cluster_head[c], s.writes + s.offsets[c],
                                                s.counts[c], dim, &params);
        if (arc != 0) goto done;
    }

    if (posting_catalog_rewrite_head(cat, head_id, s.writes + s.offsets[primary],
                                     s.counts[primary], dim, cfg->use_sq8) != 0) {
        goto done;
    }
    for (size_t c = 0; c < k; ++c) {
        if (c == primary) continue;
        for (size_t j = s.offsets[c]; j < s.offsets[c] + s.counts[c]; ++j) {
            ivfdisk_maint_move_loc(index, (size_t)s.writes[j].vector_id, head_id,
                                   s.cluster_head[c]);
        }
    }
    if (ivfdisk_set_centroid(index, head_id, s.km.centroids + primary * dim) != 0) goto done;

    ivfdisk_maint_inc_split(index);
    rc = 0;

done:
    maint_split_free(&s);
    posting_head_view_free(&view);
    return rc;
}

/** @brief Move every current copy in @p head_id whose nearest head is elsewhere; returns the number moved. */
static size_t maint_reassign_head(GV_IVFDiskIndex *index, uint64_t head_id)
{
    struct GV_PostingCatalog *cat = ivfdisk_catalog(index);
    if (!cat) return 0;

    GV_PostingHeadView view;
    memset(&view, 0, sizeof(view));
    if (posting_catalog_materialize_head(cat, head_id, &view) != 0) return 0;

    size_t moved = 0;
    for (size_t i = 0; i < view.count; ++i) {
        const GV_PostingEntry *e = &view.entries[i];
        if (!e->data) continue;
        uint64_t best = ivfdisk_nearest_head(index, e->data);
        if (best == head_id) continue;
        if (ivfdisk_centroid_dist_sq(index, e->data, best) >=
            ivfdisk_centroid_dist_sq(index, e->data, head_id)) {
            continue;
        }
        int r = ivfdisk_maint_move(index, (size_t)e->vector_id, e->version, best, e->data);
        if (r < 0) break;
        if (r > 0) moved++;
    }

    posting_head_view_free(&view);
    if (moved > 0) ivfdisk_maint_add_reassign(index, moved);
    return moved;
}

static int maint_merge_head(GV_IVFDiskIndex *index, uint64_t head_id, int defrag)
{
    const GV_IVFDiskConfig *cfg = ivfdisk_get_config(index);
    struct GV_PostingCatalog *cat = ivfdisk_catalog(index);
    if (!cfg || !cat) return -1;

    if (posting_catalog_compact_head(cat, head_id, ivfdisk_dimension(index),
                                     cfg->use_sq8) != 0) {
        return -1;
    }
    if (defrag) ivfdisk_maint_inc_defrag(index);
    else ivfdisk_maint_inc_merge(index);
    return 0;
}

void ivfdisk_maintenance_config_init(GV_IVFDiskMaintenanceConfig *config)
{
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->live_ratio_threshold = 0.5f;
    config->segment_count_max = 4;
    config->max_jobs_per_run = 8;
}

int ivfdisk_maintenance_run(GV_IVFDiskIndex *index,
                            const GV_IVFDiskMaintenanceConfig *config,
                            GV_IVFDiskMaintenanceStats *stats)
{
    if (!index || !ivfdisk_is_trained(index)) return -1;

    GV_IVFDiskMaintenanceConfig local;
    ivfdisk_maintenance_config_init(&local);
    if (config) local = *config;
    if (local.max_jobs_per_run == 0) local.max_jobs_per_run = 8;

    struct GV_PostingCatalog *cat = ivfdisk_catalog(index);
    const GV_IVFDiskConfig *cfg = ivfdisk_get_config(index);
    if (!cat || !cfg) return -1;

    size_t nheads = ivfdisk_nlist(index);
    int result = -1;
    GV_WITH_ARENA(scratch, 256u * 1024u) {
        MaintJob *jobs =
            (MaintJob *)gv_arena_calloc(&scratch, nheads * 2, sizeof(MaintJob));
        if (!jobs) { result = -1; continue; }
        size_t job_n = 0;

        for (size_t h = 0; h < nheads; ++h) {
            GV_PostingHeadStats st;
            if (posting_catalog_head_stats(cat, h, &st) != 0) continue;
            if (st.live_count == 0) {
                if (st.segment_count > 1) {
                    jobs[job_n++] = (MaintJob){
                        .type = GV_MAINT_JOB_MERGE, .head_id = h, .priority = 2
                    };
                }
                continue;
            }

            if (cfg->max_list_bytes > 0 && st.byte_total >= cfg->max_list_bytes) {
                jobs[job_n++] = (MaintJob){
                    .type = GV_MAINT_JOB_SPLIT, .head_id = h, .priority = 4
                };
                continue;
            }
            if (st.segment_count > 1 &&
                st.live_ratio < local.live_ratio_threshold) {
                jobs[job_n++] = (MaintJob){
                    .type = GV_MAINT_JOB_MERGE, .head_id = h, .priority = 2
                };
                continue;
            }
            if (st.segment_count > local.segment_count_max) {
                jobs[job_n++] = (MaintJob){
                    .type = GV_MAINT_JOB_DEFRAG, .head_id = h, .priority = 1
                };
            }
        }

        qsort(jobs, job_n, sizeof(MaintJob), maint_job_cmp);

        GV_IVFDiskMaintenanceStats local_stats;
        memset(&local_stats, 0, sizeof(local_stats));

        size_t ran = 0;
        for (size_t i = 0; i < job_n && ran < local.max_jobs_per_run; ++i) {
            int rc = 0;
            switch (jobs[i].type) {
            case GV_MAINT_JOB_SPLIT: {
                size_t nlist_before = ivfdisk_nlist(index);
                rc = maint_split_head(index, jobs[i].head_id);
                if (rc == 0) {
                    local_stats.splits++;
                    if (maint_reassign_head(index, jobs[i].head_id) > 0) {
                        local_stats.reassigns++;
                    }
                    for (size_t h = nlist_before; h < ivfdisk_nlist(index); ++h) {
                        if (maint_reassign_head(index, h) > 0) {
                            local_stats.reassigns++;
                        }
                    }
                }
                break;
            }
            case GV_MAINT_JOB_MERGE:
                rc = maint_merge_head(index, jobs[i].head_id, 0);
                if (rc == 0) local_stats.merges++;
                break;
            case GV_MAINT_JOB_DEFRAG:
                rc = maint_merge_head(index, jobs[i].head_id, 1);
                if (rc == 0) local_stats.defrags++;
                break;
            default:
                break;
            }
            if (rc == 0) {
                ran++;
                local_stats.jobs_run++;
            }
        }

        if (local_stats.jobs_run > 0 || ivfdisk_nlist(index) != nheads) {
            (void)ivfdisk_rebuild_head_graph(index);
        }
        ivfdisk_head_checkpoint_if_needed(index);

        if (stats) *stats = local_stats;
        result = 0;
    }
    return result;
}
