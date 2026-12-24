#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivfflat.h"
#include "index/ivf_base.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/heap.h"
#include "core/scope.h"
#include "core/utils.h"

typedef struct {
    float *data;
    size_t *ids;
    GV_Metadata **meta;
    uint8_t *deleted;
    size_t size;
    size_t cap;
} GV_IVFFlatList;

typedef struct {
    size_t dimension;
    GV_IVFFlatConfig config;
    float *centroids;
    GV_IVFFlatList *lists;
    int trained;
    size_t total_count;
    size_t live;
    size_t next_id;
    GV_IVFLocMap loc;
} GV_IVFFlatIndex;

typedef struct {
    float dist;
    size_t list;
    size_t pos;
} GV_IVFFlatHeapItem;

GV_HEAP_DEFINE(ivfflat_heap, GV_IVFFlatHeapItem)

/** Free one posting list's arrays and owned metadata. */
static void ivfflat_list_free(GV_IVFFlatList *l) {
    if (l->meta) {
        for (size_t i = 0; i < l->size; ++i) metadata_free(l->meta[i]);
    }
    gv_free(l->data);
    gv_free(l->ids);
    gv_free(l->meta);
    gv_free(l->deleted);
    memset(l, 0, sizeof(*l));
}

/** Ensure room for one more row in @p l (amortised doubling, overflow-checked). */
static int ivfflat_list_reserve(GV_IVFFlatList *l, size_t dim) {
    if (l->size < l->cap) return 0;
    size_t nc = l->cap ? l->cap * 2 : 8;
    size_t data_bytes;
    if (nc < l->cap || ivf_mul3_size(nc, dim, sizeof(float), &data_bytes) != 0 ||
        nc > SIZE_MAX / sizeof(size_t)) return -1;
    float *nd = (float *)gv_realloc(l->data, data_bytes);
    if (!nd) return -1;
    l->data = nd;
    size_t *ni = (size_t *)gv_realloc(l->ids, nc * sizeof(size_t));
    if (!ni) return -1;
    l->ids = ni;
    GV_Metadata **nm = (GV_Metadata **)gv_realloc(l->meta, nc * sizeof(GV_Metadata *));
    if (!nm) return -1;
    l->meta = nm;
    uint8_t *ndl = (uint8_t *)gv_realloc(l->deleted, nc);
    if (!ndl) return -1;
    l->deleted = ndl;
    l->cap = nc;
    return 0;
}

/** Append a row (data copied, metadata ownership taken) to @p l. */
static int ivfflat_list_append(GV_IVFFlatList *l, size_t dim, const float *data,
                               size_t id, GV_Metadata *meta, int deleted) {
    if (ivfflat_list_reserve(l, dim) != 0) return -1;
    memcpy(l->data + l->size * dim, data, dim * sizeof(float));
    l->ids[l->size] = id;
    l->meta[l->size] = meta;
    l->deleted[l->size] = deleted ? 1 : 0;
    l->size++;
    return 0;
}

/** Remove row @p pos of list @p li by moving the last row into its slot; metadata is not freed. */
static void ivfflat_list_remove(GV_IVFFlatIndex *idx, size_t li, size_t pos) {
    GV_IVFFlatList *l = &idx->lists[li];
    size_t dim = idx->dimension;
    size_t last = l->size - 1;
    if (pos != last) {
        memcpy(l->data + pos * dim, l->data + last * dim, dim * sizeof(float));
        l->ids[pos] = l->ids[last];
        l->meta[pos] = l->meta[last];
        l->deleted[pos] = l->deleted[last];
        idx->loc.loc[l->ids[pos]].slot = pos;
    }
    l->size--;
}

/** Append a row to list @p li and record its location; on failure nothing changes. */
static int ivfflat_add(GV_IVFFlatIndex *idx, size_t li, const float *data, size_t id,
                       GV_Metadata *meta, int deleted) {
    GV_IVFFlatList *l = &idx->lists[li];
    if (ivf_loc_reserve(&idx->loc, id) != 0) return -1;
    if (ivfflat_list_append(l, idx->dimension, data, id, meta, deleted) != 0) return -1;
    ivf_loc_set(&idx->loc, id, li, l->size - 1);
    if (!deleted) idx->live++;
    idx->total_count++;
    if (id >= idx->next_id) idx->next_id = id + 1;
    return 0;
}

/** List whose centroid is nearest @p vec, normalising first when the index is cosine. */
static size_t ivfflat_assign(const GV_IVFFlatIndex *idx, const float *centroids,
                             const float *vec, float *scratch) {
    const float *cq = ivf_coarse_query(vec, idx->dimension, idx->config.use_cosine, scratch);
    return ivf_nearest_centroid(cq, centroids, idx->config.nlist, idx->dimension);
}

/** Locate entry @p id; returns 0 and sets the list and position, or -1 when absent. */
static int ivfflat_find(const GV_IVFFlatIndex *idx, size_t id, size_t *list, size_t *pos) {
    size_t li, p;
    if (ivf_loc_get(&idx->loc, id, &li, &p) != 0) return -1;
    if (li >= idx->config.nlist || p >= idx->lists[li].size || idx->lists[li].ids[p] != id) return -1;
    *list = li;
    *pos = p;
    return 0;
}

void *ivfflat_create(size_t dimension, const GV_IVFFlatConfig *config) {
    if (dimension == 0) return NULL;

    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)gv_calloc(1, sizeof(GV_IVFFlatIndex));
    if (!idx) return NULL;

    idx->dimension = dimension;
    if (config) {
        idx->config = *config;
    } else {
        idx->config.train_iters = 15;
    }
    idx->config.nprobe = ivf_resolve_nprobe(idx->config.nprobe, idx->config.nlist);
    if (idx->config.nlist != 0 && ivf_lists_new(idx->config.nlist, dimension, sizeof(GV_IVFFlatList),
                                                &idx->centroids, (void **)&idx->lists) != 0) {
        gv_free(idx);
        return NULL;
    }
    return idx;
}

int ivfflat_train(void *index, const float *data, size_t count) {
    if (!index || !data || count == 0) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    size_t nlist = idx->config.nlist ? idx->config.nlist : ivf_auto_nlist(count);
    if (count < nlist) return -1;

    float *centroids = ivf_train_coarse(data, count, idx->dimension, nlist,
                                        idx->config.train_iters, idx->config.use_cosine);
    int rc = centroids ? 0 : -1;
    if (rc == 0 && idx->config.nlist == 0) {
        rc = ivf_lists_new(nlist, idx->dimension, sizeof(GV_IVFFlatList), &idx->centroids, (void **)&idx->lists);
        if (rc == 0) {
            idx->config.nlist = nlist;
            idx->config.nprobe = ivf_resolve_nprobe(idx->config.nprobe, nlist);
        }
    }
    if (rc == 0 && idx->total_count > 0) {
        int was = idx->trained;
        idx->trained = 1;
        rc = ivfflat_apply_centroids(index, centroids, idx->config.nlist);
        if (rc != 0) idx->trained = was;
    } else if (rc == 0) {
        memcpy(idx->centroids, centroids, idx->config.nlist * idx->dimension * sizeof(float));
        idx->trained = 1;
    }
    gv_free(centroids);
    return rc;
}

int ivfflat_insert(void *index, GV_Vector *vector) {
    if (!index || !vector || !vector->data) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    if (!idx->trained || vector->dimension != idx->dimension) return -1;

    float *scratch = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!scratch) return -1;
    size_t best = ivfflat_assign(idx, idx->centroids, vector->data, scratch);
    gv_free(scratch);

    if (ivfflat_add(idx, best, vector->data, idx->next_id, vector->metadata, 0) != 0) return -1;
    vector->metadata = NULL;
    vector_destroy(vector);
    return 0;
}

/** Score every live, filter-matching row of list @p li with batch4 and pass it to the heap. */
static void ivfflat_scan_list(const GV_IVFFlatIndex *idx, size_t li, const float *q,
                              GV_DistanceType dt, GV_IVFWalk *w,
                              int range, float radius,
                              GV_IVFFlatHeapItem *heap, size_t *heap_size, size_t cap) {
    const GV_IVFFlatList *l = &idx->lists[li];
    const size_t dim = idx->dimension;
    size_t pend[4];
    size_t np = 0;
    int late = !range && *heap_size == cap && ivf_walk_distance_first(w, dim);
    for (size_t p = 0; p <= l->size; ++p) {
        if (p < l->size) {
            if (l->deleted[p] || (!late && !ivf_walk_pass(w, l->meta[p]))) continue;
            pend[np++] = p;
            if (np < 4) continue;
        }
        if (np == 0) break;
        gv_search_work_add(np, 0);
        float d[4];
        if (np == 4) {
            gv_distance_batch4(q, l->data + pend[0] * dim, l->data + pend[1] * dim,
                               l->data + pend[2] * dim, l->data + pend[3] * dim,
                               dim, dt, &d[0], &d[1], &d[2], &d[3]);
        } else {
            for (size_t j = 0; j < np; ++j) d[j] = gv_distance_raw(q, l->data + pend[j] * dim, dim, dt);
        }
        for (size_t j = 0; j < np; ++j) {
            if (isnan(d[j]) || (late && !ivf_walk_near_pass(w, d[j], heap[0].dist, l->meta[pend[j]]))) continue;
            ivf_walk_score(w, d[j]);
            if (range && d[j] > radius) continue;
            w->idle.improved |= range;
            ivfflat_heap_push(heap, heap_size, cap, (GV_IVFFlatHeapItem){d[j], li, pend[j]});
        }
        np = 0;
    }
}

/** Shared k-NN / range body: probe lists, keep the best @p cap rows, emit ascending. */
static int ivfflat_query(GV_IVFFlatIndex *idx, const GV_Vector *query, size_t cap,
                         int range, float radius, GV_SearchResult *results,
                         GV_DistanceType dt, const char *fk, const char *fv) {
    if (cap > idx->total_count) cap = idx->total_count;

    size_t nprobe = gv_search_override_nprobe() ? gv_search_override_nprobe() : idx->config.nprobe;
    GV_IVFWalk w;
    if (ivf_walk_init(&w, query->data, idx->centroids, idx->config.nlist, idx->dimension, nprobe,
                      idx->config.use_cosine, dt, range ? 1 : cap, fk, fv) != 0) return -1;
    GV_IVFFlatHeapItem *heap = (GV_IVFFlatHeapItem *)gv_alloc(cap * sizeof(GV_IVFFlatHeapItem));
    if (!heap) {
        ivf_walk_free(&w);
        return -1;
    }
    size_t heap_size = 0;
    for (size_t li; ivf_walk_next(&w, &li);) {
        ivfflat_scan_list(idx, li, query->data, dt, &w, range, radius, heap, &heap_size, cap);
    }
    ivf_walk_free(&w);

    size_t n = heap_size;
    for (size_t i = n; i > 0; i--) {
        GV_IVFFlatHeapItem it = heap[0];
        const GV_IVFFlatList *l = &idx->lists[it.list];
        GV_Vector view = {.dimension = idx->dimension, .data = l->data + it.pos * idx->dimension,
                          .metadata = l->meta[it.pos]};
        ivf_fill_result(&results[i - 1], &view, l->ids[it.pos], it.dist);
        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) ivfflat_heap_sift_down(heap, heap_size, 0);
    }
    gv_free(heap);
    return (int)n;
}

int ivfflat_search(void *index, const GV_Vector *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type,
                   const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    if (!idx->trained || query->dimension != idx->dimension) return -1;
    if (k == 0 || idx->live == 0) return 0;
    return ivfflat_query(idx, query, k, 0, 0.0f, results, distance_type, filter_key, filter_value);
}

int ivfflat_range_search(void *index, const GV_Vector *query, float radius,
                         GV_SearchResult *results, size_t max_results,
                         GV_DistanceType distance_type,
                         const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results || isnan(radius)) return -1;
    if (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    if (!idx->trained || query->dimension != idx->dimension) return -1;
    if (max_results == 0 || idx->live == 0) return 0;
    return ivfflat_query(idx, query, max_results, 1, radius, results, distance_type,
                         filter_key, filter_value);
}

int ivfflat_is_trained(const void *index) {
    if (!index) return 0;
    return ((const GV_IVFFlatIndex *)index)->trained;
}

void ivfflat_destroy(void *index) {
    if (!index) return;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    if (idx->lists) {
        for (size_t i = 0; i < idx->config.nlist; i++) ivfflat_list_free(&idx->lists[i]);
        gv_free(idx->lists);
    }
    ivf_loc_free(&idx->loc);
    gv_free(idx->centroids);
    gv_free(idx);
}

size_t ivfflat_count(const void *index) {
    return index ? ((const GV_IVFFlatIndex *)index)->live : 0;
}

void ivfflat_set_nprobe(void *index, size_t nprobe) {
    if (!index) return;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    idx->config.nprobe = ivf_resolve_nprobe(nprobe, idx->config.nlist);
}

size_t ivfflat_get_nprobe(const void *index) {
    return index ? ((const GV_IVFFlatIndex *)index)->config.nprobe : 0;
}

int ivfflat_delete(void *index, size_t entry_index) {
    if (!index) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    size_t li, pos;
    if (ivfflat_find(idx, entry_index, &li, &pos) != 0) return -1;
    if (idx->lists[li].deleted[pos]) return -1;
    idx->lists[li].deleted[pos] = 1;
    idx->live--;
    return 0;
}

int ivfflat_update(void *index, size_t entry_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    if (dimension != idx->dimension) return -1;
    size_t li, pos;
    if (ivfflat_find(idx, entry_index, &li, &pos) != 0) return -1;
    GV_IVFFlatList *l = &idx->lists[li];
    if (l->deleted[pos]) return -1;

    size_t target = li;
    if (idx->trained) {
        float *scratch = (float *)gv_alloc(dimension * sizeof(float));
        if (!scratch) return -1;
        target = ivfflat_assign(idx, idx->centroids, new_data, scratch);
        gv_free(scratch);
    }
    if (target == li) {
        memcpy(l->data + pos * dimension, new_data, dimension * sizeof(float));
        return 0;
    }
    GV_IVFFlatList *dst = &idx->lists[target];
    if (ivfflat_list_append(dst, dimension, new_data, entry_index, l->meta[pos], 0) != 0) return -1;
    ivf_loc_set(&idx->loc, entry_index, target, dst->size - 1);
    ivfflat_list_remove(idx, li, pos);
    return 0;
}

int ivfflat_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) return -1;
    const GV_IVFFlatIndex *idx = (const GV_IVFFlatIndex *)index;
    (void)version;

    if (write_u32(out, (uint32_t)idx->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nprobe) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.use_cosine) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->next_id) != 0) return -1;

    if (idx->trained) {
        size_t centroid_floats = idx->config.nlist * idx->dimension;
        if (fwrite(idx->centroids, sizeof(float), centroid_floats, out) != centroid_floats) return -1;
    }

    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;
    for (size_t i = 0; i < idx->config.nlist; i++) {
        const GV_IVFFlatList *l = &idx->lists[i];
        if (write_u32(out, (uint32_t)l->size) != 0) return -1;
        for (size_t p = 0; p < l->size; ++p) {
            GV_Vector view = {.dimension = idx->dimension, .data = l->data + p * idx->dimension,
                              .metadata = l->meta[p]};
            if (ivf_write_entry(out, l->ids[p], l->deleted[p], &view, idx->dimension) != 0) return -1;
        }
    }
    return 0;
}

int ivfflat_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (!index_ptr || !in) return -1;
    (void)version;

    uint32_t file_dim = 0, nlist = 0, nprobe = 0, train_iters = 0, use_cosine = 0;
    uint32_t trained = 0, next_id = 0;
    if (read_u32(in, &file_dim) != 0) return -1;
    if (read_u32(in, &nlist) != 0) return -1;
    if (read_u32(in, &nprobe) != 0) return -1;
    if (read_u32(in, &train_iters) != 0) return -1;
    if (read_u32(in, &use_cosine) != 0) return -1;
    if (read_u32(in, &trained) != 0) return -1;
    if (read_u32(in, &next_id) != 0) return -1;

    if (file_dim == 0 || (nlist == 0 && trained) || trained > 1 || use_cosine > 1) return -1;
    if (dimension != 0 && dimension != (size_t)file_dim) return -1;
    size_t centroid_floats;
    if (ivf_mul3_size(nlist, file_dim, sizeof(float), &centroid_floats) != 0) return -1;
    if (!ivf_load_sizes_plausible(in, nlist, centroid_floats, (int)trained)) return -1;
    centroid_floats /= sizeof(float);

    GV_IVFFlatConfig config = {
        .nlist = nlist,
        .nprobe = nprobe,
        .train_iters = train_iters,
        .use_cosine = (int)use_cosine
    };
    void *index = ivfflat_create((size_t)file_dim, &config);
    if (!index) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    idx->trained = (int)trained;

    if (trained && fread(idx->centroids, sizeof(float), centroid_floats, in) != centroid_floats) {
        ivfflat_destroy(index);
        return -1;
    }

    uint32_t num_lists = 0;
    if (read_u32(in, &num_lists) != 0 || num_lists != nlist) {
        ivfflat_destroy(index);
        return -1;
    }

    float *data = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!data) { ivfflat_destroy(index); return -1; }
    size_t id_limit = ivf_load_id_limit(in, 8 + idx->dimension * sizeof(float));
    if (next_id > id_limit) goto fail;
    for (size_t i = 0; i < nlist; i++) {
        uint32_t list_count = 0;
        if (read_u32(in, &list_count) != 0) goto fail;
        for (uint32_t j = 0; j < list_count; j++) {
            uint32_t entry_id = 0, deleted = 0;
            size_t dl, dp;
            if (read_u32(in, &entry_id) != 0 || read_u32(in, &deleted) != 0 || deleted > 1 ||
                entry_id >= id_limit)
                goto fail;
            if (ivf_loc_get(&idx->loc, entry_id, &dl, &dp) == 0) goto fail;
            if (fread(data, sizeof(float), idx->dimension, in) != idx->dimension) goto fail;
            GV_Vector tmp = {.dimension = idx->dimension, .data = data, .metadata = NULL};
            if (read_metadata_into_vector(in, &tmp) != 0) { metadata_free(tmp.metadata); goto fail; }
            if (ivfflat_add(idx, i, data, entry_id, tmp.metadata, deleted != 0) != 0) {
                metadata_free(tmp.metadata);
                goto fail;
            }
        }
    }
    if ((size_t)next_id > idx->next_id) idx->next_id = (size_t)next_id;
    gv_free(data);
    *index_ptr = index;
    return 0;

fail:
    gv_free(data);
    ivfflat_destroy(index);
    return -1;
}

float ivfflat_compute_inertia(const void *index) {
    if (!index) return -1.0f;
    const GV_IVFFlatIndex *idx = (const GV_IVFFlatIndex *)index;
    if (!idx->trained) return -1.0f;

    float *scratch = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!scratch) return -1.0f;
    double sum = 0.0;
    size_t count = 0;
    for (size_t c = 0; c < idx->config.nlist; c++) {
        const float *centroid = idx->centroids + c * idx->dimension;
        const GV_IVFFlatList *l = &idx->lists[c];
        for (size_t p = 0; p < l->size; ++p) {
            if (l->deleted[p]) continue;
            const float *v = ivf_coarse_query(l->data + p * idx->dimension, idx->dimension,
                                              idx->config.use_cosine, scratch);
            sum += (double)gv_l2sq_raw(v, centroid, idx->dimension);
            count++;
        }
    }
    gv_free(scratch);
    if (count == 0) return 0.0f;
    return (float)(sum / (double)count);
}

float *ivfflat_snapshot_live(const void *index, size_t *out_count) {
    if (!index || !out_count) return NULL;
    const GV_IVFFlatIndex *idx = (const GV_IVFFlatIndex *)index;
    if (!idx->trained) return NULL;
    size_t live = ivfflat_count(index);
    size_t bytes;
    if (live == 0 || ivf_mul3_size(live, idx->dimension, sizeof(float), &bytes) != 0) return NULL;
    float *buf = (float *)gv_alloc(bytes);
    if (!buf) return NULL;
    size_t pos = 0;
    for (size_t c = 0; c < idx->config.nlist; c++) {
        const GV_IVFFlatList *l = &idx->lists[c];
        for (size_t p = 0; p < l->size; ++p) {
            if (l->deleted[p]) continue;
            float *dst = buf + pos * idx->dimension;
            memcpy(dst, l->data + p * idx->dimension, idx->dimension * sizeof(float));
            if (idx->config.use_cosine) ivf_normalize(dst, idx->dimension);
            pos++;
        }
    }
    *out_count = live;
    return buf;
}

size_t ivfflat_nlist(const void *index) {
    return index ? ((const GV_IVFFlatIndex *)index)->config.nlist : 0;
}

int ivfflat_apply_centroids(void *index, const float *centroids, size_t nlist) {
    if (!index || !centroids) return -1;
    GV_IVFFlatIndex *idx = (GV_IVFFlatIndex *)index;
    if (!idx->trained || nlist != idx->config.nlist) return -1;
    const size_t dim = idx->dimension;

    GV_IVFFlatList *nl = (GV_IVFFlatList *)gv_calloc(nlist, sizeof(GV_IVFFlatList));
    float *scratch = (float *)gv_alloc(dim * sizeof(float));
    if (!nl || !scratch) { gv_free(nl); gv_free(scratch); return -1; }

    size_t live = 0;
    for (size_t c = 0; c < nlist; c++) {
        GV_IVFFlatList *l = &idx->lists[c];
        for (size_t p = 0; p < l->size; ++p) {
            if (l->deleted[p]) continue;
            const float *v = l->data + p * dim;
            size_t t = ivfflat_assign(idx, centroids, v, scratch);
            if (ivfflat_list_append(&nl[t], dim, v, l->ids[p], l->meta[p], 0) != 0) {
                for (size_t j = 0; j < nlist; ++j) {
                    gv_free(nl[j].data); gv_free(nl[j].ids); gv_free(nl[j].meta); gv_free(nl[j].deleted);
                }
                gv_free(nl);
                gv_free(scratch);
                return -1;
            }
            live++;
        }
    }
    gv_free(scratch);

    for (size_t c = 0; c < nlist; c++) {
        GV_IVFFlatList *l = &idx->lists[c];
        for (size_t p = 0; p < l->size; ++p) {
            if (l->deleted[p]) ivf_loc_clear(&idx->loc, l->ids[p]);
            else l->meta[p] = NULL;
        }
        ivfflat_list_free(l);
    }
    gv_free(idx->lists);
    idx->lists = nl;
    for (size_t c = 0; c < nlist; c++) {
        for (size_t p = 0; p < nl[c].size; ++p) ivf_loc_set(&idx->loc, nl[c].ids[p], c, p);
    }
    memcpy(idx->centroids, centroids, nlist * dim * sizeof(float));
    idx->total_count = live;
    idx->live = live;
    return 0;
}

size_t ivfflat_next_id(const void *index) {
    return index ? ((const GV_IVFFlatIndex *)index)->next_id : 0;
}
