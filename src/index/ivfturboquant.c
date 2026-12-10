#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivfturboquant.h"
#include "index/ivf_base.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/heap.h"
#include "core/utils.h"

typedef struct GV_IVFTurboQuantEntry {
    GV_Vector *vector;
    GV_TurboQuantCode *code;
    size_t id;
    int deleted;
    struct GV_IVFTurboQuantEntry *next;
} GV_IVFTurboQuantEntry;

typedef struct {
    size_t dimension;
    GV_IVFTurboQuantConfig config;
    float *centroids;
    GV_TurboQuantizer *quantizer;
    GV_IVFTurboQuantEntry **lists;
    size_t *list_sizes;
    int trained;
    size_t total_count;
    size_t next_id;
} GV_IVFTurboQuantIndex;

typedef struct {
    float dist;
    size_t id;
    GV_IVFTurboQuantEntry *entry;
} GV_IVFTurboQuantHeapItem;

GV_HEAP_DEFINE(ivfturboquant_heap, GV_IVFTurboQuantHeapItem)

static void ivfturboquant_default_config(size_t dimension, GV_IVFTurboQuantConfig *cfg) {
    cfg->nlist = 64;
    cfg->nprobe = 4;
    cfg->train_iters = 15;
    cfg->use_cosine = 0;
    cfg->default_rerank = 200;
    cfg->turbo.bits = 8;
    cfg->turbo.projections = dimension / 4;
    if (cfg->turbo.projections == 0) {
        cfg->turbo.projections = 2;
    }
    cfg->turbo.seed = 42;
    cfg->turbo.use_qjl = 1;
    cfg->turbo.rotation = GV_TURBOQUANT_ROTATION_AUTO;
}

/** Distance from @p q to @p entry into *out; returns 0, or -1 on error. */
static int ivfturboquant_entry_distance(const GV_IVFTurboQuantIndex *idx,
                                        const float *q,
                                        const GV_IVFTurboQuantEntry *entry,
                                        GV_DistanceType distance_type,
                                        const GV_TurboQuantQuery *prepared,
                                        int exact, float *out) {
    if (entry == NULL) {
        return -1;
    }
    int approx_ok = distance_type == GV_DISTANCE_EUCLIDEAN || distance_type == GV_DISTANCE_COSINE ||
                    distance_type == GV_DISTANCE_DOT_PRODUCT;
    float d;
    if (!exact && approx_ok && entry->code != NULL && idx->quantizer != NULL && prepared != NULL) {
        d = turboquant_distance_prepared(idx->quantizer, entry->code, prepared, distance_type);
        if (distance_type == GV_DISTANCE_EUCLIDEAN) d = sqrtf(d > 0.0f ? d : 0.0f);
    } else if (entry->vector != NULL && entry->vector->data != NULL) {
        d = ivf_vec_distance(q, entry->vector->data, idx->dimension, distance_type);
    } else {
        return -1;
    }
    if (isnan(d)) {
        return -1;
    }
    *out = d;
    return 0;
}

/** Inverted list for @p vec, normalising first when the index is cosine. */
static size_t ivfturboquant_assign(const GV_IVFTurboQuantIndex *idx, const float *centroids, const float *vec) {
    return ivf_assign_list(vec, centroids, idx->config.nlist, idx->dimension, idx->config.use_cosine);
}

/** Probe the nearest lists for @p q; returns a gv_alloc'd id array (count in *np) or NULL. */
static size_t *ivfturboquant_probe(const GV_IVFTurboQuantIndex *idx, const float *q, GV_DistanceType dt, size_t *np) {
    return ivf_probe_lists(q, idx->centroids, idx->config.nlist, idx->dimension, idx->config.nprobe,
                           idx->config.use_cosine || dt == GV_DISTANCE_COSINE, np);
}

static void ivfturboquant_copy_result(GV_SearchResult *out, const GV_IVFTurboQuantEntry *entry,
                                      float dist) {
    ivf_fill_result(out, entry->vector, entry->id, dist);
}

void *ivfturboquant_create(size_t dimension, const GV_IVFTurboQuantConfig *config) {
    if (dimension == 0 || dimension % 2 != 0) {
        return NULL;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)gv_calloc(1, sizeof(GV_IVFTurboQuantIndex));
    if (!idx) {
        return NULL;
    }

    idx->dimension = dimension;

    if (config) {
        idx->config = *config;
    } else {
        ivfturboquant_default_config(dimension, &idx->config);
    }

    if (idx->config.nlist == 0) {
        gv_free(idx);
        return NULL;
    }
    if (idx->config.nprobe == 0) idx->config.nprobe = 1;
    if (idx->config.nprobe > idx->config.nlist) {
        idx->config.nprobe = idx->config.nlist;
    }

    size_t cbytes;
    if (ivf_mul3_size(idx->config.nlist, dimension, sizeof(float), &cbytes) != 0) {
        gv_free(idx);
        return NULL;
    }
    idx->centroids = (float *)gv_alloc(cbytes);
    idx->lists = (GV_IVFTurboQuantEntry **)gv_calloc(idx->config.nlist, sizeof(GV_IVFTurboQuantEntry *));
    idx->list_sizes = (size_t *)gv_calloc(idx->config.nlist, sizeof(size_t));

    if (!idx->centroids || !idx->lists || !idx->list_sizes) {
        gv_free(idx->centroids);
        gv_free(idx->lists);
        gv_free(idx->list_sizes);
        gv_free(idx);
        return NULL;
    }

    idx->quantizer = turboquant_create(dimension, &idx->config.turbo);
    if (idx->quantizer == NULL) {
        gv_free(idx->centroids);
        gv_free(idx->lists);
        gv_free(idx->list_sizes);
        gv_free(idx);
        return NULL;
    }

    idx->trained = 0;
    idx->total_count = 0;
    idx->next_id = 0;

    return idx;
}

int ivfturboquant_train(void *index, const float *data, size_t count) {
    if (!index || !data || count == 0) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (count < idx->config.nlist) {
        return -1;
    }

    float *train_buf = ivf_prepare_training_buffer(data, count, idx->dimension,
                                                   idx->config.use_cosine);
    if (!train_buf) {
        return -1;
    }

    if (ivf_train_centroids(train_buf, count, idx->dimension, idx->config.nlist,
                            idx->config.train_iters, idx->centroids) != 0) {
        gv_free(train_buf);
        return -1;
    }

    gv_free(train_buf);
    idx->trained = 1;
    return 0;
}

int ivfturboquant_insert(void *index, GV_Vector *vector) {
    if (!index || !vector) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || vector->dimension != idx->dimension || idx->quantizer == NULL) {
        return -1;
    }

    size_t best_list = ivfturboquant_assign(idx, idx->centroids, vector->data);

    GV_IVFTurboQuantEntry *entry = (GV_IVFTurboQuantEntry *)gv_alloc(sizeof(GV_IVFTurboQuantEntry));
    if (!entry) {
        return -1;
    }

    entry->vector = vector;
    entry->code = turboquant_encode(idx->quantizer, vector->data);
    if (entry->code == NULL) {
        gv_free(entry);
        return -1;
    }

    entry->id = idx->next_id++;
    entry->deleted = 0;
    entry->next = idx->lists[best_list];
    idx->lists[best_list] = entry;
    idx->list_sizes[best_list]++;
    idx->total_count++;

    return 0;
}

int ivfturboquant_search(void *index, const GV_Vector *query, size_t k,
                         GV_SearchResult *results, GV_DistanceType distance_type,
                         const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || query->dimension != idx->dimension || idx->quantizer == NULL) {
        return -1;
    }
    if (k == 0 || idx->total_count == 0) {
        return 0;
    }

    GV_TurboQuantQuery prepared;
    if (turboquant_prepare_query(idx->quantizer, query->data, &prepared) != 0) {
        return -1;
    }

    size_t heap_cap = k;
    if (idx->config.default_rerank > heap_cap) {
        heap_cap = idx->config.default_rerank;
    }

    size_t nprobe = 0;
    size_t *probe_lists = ivfturboquant_probe(idx, query->data, distance_type, &nprobe);
    GV_IVFTurboQuantHeapItem *heap = (GV_IVFTurboQuantHeapItem *)gv_alloc(
        heap_cap * sizeof(GV_IVFTurboQuantHeapItem));
    if (!heap || !probe_lists) {
        gv_free(heap);
        gv_free(probe_lists);
        turboquant_query_destroy(&prepared);
        return -1;
    }

    size_t heap_size = 0;
    for (size_t i = 0; i < nprobe; i++) {
        GV_IVFTurboQuantEntry *entry = idx->lists[probe_lists[i]];
        while (entry) {
            float dist;
            if (!entry->deleted &&
                metadata_match(entry->vector->metadata, filter_key, filter_value) &&
                ivfturboquant_entry_distance(idx, query->data, entry, distance_type,
                                             &prepared, 0, &dist) == 0) {
                ivfturboquant_heap_push(heap, &heap_size, heap_cap,
                                        (GV_IVFTurboQuantHeapItem){dist, entry->id, entry});
            }
            entry = entry->next;
        }
    }
    gv_free(probe_lists);
    turboquant_query_destroy(&prepared);

    size_t found = heap_size;
    if (found == 0) {
        gv_free(heap);
        return 0;
    }
    GV_IVFTurboQuantHeapItem *candidates = (GV_IVFTurboQuantHeapItem *)gv_alloc(
        found * sizeof(GV_IVFTurboQuantHeapItem));
    if (!candidates) {
        gv_free(heap);
        return -1;
    }

    for (size_t i = found; i > 0; i--) {
        candidates[i - 1] = heap[0];
        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            ivfturboquant_heap_sift_down(heap, heap_size, 0);
        }
    }
    gv_free(heap);

    /* Rerank the top `rr` with exact distances and rank only within that window,
     * never mixing exact and approximate distances. Rerank at least k. */
    size_t sel_window = found;
    if (idx->config.default_rerank > 0) {
        size_t rr = idx->config.default_rerank;
        if (rr < k) rr = k;
        if (rr > found) rr = found;
        for (size_t i = 0; i < rr; ++i) {
            float exact;
            if (ivfturboquant_entry_distance(idx, query->data, candidates[i].entry,
                                             distance_type, NULL, 1, &exact) == 0) {
                candidates[i].dist = exact;
            }
        }
        sel_window = rr;
    }

    size_t result_count = (sel_window < k) ? sel_window : k;
    for (size_t i = 0; i < result_count; ++i) {
        size_t minj = i;
        for (size_t j = i + 1; j < sel_window; ++j) {
            if (candidates[j].dist < candidates[minj].dist) {
                minj = j;
            }
        }
        if (minj != i) {
            GV_IVFTurboQuantHeapItem tmp = candidates[i];
            candidates[i] = candidates[minj];
            candidates[minj] = tmp;
        }
        ivfturboquant_copy_result(&results[i], candidates[i].entry, candidates[i].dist);
    }

    gv_free(candidates);
    return (int)result_count;
}

int ivfturboquant_range_search(void *index, const GV_Vector *query, float radius,
                               GV_SearchResult *results, size_t max_results,
                               GV_DistanceType distance_type,
                               const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results || isnan(radius)) {
        return -1;
    }
    if (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || query->dimension != idx->dimension) {
        return -1;
    }
    if (max_results == 0 || idx->total_count == 0) {
        return 0;
    }

    size_t nprobe = 0;
    size_t *probe_lists = ivfturboquant_probe(idx, query->data, distance_type, &nprobe);
    if (!probe_lists) {
        return -1;
    }

    size_t found = 0;
    for (size_t i = 0; i < nprobe && found < max_results; i++) {
        GV_IVFTurboQuantEntry *entry = idx->lists[probe_lists[i]];
        while (entry && found < max_results) {
            float dist;
            if (!entry->deleted &&
                metadata_match(entry->vector->metadata, filter_key, filter_value) &&
                ivfturboquant_entry_distance(idx, query->data, entry, distance_type, NULL, 1, &dist) == 0 &&
                dist <= radius) {
                ivfturboquant_copy_result(&results[found], entry, dist);
                found++;
            }
            entry = entry->next;
        }
    }

    gv_free(probe_lists);
    return (int)found;
}

int ivfturboquant_is_trained(const void *index) {
    if (!index) {
        return 0;
    }
    const GV_IVFTurboQuantIndex *idx = (const GV_IVFTurboQuantIndex *)index;
    return idx->trained;
}

void ivfturboquant_destroy(void *index) {
    if (!index) {
        return;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;

    if (idx->lists) {
        for (size_t i = 0; i < idx->config.nlist; i++) {
            GV_IVFTurboQuantEntry *entry = idx->lists[i];
            while (entry) {
                GV_IVFTurboQuantEntry *next = entry->next;
                if (entry->vector) {
                    vector_destroy(entry->vector);
                }
                if (entry->code) {
                    turboquant_code_destroy(entry->code);
                }
                gv_free(entry);
                entry = next;
            }
        }
        gv_free(idx->lists);
    }

    if (idx->quantizer) {
        turboquant_destroy(idx->quantizer);
    }

    gv_free(idx->centroids);
    gv_free(idx->list_sizes);
    gv_free(idx);
}

size_t ivfturboquant_count(const void *index) {
    if (!index) {
        return 0;
    }
    const GV_IVFTurboQuantIndex *idx = (const GV_IVFTurboQuantIndex *)index;

    size_t count = 0;
    for (size_t i = 0; i < idx->config.nlist; i++) {
        GV_IVFTurboQuantEntry *entry = idx->lists[i];
        while (entry) {
            if (!entry->deleted) {
                count++;
            }
            entry = entry->next;
        }
    }
    return count;
}

void ivfturboquant_set_nprobe(void *index, size_t nprobe) {
    if (index) ((GV_IVFTurboQuantIndex *)index)->config.nprobe = nprobe;
}

size_t ivfturboquant_get_nprobe(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->config.nprobe : 0;
}

int ivfturboquant_delete(void *index, size_t entry_index) {
    if (!index) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    for (size_t i = 0; i < idx->config.nlist; i++) {
        GV_IVFTurboQuantEntry *entry = idx->lists[i];
        while (entry) {
            if (entry->id == entry_index) {
                if (entry->deleted) {
                    return -1;
                }
                entry->deleted = 1;
                return 0;
            }
            entry = entry->next;
        }
    }
    return -1;
}

int ivfturboquant_update(void *index, size_t entry_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (dimension != idx->dimension || idx->quantizer == NULL) {
        return -1;
    }

    for (size_t i = 0; i < idx->config.nlist; i++) {
        GV_IVFTurboQuantEntry **link = &idx->lists[i];
        while (*link) {
            GV_IVFTurboQuantEntry *entry = *link;
            if (entry->id == entry_index) {
                if (entry->deleted || entry->vector == NULL || entry->vector->data == NULL) {
                    return -1;
                }
                GV_TurboQuantCode *code = turboquant_encode(idx->quantizer, new_data);
                if (code == NULL) {
                    return -1;
                }
                memcpy(entry->vector->data, new_data, dimension * sizeof(float));
                if (entry->code) {
                    turboquant_code_destroy(entry->code);
                }
                entry->code = code;
                size_t target = idx->trained ? ivfturboquant_assign(idx, idx->centroids, new_data) : i;
                if (target != i) {
                    *link = entry->next;
                    idx->list_sizes[i]--;
                    entry->next = idx->lists[target];
                    idx->lists[target] = entry;
                    idx->list_sizes[target]++;
                }
                return 0;
            }
            link = &entry->next;
        }
    }
    return -1;
}

int ivfturboquant_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) {
        return -1;
    }
    (void)version;

    const GV_IVFTurboQuantIndex *idx = (const GV_IVFTurboQuantIndex *)index;

    if (write_u32(out, (uint32_t)idx->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nprobe) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.use_cosine) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.default_rerank) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.turbo.bits) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.turbo.projections) != 0) return -1;
    if (write_u32(out, (uint32_t)(idx->config.turbo.seed & 0xFFFFFFFFu)) != 0) return -1;
    if (write_u32(out, (uint32_t)(idx->config.turbo.seed >> 32)) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.turbo.use_qjl) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.turbo.rotation) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->next_id) != 0) return -1;

    if (idx->trained) {
        size_t centroid_floats = idx->config.nlist * idx->dimension;
        if (fwrite(idx->centroids, sizeof(float), centroid_floats, out) != centroid_floats) {
            return -1;
        }
    }

    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;

    for (size_t i = 0; i < idx->config.nlist; i++) {
        uint32_t list_count = 0;
        GV_IVFTurboQuantEntry *entry = idx->lists[i];
        while (entry) {
            list_count++;
            entry = entry->next;
        }

        if (write_u32(out, list_count) != 0) return -1;

        entry = idx->lists[i];
        while (entry) {
            if (ivf_write_entry(out, entry->id, entry->deleted, entry->vector, idx->dimension) != 0) return -1;
            entry = entry->next;
        }
    }

    return 0;
}

int ivfturboquant_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (!index_ptr || !in) {
        return -1;
    }
    (void)version;

    uint32_t file_dim = 0, nlist = 0, nprobe = 0, train_iters = 0;
    uint32_t use_cosine = 0, default_rerank = 0;
    uint32_t turbo_bits = 0, turbo_projections = 0;
    uint32_t turbo_seed_lo = 0, turbo_seed_hi = 0;
    uint32_t turbo_use_qjl = 0, turbo_rotation = 0;
    uint32_t trained = 0, next_id = 0;

    if (read_u32(in, &file_dim) != 0) return -1;
    if (read_u32(in, &nlist) != 0) return -1;
    if (read_u32(in, &nprobe) != 0) return -1;
    if (read_u32(in, &train_iters) != 0) return -1;
    if (read_u32(in, &use_cosine) != 0) return -1;
    if (read_u32(in, &default_rerank) != 0) return -1;
    if (read_u32(in, &turbo_bits) != 0) return -1;
    if (read_u32(in, &turbo_projections) != 0) return -1;
    if (read_u32(in, &turbo_seed_lo) != 0) return -1;
    if (read_u32(in, &turbo_seed_hi) != 0) return -1;
    if (read_u32(in, &turbo_use_qjl) != 0) return -1;
    if (read_u32(in, &turbo_rotation) != 0) return -1;
    if (read_u32(in, &trained) != 0) return -1;
    if (read_u32(in, &next_id) != 0) return -1;

    if (dimension != 0 && dimension != (size_t)file_dim) {
        return -1;
    }
    if (file_dim == 0 || nlist == 0 || trained > 1 || use_cosine > 1 || turbo_use_qjl > 1 ||
        turbo_bits < 2 || turbo_bits > 16 || turbo_rotation > (uint32_t)GV_TURBOQUANT_ROTATION_QR) {
        return -1;
    }
    size_t centroid_bytes;
    if (ivf_mul3_size(nlist, file_dim, sizeof(float), &centroid_bytes) != 0) {
        return -1;
    }
    if (!ivf_load_sizes_plausible(in, 0, centroid_bytes, (int)trained)) return -1;

    GV_IVFTurboQuantConfig config = {
        .nlist = nlist,
        .nprobe = nprobe,
        .train_iters = train_iters,
        .use_cosine = (int)use_cosine,
        .default_rerank = default_rerank,
        .turbo = {
            .bits = (uint8_t)turbo_bits,
            .projections = turbo_projections,
            .seed = ((uint64_t)turbo_seed_hi << 32) | turbo_seed_lo,
            .use_qjl = (int)turbo_use_qjl,
            .rotation = (GV_TurboQuantRotation)turbo_rotation
        }
    };

    void *index = ivfturboquant_create((size_t)file_dim, &config);
    if (!index) {
        return -1;
    }

    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    idx->trained = (int)trained;
    idx->next_id = (size_t)next_id;

    if (trained) {
        /* Guard the file-controlled nlist*dimension against overflow before the
         * fread (create may have under-allocated centroids on a wrapped size). */
        if (idx->dimension != 0 && idx->config.nlist > SIZE_MAX / idx->dimension) {
            ivfturboquant_destroy(index);
            return -1;
        }
        size_t centroid_floats = idx->config.nlist * idx->dimension;
        if (centroid_floats > SIZE_MAX / sizeof(float)) {
            ivfturboquant_destroy(index);
            return -1;
        }
        if (fread(idx->centroids, sizeof(float), centroid_floats, in) != centroid_floats) {
            ivfturboquant_destroy(index);
            return -1;
        }
    }

    uint32_t num_lists = 0;
    if (read_u32(in, &num_lists) != 0) {
        ivfturboquant_destroy(index);
        return -1;
    }
    if (num_lists != nlist) {
        ivfturboquant_destroy(index);
        return -1;
    }

    for (size_t i = 0; i < nlist; i++) {
        uint32_t list_count = 0;
        if (read_u32(in, &list_count) != 0) {
            ivfturboquant_destroy(index);
            return -1;
        }

        GV_IVFTurboQuantEntry **tail = &idx->lists[i];
        for (uint32_t j = 0; j < list_count; j++) {
            uint32_t entry_id = 0, deleted = 0;
            if (read_u32(in, &entry_id) != 0) {
                ivfturboquant_destroy(index);
                return -1;
            }
            if (read_u32(in, &deleted) != 0) {
                ivfturboquant_destroy(index);
                return -1;
            }

            float *data = (float *)gv_alloc(idx->dimension * sizeof(float));
            if (!data) {
                ivfturboquant_destroy(index);
                return -1;
            }
            if (fread(data, sizeof(float), idx->dimension, in) != idx->dimension) {
                gv_free(data);
                ivfturboquant_destroy(index);
                return -1;
            }

            GV_Vector *vec = vector_create_from_data(idx->dimension, data);
            gv_free(data);
            if (!vec) {
                ivfturboquant_destroy(index);
                return -1;
            }

            GV_IVFTurboQuantEntry *entry = (GV_IVFTurboQuantEntry *)gv_alloc(sizeof(GV_IVFTurboQuantEntry));
            if (!entry) {
                vector_destroy(vec);
                ivfturboquant_destroy(index);
                return -1;
            }

            entry->vector = vec;
            entry->id = (size_t)entry_id;
            entry->deleted = (int)deleted;
            entry->next = NULL;
            entry->code = turboquant_encode(idx->quantizer, vec->data);
            if (entry->code == NULL) {
                vector_destroy(vec);
                gv_free(entry);
                ivfturboquant_destroy(index);
                return -1;
            }

            if (read_metadata_into_vector(in, vec) != 0) {
                turboquant_code_destroy(entry->code);
                vector_destroy(vec);
                gv_free(entry);
                ivfturboquant_destroy(index);
                return -1;
            }

            *tail = entry;
            tail = &entry->next;
            idx->list_sizes[i]++;
            idx->total_count++;
        }
    }

    *index_ptr = index;
    return 0;
}

/** Free one entry with its vector and code. */
static void ivfturboquant_entry_free(GV_IVFTurboQuantEntry *entry) {
    if (entry->vector) vector_destroy(entry->vector);
    if (entry->code) turboquant_code_destroy(entry->code);
    gv_free(entry);
}

size_t ivfturboquant_nlist(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->config.nlist : 0;
}

float *ivfturboquant_snapshot_live(const void *index, size_t *out_count) {
    if (!index || !out_count) return NULL;
    const GV_IVFTurboQuantIndex *idx = (const GV_IVFTurboQuantIndex *)index;
    if (!idx->trained) return NULL;
    size_t live = ivfturboquant_count(index);
    size_t bytes;
    if (live == 0 || ivf_mul3_size(live, idx->dimension, sizeof(float), &bytes) != 0) return NULL;
    float *buf = (float *)gv_alloc(bytes);
    if (!buf) return NULL;
    size_t pos = 0;
    for (size_t c = 0; c < idx->config.nlist; c++) {
        for (const GV_IVFTurboQuantEntry *e = idx->lists[c]; e; e = e->next) {
            if (e->deleted) continue;
            float *dst = buf + pos * idx->dimension;
            memcpy(dst, e->vector->data, idx->dimension * sizeof(float));
            if (idx->config.use_cosine) ivf_normalize(dst, idx->dimension);
            pos++;
        }
    }
    *out_count = live;
    return buf;
}

int ivfturboquant_apply_centroids(void *index, const float *centroids, size_t nlist) {
    if (!index || !centroids) return -1;
    GV_IVFTurboQuantIndex *idx = (GV_IVFTurboQuantIndex *)index;
    if (!idx->trained || nlist != idx->config.nlist) return -1;
    GV_IVFTurboQuantEntry **nl = (GV_IVFTurboQuantEntry **)gv_calloc(nlist, sizeof(GV_IVFTurboQuantEntry *));
    size_t *ns = (size_t *)gv_calloc(nlist, sizeof(size_t));
    if (!nl || !ns) { gv_free(nl); gv_free(ns); return -1; }
    size_t live = 0;
    for (size_t c = 0; c < nlist; c++) {
        GV_IVFTurboQuantEntry *e = idx->lists[c];
        while (e) {
            GV_IVFTurboQuantEntry *next = e->next;
            if (e->deleted) {
                ivfturboquant_entry_free(e);
            } else {
                size_t t = ivfturboquant_assign(idx, centroids, e->vector->data);
                e->next = nl[t];
                nl[t] = e;
                ns[t]++;
                live++;
            }
            e = next;
        }
    }
    gv_free(idx->lists);
    gv_free(idx->list_sizes);
    idx->lists = nl;
    idx->list_sizes = ns;
    memcpy(idx->centroids, centroids, nlist * idx->dimension * sizeof(float));
    idx->total_count = live;
    return 0;
}

float ivfturboquant_compute_inertia(const void *index) {
    if (!index) return -1.0f;
    const GV_IVFTurboQuantIndex *idx = (const GV_IVFTurboQuantIndex *)index;
    if (!idx->trained) return -1.0f;
    float *scratch = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!scratch) return -1.0f;
    double sum = 0.0;
    size_t count = 0;
    for (size_t c = 0; c < idx->config.nlist; c++) {
        const float *centroid = idx->centroids + c * idx->dimension;
        for (const GV_IVFTurboQuantEntry *e = idx->lists[c]; e; e = e->next) {
            if (e->deleted) continue;
            const float *v = ivf_coarse_query(e->vector->data, idx->dimension, idx->config.use_cosine, scratch);
            float d = ivf_vec_distance(v, centroid, idx->dimension, GV_DISTANCE_EUCLIDEAN);
            sum += (double)d * d;
            count++;
        }
    }
    gv_free(scratch);
    return count ? (float)(sum / (double)count) : 0.0f;
}

size_t ivfturboquant_next_id(const void *index) {
    return index ? ((const GV_IVFTurboQuantIndex *)index)->next_id : 0;
}
