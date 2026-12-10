#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivfsq8.h"
#include "index/ivf_base.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/heap.h"
#include "core/utils.h"

typedef struct GV_IVFSQ8Entry {
    GV_Vector *vector;
    GV_ScalarQuantVector *scalar_quant;
    size_t id;
    int deleted;
    struct GV_IVFSQ8Entry *next;
} GV_IVFSQ8Entry;

typedef struct {
    size_t dimension;
    GV_IVFSQ8Config config;
    float *centroids;
    GV_ScalarQuantVector *scalar_quant_template;
    GV_IVFSQ8Entry **lists;
    size_t *list_sizes;
    int trained;
    size_t total_count;
    size_t next_id;
} GV_IVFSQ8Index;

typedef struct {
    float dist;
    size_t id;
    GV_IVFSQ8Entry *entry;
} GV_IVFSQ8HeapItem;

GV_HEAP_DEFINE(ivfsq8_heap, GV_IVFSQ8HeapItem)

static GV_ScalarQuantVector *ivfsq8_quantize_vector(const float *data, const GV_IVFSQ8Index *idx) {
    const GV_ScalarQuantVector *tmpl = idx->scalar_quant_template;
    if (tmpl == NULL || data == NULL) {
        return NULL;
    }

    GV_ScalarQuantVector *sqv = (GV_ScalarQuantVector *)gv_alloc(sizeof(GV_ScalarQuantVector));
    if (sqv == NULL) {
        return NULL;
    }

    sqv->dimension = idx->dimension;
    sqv->bits = 8;
    sqv->per_dimension = idx->config.per_dimension;
    sqv->bytes_per_vector = tmpl->bytes_per_vector;

    size_t nvals = sqv->per_dimension ? idx->dimension : 1;
    sqv->min_vals = (float *)gv_alloc(nvals * sizeof(float));
    sqv->max_vals = (float *)gv_alloc(nvals * sizeof(float));
    if (sqv->min_vals == NULL || sqv->max_vals == NULL) {
        gv_free(sqv->min_vals);
        gv_free(sqv->max_vals);
        gv_free(sqv);
        return NULL;
    }
    memcpy(sqv->min_vals, tmpl->min_vals, nvals * sizeof(float));
    memcpy(sqv->max_vals, tmpl->max_vals, nvals * sizeof(float));

    sqv->quantized = (uint8_t *)gv_calloc(sqv->bytes_per_vector, sizeof(uint8_t));
    if (sqv->quantized == NULL) {
        gv_free(sqv->min_vals);
        gv_free(sqv->max_vals);
        gv_free(sqv);
        return NULL;
    }

    size_t max_quant = 255;
    for (size_t i = 0; i < idx->dimension; ++i) {
        float min_val = sqv->per_dimension ? sqv->min_vals[i] : sqv->min_vals[0];
        float max_val = sqv->per_dimension ? sqv->max_vals[i] : sqv->max_vals[0];
        float range = max_val - min_val;
        if (range <= 0.0f) {
            continue;
        }
        float normalized = (data[i] - min_val) / range;
        normalized = (normalized < 0.0f) ? 0.0f : (normalized > 1.0f) ? 1.0f : normalized;
        size_t quantized_val = (size_t)(normalized * max_quant + 0.5f);
        if (quantized_val > max_quant) {
            quantized_val = max_quant;
        }
        sqv->quantized[i] = (uint8_t)quantized_val;
    }

    return sqv;
}

/** Distance from @p q to @p entry into *out; returns 0, or -1 on error. */
static int ivfsq8_entry_distance(const GV_IVFSQ8Index *idx, const float *q,
                                 const GV_IVFSQ8Entry *entry, GV_DistanceType distance_type,
                                 int exact, float *scratch, float *out) {
    if (entry == NULL) return -1;
    const float *v = NULL;
    if ((exact || entry->scalar_quant == NULL) && entry->vector != NULL && entry->vector->data != NULL) {
        v = entry->vector->data;
    } else if (entry->scalar_quant != NULL && scratch != NULL &&
               scalar_dequantize(entry->scalar_quant, scratch) == 0) {
        v = scratch;
    }
    if (v == NULL) return -1;
    float d = ivf_vec_distance(q, v, idx->dimension, distance_type);
    if (isnan(d)) return -1;
    *out = d;
    return 0;
}

/** Inverted list for @p vec, normalising first when the index is cosine. */
static size_t ivfsq8_assign(const GV_IVFSQ8Index *idx, const float *centroids, const float *vec) {
    return ivf_assign_list(vec, centroids, idx->config.nlist, idx->dimension, idx->config.use_cosine);
}

/** Probe the nearest lists for @p q; returns a gv_alloc'd id array (count in *np) or NULL. */
static size_t *ivfsq8_probe(const GV_IVFSQ8Index *idx, const float *q, GV_DistanceType dt, size_t *np) {
    return ivf_probe_lists(q, idx->centroids, idx->config.nlist, idx->dimension, idx->config.nprobe,
                           idx->config.use_cosine || dt == GV_DISTANCE_COSINE, np);
}

static void ivfsq8_copy_result(GV_SearchResult *out, const GV_IVFSQ8Entry *entry, float dist) {
    ivf_fill_result(out, entry->vector, entry->id, dist);
}

void *ivfsq8_create(size_t dimension, const GV_IVFSQ8Config *config) {
    if (dimension == 0) {
        return NULL;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)gv_calloc(1, sizeof(GV_IVFSQ8Index));
    if (!idx) {
        return NULL;
    }

    idx->dimension = dimension;

    if (config) {
        idx->config = *config;
    } else {
        idx->config.nlist = 64;
        idx->config.nprobe = 4;
        idx->config.train_iters = 15;
        idx->config.use_cosine = 0;
        idx->config.per_dimension = 0;
        idx->config.default_rerank = 200;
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
    idx->lists = (GV_IVFSQ8Entry **)gv_calloc(idx->config.nlist, sizeof(GV_IVFSQ8Entry *));
    idx->list_sizes = (size_t *)gv_calloc(idx->config.nlist, sizeof(size_t));

    if (!idx->centroids || !idx->lists || !idx->list_sizes) {
        gv_free(idx->centroids);
        gv_free(idx->lists);
        gv_free(idx->list_sizes);
        gv_free(idx);
        return NULL;
    }

    idx->scalar_quant_template = NULL;
    idx->trained = 0;
    idx->total_count = 0;
    idx->next_id = 0;

    return idx;
}

int ivfsq8_train(void *index, const float *data, size_t count) {
    if (!index || !data || count == 0) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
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

    GV_ScalarQuantConfig sq_cfg = {
        .bits = 8,
        .per_dimension = idx->config.per_dimension ? 1 : 0
    };

    if (idx->scalar_quant_template != NULL) {
        scalar_quant_vector_destroy(idx->scalar_quant_template);
        idx->scalar_quant_template = NULL;
    }

    gv_free(train_buf);
    idx->scalar_quant_template = scalar_quantize_train(data, count, idx->dimension, &sq_cfg);

    if (idx->scalar_quant_template == NULL) {
        return -1;
    }

    idx->trained = 1;
    return 0;
}

int ivfsq8_insert(void *index, GV_Vector *vector) {
    if (!index || !vector) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || vector->dimension != idx->dimension) {
        return -1;
    }

    size_t best_list = ivfsq8_assign(idx, idx->centroids, vector->data);

    GV_IVFSQ8Entry *entry = (GV_IVFSQ8Entry *)gv_alloc(sizeof(GV_IVFSQ8Entry));
    if (!entry) {
        return -1;
    }

    entry->vector = vector;
    entry->scalar_quant = ivfsq8_quantize_vector(vector->data, idx);
    if (entry->scalar_quant == NULL) {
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

int ivfsq8_search(void *index, const GV_Vector *query, size_t k,
                  GV_SearchResult *results, GV_DistanceType distance_type,
                  const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || query->dimension != idx->dimension) {
        return -1;
    }
    if (k == 0 || idx->total_count == 0) {
        return 0;
    }

    size_t heap_cap = k;
    if (idx->config.default_rerank > heap_cap) {
        heap_cap = idx->config.default_rerank;
    }

    size_t nprobe = 0;
    size_t *probe_lists = ivfsq8_probe(idx, query->data, distance_type, &nprobe);
    if (!probe_lists) {
        return -1;
    }
    float *scratch = (float *)gv_alloc(idx->dimension * sizeof(float));
    GV_IVFSQ8HeapItem *heap = (GV_IVFSQ8HeapItem *)gv_alloc(heap_cap * sizeof(GV_IVFSQ8HeapItem));
    if (!heap || !scratch) {
        gv_free(heap);
        gv_free(scratch);
        gv_free(probe_lists);
        return -1;
    }

    size_t heap_size = 0;
    for (size_t i = 0; i < nprobe; i++) {
        GV_IVFSQ8Entry *entry = idx->lists[probe_lists[i]];
        while (entry) {
            float dist;
            if (!entry->deleted &&
                metadata_match(entry->vector->metadata, filter_key, filter_value) &&
                ivfsq8_entry_distance(idx, query->data, entry, distance_type, 0, scratch, &dist) == 0) {
                ivfsq8_heap_push(heap, &heap_size, heap_cap,
                                 (GV_IVFSQ8HeapItem){dist, entry->id, entry});
            }
            entry = entry->next;
        }
    }
    gv_free(probe_lists);

    size_t found = heap_size;
    if (found == 0) { gv_free(heap); gv_free(scratch); return 0; }
    GV_IVFSQ8HeapItem *candidates = (GV_IVFSQ8HeapItem *)gv_alloc(found * sizeof(GV_IVFSQ8HeapItem));
    if (!candidates) {
        gv_free(heap);
        gv_free(scratch);
        return -1;
    }

    for (size_t i = found; i > 0; i--) {
        candidates[i - 1] = heap[0];
        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            ivfsq8_heap_sift_down(heap, heap_size, 0);
        }
    }
    gv_free(heap);

    /* Candidates are ordered by approximate distance. When reranking, refine the
     * top `rr` with exact distances and then rank ONLY within that window - never
     * mixing exact and approximate distances in the final selection. Rerank at
     * least k so the returned set is fully exact-ranked. */
    size_t sel_window = found;
    if (idx->config.default_rerank > 0) {
        size_t rr = idx->config.default_rerank;
        if (rr < k) rr = k;
        if (rr > found) rr = found;
        for (size_t i = 0; i < rr; ++i) {
            float exact;
            if (ivfsq8_entry_distance(idx, query->data, candidates[i].entry, distance_type, 1,
                                      scratch, &exact) == 0) {
                candidates[i].dist = exact;
            }
        }
        sel_window = rr;
    }
    gv_free(scratch);

    size_t result_count = (sel_window < k) ? sel_window : k;
    for (size_t i = 0; i < result_count; ++i) {
        size_t minj = i;
        for (size_t j = i + 1; j < sel_window; ++j) {
            if (candidates[j].dist < candidates[minj].dist) {
                minj = j;
            }
        }
        if (minj != i) {
            GV_IVFSQ8HeapItem tmp = candidates[i];
            candidates[i] = candidates[minj];
            candidates[minj] = tmp;
        }
        ivfsq8_copy_result(&results[i], candidates[i].entry, candidates[i].dist);
    }

    gv_free(candidates);
    return (int)result_count;
}

int ivfsq8_range_search(void *index, const GV_Vector *query, float radius,
                        GV_SearchResult *results, size_t max_results,
                        GV_DistanceType distance_type,
                        const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results || isnan(radius)) {
        return -1;
    }
    if (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || query->dimension != idx->dimension) {
        return -1;
    }
    if (max_results == 0 || idx->total_count == 0) {
        return 0;
    }

    size_t nprobe = 0;
    size_t *probe_lists = ivfsq8_probe(idx, query->data, distance_type, &nprobe);
    if (!probe_lists) {
        return -1;
    }

    size_t found = 0;
    for (size_t i = 0; i < nprobe && found < max_results; i++) {
        GV_IVFSQ8Entry *entry = idx->lists[probe_lists[i]];
        while (entry && found < max_results) {
            float dist;
            if (!entry->deleted &&
                metadata_match(entry->vector->metadata, filter_key, filter_value) &&
                ivfsq8_entry_distance(idx, query->data, entry, distance_type, 1, NULL, &dist) == 0 &&
                dist <= radius) {
                ivfsq8_copy_result(&results[found], entry, dist);
                found++;
            }
            entry = entry->next;
        }
    }

    gv_free(probe_lists);
    return (int)found;
}

int ivfsq8_is_trained(const void *index) {
    if (!index) {
        return 0;
    }
    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)index;
    return idx->trained;
}

void ivfsq8_destroy(void *index) {
    if (!index) {
        return;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;

    if (idx->lists) {
        for (size_t i = 0; i < idx->config.nlist; i++) {
            GV_IVFSQ8Entry *entry = idx->lists[i];
            while (entry) {
                GV_IVFSQ8Entry *next = entry->next;
                if (entry->vector) {
                    vector_destroy(entry->vector);
                }
                if (entry->scalar_quant) {
                    scalar_quant_vector_destroy(entry->scalar_quant);
                }
                gv_free(entry);
                entry = next;
            }
        }
        gv_free(idx->lists);
    }

    if (idx->scalar_quant_template) {
        scalar_quant_vector_destroy(idx->scalar_quant_template);
    }

    gv_free(idx->centroids);
    gv_free(idx->list_sizes);
    gv_free(idx);
}

size_t ivfsq8_count(const void *index) {
    if (!index) {
        return 0;
    }
    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)index;

    size_t count = 0;
    for (size_t i = 0; i < idx->config.nlist; i++) {
        GV_IVFSQ8Entry *entry = idx->lists[i];
        while (entry) {
            if (!entry->deleted) {
                count++;
            }
            entry = entry->next;
        }
    }
    return count;
}

void ivfsq8_set_nprobe(void *index, size_t nprobe) {
    if (index) ((GV_IVFSQ8Index *)index)->config.nprobe = nprobe;
}

size_t ivfsq8_get_nprobe(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->config.nprobe : 0;
}

int ivfsq8_delete(void *index, size_t entry_index) {
    if (!index) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    for (size_t i = 0; i < idx->config.nlist; i++) {
        GV_IVFSQ8Entry *entry = idx->lists[i];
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

int ivfsq8_update(void *index, size_t entry_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (dimension != idx->dimension) {
        return -1;
    }

    for (size_t i = 0; i < idx->config.nlist; i++) {
        GV_IVFSQ8Entry **link = &idx->lists[i];
        while (*link) {
            GV_IVFSQ8Entry *entry = *link;
            if (entry->id == entry_index) {
                if (entry->deleted || entry->vector == NULL || entry->vector->data == NULL) {
                    return -1;
                }
                GV_ScalarQuantVector *sq = ivfsq8_quantize_vector(new_data, idx);
                if (sq == NULL) {
                    return -1;
                }
                memcpy(entry->vector->data, new_data, dimension * sizeof(float));
                if (entry->scalar_quant) {
                    scalar_quant_vector_destroy(entry->scalar_quant);
                }
                entry->scalar_quant = sq;
                size_t target = ivfsq8_assign(idx, idx->centroids, new_data);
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

static int ivfsq8_write_scalar_template(FILE *out, const GV_ScalarQuantVector *tmpl) {
    if (write_u32(out, (uint32_t)tmpl->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)tmpl->bits) != 0) return -1;
    if (write_u32(out, (uint32_t)tmpl->per_dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)tmpl->bytes_per_vector) != 0) return -1;

    size_t nvals = tmpl->per_dimension ? tmpl->dimension : 1;
    if (fwrite(tmpl->min_vals, sizeof(float), nvals, out) != nvals) return -1;
    if (fwrite(tmpl->max_vals, sizeof(float), nvals, out) != nvals) return -1;
    return 0;
}

static int ivfsq8_read_scalar_template(FILE *in, GV_ScalarQuantVector **out) {
    uint32_t dim = 0, bits = 0, per_dim = 0, bytes = 0;
    if (read_u32(in, &dim) != 0) return -1;
    if (read_u32(in, &bits) != 0) return -1;
    if (read_u32(in, &per_dim) != 0) return -1;
    if (read_u32(in, &bytes) != 0) return -1;

    /* ivfsq8 entries are ALWAYS 8-bit: each loaded entry hardcodes bits=8 and
     * scalar_dequantize reads `dimension` bytes from quantized[]. So reject any
     * other template bit width (a bits=4 template would pass a smaller-need check
     * yet still be read as `dimension` bytes -> OOB), and require the buffer to
     * hold at least `dimension` bytes. */
    if (bits != 8 || per_dim > 1) return -1;
    if (bytes != dim || dim == 0) return -1;

    GV_ScalarQuantVector *tmpl = (GV_ScalarQuantVector *)gv_calloc(1, sizeof(GV_ScalarQuantVector));
    if (!tmpl) return -1;

    tmpl->dimension = dim;
    tmpl->bits = (uint8_t)bits;
    tmpl->per_dimension = (int)per_dim;
    tmpl->bytes_per_vector = bytes;
    tmpl->quantized = NULL;

    size_t nvals = tmpl->per_dimension ? tmpl->dimension : 1;
    tmpl->min_vals = (float *)gv_alloc(nvals * sizeof(float));
    tmpl->max_vals = (float *)gv_alloc(nvals * sizeof(float));
    if (!tmpl->min_vals || !tmpl->max_vals) {
        scalar_quant_vector_destroy(tmpl);
        return -1;
    }
    if (fread(tmpl->min_vals, sizeof(float), nvals, in) != nvals) {
        scalar_quant_vector_destroy(tmpl);
        return -1;
    }
    if (fread(tmpl->max_vals, sizeof(float), nvals, in) != nvals) {
        scalar_quant_vector_destroy(tmpl);
        return -1;
    }

    *out = tmpl;
    return 0;
}

int ivfsq8_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) {
        return -1;
    }
    (void)version;

    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)index;

    if (write_u32(out, (uint32_t)idx->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.nprobe) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.use_cosine) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.per_dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.default_rerank) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->next_id) != 0) return -1;

    if (idx->trained) {
        size_t centroid_floats = idx->config.nlist * idx->dimension;
        if (fwrite(idx->centroids, sizeof(float), centroid_floats, out) != centroid_floats) {
            return -1;
        }
        if (idx->scalar_quant_template == NULL ||
            ivfsq8_write_scalar_template(out, idx->scalar_quant_template) != 0) {
            return -1;
        }
    }

    if (write_u32(out, (uint32_t)idx->config.nlist) != 0) return -1;

    for (size_t i = 0; i < idx->config.nlist; i++) {
        uint32_t list_count = 0;
        GV_IVFSQ8Entry *entry = idx->lists[i];
        while (entry) {
            list_count++;
            entry = entry->next;
        }

        if (write_u32(out, list_count) != 0) return -1;

        entry = idx->lists[i];
        while (entry) {
            if (write_u32(out, (uint32_t)entry->id) != 0) return -1;
            if (write_u32(out, (uint32_t)entry->deleted) != 0) return -1;

            if (fwrite(entry->vector->data, sizeof(float), idx->dimension, out) != idx->dimension) {
                return -1;
            }

            if (entry->scalar_quant == NULL ||
                fwrite(entry->scalar_quant->quantized, 1, entry->scalar_quant->bytes_per_vector, out) !=
                    entry->scalar_quant->bytes_per_vector) {
                return -1;
            }

            if (write_metadata(out, entry->vector->metadata) != 0) return -1;

            entry = entry->next;
        }
    }

    return 0;
}

int ivfsq8_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (!index_ptr || !in) {
        return -1;
    }
    (void)version;

    uint32_t file_dim = 0, nlist = 0, nprobe = 0, train_iters = 0;
    uint32_t use_cosine = 0, per_dimension = 0, default_rerank = 0;
    uint32_t trained = 0, next_id = 0;

    if (read_u32(in, &file_dim) != 0) return -1;
    if (read_u32(in, &nlist) != 0) return -1;
    if (read_u32(in, &nprobe) != 0) return -1;
    if (read_u32(in, &train_iters) != 0) return -1;
    if (read_u32(in, &use_cosine) != 0) return -1;
    if (read_u32(in, &per_dimension) != 0) return -1;
    if (read_u32(in, &default_rerank) != 0) return -1;
    if (read_u32(in, &trained) != 0) return -1;
    if (read_u32(in, &next_id) != 0) return -1;

    if (dimension != 0 && dimension != (size_t)file_dim) {
        return -1;
    }
    if (file_dim == 0 || nlist == 0 || trained > 1 || use_cosine > 1 || per_dimension > 1) {
        return -1;
    }
    size_t centroid_bytes;
    if (ivf_mul3_size(nlist, file_dim, sizeof(float), &centroid_bytes) != 0) {
        return -1;
    }
    if (!ivf_load_sizes_plausible(in, 0, centroid_bytes, (int)trained)) return -1;

    GV_IVFSQ8Config config = {
        .nlist = nlist,
        .nprobe = nprobe,
        .train_iters = train_iters,
        .use_cosine = (int)use_cosine,
        .per_dimension = (int)per_dimension,
        .default_rerank = default_rerank
    };

    void *index = ivfsq8_create((size_t)file_dim, &config);
    if (!index) {
        return -1;
    }

    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    idx->trained = (int)trained;
    idx->next_id = (size_t)next_id;

    if (trained) {
        /* Guard the file-controlled nlist*dimension against overflow before the
         * fread (create may have under-allocated centroids on a wrapped size). */
        if (idx->dimension != 0 && idx->config.nlist > SIZE_MAX / idx->dimension) {
            ivfsq8_destroy(index);
            return -1;
        }
        size_t centroid_floats = idx->config.nlist * idx->dimension;
        if (centroid_floats > SIZE_MAX / sizeof(float)) {
            ivfsq8_destroy(index);
            return -1;
        }
        if (fread(idx->centroids, sizeof(float), centroid_floats, in) != centroid_floats) {
            ivfsq8_destroy(index);
            return -1;
        }
        if (ivfsq8_read_scalar_template(in, &idx->scalar_quant_template) != 0) {
            ivfsq8_destroy(index);
            return -1;
        }
        /* The template's dimension must match the index; entries dequantize
         * idx->dimension values against the template's bytes_per_vector. */
        if (idx->scalar_quant_template->dimension != idx->dimension ||
            idx->scalar_quant_template->per_dimension != idx->config.per_dimension) {
            ivfsq8_destroy(index);
            return -1;
        }
    }

    uint32_t num_lists = 0;
    if (read_u32(in, &num_lists) != 0) {
        ivfsq8_destroy(index);
        return -1;
    }
    if (num_lists != nlist) {
        ivfsq8_destroy(index);
        return -1;
    }

    for (size_t i = 0; i < nlist; i++) {
        uint32_t list_count = 0;
        if (read_u32(in, &list_count) != 0) {
            ivfsq8_destroy(index);
            return -1;
        }

        GV_IVFSQ8Entry **tail = &idx->lists[i];
        for (uint32_t j = 0; j < list_count; j++) {
            uint32_t entry_id = 0, deleted = 0;
            if (read_u32(in, &entry_id) != 0) {
                ivfsq8_destroy(index);
                return -1;
            }
            if (read_u32(in, &deleted) != 0) {
                ivfsq8_destroy(index);
                return -1;
            }

            float *data = (float *)gv_alloc(idx->dimension * sizeof(float));
            if (!data) {
                ivfsq8_destroy(index);
                return -1;
            }
            if (fread(data, sizeof(float), idx->dimension, in) != idx->dimension) {
                gv_free(data);
                ivfsq8_destroy(index);
                return -1;
            }

            GV_Vector *vec = vector_create_from_data(idx->dimension, data);
            gv_free(data);
            if (!vec) {
                ivfsq8_destroy(index);
                return -1;
            }

            GV_IVFSQ8Entry *entry = (GV_IVFSQ8Entry *)gv_alloc(sizeof(GV_IVFSQ8Entry));
            if (!entry) {
                vector_destroy(vec);
                ivfsq8_destroy(index);
                return -1;
            }

            entry->vector = vec;
            entry->id = (size_t)entry_id;
            entry->deleted = (int)deleted;
            entry->next = NULL;

            if (idx->scalar_quant_template == NULL) {
                vector_destroy(vec);
                gv_free(entry);
                ivfsq8_destroy(index);
                return -1;
            }

            entry->scalar_quant = (GV_ScalarQuantVector *)gv_alloc(sizeof(GV_ScalarQuantVector));
            if (entry->scalar_quant == NULL) {
                vector_destroy(vec);
                gv_free(entry);
                ivfsq8_destroy(index);
                return -1;
            }
            entry->scalar_quant->dimension = idx->dimension;
            entry->scalar_quant->bits = 8;
            entry->scalar_quant->per_dimension = idx->config.per_dimension;
            entry->scalar_quant->bytes_per_vector = idx->scalar_quant_template->bytes_per_vector;
            size_t nvals = entry->scalar_quant->per_dimension ? idx->dimension : 1;
            entry->scalar_quant->min_vals = (float *)gv_alloc(nvals * sizeof(float));
            entry->scalar_quant->max_vals = (float *)gv_alloc(nvals * sizeof(float));
            entry->scalar_quant->quantized = (uint8_t *)gv_alloc(entry->scalar_quant->bytes_per_vector);
            if (!entry->scalar_quant->min_vals || !entry->scalar_quant->max_vals ||
                !entry->scalar_quant->quantized) {
                scalar_quant_vector_destroy(entry->scalar_quant);
                vector_destroy(vec);
                gv_free(entry);
                ivfsq8_destroy(index);
                return -1;
            }
            memcpy(entry->scalar_quant->min_vals, idx->scalar_quant_template->min_vals,
                   nvals * sizeof(float));
            memcpy(entry->scalar_quant->max_vals, idx->scalar_quant_template->max_vals,
                   nvals * sizeof(float));
            if (fread(entry->scalar_quant->quantized, 1, entry->scalar_quant->bytes_per_vector, in) !=
                entry->scalar_quant->bytes_per_vector) {
                scalar_quant_vector_destroy(entry->scalar_quant);
                vector_destroy(vec);
                gv_free(entry);
                ivfsq8_destroy(index);
                return -1;
            }

            if (read_metadata_into_vector(in, vec) != 0) {
                scalar_quant_vector_destroy(entry->scalar_quant);
                vector_destroy(vec);
                gv_free(entry);
                ivfsq8_destroy(index);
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

/** Free one entry with its vector and quantized code. */
static void ivfsq8_entry_free(GV_IVFSQ8Entry *entry) {
    if (entry->vector) vector_destroy(entry->vector);
    if (entry->scalar_quant) scalar_quant_vector_destroy(entry->scalar_quant);
    gv_free(entry);
}

size_t ivfsq8_nlist(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->config.nlist : 0;
}

float *ivfsq8_snapshot_live(const void *index, size_t *out_count) {
    if (!index || !out_count) return NULL;
    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)index;
    if (!idx->trained) return NULL;
    size_t live = ivfsq8_count(index);
    size_t bytes;
    if (live == 0 || ivf_mul3_size(live, idx->dimension, sizeof(float), &bytes) != 0) return NULL;
    float *buf = (float *)gv_alloc(bytes);
    if (!buf) return NULL;
    size_t pos = 0;
    for (size_t c = 0; c < idx->config.nlist; c++) {
        for (const GV_IVFSQ8Entry *e = idx->lists[c]; e; e = e->next) {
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

int ivfsq8_apply_centroids(void *index, const float *centroids, size_t nlist) {
    if (!index || !centroids) return -1;
    GV_IVFSQ8Index *idx = (GV_IVFSQ8Index *)index;
    if (!idx->trained || nlist != idx->config.nlist) return -1;
    GV_IVFSQ8Entry **nl = (GV_IVFSQ8Entry **)gv_calloc(nlist, sizeof(GV_IVFSQ8Entry *));
    size_t *ns = (size_t *)gv_calloc(nlist, sizeof(size_t));
    if (!nl || !ns) { gv_free(nl); gv_free(ns); return -1; }
    size_t live = 0;
    for (size_t c = 0; c < nlist; c++) {
        GV_IVFSQ8Entry *e = idx->lists[c];
        while (e) {
            GV_IVFSQ8Entry *next = e->next;
            if (e->deleted) {
                ivfsq8_entry_free(e);
            } else {
                size_t t = ivfsq8_assign(idx, centroids, e->vector->data);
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

float ivfsq8_compute_inertia(const void *index) {
    if (!index) return -1.0f;
    const GV_IVFSQ8Index *idx = (const GV_IVFSQ8Index *)index;
    if (!idx->trained) return -1.0f;
    float *scratch = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!scratch) return -1.0f;
    double sum = 0.0;
    size_t count = 0;
    for (size_t c = 0; c < idx->config.nlist; c++) {
        const float *centroid = idx->centroids + c * idx->dimension;
        for (const GV_IVFSQ8Entry *e = idx->lists[c]; e; e = e->next) {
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

size_t ivfsq8_next_id(const void *index) {
    return index ? ((const GV_IVFSQ8Index *)index)->next_id : 0;
}
