#define _POSIX_C_SOURCE 200809L

/**
 * @file named_vectors.c
 * @brief Named vector fields implementation.
 *
 * Allows multiple named vector fields per document (e.g., "title", "content",
 * "image"), each with potentially different dimensions and distance metrics.
 */

#include "specialized/named_vectors.h"
#include "core/memory.h"
#include "search/distance.h"
#include "core/heap.h"
#include "core/types.h"
#include "core/utils.h"
#include "core/atomic_file.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <pthread.h>

#define GV_NV_MAX_FIELDS         32
#define GV_NV_FIELD_HASH_BUCKETS 64
#define GV_NV_INITIAL_POINT_CAP  64
#define GV_NV_MAGIC              0x47564E56U  /* "GVNV" */
#define GV_NV_VERSION            1U

/**
 * @brief Per-field storage for a single named vector field.
 *
 * Vectors for all points are stored in a flat contiguous array
 * (point_count * dimension floats).  A parallel bitmap tracks which
 * point slots are occupied.
 */
typedef struct GV_NVField {
    char            *name;          /**< Heap-allocated field name. */
    size_t           dimension;     /**< Dimensionality of vectors in this field. */
    int              distance_type; /**< Default distance metric (GV_DistanceType). */

    float           *vectors;       /**< Contiguous float array [capacity * dimension]. */
    uint8_t         *occupied;      /**< 1 if slot has data, 0 otherwise. */
    size_t           capacity;      /**< Number of point slots allocated. */

    struct GV_NVField *hash_next;   /**< Next entry in hash bucket chain. */
} GV_NVField;

/**
 * @brief The named vector store.
 */
struct GV_NamedVectorStore {
    GV_NVField     *buckets[GV_NV_FIELD_HASH_BUCKETS]; /**< Hash table of fields. */
    size_t          field_count;                         /**< Number of registered fields. */

    size_t          point_count;   /**< High-water mark of point IDs inserted. */
    size_t          point_capacity;/**< Current capacity across all fields. */

    uint8_t        *point_alive;   /**< Global alive bitmap (1 = not deleted). */

    pthread_rwlock_t rwlock;
};

typedef struct {
    float   dist;
    size_t  idx;
} GV_NVHeapItem;

GV_HEAP_DEFINE(nv_heap, GV_NVHeapItem)

static size_t nv_hash_name(const char *name) {
    size_t h = 5381;
    int c;
    while ((c = (unsigned char)*name++)) {
        h = ((h << 5) + h) + (size_t)c;
    }
    return h % GV_NV_FIELD_HASH_BUCKETS;
}

static GV_NVField *nv_find_field(const GV_NamedVectorStore *store, const char *name) {
    size_t bucket = nv_hash_name(name);
    GV_NVField *f = store->buckets[bucket];
    while (f) {
        if (strcmp(f->name, name) == 0) return f;
        f = f->hash_next;
    }
    return NULL;
}




/**
 * @brief Ensure all per-field arrays and the global alive bitmap can hold
 *        at least @p required point slots.
 */
static int nv_ensure_capacity(GV_NamedVectorStore *store, size_t required) {
    if (required <= store->point_capacity) return 0;

    size_t new_cap = store->point_capacity;
    if (new_cap == 0) new_cap = GV_NV_INITIAL_POINT_CAP;
    while (new_cap < required) {
        /* Clamp the doubling: past SIZE_MAX/2 it wraps to 0 and the loop spins
         * forever (0 < required) on a crafted file-supplied `required`. */
        if (new_cap > SIZE_MAX / 2) { new_cap = required; break; }
        new_cap *= 2;
    }

    uint8_t *new_alive = (uint8_t *)gv_realloc(store->point_alive, new_cap * sizeof(uint8_t));
    if (!new_alive) return -1;
    memset(new_alive + store->point_capacity, 0, (new_cap - store->point_capacity) * sizeof(uint8_t));
    store->point_alive = new_alive;

    for (size_t b = 0; b < GV_NV_FIELD_HASH_BUCKETS; b++) {
        GV_NVField *f = store->buckets[b];
        while (f) {
            /* Guard new_cap * dimension * sizeof(float) against overflow (new_cap
             * can be a large file-supplied point count on the load path). */
            if (f->dimension != 0 &&
                (new_cap > SIZE_MAX / f->dimension ||
                 new_cap * f->dimension > SIZE_MAX / sizeof(float))) {
                return -1;
            }
            float *new_vecs = (float *)gv_realloc(f->vectors,
                                               new_cap * f->dimension * sizeof(float));
            if (!new_vecs) return -1;
            memset(new_vecs + f->capacity * f->dimension, 0,
                   (new_cap - f->capacity) * f->dimension * sizeof(float));
            f->vectors = new_vecs;

            uint8_t *new_occ = (uint8_t *)gv_realloc(f->occupied, new_cap * sizeof(uint8_t));
            if (!new_occ) return -1;
            memset(new_occ + f->capacity, 0, (new_cap - f->capacity) * sizeof(uint8_t));
            f->occupied = new_occ;

            f->capacity = new_cap;
            f = f->hash_next;
        }
    }

    store->point_capacity = new_cap;
    return 0;
}

GV_NamedVectorStore *named_vectors_create(void) {
    GV_NamedVectorStore *store = (GV_NamedVectorStore *)gv_calloc(1, sizeof(GV_NamedVectorStore));
    if (!store) return NULL;

    if (pthread_rwlock_init(&store->rwlock, NULL) != 0) {
        gv_free(store);
        return NULL;
    }

    return store;
}

void named_vectors_destroy(GV_NamedVectorStore *store) {
    if (!store) return;

    for (size_t b = 0; b < GV_NV_FIELD_HASH_BUCKETS; b++) {
        GV_NVField *f = store->buckets[b];
        while (f) {
            GV_NVField *next = f->hash_next;
            gv_free(f->name);
            gv_free(f->vectors);
            gv_free(f->occupied);
            gv_free(f);
            f = next;
        }
    }

    gv_free(store->point_alive);
    pthread_rwlock_destroy(&store->rwlock);
    gv_free(store);
}

int named_vectors_add_field(GV_NamedVectorStore *store, const GV_VectorFieldConfig *config) {
    if (!store || !config || !config->name || config->dimension == 0) return -1;

    pthread_rwlock_wrlock(&store->rwlock);

    if (store->field_count >= GV_NV_MAX_FIELDS) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    if (nv_find_field(store, config->name) != NULL) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    GV_NVField *f = (GV_NVField *)gv_calloc(1, sizeof(GV_NVField));
    if (!f) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    f->name = gv_dup_cstr(config->name);
    if (!f->name) {
        gv_free(f);
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    f->dimension     = config->dimension;
    f->distance_type = config->distance_type;

    if (store->point_capacity > 0) {
        /* Guard point_capacity * dimension (dimension is file-controlled on the
         * load path): the product is computed here before gv_calloc, so a wrap
         * would slip past gv_calloc's own overflow check and the per-point fread
         * would then overrun the undersized buffer. */
        if (f->dimension != 0 && store->point_capacity > SIZE_MAX / f->dimension) {
            gv_free(f->name);
            gv_free(f);
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
        f->vectors = (float *)gv_calloc(store->point_capacity * f->dimension, sizeof(float));
        f->occupied = (uint8_t *)gv_calloc(store->point_capacity, sizeof(uint8_t));
        if (!f->vectors || !f->occupied) {
            gv_free(f->vectors);
            gv_free(f->occupied);
            gv_free(f->name);
            gv_free(f);
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
        f->capacity = store->point_capacity;
    }

    size_t bucket = nv_hash_name(config->name);
    f->hash_next = store->buckets[bucket];
    store->buckets[bucket] = f;
    store->field_count++;

    pthread_rwlock_unlock(&store->rwlock);
    return 0;
}

int named_vectors_remove_field(GV_NamedVectorStore *store, const char *name) {
    if (!store || !name) return -1;

    pthread_rwlock_wrlock(&store->rwlock);

    size_t bucket = nv_hash_name(name);
    GV_NVField *prev = NULL;
    GV_NVField *f = store->buckets[bucket];

    while (f) {
        if (strcmp(f->name, name) == 0) {
            if (prev) {
                prev->hash_next = f->hash_next;
            } else {
                store->buckets[bucket] = f->hash_next;
            }
            gv_free(f->name);
            gv_free(f->vectors);
            gv_free(f->occupied);
            gv_free(f);
            store->field_count--;
            pthread_rwlock_unlock(&store->rwlock);
            return 0;
        }
        prev = f;
        f = f->hash_next;
    }

    pthread_rwlock_unlock(&store->rwlock);
    return -1; /* not found */
}

size_t named_vectors_field_count(const GV_NamedVectorStore *store) {
    if (!store) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);
    size_t count = store->field_count;
    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);

    return count;
}

int named_vectors_get_field(const GV_NamedVectorStore *store, const char *name,
                                GV_VectorFieldConfig *out) {
    if (!store || !name || !out) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);

    const GV_NVField *f = nv_find_field(store, name);
    if (!f) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
        return -1;
    }

    out->name          = f->name;
    out->dimension     = f->dimension;
    out->distance_type = f->distance_type;

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return 0;
}

int named_vectors_insert(GV_NamedVectorStore *store, size_t point_id,
                             const GV_NamedVector *vectors, size_t vector_count) {
    if (!store || !vectors || vector_count == 0) return -1;

    pthread_rwlock_wrlock(&store->rwlock);

    /* point_id + 1 would wrap to 0 at SIZE_MAX, making nv_ensure_capacity a no-op
     * and the subsequent vectors[point_id*dimension] write go wildly OOB. */
    if (point_id == SIZE_MAX) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    if (nv_ensure_capacity(store, point_id + 1) != 0) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    if (point_id < store->point_count && store->point_alive[point_id]) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    for (size_t i = 0; i < vector_count; i++) {
        if (!vectors[i].field_name || !vectors[i].data) {
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
        GV_NVField *f = nv_find_field(store, vectors[i].field_name);
        if (!f) {
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
        if (vectors[i].dimension != f->dimension) {
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
    }

    for (size_t i = 0; i < vector_count; i++) {
        GV_NVField *f = nv_find_field(store, vectors[i].field_name);
        memcpy(f->vectors + point_id * f->dimension,
               vectors[i].data,
               f->dimension * sizeof(float));
        f->occupied[point_id] = 1;
    }

    store->point_alive[point_id] = 1;
    if (point_id >= store->point_count) {
        store->point_count = point_id + 1;
    }

    pthread_rwlock_unlock(&store->rwlock);
    return 0;
}

int named_vectors_update(GV_NamedVectorStore *store, size_t point_id,
                             const GV_NamedVector *vectors, size_t vector_count) {
    if (!store || !vectors || vector_count == 0) return -1;

    pthread_rwlock_wrlock(&store->rwlock);

    if (point_id >= store->point_count || !store->point_alive[point_id]) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    for (size_t i = 0; i < vector_count; i++) {
        if (!vectors[i].field_name || !vectors[i].data) {
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
        GV_NVField *f = nv_find_field(store, vectors[i].field_name);
        if (!f) {
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
        if (vectors[i].dimension != f->dimension) {
            pthread_rwlock_unlock(&store->rwlock);
            return -1;
        }
    }

    for (size_t i = 0; i < vector_count; i++) {
        GV_NVField *f = nv_find_field(store, vectors[i].field_name);
        memcpy(f->vectors + point_id * f->dimension,
               vectors[i].data,
               f->dimension * sizeof(float));
        f->occupied[point_id] = 1;
    }

    pthread_rwlock_unlock(&store->rwlock);
    return 0;
}

int named_vectors_delete(GV_NamedVectorStore *store, size_t point_id) {
    if (!store) return -1;

    pthread_rwlock_wrlock(&store->rwlock);

    if (point_id >= store->point_count || !store->point_alive[point_id]) {
        pthread_rwlock_unlock(&store->rwlock);
        return -1;
    }

    store->point_alive[point_id] = 0;

    for (size_t b = 0; b < GV_NV_FIELD_HASH_BUCKETS; b++) {
        GV_NVField *f = store->buckets[b];
        while (f) {
            if (point_id < f->capacity) {
                f->occupied[point_id] = 0;
            }
            f = f->hash_next;
        }
    }

    pthread_rwlock_unlock(&store->rwlock);
    return 0;
}

int named_vectors_search(const GV_NamedVectorStore *store, const char *field_name,
                             const float *query, size_t k, GV_NamedSearchResult *results) {
    if (!store || !field_name || !query || !results || k == 0) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);

    const GV_NVField *field = nv_find_field(store, field_name);
    if (!field) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
        return -1;
    }

    GV_NVHeapItem *heap = (GV_NVHeapItem *)gv_alloc(k * sizeof(GV_NVHeapItem));
    if (!heap) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
        return -1;
    }
    size_t heap_size = 0;

    enum { NV_BLK = 64 };
    const float *rows[NV_BLK];
    size_t ids[NV_BLK];
    float dists[NV_BLK];
    size_t limit = store->point_count < field->capacity ? store->point_count : field->capacity;
    GV_DistanceType metric = (GV_DistanceType)field->distance_type;
    for (size_t i = 0; i < limit;) {
        size_t nb = 0;
        for (; i < limit && nb < NV_BLK; i++) {
            if (!store->point_alive[i] || !field->occupied[i]) continue;
            rows[nb] = field->vectors + i * field->dimension;
            ids[nb++] = i;
        }
        gv_distance_gather(query, rows, nb, field->dimension, metric, dists);
        for (size_t j = 0; j < nb; j++)
            nv_heap_push(heap, &heap_size, k, (GV_NVHeapItem){dists[j], ids[j]});
    }

    int n = (int)heap_size;
    for (int i = n - 1; i >= 0; i--) {
        results[i].point_index = heap[0].idx;
        results[i].distance    = heap[0].dist;
        results[i].field_name  = field_name;

        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            nv_heap_sift_down(heap, heap_size, 0);
        }
    }

    gv_free(heap);
    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return n;
}

/** @brief Locate a live point's field vector; caller holds store->rwlock. */
static const float *nv_lookup_locked(const GV_NamedVectorStore *store, size_t point_id,
                                     const char *field_name, size_t *out_dim) {
    if (point_id >= store->point_count || !store->point_alive[point_id]) return NULL;
    const GV_NVField *f = nv_find_field(store, field_name);
    if (!f || point_id >= f->capacity || !f->occupied[point_id]) return NULL;
    *out_dim = f->dimension;
    return f->vectors + point_id * f->dimension;
}

const float *named_vectors_get(const GV_NamedVectorStore *store, size_t point_id,
                                   const char *field_name) {
    if (!store || !field_name) return NULL;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);
    size_t dim;
    const float *ptr = nv_lookup_locked(store, point_id, field_name, &dim);
    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return ptr;
}

int named_vectors_get_copy(const GV_NamedVectorStore *store, size_t point_id,
                           const char *field_name, float *out, size_t out_dim) {
    if (!store || !field_name || !out) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);
    size_t dim = 0;
    const float *ptr = nv_lookup_locked(store, point_id, field_name, &dim);
    int rc = -1;
    if (ptr && dim <= out_dim) {
        memcpy(out, ptr, dim * sizeof(float));
        rc = (int)dim;
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return rc;
}

size_t named_vectors_count(const GV_NamedVectorStore *store) {
    if (!store) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);

    size_t count = 0;
    for (size_t i = 0; i < store->point_count; i++) {
        if (store->point_alive[i]) count++;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return count;
}

int named_vectors_save(const GV_NamedVectorStore *store, const char *filepath) {
    if (!store || !filepath) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->rwlock);

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, filepath);
    if (!fp) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
        return -1;
    }

    if (write_u32(fp, GV_NV_MAGIC) != 0) goto fail;
    if (write_u32(fp, GV_NV_VERSION) != 0) goto fail;

    if (write_u32(fp, (uint32_t)store->field_count) != 0) goto fail;

    if (write_u64(fp, (uint64_t)store->point_count) != 0) goto fail;

    if (store->point_count > 0) {
        if (fwrite(store->point_alive, sizeof(uint8_t), store->point_count, fp)
            != store->point_count) goto fail;
    }

    for (size_t b = 0; b < GV_NV_FIELD_HASH_BUCKETS; b++) {
        const GV_NVField *f = store->buckets[b];
        while (f) {
            if (write_string(fp, f->name) != 0) goto fail;
            if (write_u64(fp, (uint64_t)f->dimension) != 0) goto fail;
            if (write_u32(fp, (uint32_t)f->distance_type) != 0) goto fail;

            if (store->point_count > 0) {
                if (fwrite(f->occupied, sizeof(uint8_t), store->point_count, fp)
                    != store->point_count) goto fail;
            }

            for (size_t p = 0; p < store->point_count; p++) {
                if (!f->occupied[p]) continue;
                if (fwrite(f->vectors + p * f->dimension, sizeof(float),
                           f->dimension, fp) != f->dimension) goto fail;
            }

            f = f->hash_next;
        }
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return gv_atomic_commit(&af, 1) == 0 ? 0 : -1;

fail:
    gv_atomic_abort(&af);
    pthread_rwlock_unlock((pthread_rwlock_t *)&store->rwlock);
    return -1;
}

GV_NamedVectorStore *named_vectors_load(const char *filepath) {
    if (!filepath) return NULL;

    FILE *fp = fopen(filepath, "rb");
    if (!fp) return NULL;

    uint64_t file_size = 0;
    if (fseek(fp, 0, SEEK_END) != 0) goto fail;
    long end_pos = ftell(fp);
    if (end_pos < 0 || fseek(fp, 0, SEEK_SET) != 0) goto fail;
    file_size = (uint64_t)end_pos;

    uint32_t magic = 0, version = 0;
    if (read_u32(fp, &magic) != 0 || magic != GV_NV_MAGIC) goto fail;
    if (read_u32(fp, &version) != 0 || version != GV_NV_VERSION) goto fail;

    uint32_t field_count = 0;
    if (read_u32(fp, &field_count) != 0) goto fail;
    if (field_count > GV_NV_MAX_FIELDS) goto fail;

    uint64_t point_count_u64 = 0;
    if (read_u64(fp, &point_count_u64) != 0) goto fail;
    if (point_count_u64 > file_size) goto fail;
    size_t point_count = (size_t)point_count_u64;

    GV_NamedVectorStore *store = named_vectors_create();
    if (!store) goto fail;

    if (point_count > 0) {
        if (nv_ensure_capacity(store, point_count) != 0) {
            named_vectors_destroy(store);
            goto fail;
        }
        store->point_count = point_count;

        if (fread(store->point_alive, sizeof(uint8_t), point_count, fp) != point_count) {
            named_vectors_destroy(store);
            goto fail;
        }
    }

    for (uint32_t fi = 0; fi < field_count; fi++) {
        char *name = NULL;
        uint64_t dimension_u64 = 0;
        uint32_t dist_type = 0;

        name = read_string(fp);
        if (name == NULL) {
            named_vectors_destroy(store);
            goto fail;
        }
        if (read_u64(fp, &dimension_u64) != 0) {
            gv_free(name);
            named_vectors_destroy(store);
            goto fail;
        }
        if (read_u32(fp, &dist_type) != 0) {
            gv_free(name);
            named_vectors_destroy(store);
            goto fail;
        }

        if (dimension_u64 == 0 || dimension_u64 > file_size / sizeof(float)) {
            gv_free(name);
            named_vectors_destroy(store);
            goto fail;
        }

        GV_VectorFieldConfig cfg;
        cfg.name          = name;
        cfg.dimension     = (size_t)dimension_u64;
        cfg.distance_type = (int)dist_type;

        if (named_vectors_add_field(store, &cfg) != 0) {
            gv_free(name);
            named_vectors_destroy(store);
            goto fail;
        }

        GV_NVField *f = nv_find_field(store, name);
        gv_free(name);

        if (!f) {
            named_vectors_destroy(store);
            goto fail;
        }

        if (point_count > 0) {
            if (fread(f->occupied, sizeof(uint8_t), point_count, fp) != point_count) {
                named_vectors_destroy(store);
                goto fail;
            }

            for (size_t p = 0; p < point_count; p++) {
                if (!f->occupied[p]) continue;
                if (fread(f->vectors + p * f->dimension, sizeof(float),
                          f->dimension, fp) != f->dimension) {
                    named_vectors_destroy(store);
                    goto fail;
                }
            }
        }
    }

    fclose(fp);
    return store;

fail:
    fclose(fp);
    return NULL;
}
