#ifndef GIGAVECTOR_INDEX_IVF_BASE_H
#define GIGAVECTOR_INDEX_IVF_BASE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "core/types.h"
#include "search/distance.h"

/** Fewest lists probed when a config or setter passes nprobe = 0. */
#define GV_IVF_DEFAULT_NPROBE 4

/** Bounds of the list count ivf_auto_nlist picks. */
#define GV_IVF_AUTO_MIN_LISTS 64
#define GV_IVF_AUTO_MAX_LISTS 1024

/** Lists with matching rows a filtered search scans without a better row before it ends. */
#define GV_IVF_IDLE_LISTS 12

/** @brief Write the nearest (L2) centroid of each of the @p count rows of @p data to @p assign. */
void ivf_assign_to_list(const float *data, size_t count, size_t dim,
                        const float *centroids, size_t nlist, int *assign);

/** @brief Index of the centroid nearest @p vec (L2). */
size_t ivf_nearest_centroid(const float *vec, const float *centroids,
                            size_t nlist, size_t dim);

/**
 * @brief Train @p nlist centroids with k-means++ seeding and @p iters Lloyd iterations.
 * @return 0 on success, -1 on OOM or invalid arguments.
 */
int ivf_train_centroids(const float *data, size_t count, size_t dim,
                        size_t nlist, size_t iters, float *out_centroids);

/**
 * @brief Train @p m product-quantizer sub-codebooks of @p ksub centroids each over @p data.
 * @return 0 on success, -1 on OOM or invalid arguments.
 */
int ivf_train_codebooks(const float *data, size_t count, size_t dim, size_t m,
                        size_t ksub, size_t iters, float *out);

/** @brief Nearest of @p ksub @p dsub-dimensional codewords to @p sub (squared L2). */
size_t ivf_nearest_codeword(const float *sub, const float *codebook, size_t ksub, size_t dsub);

/**
 * @brief Nearest of @p n points to @p x by squared L2, the points stored one dimension after another.
 * @param cols n values of dimension 0, then n of dimension 1, and so on; faster than rows for few dimensions.
 * @param dist Room for @p n floats.
 * @param best Receives the smallest distance; may be NULL.
 */
size_t ivf_nearest_column(const float *x, const float *cols, size_t n, size_t dim, float *dist, float *best);

/** @brief Floats a buffer of @p m sub-codebooks needs with room for the by-column copy ivf_pq_encode scans; 0 on overflow. */
size_t ivf_codebooks_floats(size_t m, size_t ksub, size_t dsub);

/** @brief Fill the by-column copy behind the @p m sub-codebooks at @p codebooks. */
void ivf_codebooks_columns(float *codebooks, size_t m, size_t ksub, size_t dsub);

/** @brief Write the nearest codeword (ksub at most 256) of each of the @p m parts of @p x to @p codes. */
void ivf_pq_encode(const float *codebooks, size_t m, size_t ksub, size_t dsub, const float *x, uint8_t *codes);

/**
 * @brief Copy @p data into a gv_alloc'd buffer, L2-normalising rows when @p use_cosine is set.
 * @return The caller-owned buffer, or NULL on OOM/overflow.
 */
float *ivf_prepare_training_buffer(const float *data, size_t count, size_t dim,
                                   int use_cosine);

/** @brief Train coarse centroids into @p out from at most 256 rows a list, on the worker pool when there are many lists. */
int ivf_train_lists(const float *data, size_t count, size_t dim, size_t nlist, size_t iters, float *out);

/** @brief Train @p nlist coarse centroids over @p data (normalised first when @p use_cosine); gv_alloc'd, or NULL. */
float *ivf_train_coarse(const float *data, size_t count, size_t dim, size_t nlist, size_t iters,
                        int use_cosine);

/** @brief Serialize one raw-float entry: id, deleted flag, @p dim floats, then its metadata. */
int ivf_write_entry(FILE *out, size_t id, int deleted, const GV_Vector *vec, size_t dim);

/** @brief Fill @p out with a deep copy of @p vec (data + metadata) and the given id/distance. */
void ivf_fill_result(GV_SearchResult *out, const GV_Vector *vec, size_t id, float dist);

/** @brief Store a*b in *out; returns 0, or -1 on size_t overflow. */
int ivf_mul_size(size_t a, size_t b, size_t *out);

/** @brief Store a*b*c in *out; returns 0, or -1 on size_t overflow. */
int ivf_mul3_size(size_t a, size_t b, size_t c, size_t *out);

/** @brief Check that the rest of @p in can hold @p nlist list headers and @p centroid_bytes of centroids. */
int ivf_load_sizes_plausible(FILE *in, size_t nlist, size_t centroid_bytes, int trained);

/** @brief L2-normalise @p v in place (no-op for a zero vector). */
void ivf_normalize(float *v, size_t dim);

/** @brief Return @p q, or its normalised copy in @p scratch when @p normalize is set. */
const float *ivf_coarse_query(const float *q, size_t dim, int normalize, float *scratch);

/** @brief List count for an index trained on @p count rows: 4 * sqrt(count), 16 rows to a list, within the bounds above. */
size_t ivf_auto_nlist(size_t count);

/** @brief Resolve a configured nprobe: 0 means sqrt(nlist) / 2, at least GV_IVF_DEFAULT_NPROBE; at most nlist, unless that is still 0. */
size_t ivf_resolve_nprobe(size_t nprobe, size_t nlist);

/** @brief Write the ids of the @p nprobe centroids nearest @p query (L2) to @p out, nearest first; returns the count. */
size_t ivf_select_probes(const float *query, const float *centroids, size_t nlist,
                         size_t dim, size_t nprobe, size_t *out);

/** @brief ivf_select_probes ranking centroids by angle when @p metric is COSINE, by L2 otherwise. */
size_t ivf_select_probes_metric(const float *query, const float *centroids, size_t nlist,
                                size_t dim, size_t nprobe, GV_DistanceType metric, size_t *out);

/** @brief Return 1 when @p metric is a known GV_DistanceType value. */
int ivf_metric_valid(uint32_t metric);

/** @brief Nearest centroid of @p vec, normalising it first when @p use_cosine is set. */
size_t ivf_assign_list(const float *vec, const float *centroids, size_t nlist, size_t dim,
                       int use_cosine);

/** Metadata test a search applies to its rows. */
typedef struct {
    const char *key;
    const char *value;
    const struct GV_Filter *expr;
    int active;
} GV_IVFRowTest;

/** @brief Row test for @p fk == @p fv plus the filters of this thread's search override. */
GV_IVFRowTest ivf_row_test(const char *fk, const char *fv);

/** @brief 1 when a row with @p meta passes @p t. */
int ivf_row_pass(const GV_IVFRowTest *t, const GV_Metadata *meta);

/** Tells when scanning further lists stopped paying for a filtered or range search. */
typedef struct {
    size_t rows;       /**< Matching rows in the list being scanned. */
    int improved;      /**< Set when one of them entered the result. */
    size_t idle_rows;
    size_t idle_lists;
} GV_IVFIdle;

/** @brief Close the list just scanned; 1 when at least @p lists in a row with matching rows brought nothing. */
int ivf_idle(GV_IVFIdle *s, size_t lists);

/**
 * Lists of one query, nearest first. An unfiltered walk visits nprobe lists; a filtered one goes on
 * until it holds k rows and further matching rows stopped improving them.
 */
typedef struct {
    size_t *order;
    size_t n;
    size_t pos;
    size_t nprobe;
    GV_IVFRowTest test;
    float *best;
    size_t k;
    size_t nbest;
    size_t tested;     /**< Rows whose metadata was read, and those of them that passed. */
    size_t passed;
    size_t skipped;    /**< Rows of this list too far to need their metadata read. */
    GV_IVFIdle idle;
} GV_IVFWalk;

/** @brief Order the lists for @p q and size the walk for the best @p k rows; 0 or -1 on OOM. */
int ivf_walk_init(GV_IVFWalk *w, const float *q, const float *centroids, size_t nlist, size_t dim,
                  size_t nprobe, int use_cosine, GV_DistanceType metric, size_t k,
                  const char *fk, const char *fv);

/** @brief Store the next list to scan in *list and return 1, or return 0 when the walk is over. */
int ivf_walk_next(GV_IVFWalk *w, size_t *list);

/** @brief Record a matching row at distance @p d. */
void ivf_walk_score(GV_IVFWalk *w, float d);

/** @brief 1 when a row with @p meta passes the walk's test. */
int ivf_walk_pass(GV_IVFWalk *w, const GV_Metadata *meta);

/** @brief 1 when measuring a row of @p dims floats before reading its metadata is the cheaper order. */
int ivf_walk_distance_first(const GV_IVFWalk *w, size_t dims);

/** @brief 1 when a row at @p d is nearer than @p worst and passes; farther rows are only counted. */
static inline int ivf_walk_near_pass(GV_IVFWalk *w, float d, float worst, const GV_Metadata *meta) {
    if (!(d < worst)) {
        w->skipped++;
        return 0;
    }
    return ivf_walk_pass(w, meta);
}

/** @brief Release the walk. */
void ivf_walk_free(GV_IVFWalk *w);

/** Position of an entry inside an inverted list. */
typedef struct {
    size_t list;
    size_t slot;
} GV_IVFLoc;

/** Dense id -> (list, slot) map giving IVF variants O(1) delete and update. */
typedef struct {
    GV_IVFLoc *loc;
    size_t cap;
} GV_IVFLocMap;

/** @brief Largest entry id a loader accepts: 4x the entries the rest of @p in can hold. */
size_t ivf_load_id_limit(FILE *in, size_t min_entry);

/** @brief Grow @p m so ids up to @p id can be stored; returns 0 or -1 on OOM. */
int ivf_loc_reserve(GV_IVFLocMap *m, size_t id);

/** @brief Record that @p id lives at (@p list, @p slot); returns 0 or -1 on OOM. */
int ivf_loc_set(GV_IVFLocMap *m, size_t id, size_t list, size_t slot);

/** @brief Look up @p id; returns 0 and fills list/slot, or -1 when absent. */
int ivf_loc_get(const GV_IVFLocMap *m, size_t id, size_t *list, size_t *slot);

/** @brief Forget @p id. */
void ivf_loc_clear(GV_IVFLocMap *m, size_t id);

/** @brief Release the map. */
void ivf_loc_free(GV_IVFLocMap *m);

/** Inverted-list entry shared by the quantizing IVF variants (SQ8, TurboQuant). */
typedef struct {
    GV_Vector *vector;  /**< Owned full-precision vector (rerank + output). */
    void *payload;      /**< Variant-specific code: owned, or in the list's codes when the set has a code_size. */
    size_t id;
    int deleted;
} GV_IVFEntry;

typedef struct {
    GV_IVFEntry *items;
    uint8_t *codes;     /**< Payloads side by side in slot order, code_size bytes each. */
    size_t size;
    size_t cap;
} GV_IVFEntryList;

typedef void (*GV_IVFPayloadFree)(void *payload);

/** Approximate (code-based) distances from the prepared query in @p ctx to @p n entries; NAN to skip one. */
typedef void (*GV_IVFApproxFn)(void *ctx, const GV_IVFEntry *const *e, size_t n, float *out);

/** Write an entry's payload between its floats and its metadata. */
typedef int (*GV_IVFPayloadWrite)(void *ctx, FILE *out, const GV_IVFEntry *e);

/** Produce an entry's payload on load (read it from @p in or rebuild it from @p data). */
typedef int (*GV_IVFPayloadRead)(void *ctx, FILE *in, const float *data, void **payload);

/** Centroids plus inverted lists of GV_IVFEntry with an id location map. */
typedef struct {
    size_t dim;
    size_t nlist;
    int use_cosine;
    float *centroids;
    GV_IVFEntryList *lists;
    GV_IVFLocMap loc;
    size_t live;
    size_t next_id;
    GV_IVFPayloadFree payload_free;
    size_t code_size;   /**< Set right after ivf_set_init to keep fixed-size payloads inside the lists. */
} GV_IVFEntrySet;

/** @brief Allocate @p nlist centroids of @p dim floats and as many zeroed lists of @p list_size bytes; returns 0 or -1. */
int ivf_lists_new(size_t nlist, size_t dim, size_t list_size, float **centroids, void **lists);

/** @brief Allocate the lists of a set made with nlist 0; a set that already has them must have @p nlist. */
int ivf_set_size(GV_IVFEntrySet *s, size_t nlist);

/** @brief Allocate centroids and @p nlist empty lists, or none yet for 0; returns 0 or -1. */
int ivf_set_init(GV_IVFEntrySet *s, size_t dim, size_t nlist, int use_cosine,
                 GV_IVFPayloadFree payload_free);

/** @brief Free every entry, list and the centroids. */
void ivf_set_free(GV_IVFEntrySet *s);

/** @brief Append an entry to @p list taking ownership of @p vec and @p payload on success. */
int ivf_set_add(GV_IVFEntrySet *s, size_t list, GV_Vector *vec, void *payload, size_t id, int deleted);

/** @brief Entry with @p id (live or deleted) and its list in *list, or NULL. */
GV_IVFEntry *ivf_set_find(GV_IVFEntrySet *s, size_t id, size_t *list);

/** @brief Tombstone live entry @p id; returns 0, or -1 when absent or already deleted. */
int ivf_set_delete(GV_IVFEntrySet *s, size_t id);

/** @brief Move entry @p id to list @p target; on failure nothing changes. */
int ivf_set_move(GV_IVFEntrySet *s, size_t id, size_t target);

/** @brief List for @p vec under @p centroids (normalised first for cosine sets). */
size_t ivf_set_assign(const GV_IVFEntrySet *s, const float *centroids, const float *vec);

/** @brief Live vectors (normalised for cosine sets) as a gv_alloc'd count x dim buffer, or NULL. */
float *ivf_set_snapshot_live(const GV_IVFEntrySet *s, size_t *out_count);

/** @brief Replace the centroids and reassign every live entry, dropping tombstones; 0 or -1. */
int ivf_set_apply_centroids(GV_IVFEntrySet *s, const float *centroids);

/** @brief Install trained centroids: reassign entries when any were added, else copy; 0 or -1. */
int ivf_set_install_centroids(GV_IVFEntrySet *s, const float *centroids, size_t nlist);

/** @brief Mean squared L2 distance of live entries to their centroid. */
float ivf_set_inertia(const GV_IVFEntrySet *s);

/** @brief k-NN over the probed lists ranked by @p approx, best @p rerank reranked; count or -1. */
int ivf_set_search(const GV_IVFEntrySet *s, const float *q, size_t k, size_t nprobe, size_t rerank,
                   GV_DistanceType dt, const char *fk, const char *fv,
                   GV_IVFApproxFn approx, void *ctx, GV_SearchResult *results);

/** @brief Exact range search over the probed lists, nearest first; returns the count or -1. */
int ivf_set_range_search(const GV_IVFEntrySet *s, const float *q, float radius, size_t max_results,
                         size_t nprobe, GV_DistanceType dt, const char *fk, const char *fv,
                         GV_SearchResult *results);

/** @brief Write the list count and every entry; @p wp (may be NULL) writes each payload. */
int ivf_set_save_lists(const GV_IVFEntrySet *s, FILE *out, GV_IVFPayloadWrite wp, void *ctx);

/** @brief Read lists written by ivf_set_save_lists; @p rp produces each payload. */
int ivf_set_load_lists(GV_IVFEntrySet *s, FILE *in, GV_IVFPayloadRead rp, void *ctx);

#endif
