/**
 * @file inference.c
 * @brief Integrated Inference API -- text in, search results out.
 *
 * Wraps the auto-embedding API (auto_embed.h) and the database API
 * (database.h) to provide a single-call interface: supply plain text,
 * get back search results with original text and metadata.
 *
 * Original text is stored in vector metadata under the reserved key
 * "_text".  User-supplied JSON metadata is stored under "_meta".
 * Thread-safe: the embedder and the database synchronise themselves, so no
 * engine lock is held across the embedding HTTP call.
 */

#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <stdio.h>
#include <limits.h>
#include "core/utils.h"

#include "multimodal/inference.h"
#include "multimodal/auto_embed.h"
#include "storage/database.h"
#include "search/distance.h"
#include "schema/metadata.h"

#define INF_DEFAULT_DIMENSION     1536
#define INF_GOOGLE_DIMENSION      768
#define INF_DEFAULT_CACHE_SIZE    10000
#define INF_DEFAULT_DISTANCE_TYPE 1       /* GV_DISTANCE_COSINE */

/** Reserved metadata key for the original text. */
#define INF_META_KEY_TEXT          "_text"
/** Reserved metadata key for user-supplied JSON metadata. */
#define INF_META_KEY_META          "_meta"

struct GV_InferenceEngine {
    GV_Database       *db;            /**< Backing vector database (not owned). */
    GV_AutoEmbedder   *embedder;      /**< Auto-embedding handle (owned). */
    int                distance_type;  /**< Configured distance metric. */
    size_t             dimension;      /**< Embedding dimension. */
};

/**
 * Map a provider name string to the corresponding GV_AutoEmbedProvider
 * enum value.  Returns GV_EMBED_PROVIDER_OPENAI for unrecognized strings.
 */
static GV_AutoEmbedProvider inf_resolve_provider(const char *name) {
    if (!name) return GV_EMBED_PROVIDER_OPENAI;

    if (strcmp(name, "google") == 0)      return GV_EMBED_PROVIDER_GOOGLE;
    if (strcmp(name, "huggingface") == 0)  return GV_EMBED_PROVIDER_HUGGINGFACE;

    return GV_EMBED_PROVIDER_OPENAI;
}

static const char *inf_default_model(const char *provider) {
    if (provider && strcmp(provider, "google") == 0) {
        return "text-embedding-004";
    }
    return "text-embedding-3-small";
}

static size_t inf_default_dimension(const char *provider) {
    if (provider && strcmp(provider, "google") == 0) {
        return INF_GOOGLE_DIMENSION;
    }
    return INF_DEFAULT_DIMENSION;
}

/**
 * Build a metadata key/value array that stores the original text and
 * optional user JSON.  Fills @p keys and @p values (caller-owned pointers
 * into the provided strings -- no copies are made here).
 *
 * @return Number of metadata entries (1 or 2).
 */
static size_t inf_build_metadata(const char *text, const char *metadata_json,
                                 const char *keys[2], const char *values[2]) {
    size_t n = 0;
    keys[n]   = INF_META_KEY_TEXT;
    values[n] = text;
    n++;

    if (metadata_json && metadata_json[0]) {
        keys[n]   = INF_META_KEY_META;
        values[n] = metadata_json;
        n++;
    }
    return n;
}

/**
 * Extract the "_text" value from a metadata linked list.
 * Returns a heap-allocated copy, or NULL if not found.
 */
static char *inf_extract_text(const GV_Metadata *meta) {
    while (meta) {
        if (meta->key && strcmp(meta->key, INF_META_KEY_TEXT) == 0) {
            return meta->value ? gv_dup_cstr(meta->value) : NULL;
        }
        meta = meta->next;
    }
    return NULL;
}

/**
 * Extract the "_meta" value from a metadata linked list.
 * Returns a heap-allocated copy, or NULL if not found.
 */
static char *inf_extract_meta_json(const GV_Metadata *meta) {
    while (meta) {
        if (meta->key && strcmp(meta->key, INF_META_KEY_META) == 0) {
            return meta->value ? gv_dup_cstr(meta->value) : NULL;
        }
        meta = meta->next;
    }
    return NULL;
}

/** @brief Fill @p out from a search hit, copying its text and JSON metadata under the database read lock. */
static int inf_populate_result(const GV_Database *db, const GV_SearchResult *sr, float *scratch,
                               size_t dim, GV_InferenceResult *out) {
    out->distance      = sr->distance;
    out->index         = (size_t)-1;
    out->text          = NULL;
    out->metadata_json = NULL;

    GV_Metadata *meta = NULL;
    if (db_get_vector_copy(db, sr->id, scratch, dim, &meta) != 0) {
        return 0;
    }
    out->index         = sr->id;
    out->text          = inf_extract_text(meta);
    out->metadata_json = inf_extract_meta_json(meta);
    metadata_free(meta);
    return 0;
}

/** @brief Run a (optionally filtered) search for @p query_text and fill @p results. */
static int inf_search(GV_InferenceEngine *eng, const char *query_text, size_t k,
                      const char *filter_expr, GV_InferenceResult *results) {
    size_t dim = 0;
    float *vec = auto_embed_text(eng->embedder, query_text, &dim);
    if (!vec) return -1;

    size_t db_dim = database_dimension(eng->db);
    GV_SearchResult *sr = (GV_SearchResult *)gv_calloc(k, sizeof(GV_SearchResult));
    float *scratch = (float *)gv_alloc((db_dim ? db_dim : 1) * sizeof(float));
    if (!sr || !scratch) {
        gv_free(vec);
        gv_free(sr);
        gv_free(scratch);
        return -1;
    }

    int found = filter_expr
                    ? db_search_with_filter_expr(eng->db, vec, k, sr,
                                                 (GV_DistanceType)eng->distance_type, filter_expr)
                    : db_search(eng->db, vec, k, sr, (GV_DistanceType)eng->distance_type);
    gv_free(vec);
    if (found < 0) {
        gv_free(sr);
        gv_free(scratch);
        return -1;
    }

    int count = found > (int)k ? (int)k : found;
    for (int i = 0; i < count; i++) {
        memset(&results[i], 0, sizeof(results[i]));
        inf_populate_result(eng->db, &sr[i], scratch, db_dim, &results[i]);
    }
    gv_search_results_free(sr, (size_t)count);
    gv_free(sr);
    gv_free(scratch);
    return count;
}

/** @brief Insert one embedded text and return its slot via db_add_vectors_ex, or -1. */
static long inf_insert(GV_InferenceEngine *eng, const float *vec, size_t dim, const char *text,
                       const char *metadata_json) {
    const char *keys[2];
    const char *values[2];
    GV_BatchItem item;
    item.data      = vec;
    item.dimension = dim;
    item.n_meta    = inf_build_metadata(text, metadata_json, keys, values);
    item.keys      = keys;
    item.values    = values;
    size_t slot = 0;
    int status = GV_BATCH_EINVAL;
    if (db_add_vectors_ex(eng->db, &item, 1, &slot, &status) != 1 || status != GV_BATCH_OK) {
        return -1;
    }
    return (long)slot;
}

void inference_config_init(GV_InferenceConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->embed_provider = "openai";
    config->model          = "text-embedding-3-small";
    config->dimension      = INF_DEFAULT_DIMENSION;
    config->distance_type  = INF_DEFAULT_DISTANCE_TYPE;
    config->cache_size     = INF_DEFAULT_CACHE_SIZE;
}

GV_InferenceEngine *inference_create(void *db,
                                        const GV_InferenceConfig *config) {
    if (!db || !config) return NULL;

    const char *provider = config->embed_provider ? config->embed_provider : "openai";

    GV_InferenceEngine *eng = (GV_InferenceEngine *)gv_calloc(1, sizeof(*eng));
    if (!eng) return NULL;

    eng->db            = (GV_Database *)db;
    eng->distance_type = config->distance_type;
    eng->dimension     = config->dimension > 0 ? config->dimension
                                                : inf_default_dimension(provider);

    GV_AutoEmbedConfig ae_cfg;
    auto_embed_config_init(&ae_cfg);

    ae_cfg.provider          = inf_resolve_provider(provider);
    ae_cfg.api_key           = config->api_key;
    ae_cfg.model_name        = config->model ? config->model
                                             : inf_default_model(provider);
    ae_cfg.dimension         = eng->dimension;
    ae_cfg.cache_embeddings  = 1;
    ae_cfg.max_cache_entries = config->cache_size > 0 ? config->cache_size
                                                      : INF_DEFAULT_CACHE_SIZE;

    eng->embedder = auto_embed_create(&ae_cfg);
    if (!eng->embedder) {
        gv_free(eng);
        return NULL;
    }

    return eng;
}

void inference_destroy(GV_InferenceEngine *eng) {
    if (!eng) return;

    auto_embed_destroy(eng->embedder);
    gv_free(eng);
}

int inference_add(GV_InferenceEngine *eng, const char *text,
                     const char *metadata_json) {
    if (!eng || !text) return -1;

    size_t dim = 0;
    float *vec = auto_embed_text(eng->embedder, text, &dim);
    if (!vec) return -1;

    long slot = inf_insert(eng, vec, dim, text, metadata_json);
    gv_free(vec);
    return slot < 0 || slot > INT_MAX ? -1 : (int)slot;
}

int inference_add_batch(GV_InferenceEngine *eng, const char **texts,
                           const char **metadata_jsons, size_t count) {
    if (!eng || !texts || count == 0) return -1;

    size_t *dims = (size_t *)gv_calloc(count, sizeof(size_t));
    float **vecs = (float **)gv_calloc(count, sizeof(float *));
    GV_BatchItem *items = (GV_BatchItem *)gv_calloc(count, sizeof(GV_BatchItem));
    const char **kv = (const char **)gv_calloc(count * 4, sizeof(char *));
    int *status = (int *)gv_calloc(count, sizeof(int));
    int failures = 0;
    if (!dims || !vecs || !items || !kv || !status ||
        auto_embed_text_batch(eng->embedder, (const char *const *)texts, count, dims, vecs) < 0) {
        failures = 1;
    } else {
        size_t n = 0;
        for (size_t i = 0; i < count; i++) {
            if (!texts[i] || !vecs[i]) {
                failures++;
                continue;
            }
            const char **keys = kv + 4 * n;
            const char **values = keys + 2;
            const char *meta_json = metadata_jsons ? metadata_jsons[i] : NULL;
            items[n].data      = vecs[i];
            items[n].dimension = dims[i];
            items[n].n_meta    = inf_build_metadata(texts[i], meta_json, keys, values);
            items[n].keys      = keys;
            items[n].values    = values;
            n++;
        }
        if (n > 0) {
            int added = db_add_vectors_ex(eng->db, items, n, NULL, status);
            if (added < 0 || (size_t)added != n) failures++;
        }
    }
    for (size_t i = 0; vecs && i < count; i++) gv_free(vecs[i]);
    gv_free(vecs);
    gv_free(dims);
    gv_free(items);
    gv_free(kv);
    gv_free(status);
    return failures == 0 ? 0 : -1;
}

int inference_search(GV_InferenceEngine *eng, const char *query_text,
                        size_t k, GV_InferenceResult *results) {
    if (!eng || !query_text || k == 0 || !results) return -1;
    return inf_search(eng, query_text, k, NULL, results);
}

int inference_search_filtered(GV_InferenceEngine *eng,
                                 const char *query_text, size_t k,
                                 const char *filter_expr,
                                 GV_InferenceResult *results) {
    if (!eng || !query_text || k == 0 || !filter_expr || !results) return -1;
    return inf_search(eng, query_text, k, filter_expr, results);
}

int inference_upsert(GV_InferenceEngine *eng, size_t index,
                        const char *text, const char *metadata_json) {
    if (!eng || !text) return -1;

    size_t dim = 0;
    float *vec = auto_embed_text(eng->embedder, text, &dim);
    if (!vec) return -1;

    const char *keys[2];
    const char *values[2];
    size_t meta_count = inf_build_metadata(text, metadata_json, keys, values);

    int rc = db_upsert_with_metadata(
        eng->db, index, vec, dim,
        (const char *const *)keys, (const char *const *)values, meta_count);

    gv_free(vec);
    return rc;
}

void inference_free_results(GV_InferenceResult *results, size_t count) {
    if (!results) return;

    for (size_t i = 0; i < count; i++) {
        gv_free(results[i].text);
        results[i].text = NULL;
        gv_free(results[i].metadata_json);
        results[i].metadata_json = NULL;
    }
}
