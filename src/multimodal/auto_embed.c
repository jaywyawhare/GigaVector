/**
 * @file auto_embed.c
 * @brief Server-side auto-embedding: embed text and store the resulting vector.
 */

#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "core/memory.h"
#include "core/utils.h"
#include "multimodal/auto_embed.h"
#include "multimodal/embedding.h"
#include "storage/database.h"

#define AE_DEFAULT_MAX_CACHE         10000
#define AE_DEFAULT_MAX_TEXT_LENGTH   8192
#define AE_DEFAULT_BATCH_SIZE        32
#define AE_DEFAULT_TIMEOUT_SEC       30
#define AE_CUSTOM_DEFAULT_URL        "http://localhost:8080/v1/embeddings"

struct GV_AutoEmbedder {
    GV_EmbeddingService *service;
    size_t               max_text_length;
    size_t               batch_size;
    pthread_mutex_t      mutex;
    uint64_t             total_embeddings;
    uint64_t             failed_calls;
};

/** Map the auto-embed provider enum onto the embedding service's. */
static GV_EmbeddingProvider ae_provider(GV_AutoEmbedProvider p) {
    switch (p) {
    case GV_EMBED_PROVIDER_GOOGLE:      return GV_EMBEDDING_PROVIDER_GOOGLE;
    case GV_EMBED_PROVIDER_HUGGINGFACE: return GV_EMBEDDING_PROVIDER_HUGGINGFACE;
    case GV_EMBED_PROVIDER_CUSTOM:      return GV_EMBEDDING_PROVIDER_CUSTOM;
    case GV_EMBED_PROVIDER_OPENAI:
    default:                            return GV_EMBEDDING_PROVIDER_OPENAI;
    }
}

/** Clip @p text to max_text_length bytes on a UTF-8 boundary; a clipped copy is stored in *owned. */
static const char *ae_clip(const GV_AutoEmbedder *em, const char *text, char **owned) {
    *owned = NULL;
    size_t len = strlen(text);
    if (len <= em->max_text_length) return text;
    size_t cut = em->max_text_length;
    while (cut > 0 && ((unsigned char)text[cut] & 0xC0) == 0x80) cut--;
    char *copy = (char *)gv_alloc(cut + 1);
    if (!copy) return NULL;
    memcpy(copy, text, cut);
    copy[cut] = '\0';
    *owned = copy;
    return copy;
}

static void ae_count(GV_AutoEmbedder *em, uint64_t embedded, uint64_t failed) {
    pthread_mutex_lock(&em->mutex);
    em->total_embeddings += embedded;
    em->failed_calls += failed;
    pthread_mutex_unlock(&em->mutex);
}

void auto_embed_config_init(GV_AutoEmbedConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->provider          = GV_EMBED_PROVIDER_OPENAI;
    config->dimension         = 0;
    config->cache_embeddings  = 1;
    config->max_cache_entries = AE_DEFAULT_MAX_CACHE;
    config->max_text_length   = AE_DEFAULT_MAX_TEXT_LENGTH;
    config->batch_size        = AE_DEFAULT_BATCH_SIZE;
}

GV_AutoEmbedder *auto_embed_create(const GV_AutoEmbedConfig *config) {
    if (!config) return NULL;

    GV_AutoEmbedder *em = (GV_AutoEmbedder *)gv_calloc(1, sizeof(GV_AutoEmbedder));
    if (!em) return NULL;
    if (pthread_mutex_init(&em->mutex, NULL) != 0) {
        gv_free(em);
        return NULL;
    }
    em->max_text_length = config->max_text_length > 0 ? config->max_text_length
                                                      : AE_DEFAULT_MAX_TEXT_LENGTH;
    em->batch_size = config->batch_size > 0 ? (size_t)config->batch_size
                                            : AE_DEFAULT_BATCH_SIZE;

    GV_EmbeddingConfig ec = embedding_config_default();
    ec.provider = ae_provider(config->provider);
    ec.api_key = (char *)(uintptr_t)config->api_key;
    ec.model = (char *)(uintptr_t)config->model_name;
    ec.base_url = (char *)(uintptr_t)config->base_url;
    if (!ec.base_url && config->provider == GV_EMBED_PROVIDER_CUSTOM)
        ec.base_url = (char *)(uintptr_t)AE_CUSTOM_DEFAULT_URL;
    ec.embedding_dimension = config->dimension;
    ec.batch_size = em->batch_size;
    ec.enable_cache = config->cache_embeddings ? 1 : 0;
    ec.cache_size = config->max_cache_entries > 0 ? config->max_cache_entries
                                                  : AE_DEFAULT_MAX_CACHE;
    ec.timeout_seconds = AE_DEFAULT_TIMEOUT_SEC;
    em->service = embedding_service_create(&ec);
    if (!em->service) {
        pthread_mutex_destroy(&em->mutex);
        gv_free(em);
        return NULL;
    }
    return em;
}

void auto_embed_destroy(GV_AutoEmbedder *embedder) {
    if (!embedder) return;
    embedding_service_destroy(embedder->service);
    pthread_mutex_destroy(&embedder->mutex);
    gv_free(embedder);
}

float *auto_embed_text(GV_AutoEmbedder *embedder, const char *text,
                          size_t *out_dimension) {
    if (!embedder || !text || !out_dimension) return NULL;
    if (!embedder->service) {
        ae_count(embedder, 0, 1);
        return NULL;
    }

    char *owned = NULL;
    const char *input = ae_clip(embedder, text, &owned);
    if (!input) return NULL;

    float *vec = NULL;
    size_t dim = 0;
    int rc = embedding_generate(embedder->service, input, &dim, &vec);
    gv_free(owned);
    if (rc != 0 || !vec) {
        gv_free(vec);
        return NULL;
    }
    ae_count(embedder, 1, 0);
    *out_dimension = dim;
    return vec;
}

int auto_embed_add_text(GV_AutoEmbedder *embedder, GV_Database *db,
                           const char *text,
                           const char *metadata_key,
                           const char *metadata_value) {
    if (!embedder || !db || !text) return -1;

    size_t dim = 0;
    float *vec = auto_embed_text(embedder, text, &dim);
    if (!vec) return -1;

    int rc;
    if (metadata_key && metadata_value) {
        rc = db_add_vector_with_metadata(db, vec, dim, metadata_key, metadata_value);
    } else {
        rc = db_add_vector(db, vec, dim);
    }

    gv_free(vec);
    return rc;
}

int auto_embed_search_text(GV_AutoEmbedder *embedder, const GV_Database *db,
                              const char *text, size_t k, int distance_type,
                              size_t *out_indices, float *out_distances,
                              size_t *out_count) {
    if (!embedder || !db || !text || k == 0 || !out_count) return -1;

    size_t dim = 0;
    float *vec = auto_embed_text(embedder, text, &dim);
    if (!vec) return -1;

    GV_SearchResult *results = (GV_SearchResult *)gv_calloc(k, sizeof(GV_SearchResult));
    if (!results) { gv_free(vec); return -1; }

    int found = db_search_scored(db, vec, k, results, (GV_DistanceType)distance_type);
    gv_free(vec);

    if (found < 0) {
        gv_free(results);
        return -1;
    }

    size_t n = (size_t)found;
    if (n > k) n = k;

    for (size_t i = 0; i < n; i++) {
        if (out_indices)   out_indices[i]   = results[i].id;
        if (out_distances) out_distances[i] = results[i].distance;
    }

    *out_count = n;
    gv_free(results);
    return 0;
}

int auto_embed_text_batch(GV_AutoEmbedder *embedder, const char *const *texts, size_t count,
                          size_t *out_dims, float **out_vecs) {
    if (!embedder || !texts || count == 0 || !out_dims || !out_vecs) return -1;
    memset(out_vecs, 0, count * sizeof(*out_vecs));
    memset(out_dims, 0, count * sizeof(*out_dims));
    if (!embedder->service) {
        ae_count(embedder, 0, 1);
        return -1;
    }

    int total = 0;
    for (size_t offset = 0; offset < count; offset += embedder->batch_size) {
        size_t chunk = count - offset;
        if (chunk > embedder->batch_size) chunk = embedder->batch_size;

        const char **inputs = (const char **)gv_calloc(chunk, sizeof(char *));
        char **owned = (char **)gv_calloc(chunk, sizeof(char *));
        size_t *dims = NULL;
        float **vecs = NULL;
        int got = -1;
        if (inputs && owned) {
            int clip_ok = 1;
            for (size_t i = 0; i < chunk; i++) {
                const char *t = texts[offset + i];
                inputs[i] = t ? ae_clip(embedder, t, &owned[i]) : NULL;
                if (t && !inputs[i]) clip_ok = 0;
            }
            if (clip_ok) got = embedding_generate_batch(embedder->service, inputs, chunk, &dims, &vecs);
            for (size_t i = 0; i < chunk; i++) gv_free(owned[i]);
        }
        gv_free(owned);
        gv_free(inputs);
        if (got < 0 || !vecs || !dims) {
            gv_free(vecs);
            gv_free(dims);
            ae_count(embedder, 0, 1);
            continue;
        }
        for (size_t i = 0; i < chunk; i++) {
            out_vecs[offset + i] = vecs[i];
            out_dims[offset + i] = vecs[i] ? dims[i] : 0;
            if (vecs[i]) total++;
        }
        ae_count(embedder, (uint64_t)got, 0);
        gv_free(vecs);
        gv_free(dims);
    }
    return total;
}

int auto_embed_add_texts(GV_AutoEmbedder *embedder, GV_Database *db,
                            const char *const *texts, size_t count,
                            const char *const *metadata_keys,
                            const char *const *metadata_values) {
    if (!embedder || !db || !texts || count == 0) return -1;

    size_t *dims = (size_t *)gv_calloc(count, sizeof(size_t));
    float **vecs = (float **)gv_calloc(count, sizeof(float *));
    if (!dims || !vecs) {
        gv_free(dims);
        gv_free(vecs);
        return -1;
    }
    if (auto_embed_text_batch(embedder, texts, count, dims, vecs) < 0) {
        gv_free(dims);
        gv_free(vecs);
        return -1;
    }

    int total_added = 0;
    for (size_t i = 0; i < count; i++) {
        if (!vecs[i]) continue;
        int rc;
        if (metadata_keys && metadata_values && metadata_keys[i] && metadata_values[i]) {
            rc = db_add_vector_with_metadata(db, vecs[i], dims[i], metadata_keys[i],
                                             metadata_values[i]);
        } else {
            rc = db_add_vector(db, vecs[i], dims[i]);
        }
        if (rc == 0) total_added++;
        gv_free(vecs[i]);
    }
    gv_free(vecs);
    gv_free(dims);
    return total_added;
}

int auto_embed_get_stats(const GV_AutoEmbedder *embedder,
                            GV_AutoEmbedStats *stats) {
    if (!embedder || !stats) return -1;

    GV_AutoEmbedder *em = (GV_AutoEmbedder *)(uintptr_t)embedder;
    GV_EmbeddingStats es;
    memset(&es, 0, sizeof(es));
    if (em->service) embedding_service_get_stats(em->service, &es);

    pthread_mutex_lock(&em->mutex);
    stats->total_embeddings = em->total_embeddings;
    stats->api_errors       = es.api_errors + em->failed_calls;
    pthread_mutex_unlock(&em->mutex);

    stats->cache_hits     = es.cache_hits;
    stats->cache_misses   = es.cache_misses;
    stats->api_calls      = es.api_calls;
    stats->avg_latency_ms = es.api_calls > 0 ? es.total_latency_ms / (double)es.api_calls
                                             : 0.0;
    return 0;
}

void auto_embed_clear_cache(GV_AutoEmbedder *embedder) {
    if (!embedder || !embedder->service) return;
    embedding_service_clear_cache(embedder->service);
}
