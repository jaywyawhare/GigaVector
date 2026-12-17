/**
 * @file embedding.c
 * @brief Embedding service implementation with support for multiple providers,
 * batch processing, and caching.
 */

#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>

#include "multimodal/embedding.h"
#include "multimodal/provider_http.h"
#include "core/http_client.h"
#include "core/utils.h"
#include "features/json.h"

#define MAX_RESPONSE_SIZE (10 * 1024 * 1024)  // 10MB for batch responses
#define DEFAULT_BATCH_SIZE 100
#define DEFAULT_TIMEOUT 30

typedef struct CacheEntry {
    char *key;                    /* Text key */
    float *embedding;             /* Embedding vector */
    size_t embedding_dim;         /* Dimension */
    time_t timestamp;             /* Creation time */
    uint64_t access_count;        /* Access count for LRU */
    struct CacheEntry *next;      /* Hash table chain */
    struct CacheEntry *prev_lru;  /* LRU list */
    struct CacheEntry *next_lru;  /* LRU list */
} CacheEntry;

struct GV_EmbeddingCache {
    CacheEntry **buckets;         /* Hash table buckets */
    size_t bucket_count;          /* Number of buckets */
    size_t max_size;              /* Maximum entries (0 = unlimited) */
    size_t current_size;          /* Current number of entries */
    uint64_t hits;                /* Cache hits */
    uint64_t misses;              /* Cache misses */
    CacheEntry *lru_head;         /* LRU head (most recently used) */
    CacheEntry *lru_tail;         /* LRU tail (least recently used) */
    pthread_mutex_t mutex;        /* Thread safety */
};

struct GV_EmbeddingService {
    GV_EmbeddingConfig config;
    GV_EmbeddingCache *cache;
    GV_HttpRetryPolicy retry;
    pthread_mutex_t mutex;
    char *last_error;
    GV_EmbeddingStats stats;
};

GV_EmbeddingCache *embedding_cache_create(size_t max_size) {
    GV_EmbeddingCache *cache = (GV_EmbeddingCache *)gv_calloc(1, sizeof(GV_EmbeddingCache));
    if (cache == NULL) {
        return NULL;
    }
    
    cache->bucket_count = 1024;
    cache->max_size = max_size;
    cache->current_size = 0;
    cache->hits = 0;
    cache->misses = 0;
    cache->lru_head = NULL;
    cache->lru_tail = NULL;
    
    cache->buckets = (CacheEntry **)gv_calloc(cache->bucket_count, sizeof(CacheEntry *));
    if (cache->buckets == NULL) {
        gv_free(cache);
        return NULL;
    }
    
    if (pthread_mutex_init(&cache->mutex, NULL) != 0) {
        gv_free(cache->buckets);
        gv_free(cache);
        return NULL;
    }
    
    return cache;
}

static void remove_from_lru(GV_EmbeddingCache *cache, CacheEntry *entry) {
    if (entry->prev_lru) {
        entry->prev_lru->next_lru = entry->next_lru;
    } else {
        cache->lru_head = entry->next_lru;
    }
    if (entry->next_lru) {
        entry->next_lru->prev_lru = entry->prev_lru;
    } else {
        cache->lru_tail = entry->prev_lru;
    }
    entry->prev_lru = NULL;
    entry->next_lru = NULL;
}

static void add_to_lru_head(GV_EmbeddingCache *cache, CacheEntry *entry) {
    entry->next_lru = cache->lru_head;
    entry->prev_lru = NULL;
    if (cache->lru_head) {
        cache->lru_head->prev_lru = entry;
    }
    cache->lru_head = entry;
    if (cache->lru_tail == NULL) {
        cache->lru_tail = entry;
    }
}

static void evict_lru(GV_EmbeddingCache *cache) {
    if (cache->lru_tail == NULL) {
        return;
    }
    
    CacheEntry *entry = cache->lru_tail;
    size_t hash = hash_str(entry->key) % cache->bucket_count;
    
    CacheEntry **prev = &cache->buckets[hash];
    while (*prev != entry) {
        prev = &(*prev)->next;
    }
    *prev = entry->next;
    remove_from_lru(cache, entry);
    gv_free(entry->key);
    gv_free(entry->embedding);
    gv_free(entry);
    cache->current_size--;
}

/** @brief Find @p text under the held cache mutex, bumping LRU order and hit/miss counters. */
static CacheEntry *cache_lookup_locked(GV_EmbeddingCache *cache, const char *text) {
    size_t hash = hash_str(text) % cache->bucket_count;
    for (CacheEntry *entry = cache->buckets[hash]; entry != NULL; entry = entry->next) {
        if (strcmp(entry->key, text) == 0) {
            remove_from_lru(cache, entry);
            add_to_lru_head(cache, entry);
            entry->access_count++;
            cache->hits++;
            return entry;
        }
    }
    cache->misses++;
    return NULL;
}

int embedding_cache_get(GV_EmbeddingCache *cache,
                          const char *text,
                          size_t *embedding_dim,
                          const float **embedding) {
    if (cache == NULL || text == NULL || embedding_dim == NULL || embedding == NULL) {
        return -1;
    }

    pthread_mutex_lock(&cache->mutex);
    CacheEntry *entry = cache_lookup_locked(cache, text);
    if (entry) {
        *embedding_dim = entry->embedding_dim;
        *embedding = entry->embedding;
    }
    pthread_mutex_unlock(&cache->mutex);
    return entry ? 1 : 0;
}

int embedding_cache_get_copy(GV_EmbeddingCache *cache,
                               const char *text,
                               size_t *embedding_dim,
                               float **embedding) {
    if (cache == NULL || text == NULL || embedding_dim == NULL || embedding == NULL) {
        return -1;
    }

    int rc = 0;
    pthread_mutex_lock(&cache->mutex);
    CacheEntry *entry = cache_lookup_locked(cache, text);
    if (entry) {
        float *copy = (float *)gv_alloc(entry->embedding_dim * sizeof(float));
        if (copy) {
            memcpy(copy, entry->embedding, entry->embedding_dim * sizeof(float));
            *embedding_dim = entry->embedding_dim;
            *embedding = copy;
            rc = 1;
        } else {
            rc = -1;
        }
    }
    pthread_mutex_unlock(&cache->mutex);
    return rc;
}

int embedding_cache_put(GV_EmbeddingCache *cache,
                           const char *text,
                           size_t embedding_dim,
                           const float *embedding) {
    if (cache == NULL || text == NULL || embedding == NULL || embedding_dim == 0) {
        return -1;
    }
    
    pthread_mutex_lock(&cache->mutex);
    
    size_t hash = hash_str(text) % cache->bucket_count;
    CacheEntry *entry = cache->buckets[hash];
    
    while (entry != NULL) {
        if (strcmp(entry->key, text) == 0) {
            if (entry->embedding_dim != embedding_dim) {
                float *fresh = (float *)gv_alloc(embedding_dim * sizeof(float));
                if (fresh == NULL) {
                    pthread_mutex_unlock(&cache->mutex);
                    return -1;
                }
                gv_free(entry->embedding);
                entry->embedding = fresh;
                entry->embedding_dim = embedding_dim;
            }
            memcpy(entry->embedding, embedding, embedding_dim * sizeof(float));
            remove_from_lru(cache, entry);
            add_to_lru_head(cache, entry);
            entry->access_count++;
            
            pthread_mutex_unlock(&cache->mutex);
            return 0;
        }
        entry = entry->next;
    }
    
    if (cache->max_size > 0 && cache->current_size >= cache->max_size) {
        evict_lru(cache);
    }

    entry = (CacheEntry *)gv_calloc(1, sizeof(CacheEntry));
    if (entry == NULL) {
        pthread_mutex_unlock(&cache->mutex);
        return -1;
    }
    
    entry->key = gv_dup_cstr(text);
    if (entry->key == NULL) {
        gv_free(entry);
        pthread_mutex_unlock(&cache->mutex);
        return -1;
    }
    
    entry->embedding = (float *)gv_alloc(embedding_dim * sizeof(float));
    if (entry->embedding == NULL) {
        gv_free(entry->key);
        gv_free(entry);
        pthread_mutex_unlock(&cache->mutex);
        return -1;
    }
    
    memcpy(entry->embedding, embedding, embedding_dim * sizeof(float));
    entry->embedding_dim = embedding_dim;
    entry->timestamp = time(NULL);
    entry->access_count = 1;
    
    entry->next = cache->buckets[hash];
    cache->buckets[hash] = entry;
    add_to_lru_head(cache, entry);
    
    cache->current_size++;
    pthread_mutex_unlock(&cache->mutex);
    return 0;
}

void embedding_cache_clear(GV_EmbeddingCache *cache) {
    if (cache == NULL) {
        return;
    }
    
    pthread_mutex_lock(&cache->mutex);
    
    for (size_t i = 0; i < cache->bucket_count; i++) {
        CacheEntry *entry = cache->buckets[i];
        while (entry != NULL) {
            CacheEntry *next = entry->next;
            gv_free(entry->key);
            gv_free(entry->embedding);
            gv_free(entry);
            entry = next;
        }
        cache->buckets[i] = NULL;
    }
    
    cache->current_size = 0;
    cache->lru_head = NULL;
    cache->lru_tail = NULL;
    cache->hits = 0;
    cache->misses = 0;
    
    pthread_mutex_unlock(&cache->mutex);
}

void embedding_cache_stats(GV_EmbeddingCache *cache,
                              size_t *size,
                              uint64_t *hits,
                              uint64_t *misses) {
    if (cache == NULL) {
        return;
    }
    
    pthread_mutex_lock(&cache->mutex);
    if (size) *size = cache->current_size;
    if (hits) *hits = cache->hits;
    if (misses) *misses = cache->misses;
    pthread_mutex_unlock(&cache->mutex);
}

void embedding_cache_destroy(GV_EmbeddingCache *cache) {
    if (cache == NULL) {
        return;
    }
    
    embedding_cache_clear(cache);
    gv_free(cache->buckets);
    pthread_mutex_destroy(&cache->mutex);
    gv_free(cache);
}

GV_EmbeddingConfig embedding_config_default(void) {
    GV_EmbeddingConfig config;
    memset(&config, 0, sizeof(config));
    config.provider = GV_EMBEDDING_PROVIDER_NONE;
    config.embedding_dimension = 0;
    config.batch_size = DEFAULT_BATCH_SIZE;
    config.enable_cache = 1;
    config.cache_size = 1000;
    config.timeout_seconds = DEFAULT_TIMEOUT;
    return config;
}

void embedding_config_free(GV_EmbeddingConfig *config) {
    if (config == NULL) {
        return;
    }
    if (config->api_key) {
        gv_free(config->api_key);
        config->api_key = NULL;
    }
    if (config->model) {
        gv_free(config->model);
        config->model = NULL;
    }
    if (config->base_url) {
        gv_free(config->base_url);
        config->base_url = NULL;
    }
    if (config->huggingface_model_path) {
        gv_free(config->huggingface_model_path);
        config->huggingface_model_path = NULL;
    }
}

/** Record @p msg as the service's last error. */
static void embedding_set_error(GV_EmbeddingService *service, const char *msg) {
    char *copy = msg ? gv_dup_cstr(msg) : NULL;
    pthread_mutex_lock(&service->mutex);
    gv_free(service->last_error);
    service->last_error = copy;
    pthread_mutex_unlock(&service->mutex);
}

static double embedding_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static const char *embedding_model(const GV_EmbeddingService *service) {
    if (service->config.model) return service->config.model;
    return service->config.provider == GV_EMBEDDING_PROVIDER_GOOGLE
               ? "text-embedding-004" : "text-embedding-3-small";
}

/** Resolve the endpoint URL for a (batch) embedding request into @p url. */
static void embedding_url(const GV_EmbeddingService *service, char *url, size_t cap) {
    const char *base = service->config.base_url;
    switch (service->config.provider) {
        case GV_EMBEDDING_PROVIDER_GOOGLE: {
            const char *model = embedding_model(service);
            if (base)
                snprintf(url, cap, "%s", base);
            else
                snprintf(url, cap,
                         "https://generativelanguage.googleapis.com/v1beta/%s%s:batchEmbedContents",
                         strncmp(model, "models/", 7) == 0 ? "" : "models/", model);
            break;
        }
        case GV_EMBEDDING_PROVIDER_HUGGINGFACE:
            if (!base) base = "http://localhost:3000/v1/embeddings";
            snprintf(url, cap, strstr(base, "/embeddings") ? "%s" : "%s/embeddings", base);
            break;
        default:
            snprintf(url, cap, "%s", base ? base : "https://api.openai.com/v1/embeddings");
            break;
    }
}

/** gv_json_object_set that takes ownership of @p v (freed on failure); 1 on success. */
static int emb_jset(GV_JsonValue *o, const char *k, GV_JsonValue *v) {
    if (!v) return 0;
    if (gv_json_object_set(o, k, v) != GV_JSON_OK) { gv_json_free(v); return 0; }
    return 1;
}

/** gv_json_array_push that takes ownership of @p v (freed on failure); 1 on success. */
static int emb_jpush(GV_JsonValue *a, GV_JsonValue *v) {
    if (!v) return 0;
    if (gv_json_array_push(a, v) != GV_JSON_OK) { gv_json_free(v); return 0; }
    return 1;
}

/** Build the provider request body for @p texts; gv_alloc'd JSON or NULL. */
static char *embedding_build_request(const GV_EmbeddingService *service,
                                     const char *const *texts, size_t n) {
    GV_JsonValue *root = gv_json_object();
    if (!root) return NULL;
    int ok;
    size_t dim = service->config.embedding_dimension;
    if (service->config.provider == GV_EMBEDDING_PROVIDER_GOOGLE) {
        const char *model = embedding_model(service);
        size_t mlen = strlen(model) + 8;
        char *qualified = (char *)gv_alloc(mlen);
        GV_JsonValue *reqs = gv_json_array();
        ok = qualified != NULL && emb_jset(root, "requests", reqs);
        if (!qualified) gv_json_free(reqs);
        if (ok) snprintf(qualified, mlen, "%s%s",
                         strncmp(model, "models/", 7) == 0 ? "" : "models/", model);
        for (size_t i = 0; ok && i < n; i++) {
            GV_JsonValue *r = gv_json_object();
            if (!emb_jpush(reqs, r)) { ok = 0; break; }
            GV_JsonValue *content = gv_json_object();
            if (!emb_jset(r, "content", content)) { ok = 0; break; }
            GV_JsonValue *parts = gv_json_array();
            if (!emb_jset(content, "parts", parts)) { ok = 0; break; }
            GV_JsonValue *part = gv_json_object();
            if (!emb_jpush(parts, part)) { ok = 0; break; }
            ok = emb_jset(part, "text", gv_json_string(texts[i])) &&
                 emb_jset(r, "model", gv_json_string(qualified)) &&
                 (dim == 0 || emb_jset(r, "outputDimensionality", gv_json_number((double)dim)));
        }
        gv_free(qualified);
    } else {
        GV_JsonValue *input = gv_json_array();
        ok = emb_jset(root, "input", input);
        for (size_t i = 0; ok && i < n; i++)
            ok = emb_jpush(input, gv_json_string(texts[i]));
        int hf = service->config.provider == GV_EMBEDDING_PROVIDER_HUGGINGFACE;
        if (ok && (!hf || service->config.model))
            ok = emb_jset(root, "model", gv_json_string(embedding_model(service)));
        if (ok && dim > 0 && !hf)
            ok = emb_jset(root, "dimensions", gv_json_number((double)dim));
    }
    char *out = ok ? gv_json_stringify(root, false) : NULL;
    gv_json_free(root);
    return out;
}

/** Copy a JSON array of numbers into a gv_alloc'd float vector; 0 on success. */
static int embedding_json_vector(const GV_JsonValue *arr, float **out, size_t *dim) {
    size_t n = gv_json_is_array(arr) ? gv_json_array_length(arr) : 0;
    if (n == 0) return -1;
    float *v = (float *)gv_alloc(n * sizeof(float));
    if (!v) return -1;
    for (size_t i = 0; i < n; i++) {
        double d;
        if (gv_json_get_number(gv_json_array_get(arr, i), &d) != GV_JSON_OK) {
            gv_free(v);
            return -1;
        }
        v[i] = (float)d;
    }
    *out = v;
    *dim = n;
    return 0;
}

/** Parse a provider response into embs/dims[0..n); returns the parsed count or -1. */
static int embedding_parse_response(const GV_EmbeddingService *service, const char *body,
                                    size_t n, size_t *dims, float **embs) {
    GV_JsonError jerr;
    GV_JsonValue *root = gv_json_parse(body, &jerr);
    if (!root) return -1;
    int google = service->config.provider == GV_EMBEDDING_PROVIDER_GOOGLE;
    const GV_JsonValue *items = gv_json_object_get(root, google ? "embeddings" : "data");
    if (!gv_json_is_array(items)) {
        gv_json_free(root);
        return -1;
    }
    int count = 0;
    size_t len = gv_json_array_length(items);
    for (size_t i = 0; i < len; i++) {
        const GV_JsonValue *item = gv_json_array_get(items, i);
        size_t slot = i;
        if (!google) {
            double idx;
            if (gv_json_get_number(gv_json_object_get(item, "index"), &idx) == GV_JSON_OK) {
                if (idx < 0 || idx >= (double)n) continue;
                slot = (size_t)idx;
            }
        }
        if (slot >= n || embs[slot]) continue;
        const GV_JsonValue *vec = gv_json_object_get(item, google ? "values" : "embedding");
        if (embedding_json_vector(vec, &embs[slot], &dims[slot]) == 0) count++;
    }
    gv_json_free(root);
    return count;
}

/** One provider request for @p texts (retried by the HTTP layer); returns parsed count or -1. */
static int embedding_provider_batch(GV_EmbeddingService *service, const char *const *texts,
                                    size_t n, size_t *dims, float **embs) {
    if (service->config.provider == GV_EMBEDDING_PROVIDER_NONE) return -1;
    char *body = embedding_build_request(service, texts, n);
    if (!body) {
        embedding_set_error(service, "failed to build embedding request");
        return -1;
    }
    char url[2048];
    embedding_url(service, url, sizeof(url));

    char auth[1024];
    const char *hdrs[2];
    size_t num_hdrs = 0;
    hdrs[num_hdrs++] = "Content-Type: application/json";
    if (service->config.api_key && service->config.api_key[0]) {
        snprintf(auth, sizeof(auth),
                 service->config.provider == GV_EMBEDDING_PROVIDER_GOOGLE
                     ? "x-goog-api-key: %s" : "Authorization: Bearer %s",
                 service->config.api_key);
        hdrs[num_hdrs++] = auth;
    }

    double t0 = embedding_now_ms();
    GV_ProviderReply reply;
    int rc = gv_provider_post_json(url, hdrs, num_hdrs, body,
                                   service->config.timeout_seconds > 0
                                       ? service->config.timeout_seconds : DEFAULT_TIMEOUT,
                                   MAX_RESPONSE_SIZE, &service->retry, &reply);
    double elapsed = embedding_now_ms() - t0;
    gv_free(body);

    int parsed = -1;
    if (rc == 0) {
        parsed = embedding_parse_response(service, reply.body, n, dims, embs);
        if (parsed < 0) embedding_set_error(service, "malformed embedding response");
    } else {
        embedding_set_error(service, reply.error);
    }
    gv_provider_reply_free(&reply);

    pthread_mutex_lock(&service->mutex);
    service->stats.api_calls++;
    service->stats.total_latency_ms += elapsed;
    if (parsed < 0) service->stats.api_errors++;
    pthread_mutex_unlock(&service->mutex);
    return parsed;
}

/** Look @p text up in the cache, counting the hit or miss. Returns 1 on hit. */
static int embedding_cache_lookup(GV_EmbeddingService *service, const char *text,
                                  size_t *dim, float **emb) {
    if (!service->cache) return 0;
    int hit = embedding_cache_get_copy(service->cache, text, dim, emb) == 1;
    pthread_mutex_lock(&service->mutex);
    if (hit) service->stats.cache_hits++;
    else service->stats.cache_misses++;
    pthread_mutex_unlock(&service->mutex);
    return hit;
}

GV_EmbeddingService *embedding_service_create(const GV_EmbeddingConfig *config) {
    if (config == NULL || config->provider == GV_EMBEDDING_PROVIDER_NONE) {
        return NULL;
    }
    if (!gv_http_available()) {
        return NULL;
    }

    GV_EmbeddingService *service = (GV_EmbeddingService *)gv_calloc(1, sizeof(GV_EmbeddingService));
    if (service == NULL) {
        return NULL;
    }
    if (pthread_mutex_init(&service->mutex, NULL) != 0) {
        gv_free(service);
        return NULL;
    }

    service->config = *config;
    service->config.api_key = NULL;
    service->config.model = NULL;
    service->config.base_url = NULL;
    service->config.huggingface_model_path = NULL;
    if (service->config.batch_size == 0) service->config.batch_size = DEFAULT_BATCH_SIZE;
    service->retry = gv_http_retry_policy_default();

    int ok = 1;
    if (config->api_key) ok &= (service->config.api_key = gv_dup_cstr(config->api_key)) != NULL;
    if (config->model) ok &= (service->config.model = gv_dup_cstr(config->model)) != NULL;
    if (config->base_url) ok &= (service->config.base_url = gv_dup_cstr(config->base_url)) != NULL;
    if (config->huggingface_model_path)
        ok &= (service->config.huggingface_model_path =
                   gv_dup_cstr(config->huggingface_model_path)) != NULL;
    if (ok && config->enable_cache) {
        service->cache = embedding_cache_create(config->cache_size);
        ok = service->cache != NULL;
    }
    if (!ok) {
        embedding_service_destroy(service);
        return NULL;
    }
    return service;
}

void embedding_service_destroy(GV_EmbeddingService *service) {
    if (service == NULL) {
        return;
    }
    embedding_cache_destroy(service->cache);
    embedding_config_free(&service->config);
    gv_free(service->last_error);
    pthread_mutex_destroy(&service->mutex);
    gv_free(service);
}

int embedding_generate(GV_EmbeddingService *service,
                          const char *text,
                          size_t *embedding_dim,
                          float **embedding) {
    if (service == NULL || text == NULL || embedding_dim == NULL || embedding == NULL) {
        return -1;
    }
    *embedding = NULL;
    *embedding_dim = 0;
    if (embedding_cache_lookup(service, text, embedding_dim, embedding)) return 0;

    const char *texts[1] = {text};
    if (embedding_provider_batch(service, texts, 1, embedding_dim, embedding) != 1) {
        gv_free(*embedding);
        *embedding = NULL;
        *embedding_dim = 0;
        return -1;
    }
    if (service->cache) {
        embedding_cache_put(service->cache, text, *embedding_dim, *embedding);
    }
    return 0;
}

int embedding_generate_batch(GV_EmbeddingService *service,
                                const char **texts,
                                size_t text_count,
                                size_t **embedding_dims,
                                float ***embeddings) {
    if (service == NULL || texts == NULL || text_count == 0 ||
        embedding_dims == NULL || embeddings == NULL) {
        return -1;
    }

    size_t *dims = (size_t *)gv_calloc(text_count, sizeof(size_t));
    float **embs = (float **)gv_calloc(text_count, sizeof(float *));
    size_t *miss_idx = (size_t *)gv_alloc(text_count * sizeof(size_t));
    const char **miss_texts = (const char **)gv_alloc(text_count * sizeof(char *));
    size_t *miss_dims = (size_t *)gv_calloc(text_count, sizeof(size_t));
    float **miss_embs = (float **)gv_calloc(text_count, sizeof(float *));
    if (!dims || !embs || !miss_idx || !miss_texts || !miss_dims || !miss_embs) {
        gv_free(dims); gv_free(embs); gv_free(miss_idx);
        gv_free(miss_texts); gv_free(miss_dims); gv_free(miss_embs);
        return -1;
    }

    size_t success_count = 0;
    size_t miss_count = 0;
    for (size_t i = 0; i < text_count; i++) {
        if (texts[i] == NULL) continue;
        if (embedding_cache_lookup(service, texts[i], &dims[i], &embs[i])) {
            success_count++;
        } else {
            miss_idx[miss_count] = i;
            miss_texts[miss_count++] = texts[i];
        }
    }

    size_t chunk_max = service->config.batch_size ? service->config.batch_size : DEFAULT_BATCH_SIZE;
    for (size_t off = 0; off < miss_count; off += chunk_max) {
        size_t chunk = miss_count - off < chunk_max ? miss_count - off : chunk_max;
        if (embedding_provider_batch(service, miss_texts + off, chunk,
                                     miss_dims + off, miss_embs + off) < 0)
            continue;
        for (size_t m = off; m < off + chunk; m++) {
            if (!miss_embs[m]) continue;
            size_t i = miss_idx[m];
            dims[i] = miss_dims[m];
            embs[i] = miss_embs[m];
            success_count++;
            if (service->cache) embedding_cache_put(service->cache, texts[i], dims[i], embs[i]);
        }
    }

    gv_free(miss_idx);
    gv_free(miss_texts);
    gv_free(miss_dims);
    gv_free(miss_embs);
    *embedding_dims = dims;
    *embeddings = embs;
    return (int)success_count;
}

int embedding_service_get_stats(GV_EmbeddingService *service, GV_EmbeddingStats *stats) {
    if (service == NULL || stats == NULL) {
        return -1;
    }
    pthread_mutex_lock(&service->mutex);
    *stats = service->stats;
    pthread_mutex_unlock(&service->mutex);
    return 0;
}

void embedding_service_clear_cache(GV_EmbeddingService *service) {
    if (service != NULL && service->cache != NULL) {
        embedding_cache_clear(service->cache);
    }
}

size_t embedding_service_get_last_error(GV_EmbeddingService *service, char *buf, size_t buf_size) {
    if (service == NULL) {
        return 0;
    }
    pthread_mutex_lock(&service->mutex);
    size_t len = service->last_error ? strlen(service->last_error) : 0;
    if (buf && buf_size > 0) {
        size_t n = len < buf_size - 1 ? len : buf_size - 1;
        if (n) memcpy(buf, service->last_error, n);
        buf[n] = '\0';
    }
    pthread_mutex_unlock(&service->mutex);
    return len;
}
