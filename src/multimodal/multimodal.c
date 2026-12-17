/**
 * @file multimodal.c
 * @brief Multimodal media storage implementation.
 *
 * Content-addressable blob storage on disk with an in-memory hash table
 * mapping vector indices to media metadata entries.  Thread-safe via
 * pthread_rwlock_t.
 */

#include "multimodal/multimodal.h"
#include "core/memory.h"
#include "security/auth.h"     /* For auth_sha256, auth_to_hex */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <sys/stat.h>
#include <pthread.h>
#include <stdatomic.h>
#include "core/utils.h"
#include "core/compat.h"
#ifndef _WIN32
#include <unistd.h>
#endif

/* Windows: mkdir(path) only; wrap to match POSIX mkdir(path, mode). */
#ifdef _WIN32
#include <direct.h>
#include "core/compat.h"
#define mkdir(path, mode) _mkdir(path)
#endif

#define MEDIA_INDEX_MAGIC "GVMED"
#define MEDIA_INDEX_MAGIC_LEN 5
#define MEDIA_INDEX_VERSION 1

#define HASH_TABLE_INITIAL_CAPACITY 256
#define FILE_BUFFER_SIZE (64 * 1024)

/**
 * @brief Internal entry stored in the hash table.
 */
typedef struct GV_MediaNode {
    GV_MediaEntry entry;            /**< Metadata entry. */
    struct GV_MediaNode *next;      /**< Next node in the chain. */
} GV_MediaNode;

typedef struct GV_BlobRef {
    char hash[65];
    size_t refs;
    struct GV_BlobRef *next;
} GV_BlobRef;

/**
 * @brief Full definition of the opaque GV_MediaStore.
 */
struct GV_MediaStore {
    GV_MediaConfig config;          /**< Copy of caller configuration. */
    char *storage_dir;              /**< Owned copy of storage directory path. */

    /* Hash table: vector_index -> GV_MediaNode */
    GV_MediaNode **buckets;         /**< Array of bucket head pointers. */
    size_t num_buckets;             /**< Number of buckets. */
    size_t count;                   /**< Number of entries. */

    GV_BlobRef **ref_buckets;
    size_t num_ref_buckets;

    pthread_rwlock_t lock;          /**< Read-write lock for thread safety. */
};

static const GV_MediaConfig DEFAULT_CONFIG = {
    .storage_dir = NULL,
    .max_blob_size_mb = 100,
    .deduplicate = 1,
    .compress_blobs = 0
};

void media_config_init(GV_MediaConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

/**
 * @brief Compute bucket index from vector_index.
 */
static size_t bucket_index(size_t vector_index, size_t num_buckets) {
    size_t h = vector_index;
    h ^= h >> 16;
    h *= 0x45d9f3b;
    h ^= h >> 16;
    return h % num_buckets;
}

/**
 * @brief Look up an entry by vector_index (caller must hold at least read lock).
 */
static GV_MediaNode *find_node(const GV_MediaStore *store, size_t vector_index) {
    size_t idx = bucket_index(vector_index, store->num_buckets);
    GV_MediaNode *node = store->buckets[idx];
    while (node) {
        if (node->entry.vector_index == vector_index) {
            return node;
        }
        node = node->next;
    }
    return NULL;
}

/**
 * @brief Free a node and its owned strings.
 */
static void free_node(GV_MediaNode *node) {
    if (!node) return;
    gv_free(node->entry.filename);
    gv_free(node->entry.mime_type);
    gv_free(node);
}

/** @brief Bucket of a hex hash string in a table of @p n buckets. */
static size_t ref_bucket(const char *hash, size_t n) {
    return gv_fnv1a(hash, strlen(hash)) % n;
}

/** @brief Find the refcount slot for @p hash (caller holds the lock). */
static GV_BlobRef *ref_find(const GV_MediaStore *store, const char *hash) {
    GV_BlobRef *r = store->ref_buckets[ref_bucket(hash, store->num_ref_buckets)];
    while (r && strcmp(r->hash, hash) != 0) r = r->next;
    return r;
}

/** @brief Increment the reference count of @p hash (caller holds the write lock). */
static int ref_inc(GV_MediaStore *store, const char *hash) {
    GV_BlobRef *r = ref_find(store, hash);
    if (r) {
        r->refs++;
        return 0;
    }
    r = gv_calloc(1, sizeof(*r));
    if (!r) return -1;
    memcpy(r->hash, hash, 65);
    r->refs = 1;
    size_t b = ref_bucket(hash, store->num_ref_buckets);
    r->next = store->ref_buckets[b];
    store->ref_buckets[b] = r;
    return 0;
}

/** @brief Decrement the reference count of @p hash; returns the remaining count. */
static size_t ref_dec(GV_MediaStore *store, const char *hash) {
    size_t b = ref_bucket(hash, store->num_ref_buckets);
    GV_BlobRef *prev = NULL, *r = store->ref_buckets[b];
    while (r && strcmp(r->hash, hash) != 0) {
        prev = r;
        r = r->next;
    }
    if (!r) return 0;
    if (--r->refs > 0) return r->refs;
    if (prev) prev->next = r->next;
    else store->ref_buckets[b] = r->next;
    gv_free(r);
    return 0;
}

/**
 * @brief Build the on-disk blob path: storage_dir/{hash}.blob
 */
static int build_blob_path(const GV_MediaStore *store, const char *hash,
                            char *path, size_t path_size) {
    int n = snprintf(path, path_size, "%s/%s.blob", store->storage_dir, hash);
    if (n < 0 || (size_t)n >= path_size) return -1;
    return 0;
}

/**
 * @brief Compute SHA-256 of data and produce a 64-char hex string.
 */
static int compute_sha256_hex(const void *data, size_t len, char *hex_out) {
    unsigned char raw[32];
    if (auth_sha256(data, len, raw) != 0) return -1;
    auth_to_hex(raw, 32, hex_out);
    return 0;
}

/**
 * @brief Ensure directory exists, creating it if necessary.
 */
static int ensure_directory(const char *dir) {
    struct stat st;
    if (stat(dir, &st) == 0) {
        return S_ISDIR(st.st_mode) ? 0 : -1;
    }
    return mkdir(dir, 0755);
}

/**
 * @brief Extract the basename from a file path.
 */
static const char *path_basename(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

/**
 * @brief Insert a node into the hash table (caller must hold write lock).
 */
static int insert_node(GV_MediaStore *store, GV_MediaNode *node) {
    size_t idx = bucket_index(node->entry.vector_index, store->num_buckets);
    node->next = store->buckets[idx];
    store->buckets[idx] = node;
    store->count++;
    return 0;
}

static atomic_uint g_media_tmp_seq;

/**
 * @brief Write and fsync @p data to a unique temp file next to @p final_path, named in @p tmp_out.
 */
static int write_temp_file(const char *final_path, const void *data, size_t size,
                           char *tmp_out, size_t tmp_size) {
    unsigned seq = atomic_fetch_add(&g_media_tmp_seq, 1u);
    int n = snprintf(tmp_out, tmp_size, "%s.%d.%u.tmp", final_path,
                     (int)getpid(), seq);
    if (n < 0 || (size_t)n >= tmp_size) return -1;
    FILE *fp = fopen(tmp_out, "wb");
    if (!fp) return -1;
    int bad = size && fwrite(data, 1, size, fp) != size;
    if (!bad) bad = fflush(fp) != 0;
#ifndef _WIN32
    if (!bad) bad = fsync(fileno(fp)) != 0;
#else
    if (!bad) bad = _commit(_fileno(fp)) != 0;
#endif
    if (fclose(fp) != 0) bad = 1;
    if (bad) {
        remove(tmp_out);
        return -1;
    }
    return 0;
}

/** @brief Atomically publish a fsynced temp file at @p final_path. */
static int publish_temp_file(const char *tmp_path, const char *final_path) {
    if (gv_rename_replace(tmp_path, final_path) != 0) {
        remove(tmp_path);
        return -1;
    }
    return gv_fsync_parent_dir(final_path);
}

/**
 * @brief Read an entire file into a gv_alloc'd buffer.
 *
 * @param path     File path.
 * @param out_size Set to file size on success.
 * @return Allocated buffer (caller frees), or NULL on error.
 */
static void *read_entire_file(const char *path, size_t *out_size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    (void)fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    (void)fseek(fp, 0, SEEK_SET);

    void *buf = gv_alloc((size_t)sz);
    if (!buf) {
        fclose(fp);
        return NULL;
    }

    size_t nread = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);

    if (nread != (size_t)sz) {
        gv_free(buf);
        return NULL;
    }

    *out_size = (size_t)sz;
    return buf;
}

GV_MediaStore *media_create(const GV_MediaConfig *config) {
    if (!config || !config->storage_dir) return NULL;

    if (ensure_directory(config->storage_dir) != 0) return NULL;

    GV_MediaStore *store = gv_calloc(1, sizeof(GV_MediaStore));
    if (!store) return NULL;

    store->config = *config;
    store->storage_dir = gv_dup_cstr(config->storage_dir);
    if (!store->storage_dir) {
        gv_free(store);
        return NULL;
    }

    store->num_buckets = HASH_TABLE_INITIAL_CAPACITY;
    store->buckets = gv_calloc(store->num_buckets, sizeof(GV_MediaNode *));
    if (!store->buckets) {
        gv_free(store->storage_dir);
        gv_free(store);
        return NULL;
    }

    store->count = 0;

    store->num_ref_buckets = HASH_TABLE_INITIAL_CAPACITY;
    store->ref_buckets = gv_calloc(store->num_ref_buckets, sizeof(GV_BlobRef *));
    if (!store->ref_buckets) {
        gv_free(store->buckets);
        gv_free(store->storage_dir);
        gv_free(store);
        return NULL;
    }

    if (pthread_rwlock_init(&store->lock, NULL) != 0) {
        gv_free(store->ref_buckets);
        gv_free(store->buckets);
        gv_free(store->storage_dir);
        gv_free(store);
        return NULL;
    }

    return store;
}

void media_destroy(GV_MediaStore *store) {
    if (!store) return;

    pthread_rwlock_wrlock(&store->lock);

    for (size_t i = 0; i < store->num_buckets; i++) {
        GV_MediaNode *node = store->buckets[i];
        while (node) {
            GV_MediaNode *next = node->next;
            free_node(node);
            node = next;
        }
    }

    for (size_t i = 0; i < store->num_ref_buckets; i++) {
        GV_BlobRef *r = store->ref_buckets[i];
        while (r) {
            GV_BlobRef *next = r->next;
            gv_free(r);
            r = next;
        }
    }

    gv_free(store->ref_buckets);
    gv_free(store->buckets);
    gv_free(store->storage_dir);

    pthread_rwlock_unlock(&store->lock);
    pthread_rwlock_destroy(&store->lock);

    gv_free(store);
}

int media_store_blob(GV_MediaStore *store, size_t vector_index,
                         GV_MediaType type, const void *data, size_t data_size,
                         const char *filename, const char *mime_type) {
    if (!store || !data || data_size == 0) return -1;

    size_t max_bytes = store->config.max_blob_size_mb * 1024UL * 1024UL;
    if (data_size > max_bytes) return -1;

    char hash_hex[65];
    if (compute_sha256_hex(data, data_size, hash_hex) != 0) return -1;

    char blob_path[1024];
    if (build_blob_path(store, hash_hex, blob_path, sizeof(blob_path)) != 0)
        return -1;

    GV_MediaNode *node = gv_calloc(1, sizeof(GV_MediaNode));
    if (!node) return -1;
    node->entry.vector_index = vector_index;
    node->entry.type = type;
    node->entry.filename = filename ? gv_dup_cstr(filename) : NULL;
    node->entry.file_size = data_size;
    memcpy(node->entry.hash, hash_hex, 65);
    node->entry.created_at = (uint64_t)time(NULL);
    node->entry.mime_type = mime_type ? gv_dup_cstr(mime_type) : NULL;
    if ((filename && !node->entry.filename) || (mime_type && !node->entry.mime_type)) {
        free_node(node);
        return -1;
    }

    char tmp_path[1100];
    int have_tmp = 0;
    struct stat st;
    if (!store->config.deduplicate || stat(blob_path, &st) != 0) {
        if (write_temp_file(blob_path, data, data_size, tmp_path, sizeof(tmp_path)) != 0) {
            free_node(node);
            return -1;
        }
        have_tmp = 1;
    }

    for (;;) {
        pthread_rwlock_wrlock(&store->lock);
        if (find_node(store, vector_index)) {
            pthread_rwlock_unlock(&store->lock);
            if (have_tmp) remove(tmp_path);
            free_node(node);
            return -1;
        }
        int blob_live = ref_find(store, hash_hex) != NULL ||
                        stat(blob_path, &st) == 0;
        if (have_tmp && (!blob_live || !store->config.deduplicate)) {
            if (publish_temp_file(tmp_path, blob_path) != 0) {
                pthread_rwlock_unlock(&store->lock);
                free_node(node);
                return -1;
            }
            have_tmp = 0;
        } else if (!blob_live) {
            pthread_rwlock_unlock(&store->lock);
            if (write_temp_file(blob_path, data, data_size, tmp_path, sizeof(tmp_path)) != 0) {
                free_node(node);
                return -1;
            }
            have_tmp = 1;
            continue;
        }
        if (ref_inc(store, hash_hex) != 0) {
            if (!ref_find(store, hash_hex)) remove(blob_path);
            pthread_rwlock_unlock(&store->lock);
            if (have_tmp) remove(tmp_path);
            free_node(node);
            return -1;
        }
        insert_node(store, node);
        pthread_rwlock_unlock(&store->lock);
        if (have_tmp) remove(tmp_path);
        return 0;
    }
}

int media_store_file(GV_MediaStore *store, size_t vector_index,
                         GV_MediaType type, const char *file_path) {
    if (!store || !file_path) return -1;

    size_t file_size = 0;
    void *data = read_entire_file(file_path, &file_size);
    if (!data) return -1;

    const char *basename = path_basename(file_path);

    int rc = media_store_blob(store, vector_index, type,
                                  data, file_size, basename, NULL);
    gv_free(data);
    return rc;
}

int media_retrieve(const GV_MediaStore *store, size_t vector_index,
                       void *buffer, size_t buffer_size, size_t *actual_size) {
    if (!store || !actual_size) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);

    GV_MediaNode *node = find_node(store, vector_index);
    if (!node) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
        return -1;
    }

    char blob_path[1024];
    if (build_blob_path(store, node->entry.hash, blob_path, sizeof(blob_path)) != 0) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
        return -1;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);

    size_t file_size = 0;
    void *data = read_entire_file(blob_path, &file_size);
    if (!data) return -1;

    *actual_size = file_size;

    if (buffer && buffer_size >= file_size) {
        memcpy(buffer, data, file_size);
    }

    gv_free(data);
    return 0;
}

int media_get_path(const GV_MediaStore *store, size_t vector_index,
                       char *path, size_t path_size) {
    if (!store || !path || path_size == 0) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);

    GV_MediaNode *node = find_node(store, vector_index);
    if (!node) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
        return -1;
    }

    int rc = build_blob_path(store, node->entry.hash, path, path_size);

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
    return rc;
}

int media_get_info(const GV_MediaStore *store, size_t vector_index,
                       GV_MediaEntry *entry) {
    if (!store || !entry) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);

    GV_MediaNode *node = find_node(store, vector_index);
    if (!node) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
        return -1;
    }

    /* Allocate fresh strings for the caller to own. */
    entry->vector_index = node->entry.vector_index;
    entry->type = node->entry.type;
    entry->filename = node->entry.filename ? gv_dup_cstr(node->entry.filename) : NULL;
    entry->file_size = node->entry.file_size;
    memcpy(entry->hash, node->entry.hash, 65);
    entry->created_at = node->entry.created_at;
    entry->mime_type = node->entry.mime_type ? gv_dup_cstr(node->entry.mime_type) : NULL;

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
    return 0;
}

int media_delete(GV_MediaStore *store, size_t vector_index) {
    if (!store) return -1;

    pthread_rwlock_wrlock(&store->lock);

    size_t idx = bucket_index(vector_index, store->num_buckets);
    GV_MediaNode *prev = NULL;
    GV_MediaNode *node = store->buckets[idx];

    while (node) {
        if (node->entry.vector_index == vector_index) {
            if (prev) {
                prev->next = node->next;
            } else {
                store->buckets[idx] = node->next;
            }
            store->count--;

            char hash_copy[65];
            memcpy(hash_copy, node->entry.hash, 65);

            free_node(node);

            if (ref_dec(store, hash_copy) == 0) {
                char blob_path[1024];
                if (build_blob_path(store, hash_copy, blob_path, sizeof(blob_path)) == 0) {
                    remove(blob_path);
                }
            }

            pthread_rwlock_unlock(&store->lock);
            return 0;
        }
        prev = node;
        node = node->next;
    }

    pthread_rwlock_unlock(&store->lock);
    return -1;
}

int media_exists(const GV_MediaStore *store, size_t vector_index) {
    if (!store) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);

    GV_MediaNode *node = find_node(store, vector_index);
    int result = node ? 1 : 0;

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
    return result;
}

size_t media_count(const GV_MediaStore *store) {
    if (!store) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);
    size_t count = store->count;
    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);

    return count;
}

size_t media_total_size(const GV_MediaStore *store) {
    if (!store) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);

    size_t total = 0;
    for (size_t i = 0; i < store->num_buckets; i++) {
        GV_MediaNode *node = store->buckets[i];
        while (node) {
            total += node->entry.file_size;
            node = node->next;
        }
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
    return total;
}

int media_save_index(const GV_MediaStore *store, const char *path) {
    if (!store || !path) return -1;

    char tmp_path[4200];
    unsigned seq = atomic_fetch_add(&g_media_tmp_seq, 1u);
    int pn = snprintf(tmp_path, sizeof(tmp_path), "%s.%d.%u.tmp", path,
                      (int)getpid(), seq);
    if (pn < 0 || (size_t)pn >= sizeof(tmp_path)) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&store->lock);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);
        return -1;
    }

    (void)fwrite(MEDIA_INDEX_MAGIC, 1, MEDIA_INDEX_MAGIC_LEN, fp);
    uint32_t version = MEDIA_INDEX_VERSION;
    write_u32(fp, version);

    uint64_t count = (uint64_t)store->count;
    write_u64(fp, count);

    for (size_t i = 0; i < store->num_buckets; i++) {
        GV_MediaNode *node = store->buckets[i];
        while (node) {
            const GV_MediaEntry *e = &node->entry;

            uint64_t vi = (uint64_t)e->vector_index;
            write_u64(fp, vi);

            uint32_t t = (uint32_t)e->type;
            write_u32(fp, t);

            /* hash (64 bytes, no null) */
            (void)fwrite(e->hash, 1, 64, fp);

            uint32_t fn_len = e->filename ? (uint32_t)strlen(e->filename) : 0;
            write_u32(fp, fn_len);
            if (fn_len > 0) {
                (void)fwrite(e->filename, 1, fn_len, fp);
            }

            uint64_t fs = (uint64_t)e->file_size;
            write_u64(fp, fs);

            uint32_t mt_len = e->mime_type ? (uint32_t)strlen(e->mime_type) : 0;
            write_u32(fp, mt_len);
            if (mt_len > 0) {
                (void)fwrite(e->mime_type, 1, mt_len, fp);
            }

            write_u64(fp, (uint64_t)e->created_at);

            node = node->next;
        }
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&store->lock);

    int bad = ferror(fp) || fflush(fp) != 0;
#ifndef _WIN32
    if (!bad) bad = fsync(fileno(fp)) != 0;
#else
    if (!bad) bad = _commit(_fileno(fp)) != 0;
#endif
    if (fclose(fp) != 0) bad = 1;
    if (bad) {
        remove(tmp_path);
        return -1;
    }
    return publish_temp_file(tmp_path, path);
}

GV_MediaStore *media_load_index(const char *index_path,
                                    const char *storage_dir) {
    if (!index_path || !storage_dir) return NULL;

    FILE *fp = fopen(index_path, "rb");
    if (!fp) return NULL;

    char magic[MEDIA_INDEX_MAGIC_LEN];
    if (fread(magic, 1, MEDIA_INDEX_MAGIC_LEN, fp) != MEDIA_INDEX_MAGIC_LEN ||
        memcmp(magic, MEDIA_INDEX_MAGIC, MEDIA_INDEX_MAGIC_LEN) != 0) {
        fclose(fp);
        return NULL;
    }

    uint32_t version;
    if (read_u32(fp, &version) != 0 ||
        version != MEDIA_INDEX_VERSION) {
        fclose(fp);
        return NULL;
    }

    uint64_t count;
    if (read_u64(fp, &count) != 0) {
        fclose(fp);
        return NULL;
    }

    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = storage_dir;

    GV_MediaStore *store = media_create(&config);
    if (!store) {
        fclose(fp);
        return NULL;
    }

    for (uint64_t i = 0; i < count; i++) {
        GV_MediaNode *node = gv_calloc(1, sizeof(GV_MediaNode));
        if (!node) {
            fclose(fp);
            media_destroy(store);
            return NULL;
        }

        uint64_t vi;
        if (read_u64(fp, &vi) != 0) goto load_error;
        node->entry.vector_index = (size_t)vi;

        uint32_t t;
        if (read_u32(fp, &t) != 0) goto load_error;
        node->entry.type = (GV_MediaType)t;

        if (fread(node->entry.hash, 1, 64, fp) != 64) goto load_error;
        node->entry.hash[64] = '\0';
        if (strspn(node->entry.hash, "0123456789abcdef") != 64) goto load_error;

        uint32_t fn_len;
        if (read_u32(fp, &fn_len) != 0 || !gv_file_has_bytes(fp, fn_len)) goto load_error;
        if (fn_len > 0) {
            node->entry.filename = gv_alloc(fn_len + 1);
            if (!node->entry.filename) goto load_error;
            if (fread(node->entry.filename, 1, fn_len, fp) != fn_len) goto load_error;
            node->entry.filename[fn_len] = '\0';
        }

        uint64_t fs;
        if (read_u64(fp, &fs) != 0) goto load_error;
        node->entry.file_size = (size_t)fs;

        uint32_t mt_len;
        if (read_u32(fp, &mt_len) != 0) goto load_error;
        if (mt_len > 0) {
            node->entry.mime_type = gv_alloc(mt_len + 1);
            if (!node->entry.mime_type) goto load_error;
            if (fread(node->entry.mime_type, 1, mt_len, fp) != mt_len) goto load_error;
            node->entry.mime_type[mt_len] = '\0';
        }

        if (read_u64(fp, &node->entry.created_at) != 0) {
            goto load_error;
        }

        if (find_node(store, node->entry.vector_index) ||
            ref_inc(store, node->entry.hash) != 0)
            goto load_error;
        insert_node(store, node);
        continue;

    load_error:
        free_node(node);
        fclose(fp);
        media_destroy(store);
        return NULL;
    }

    fclose(fp);
    return store;
}

static int cmp_size(const void *a, const void *b) {
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

/** @brief New key for @p vi under a remap table. */
static size_t remap_key(size_t vi, const size_t *old_to_new, size_t mapping_len) {
    return vi < mapping_len ? old_to_new[vi] : vi;
}

int media_remap_indices(GV_MediaStore *store, const size_t *old_to_new,
                        size_t mapping_len) {
    if (!store || (!old_to_new && mapping_len > 0)) return -1;

    pthread_rwlock_wrlock(&store->lock);

    GV_MediaNode **fresh = gv_calloc(store->num_buckets, sizeof(GV_MediaNode *));
    size_t *keys = store->count ? gv_alloc(store->count * sizeof(size_t)) : NULL;
    if (!fresh || (store->count && !keys)) {
        gv_free(fresh);
        gv_free(keys);
        pthread_rwlock_unlock(&store->lock);
        return -1;
    }

    size_t nk = 0;
    for (size_t i = 0; i < store->num_buckets; i++)
        for (GV_MediaNode *n = store->buckets[i]; n; n = n->next) {
            size_t nv = remap_key(n->entry.vector_index, old_to_new, mapping_len);
            if (nv != GV_MEDIA_INDEX_DROPPED) keys[nk++] = nv;
        }
    if (nk > 1) qsort(keys, nk, sizeof(size_t), cmp_size);
    for (size_t i = 1; i < nk; i++) {
        if (keys[i] == keys[i - 1]) {
            gv_free(keys);
            gv_free(fresh);
            pthread_rwlock_unlock(&store->lock);
            return -1;
        }
    }
    gv_free(keys);

    for (size_t i = 0; i < store->num_buckets; i++) {
        GV_MediaNode *n = store->buckets[i];
        while (n) {
            GV_MediaNode *next = n->next;
            size_t nv = remap_key(n->entry.vector_index, old_to_new, mapping_len);
            if (nv == GV_MEDIA_INDEX_DROPPED) {
                if (ref_dec(store, n->entry.hash) == 0) {
                    char blob_path[1024];
                    if (build_blob_path(store, n->entry.hash, blob_path,
                                        sizeof(blob_path)) == 0)
                        remove(blob_path);
                }
                free_node(n);
            } else {
                n->entry.vector_index = nv;
                size_t b = bucket_index(nv, store->num_buckets);
                n->next = fresh[b];
                fresh[b] = n;
            }
            n = next;
        }
    }
    gv_free(store->buckets);
    store->buckets = fresh;
    store->count = nk;
    pthread_rwlock_unlock(&store->lock);
    return 0;
}
