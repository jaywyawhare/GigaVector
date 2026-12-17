/**
 * @file namespace.c
 * @brief Namespace/Collection implementation for multi-tenancy.
 */

#include "admin/namespace.h"
#include "core/memory.h"
#include "storage/database.h"
#include "core/utils.h"
#include "core/atomic_file.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define mkdir(path, mode) _mkdir(path)
/* Minimal dirent shim for MSVC - MinGW ships its own <dirent.h> */
#ifndef _DIRENT_DEFINED
#define _DIRENT_DEFINED
struct dirent { char d_name[MAX_PATH]; };
typedef struct {
    HANDLE          hFind;
    WIN32_FIND_DATAA ffd;
    struct dirent   entry;
    int             first;
} DIR;
static inline DIR *opendir(const char *path) {
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*", path);
    DIR *d = (DIR *)gv_alloc(sizeof(DIR));
    if (!d) return NULL;
    d->hFind = FindFirstFileA(pattern, &d->ffd);
    if (d->hFind == INVALID_HANDLE_VALUE) { gv_free(d); return NULL; }
    d->first = 1;
    return d;
}
static inline struct dirent *readdir(DIR *d) {
    if (!d) return NULL;
    if (d->first) { d->first = 0; }
    else if (!FindNextFileA(d->hFind, &d->ffd)) return NULL;
    strncpy(d->entry.d_name, d->ffd.cFileName, MAX_PATH - 1);
    d->entry.d_name[MAX_PATH - 1] = '\0';
    return &d->entry;
}
static inline int closedir(DIR *d) {
    if (!d) return -1;
    FindClose(d->hFind);
    gv_free(d);
    return 0;
}
#endif /* _DIRENT_DEFINED */
#else
#include <dirent.h>
#endif

#define MAX_NAMESPACE_NAME 64
#define MAX_NAMESPACES 256

/**
 * @brief Namespace internal structure.
 */
struct GV_Namespace {
    char name[MAX_NAMESPACE_NAME];
    GV_Database *db;
    size_t max_vectors;
    size_t max_memory_bytes;
    uint64_t created_at;
    _Atomic uint64_t last_modified;
    char *filepath;
    pthread_mutex_t mutex;
    GV_NamespaceManager *mgr;
    _Atomic size_t refcount;
    _Atomic int deleted;
};

/**
 * @brief Namespace manager internal structure.
 */
struct GV_NamespaceManager {
    GV_Namespace *namespaces[MAX_NAMESPACES];
    size_t namespace_count;
    char *base_path;
    pthread_rwlock_t rwlock;
};

void namespace_config_init(GV_NamespaceConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->index_type = GV_NS_INDEX_HNSW;
}

GV_NamespaceManager *namespace_manager_create(const char *base_path) {
    GV_NamespaceManager *mgr = gv_calloc(1, sizeof(GV_NamespaceManager));
    if (!mgr) return NULL;

    if (pthread_rwlock_init(&mgr->rwlock, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }

    if (base_path) {
        mgr->base_path = gv_dup_cstr(base_path);
        mkdir(base_path, 0755);
    }

    return mgr;
}

/** @brief Close the database and free the struct; leaves files on disk. */
static void namespace_free(GV_Namespace *ns) {
    pthread_mutex_destroy(&ns->mutex);
    if (ns->db) db_close(ns->db);
    gv_free(ns->filepath);
    gv_free(ns);
}

void namespace_manager_destroy(GV_NamespaceManager *mgr) {
    if (!mgr) return;

    for (size_t i = 0; i < mgr->namespace_count; i++) {
        if (mgr->namespaces[i]) namespace_free(mgr->namespaces[i]);
    }

    pthread_rwlock_destroy(&mgr->rwlock);
    gv_free(mgr->base_path);
    gv_free(mgr);
}

/** @brief Find a namespace by name; deleted ones are only returned when @p include_deleted is set. */
static GV_Namespace *find_namespace_any(GV_NamespaceManager *mgr, const char *name, int include_deleted) {
    for (size_t i = 0; i < mgr->namespace_count; i++) {
        GV_Namespace *ns = mgr->namespaces[i];
        if (ns && (include_deleted || !ns->deleted) && strcmp(ns->name, name) == 0) return ns;
    }
    return NULL;
}

/** @brief Find a live (not deleted) namespace by name. */
static GV_Namespace *find_namespace(GV_NamespaceManager *mgr, const char *name) {
    return find_namespace_any(mgr, name, 0);
}

/** @brief 1 if @p name is 1..63 chars of [A-Za-z0-9_-], else 0. */
static int namespace_name_valid(const char *name) {
    size_t n = 0;
    for (const char *c = name; *c; c++, n++) {
        int ok = (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') ||
                 (*c >= '0' && *c <= '9') || *c == '_' || *c == '-';
        if (!ok || n + 1 >= MAX_NAMESPACE_NAME) return 0;
    }
    return n > 0;
}

static char *build_filepath(const char *base_path, const char *name) {
    if (!base_path) return NULL;
    size_t len = strlen(base_path) + strlen(name) + 10;
    char *path = gv_alloc(len);
    if (!path) return NULL;
    snprintf(path, len, "%s/%s.gvdb", base_path, name);
    return path;
}

_Static_assert((int)GV_NS_INDEX_KDTREE == (int)GV_INDEX_TYPE_KDTREE &&
               (int)GV_NS_INDEX_HNSW == (int)GV_INDEX_TYPE_HNSW &&
               (int)GV_NS_INDEX_IVFPQ == (int)GV_INDEX_TYPE_IVFPQ &&
               (int)GV_NS_INDEX_SPARSE == (int)GV_INDEX_TYPE_SPARSE &&
               (int)GV_NS_INDEX_FLAT == (int)GV_INDEX_TYPE_FLAT &&
               (int)GV_NS_INDEX_IVFFLAT == (int)GV_INDEX_TYPE_IVFFLAT &&
               (int)GV_NS_INDEX_PQ == (int)GV_INDEX_TYPE_PQ &&
               (int)GV_NS_INDEX_LSH == (int)GV_INDEX_TYPE_LSH &&
               (int)GV_NS_INDEX_IVFSQ8 == (int)GV_INDEX_TYPE_IVFSQ8 &&
               (int)GV_NS_INDEX_IVFTURBOQUANT == (int)GV_INDEX_TYPE_IVFTURBOQUANT &&
               (int)GV_NS_INDEX_DISKANN == (int)GV_INDEX_TYPE_DISKANN &&
               (int)GV_NS_INDEX_IVFDISK == (int)GV_INDEX_TYPE_IVFDISK &&
               (int)GV_NS_INDEX_RABITQ == (int)GV_INDEX_TYPE_RABITQ,
               "GV_NSIndexType must mirror GV_IndexType");

/** @brief 1 if @p t names one of the GV_IndexType values, else 0. */
static int ns_index_type_valid(int t) {
    return t >= (int)GV_INDEX_TYPE_KDTREE && t <= (int)GV_INDEX_TYPE_RABITQ;
}

/**
 * @brief Build manifest filepath from database filepath.
 */
static char *build_manifest_path(const char *db_filepath) {
    if (!db_filepath) return NULL;
    size_t len = strlen(db_filepath) + 20;  /* Extra space for .manifest.json */
    char *path = gv_alloc(len);
    if (!path) return NULL;

    /* Replace .gvdb with .manifest.json */
    const char *ext = strrchr(db_filepath, '.');
    if (ext) {
        size_t base_len = ext - db_filepath;
        snprintf(path, len, "%.*s.manifest.json", (int)base_len, db_filepath);
    } else {
        snprintf(path, len, "%s.manifest.json", db_filepath);
    }
    return path;
}

/**
 * @brief Write namespace manifest file.
 * Format: {"dimension":N,"index_type":T,"max_vectors":M,"max_memory":B}
 */
static int write_manifest(const char *db_filepath, size_t dimension,
                          GV_NSIndexType index_type, size_t max_vectors,
                          size_t max_memory_bytes) {
    char *manifest_path = build_manifest_path(db_filepath);
    if (!manifest_path) return -1;

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, manifest_path);
    gv_free(manifest_path);
    if (!fp) return -1;

    int ok = fprintf(fp, "{\n  \"dimension\": %zu,\n  \"index_type\": %d,\n"
                         "  \"max_vectors\": %zu,\n  \"max_memory_bytes\": %zu\n}\n",
                     dimension, (int)index_type, max_vectors, max_memory_bytes) > 0;
    return gv_atomic_commit(&af, ok);
}

/** @brief Remove the database, WAL, lock and manifest files of a namespace. */
static void remove_namespace_files(const char *db_filepath) {
    if (!db_filepath) return;
    static const char *const suffixes[] = {"", ".wal", ".lock"};
    char path[4096];
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++) {
        if (snprintf(path, sizeof(path), "%s%s", db_filepath, suffixes[i]) < (int)sizeof(path)) {
            remove(path);
        }
    }
    char *manifest_path = build_manifest_path(db_filepath);
    if (manifest_path) {
        remove(manifest_path);
        gv_free(manifest_path);
    }
}

/**
 * @brief Read namespace manifest file.
 * Returns 0 on success, -1 on failure.
 */
static int read_manifest(const char *db_filepath, size_t *dimension,
                         GV_NSIndexType *index_type, size_t *max_vectors,
                         size_t *max_memory_bytes) {
    char *manifest_path = build_manifest_path(db_filepath);
    if (!manifest_path) return -1;

    FILE *fp = fopen(manifest_path, "r");
    if (!fp) {
        gv_free(manifest_path);
        return -1;
    }

    /* Read entire file */
    (void)fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    (void)fseek(fp, 0, SEEK_SET);
    if (fsize < 0) {
        /* ftell failure: without this guard fsize == -1 makes gv_alloc(0) and
         * fread(...,(size_t)-1,...) / content[-1] run wild. */
        fclose(fp);
        gv_free(manifest_path);
        return -1;
    }

    char *content = gv_alloc((size_t)fsize + 1);
    if (!content) {
        fclose(fp);
        gv_free(manifest_path);
        return -1;
    }

    if (fread(content, 1, (size_t)fsize, fp) != (size_t)fsize) {
        gv_free(content);
        fclose(fp);
        gv_free(manifest_path);
        return -1;
    }
    content[fsize] = '\0';
    fclose(fp);
    gv_free(manifest_path);

    /* Simple JSON parsing */
    *dimension = 128;  /* Default */
    *index_type = GV_NS_INDEX_HNSW;
    *max_vectors = 0;
    *max_memory_bytes = 0;

    char *p;
    if ((p = strstr(content, "\"dimension\"")) != NULL) {
        p = strchr(p, ':');
        if (p) *dimension = (size_t)strtoul(p + 1, NULL, 10);
    }
    if ((p = strstr(content, "\"index_type\"")) != NULL) {
        p = strchr(p, ':');
        if (p) {
            int t = (int)strtol(p + 1, NULL, 10);
            if (!ns_index_type_valid(t)) {
                gv_free(content);
                return -1;
            }
            *index_type = (GV_NSIndexType)t;
        }
    }
    if ((p = strstr(content, "\"max_vectors\"")) != NULL) {
        p = strchr(p, ':');
        if (p) *max_vectors = (size_t)strtoul(p + 1, NULL, 10);
    }
    if ((p = strstr(content, "\"max_memory_bytes\"")) != NULL) {
        p = strchr(p, ':');
        if (p) *max_memory_bytes = (size_t)strtoul(p + 1, NULL, 10);
    }

    gv_free(content);
    return 0;
}

GV_Namespace *namespace_create(GV_NamespaceManager *mgr, const GV_NamespaceConfig *config) {
    if (!mgr || !config || !config->name || config->dimension == 0) {
        return NULL;
    }

    if (!namespace_name_valid(config->name) || !ns_index_type_valid((int)config->index_type)) {
        return NULL;
    }

    pthread_rwlock_wrlock(&mgr->rwlock);

    /* A deleted namespace still referenced keeps its files until the last release. */
    if (find_namespace_any(mgr, config->name, 1)) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    if (mgr->namespace_count >= MAX_NAMESPACES) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    GV_Namespace *ns = gv_calloc(1, sizeof(GV_Namespace));
    if (!ns) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    strncpy(ns->name, config->name, MAX_NAMESPACE_NAME - 1);
    ns->max_vectors = config->max_vectors;
    ns->max_memory_bytes = config->max_memory_bytes;
    ns->created_at = (uint64_t)time(NULL);
    ns->mgr = mgr;
    atomic_init(&ns->refcount, 1);
    atomic_init(&ns->last_modified, ns->created_at);

    if (pthread_mutex_init(&ns->mutex, NULL) != 0) {
        gv_free(ns);
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    ns->filepath = build_filepath(mgr->base_path, config->name);
    if (mgr->base_path && !ns->filepath) {
        namespace_free(ns);
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    ns->db = db_open(ns->filepath, config->dimension, (GV_IndexType)config->index_type);
    if (!ns->db) {
        namespace_free(ns);
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    if (ns->filepath && write_manifest(ns->filepath, config->dimension, config->index_type,
                                       config->max_vectors, config->max_memory_bytes) != 0) {
        namespace_free(ns);
        pthread_rwlock_unlock(&mgr->rwlock);
        return NULL;
    }

    mgr->namespaces[mgr->namespace_count++] = ns;

    pthread_rwlock_unlock(&mgr->rwlock);
    return ns;
}

GV_Namespace *namespace_get(GV_NamespaceManager *mgr, const char *name) {
    if (!mgr || !name) return NULL;

    pthread_rwlock_rdlock(&mgr->rwlock);
    GV_Namespace *ns = find_namespace(mgr, name);
    pthread_rwlock_unlock(&mgr->rwlock);

    return ns;
}

GV_Namespace *namespace_acquire(GV_NamespaceManager *mgr, const char *name) {
    if (!mgr || !name) return NULL;

    pthread_rwlock_rdlock(&mgr->rwlock);
    GV_Namespace *ns = find_namespace(mgr, name);
    if (ns) atomic_fetch_add_explicit(&ns->refcount, 1, memory_order_relaxed);
    pthread_rwlock_unlock(&mgr->rwlock);

    return ns;
}

void namespace_release(GV_Namespace *ns) {
    if (!ns) return;
    if (atomic_fetch_sub_explicit(&ns->refcount, 1, memory_order_acq_rel) != 1) return;

    /* Last reference of a deleted namespace: close before unlinking, then drop the slot. */
    GV_NamespaceManager *mgr = ns->mgr;
    if (ns->db) {
        db_close(ns->db);
        ns->db = NULL;
    }
    remove_namespace_files(ns->filepath);

    pthread_rwlock_wrlock(&mgr->rwlock);
    for (size_t i = 0; i < mgr->namespace_count; i++) {
        if (mgr->namespaces[i] == ns) {
            memmove(&mgr->namespaces[i], &mgr->namespaces[i + 1],
                    (mgr->namespace_count - i - 1) * sizeof(mgr->namespaces[0]));
            mgr->namespaces[--mgr->namespace_count] = NULL;
            break;
        }
    }
    pthread_rwlock_unlock(&mgr->rwlock);

    namespace_free(ns);
}

int namespace_delete(GV_NamespaceManager *mgr, const char *name) {
    if (!mgr || !name) return -1;

    pthread_rwlock_wrlock(&mgr->rwlock);
    GV_Namespace *ns = find_namespace(mgr, name);
    if (!ns) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }
    ns->deleted = 1;
    pthread_rwlock_unlock(&mgr->rwlock);

    namespace_release(ns);
    return 0;
}

int namespace_list(GV_NamespaceManager *mgr, char ***names, size_t *count) {
    if (!mgr || !names || !count) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    *count = 0;
    *names = NULL;
    if (mgr->namespace_count == 0) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return 0;
    }

    char **out = gv_alloc(mgr->namespace_count * sizeof(char *));
    if (!out) {
        pthread_rwlock_unlock(&mgr->rwlock);
        return -1;
    }

    size_t n = 0;
    for (size_t i = 0; i < mgr->namespace_count; i++) {
        if (mgr->namespaces[i]->deleted) continue;
        out[n] = gv_dup_cstr(mgr->namespaces[i]->name);
        if (!out[n]) {
            for (size_t j = 0; j < n; j++) gv_free(out[j]);
            gv_free(out);
            pthread_rwlock_unlock(&mgr->rwlock);
            return -1;
        }
        n++;
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    if (n == 0) {
        gv_free(out);
        return 0;
    }
    *names = out;
    *count = n;
    return 0;
}

int namespace_get_info(const GV_Namespace *ns, GV_NamespaceInfo *info) {
    if (!ns || !info) return -1;

    memset(info, 0, sizeof(*info));

    pthread_mutex_lock((pthread_mutex_t *)&ns->mutex);

    info->name = gv_dup_cstr(ns->name);
    info->dimension = ns->db ? ns->db->dimension : 0;
    info->vector_count = ns->db ? database_live_count(ns->db) : 0;
    info->memory_bytes = ns->db ? db_get_memory_usage(ns->db) : 0;
    info->created_at = ns->created_at;
    info->last_modified = atomic_load_explicit(&ns->last_modified, memory_order_relaxed);
    info->index_type = ns->db ? (GV_NSIndexType)ns->db->index_type : GV_NS_INDEX_HNSW;

    pthread_mutex_unlock((pthread_mutex_t *)&ns->mutex);
    if (!info->name) return -1;
    return 0;
}

void namespace_free_info(GV_NamespaceInfo *info) {
    if (!info) return;
    gv_free(info->name);
    memset(info, 0, sizeof(*info));
}

int namespace_exists(GV_NamespaceManager *mgr, const char *name) {
    if (!mgr || !name) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);
    int exists = find_namespace(mgr, name) != NULL ? 1 : 0;
    pthread_rwlock_unlock(&mgr->rwlock);

    return exists;
}

/** @brief 1 if one more vector fits within the namespace limits; caller holds ns->mutex. */
static int namespace_has_room(const GV_Namespace *ns) {
    if (ns->max_vectors > 0 && database_live_count(ns->db) >= ns->max_vectors) return 0;
    if (ns->max_memory_bytes > 0 && db_get_memory_usage(ns->db) >= ns->max_memory_bytes) return 0;
    return 1;
}

int namespace_add_vector(GV_Namespace *ns, const float *data, size_t dimension) {
    if (!ns || !ns->db || !data) return -1;

    pthread_mutex_lock(&ns->mutex);

    if (!namespace_has_room(ns)) {
        pthread_mutex_unlock(&ns->mutex);
        return -1;
    }

    int result = db_add_vector(ns->db, data, dimension);
    if (result == 0) {
        atomic_store_explicit(&ns->last_modified, (uint64_t)time(NULL), memory_order_relaxed);
    }

    pthread_mutex_unlock(&ns->mutex);
    return result;
}

int namespace_add_vector_with_metadata(GV_Namespace *ns, const float *data, size_t dimension,
                                           const char *const *keys, const char *const *values,
                                           size_t meta_count) {
    if (!ns || !ns->db || !data) return -1;

    pthread_mutex_lock(&ns->mutex);

    if (!namespace_has_room(ns)) {
        pthread_mutex_unlock(&ns->mutex);
        return -1;
    }

    int result = db_add_vector_with_rich_metadata(ns->db, data, dimension, keys, values, meta_count);
    if (result == 0) {
        atomic_store_explicit(&ns->last_modified, (uint64_t)time(NULL), memory_order_relaxed);
    }

    pthread_mutex_unlock(&ns->mutex);
    return result;
}

int namespace_search(const GV_Namespace *ns, const float *query, size_t k,
                        GV_SearchResult *results, GV_DistanceType distance_type) {
    if (!ns || !ns->db || !query || !results) return -1;

    return db_search(ns->db, query, k, results, distance_type);
}

int namespace_search_filtered(const GV_Namespace *ns, const float *query, size_t k,
                                  GV_SearchResult *results, GV_DistanceType distance_type,
                                  const char *filter_key, const char *filter_value) {
    if (!ns || !ns->db || !query || !results) return -1;

    return db_search_filtered(ns->db, query, k, results, distance_type, filter_key, filter_value);
}

int namespace_delete_vector(GV_Namespace *ns, size_t vector_index) {
    if (!ns || !ns->db) return -1;

    pthread_mutex_lock(&ns->mutex);
    int result = db_delete_vector_by_index(ns->db, vector_index);
    if (result == 0) {
        atomic_store_explicit(&ns->last_modified, (uint64_t)time(NULL), memory_order_relaxed);
    }
    pthread_mutex_unlock(&ns->mutex);

    return result;
}

size_t namespace_count(const GV_Namespace *ns) {
    if (!ns || !ns->db) return 0;

    return database_live_count(ns->db);
}

int namespace_save(GV_Namespace *ns) {
    if (!ns || !ns->db || atomic_load(&ns->deleted)) return -1;

    pthread_mutex_lock(&ns->mutex);
    int result = db_save(ns->db, ns->filepath);
    pthread_mutex_unlock(&ns->mutex);

    return result;
}

int namespace_manager_save_all(GV_NamespaceManager *mgr) {
    if (!mgr) return -1;

    pthread_rwlock_rdlock(&mgr->rwlock);

    int errors = 0;
    for (size_t i = 0; i < mgr->namespace_count; i++) {
        if (mgr->namespaces[i]->deleted) continue;
        if (namespace_save(mgr->namespaces[i]) != 0) {
            errors++;
        }
    }

    pthread_rwlock_unlock(&mgr->rwlock);
    return errors > 0 ? -1 : 0;
}

int namespace_manager_load_all(GV_NamespaceManager *mgr) {
    if (!mgr || !mgr->base_path) return -1;

    DIR *dir = opendir(mgr->base_path);
    if (!dir) return -1;

    int loaded = 0;
    struct dirent *entry;

    while ((entry = readdir(dir)) != NULL) {
        /* Check for .gvdb files */
        const char *ext = strrchr(entry->d_name, '.');
        if (!ext || strcmp(ext, ".gvdb") != 0) {
            continue;
        }

        /* Extract namespace name */
        char name[MAX_NAMESPACE_NAME];
        size_t name_len = ext - entry->d_name;
        if (name_len >= MAX_NAMESPACE_NAME) continue;

        strncpy(name, entry->d_name, name_len);
        name[name_len] = '\0';

        /* Build full path */
        char filepath[4096];
        if (snprintf(filepath, sizeof(filepath), "%s/%s", mgr->base_path, entry->d_name) >= (int)sizeof(filepath)) {
            continue;
        }

        /* Read namespace config from manifest file */
        GV_NamespaceConfig config;
        namespace_config_init(&config);
        config.name = name;

        size_t dimension = 128;
        GV_NSIndexType index_type = GV_NS_INDEX_HNSW;
        size_t max_vectors = 0;
        size_t max_memory_bytes = 0;

        /* Try to read from manifest file */
        if (read_manifest(filepath, &dimension, &index_type, &max_vectors, &max_memory_bytes) == 0) {
            config.dimension = dimension;
            config.index_type = index_type;
            config.max_vectors = max_vectors;
            config.max_memory_bytes = max_memory_bytes;
        } else {
            /* Fallback: try to read dimension from database file header */
            FILE *db_fp = fopen(filepath, "rb");
            if (db_fp) {
                /* Skip magic bytes and version, read dimension */
                (void)fseek(db_fp, 8, SEEK_SET);  /* After magic(4) + version(4) */
                uint32_t dim_from_file = 0;
                if (read_u32(db_fp, &dim_from_file) == 0) {
                    if (dim_from_file > 0 && dim_from_file <= 65536) {
                        config.dimension = dim_from_file;
                    }
                }
                fclose(db_fp);
            }
        }

        if (namespace_create(mgr, &config)) {
            loaded++;
        }
    }

    closedir(dir);
    return loaded;
}

GV_Database *namespace_get_db(GV_Namespace *ns) {
    if (!ns) return NULL;
    return ns->db;
}
