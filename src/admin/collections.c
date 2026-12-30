/**
 * @file collections.c
 * @brief Registry of isolated databases opened on demand, closed when idle, dropped crash-safely.
 */
#include "admin/collections.h"

#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#endif

#include "admin/namespace.h"
#include "admin/namespace_internal.h"
#include "core/atomic_file.h"
#include "core/compat.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "features/json.h"
#include "storage/db_internal.h"

#define COLL_DEFAULT_OPEN 64u
#define COLL_MANIFEST_MAX 65536
#define COLL_PATH_MAX 1024u
#define COLL_TREE_DEPTH 8

static const char COLL_MANIFEST[] = ".manifest.json";
static const char COLL_DROPPED[] = ".dropped";

typedef enum { COLL_BUSY, COLL_READY } CollState;

/** One entry of the table; COLL_BUSY while a thread opens, closes or removes it outside the lock. */
struct GV_Collection {
    GV_Collections *owner;
    char name[GV_COLLECTION_NAME_MAX + 1];  /**< Never changes; the table is searched by it. */
    GV_CollectionSpec spec;                 /**< Written by the thread that opens the entry. */
    GV_Database *db;
    CollState state;
    int dropped;
    size_t refs;
    uint64_t used;
};

typedef struct {
    char name[GV_COLLECTION_NAME_MAX + 1];
    GV_CollectionSpec spec;
    int used;
} CollSpecSlot;

struct GV_Collections {
    char *dir;
    GV_CollectionsConfig cfg;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    GV_Collection **open;
    size_t count;
    size_t cap;
    uint64_t clock;
    CollSpecSlot *specs;
    size_t spec_cap;
    size_t spec_count;
    size_t spec_tombs;
    uint64_t spec_gen;
};

int collection_name_valid(const char *name) {
    static const char *const devices[] = {"con", "prn", "aux", "nul"};
    if (!name || !namespace_name_valid(name)) return 0;
    for (size_t i = 0; i < 4; i++) if (strcasecmp(name, devices[i]) == 0) return 0;
    int port = strncasecmp(name, "com", 3) == 0 || strncasecmp(name, "lpt", 3) == 0;
    return !(port && strlen(name) == 4 && name[3] >= '0' && name[3] <= '9');
}

/** @brief "<dir>/<name><suffix>" into @p out; 0, or -1 when too long. */
static int coll_path(const GV_Collections *c, const char *name, const char *suffix, char out[COLL_PATH_MAX]) {
    return snprintf(out, COLL_PATH_MAX, "%s/%s%s", c->dir, name, suffix) < (int)COLL_PATH_MAX ? 0 : -1;
}

static int coll_exists(const char *path) {
    struct stat st;
#ifdef _WIN32
    return stat(path, &st) == 0;
#else
    return lstat(path, &st) == 0;
#endif
}

/** @brief 1 for a real directory, not a link to one. */
static int coll_is_dir(const char *path) {
    struct stat st;
#ifdef _WIN32
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#else
    return lstat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

/** @brief Remove @p path and what is below it, without following links; 0 or -1. */
static int coll_remove_tree(const char *path, int depth) {
    if (!coll_exists(path)) return 0;
    if (!coll_is_dir(path)) return remove(path) == 0 ? 0 : -1;
    DIR *d = depth > 0 ? opendir(path) : NULL;
    if (!d) return -1;
    int rc = 0;
    for (struct dirent *e; (e = readdir(d)) != NULL;) {
        char sub[COLL_PATH_MAX];
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        if (snprintf(sub, sizeof(sub), "%s/%s", path, e->d_name) >= (int)sizeof(sub) ||
            coll_remove_tree(sub, depth - 1) != 0) {
            rc = -1;
        }
    }
    closedir(d);
#ifdef _WIN32
    return rc == 0 && _rmdir(path) == 0 ? 0 : -1;
#else
    return rc == 0 && remove(path) == 0 ? 0 : -1;
#endif
}

/** @brief Remove every data file of the dropped collection @p name, then its marker; 0 or -1. */
static int coll_purge(const GV_Collections *c, const char *name) {
    char path[COLL_PATH_MAX], prefix[COLL_PATH_MAX];
    int rc = 0;
    if (coll_path(c, name, ".gvdb", path) != 0) return -1;
    if (db_remove_sidecars(path) != 0) rc = -1;
    snprintf(prefix, sizeof(prefix), "%s.gvdb", name);
    DIR *d = opendir(c->dir);
    if (!d) return -1;
    for (struct dirent *e; (e = readdir(d)) != NULL;) {
        if (strncmp(e->d_name, prefix, strlen(prefix)) != 0) continue;
        if (coll_path(c, e->d_name, "", path) != 0 || coll_remove_tree(path, COLL_TREE_DEPTH) != 0) rc = -1;
    }
    closedir(d);
    if (rc != 0) {
        GV_LOG_ERROR("collection %s: some files of the dropped collection could not be removed", name);
        return -1;
    }
    if (coll_path(c, name, COLL_DROPPED, path) != 0) return -1;
    return coll_remove_tree(path, 1);
}

/** @brief Write the manifest of @p s; 0 or -1. */
static int coll_write_manifest(const GV_Collections *c, const GV_CollectionSpec *s) {
    char path[COLL_PATH_MAX];
    if (coll_path(c, s->name, COLL_MANIFEST, path) != 0) return -1;
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "name", gv_json_string(s->name));
    gv_json_object_set(obj, "dimension", gv_json_number((double)s->dimension));
    gv_json_object_set(obj, "index_type", gv_json_number((double)s->index_type));
    gv_json_object_set(obj, "max_vectors", gv_json_number((double)s->max_vectors));
    gv_json_object_set(obj, "max_memory_bytes", gv_json_number((double)s->max_memory_bytes));
    gv_json_object_set(obj, "created_at", gv_json_number((double)s->created_at));
    gv_json_object_set(obj, "text_field", gv_json_string(s->text_field));
    char *text = gv_json_stringify(obj, true);
    gv_json_free(obj);
    int rc = text ? gv_atomic_write_file(path, text, strlen(text)) : -1;
    gv_free(text);
    return rc;
}

/** @brief Read a whole-number manifest entry in [0, @p max]; @p fallback when absent, -1 cast when invalid. */
static int coll_manifest_num(const GV_JsonValue *obj, const char *key, double max, double *out) {
    const GV_JsonValue *v = gv_json_object_get(obj, key);
    if (!v) return 0;
    double num;
    if (gv_json_get_number(v, &num) != GV_JSON_OK || !(num >= 0) || num > max) return -1;
    *out = num;
    return 0;
}

/** @brief The parsed manifest at @p path, or NULL with *@p absent telling whether the file is missing. */
static GV_JsonValue *coll_load_json(const char *path, int *absent) {
    errno = 0;
    FILE *f = fopen(path, "rb");
#ifdef _WIN32
    for (int i = 0; !f && gv_win32_file_busy(errno, i); i++) f = fopen(path, "rb");
#endif
    *absent = !f && errno == ENOENT;
    char *buf = f ? (char *)gv_alloc(COLL_MANIFEST_MAX + 1) : NULL;
    GV_JsonValue *obj = NULL;
    if (buf) {
        size_t n = fread(buf, 1, COLL_MANIFEST_MAX, f);
        buf[n] = '\0';
        obj = gv_json_parse(buf, NULL);
    }
    gv_free(buf);
    if (f) fclose(f);
    return obj;
}

/** @brief Fill @p s from the manifest of @p name; a name that differs only in case is not found. */
static GV_CollectionStatus coll_read_manifest(const GV_Collections *c, const char *name, GV_CollectionSpec *s) {
    char path[COLL_PATH_MAX];
    memset(s, 0, sizeof(*s));
    if (coll_path(c, name, COLL_MANIFEST, path) != 0) return GV_COLLECTION_NOT_FOUND;
    int absent;
    GV_JsonValue *obj = coll_load_json(path, &absent);
    if (!obj) return absent ? GV_COLLECTION_NOT_FOUND : GV_COLLECTION_ERROR;
    const char *stored = gv_json_get_string(gv_json_object_get(obj, "name"));
    const char *field = gv_json_get_string(gv_json_object_get(obj, "text_field"));
    double dim = 0, type = (double)GV_INDEX_TYPE_HNSW, vectors = 0, bytes = 0, created = 0;
    GV_CollectionStatus rc = GV_COLLECTION_OK;
    if (stored && strcmp(stored, name) != 0) {
        rc = GV_COLLECTION_NOT_FOUND;
    } else if (coll_manifest_num(obj, "dimension", GV_COLLECTION_DIMENSION_MAX, &dim) != 0 || dim < 1 ||
               coll_manifest_num(obj, "index_type", (double)GV_INDEX_TYPE_RABITQ, &type) != 0 ||
               coll_manifest_num(obj, "max_vectors", 9007199254740991.0, &vectors) != 0 ||
               coll_manifest_num(obj, "max_memory_bytes", 9007199254740991.0, &bytes) != 0 ||
               coll_manifest_num(obj, "created_at", 9007199254740991.0, &created) != 0 ||
               (field && strlen(field) >= sizeof(s->text_field))) {
        rc = GV_COLLECTION_ERROR;
    } else {
        snprintf(s->name, sizeof(s->name), "%s", name);
        snprintf(s->text_field, sizeof(s->text_field), "%s", field ? field : "");
        s->dimension = (size_t)dim;
        s->index_type = (GV_IndexType)(int)type;
        s->max_vectors = (size_t)vectors;
        s->max_memory_bytes = (size_t)bytes;
        s->created_at = (uint64_t)created;
    }
    gv_json_free(obj);
    return rc;
}

/** @brief Slot of @p name in a power-of-two spec cache of @p cap slots. */
static size_t coll_spec_home(const char *name, size_t cap) {
    return (size_t)hash_str(name) & (cap - 1);
}

/** @brief Live slot of @p name, or SIZE_MAX; *@p at is the insert slot when missing. Caller holds the mutex. */
static size_t coll_cache_find(const GV_Collections *c, const char *name, size_t *at) {
    if (at) *at = SIZE_MAX;
    if (!c->spec_cap) return SIZE_MAX;
    size_t mask = c->spec_cap - 1;
    size_t i = coll_spec_home(name, c->spec_cap);
    size_t first_free = SIZE_MAX;
    for (size_t n = 0; n < c->spec_cap; n++, i = (i + 1) & mask) {
        if (c->specs[i].used == 0) {
            if (at) *at = first_free != SIZE_MAX ? first_free : i;
            return SIZE_MAX;
        }
        if (c->specs[i].used == 2) {
            if (first_free == SIZE_MAX) first_free = i;
        } else if (strcmp(c->specs[i].name, name) == 0) {
            if (at) *at = i;
            return i;
        }
    }
    if (at) *at = first_free;
    return SIZE_MAX;
}

/** @brief Cached spec of @p name, or NULL; caller holds the mutex. */
static const GV_CollectionSpec *coll_cache_get(const GV_Collections *c, const char *name) {
    size_t found = coll_cache_find(c, name, NULL);
    return found == SIZE_MAX ? NULL : &c->specs[found].spec;
}

/** @brief Grow the spec cache; 0, or -1 on allocation failure. Caller holds the mutex. */
static int coll_cache_grow(GV_Collections *c) {
    size_t ncap = c->spec_cap ? c->spec_cap * 2 : 32;
    CollSpecSlot *ns = (CollSpecSlot *)gv_calloc(ncap, sizeof(CollSpecSlot));
    if (!ns) return -1;
    for (size_t i = 0; i < c->spec_cap; i++) {
        if (c->specs[i].used != 1) continue;
        size_t j = coll_spec_home(c->specs[i].name, ncap);
        while (ns[j].used) j = (j + 1) & (ncap - 1);
        ns[j] = c->specs[i];
    }
    gv_free(c->specs);
    c->specs = ns;
    c->spec_cap = ncap;
    c->spec_tombs = 0;
    return 0;
}

/** @brief Store @p spec under @p name; caller holds the mutex. */
static void coll_cache_put(GV_Collections *c, const char *name, const GV_CollectionSpec *spec) {
    if ((c->spec_count + c->spec_tombs + 1) * 4 > c->spec_cap * 3 && coll_cache_grow(c) != 0) return;
    size_t at = SIZE_MAX;
    size_t found = coll_cache_find(c, name, &at);
    if (found != SIZE_MAX) {
        c->specs[found].spec = *spec;
        return;
    }
    if (at == SIZE_MAX) return;
    if (c->specs[at].used == 2 && c->spec_tombs) c->spec_tombs--;
    snprintf(c->specs[at].name, sizeof(c->specs[at].name), "%s", name);
    c->specs[at].spec = *spec;
    c->specs[at].used = 1;
    c->spec_count++;
}

/** @brief Drop the cached spec of @p name; caller holds the mutex. */
static void coll_cache_drop(GV_Collections *c, const char *name) {
    size_t found = coll_cache_find(c, name, NULL);
    if (found == SIZE_MAX) return;
    c->specs[found].used = 2;
    c->spec_count--;
    c->spec_tombs++;
}

/** @brief The table entry of @p name that is not being dropped, or NULL. */
static GV_Collection *coll_find(const GV_Collections *c, const char *name) {
    for (size_t i = 0; i < c->count; i++) {
        if (strcmp(c->open[i]->name, name) == 0) return c->open[i];
    }
    return NULL;
}

/** @brief Add a busy entry for @p name with one reference; NULL on allocation failure. */
static GV_Collection *coll_reserve(GV_Collections *c, const char *name) {
    if (c->count == c->cap) {
        size_t cap = c->cap ? c->cap * 2 : 16;
        GV_Collection **grown = (GV_Collection **)gv_realloc(c->open, cap * sizeof(*grown));
        if (!grown) return NULL;
        c->open = grown;
        c->cap = cap;
    }
    GV_Collection *col = (GV_Collection *)gv_calloc(1, sizeof(*col));
    if (!col) return NULL;
    snprintf(col->name, sizeof(col->name), "%s", name);
    col->owner = c;
    col->refs = 1;
    c->open[c->count++] = col;
    return col;
}

/** @brief Take @p col out of the table, free it and wake waiters; its database is closed already. */
static void coll_forget(GV_Collections *c, GV_Collection *col) {
    for (size_t i = 0; i < c->count; i++) {
        if (c->open[i] != col) continue;
        c->open[i] = c->open[--c->count];
        break;
    }
    gv_free(col);
    pthread_cond_broadcast(&c->changed);
}

static void coll_close_db(GV_Collection *col) {
    if (col->db) db_close(col->db);
    col->db = NULL;
}

/** @brief Open the database described by col->spec; 0 or -1. */
static int coll_open_db(GV_Collection *col) {
    GV_Collections *c = col->owner;
    char path[COLL_PATH_MAX];
    if (coll_path(c, col->name, ".gvdb", path) != 0) return -1;
    col->db = db_open(path, col->spec.dimension, col->spec.index_type);
    if (!col->db) return -1;
    GV_ResourceLimits limits;
    memset(&limits, 0, sizeof(limits));
    limits.max_vectors = col->spec.max_vectors;
    limits.max_memory_bytes = col->spec.max_memory_bytes;
    if ((limits.max_vectors || limits.max_memory_bytes) && db_set_resource_limits(col->db, &limits) != 0) return -1;
    return c->cfg.attach && c->cfg.attach(col->db, &col->spec, c->cfg.ctx) != 0 ? -1 : 0;
}

/** @brief Close the longest idle collection to make room; the lock is dropped meanwhile. 0, or -1 when all are in use. */
static int coll_evict(GV_Collections *c) {
    GV_Collection *victim = NULL;
    int closing = 0;
    for (size_t i = 0; i < c->count; i++) {
        GV_Collection *col = c->open[i];
        closing |= col->state == COLL_BUSY;
        if (col->state == COLL_READY && col->refs == 0 && (!victim || col->used < victim->used)) victim = col;
    }
    if (!victim) {
        if (!closing) return -1;
        pthread_cond_wait(&c->changed, &c->mutex);
        return 0;
    }
    victim->state = COLL_BUSY;
    pthread_mutex_unlock(&c->mutex);
    coll_close_db(victim);
    pthread_mutex_lock(&c->mutex);
    coll_forget(c, victim);
    return 0;
}

/** @brief Finish the drop of @p col, whose last reference is gone; called and returns without the lock. */
static void coll_finish_drop(GV_Collection *col) {
    GV_Collections *c = col->owner;
    coll_close_db(col);
    (void)coll_purge(c, col->name);
    pthread_mutex_lock(&c->mutex);
    coll_forget(c, col);
    pthread_mutex_unlock(&c->mutex);
}

/** @brief Wait until @p name has a ready entry or a free place; *@p col is that entry, or a new busy one. */
static GV_CollectionStatus coll_claim(GV_Collections *c, const char *name, GV_Collection **col, int *fresh) {
    *fresh = 0;
    for (;;) {
        GV_Collection *e = coll_find(c, name);
        if (e && e->dropped) return GV_COLLECTION_NOT_FOUND;
        if (e && e->state == COLL_READY) {
            *col = e;
            return GV_COLLECTION_OK;
        }
        if (e) {
            pthread_cond_wait(&c->changed, &c->mutex);
            continue;
        }
        if (c->count < c->cfg.max_open) break;
        if (coll_evict(c) != 0) return GV_COLLECTION_BUSY;
    }
    *col = coll_reserve(c, name);
    *fresh = 1;
    return *col ? GV_COLLECTION_OK : GV_COLLECTION_ERROR;
}

GV_CollectionStatus collections_acquire(GV_Collections *c, const char *name, GV_Collection **out) {
    if (!c || !out) return GV_COLLECTION_INVALID;
    *out = NULL;
    if (!collection_name_valid(name)) return GV_COLLECTION_NOT_FOUND;
    pthread_mutex_lock(&c->mutex);
    if (!coll_find(c, name)) {
        GV_CollectionSpec probe;
        pthread_mutex_unlock(&c->mutex);
        GV_CollectionStatus seen = coll_read_manifest(c, name, &probe);
        if (seen != GV_COLLECTION_OK) return seen;
        pthread_mutex_lock(&c->mutex);
    }
    GV_Collection *col = NULL;
    int fresh = 0;
    GV_CollectionStatus rc = coll_claim(c, name, &col, &fresh);
    if (rc == GV_COLLECTION_OK && fresh) {
        pthread_mutex_unlock(&c->mutex);
        rc = coll_read_manifest(c, name, &col->spec);
        if (rc == GV_COLLECTION_OK && coll_open_db(col) != 0) {
            GV_LOG_ERROR("collection %s: the database does not open", name);
            coll_close_db(col);
            rc = GV_COLLECTION_ERROR;
        }
        pthread_mutex_lock(&c->mutex);
        if (rc != GV_COLLECTION_OK) {
            coll_forget(c, col);
        } else {
            col->state = COLL_READY;
            coll_cache_put(c, col->name, &col->spec);
            pthread_cond_broadcast(&c->changed);
        }
    } else if (rc == GV_COLLECTION_OK) {
        col->refs++;
    }
    if (rc == GV_COLLECTION_OK) {
        col->used = ++c->clock;
        *out = col;
    }
    pthread_mutex_unlock(&c->mutex);
    return rc;
}

/** @brief 1 when a file of a collection called @p name is already there. */
static int coll_files_present(const GV_Collections *c, const char *name) {
    char path[COLL_PATH_MAX];
    if (coll_path(c, name, COLL_MANIFEST, path) != 0 || coll_exists(path)) return 1;
    if (coll_path(c, name, ".gvdb", path) != 0 || coll_exists(path)) return 1;
    char *wal = db_build_wal_path(path);
    int present = !wal || coll_exists(wal);
    gv_free(wal);
    return present;
}

/** @brief Write the manifest and database of col->spec; on failure nothing is left behind. */
static GV_CollectionStatus coll_build(GV_Collection *col) {
    GV_Collections *c = col->owner;
    const char *name = col->name;
    char marker[COLL_PATH_MAX], manifest[COLL_PATH_MAX];
    if (coll_path(c, name, COLL_DROPPED, marker) != 0 || coll_path(c, name, COLL_MANIFEST, manifest) != 0) {
        return GV_COLLECTION_INVALID;
    }
    if (coll_exists(marker) && coll_purge(c, name) != 0) return GV_COLLECTION_ERROR;
    if (coll_files_present(c, name)) return GV_COLLECTION_EXISTS;
    if (coll_write_manifest(c, &col->spec) == 0 && coll_open_db(col) == 0) return GV_COLLECTION_OK;
    coll_close_db(col);
    remove(manifest);
    (void)coll_purge(c, name);
    return GV_COLLECTION_ERROR;
}

GV_CollectionStatus collections_make(GV_Collections *c, const GV_CollectionSpec *spec) {
    if (!c || !spec || !collection_name_valid(spec->name) || spec->dimension == 0 ||
        spec->dimension > GV_COLLECTION_DIMENSION_MAX || (int)spec->index_type < 0 ||
        spec->index_type > GV_INDEX_TYPE_RABITQ || spec->index_type == GV_INDEX_TYPE_SPARSE ||
        !memchr(spec->text_field, '\0', sizeof(spec->text_field))) {
        return GV_COLLECTION_INVALID;
    }
    GV_Collection *col = NULL;
    int fresh = 0;
    pthread_mutex_lock(&c->mutex);
    for (const GV_Collection *e; (e = coll_find(c, spec->name)) != NULL && e->dropped;) {
        if (e->refs > 0) {
            pthread_mutex_unlock(&c->mutex);
            return GV_COLLECTION_BUSY;
        }
        pthread_cond_wait(&c->changed, &c->mutex);
    }
    GV_CollectionStatus rc = coll_claim(c, spec->name, &col, &fresh);
    if (rc == GV_COLLECTION_NOT_FOUND) rc = GV_COLLECTION_BUSY;
    if (rc != GV_COLLECTION_OK || !fresh) {
        pthread_mutex_unlock(&c->mutex);
        return rc != GV_COLLECTION_OK ? rc : GV_COLLECTION_EXISTS;
    }
    pthread_mutex_unlock(&c->mutex);
    col->spec = *spec;
    col->spec.created_at = (uint64_t)time(NULL);
    rc = coll_build(col);
    pthread_mutex_lock(&c->mutex);
    if (rc != GV_COLLECTION_OK) {
        coll_cache_drop(c, col->name);
        c->spec_gen++;
        coll_forget(c, col);
    } else {
        col->state = COLL_READY;
        col->refs--;
        col->used = ++c->clock;
        coll_cache_put(c, col->name, &col->spec);
        c->spec_gen++;
        pthread_cond_broadcast(&c->changed);
    }
    pthread_mutex_unlock(&c->mutex);
    return rc;
}

void collection_retain(GV_Collection *col) {
    if (!col) return;
    pthread_mutex_lock(&col->owner->mutex);
    col->refs++;
    pthread_mutex_unlock(&col->owner->mutex);
}

void collection_release(GV_Collection *col) {
    if (!col) return;
    GV_Collections *c = col->owner;
    pthread_mutex_lock(&c->mutex);
    int last = --col->refs == 0 && col->dropped;
    if (last) col->state = COLL_BUSY;
    pthread_mutex_unlock(&c->mutex);
    if (last) coll_finish_drop(col);
}

GV_CollectionStatus collections_drop(GV_Collections *c, const char *name) {
    if (!c) return GV_COLLECTION_INVALID;
    if (!collection_name_valid(name)) return GV_COLLECTION_NOT_FOUND;
    char manifest[COLL_PATH_MAX], marker[COLL_PATH_MAX];
    if (coll_path(c, name, COLL_MANIFEST, manifest) != 0 || coll_path(c, name, COLL_DROPPED, marker) != 0) {
        return GV_COLLECTION_INVALID;
    }
    pthread_mutex_lock(&c->mutex);
    GV_Collection *col;
    while ((col = coll_find(c, name)) != NULL && !col->dropped && col->state == COLL_BUSY) {
        pthread_cond_wait(&c->changed, &c->mutex);
    }
    if (col && col->dropped) {
        pthread_mutex_unlock(&c->mutex);
        return GV_COLLECTION_NOT_FOUND;
    }
    GV_CollectionSpec spec;
    GV_CollectionStatus rc = col ? GV_COLLECTION_OK : coll_read_manifest(c, name, &spec);
    if (rc == GV_COLLECTION_NOT_FOUND || (!col && !(col = coll_reserve(c, name)))) {
        pthread_mutex_unlock(&c->mutex);
        return rc == GV_COLLECTION_NOT_FOUND ? rc : GV_COLLECTION_ERROR;
    }
    int reserved = col->state == COLL_BUSY;
    if (gv_rename_replace(manifest, marker) != 0 || gv_fsync_parent_dir(marker) != 0) {
        if (reserved) coll_forget(c, col);
        pthread_mutex_unlock(&c->mutex);
        return GV_COLLECTION_ERROR;
    }
    col->dropped = 1;
    coll_cache_drop(c, name);
    c->spec_gen++;
    if (reserved) col->refs = 0;
    int now = col->refs == 0;
    if (now) col->state = COLL_BUSY;
    pthread_mutex_unlock(&c->mutex);
    if (now) coll_finish_drop(col);
    return GV_COLLECTION_OK;
}

static int coll_cmp_name(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/** @brief Names in the directory whose entry ends in @p suffix; the caller frees them. 0 or -1. */
static int coll_scan(const GV_Collections *c, const char *suffix, char ***names, size_t *count) {
    char **list = NULL;
    size_t n = 0, cap = 0, slen = strlen(suffix);
    DIR *d = opendir(c->dir);
    int rc = d ? 0 : -1;
    for (struct dirent *e; rc == 0 && (e = readdir(d)) != NULL;) {
        size_t len = strlen(e->d_name);
        char name[GV_COLLECTION_NAME_MAX + 1];
        if (len <= slen || len - slen >= sizeof(name) || strcmp(e->d_name + len - slen, suffix) != 0) continue;
        memcpy(name, e->d_name, len - slen);
        name[len - slen] = '\0';
        if (!collection_name_valid(name)) continue;
        if (n == cap) {
            cap = cap ? cap * 2 : 32;
            char **grown = (char **)gv_realloc(list, cap * sizeof(char *));
            if (!grown) {
                rc = -1;
                break;
            }
            list = grown;
        }
        list[n] = gv_dup_cstr(name);
        if (!list[n]) rc = -1;
        else n++;
    }
    if (d) closedir(d);
    if (rc != 0) {
        for (size_t i = 0; i < n; i++) gv_free(list[i]);
        gv_free(list);
        return -1;
    }
    if (n > 1) qsort(list, n, sizeof(char *), coll_cmp_name);
    *names = list;
    *count = n;
    return 0;
}

int collections_list(GV_Collections *c, char ***names, size_t *count) {
    if (!c || !names || !count) return -1;
    *names = NULL;
    *count = 0;
    return coll_scan(c, COLL_MANIFEST, names, count);
}

GV_CollectionStatus collections_describe(GV_Collections *c, const char *name, GV_CollectionSpec *out) {
    if (!c || !out) return GV_COLLECTION_INVALID;
    if (!collection_name_valid(name)) return GV_COLLECTION_NOT_FOUND;
    for (;;) {
        pthread_mutex_lock(&c->mutex);
        GV_Collection *open = coll_find(c, name);
        if (open && open->dropped) {
            pthread_mutex_unlock(&c->mutex);
            return GV_COLLECTION_NOT_FOUND;
        }
        const GV_CollectionSpec *hit = (open && open->state == COLL_READY) ? &open->spec : coll_cache_get(c, name);
        if (hit) {
            *out = *hit;
            pthread_mutex_unlock(&c->mutex);
            return GV_COLLECTION_OK;
        }
        uint64_t gen = c->spec_gen;
        pthread_mutex_unlock(&c->mutex);
        GV_CollectionStatus rc = coll_read_manifest(c, name, out);
        if (rc != GV_COLLECTION_OK) return rc;
        pthread_mutex_lock(&c->mutex);
        open = coll_find(c, name);
        if (open && open->dropped) {
            pthread_mutex_unlock(&c->mutex);
            return GV_COLLECTION_NOT_FOUND;
        }
        hit = (open && open->state == COLL_READY) ? &open->spec : coll_cache_get(c, name);
        if (hit) {
            *out = *hit;
            pthread_mutex_unlock(&c->mutex);
            return GV_COLLECTION_OK;
        }
        if (c->spec_gen != gen) {
            pthread_mutex_unlock(&c->mutex);
            continue;
        }
        char path[COLL_PATH_MAX];
        if (coll_path(c, name, COLL_MANIFEST, path) != 0 || !coll_exists(path)) {
            pthread_mutex_unlock(&c->mutex);
            return GV_COLLECTION_NOT_FOUND;
        }
        if (!open || open->state == COLL_READY) coll_cache_put(c, name, out);
        pthread_mutex_unlock(&c->mutex);
        return GV_COLLECTION_OK;
    }
}

void collections_each_open(GV_Collections *c, void (*fn)(GV_Collection *col, void *ctx), void *ctx) {
    if (!c) return;
    pthread_mutex_lock(&c->mutex);
    GV_Collection **held = (GV_Collection **)gv_alloc((c->count + 1) * sizeof(*held));
    size_t n = 0;
    for (size_t i = 0; held && i < c->count; i++) {
        if (c->open[i]->state != COLL_READY || c->open[i]->dropped) continue;
        c->open[i]->refs++;
        held[n++] = c->open[i];
    }
    pthread_mutex_unlock(&c->mutex);
    for (size_t i = 0; i < n; i++) {
        fn(held[i], ctx);
        collection_release(held[i]);
    }
    gv_free(held);
}

size_t collections_open_count(GV_Collections *c) {
    if (!c) return 0;
    pthread_mutex_lock(&c->mutex);
    size_t n = c->count;
    pthread_mutex_unlock(&c->mutex);
    return n;
}

GV_Database *collection_db(const GV_Collection *col) {
    return col ? col->db : NULL;
}

const GV_CollectionSpec *collection_spec(const GV_Collection *col) {
    return col ? &col->spec : NULL;
}

/** @brief Remove what a crash left of dropped collections. */
static void coll_recover(GV_Collections *c) {
    char **names = NULL;
    size_t n = 0;
    if (coll_scan(c, COLL_DROPPED, &names, &n) != 0) return;
    for (size_t i = 0; i < n; i++) {
        (void)coll_purge(c, names[i]);
        gv_free(names[i]);
    }
    gv_free(names);
}

GV_Collections *collections_create(const char *dir, const GV_CollectionsConfig *config) {
    if (!dir || !dir[0]) return NULL;
    GV_Collections *c = (GV_Collections *)gv_calloc(1, sizeof(*c));
    if (!c) return NULL;
    if (config) c->cfg = *config;
    if (c->cfg.max_open == 0) c->cfg.max_open = COLL_DEFAULT_OPEN;
    c->dir = gv_dup_cstr(dir);
    if (!c->dir || pthread_mutex_init(&c->mutex, NULL) != 0) {
        gv_free(c->dir);
        gv_free(c);
        return NULL;
    }
    if (pthread_cond_init(&c->changed, NULL) != 0) {
        pthread_mutex_destroy(&c->mutex);
        gv_free(c->dir);
        gv_free(c);
        return NULL;
    }
#ifdef _WIN32
    (void)_mkdir(dir);
#else
    (void)mkdir(dir, 0700);
#endif
    if (!coll_is_dir(dir)) {
        collections_destroy(c);
        return NULL;
    }
    coll_recover(c);
    return c;
}

void collections_destroy(GV_Collections *c) {
    if (!c) return;
    for (size_t i = 0; i < c->count; i++) {
        coll_close_db(c->open[i]);
        if (c->open[i]->dropped) (void)coll_purge(c, c->open[i]->name);
        gv_free(c->open[i]);
    }
    gv_free(c->open);
    gv_free(c->specs);
    pthread_cond_destroy(&c->changed);
    pthread_mutex_destroy(&c->mutex);
    gv_free(c->dir);
    gv_free(c);
}
