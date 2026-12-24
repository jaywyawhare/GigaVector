/**
 * @file json_index.c
 * @brief JSON path indexing implementation for fast filtered vector search.
 *
 * Each registered path maintains a sorted array of (value, vector_index)
 * pairs.  Lookups use binary search; range queries find lower and upper
 * bounds.  Thread-safety is provided by a single pthread_rwlock_t.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>
#include "core/compat.h"
#include "core/utils.h"
#include "core/atomic_file.h"

#include "features/json_index.h"
#include "features/json.h"
#include "features/query_rows.h"

#define GV_JPI_PATH_MAXLEN 256

typedef union {
    int64_t     i;
    double      f;
    bool        b;
    const char *s;
} GV_JPKey;

typedef struct {
    GV_JPKey value;
    size_t   vector_index;
} GV_JPEntry;

typedef struct {
    size_t   vector_index;
    GV_JPKey key;
    bool     used;
} GV_JPRev;

typedef struct {
    char             path[GV_JPI_PATH_MAXLEN];
    GV_JSONPathType  type;
    GV_JPRev        *rev;        /**< vector_index -> indexed value, open addressing */
    size_t           rev_cap;
    size_t           rev_n;
    GV_JPEntry      *entries;    /**< In (value, vector_index) order; strings are owned. */
    size_t           count, capacity;
} GV_JPPathIndex;

struct GV_JSONPathIndex {
    GV_JPPathIndex  paths[GV_JSON_INDEX_MAX_PATHS];
    size_t          path_count;
    pthread_rwlock_t rwlock;
};

static GV_JPPathIndex *jpi_find_path(const GV_JSONPathIndex *idx, const char *path) {
    for (size_t i = 0; i < idx->path_count; i++) {
        if (strcmp(idx->paths[i].path, path) == 0) {
            return (GV_JPPathIndex *)&idx->paths[i];
        }
    }
    return NULL;
}

/**
 * @brief Resolve a dot-notation / bracket path against a parsed JSON tree.
 *
 * Examples:
 *   "address.city"     -> root["address"]["city"]
 *   "tags[0]"          -> root["tags"][0]
 *   "a[1].b"           -> root["a"][1]["b"]
 */
static GV_JsonValue *jpi_resolve_path(const GV_JsonValue *root, const char *path) {
    if (!root || !path || !*path) return NULL;

    char buf[GV_JPI_PATH_MAXLEN];
    strncpy(buf, path, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    char *start = buf;
    if (start[0] == '$' && start[1] == '.') start += 2;
    else if (start[0] == '$' && start[1] == '\0') return (GV_JsonValue *)root;

    const GV_JsonValue *current = root;
    char *saveptr = NULL;
    char *token = strtok_r(start, ".", &saveptr);

    while (token && current) {
        char *bracket = strchr(token, '[');
        if (bracket) {
            if (bracket != token) {
                *bracket = '\0';
                current = gv_json_object_get(current, token);
                if (!current) return NULL;
            }

            char *p = bracket + 1;
            while (*p) {
                char *end_bracket = strchr(p, ']');
                if (!end_bracket) return NULL;

                *end_bracket = '\0';
                char *endptr;
                long idx_val = strtol(p, &endptr, 10);
                if (*endptr != '\0' || idx_val < 0) return NULL;

                current = gv_json_array_get(current, (size_t)idx_val);
                if (!current) return NULL;

                p = end_bracket + 1;
                if (*p == '[') {
                    p++;
                } else {
                    break;
                }
            }
        } else {
            if (current->type == GV_JSON_OBJECT) {
                current = gv_json_object_get(current, token);
            } else if (current->type == GV_JSON_ARRAY) {
                char *endptr;
                long idx_val = strtol(token, &endptr, 10);
                if (*endptr != '\0' || idx_val < 0) return NULL;
                current = gv_json_array_get(current, (size_t)idx_val);
            } else {
                return NULL;
            }
        }

        token = strtok_r(NULL, ".", &saveptr);
    }

    return (GV_JsonValue *)current;
}

/** @brief Hash slot of @p vi in a table of @p cap (a power of two). */
static size_t jpi_rev_home(size_t vi, size_t cap) {
    return (size_t)gv_mix64((uint64_t)vi) & (cap - 1);
}

/** @brief Record that @p vi carries @p key on this path. */
static int jpi_rev_put(GV_JPPathIndex *pi, size_t vi, GV_JPKey key) {
    if ((pi->rev_n + 1) * 2 > pi->rev_cap) {
        size_t cap = pi->rev_cap ? pi->rev_cap * 2 : 64;
        GV_JPRev *t = (GV_JPRev *)gv_calloc(cap, sizeof(GV_JPRev));
        if (!t) return -1;
        for (size_t i = 0; i < pi->rev_cap; i++) {
            if (!pi->rev[i].used) continue;
            size_t h = jpi_rev_home(pi->rev[i].vector_index, cap);
            while (t[h].used) h = (h + 1) & (cap - 1);
            t[h] = pi->rev[i];
        }
        gv_free(pi->rev);
        pi->rev = t;
        pi->rev_cap = cap;
    }
    size_t h = jpi_rev_home(vi, pi->rev_cap);
    while (pi->rev[h].used) h = (h + 1) & (pi->rev_cap - 1);
    pi->rev[h] = (GV_JPRev){ vi, key, true };
    pi->rev_n++;
    return 0;
}

/** @brief Pop one value recorded for @p vi into @p key; 0 when none is left. */
static int jpi_rev_take(GV_JPPathIndex *pi, size_t vi, GV_JPKey *key) {
    if (pi->rev_n == 0) return 0;
    size_t mask = pi->rev_cap - 1, i = jpi_rev_home(vi, pi->rev_cap);
    while (pi->rev[i].used && pi->rev[i].vector_index != vi) i = (i + 1) & mask;
    if (!pi->rev[i].used) return 0;
    *key = pi->rev[i].key;
    pi->rev[i].used = false;
    pi->rev_n--;
    for (size_t j = (i + 1) & mask; pi->rev[j].used; j = (j + 1) & mask) {
        size_t home = jpi_rev_home(pi->rev[j].vector_index, pi->rev_cap);
        if (((j - home) & mask) >= ((j - i) & mask)) {
            pi->rev[i] = pi->rev[j];
            pi->rev[j].used = false;
            i = j;
        }
    }
    return 1;
}

/** @brief Order of an entry (value @p a, slot @p ai) against (@p b, @p bi): by value, then slot. */
static int jpi_key_cmp(GV_JSONPathType type, GV_JPKey a, size_t ai, GV_JPKey b, size_t bi) {
    int c = 0;
    switch (type) {
        case GV_JP_STRING: c = strcmp(a.s, b.s); break;
        case GV_JP_INT:    c = (a.i > b.i) - (a.i < b.i); break;
        case GV_JP_FLOAT:  c = (a.f > b.f) - (a.f < b.f); break;
        case GV_JP_BOOL:   c = (int)a.b - (int)b.b; break;
    }
    if (c != 0) return c;
    return (ai > bi) - (ai < bi);
}

/** @brief First entry not ordered before (@p key, @p vi). */
static size_t jpi_lower_bound(const GV_JPPathIndex *pi, GV_JPKey key, size_t vi) {
    size_t lo = 0, hi = pi->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const GV_JPEntry *e = &pi->entries[mid];
        if (jpi_key_cmp(pi->type, e->value, e->vector_index, key, vi) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Insert (@p key, @p vi) in order and record it in the reverse map; strings are copied. */
static int jpi_insert(GV_JPPathIndex *pi, size_t vi, GV_JPKey key) {
    if (gv_array_reserve(&pi->entries, sizeof(*pi->entries), pi->count, &pi->capacity) != 0) return -1;
    if (pi->type == GV_JP_STRING) {
        char *dup = gv_dup_cstr(key.s);
        if (!dup) return -1;
        key.s = dup;
    }
    if (jpi_rev_put(pi, vi, key) != 0) {
        if (pi->type == GV_JP_STRING) gv_free((char *)key.s);
        return -1;
    }
    size_t pos = jpi_lower_bound(pi, key, vi);
    memmove(&pi->entries[pos + 1], &pi->entries[pos], (pi->count - pos) * sizeof(*pi->entries));
    pi->entries[pos] = (GV_JPEntry){ key, vi };
    pi->count++;
    return 0;
}

/** @brief Drop every entry of @p vector_index: one reverse lookup and one binary search each. */
static void jpi_remove_from_path(GV_JPPathIndex *pi, size_t vector_index) {
    GV_JPKey key;
    while (jpi_rev_take(pi, vector_index, &key)) {
        size_t pos = jpi_lower_bound(pi, key, vector_index);
        GV_JPEntry *e = &pi->entries[pos];
        if (pos >= pi->count || jpi_key_cmp(pi->type, e->value, e->vector_index, key, vector_index) != 0) continue;
        if (pi->type == GV_JP_STRING) gv_free((char *)e->value.s);
        memmove(e, e + 1, (pi->count - pos - 1) * sizeof(*e));
        pi->count--;
    }
}

#define JPI_ENTRY_CMP(name, type)                                                  \
static int name(const void *a, const void *b) {                                    \
    const GV_JPEntry *x = a, *y = b;                                               \
    return jpi_key_cmp(type, x->value, x->vector_index, y->value, y->vector_index); \
}
JPI_ENTRY_CMP(jpi_cmp_str, GV_JP_STRING)
JPI_ENTRY_CMP(jpi_cmp_int, GV_JP_INT)
JPI_ENTRY_CMP(jpi_cmp_float, GV_JP_FLOAT)
JPI_ENTRY_CMP(jpi_cmp_bool, GV_JP_BOOL)

/** @brief Put loaded entries in (value, slot) order and rebuild the reverse map. */
static int jpi_finish_load(GV_JPPathIndex *pi) {
    static int (*const cmps[])(const void *, const void *) = {
        [GV_JP_STRING] = jpi_cmp_str, [GV_JP_INT] = jpi_cmp_int,
        [GV_JP_FLOAT] = jpi_cmp_float, [GV_JP_BOOL] = jpi_cmp_bool,
    };
    if (pi->count > 1) qsort(pi->entries, pi->count, sizeof(*pi->entries), cmps[pi->type]);
    for (size_t i = 0; i < pi->count; i++)
        if (jpi_rev_put(pi, pi->entries[i].vector_index, pi->entries[i].value) != 0) return -1;
    return 0;
}

static void jpi_free_path_entries(GV_JPPathIndex *pi) {
    for (size_t i = 0; pi->type == GV_JP_STRING && i < pi->count; i++) gv_free((char *)pi->entries[i].value.s);
    gv_free(pi->entries);
    gv_free(pi->rev);
}

GV_JSONPathIndex *json_index_create(void) {
    GV_JSONPathIndex *idx = (GV_JSONPathIndex *)gv_calloc(1, sizeof(GV_JSONPathIndex));
    if (!idx) return NULL;

    idx->path_count = 0;

    if (pthread_rwlock_init(&idx->rwlock, NULL) != 0) {
        gv_free(idx);
        return NULL;
    }

    return idx;
}

void json_index_destroy(GV_JSONPathIndex *idx) {
    if (!idx) return;

    for (size_t i = 0; i < idx->path_count; i++) {
        jpi_free_path_entries(&idx->paths[i]);
    }

    pthread_rwlock_destroy(&idx->rwlock);
    gv_free(idx);
}

int json_index_add_path(GV_JSONPathIndex *idx, const GV_JSONPathConfig *config) {
    if (!idx || !config || !config->path) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    if (idx->path_count >= GV_JSON_INDEX_MAX_PATHS) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    if (jpi_find_path(idx, config->path) != NULL) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    GV_JPPathIndex *pi = &idx->paths[idx->path_count];
    memset(pi, 0, sizeof(GV_JPPathIndex));
    strncpy(pi->path, config->path, sizeof(pi->path) - 1);
    pi->path[sizeof(pi->path) - 1] = '\0';
    pi->type = config->type;

    idx->path_count++;
    pthread_rwlock_unlock(&idx->rwlock);
    return 0;
}

int json_index_remove_path(GV_JSONPathIndex *idx, const char *path) {
    if (!idx || !path) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    for (size_t i = 0; i < idx->path_count; i++) {
        if (strcmp(idx->paths[i].path, path) == 0) {
            jpi_free_path_entries(&idx->paths[i]);

            if (i < idx->path_count - 1) {
                memmove(&idx->paths[i], &idx->paths[i + 1],
                        (idx->path_count - i - 1) * sizeof(GV_JPPathIndex));
            }
            idx->path_count--;
            pthread_rwlock_unlock(&idx->rwlock);
            return 0;
        }
    }

    pthread_rwlock_unlock(&idx->rwlock);
    return -1;
}

/** @brief Value of @p val as a key of @p type; 0 when it has another type or does not fit. */
static int jpi_key_of(GV_JSONPathType type, const GV_JsonValue *val, GV_JPKey *key) {
    double num;
    switch (type) {
        case GV_JP_STRING: return (key->s = gv_json_get_string(val)) != NULL;
        case GV_JP_BOOL:   return gv_json_get_bool(val, &key->b) == GV_JSON_OK;
        case GV_JP_INT:
            if (gv_json_get_number(val, &num) != GV_JSON_OK || !(num >= -9223372036854775808.0 && num < 9223372036854775808.0))
                return 0;
            key->i = (int64_t)num;
            return 1;
        case GV_JP_FLOAT:
            if (gv_json_get_number(val, &num) != GV_JSON_OK || num != num) return 0;
            key->f = num;
            return 1;
    }
    return 0;
}

int json_index_insert(GV_JSONPathIndex *idx, size_t vector_index, const char *json_str) {
    if (!idx || !json_str) return -1;

    GV_JsonError err;
    GV_JsonValue *root = gv_json_parse(json_str, &err);
    if (!root) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    for (size_t i = 0; i < idx->path_count; i++) {
        GV_JPPathIndex *pi = &idx->paths[i];
        GV_JsonValue *val = jpi_resolve_path(root, pi->path);
        if (!val) continue;

        GV_JPKey key = { 0 };
        if (jpi_key_of(pi->type, val, &key)) (void)jpi_insert(pi, vector_index, key);
    }

    pthread_rwlock_unlock(&idx->rwlock);
    gv_json_free(root);
    return 0;
}

int json_index_remove(GV_JSONPathIndex *idx, size_t vector_index) {
    if (!idx) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    for (size_t i = 0; i < idx->path_count; i++) {
        jpi_remove_from_path(&idx->paths[i], vector_index);
    }

    pthread_rwlock_unlock(&idx->rwlock);
    return 0;
}

/** @brief Vectors whose value on the @p type path @p path lies in [@p lo, @p hi], by value then slot; count or -1. */
static int jpi_lookup(const GV_JSONPathIndex *idx, const char *path, GV_JSONPathType type, GV_JPKey lo, GV_JPKey hi,
                      size_t *out, size_t max_count) {
    if (!idx || !path || !out || max_count == 0) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);
    const GV_JPPathIndex *pi = jpi_find_path(idx, path);
    int n = -1;
    if (pi && pi->type == type) {
        n = 0;
        for (size_t i = jpi_lower_bound(pi, lo, 0); i < pi->count && (size_t)n < max_count; i++) {
            GV_JPKey v = pi->entries[i].value;
            if (type == GV_JP_FLOAT ? !(v.f <= hi.f) : jpi_key_cmp(type, v, 0, hi, 0) > 0) break;
            out[n++] = pi->entries[i].vector_index;
        }
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return n;
}

int json_index_lookup_string(const GV_JSONPathIndex *idx, const char *path,
                                const char *value, size_t *out_indices, size_t max_count) {
    GV_JPKey key = { .s = value };
    return value ? jpi_lookup(idx, path, GV_JP_STRING, key, key, out_indices, max_count) : -1;
}

int json_index_lookup_int_range(const GV_JSONPathIndex *idx, const char *path,
                                   int64_t min_val, int64_t max_val,
                                   size_t *out_indices, size_t max_count) {
    GV_JPKey lo = { .i = min_val }, hi = { .i = max_val };
    return jpi_lookup(idx, path, GV_JP_INT, lo, hi, out_indices, max_count);
}

int json_index_lookup_float_range(const GV_JSONPathIndex *idx, const char *path,
                                     double min_val, double max_val,
                                     size_t *out_indices, size_t max_count) {
    GV_JPKey lo = { .f = min_val }, hi = { .f = max_val };
    return jpi_lookup(idx, path, GV_JP_FLOAT, lo, hi, out_indices, max_count);
}

size_t json_index_count(const GV_JSONPathIndex *idx, const char *path) {
    if (!idx || !path) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);
    const GV_JPPathIndex *pi = jpi_find_path(idx, path);
    size_t result = pi ? pi->count : 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return result;
}

static const char GV_JPI_MAGIC[] = "GV_JPI";
#define GV_JPI_MAGIC_LEN 6
#define GV_JPI_VERSION    1

/** @brief Write value @p k of @p type; 0 or -1. */
static int jpi_write_key(FILE *fp, GV_JSONPathType type, GV_JPKey k) {
    switch (type) {
        case GV_JP_STRING: {
            size_t len = strlen(k.s);
            return len <= UINT32_MAX ? write_str(fp, k.s, (uint32_t)len) : -1;
        }
        case GV_JP_INT:   return write_u64(fp, (uint64_t)k.i);
        case GV_JP_FLOAT: return write_f64(fp, k.f);
        case GV_JP_BOOL:  return write_u8(fp, k.b ? 1 : 0);
    }
    return -1;
}

/** @brief Read a value of @p type, a string being at most *@p left bytes, which it uses up; 0, or -1 with nothing to free. */
static int jpi_read_key(FILE *fp, GV_JSONPathType type, uint64_t *left, GV_JPKey *k) {
    switch (type) {
        case GV_JP_STRING: {
            uint32_t len;
            char *s = NULL;
            if (read_u32(fp, &len) != 0 || len > *left || read_str(fp, &s, len) != 0) return -1;
            *left -= len;
            k->s = s;
            return 0;
        }
        case GV_JP_INT: {
            uint64_t v;
            if (read_u64(fp, &v) != 0) return -1;
            k->i = (int64_t)v;
            return 0;
        }
        case GV_JP_FLOAT: return read_f64(fp, &k->f) == 0 && k->f == k->f ? 0 : -1;
        case GV_JP_BOOL: {
            uint8_t v;
            if (read_u8(fp, &v) != 0) return -1;
            k->b = v != 0;
            return 0;
        }
    }
    return -1;
}

int json_index_save(const GV_JSONPathIndex *idx, const char *path_file) {
    if (!idx || !path_file) return -1;

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, path_file);
    if (!fp) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    int ok = fwrite(GV_JPI_MAGIC, 1, GV_JPI_MAGIC_LEN, fp) == GV_JPI_MAGIC_LEN;
    ok = ok && write_u32(fp, (uint32_t)GV_JPI_VERSION) == 0;
    ok = ok && write_u32(fp, (uint32_t)idx->path_count) == 0;

    for (size_t i = 0; ok && i < idx->path_count; i++) {
        const GV_JPPathIndex *pi = &idx->paths[i];
        uint32_t path_len = (uint32_t)strlen(pi->path);
        ok = write_u32(fp, path_len) == 0 && fwrite(pi->path, 1, path_len, fp) == path_len &&
             pi->type <= GV_JP_BOOL && write_u32(fp, (uint32_t)pi->type) == 0 &&
             write_u64(fp, (uint64_t)pi->count) == 0;
        for (size_t j = 0; ok && j < pi->count; j++)
            ok = jpi_write_key(fp, pi->type, pi->entries[j].value) == 0 &&
                 write_u64(fp, (uint64_t)pi->entries[j].vector_index) == 0;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return gv_atomic_commit(&af, ok);
}

/** @brief Read one path's entries, bounding every count and length by the bytes left in the file. */
static int jpi_load_entries(FILE *fp, GV_JPPathIndex *pi, uint64_t remaining) {
    uint64_t cnt;
    if (read_u64(fp, &cnt) != 0) return -1;
    remaining = remaining >= 8 ? remaining - 8 : 0;

    size_t min_entry;
    switch (pi->type) {
        case GV_JP_STRING: min_entry = 4 + 8; break;
        case GV_JP_INT:
        case GV_JP_FLOAT:  min_entry = 8 + 8; break;
        case GV_JP_BOOL:   min_entry = 1 + 8; break;
        default: return -1;
    }
    if (cnt > remaining / min_entry) return -1;

    pi->capacity = cnt ? (size_t)cnt : 1;
    pi->entries = (GV_JPEntry *)gv_alloc(pi->capacity * sizeof(*pi->entries));
    if (!pi->entries) return -1;
    for (uint64_t j = 0; j < cnt; j++) {
        GV_JPKey key = { 0 };
        uint64_t vi;
        if (jpi_read_key(fp, pi->type, &remaining, &key) != 0) return -1;
        if (read_u64(fp, &vi) != 0 ||
            (j > 0 && pi->type != GV_JP_BOOL && jpi_key_cmp(pi->type, pi->entries[j - 1].value, 0, key, 0) > 0)) {
            if (pi->type == GV_JP_STRING) gv_free((char *)key.s);
            return -1;
        }
        pi->entries[pi->count++] = (GV_JPEntry){ key, (size_t)vi };
    }
    return 0;
}

/** @brief Bytes left between the current position and @p file_size, or 0 on error. */
static uint64_t jpi_remaining(FILE *fp, uint64_t file_size) {
    long pos = ftell(fp);
    if (pos < 0 || (uint64_t)pos > file_size) return 0;
    return file_size - (uint64_t)pos;
}

GV_JSONPathIndex *json_index_load(const char *path_file) {
    if (!path_file) return NULL;

    FILE *fp = fopen(path_file, "rb");
    if (!fp) return NULL;

    long end = -1;
    if (fseek(fp, 0, SEEK_END) == 0) end = ftell(fp);
    if (end < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    uint64_t file_size = (uint64_t)end;

    char magic[GV_JPI_MAGIC_LEN];
    uint32_t version, pc;
    if (fread(magic, 1, GV_JPI_MAGIC_LEN, fp) != GV_JPI_MAGIC_LEN ||
        memcmp(magic, GV_JPI_MAGIC, GV_JPI_MAGIC_LEN) != 0 ||
        read_u32(fp, &version) != 0 || version != GV_JPI_VERSION ||
        read_u32(fp, &pc) != 0 || pc > GV_JSON_INDEX_MAX_PATHS) {
        fclose(fp);
        return NULL;
    }

    GV_JSONPathIndex *idx = json_index_create();
    if (!idx) {
        fclose(fp);
        return NULL;
    }

    for (uint32_t i = 0; i < pc; i++) {
        uint32_t path_len, type;
        if (read_u32(fp, &path_len) != 0 || path_len >= GV_JPI_PATH_MAXLEN) goto fail;

        GV_JPPathIndex *pi = &idx->paths[idx->path_count];
        memset(pi, 0, sizeof(GV_JPPathIndex));
        if (fread(pi->path, 1, path_len, fp) != path_len) goto fail;
        pi->path[path_len] = '\0';
        if (read_u32(fp, &type) != 0 || type > (uint32_t)GV_JP_BOOL ||
            jpi_find_path(idx, pi->path) != NULL)
            goto fail;
        pi->type = (GV_JSONPathType)type;
        idx->path_count++;

        if (jpi_load_entries(fp, pi, jpi_remaining(fp, file_size)) != 0 ||
            jpi_finish_load(pi) != 0)
            goto fail;
    }

    fclose(fp);
    return idx;

fail:
    json_index_destroy(idx);
    fclose(fp);
    return NULL;
}
