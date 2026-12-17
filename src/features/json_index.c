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

#define GV_JPI_INITIAL_CAP  16
#define GV_JPI_PATH_MAXLEN 256

typedef struct {
    char  *value;
    size_t vector_index;
} GV_JPStringEntry;

typedef struct {
    int64_t value;
    size_t  vector_index;
} GV_JPIntEntry;

typedef struct {
    double value;
    size_t vector_index;
} GV_JPFloatEntry;

typedef struct {
    bool   value;
    size_t vector_index;
} GV_JPBoolEntry;

typedef union {
    int64_t     i;
    double      f;
    bool        b;
    const char *s;
} GV_JPKey;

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

    union {
        struct { GV_JPStringEntry *entries; size_t count; size_t capacity; } str;
        struct { GV_JPIntEntry    *entries; size_t count; size_t capacity; } int_data;
        struct { GV_JPFloatEntry  *entries; size_t count; size_t capacity; } float_data;
        struct { GV_JPBoolEntry   *entries; size_t count; size_t capacity; } bool_data;
    } data;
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

    /* Skip leading "$." JSONPath prefix */
    char *start = buf;
    if (start[0] == '$' && start[1] == '.') start += 2;
    else if (start[0] == '$' && start[1] == '\0') return (GV_JsonValue *)root;

    const GV_JsonValue *current = root;
    char *saveptr = NULL;
    char *token = strtok_r(start, ".", &saveptr);

    while (token && current) {
        /* Check for bracket array access: "key[N]" or just "[N]" */
        char *bracket = strchr(token, '[');
        if (bracket) {
            /* There may be a key part before the bracket */
            if (bracket != token) {
                /* Extract the key portion */
                *bracket = '\0';
                current = gv_json_object_get(current, token);
                if (!current) return NULL;
            }

            /* Process one or more bracket indices: [0][1]... */
            char *p = bracket + 1; /* points into buf, after the '[' */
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
                    p++; /* skip next '[' */
                } else {
                    break;
                }
            }
        } else {
            /* Plain object key */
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

/* strings are kept sorted by strcmp */
static size_t jpi_str_lower_bound(const GV_JPStringEntry *entries, size_t count,
                                  const char *value) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (strcmp(entries[mid].value, value) < 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static size_t jpi_int_lower_bound(const GV_JPIntEntry *entries, size_t count,
                                  int64_t value) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (entries[mid].value < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static size_t jpi_int_upper_bound(const GV_JPIntEntry *entries, size_t count,
                                  int64_t value) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (entries[mid].value <= value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static size_t jpi_float_lower_bound(const GV_JPFloatEntry *entries, size_t count,
                                    double value) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (entries[mid].value < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static size_t jpi_float_upper_bound(const GV_JPFloatEntry *entries, size_t count,
                                    double value) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (entries[mid].value <= value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/** @brief Hash slot of @p vi in a table of @p cap (a power of two). */
static size_t jpi_rev_home(size_t vi, size_t cap) {
    uint64_t x = (uint64_t)vi + 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return (size_t)(x ^ (x >> 31)) & (cap - 1);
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

/** @brief Entry array, element size and count of @p pi. */
static char *jpi_entries(const GV_JPPathIndex *pi, size_t *esize, size_t *count) {
    switch (pi->type) {
        case GV_JP_STRING:
            *esize = sizeof(GV_JPStringEntry); *count = pi->data.str.count;
            return (char *)pi->data.str.entries;
        case GV_JP_INT:
            *esize = sizeof(GV_JPIntEntry); *count = pi->data.int_data.count;
            return (char *)pi->data.int_data.entries;
        case GV_JP_FLOAT:
            *esize = sizeof(GV_JPFloatEntry); *count = pi->data.float_data.count;
            return (char *)pi->data.float_data.entries;
        case GV_JP_BOOL:
            *esize = sizeof(GV_JPBoolEntry); *count = pi->data.bool_data.count;
            return (char *)pi->data.bool_data.entries;
    }
    *esize = 0; *count = 0;
    return NULL;
}

/** @brief Value and slot of entry @p i. */
static GV_JPKey jpi_entry_key(const GV_JPPathIndex *pi, size_t i, size_t *vi) {
    GV_JPKey k = { 0 };
    *vi = 0;
    switch (pi->type) {
        case GV_JP_STRING: k.s = pi->data.str.entries[i].value; *vi = pi->data.str.entries[i].vector_index; break;
        case GV_JP_INT:    k.i = pi->data.int_data.entries[i].value; *vi = pi->data.int_data.entries[i].vector_index; break;
        case GV_JP_FLOAT:  k.f = pi->data.float_data.entries[i].value; *vi = pi->data.float_data.entries[i].vector_index; break;
        case GV_JP_BOOL:   k.b = pi->data.bool_data.entries[i].value; *vi = pi->data.bool_data.entries[i].vector_index; break;
    }
    return k;
}

/** @brief First entry not ordered before (@p key, @p vi). */
static size_t jpi_lower_bound(const GV_JPPathIndex *pi, GV_JPKey key, size_t vi) {
    size_t esize, count;
    (void)jpi_entries(pi, &esize, &count);
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2, mvi;
        GV_JPKey mk = jpi_entry_key(pi, mid, &mvi);
        if (jpi_key_cmp(pi->type, mk, mvi, key, vi) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Grow the entry array of @p pi to hold one more entry. */
static int jpi_reserve(GV_JPPathIndex *pi) {
    size_t esize, count, *capp;
    void **arr;
    (void)jpi_entries(pi, &esize, &count);
    switch (pi->type) {
        case GV_JP_STRING: arr = (void **)&pi->data.str.entries;        capp = &pi->data.str.capacity; break;
        case GV_JP_INT:    arr = (void **)&pi->data.int_data.entries;   capp = &pi->data.int_data.capacity; break;
        case GV_JP_FLOAT:  arr = (void **)&pi->data.float_data.entries; capp = &pi->data.float_data.capacity; break;
        default:           arr = (void **)&pi->data.bool_data.entries;  capp = &pi->data.bool_data.capacity; break;
    }
    if (count < *capp) return 0;
    size_t cap = *capp ? *capp * 2 : GV_JPI_INITIAL_CAP;
    void *t = gv_realloc(*arr, cap * esize);
    if (!t) return -1;
    *arr = t;
    *capp = cap;
    return 0;
}

/** @brief Adjust the entry count of @p pi by @p delta. */
static void jpi_count_add(GV_JPPathIndex *pi, int delta) {
    switch (pi->type) {
        case GV_JP_STRING: pi->data.str.count += (size_t)(ptrdiff_t)delta; break;
        case GV_JP_INT:    pi->data.int_data.count += (size_t)(ptrdiff_t)delta; break;
        case GV_JP_FLOAT:  pi->data.float_data.count += (size_t)(ptrdiff_t)delta; break;
        case GV_JP_BOOL:   pi->data.bool_data.count += (size_t)(ptrdiff_t)delta; break;
    }
}

/** @brief Insert (@p key, @p vi) in order and record it in the reverse map; strings are copied. */
static int jpi_insert(GV_JPPathIndex *pi, size_t vi, GV_JPKey key) {
    if (jpi_reserve(pi) != 0) return -1;
    if (pi->type == GV_JP_STRING) {
        char *dup = gv_dup_cstr(key.s);
        if (!dup) return -1;
        key.s = dup;
    }
    if (jpi_rev_put(pi, vi, key) != 0) {
        if (pi->type == GV_JP_STRING) gv_free((char *)key.s);
        return -1;
    }
    size_t pos = jpi_lower_bound(pi, key, vi), esize, count;
    char *base = jpi_entries(pi, &esize, &count);
    memmove(base + (pos + 1) * esize, base + pos * esize, (count - pos) * esize);
    switch (pi->type) {
        case GV_JP_STRING: pi->data.str.entries[pos] = (GV_JPStringEntry){ (char *)key.s, vi }; break;
        case GV_JP_INT:    pi->data.int_data.entries[pos] = (GV_JPIntEntry){ key.i, vi }; break;
        case GV_JP_FLOAT:  pi->data.float_data.entries[pos] = (GV_JPFloatEntry){ key.f, vi }; break;
        case GV_JP_BOOL:   pi->data.bool_data.entries[pos] = (GV_JPBoolEntry){ key.b, vi }; break;
    }
    jpi_count_add(pi, 1);
    return 0;
}

/** @brief Drop every entry of @p vector_index: one reverse lookup and one binary search each. */
static void jpi_remove_from_path(GV_JPPathIndex *pi, size_t vector_index) {
    GV_JPKey key;
    while (jpi_rev_take(pi, vector_index, &key)) {
        size_t pos = jpi_lower_bound(pi, key, vector_index), esize, count, vi;
        char *base = jpi_entries(pi, &esize, &count);
        if (pos >= count) continue;
        GV_JPKey at = jpi_entry_key(pi, pos, &vi);
        if (jpi_key_cmp(pi->type, at, vi, key, vector_index) != 0) continue;
        if (pi->type == GV_JP_STRING) gv_free(pi->data.str.entries[pos].value);
        memmove(base + pos * esize, base + (pos + 1) * esize, (count - pos - 1) * esize);
        jpi_count_add(pi, -1);
    }
}

/** @brief qsort order of string entries: value, then slot. */
static int jpi_cmp_str(const void *a, const void *b) {
    const GV_JPStringEntry *x = a, *y = b;
    int c = strcmp(x->value, y->value);
    return c ? c : (x->vector_index > y->vector_index) - (x->vector_index < y->vector_index);
}

/** @brief qsort order of int entries: value, then slot. */
static int jpi_cmp_int(const void *a, const void *b) {
    const GV_JPIntEntry *x = a, *y = b;
    int c = (x->value > y->value) - (x->value < y->value);
    return c ? c : (x->vector_index > y->vector_index) - (x->vector_index < y->vector_index);
}

/** @brief qsort order of float entries: value, then slot. */
static int jpi_cmp_float(const void *a, const void *b) {
    const GV_JPFloatEntry *x = a, *y = b;
    int c = (x->value > y->value) - (x->value < y->value);
    return c ? c : (x->vector_index > y->vector_index) - (x->vector_index < y->vector_index);
}

/** @brief qsort order of bool entries: value, then slot. */
static int jpi_cmp_bool(const void *a, const void *b) {
    const GV_JPBoolEntry *x = a, *y = b;
    int c = (int)x->value - (int)y->value;
    return c ? c : (x->vector_index > y->vector_index) - (x->vector_index < y->vector_index);
}

/** @brief Put loaded entries in (value, slot) order and rebuild the reverse map. */
static int jpi_finish_load(GV_JPPathIndex *pi) {
    size_t esize, count;
    char *base = jpi_entries(pi, &esize, &count);
    static int (*const cmps[])(const void *, const void *) = {
        [GV_JP_STRING] = jpi_cmp_str, [GV_JP_INT] = jpi_cmp_int,
        [GV_JP_FLOAT] = jpi_cmp_float, [GV_JP_BOOL] = jpi_cmp_bool,
    };
    if (count > 1) qsort(base, count, esize, cmps[pi->type]);
    for (size_t i = 0; i < count; i++) {
        size_t vi;
        GV_JPKey k = jpi_entry_key(pi, i, &vi);
        if (jpi_rev_put(pi, vi, k) != 0) return -1;
    }
    return 0;
}

static void jpi_free_path_entries(GV_JPPathIndex *pi) {
    gv_free(pi->rev);
    pi->rev = NULL;
    pi->rev_cap = pi->rev_n = 0;
    switch (pi->type) {
        case GV_JP_STRING:
            for (size_t i = 0; i < pi->data.str.count; i++) {
                gv_free(pi->data.str.entries[i].value);
            }
            gv_free(pi->data.str.entries);
            pi->data.str.entries = NULL;
            pi->data.str.count = 0;
            pi->data.str.capacity = 0;
            break;
        case GV_JP_INT:
            gv_free(pi->data.int_data.entries);
            pi->data.int_data.entries = NULL;
            pi->data.int_data.count = 0;
            pi->data.int_data.capacity = 0;
            break;
        case GV_JP_FLOAT:
            gv_free(pi->data.float_data.entries);
            pi->data.float_data.entries = NULL;
            pi->data.float_data.count = 0;
            pi->data.float_data.capacity = 0;
            break;
        case GV_JP_BOOL:
            gv_free(pi->data.bool_data.entries);
            pi->data.bool_data.entries = NULL;
            pi->data.bool_data.count = 0;
            pi->data.bool_data.capacity = 0;
            break;
    }
}

static int jpi_init_path_entries(GV_JPPathIndex *pi) {
    switch (pi->type) {
        case GV_JP_STRING:
            pi->data.str.entries = (GV_JPStringEntry *)gv_alloc(
                GV_JPI_INITIAL_CAP * sizeof(GV_JPStringEntry));
            if (!pi->data.str.entries) return -1;
            pi->data.str.count = 0;
            pi->data.str.capacity = GV_JPI_INITIAL_CAP;
            break;
        case GV_JP_INT:
            pi->data.int_data.entries = (GV_JPIntEntry *)gv_alloc(
                GV_JPI_INITIAL_CAP * sizeof(GV_JPIntEntry));
            if (!pi->data.int_data.entries) return -1;
            pi->data.int_data.count = 0;
            pi->data.int_data.capacity = GV_JPI_INITIAL_CAP;
            break;
        case GV_JP_FLOAT:
            pi->data.float_data.entries = (GV_JPFloatEntry *)gv_alloc(
                GV_JPI_INITIAL_CAP * sizeof(GV_JPFloatEntry));
            if (!pi->data.float_data.entries) return -1;
            pi->data.float_data.count = 0;
            pi->data.float_data.capacity = GV_JPI_INITIAL_CAP;
            break;
        case GV_JP_BOOL:
            pi->data.bool_data.entries = (GV_JPBoolEntry *)gv_alloc(
                GV_JPI_INITIAL_CAP * sizeof(GV_JPBoolEntry));
            if (!pi->data.bool_data.entries) return -1;
            pi->data.bool_data.count = 0;
            pi->data.bool_data.capacity = GV_JPI_INITIAL_CAP;
            break;
    }
    return 0;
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

    /* Check limits */
    if (idx->path_count >= GV_JSON_INDEX_MAX_PATHS) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    /* Reject duplicates */
    if (jpi_find_path(idx, config->path) != NULL) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    GV_JPPathIndex *pi = &idx->paths[idx->path_count];
    memset(pi, 0, sizeof(GV_JPPathIndex));
    strncpy(pi->path, config->path, sizeof(pi->path) - 1);
    pi->path[sizeof(pi->path) - 1] = '\0';
    pi->type = config->type;

    if (jpi_init_path_entries(pi) != 0) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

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

            /* Shift remaining paths down */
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
    return -1; /* Path not found */
}

int json_index_insert(GV_JSONPathIndex *idx, size_t vector_index, const char *json_str) {
    if (!idx || !json_str) return -1;

    /* Parse JSON outside the lock to minimise hold time */
    GV_JsonError err;
    GV_JsonValue *root = gv_json_parse(json_str, &err);
    if (!root) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    for (size_t i = 0; i < idx->path_count; i++) {
        GV_JPPathIndex *pi = &idx->paths[i];
        GV_JsonValue *val = jpi_resolve_path(root, pi->path);
        if (!val) continue;

        switch (pi->type) {
            case GV_JP_STRING: {
                const char *s = gv_json_get_string(val);
                if (s) (void)jpi_insert(pi, vector_index, (GV_JPKey){ .s = s });
                break;
            }
            case GV_JP_INT: {
                double num;
                if (gv_json_get_number(val, &num) == GV_JSON_OK &&
                    num >= -9223372036854775808.0 && num < 9223372036854775808.0) {
                    (void)jpi_insert(pi, vector_index, (GV_JPKey){ .i = (int64_t)num });
                }
                break;
            }
            case GV_JP_FLOAT: {
                double num;
                if (gv_json_get_number(val, &num) == GV_JSON_OK && num == num) {
                    (void)jpi_insert(pi, vector_index, (GV_JPKey){ .f = num });
                }
                break;
            }
            case GV_JP_BOOL: {
                bool b;
                if (gv_json_get_bool(val, &b) == GV_JSON_OK) {
                    (void)jpi_insert(pi, vector_index, (GV_JPKey){ .b = b });
                }
                break;
            }
        }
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

int json_index_lookup_string(const GV_JSONPathIndex *idx, const char *path,
                                const char *value, size_t *out_indices, size_t max_count) {
    if (!idx || !path || !value || !out_indices || max_count == 0) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    GV_JPPathIndex *pi = jpi_find_path(idx, path);
    if (!pi || pi->type != GV_JP_STRING) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        return -1;
    }

    const GV_JPStringEntry *entries = pi->data.str.entries;
    size_t count = pi->data.str.count;
    size_t lo = jpi_str_lower_bound(entries, count, value);
    size_t n = 0;

    for (size_t i = lo; i < count && n < max_count; i++) {
        if (strcmp(entries[i].value, value) != 0) break;
        out_indices[n++] = entries[i].vector_index;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return (int)n;
}

int json_index_lookup_int_range(const GV_JSONPathIndex *idx, const char *path,
                                   int64_t min_val, int64_t max_val,
                                   size_t *out_indices, size_t max_count) {
    if (!idx || !path || !out_indices || max_count == 0) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    GV_JPPathIndex *pi = jpi_find_path(idx, path);
    if (!pi || pi->type != GV_JP_INT) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        return -1;
    }

    const GV_JPIntEntry *entries = pi->data.int_data.entries;
    size_t count = pi->data.int_data.count;

    size_t lo = jpi_int_lower_bound(entries, count, min_val);
    size_t hi = jpi_int_upper_bound(entries, count, max_val);
    size_t n = 0;

    for (size_t i = lo; i < hi && n < max_count; i++) {
        out_indices[n++] = entries[i].vector_index;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return (int)n;
}

int json_index_lookup_float_range(const GV_JSONPathIndex *idx, const char *path,
                                     double min_val, double max_val,
                                     size_t *out_indices, size_t max_count) {
    if (!idx || !path || !out_indices || max_count == 0) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    GV_JPPathIndex *pi = jpi_find_path(idx, path);
    if (!pi || pi->type != GV_JP_FLOAT) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        return -1;
    }

    const GV_JPFloatEntry *entries = pi->data.float_data.entries;
    size_t count = pi->data.float_data.count;

    size_t lo = jpi_float_lower_bound(entries, count, min_val);
    size_t hi = jpi_float_upper_bound(entries, count, max_val);
    size_t n = 0;

    for (size_t i = lo; i < hi && n < max_count; i++) {
        out_indices[n++] = entries[i].vector_index;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return (int)n;
}

size_t json_index_count(const GV_JSONPathIndex *idx, const char *path) {
    if (!idx || !path) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    GV_JPPathIndex *pi = jpi_find_path(idx, path);
    if (!pi) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        return 0;
    }

    size_t result = 0;
    switch (pi->type) {
        case GV_JP_STRING: result = pi->data.str.count;        break;
        case GV_JP_INT:    result = pi->data.int_data.count;    break;
        case GV_JP_FLOAT:  result = pi->data.float_data.count;  break;
        case GV_JP_BOOL:   result = pi->data.bool_data.count;   break;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return result;
}

static const char GV_JPI_MAGIC[] = "GV_JPI";
#define GV_JPI_MAGIC_LEN 6
#define GV_JPI_VERSION    1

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
             write_u32(fp, (uint32_t)pi->type) == 0;
        if (!ok) break;

        switch (pi->type) {
            case GV_JP_STRING:
                ok = write_u64(fp, (uint64_t)pi->data.str.count) == 0;
                for (size_t j = 0; ok && j < pi->data.str.count; j++) {
                    const char *v = pi->data.str.entries[j].value;
                    size_t slen = strlen(v);
                    ok = slen <= UINT32_MAX && write_str(fp, v, (uint32_t)slen) == 0 &&
                         write_u64(fp, (uint64_t)pi->data.str.entries[j].vector_index) == 0;
                }
                break;
            case GV_JP_INT:
                ok = write_u64(fp, (uint64_t)pi->data.int_data.count) == 0;
                for (size_t j = 0; ok && j < pi->data.int_data.count; j++) {
                    ok = write_u64(fp, (uint64_t)pi->data.int_data.entries[j].value) == 0 &&
                         write_u64(fp, (uint64_t)pi->data.int_data.entries[j].vector_index) == 0;
                }
                break;
            case GV_JP_FLOAT:
                ok = write_u64(fp, (uint64_t)pi->data.float_data.count) == 0;
                for (size_t j = 0; ok && j < pi->data.float_data.count; j++) {
                    ok = write_f64(fp, pi->data.float_data.entries[j].value) == 0 &&
                         write_u64(fp, (uint64_t)pi->data.float_data.entries[j].vector_index) == 0;
                }
                break;
            case GV_JP_BOOL:
                ok = write_u64(fp, (uint64_t)pi->data.bool_data.count) == 0;
                for (size_t j = 0; ok && j < pi->data.bool_data.count; j++) {
                    ok = write_u8(fp, pi->data.bool_data.entries[j].value ? 1 : 0) == 0 &&
                         write_u64(fp, (uint64_t)pi->data.bool_data.entries[j].vector_index) == 0;
                }
                break;
            default:
                ok = 0;
                break;
        }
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

    if (jpi_init_path_entries(pi) != 0) return -1;
    size_t cap = (cnt > GV_JPI_INITIAL_CAP) ? (size_t)cnt : GV_JPI_INITIAL_CAP;

    switch (pi->type) {
        case GV_JP_STRING: {
            GV_JPStringEntry *e = (GV_JPStringEntry *)gv_realloc(pi->data.str.entries, cap * sizeof(*e));
            if (!e) return -1;
            pi->data.str.entries = e;
            pi->data.str.capacity = cap;
            for (uint64_t j = 0; j < cnt; j++) {
                uint32_t slen;
                uint64_t vi;
                char *s = NULL;
                if (read_u32(fp, &slen) != 0 || (uint64_t)slen > remaining ||
                    read_str(fp, &s, slen) != 0)
                    return -1;
                remaining -= (uint64_t)slen;
                if (read_u64(fp, &vi) != 0 ||
                    (j > 0 && strcmp(e[j - 1].value, s) > 0)) {
                    gv_free(s);
                    return -1;
                }
                e[j].value = s;
                e[j].vector_index = (size_t)vi;
                pi->data.str.count++;
            }
            break;
        }
        case GV_JP_INT: {
            GV_JPIntEntry *e = (GV_JPIntEntry *)gv_realloc(pi->data.int_data.entries, cap * sizeof(*e));
            if (!e) return -1;
            pi->data.int_data.entries = e;
            pi->data.int_data.capacity = cap;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t uval, vi;
                if (read_u64(fp, &uval) != 0 || read_u64(fp, &vi) != 0) return -1;
                if (j > 0 && e[j - 1].value > (int64_t)uval) return -1;
                e[j].value = (int64_t)uval;
                e[j].vector_index = (size_t)vi;
                pi->data.int_data.count++;
            }
            break;
        }
        case GV_JP_FLOAT: {
            GV_JPFloatEntry *e = (GV_JPFloatEntry *)gv_realloc(pi->data.float_data.entries, cap * sizeof(*e));
            if (!e) return -1;
            pi->data.float_data.entries = e;
            pi->data.float_data.capacity = cap;
            for (uint64_t j = 0; j < cnt; j++) {
                double val;
                uint64_t vi;
                if (read_f64(fp, &val) != 0 || read_u64(fp, &vi) != 0) return -1;
                if (val != val || (j > 0 && e[j - 1].value > val)) return -1;
                e[j].value = val;
                e[j].vector_index = (size_t)vi;
                pi->data.float_data.count++;
            }
            break;
        }
        case GV_JP_BOOL: {
            GV_JPBoolEntry *e = (GV_JPBoolEntry *)gv_realloc(pi->data.bool_data.entries, cap * sizeof(*e));
            if (!e) return -1;
            pi->data.bool_data.entries = e;
            pi->data.bool_data.capacity = cap;
            for (uint64_t j = 0; j < cnt; j++) {
                uint8_t bval;
                uint64_t vi;
                if (read_u8(fp, &bval) != 0 || read_u64(fp, &vi) != 0) return -1;
                e[j].value = bval ? true : false;
                e[j].vector_index = (size_t)vi;
                pi->data.bool_data.count++;
            }
            break;
        }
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
