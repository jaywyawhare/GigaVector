#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include "core/utils.h"

#include "features/query_rows.h"
#include "multimodal/payload_index.h"

#define GV_PAYLOAD_INITIAL_CAP 16

/** A value of the type of its field; bools are 0 or 1 in @c i. */
typedef union {
    int64_t i;
    double f;
    char *s;
} GV_PayloadKey;

typedef struct {
    size_t vector_id;
    GV_PayloadKey value;
} GV_PayloadEntry;

typedef struct {
    char name[64];
    GV_FieldType type;
    GV_PayloadEntry *entries;
    size_t count, capacity;
    size_t sorted;             /**< Entries in (value, vector_id) order; the rest were appended since. */
} GV_FieldIndex;

struct GV_PayloadIndex {
    GV_FieldIndex *fields;
    size_t field_count;
    size_t field_capacity;
    pthread_mutex_t sort_lock;
};

static GV_FieldIndex *find_field(const GV_PayloadIndex *idx, const char *name) {
    for (size_t i = 0; i < idx->field_count; i++) {
        if (strcmp(idx->fields[i].name, name) == 0) {
            return &idx->fields[i];
        }
    }
    return NULL;
}

/** @brief Order of value @p a against @p b; a NaN @p b sorts below every number. */
static int key_cmp(GV_FieldType type, GV_PayloadKey a, GV_PayloadKey b) {
    if (type == GV_FIELD_STRING) return strcmp(a.s, b.s);
    if (type == GV_FIELD_FLOAT) return a.f < b.f ? -1 : a.f != b.f;
    return (a.i > b.i) - (a.i < b.i);
}

/** @brief First entry whose value is not below @p v, or with @p after the first above it. */
static size_t value_bound(const GV_FieldIndex *fi, GV_PayloadKey v, int after) {
    size_t lo = 0, hi = fi->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (key_cmp(fi->type, fi->entries[mid].value, v) < after) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/**
 * @brief Intersect two sorted arrays of size_t, writing results to out.
 *        Returns the number of elements in the intersection.
 */
static size_t intersect_sorted(const size_t *a, size_t a_len,
                                   const size_t *b, size_t b_len,
                                   size_t *out, size_t max_out) {
    size_t i = 0, j = 0, k = 0;
    while (i < a_len && j < b_len && k < max_out) {
        if (a[i] < b[j]) {
            i++;
        } else if (a[i] > b[j]) {
            j++;
        } else {
            out[k++] = a[i];
            i++;
            j++;
        }
    }
    return k;
}

GV_PayloadIndex *payload_index_create(void) {
    GV_PayloadIndex *idx = (GV_PayloadIndex *)gv_alloc(sizeof(GV_PayloadIndex));
    if (idx == NULL) {
        return NULL;
    }
    idx->field_count = 0;
    idx->field_capacity = GV_PAYLOAD_INITIAL_CAP;
    idx->fields = (GV_FieldIndex *)gv_calloc(idx->field_capacity, sizeof(GV_FieldIndex));
    if (idx->fields == NULL) {
        gv_free(idx);
        return NULL;
    }
    if (pthread_mutex_init(&idx->sort_lock, NULL) != 0) {
        gv_free(idx->fields);
        gv_free(idx);
        return NULL;
    }
    return idx;
}

/** @brief Free the entries of @p fi. */
static void free_entries(GV_FieldIndex *fi) {
    for (size_t j = 0; fi->type == GV_FIELD_STRING && j < fi->count; j++) gv_free(fi->entries[j].value.s);
    gv_free(fi->entries);
}

void payload_index_destroy(GV_PayloadIndex *idx) {
    if (idx == NULL) {
        return;
    }
    for (size_t i = 0; i < idx->field_count; i++) free_entries(&idx->fields[i]);
    gv_free(idx->fields);
    pthread_mutex_destroy(&idx->sort_lock);
    gv_free(idx);
}

int payload_index_add_field(GV_PayloadIndex *idx, const char *name, GV_FieldType type) {
    if (idx == NULL || name == NULL) {
        return -1;
    }
    if (find_field(idx, name) != NULL) {
        return -1;
    }
    if (gv_array_reserve(&idx->fields, sizeof(*idx->fields), idx->field_count, &idx->field_capacity) != 0) return -1;
    GV_FieldIndex *fi = &idx->fields[idx->field_count++];
    memset(fi, 0, sizeof(GV_FieldIndex));
    strncpy(fi->name, name, sizeof(fi->name) - 1);
    fi->type = type;
    return 0;
}

int payload_index_remove_field(GV_PayloadIndex *idx, const char *name) {
    if (idx == NULL || name == NULL) {
        return -1;
    }
    GV_FieldIndex *fi = find_field(idx, name);
    if (fi == NULL) return -1;
    free_entries(fi);
    memmove(fi, fi + 1, (size_t)(&idx->fields[idx->field_count] - (fi + 1)) * sizeof(*fi));
    idx->field_count--;
    return 0;
}

int payload_index_field_count(const GV_PayloadIndex *idx) {
    if (idx == NULL) {
        return 0;
    }
    return (int)idx->field_count;
}

/** @brief Append an entry to the field called @p field, which must hold @p type; 0, or -1 with @p value not taken. */
static int insert_entry(GV_PayloadIndex *idx, size_t vector_id, const char *field, GV_FieldType type, GV_PayloadKey value) {
    GV_FieldIndex *fi = idx != NULL && field != NULL ? find_field(idx, field) : NULL;
    if (fi == NULL || fi->type != type ||
        gv_array_reserve(&fi->entries, sizeof(*fi->entries), fi->count, &fi->capacity) != 0)
        return -1;
    fi->entries[fi->count++] = (GV_PayloadEntry){vector_id, value};
    return 0;
}

int payload_index_insert_int(GV_PayloadIndex *idx, size_t vector_id,
                                 const char *field, int64_t value) {
    return insert_entry(idx, vector_id, field, GV_FIELD_INT, (GV_PayloadKey){.i = value});
}

int payload_index_insert_float(GV_PayloadIndex *idx, size_t vector_id,
                                   const char *field, double value) {
    return value == value ? insert_entry(idx, vector_id, field, GV_FIELD_FLOAT, (GV_PayloadKey){.f = value}) : -1;
}

int payload_index_insert_string(GV_PayloadIndex *idx, size_t vector_id,
                                    const char *field, const char *value) {
    char *dup = value ? gv_dup_cstr(value) : NULL;
    if (dup != NULL && insert_entry(idx, vector_id, field, GV_FIELD_STRING, (GV_PayloadKey){.s = dup}) == 0) return 0;
    gv_free(dup);
    return -1;
}

int payload_index_insert_bool(GV_PayloadIndex *idx, size_t vector_id,
                                  const char *field, int value) {
    return insert_entry(idx, vector_id, field, GV_FIELD_BOOL, (GV_PayloadKey){.i = value != 0});
}

int payload_index_remove(GV_PayloadIndex *idx, size_t vector_id) {
    if (idx == NULL) {
        return -1;
    }
    for (size_t f = 0; f < idx->field_count; f++) {
        GV_FieldIndex *fi = &idx->fields[f];
        size_t kept = 0, kept_sorted = 0;
        for (size_t i = 0; i < fi->count; i++) {
            if (fi->entries[i].vector_id == vector_id) {
                if (fi->type == GV_FIELD_STRING) gv_free(fi->entries[i].value.s);
                continue;
            }
            fi->entries[kept++] = fi->entries[i];
            if (i < fi->sorted) kept_sorted = kept;
        }
        fi->count = kept;
        fi->sorted = kept_sorted;
    }
    return 0;
}

#define ENTRY_CMP(name, type)                                                          \
static int name(const void *a, const void *b) {                                        \
    const GV_PayloadEntry *x = a, *y = b;                                              \
    int c = key_cmp(type, x->value, y->value);                                         \
    return c ? c : (x->vector_id > y->vector_id) - (x->vector_id < y->vector_id);      \
}
ENTRY_CMP(cmp_number_entry, GV_FIELD_INT)
ENTRY_CMP(cmp_float_entry, GV_FIELD_FLOAT)
ENTRY_CMP(cmp_string_entry, GV_FIELD_STRING)

/** @brief Sort the appended tail of @p fi and merge it into the sorted prefix. */
static void merge_tail(GV_FieldIndex *fi) {
    int (*cmp)(const void *, const void *) = fi->type == GV_FIELD_STRING ? cmp_string_entry
                                           : fi->type == GV_FIELD_FLOAT ? cmp_float_entry : cmp_number_entry;
    GV_PayloadEntry *e = fi->entries;
    size_t sorted = fi->sorted, count = fi->count;
    qsort(e + sorted, count - sorted, sizeof(*e), cmp);
    if (sorted == 0 || cmp(&e[sorted - 1], &e[sorted]) <= 0) return;

    GV_PayloadEntry *tmp = (GV_PayloadEntry *)gv_alloc(count * sizeof(*e));
    if (tmp == NULL) {
        qsort(e, count, sizeof(*e), cmp);
        return;
    }
    size_t i = 0, j = sorted, k = 0;
    while (i < sorted && j < count) tmp[k++] = cmp(&e[i], &e[j]) <= 0 ? e[i++] : e[j++];
    while (i < sorted) tmp[k++] = e[i++];
    while (j < count) tmp[k++] = e[j++];
    memcpy(e, tmp, count * sizeof(*e));
    gv_free(tmp);
}

/** @brief Make @p cfi's entries fully sorted before a query; safe for concurrent readers. */
static void settle_field(const GV_PayloadIndex *idx, const GV_FieldIndex *cfi) {
    GV_FieldIndex *fi = (GV_FieldIndex *)cfi;
    if (__atomic_load_n(&fi->sorted, __ATOMIC_ACQUIRE) == fi->count) return;

    pthread_mutex_t *lock = (pthread_mutex_t *)&idx->sort_lock;
    pthread_mutex_lock(lock);
    if (fi->sorted != fi->count) {
        merge_tail(fi);
        __atomic_store_n(&fi->sorted, fi->count, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(lock);
}

/** @brief Append the ids of entries [@p lo, @p hi) to the @p n in @p out, at most @p max; returns the new number. */
static size_t take_range(const GV_FieldIndex *fi, size_t lo, size_t hi, size_t *out, size_t n, size_t max) {
    for (; lo < hi && n < max; lo++) out[n++] = fi->entries[lo].vector_id;
    return n;
}

/** @brief Ids matching @p q in the sorted field @p fi, by value then id; count or -1. */
static int query_field(const GV_FieldIndex *fi, const GV_PayloadQuery *q, size_t *out, size_t max) {
    const char *text = fi->type == GV_FIELD_STRING ? q->value.string_val : NULL;
    size_t count = fi->count, n = 0;
    GV_PayloadKey v;
    switch (fi->type) {
        case GV_FIELD_FLOAT:  v.f = q->value.float_val; break;
        case GV_FIELD_STRING: v.s = (char *)(uintptr_t)text; break;
        case GV_FIELD_BOOL:   v.i = q->value.bool_val != 0; break;
        default:              v.i = q->value.int_val; break;
    }
    if (fi->type == GV_FIELD_STRING && text == NULL) return -1;
    if (fi->type == GV_FIELD_BOOL && q->op != GV_PAYLOAD_OP_EQ && q->op != GV_PAYLOAD_OP_NE) return -1;

    switch (q->op) {
        case GV_PAYLOAD_OP_EQ: n = take_range(fi, value_bound(fi, v, 0), value_bound(fi, v, 1), out, 0, max); break;
        case GV_PAYLOAD_OP_NE:
            n = take_range(fi, 0, value_bound(fi, v, 0), out, 0, max);
            n = take_range(fi, value_bound(fi, v, 1), count, out, n, max);
            break;
        case GV_PAYLOAD_OP_GT: n = take_range(fi, value_bound(fi, v, 1), count, out, 0, max); break;
        case GV_PAYLOAD_OP_GE: n = take_range(fi, value_bound(fi, v, 0), count, out, 0, max); break;
        case GV_PAYLOAD_OP_LT: n = take_range(fi, 0, value_bound(fi, v, 0), out, 0, max); break;
        case GV_PAYLOAD_OP_LE: n = take_range(fi, 0, value_bound(fi, v, 1), out, 0, max); break;
        case GV_PAYLOAD_OP_CONTAINS:
            if (text == NULL) return -1;
            for (size_t i = 0; i < count && n < max; i++)
                if (strstr(fi->entries[i].value.s, text) != NULL) out[n++] = fi->entries[i].vector_id;
            break;
        case GV_PAYLOAD_OP_PREFIX: {
            if (text == NULL) return -1;
            size_t len = strlen(text);
            for (size_t i = value_bound(fi, v, 0); i < count && n < max && strncmp(fi->entries[i].value.s, text, len) == 0; i++)
                out[n++] = fi->entries[i].vector_id;
            break;
        }
    }
    return (int)n;
}

int payload_index_query(const GV_PayloadIndex *idx, const GV_PayloadQuery *query,
                            size_t *result_ids, size_t max_results) {
    if (idx == NULL || query == NULL || result_ids == NULL || max_results == 0) {
        return -1;
    }
    if (query->field_name == NULL) {
        return -1;
    }
    const GV_FieldIndex *fi = find_field(idx, query->field_name);
    if (fi == NULL) {
        return -1;
    }
    if (fi->type != query->field_type) {
        return -1;
    }
    settle_field(idx, fi);
    return query_field(fi, query, result_ids, max_results);
}

/** @brief Run @p q uncapped into a new sorted id array; returns the match count or -1. */
static int query_all_sorted(const GV_PayloadIndex *idx, const GV_PayloadQuery *q, size_t **out) {
    *out = NULL;
    if (q->field_name == NULL) return -1;
    const GV_FieldIndex *fi = find_field(idx, q->field_name);
    if (fi == NULL) return -1;
    size_t cap = fi->count + 1;
    size_t *ids = (size_t *)gv_alloc(cap * sizeof(size_t));
    if (ids == NULL) return -1;
    int n = payload_index_query(idx, q, ids, cap);
    if (n < 0) {
        gv_free(ids);
        return -1;
    }
    qsort(ids, (size_t)n, sizeof(size_t), gv_size_cmp);
    *out = ids;
    return n;
}

int payload_index_query_multi(const GV_PayloadIndex *idx, const GV_PayloadQuery *queries,
                                  size_t query_count, size_t *result_ids, size_t max_results) {
    if (idx == NULL || queries == NULL || result_ids == NULL || max_results == 0 || query_count == 0) {
        return -1;
    }

    size_t *acc = NULL;
    int first = query_all_sorted(idx, &queries[0], &acc);
    if (first < 0) return -1;
    size_t current_count = (size_t)first;

    for (size_t q = 1; q < query_count && current_count > 0; q++) {
        size_t *next = NULL;
        int next_count = query_all_sorted(idx, &queries[q], &next);
        if (next_count < 0) {
            gv_free(acc);
            return -1;
        }
        current_count = intersect_sorted(acc, current_count, next, (size_t)next_count,
                                         acc, current_count);
        gv_free(next);
    }

    if (current_count > max_results) {
        current_count = max_results;
    }
    memcpy(result_ids, acc, current_count * sizeof(size_t));
    gv_free(acc);
    return (int)current_count;
}

size_t payload_index_total_entries(const GV_PayloadIndex *idx) {
    if (idx == NULL) {
        return 0;
    }
    size_t total = 0;
    for (size_t i = 0; i < idx->field_count; i++) total += idx->fields[i].count;
    return total;
}
