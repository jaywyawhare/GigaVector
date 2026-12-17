#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include "core/utils.h"

#include "multimodal/payload_index.h"

#define GV_PAYLOAD_INITIAL_CAP 16

typedef struct {
    char name[64];
    GV_FieldType type;
} GV_FieldSchema;

typedef struct {
    size_t vector_id;
    int64_t value;
} GV_IntEntry;

typedef struct {
    size_t vector_id;
    double value;
} GV_FloatEntry;

typedef struct {
    size_t vector_id;
    char *value;
} GV_StringEntry;

typedef struct {
    size_t vector_id;
    int value;
} GV_BoolEntry;

typedef struct {
    GV_FieldSchema schema;
    size_t sorted;
    union {
        struct { GV_IntEntry    *entries; size_t count; size_t capacity; } int_data;
        struct { GV_FloatEntry  *entries; size_t count; size_t capacity; } float_data;
        struct { GV_StringEntry *entries; size_t count; size_t capacity; } string_data;
        struct { GV_BoolEntry   *entries; size_t count; size_t capacity; } bool_data;
    } data;
} GV_FieldIndex;

struct GV_PayloadIndex {
    GV_FieldIndex *fields;
    size_t field_count;
    size_t field_capacity;
    pthread_mutex_t sort_lock;
};

static GV_FieldIndex *find_field(const GV_PayloadIndex *idx, const char *name) {
    for (size_t i = 0; i < idx->field_count; i++) {
        if (strcmp(idx->fields[i].schema.name, name) == 0) {
            return &idx->fields[i];
        }
    }
    return NULL;
}

/**
 * @brief Binary search for the insertion position in a sorted int array.
 *        Returns the index where `value` should be inserted to keep order.
 */
static size_t int_lower_bound(const GV_IntEntry *entries, size_t count, int64_t value) {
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

/**
 * @brief Upper bound: first position where entry.value > value.
 */
static size_t int_upper_bound(const GV_IntEntry *entries, size_t count, int64_t value) {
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

static size_t float_lower_bound(const GV_FloatEntry *entries, size_t count, double value) {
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

static size_t float_upper_bound(const GV_FloatEntry *entries, size_t count, double value) {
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

static size_t string_lower_bound(const GV_StringEntry *entries, size_t count, const char *value) {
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

static int compare_size_t(const void *a, const void *b) {
    size_t va = *(const size_t *)a;
    size_t vb = *(const size_t *)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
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

void payload_index_destroy(GV_PayloadIndex *idx) {
    if (idx == NULL) {
        return;
    }
    for (size_t i = 0; i < idx->field_count; i++) {
        GV_FieldIndex *fi = &idx->fields[i];
        switch (fi->schema.type) {
            case GV_FIELD_INT:
                gv_free(fi->data.int_data.entries);
                break;
            case GV_FIELD_FLOAT:
                gv_free(fi->data.float_data.entries);
                break;
            case GV_FIELD_STRING:
                for (size_t j = 0; j < fi->data.string_data.count; j++) {
                    gv_free(fi->data.string_data.entries[j].value);
                }
                gv_free(fi->data.string_data.entries);
                break;
            case GV_FIELD_BOOL:
                gv_free(fi->data.bool_data.entries);
                break;
        }
    }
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
    if (idx->field_count >= idx->field_capacity) {
        size_t new_cap = idx->field_capacity * 2;
        GV_FieldIndex *tmp = (GV_FieldIndex *)gv_realloc(idx->fields, new_cap * sizeof(GV_FieldIndex));
        if (tmp == NULL) {
            return -1;
        }
        memset(tmp + idx->field_capacity, 0, (new_cap - idx->field_capacity) * sizeof(GV_FieldIndex));
        idx->fields = tmp;
        idx->field_capacity = new_cap;
    }

    GV_FieldIndex *fi = &idx->fields[idx->field_count];
    memset(fi, 0, sizeof(GV_FieldIndex));
    strncpy(fi->schema.name, name, sizeof(fi->schema.name) - 1);
    fi->schema.name[sizeof(fi->schema.name) - 1] = '\0';
    fi->schema.type = type;

    switch (type) {
        case GV_FIELD_INT:
            fi->data.int_data.entries = (GV_IntEntry *)gv_alloc(GV_PAYLOAD_INITIAL_CAP * sizeof(GV_IntEntry));
            if (fi->data.int_data.entries == NULL) return -1;
            fi->data.int_data.count = 0;
            fi->data.int_data.capacity = GV_PAYLOAD_INITIAL_CAP;
            break;
        case GV_FIELD_FLOAT:
            fi->data.float_data.entries = (GV_FloatEntry *)gv_alloc(GV_PAYLOAD_INITIAL_CAP * sizeof(GV_FloatEntry));
            if (fi->data.float_data.entries == NULL) return -1;
            fi->data.float_data.count = 0;
            fi->data.float_data.capacity = GV_PAYLOAD_INITIAL_CAP;
            break;
        case GV_FIELD_STRING:
            fi->data.string_data.entries = (GV_StringEntry *)gv_alloc(GV_PAYLOAD_INITIAL_CAP * sizeof(GV_StringEntry));
            if (fi->data.string_data.entries == NULL) return -1;
            fi->data.string_data.count = 0;
            fi->data.string_data.capacity = GV_PAYLOAD_INITIAL_CAP;
            break;
        case GV_FIELD_BOOL:
            fi->data.bool_data.entries = (GV_BoolEntry *)gv_alloc(GV_PAYLOAD_INITIAL_CAP * sizeof(GV_BoolEntry));
            if (fi->data.bool_data.entries == NULL) return -1;
            fi->data.bool_data.count = 0;
            fi->data.bool_data.capacity = GV_PAYLOAD_INITIAL_CAP;
            break;
    }

    idx->field_count++;
    return 0;
}

int payload_index_remove_field(GV_PayloadIndex *idx, const char *name) {
    if (idx == NULL || name == NULL) {
        return -1;
    }
    for (size_t i = 0; i < idx->field_count; i++) {
        if (strcmp(idx->fields[i].schema.name, name) == 0) {
            GV_FieldIndex *fi = &idx->fields[i];
            switch (fi->schema.type) {
                case GV_FIELD_INT:
                    gv_free(fi->data.int_data.entries);
                    break;
                case GV_FIELD_FLOAT:
                    gv_free(fi->data.float_data.entries);
                    break;
                case GV_FIELD_STRING:
                    for (size_t j = 0; j < fi->data.string_data.count; j++) {
                        gv_free(fi->data.string_data.entries[j].value);
                    }
                    gv_free(fi->data.string_data.entries);
                    break;
                case GV_FIELD_BOOL:
                    gv_free(fi->data.bool_data.entries);
                    break;
            }
            if (i < idx->field_count - 1) {
                memmove(&idx->fields[i], &idx->fields[i + 1],
                        (idx->field_count - i - 1) * sizeof(GV_FieldIndex));
            }
            idx->field_count--;
            return 0;
        }
    }
    return -1;
}

int payload_index_field_count(const GV_PayloadIndex *idx) {
    if (idx == NULL) {
        return 0;
    }
    return (int)idx->field_count;
}

int payload_index_insert_int(GV_PayloadIndex *idx, size_t vector_id,
                                 const char *field, int64_t value) {
    if (idx == NULL || field == NULL) {
        return -1;
    }
    GV_FieldIndex *fi = find_field(idx, field);
    if (fi == NULL || fi->schema.type != GV_FIELD_INT) {
        return -1;
    }
    if (fi->data.int_data.count >= fi->data.int_data.capacity) {
        size_t new_cap = fi->data.int_data.capacity * 2;
        GV_IntEntry *tmp = (GV_IntEntry *)gv_realloc(fi->data.int_data.entries,
                                                    new_cap * sizeof(GV_IntEntry));
        if (tmp == NULL) return -1;
        fi->data.int_data.entries = tmp;
        fi->data.int_data.capacity = new_cap;
    }
    size_t pos = fi->data.int_data.count;
    fi->data.int_data.entries[pos].vector_id = vector_id;
    fi->data.int_data.entries[pos].value = value;
    fi->data.int_data.count++;
    return 0;
}

int payload_index_insert_float(GV_PayloadIndex *idx, size_t vector_id,
                                   const char *field, double value) {
    if (idx == NULL || field == NULL || value != value) {
        return -1;
    }
    GV_FieldIndex *fi = find_field(idx, field);
    if (fi == NULL || fi->schema.type != GV_FIELD_FLOAT) {
        return -1;
    }
    if (fi->data.float_data.count >= fi->data.float_data.capacity) {
        size_t new_cap = fi->data.float_data.capacity * 2;
        GV_FloatEntry *tmp = (GV_FloatEntry *)gv_realloc(fi->data.float_data.entries,
                                                        new_cap * sizeof(GV_FloatEntry));
        if (tmp == NULL) return -1;
        fi->data.float_data.entries = tmp;
        fi->data.float_data.capacity = new_cap;
    }
    size_t pos = fi->data.float_data.count;
    fi->data.float_data.entries[pos].vector_id = vector_id;
    fi->data.float_data.entries[pos].value = value;
    fi->data.float_data.count++;
    return 0;
}

int payload_index_insert_string(GV_PayloadIndex *idx, size_t vector_id,
                                    const char *field, const char *value) {
    if (idx == NULL || field == NULL || value == NULL) {
        return -1;
    }
    GV_FieldIndex *fi = find_field(idx, field);
    if (fi == NULL || fi->schema.type != GV_FIELD_STRING) {
        return -1;
    }
    if (fi->data.string_data.count >= fi->data.string_data.capacity) {
        size_t new_cap = fi->data.string_data.capacity * 2;
        GV_StringEntry *tmp = (GV_StringEntry *)gv_realloc(fi->data.string_data.entries,
                                                          new_cap * sizeof(GV_StringEntry));
        if (tmp == NULL) return -1;
        fi->data.string_data.entries = tmp;
        fi->data.string_data.capacity = new_cap;
    }
    char *dup = gv_dup_cstr(value);
    if (dup == NULL) return -1;

    size_t pos = fi->data.string_data.count;
    fi->data.string_data.entries[pos].vector_id = vector_id;
    fi->data.string_data.entries[pos].value = dup;
    fi->data.string_data.count++;
    return 0;
}

int payload_index_insert_bool(GV_PayloadIndex *idx, size_t vector_id,
                                  const char *field, int value) {
    if (idx == NULL || field == NULL) {
        return -1;
    }
    GV_FieldIndex *fi = find_field(idx, field);
    if (fi == NULL || fi->schema.type != GV_FIELD_BOOL) {
        return -1;
    }
    if (fi->data.bool_data.count >= fi->data.bool_data.capacity) {
        size_t new_cap = fi->data.bool_data.capacity * 2;
        GV_BoolEntry *tmp = (GV_BoolEntry *)gv_realloc(fi->data.bool_data.entries,
                                                      new_cap * sizeof(GV_BoolEntry));
        if (tmp == NULL) return -1;
        fi->data.bool_data.entries = tmp;
        fi->data.bool_data.capacity = new_cap;
    }
    size_t insert_pos = fi->data.bool_data.count;
    int normalized = value ? 1 : 0;
    fi->data.bool_data.entries[insert_pos].vector_id = vector_id;
    fi->data.bool_data.entries[insert_pos].value = normalized;
    fi->data.bool_data.count++;
    return 0;
}

/** @brief Compact out entries whose leading vector_id is @p vector_id, keeping order and the sorted-prefix length. */
static size_t remove_entries(void *entries, size_t count, size_t esz, size_t vector_id,
                             size_t *sorted, void (*drop)(void *)) {
    char *base = (char *)entries;
    size_t write = 0, kept_sorted = 0;
    for (size_t i = 0; i < count; i++) {
        char *e = base + i * esz;
        size_t id;
        memcpy(&id, e, sizeof(id));
        if (id == vector_id) {
            if (drop) drop(e);
            continue;
        }
        if (write != i) memcpy(base + write * esz, e, esz);
        if (i < *sorted) kept_sorted++;
        write++;
    }
    *sorted = kept_sorted;
    return write;
}

/** @brief Free the owned string of a GV_StringEntry being removed. */
static void drop_string_entry(void *entry) {
    gv_free(((GV_StringEntry *)entry)->value);
}

int payload_index_remove(GV_PayloadIndex *idx, size_t vector_id) {
    if (idx == NULL) {
        return -1;
    }
    for (size_t f = 0; f < idx->field_count; f++) {
        GV_FieldIndex *fi = &idx->fields[f];
        switch (fi->schema.type) {
            case GV_FIELD_INT:
                fi->data.int_data.count = remove_entries(fi->data.int_data.entries, fi->data.int_data.count,
                                                         sizeof(GV_IntEntry), vector_id, &fi->sorted, NULL);
                break;
            case GV_FIELD_FLOAT:
                fi->data.float_data.count = remove_entries(fi->data.float_data.entries, fi->data.float_data.count,
                                                           sizeof(GV_FloatEntry), vector_id, &fi->sorted, NULL);
                break;
            case GV_FIELD_STRING:
                fi->data.string_data.count = remove_entries(fi->data.string_data.entries, fi->data.string_data.count,
                                                            sizeof(GV_StringEntry), vector_id, &fi->sorted,
                                                            drop_string_entry);
                break;
            case GV_FIELD_BOOL:
                fi->data.bool_data.count = remove_entries(fi->data.bool_data.entries, fi->data.bool_data.count,
                                                          sizeof(GV_BoolEntry), vector_id, &fi->sorted, NULL);
                break;
        }
    }
    return 0;
}

/** @brief Order int entries by (value, vector_id). */
static int cmp_int_entry(const void *a, const void *b) {
    const GV_IntEntry *x = a, *y = b;
    if (x->value != y->value) return x->value < y->value ? -1 : 1;
    return (x->vector_id > y->vector_id) - (x->vector_id < y->vector_id);
}

/** @brief Order float entries by (value, vector_id). */
static int cmp_float_entry(const void *a, const void *b) {
    const GV_FloatEntry *x = a, *y = b;
    if (x->value != y->value) return x->value < y->value ? -1 : 1;
    return (x->vector_id > y->vector_id) - (x->vector_id < y->vector_id);
}

/** @brief Order string entries by (value, vector_id). */
static int cmp_string_entry(const void *a, const void *b) {
    const GV_StringEntry *x = a, *y = b;
    int c = strcmp(x->value, y->value);
    if (c != 0) return c;
    return (x->vector_id > y->vector_id) - (x->vector_id < y->vector_id);
}

/** @brief Order bool entries by (value, vector_id). */
static int cmp_bool_entry(const void *a, const void *b) {
    const GV_BoolEntry *x = a, *y = b;
    if (x->value != y->value) return x->value < y->value ? -1 : 1;
    return (x->vector_id > y->vector_id) - (x->vector_id < y->vector_id);
}

/** @brief Sort the appended tail of @p entries and merge it into the sorted prefix of @p sorted entries. */
static void merge_tail(void *entries, size_t count, size_t sorted, size_t esz,
                       int (*cmp)(const void *, const void *)) {
    char *base = (char *)entries;
    qsort(base + sorted * esz, count - sorted, esz, cmp);
    if (sorted == 0 || cmp(base + (sorted - 1) * esz, base + sorted * esz) <= 0) return;

    char *tmp = (char *)gv_alloc(count * esz);
    if (tmp == NULL) {
        qsort(base, count, esz, cmp);
        return;
    }
    size_t i = 0, j = sorted, k = 0;
    while (i < sorted && j < count) {
        if (cmp(base + i * esz, base + j * esz) <= 0) memcpy(tmp + esz * k++, base + esz * i++, esz);
        else memcpy(tmp + esz * k++, base + esz * j++, esz);
    }
    memcpy(tmp + k * esz, base + i * esz, (sorted - i) * esz);
    k += sorted - i;
    memcpy(tmp + k * esz, base + j * esz, (count - j) * esz);
    memcpy(base, tmp, count * esz);
    gv_free(tmp);
}

/** @brief Make @p fi's entries fully sorted before a query; safe for concurrent readers. */
static void settle_field(const GV_PayloadIndex *idx, const GV_FieldIndex *cfi) {
    GV_FieldIndex *fi = (GV_FieldIndex *)cfi;
    void *entries = NULL;
    size_t count = 0, esz = 0;
    int (*cmp)(const void *, const void *) = NULL;
    switch (fi->schema.type) {
        case GV_FIELD_INT:
            entries = fi->data.int_data.entries; count = fi->data.int_data.count;
            esz = sizeof(GV_IntEntry); cmp = cmp_int_entry;
            break;
        case GV_FIELD_FLOAT:
            entries = fi->data.float_data.entries; count = fi->data.float_data.count;
            esz = sizeof(GV_FloatEntry); cmp = cmp_float_entry;
            break;
        case GV_FIELD_STRING:
            entries = fi->data.string_data.entries; count = fi->data.string_data.count;
            esz = sizeof(GV_StringEntry); cmp = cmp_string_entry;
            break;
        case GV_FIELD_BOOL:
            entries = fi->data.bool_data.entries; count = fi->data.bool_data.count;
            esz = sizeof(GV_BoolEntry); cmp = cmp_bool_entry;
            break;
    }
    if (__atomic_load_n(&fi->sorted, __ATOMIC_ACQUIRE) == count) return;

    pthread_mutex_t *lock = (pthread_mutex_t *)&idx->sort_lock;
    pthread_mutex_lock(lock);
    if (fi->sorted != count) {
        merge_tail(entries, count, fi->sorted, esz, cmp);
        __atomic_store_n(&fi->sorted, count, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(lock);
}

static int query_int(const GV_FieldIndex *fi, const GV_PayloadQuery *q,
                         size_t *result_ids, size_t max_results) {
    const GV_IntEntry *entries = fi->data.int_data.entries;
    size_t count = fi->data.int_data.count;
    int64_t val = q->value.int_val;
    size_t n = 0;

    switch (q->op) {
        case GV_PAYLOAD_OP_EQ: {
            size_t lo = int_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && entries[i].value == val && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_NE: {
            for (size_t i = 0; i < count && n < max_results; i++) {
                if (entries[i].value != val) {
                    result_ids[n++] = entries[i].vector_id;
                }
            }
            break;
        }
        case GV_PAYLOAD_OP_GT: {
            size_t lo = int_upper_bound(entries, count, val);
            for (size_t i = lo; i < count && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_GE: {
            size_t lo = int_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_LT: {
            size_t hi = int_lower_bound(entries, count, val);
            for (size_t i = 0; i < hi && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_LE: {
            size_t hi = int_upper_bound(entries, count, val);
            for (size_t i = 0; i < hi && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_CONTAINS:
        case GV_PAYLOAD_OP_PREFIX:
            /* Not applicable for int fields */
            return -1;
    }
    return (int)n;
}

static int query_float(const GV_FieldIndex *fi, const GV_PayloadQuery *q,
                           size_t *result_ids, size_t max_results) {
    const GV_FloatEntry *entries = fi->data.float_data.entries;
    size_t count = fi->data.float_data.count;
    double val = q->value.float_val;
    size_t n = 0;

    switch (q->op) {
        case GV_PAYLOAD_OP_EQ: {
            /* Exact float comparison: scan the range around the target */
            size_t lo = float_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && entries[i].value == val && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_NE: {
            for (size_t i = 0; i < count && n < max_results; i++) {
                if (entries[i].value != val) {
                    result_ids[n++] = entries[i].vector_id;
                }
            }
            break;
        }
        case GV_PAYLOAD_OP_GT: {
            size_t lo = float_upper_bound(entries, count, val);
            for (size_t i = lo; i < count && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_GE: {
            size_t lo = float_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_LT: {
            size_t hi = float_lower_bound(entries, count, val);
            for (size_t i = 0; i < hi && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_LE: {
            size_t hi = float_upper_bound(entries, count, val);
            for (size_t i = 0; i < hi && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_CONTAINS:
        case GV_PAYLOAD_OP_PREFIX:
            return -1;
    }
    return (int)n;
}

static int query_string(const GV_FieldIndex *fi, const GV_PayloadQuery *q,
                            size_t *result_ids, size_t max_results) {
    const GV_StringEntry *entries = fi->data.string_data.entries;
    size_t count = fi->data.string_data.count;
    const char *val = q->value.string_val;
    size_t n = 0;

    if (val == NULL) return -1;

    switch (q->op) {
        case GV_PAYLOAD_OP_EQ: {
            size_t lo = string_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && strcmp(entries[i].value, val) == 0 && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_NE: {
            for (size_t i = 0; i < count && n < max_results; i++) {
                if (strcmp(entries[i].value, val) != 0) {
                    result_ids[n++] = entries[i].vector_id;
                }
            }
            break;
        }
        case GV_PAYLOAD_OP_GT: {
            /* Find first entry strictly greater than val */
            size_t lo = string_lower_bound(entries, count, val);
            /* Skip entries equal to val */
            while (lo < count && strcmp(entries[lo].value, val) == 0) {
                lo++;
            }
            for (size_t i = lo; i < count && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_GE: {
            size_t lo = string_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_LT: {
            size_t hi = string_lower_bound(entries, count, val);
            for (size_t i = 0; i < hi && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_LE: {
            size_t hi = string_lower_bound(entries, count, val);
            /* Include entries equal to val */
            while (hi < count && strcmp(entries[hi].value, val) == 0) {
                hi++;
            }
            for (size_t i = 0; i < hi && n < max_results; i++) {
                result_ids[n++] = entries[i].vector_id;
            }
            break;
        }
        case GV_PAYLOAD_OP_CONTAINS: {
            /* Linear scan for substring match */
            for (size_t i = 0; i < count && n < max_results; i++) {
                if (strstr(entries[i].value, val) != NULL) {
                    result_ids[n++] = entries[i].vector_id;
                }
            }
            break;
        }
        case GV_PAYLOAD_OP_PREFIX: {
            /* Binary search to lower bound of prefix, then scan forward */
            size_t prefix_len = strlen(val);
            size_t lo = string_lower_bound(entries, count, val);
            for (size_t i = lo; i < count && n < max_results; i++) {
                if (strncmp(entries[i].value, val, prefix_len) == 0) {
                    result_ids[n++] = entries[i].vector_id;
                } else {
                    /* Since sorted, once prefix no longer matches we are done */
                    break;
                }
            }
            break;
        }
    }
    return (int)n;
}

static int query_bool(const GV_FieldIndex *fi, const GV_PayloadQuery *q,
                          size_t *result_ids, size_t max_results) {
    const GV_BoolEntry *entries = fi->data.bool_data.entries;
    size_t count = fi->data.bool_data.count;
    int val = q->value.bool_val ? 1 : 0;
    size_t n = 0;

    switch (q->op) {
        case GV_PAYLOAD_OP_EQ: {
            for (size_t i = 0; i < count && n < max_results; i++) {
                if (entries[i].value == val) {
                    result_ids[n++] = entries[i].vector_id;
                }
            }
            break;
        }
        case GV_PAYLOAD_OP_NE: {
            for (size_t i = 0; i < count && n < max_results; i++) {
                if (entries[i].value != val) {
                    result_ids[n++] = entries[i].vector_id;
                }
            }
            break;
        }
        default:
            /* GT, GE, LT, LE, CONTAINS, PREFIX not meaningful for bool */
            return -1;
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
    if (fi->schema.type != query->field_type) {
        return -1;
    }
    settle_field(idx, fi);

    switch (fi->schema.type) {
        case GV_FIELD_INT:
            return query_int(fi, query, result_ids, max_results);
        case GV_FIELD_FLOAT:
            return query_float(fi, query, result_ids, max_results);
        case GV_FIELD_STRING:
            return query_string(fi, query, result_ids, max_results);
        case GV_FIELD_BOOL:
            return query_bool(fi, query, result_ids, max_results);
    }
    return -1;
}

/** @brief Run @p q uncapped into a new sorted id array; returns the match count or -1. */
static int query_all_sorted(const GV_PayloadIndex *idx, const GV_PayloadQuery *q, size_t **out) {
    *out = NULL;
    if (q->field_name == NULL) return -1;
    const GV_FieldIndex *fi = find_field(idx, q->field_name);
    if (fi == NULL) return -1;
    size_t cap = 1;
    switch (fi->schema.type) {
        case GV_FIELD_INT:    cap += fi->data.int_data.count; break;
        case GV_FIELD_FLOAT:  cap += fi->data.float_data.count; break;
        case GV_FIELD_STRING: cap += fi->data.string_data.count; break;
        case GV_FIELD_BOOL:   cap += fi->data.bool_data.count; break;
    }
    size_t *ids = (size_t *)gv_alloc(cap * sizeof(size_t));
    if (ids == NULL) return -1;
    int n = payload_index_query(idx, q, ids, cap);
    if (n < 0) {
        gv_free(ids);
        return -1;
    }
    qsort(ids, (size_t)n, sizeof(size_t), compare_size_t);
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
    for (size_t i = 0; i < idx->field_count; i++) {
        const GV_FieldIndex *fi = &idx->fields[i];
        switch (fi->schema.type) {
            case GV_FIELD_INT:
                total += fi->data.int_data.count;
                break;
            case GV_FIELD_FLOAT:
                total += fi->data.float_data.count;
                break;
            case GV_FIELD_STRING:
                total += fi->data.string_data.count;
                break;
            case GV_FIELD_BOOL:
                total += fi->data.bool_data.count;
                break;
        }
    }
    return total;
}
