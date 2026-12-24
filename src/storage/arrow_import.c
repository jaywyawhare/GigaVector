#include "storage/arrow_import.h"
#include "storage/db_internal.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/numfmt.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARROW_CHUNK 1024

/** One column at a fixed row origin: row r of the batch is element base + r. */
typedef struct {
    const char *name;
    const char *format;
    const struct ArrowArray *a;
    int64_t base;
    const char *dict_format;    /**< Value format when dictionary encoded. */
} ArrowCol;

/** Growable text of one chunk; cells are kept as offsets until the buffer stops moving. */
typedef struct {
    char *buf;
    size_t len, cap;
} ArrowText;

/** @brief 1 when element @p i of @p a is not null. */
static int arrow_valid(const struct ArrowArray *a, int64_t i) {
    if (a->n_buffers < 1 || a->null_count == 0 || a->buffers[0] == NULL) return 1;
    return (((const uint8_t *)a->buffers[0])[i >> 3] >> (i & 7)) & 1;
}

/** @brief 1 when @p f is a string, integer, float, boolean or null format. */
static int arrow_scalar(const char *f) {
    return (f[0] != '\0' && f[1] == '\0' && strchr("cCsSiIlLfgbnuU", f[0]) != NULL) || strcmp(f, "vu") == 0;
}

/** @brief Buffers an element of format @p f needs. */
static int64_t arrow_buffers(const char *f) {
    return f[0] == 'n' ? 0 : f[0] == 'u' || f[0] == 'U' ? 3 : 2;
}

/** @brief 1 when @p a carries the buffers its format needs; empty arrays may leave them NULL. */
static int arrow_has_buffers(const struct ArrowArray *a, const char *f) {
    int64_t need = arrow_buffers(f);
    if (a->n_buffers < need || a->length < 0 || a->offset < 0) return 0;
    return need < 2 || a->length == 0 || a->buffers[1] != NULL;
}

/** @brief Integer element @p i of format @p f; *@p big is set when an unsigned value exceeds int64. */
static int64_t arrow_int(const struct ArrowArray *a, char f, int64_t i, int *big) {
    const void *p = a->buffers[1];
    switch (f) {
        case 'c': return ((const int8_t *)p)[i];
        case 'C': return ((const uint8_t *)p)[i];
        case 's': return ((const int16_t *)p)[i];
        case 'S': return ((const uint16_t *)p)[i];
        case 'i': return ((const int32_t *)p)[i];
        case 'I': return ((const uint32_t *)p)[i];
        case 'l': return ((const int64_t *)p)[i];
        default: {
            uint64_t u = ((const uint64_t *)p)[i];
            *big = u > INT64_MAX;
            return (int64_t)u;
        }
    }
}

/** @brief Append @p n bytes and a NUL; -1 on allocation failure or an embedded NUL. */
static int text_put(ArrowText *t, const char *s, size_t n) {
    if (n > 0 && memchr(s, '\0', n) != NULL) return -1;
    if (n >= SIZE_MAX - t->len) return -1;
    if (t->len + n + 1 > t->cap) {
        size_t cap = t->cap ? t->cap : 65536;
        while (cap < t->len + n + 1) {
            if (cap > SIZE_MAX / 2) return -1;
            cap *= 2;
        }
        char *grown = (char *)gv_realloc(t->buf, cap);
        if (grown == NULL) return -1;
        t->buf = grown;
        t->cap = cap;
    }
    if (n > 0) memcpy(t->buf + t->len, s, n);
    t->buf[t->len + n] = '\0';
    t->len += n + 1;
    return 0;
}

/** @brief Append the string at @p i of a utf8, large utf8 or utf8 view array. */
static int text_put_string(ArrowText *t, const struct ArrowArray *a, const char *f, int64_t i) {
    if (f[0] == 'v') {
        const uint8_t *view = (const uint8_t *)a->buffers[1] + i * 16;
        int32_t len, buffer, at;
        memcpy(&len, view, 4);
        if (len < 0) return -1;
        if (len <= 12) return text_put(t, (const char *)view + 4, (size_t)len);
        memcpy(&buffer, view + 8, 4);
        memcpy(&at, view + 12, 4);
        if (buffer < 0 || at < 0 || (int64_t)buffer + 3 >= a->n_buffers) return -1;
        return text_put(t, (const char *)a->buffers[2 + buffer] + at, (size_t)len);
    }
    int64_t from, to;
    if (f[0] == 'u') {
        from = ((const int32_t *)a->buffers[1])[i];
        to = ((const int32_t *)a->buffers[1])[i + 1];
    } else {
        from = ((const int64_t *)a->buffers[1])[i];
        to = ((const int64_t *)a->buffers[1])[i + 1];
    }
    if (from < 0 || to < from || (to > from && a->buffers[2] == NULL)) return -1;
    return text_put(t, (const char *)a->buffers[2] + from, (size_t)(to - from));
}

/** @brief Append row @p r of @p c as text. @return 1 when written, 0 when null, -1 when it cannot be stored. */
static int text_put_cell(ArrowText *t, const ArrowCol *c, int64_t r) {
    const struct ArrowArray *a = c->a;
    const char *f = c->format;
    int64_t i = c->base + r;
    int big = 0;
    if (f[0] == 'n' || !arrow_valid(a, i)) return 0;
    if (c->dict_format != NULL) {
        int64_t key = arrow_int(a, f[0], i, &big);
        a = a->dictionary;
        f = c->dict_format;
        if (big || key < 0 || key >= a->length) return -1;
        i = key + a->offset;
        if (f[0] == 'n' || !arrow_valid(a, i)) return 0;
    }
    char num[40];
    switch (f[0]) {
        case 'u': case 'U': case 'v':
            return text_put_string(t, a, f, i) == 0 ? 1 : -1;
        case 'b': {
            int on = (((const uint8_t *)a->buffers[1])[i >> 3] >> (i & 7)) & 1;
            return text_put(t, on ? "true" : "false", on ? 4 : 5) == 0 ? 1 : -1;
        }
        case 'f':
            gv_fmt_float_short(num, sizeof(num), ((const float *)a->buffers[1])[i]);
            break;
        case 'g':
            gv_fmt_double_short(num, sizeof(num), ((const double *)a->buffers[1])[i]);
            break;
        default: {
            int64_t v = arrow_int(a, f[0], i, &big);
            if (big) snprintf(num, sizeof(num), "%" PRIu64, (uint64_t)v);
            else snprintf(num, sizeof(num), "%" PRId64, v);
        }
    }
    return text_put(t, num, strlen(num)) == 0 ? 1 : -1;
}

/** The vector column: a list array over float32 or float64 values. */
typedef struct {
    const struct ArrowArray *list, *values;
    int64_t base;
    char kind;      /**< 'w' fixed size, 'l' or 'L' with 32- or 64-bit offsets. */
    char item;      /**< 'f' or 'g'. */
} ArrowVectors;

/** @brief Floats of row @p r, in place when they are float32, else converted into @p tmp; NULL when null or of another length. */
static const float *arrow_vector(const ArrowVectors *v, int64_t r, size_t dim, float *tmp) {
    int64_t i = v->base + r, at, n = (int64_t)dim;
    if (!arrow_valid(v->list, i)) return NULL;
    if (v->kind == 'w') {
        at = i * n;
    } else if (v->kind == 'l') {
        at = ((const int32_t *)v->list->buffers[1])[i];
        n = ((const int32_t *)v->list->buffers[1])[i + 1] - at;
    } else {
        at = ((const int64_t *)v->list->buffers[1])[i];
        n = ((const int64_t *)v->list->buffers[1])[i + 1] - at;
    }
    if (n != (int64_t)dim || at < 0 || at > v->values->length - n) return NULL;
    at += v->values->offset;
    if (v->values->null_count != 0 && v->values->n_buffers > 0 && v->values->buffers[0] != NULL) {
        for (int64_t d = 0; d < n; d++) {
            if (!arrow_valid(v->values, at + d)) return NULL;
        }
    }
    if (v->item == 'f') return (const float *)v->values->buffers[1] + at;
    const double *src = (const double *)v->values->buffers[1] + at;
    for (size_t d = 0; d < dim; d++) tmp[d] = (float)src[d];
    return tmp;
}

/** @brief Check the vector column and set @p v up for rows starting at @p base; -1 with the reason logged. */
static int arrow_open_vectors(const struct ArrowSchema *s, const struct ArrowArray *a, int64_t base, size_t dim,
                              ArrowVectors *v) {
    const char *f = s->format;
    char *end = NULL;
    v->kind = f[0] == '+' ? f[1] : '\0';
    if (v->kind == 'w' && f[2] == ':' && strtoll(f + 3, &end, 10) != (long long)dim) {
        GV_LOG_ERROR("arrow import: column '%s' holds vectors of %s values, the database has dimension %zu",
                     s->name, f + 3, dim);
        return -1;
    }
    if ((v->kind != 'w' && v->kind != 'l' && v->kind != 'L') || s->n_children != 1 || a->n_children != 1 ||
        (strcmp(s->children[0]->format, "f") != 0 && strcmp(s->children[0]->format, "g") != 0)) {
        GV_LOG_ERROR("arrow import: column '%s' is not a list of float32 or float64 (format %s)", s->name, f);
        return -1;
    }
    v->list = a;
    v->values = a->children[0];
    v->base = base;
    v->item = s->children[0]->format[0];
    if (!arrow_has_buffers(v->values, s->children[0]->format) ||
        (v->kind != 'w' && (a->n_buffers < 2 || (a->length > 0 && a->buffers[1] == NULL)))) {
        GV_LOG_ERROR("arrow import: column '%s' has no data buffers", s->name);
        return -1;
    }
    return 0;
}

/** @brief Check a scalar column and set @p c up for rows starting at @p base; -1 with the reason logged. */
static int arrow_open_column(const struct ArrowSchema *s, const struct ArrowArray *a, int64_t base, ArrowCol *c) {
    c->name = s->name;
    c->format = s->format;
    c->a = a;
    c->base = base;
    c->dict_format = s->dictionary != NULL ? s->dictionary->format : NULL;
    int ok = arrow_scalar(c->format) && arrow_has_buffers(a, c->format);
    if (ok && c->dict_format != NULL) {
        ok = strchr("cCsSiIlL", c->format[0]) != NULL && s->dictionary->dictionary == NULL && a->dictionary != NULL &&
             arrow_scalar(c->dict_format) && arrow_has_buffers(a->dictionary, c->dict_format);
    }
    if (!ok) {
        GV_LOG_ERROR("arrow import: column '%s' has type '%s'; metadata takes strings, integers, floats and booleans, "
                     "so cast or drop it", c->name, c->dict_format ? c->dict_format : c->format);
    }
    return ok ? 0 : -1;
}

/** Everything one call works with. */
typedef struct {
    GV_Database *db;
    size_t dim;
    ArrowVectors vec;
    ArrowCol *cols;         /**< Metadata columns, then the id column when there is one. */
    size_t ncols;
    int has_id;
    ArrowText text;
    float *tmp;
    GV_BatchItem *items;
    size_t *cells;          /**< Per row: offset + 1 of its id and values, 0 when absent. */
    const char **keys, **vals, **ids;
} ArrowBatch;

/** @brief Render rows [@p from, @p from + @p n) and hand them to the insert. @return Rows added, or -1. */
static int arrow_add_chunk(ArrowBatch *b, int64_t from, size_t n, GV_IdMode mode, size_t *slots, int *status) {
    size_t width = b->ncols + (size_t)b->has_id;
    b->text.len = 0;
    for (size_t r = 0; r < n; r++) {
        GV_BatchItem *it = &b->items[r];
        it->data = arrow_vector(&b->vec, from + (int64_t)r, b->dim, b->tmp != NULL ? b->tmp + r * b->dim : NULL);
        it->dimension = b->dim;
        for (size_t c = 0; c < width; c++) {
            size_t at = b->text.len;
            int got = text_put_cell(&b->text, &b->cols[c], from + (int64_t)r);
            b->cells[r * width + c] = got > 0 ? at + 1 : 0;
            if (got < 0) it->data = NULL;
        }
    }
    for (size_t r = 0; r < n; r++) {
        GV_BatchItem *it = &b->items[r];
        const size_t *cell = b->cells + r * width;
        it->keys = b->keys + r * b->ncols;
        it->values = b->vals + r * b->ncols;
        it->n_meta = 0;
        for (size_t c = 0; c < b->ncols; c++) {
            if (cell[c] == 0) continue;
            b->keys[r * b->ncols + it->n_meta] = b->cols[c].name;
            b->vals[r * b->ncols + it->n_meta++] = b->text.buf + cell[c] - 1;
        }
        if (b->has_id) b->ids[r] = cell[b->ncols] != 0 ? b->text.buf + cell[b->ncols] - 1 : NULL;
    }
    return b->has_id ? db_add_vectors_by_id(b->db, b->items, b->ids, mode, n, slots, status)
                     : db_add_vectors_ex(b->db, b->items, n, slots, status);
}

/** @brief 1 when the batch has a column of this name. */
static int arrow_has_column(const struct ArrowSchema *schema, const char *name) {
    for (int64_t i = 0; i < schema->n_children; i++) {
        if (strcmp(schema->children[i]->name ? schema->children[i]->name : "", name) == 0) return 1;
    }
    return 0;
}

/** @brief Sort the columns of the batch into vector, id and metadata; -1 with the reason logged. */
static int arrow_open_batch(ArrowBatch *b, const struct ArrowSchema *schema, const struct ArrowArray *batch,
                            const char *vector_column, const char *id_column) {
    const struct ArrowSchema *id = NULL;
    const struct ArrowArray *id_array = NULL;
    int has_vector = arrow_has_column(schema, vector_column);
    if (!has_vector || (id_column != NULL && !arrow_has_column(schema, id_column))) {
        GV_LOG_ERROR("arrow import: no column '%s'", has_vector ? id_column : vector_column);
        return -1;
    }
    has_vector = 0;
    for (int64_t i = 0; i < schema->n_children; i++) {
        const struct ArrowSchema *s = schema->children[i];
        const struct ArrowArray *a = batch->children[i];
        const char *name = s->name ? s->name : "";
        int64_t base = a->offset + batch->offset;
        if (a->length < batch->offset + batch->length) {
            GV_LOG_ERROR("arrow import: column '%s' is shorter than the batch", name);
            return -1;
        }
        if (!has_vector && strcmp(name, vector_column) == 0) {
            if (arrow_open_vectors(s, a, base, b->dim, &b->vec) != 0) return -1;
            has_vector = 1;
        } else if (id == NULL && id_column != NULL && strcmp(name, id_column) == 0) {
            id = s;
            id_array = a;
        } else if (name[0] == '\0' || arrow_open_column(s, a, base, &b->cols[b->ncols++]) != 0) {
            if (name[0] == '\0') GV_LOG_ERROR("arrow import: a metadata column has no name");
            return -1;
        }
    }
    b->has_id = id != NULL;
    return id == NULL ? 0 : arrow_open_column(id, id_array, id_array->offset + batch->offset, &b->cols[b->ncols]);
}

int64_t db_add_arrow(GV_Database *db, const struct ArrowSchema *schema, const struct ArrowArray *batch,
                     const char *vector_column, const char *id_column, GV_IdMode mode,
                     size_t *out_indices, int *out_status) {
    if (db == NULL || schema == NULL || batch == NULL || vector_column == NULL) return -1;
    if (schema->format == NULL || strcmp(schema->format, "+s") != 0 || schema->n_children != batch->n_children ||
        batch->length < 0 || batch->offset < 0) {
        GV_LOG_ERROR("arrow import: expected a record batch");
        return -1;
    }
    if (batch->length == 0) return 0;
    ArrowBatch b;
    memset(&b, 0, sizeof(b));
    b.db = db;
    b.dim = database_dimension(db);
    int64_t added = -1;
    size_t width = (size_t)schema->n_children;
    b.cols = (ArrowCol *)gv_calloc(width, sizeof(*b.cols));
    if (b.cols == NULL || arrow_open_batch(&b, schema, batch, vector_column, id_column) != 0) goto done;
    b.tmp = b.vec.item == 'g' ? (float *)gv_alloc(ARROW_CHUNK * b.dim * sizeof(float)) : NULL;
    b.items = (GV_BatchItem *)gv_alloc(ARROW_CHUNK * sizeof(*b.items));
    b.cells = (size_t *)gv_alloc(ARROW_CHUNK * width * sizeof(*b.cells));
    b.keys = (const char **)gv_alloc(ARROW_CHUNK * width * sizeof(char *));
    b.vals = (const char **)gv_alloc(ARROW_CHUNK * width * sizeof(char *));
    b.ids = (const char **)gv_alloc(ARROW_CHUNK * sizeof(char *));
    if ((b.vec.item == 'g' && b.tmp == NULL) || !b.items || !b.cells || !b.keys || !b.vals || !b.ids) goto done;

    db_wal_batch_begin();
    db_link_hold();
    added = 0;
    for (int64_t from = 0; from < batch->length; from += ARROW_CHUNK) {
        size_t n = batch->length - from < ARROW_CHUNK ? (size_t)(batch->length - from) : ARROW_CHUNK;
        int rc = arrow_add_chunk(&b, from, n, mode, out_indices ? out_indices + from : NULL,
                                 out_status ? out_status + from : NULL);
        if (rc < 0) {
            added = -1;
            break;
        }
        added += rc;
    }
    db_link_release();
    if (db_wal_batch_end() != 0) added = -1;
done:
    gv_free(b.cols);
    gv_free(b.text.buf);
    gv_free(b.tmp);
    gv_free(b.items);
    gv_free(b.cells);
    gv_free((void *)b.keys);
    gv_free((void *)b.vals);
    gv_free((void *)b.ids);
    return added;
}
