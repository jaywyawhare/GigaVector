#define _GNU_SOURCE
#include "storage/bulk_import.h"
#include "storage/db_internal.h"
#include "features/json.h"
#include "core/memory.h"
#include "core/compat.h"
#include "core/numfmt.h"
#include "core/utils.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GV_IMPORT_CHUNK 256

/** Parsed rows waiting to be inserted together. */
typedef struct {
    GV_Database *db;
    float *rows;
    size_t n;
    GV_BatchItem items[GV_IMPORT_CHUNK];
    const char *ids[GV_IMPORT_CHUNK];
    GV_ImportReport rep;
} ImportChunk;

/** @brief Read the next line without its line end; 0 at the end of the file. */
static int import_next_line(FILE *fp, char **line, size_t *cap, ssize_t *len) {
    *len = getline(line, cap, fp);
    if (*len == -1) return 0;
    while (*len > 0 && ((*line)[*len - 1] == '\n' || (*line)[*len - 1] == '\r')) (*line)[--*len] = '\0';
    return 1;
}

/** @brief Open @p path and start a chunk for @p db; the file, or NULL. */
static FILE *import_start(ImportChunk *c, GV_Database *db, const char *path) {
    memset(c, 0, sizeof(*c));
    c->db = db;
    FILE *fp = fopen(path, "r");
    if (fp == NULL) return NULL;
    c->rows = (float *)gv_alloc(GV_IMPORT_CHUNK * db->dimension * sizeof(float));
    if (c->rows == NULL) {
        fclose(fp);
        return NULL;
    }
    db_wal_batch_begin();
    db_link_hold();
    return fp;
}

/** @brief Queue the parsed row at the end of the chunk. */
static void import_queue(ImportChunk *c, const char *id, const char *const *keys, const char *const *vals, size_t n_meta) {
    c->items[c->n] = (GV_BatchItem){ .data = c->rows + c->n * c->db->dimension, .dimension = c->db->dimension,
                                     .keys = keys, .values = vals, .n_meta = n_meta };
    c->ids[c->n++] = id;
}

/** @brief Insert the queued rows and count successes and refusals. */
static void import_flush(ImportChunk *c) {
    int status[GV_IMPORT_CHUNK];
    for (size_t i = 0; i < c->n; i++) status[i] = GV_BATCH_EINSERT;
    (void)db_add_vectors_by_id(c->db, c->items, c->ids, GV_ID_UPSERT, c->n, NULL, status);
    for (size_t i = 0; i < c->n; i++) {
        if (status[i] == GV_BATCH_OK) c->rep.imported++;
        else c->rep.errors++;
    }
    c->n = 0;
}

/** @brief Free what an import used, close its log batch and report; 0, or -1 when reading or logging failed. */
static int import_finish(ImportChunk *c, FILE *fp, char *line, GV_ImportReport *out) {
    int rc = ferror(fp) ? -1 : 0;
    gv_libc_free(line);
    gv_free(c->rows);
    fclose(fp);
    db_link_release();
    if (db_wal_batch_end() != 0) rc = -1;
    if (out) *out = c->rep;
    return rc;
}

/** @brief Insert the queued CSV rows and free their ids. */
static void csv_flush(ImportChunk *c, char **ids) {
    size_t n = c->n;
    import_flush(c);
    for (size_t i = 0; i < n; i++) gv_free(ids[i]);
}

int db_import_csv(GV_Database *db, const char *path, char delimiter,
                  int has_header, int id_column, GV_ImportReport *out) {
    if (!db || !path) return -1;
    if (delimiter == 0) delimiter = ',';
    size_t dim = db->dimension;

    ImportChunk c;
    FILE *fp = import_start(&c, db, path);
    if (!fp) return -1;
    char *ids[GV_IMPORT_CHUNK];

    char *line = NULL; size_t cap = 0; ssize_t len;
    int first = 1;
    while (import_next_line(fp, &line, &cap, &len)) {
        if (first && has_header) { first = 0; continue; }
        first = 0;
        if (len == 0 || line[0] == '#') { c.rep.skipped++; continue; }

        size_t vi = 0; int col = 0; int ok = 1;
        char *id = NULL;
        char *p = line;
        float *vec = c.rows + c.n * dim;
        while (p && ok) {
            char *sep = strchr(p, delimiter);
            if (sep) *sep = '\0';
            if (col == id_column) {
                id = p;
            } else {
                if (vi >= dim) { ok = 0; break; }
                char *end = NULL;
                float f = gv_strtof_c(p, &end);
                while (*end == ' ' || *end == '\t') end++;
                if (end == p || *end != '\0') { ok = 0; break; }
                vec[vi++] = f;
            }
            col++;
            p = sep ? sep + 1 : NULL;
        }
        if (!ok || vi != dim) { c.rep.errors++; continue; }

        ids[c.n] = id ? gv_dup_cstr(id) : NULL;
        if (id && !ids[c.n]) { c.rep.errors++; continue; }
        import_queue(&c, ids[c.n], NULL, NULL, 0);
        if (c.n == GV_IMPORT_CHUNK) csv_flush(&c, ids);
    }
    csv_flush(&c, ids);
    return import_finish(&c, fp, line, out);
}

/** @brief Text form of a JSON scalar or tree for a metadata value; *@p owned is set when the caller frees it. */
static const char *json_value_text(const GV_JsonValue *v, char num[32], char **owned) {
    *owned = NULL;
    if (gv_json_is_string(v)) return gv_json_get_string(v);
    if (gv_json_is_number(v) && !v->data.num.is_integer) {
        gv_fmt_double_short(num, 32, v->data.number);
        return num;
    }
    return *owned = gv_json_stringify(v, false);
}

/** Metadata pairs of one JSONL row; values point into the row, at @p nums or at @p owned text. */
typedef struct {
    const char **keys, **vals;
    char (*nums)[32];
    char **owned;
    size_t n;
} JsonlMeta;

/** @brief Free what jsonl_meta_read allocated. */
static void jsonl_meta_free(JsonlMeta *m) {
    for (size_t i = 0; m->owned != NULL && i < m->n; i++) gv_free(m->owned[i]);
    gv_free((void *)m->keys);
    gv_free((void *)m->vals);
    gv_free(m->nums);
    gv_free(m->owned);
}

/** @brief Collect the pairs of @p meta, null values left out. @return 0, or -1 when it is no object or memory ran out. */
static int jsonl_meta_read(const GV_JsonValue *meta, JsonlMeta *m) {
    memset(m, 0, sizeof(*m));
    if (meta == NULL || gv_json_is_null(meta)) return 0;
    if (!gv_json_is_object(meta)) return -1;
    size_t n = gv_json_object_length(meta);
    if (n == 0) return 0;
    m->keys = (const char **)gv_calloc(n, sizeof(char *));
    m->vals = (const char **)gv_calloc(n, sizeof(char *));
    m->nums = (char (*)[32])gv_calloc(n, sizeof(*m->nums));
    m->owned = (char **)gv_calloc(n, sizeof(char *));
    if (!m->keys || !m->vals || !m->nums || !m->owned) return -1;
    for (size_t i = 0; i < n; i++) {
        const GV_JsonValue *v = gv_json_object_value_at(meta, i);
        if (gv_json_is_null(v)) continue;
        m->keys[m->n] = gv_json_object_key_at(meta, i);
        m->vals[m->n] = json_value_text(v, m->nums[m->n], &m->owned[m->n]);
        if (m->vals[m->n++] == NULL) return -1;
    }
    return 0;
}

/** @brief Id of a row: its "id" as text, else the "chunk_id" an exported row carries. @return 0, or -1 when unusable. */
static int jsonl_row_id(const GV_JsonValue *root, const JsonlMeta *m, char num[32], const char **id) {
    const GV_JsonValue *v = gv_json_object_get(root, "id");
    *id = NULL;
    if (v != NULL && !gv_json_is_null(v)) {
        if (gv_json_is_string(v)) *id = gv_json_get_string(v);
        else if (gv_json_is_number(v) && v->data.num.is_integer) {
            snprintf(num, 32, "%" PRId64, v->data.num.integer);
            *id = num;
        }
        return *id != NULL && **id != '\0' ? 0 : -1;
    }
    for (size_t i = 0; i < m->n; i++) {
        if (strcmp(m->keys[i], GV_ID_META_KEY) == 0 && m->vals[i][0] != '\0') *id = m->vals[i];
    }
    return 0;
}

/** One parsed JSONL row held until its chunk is inserted. */
typedef struct {
    GV_JsonValue *root;
    JsonlMeta meta;
    char id_num[32];
} JsonlRow;

/** @brief Free what a JSONL row holds. */
static void jsonl_row_free(JsonlRow *row) {
    jsonl_meta_free(&row->meta);
    gv_json_free(row->root);
}

/** @brief Parse @p line into @p row and queue it. @return 0, or -1 when the row is malformed. */
static int jsonl_queue_row(ImportChunk *c, const char *line, JsonlRow *row) {
    size_t dim = c->db->dimension;
    float *vec = c->rows + c->n * dim;
    const char *id = NULL;
    memset(row, 0, sizeof(*row));
    row->root = gv_json_parse(line, NULL);
    const GV_JsonValue *arr = gv_json_object_get(row->root, "vector");
    int rc = gv_json_is_object(row->root) && gv_json_is_array(arr) && gv_json_array_length(arr) == dim ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < dim; i++) {
        double d = 0.0;
        if (gv_json_get_number(gv_json_array_get(arr, i), &d) != GV_JSON_OK) rc = -1;
        vec[i] = (float)d;
    }
    if (rc == 0) rc = jsonl_meta_read(gv_json_object_get(row->root, "metadata"), &row->meta);
    if (rc == 0) rc = jsonl_row_id(row->root, &row->meta, row->id_num, &id);
    if (rc != 0) {
        jsonl_row_free(row);
        return -1;
    }
    (void)gv_json_object_set(row->root, "vector", gv_json_null());
    import_queue(c, id, row->meta.keys, row->meta.vals, row->meta.n);
    return 0;
}

/** @brief Insert the queued JSONL rows and free them. */
static void jsonl_flush(ImportChunk *c, JsonlRow *rows) {
    size_t n = c->n;
    import_flush(c);
    for (size_t i = 0; i < n; i++) jsonl_row_free(&rows[i]);
}

int db_import_jsonl(GV_Database *db, const char *path, GV_ImportReport *out) {
    if (!db || !path) return -1;
    ImportChunk c;
    FILE *fp = import_start(&c, db, path);
    if (!fp) return -1;
    JsonlRow rows[GV_IMPORT_CHUNK];

    char *line = NULL; size_t cap = 0; ssize_t len;
    while (import_next_line(fp, &line, &cap, &len)) {
        if (len == 0) { c.rep.skipped++; continue; }
        if (jsonl_queue_row(&c, line, &rows[c.n]) != 0) { c.rep.errors++; continue; }
        if (c.n == GV_IMPORT_CHUNK) jsonl_flush(&c, rows);
    }
    jsonl_flush(&c, rows);
    return import_finish(&c, fp, line, out);
}

int db_import_json(GV_Database *db, const char *filepath) {
    GV_ImportReport rep;
    if (db_import_jsonl(db, filepath, &rep) != 0) return -1;
    return rep.imported > INT_MAX ? INT_MAX : (int)rep.imported;
}
