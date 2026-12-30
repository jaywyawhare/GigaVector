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

#define GV_IMPORT_CHUNK 1024

/** @brief Read the next line without its line end; 0 at the end of the file. */
static int import_next_line(FILE *fp, char **line, size_t *cap, ssize_t *len) {
    *len = getline(line, cap, fp);
    if (*len == -1) return 0;
    while (*len > 0 && ((*line)[*len - 1] == '\n' || (*line)[*len - 1] == '\r')) (*line)[--*len] = '\0';
    return 1;
}

/** @brief Free what an import used, close its log batch and report; 0, or -1 when reading or logging failed. */
static int import_finish(FILE *fp, char *line, float *vec, const GV_ImportReport *rep, GV_ImportReport *out) {
    int rc = ferror(fp) ? -1 : 0;
    gv_libc_free(line);
    gv_free(vec);
    fclose(fp);
    db_link_release();
    if (db_wal_batch_end() != 0) rc = -1;
    if (out) *out = *rep;
    return rc;
}

/** @brief Insert @p n parsed rows, counting successes and refusals into @p rep. */
static void import_flush(GV_Database *db, GV_BatchItem *items, const char **ids, int *status, size_t n,
                         GV_ImportReport *rep) {
    if (n == 0) return;
    int any_id = 0;
    for (size_t i = 0; i < n; i++) {
        status[i] = -1;
        if (ids != NULL && ids[i] != NULL) any_id = 1;
    }
    if (any_id) (void)db_add_vectors_by_id(db, items, ids, GV_ID_UPSERT, n, NULL, status);
    else (void)db_add_vectors_ex(db, items, n, NULL, status);
    for (size_t i = 0; i < n; i++) {
        if (status[i] == GV_BATCH_OK) rep->imported++;
        else rep->errors++;
    }
}

int db_import_csv(GV_Database *db, const char *path, char delimiter,
                  int has_header, int id_column, GV_ImportReport *out) {
    GV_ImportReport rep = {0, 0, 0};
    if (!db || !path) return -1;
    if (delimiter == 0) delimiter = ',';
    size_t dim = db->dimension;

    FILE *fp = fopen(path, "r");
    if (!fp) return -1;

    float *vec = (float *)gv_alloc(dim * sizeof(float));
    float *chunk = (float *)gv_alloc(GV_IMPORT_CHUNK * dim * sizeof(float));
    GV_BatchItem *items = (GV_BatchItem *)gv_alloc(GV_IMPORT_CHUNK * sizeof(*items));
    const char **ids = (const char **)gv_calloc(GV_IMPORT_CHUNK, sizeof(char *));
    char **owned = (char **)gv_calloc(GV_IMPORT_CHUNK, sizeof(char *));
    int *status = (int *)gv_alloc(GV_IMPORT_CHUNK * sizeof(int));
    if (!vec || !chunk || !items || !ids || !owned || !status) {
        gv_free(vec); gv_free(chunk); gv_free(items); gv_free((void *)ids); gv_free(owned); gv_free(status);
        fclose(fp);
        return -1;
    }

    char *line = NULL; size_t cap = 0; ssize_t len;
    int first = 1;
    size_t n = 0;
    db_wal_batch_begin();
    db_link_hold();
    while (import_next_line(fp, &line, &cap, &len)) {
        if (first && has_header) { first = 0; continue; }
        first = 0;
        if (len == 0 || line[0] == '#') { rep.skipped++; continue; }

        size_t vi = 0; int col = 0; int ok = 1;
        char *id = NULL;
        char *p = line;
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
        if (!ok || vi != dim) { rep.errors++; continue; }

        memcpy(chunk + n * dim, vec, dim * sizeof(float));
        items[n].data = chunk + n * dim;
        items[n].dimension = dim;
        items[n].keys = NULL;
        items[n].values = NULL;
        items[n].n_meta = 0;
        gv_free(owned[n]);
        owned[n] = (id_column >= 0 && id) ? gv_dup_cstr(id) : NULL;
        ids[n] = owned[n];
        if (id_column >= 0 && id && owned[n] == NULL) {
            rep.errors++;
            continue;
        }
        if (++n == GV_IMPORT_CHUNK) {
            import_flush(db, items, id_column >= 0 ? ids : NULL, status, n, &rep);
            n = 0;
        }
    }
    import_flush(db, items, id_column >= 0 ? ids : NULL, status, n, &rep);
    for (size_t i = 0; i < GV_IMPORT_CHUNK; i++) gv_free(owned[i]);
    gv_free(chunk);
    gv_free(items);
    gv_free((void *)ids);
    gv_free(owned);
    gv_free(status);
    return import_finish(fp, line, vec, &rep, out);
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
    const char *id;
} JsonlHold;

/** @brief Parse one JSONL object into @p hold and @p vec. @return 0, or -1 when the row is malformed. */
static int jsonl_parse_row(GV_Database *db, GV_JsonValue *root, float *vec, JsonlHold *hold) {
    size_t dim = db->dimension;
    const GV_JsonValue *arr = gv_json_object_get(root, "vector");
    if (!gv_json_is_object(root) || !gv_json_is_array(arr) || gv_json_array_length(arr) != dim) return -1;
    for (size_t i = 0; i < dim; i++) {
        double d = 0.0;
        if (gv_json_get_number(gv_json_array_get(arr, i), &d) != GV_JSON_OK) return -1;
        vec[i] = (float)d;
    }
    memset(hold, 0, sizeof(*hold));
    hold->root = root;
    if (jsonl_meta_read(gv_json_object_get(root, "metadata"), &hold->meta) != 0) return -1;
    return jsonl_row_id(root, &hold->meta, hold->id_num, &hold->id);
}

/** @brief Drop the parsed rows of a JSONL chunk. */
static void jsonl_hold_clear(JsonlHold *hold, size_t n) {
    for (size_t i = 0; i < n; i++) {
        jsonl_meta_free(&hold[i].meta);
        gv_json_free(hold[i].root);
        memset(&hold[i], 0, sizeof(hold[i]));
    }
}

int db_import_jsonl(GV_Database *db, const char *path, GV_ImportReport *out) {
    GV_ImportReport rep = {0, 0, 0};
    if (!db || !path) return -1;
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    float *vec = (float *)gv_alloc(db->dimension * sizeof(float));
    float *chunk = (float *)gv_alloc(GV_IMPORT_CHUNK * db->dimension * sizeof(float));
    GV_BatchItem *items = (GV_BatchItem *)gv_alloc(GV_IMPORT_CHUNK * sizeof(*items));
    const char **ids = (const char **)gv_calloc(GV_IMPORT_CHUNK, sizeof(char *));
    int *status = (int *)gv_alloc(GV_IMPORT_CHUNK * sizeof(int));
    JsonlHold *hold = (JsonlHold *)gv_calloc(GV_IMPORT_CHUNK, sizeof(*hold));
    if (!vec || !chunk || !items || !ids || !status || !hold) {
        gv_free(vec); gv_free(chunk); gv_free(items); gv_free((void *)ids); gv_free(status); gv_free(hold);
        fclose(fp);
        return -1;
    }

    char *line = NULL; size_t cap = 0; ssize_t len;
    size_t n = 0;
    db_wal_batch_begin();
    db_link_hold();
    while (import_next_line(fp, &line, &cap, &len)) {
        if (len == 0) { rep.skipped++; continue; }
        GV_JsonValue *root = gv_json_parse(line, NULL);
        if (jsonl_parse_row(db, root, vec, &hold[n]) != 0) {
            jsonl_meta_free(&hold[n].meta);
            gv_json_free(root);
            memset(&hold[n], 0, sizeof(hold[n]));
            rep.errors++;
            continue;
        }
        memcpy(chunk + n * db->dimension, vec, db->dimension * sizeof(float));
        items[n].data = chunk + n * db->dimension;
        items[n].dimension = db->dimension;
        items[n].keys = hold[n].meta.keys;
        items[n].values = hold[n].meta.vals;
        items[n].n_meta = hold[n].meta.n;
        ids[n] = hold[n].id;
        if (++n == GV_IMPORT_CHUNK) {
            import_flush(db, items, ids, status, n, &rep);
            jsonl_hold_clear(hold, n);
            n = 0;
        }
    }
    import_flush(db, items, ids, status, n, &rep);
    jsonl_hold_clear(hold, n);
    gv_free(chunk);
    gv_free(items);
    gv_free((void *)ids);
    gv_free(status);
    gv_free(hold);
    return import_finish(fp, line, vec, &rep, out);
}

int db_import_json(GV_Database *db, const char *filepath) {
    GV_ImportReport rep;
    if (db_import_jsonl(db, filepath, &rep) != 0) return -1;
    return rep.imported > INT_MAX ? INT_MAX : (int)rep.imported;
}
