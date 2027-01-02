/**
 * @file db_text.c
 * @brief Full-text index owned by a database (see db_text.h).
 */

#include "storage/db_text.h"
#include "core/atomic_file.h"
#include "core/compat.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "multimodal/text_index.h"
#include "schema/metadata.h"
#include "storage/db_internal.h"
#include "storage/soa_storage.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#define DBT_VERSION 1u
#define DBT_HAS_INDEX 1u
#define DBT_OWNER_BYTES 24u

struct GV_DbText {
    GV_FTIndex *ft;         /**< NULL while the settings are unreadable. */
    char *field;
    int stale;              /**< The index missed a change and must be built again. */
};

/** What identifies the snapshot a text file was written for. */
typedef struct {
    uint64_t size;
    uint32_t tail_crc;      /**< Of the last 4 KiB, which end in the checksums of the whole snapshot. */
} DbtStamp;

/** @brief Path of the text file of the database at @p path; 0 or -1. */
static int dbt_path(const char *path, char *out, size_t cap) {
    int n = snprintf(out, cap, "%s.text", path);
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

/** @brief Identify the snapshot at @p path; 0, or -1 when there is none. */
static int dbt_stamp(const char *path, DbtStamp *s) {
    uint8_t buf[4096];
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
#if defined(_WIN32)
    long long size = _fseeki64(fp, 0, SEEK_END) == 0 ? (long long)_ftelli64(fp) : -1;
    long long at = size > (long long)sizeof(buf) ? size - (long long)sizeof(buf) : 0;
    int ok = size > 0 && _fseeki64(fp, at, SEEK_SET) == 0;
#else
    long long size = fseeko(fp, 0, SEEK_END) == 0 ? (long long)ftello(fp) : -1;
    long long at = size > (long long)sizeof(buf) ? size - (long long)sizeof(buf) : 0;
    int ok = size > 0 && fseeko(fp, (off_t)at, SEEK_SET) == 0;
#endif
    size_t n = ok ? (size_t)(size - at) : 0;
    ok = ok && fread(buf, 1, n, fp) == n;
    fclose(fp);
    if (!ok) return -1;
    s->size = (uint64_t)size;
    s->tail_crc = gv_crc32(buf, n);
    return 0;
}

/** @brief Write @p ft for the field @p field to the text file of @p path; without a stamp only the settings count. */
static int dbt_write(const char *path, const GV_FTIndex *ft, const char *field, const DbtStamp *stamp) {
    char file[1100];
    size_t len = strlen(field) + 1;
    uint8_t *owner = gv_alloc(DBT_OWNER_BYTES + len);
    GV_AtomicFile af;
    int rc = -1;
    if (owner && dbt_path(path, file, sizeof(file)) == 0 && gv_atomic_open(&af, file) != NULL) {
        gv_put_u32(owner, DBT_VERSION);
        gv_put_u32(owner + 4, stamp ? DBT_HAS_INDEX : 0);
        gv_put_u64(owner + 8, stamp ? stamp->size : 0);
        gv_put_u32(owner + 16, stamp ? stamp->tail_crc : 0);
        gv_put_u32(owner + 20, (uint32_t)len);
        memcpy(owner + DBT_OWNER_BYTES, field, len);
        rc = gv_atomic_commit(&af, gv_ft_write(ft, af.fp, owner, DBT_OWNER_BYTES + len) == 0);
    }
    gv_free(owner);
    if (rc != 0) GV_LOG_ERROR("db_text: could not write '%s.text'", path);
    return rc;
}

/** @brief Write the settings of @p ft without its documents; 0 or -1. */
static int dbt_write_settings(const char *path, const GV_FTIndex *ft, const char *field) {
    GV_FTConfig c;
    gv_ft_config(ft, &c);
    GV_FTIndex *empty = ft_create(&c);
    int rc = empty ? dbt_write(path, empty, field, NULL) : -1;
    ft_destroy(empty);
    return rc;
}

/** @brief Free @p t. */
static void dbt_free(struct GV_DbText *t) {
    if (!t) return;
    ft_destroy(t->ft);
    gv_free(t->field);
    gv_free(t);
}

void gv_db_text_close(GV_Database *db) {
    dbt_free(db->text);
    db->text = NULL;
}

/** @brief Text of row @p slot, or NULL when it is deleted or has none. */
static const char *dbt_row_text(const GV_Database *db, const char *field, size_t slot) {
    const GV_SoAStorage *rows = db_row_store(db);
    if (!rows || slot >= rows->count || soa_storage_is_deleted(rows, slot) != 0) return NULL;
    return metadata_find(soa_storage_get_metadata(rows, slot), field);
}

/** @brief New index with configuration @p c over every row; NULL on error. */
static GV_FTIndex *dbt_build(const GV_Database *db, const char *field, const GV_FTConfig *c) {
    const GV_SoAStorage *rows = db_row_store(db);
    GV_FTIndex *ft = ft_create(c);
    if (!ft) return NULL;
    gv_ft_core(ft)->dense = 1;
    for (size_t i = 0; rows && i < rows->count; i++) {
        const char *text = dbt_row_text(db, field, i);
        if (!text || ft_add_document(ft, i, text) == 0) continue;
        ft_destroy(ft);
        return NULL;
    }
    if (!gv_pf_damaged(db->snapshot)) return ft;
    ft_destroy(ft);
    return NULL;
}

/** @brief Build the index of @p db again from its rows; 0, or -1 with it left stale. */
static int dbt_rebuild(GV_Database *db) {
    GV_FTConfig c;
    gv_ft_config(db->text->ft, &c);
    GV_FTIndex *ft = dbt_build(db, db->text->field, &c);
    db->text->stale = ft == NULL;
    if (!ft) {
        GV_LOG_ERROR("db_text: building the text index from the rows failed");
        return -1;
    }
    ft_destroy(db->text->ft);
    db->text->ft = ft;
    db_mark_unlogged(db);
    return 0;
}

/** @brief Whether @p t missed a change or its file turned out to be damaged. */
static int dbt_is_stale(const struct GV_DbText *t) { return t->stale || gv_pf_damaged(gv_ft_core(t->ft)->base.pf); }

int gv_db_text_heal(const GV_Database *cdb) {
    GV_Database *db = (GV_Database *)(uintptr_t)cdb;
    db_write_lock(db);
    int rc = !db->text || !db->text->ft ? -1 : dbt_is_stale(db->text) ? dbt_rebuild(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

int db_text_enable(GV_Database *db, const char *field, const GV_FTConfig *config) {
    if (!db || !field || !*field || strlen(field) >= GV_DB_TEXT_FIELD_MAX) return -1;
    struct GV_DbText *t = gv_calloc(1, sizeof(*t));
    if (!t || !(t->field = gv_dup_cstr(field))) {
        dbt_free(t);
        return -1;
    }
    pthread_mutex_lock(&db->maint_mutex);
    db_write_lock(db);
    if (db_row_store(db)) t->ft = dbt_build(db, field, config);
    int rc = t->ft && (!db->filepath || dbt_write_settings(db->filepath, t->ft, field) == 0) ? 0 : -1;
    if (rc == 0) {
        struct GV_DbText *old = db->text;
        db->text = t;
        t = old;
    }
    db_mark_unlogged(db);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->maint_mutex);
    dbt_free(t);
    return rc;
}

int db_text_disable(GV_Database *db) {
    char file[1100];
    if (!db) return -1;
    pthread_mutex_lock(&db->maint_mutex);
    db_write_lock(db);
    int rc = db->text ? 0 : -1;
    if (rc == 0 && db->filepath) {
        if (dbt_path(db->filepath, file, sizeof(file)) != 0 || (remove(file) != 0 && errno != ENOENT) ||
            gv_fsync_parent_dir(file) != 0)
            rc = -1;
    }
    if (rc == 0) gv_db_text_close(db);
    db_mark_unlogged(db);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->maint_mutex);
    return rc;
}

int db_text_field(const GV_Database *db, char *out, size_t out_size) {
    if (!db) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const char *field = db->text ? db->text->field : NULL;
    int n = field && (!out || strlen(field) < out_size) ? (int)strlen(field) : -1;
    if (n >= 0 && out) memcpy(out, field, (size_t)n + 1);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return n;
}

void gv_db_text_touch(GV_Database *db, size_t slot, const char *const *keys, size_t n) {
    struct GV_DbText *t = db->text;
    if (!t || !t->ft || t->stale) return;
    size_t i = 0;
    while (keys && i < n && (!keys[i] || strcmp(keys[i], t->field) != 0)) i++;
    if (keys && i == n) return;
    const char *text = dbt_row_text(db, t->field, slot);
    if (text) t->stale = ft_add_document(t->ft, slot, text) != 0;
    else if (bm25_has_document(gv_ft_core(t->ft), slot)) t->stale = ft_remove_document(t->ft, slot) != 0;
}

/** @brief New text index with the settings of @p t and no rows; NULL when out of memory. */
static struct GV_DbText *dbt_like(const struct GV_DbText *t) {
    GV_FTConfig c;
    struct GV_DbText *n = gv_calloc(1, sizeof(*n));
    gv_ft_config(t->ft, &c);
    if (n && (n->field = gv_dup_cstr(t->field)) && (n->ft = ft_create(&c))) {
        gv_ft_core(n->ft)->dense = 1;
        return n;
    }
    dbt_free(n);
    return NULL;
}

int gv_db_text_fork(GV_Database *side, GV_Database *db) {
    db_maint_read_lock(db);
    int has = db->text && db->text->ft;
    side->text = has ? dbt_like(db->text) : NULL;
    pthread_rwlock_unlock(&db->rwlock);
    return !has ? 0 : side->text ? dbt_rebuild(side) : -1;
}

void gv_db_text_swap(GV_Database *db, GV_Database *side) {
    if (!side->text) return;
    struct GV_DbText *t = db->text;
    db->text = side->text;
    side->text = t;
}

int gv_db_text_snapshot_begin(GV_DbTextSnapshot *s, const GV_Database *db) {
    memset(s, 0, sizeof(*s));
    if (!db->text) return 0;
    s->text = db->text->ft ? dbt_like(db->text) : gv_calloc(1, sizeof(*s->text));
    return s->text ? 0 : -1;
}

void gv_db_text_snapshot_add(GV_DbTextSnapshot *s, size_t row, const char *key, const char *value) {
    struct GV_DbText *t = s->text;
    if (!t || !t->ft || t->stale || row < s->next || strcmp(key, t->field) != 0) return;
    s->next = row + 1;
    t->stale = ft_add_document(t->ft, row, value) != 0;
}

void gv_db_text_snapshot_copy(GV_DbTextSnapshot *s, const GV_Database *db, const char *path) {
    struct GV_DbText *t = s->text;
    if (!t || !t->ft) return;
    t->stale = 1;
    if (dbt_is_stale(db->text) || snprintf(s->copy, sizeof(s->copy), "%s.text.copy", path) >= (int)sizeof(s->copy)) {
        s->copy[0] = '\0';
        return;
    }
    FILE *fp = fopen(s->copy, "wb+");
    GV_FTIndex *ft = NULL;
    const void *owner;
    size_t len;
    if (fp && gv_ft_write(db->text->ft, fp, NULL, 0) == 0 && fflush(fp) == 0 && fseek(fp, 0, SEEK_SET) == 0)
        ft = gv_ft_open(fp, s->copy, &owner, &len);
    if (fp) fclose(fp);
    if (!ft) return;
    gv_ft_core(ft)->dense = 1;
    ft_destroy(t->ft);
    t->ft = ft;
    t->stale = 0;
}

int gv_db_text_snapshot_write(const GV_DbTextSnapshot *s, const char *path) {
    const struct GV_DbText *t = s->text;
    DbtStamp stamp;
    char file[1100];
    if (!t) return dbt_path(path, file, sizeof(file)) == 0 && remove(file) != 0 && errno != ENOENT ? -1 : 0;
    if (!t->ft) return 0;
    if (dbt_is_stale(t)) return dbt_write_settings(path, t->ft, t->field);
    return dbt_stamp(path, &stamp) == 0 ? dbt_write(path, t->ft, t->field, &stamp) : -1;
}

void gv_db_text_snapshot_free(GV_DbTextSnapshot *s) {
    dbt_free(s->text);
    s->text = NULL;
    if (s->copy[0] != '\0') (void)remove(s->copy);
}

/** @brief Check the owner record of a text file; its field name, or NULL when it makes no sense. */
static const char *dbt_owner(const uint8_t *o, size_t len) {
    if (!o || len <= DBT_OWNER_BYTES || gv_get_u32(o) != DBT_VERSION || gv_get_u32(o + 20) != len - DBT_OWNER_BYTES ||
        o[len - 1] != '\0')
        return NULL;
    const char *field = (const char *)o + DBT_OWNER_BYTES;
    return *field ? field : NULL;
}

void gv_db_text_open(GV_Database *db, const char *path) {
    char file[1100];
    FILE *fp = dbt_path(path, file, sizeof(file)) == 0 ? fopen(file, "rb") : NULL;
    if (!fp) return;
    const void *owner = NULL;
    size_t len = 0;
    struct GV_DbText *t = gv_calloc(1, sizeof(*t));
    GV_FTIndex *ft = t ? gv_ft_open(fp, file, &owner, &len) : NULL;
    fclose(fp);
    if (!t) return;
    db->text = t;
    const char *field = ft ? dbt_owner(owner, len) : NULL;
    if (!field || !(t->field = gv_dup_cstr(field))) {
        GV_LOG_ERROR("db_open: '%s' is damaged; text search fails until db_text_enable() is called again", file);
        ft_destroy(ft);
        return;
    }
    t->ft = ft;
    gv_ft_core(ft)->dense = 1;
    const uint8_t *o = owner;
    DbtStamp stamp;
    int fits = (gv_get_u32(o + 4) & DBT_HAS_INDEX) && gv_ft_core(ft)->ids == NULL && dbt_stamp(path, &stamp) == 0 &&
               stamp.size == gv_get_u64(o + 8) && stamp.tail_crc == gv_get_u32(o + 16);
    if (!fits) (void)dbt_rebuild(db);
    const GV_SoAStorage *rows = db_row_store(db);
    for (size_t i = 0; rows && i < rows->count; i++)
        if (soa_storage_is_deleted(rows, i) != 0) gv_db_text_touch(db, i, NULL, 0);
}

int gv_db_filter_rows_locked(const GV_Database *db, const GV_Filter *filter, const GV_IdBitmap *allow,
                             GV_IdBitmap **own, const GV_IdBitmap **out) {
    *own = NULL;
    *out = allow;
    if (!filter) return 0;
    const GV_SoAStorage *rows = db_row_store(db);
    int exact = 0, rc = 0;
    GV_IdBitmap *b = db->metadata_index ? gv_filter_build_bitmap_rows(filter, db->metadata_index, rows, &exact) : NULL;
    if (!b && !rows) return -1;
    if (!b || !exact) {
        GV_IdBitmap *hit = gv_id_bitmap_create();
        rc = hit && rows ? 0 : -1;
        for (uint64_t id = b ? gv_id_bitmap_next(b, 0) : 0; rc == 0 && id < rows->count;
             id = b ? gv_id_bitmap_next(b, id + 1) : id + 1) {
            if (soa_storage_is_deleted(rows, (size_t)id) != 0 || (allow && !gv_id_bitmap_contains(allow, id))) continue;
            if (filter_eval_metadata(filter, soa_storage_get_metadata(rows, (size_t)id)) == 1) rc = gv_id_bitmap_add(hit, id);
        }
        gv_id_bitmap_free(b);
        b = hit;
    } else if (allow) {
        GV_IdBitmap *both = gv_id_bitmap_and(b, allow);
        rc = both ? 0 : -1;
        gv_id_bitmap_free(b);
        b = both;
    }
    if (rc != 0) {
        gv_id_bitmap_free(b);
        return -1;
    }
    *own = b;
    *out = b;
    return 0;
}

int gv_db_text_search_locked(const GV_Database *db, const char *query, size_t k, const GV_TextSearchOptions *opts,
                             int phrase, GV_FTResult *out, int *stale) {
    const struct GV_DbText *t = db->text;
    const GV_SoAStorage *rows = db_row_store(db);
    *stale = 0;
    if (!t || !t->ft || !rows) return -1;
    if (k > rows->count) k = rows->count;
    if (k == 0) return 0;
    for (size_t want = k; !dbt_is_stale(t);) {
        GV_FTResult *r = want == k ? out : gv_calloc(want, sizeof(*r));
        if (!r) return -1;
        int n = phrase ? ft_search_phrase_opts(t->ft, query, want, opts, r) : ft_search_opts(t->ft, query, want, opts, r);
        size_t kept = 0;
        for (int i = 0; i < n; i++) {
            if (kept < k && db_row_live_locked(db, rows, r[i].doc_id)) out[kept++] = r[i];
            else ft_free_results(&r[i], 1);
        }
        if (r != out) gv_free(r);
        if (n < 0 && !dbt_is_stale(t)) return -1;
        if (n >= 0 && (kept == k || (size_t)n < want || want >= rows->count)) return (int)kept;
        ft_free_results(out, kept);
        want = want < rows->count / 4 ? want * 4 : rows->count;
    }
    *stale = 1;
    return -1;
}

/** @brief Body of the two public searches. */
static int dbt_search(const GV_Database *db, const char *query, size_t k, const GV_TextSearchOptions *opts,
                      const char *filter_expr, int phrase, GV_FTResult *results) {
    if (!db || !query || k == 0 || !results) return -1;
    GV_Filter *filter = filter_expr ? filter_parse(filter_expr) : NULL;
    if (filter_expr && !filter) return -1;
    GV_TextSearchOptions o;
    text_search_options_init(&o);
    if (opts) o = *opts;
    const GV_IdBitmap *allow = o.allow;
    int n = -1, stale = 0;
    for (int tries = 0; tries < 3; tries++) {
        GV_IdBitmap *own = NULL;
        pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
        n = gv_db_filter_rows_locked(db, filter, allow, &own, &o.allow);
        if (n == 0) n = gv_db_text_search_locked(db, query, k, &o, phrase, results, &stale);
        pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
        gv_id_bitmap_free(own);
        if (n >= 0 || !stale || gv_db_text_heal(db) != 0) break;
    }
    filter_destroy(filter);
    return n;
}

int db_text_search(const GV_Database *db, const char *query, size_t k, const GV_TextSearchOptions *opts,
                   const char *filter_expr, GV_FTResult *results) {
    return dbt_search(db, query, k, opts, filter_expr, 0, results);
}

int db_text_search_phrase(const GV_Database *db, const char *phrase, size_t k, const GV_TextSearchOptions *opts,
                          const char *filter_expr, GV_FTResult *results) {
    return dbt_search(db, phrase, k, opts, filter_expr, 1, results);
}

char *db_text_highlight(const GV_Database *db, size_t id, const char *query, const GV_TextSearchOptions *search,
                        const GV_TextHighlightOptions *opts) {
    if (!db || !query) return NULL;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const struct GV_DbText *t = db->text;
    const char *text = t && t->ft ? dbt_row_text(db, t->field, id) : NULL;
    char *out = text ? ft_highlight(t->ft, query, text, search, opts) : NULL;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return out;
}
