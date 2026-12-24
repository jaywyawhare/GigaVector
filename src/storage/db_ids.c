#include "storage/db_internal.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "schema/metadata.h"

#include <string.h>

#define GV_REPLACE_ROWS 256

/** @brief Copy @p n pairs into @p k / @p v from @p at on, leaving out the id's own key. @return New length. */
static size_t id_copy_pairs(const char **k, const char **v, size_t at, const char *const *keys,
                            const char *const *vals, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (keys[i] != NULL && strcmp(keys[i], GV_ID_META_KEY) == 0) continue;
        k[at] = keys[i];
        v[at++] = vals[i];
    }
    return at;
}

/** @brief 1 when @p it can carry its pairs; others keep their shape so the insert reports them. */
static int id_item_has_pairs(const GV_BatchItem *it) {
    return it->n_meta == 0 || (it->keys != NULL && it->values != NULL);
}

int db_add_vectors_by_id(GV_Database *db, const GV_BatchItem *items, const char *const *ids, GV_IdMode mode,
                         size_t count, size_t *out_indices, int *out_status) {
    if (db == NULL || ids == NULL || (items == NULL && count > 0) || mode < GV_ID_ANY || mode > GV_ID_UPSERT) return -1;
    if (count == 0) return 0;
    size_t pairs = 0;
    for (size_t i = 0; i < count; i++) {
        size_t n = id_item_has_pairs(&items[i]) ? items[i].n_meta : 0;
        if (n >= SIZE_MAX / (2 * sizeof(char *)) - pairs) return -1;
        pairs += n + 1;
    }
    if (count > SIZE_MAX / sizeof(GV_BatchItem)) return -1;
    GV_BatchItem *rows = (GV_BatchItem *)gv_alloc(count * sizeof(*rows));
    const char **text = (const char **)gv_alloc(2 * pairs * sizeof(*text));
    int rc = -1;
    if (rows != NULL && text != NULL) {
        const char **k = text, **v = text + pairs;
        for (size_t i = 0; i < count; i++) {
            rows[i] = items[i];
            if (ids[i] == NULL || !id_item_has_pairs(&items[i])) continue;
            if (ids[i][0] == '\0') {
                rows[i].data = NULL;
                continue;
            }
            k[0] = GV_ID_META_KEY;
            v[0] = ids[i];
            rows[i].keys = k;
            rows[i].values = v;
            rows[i].n_meta = id_copy_pairs(k, v, 1, items[i].keys, items[i].values, items[i].n_meta);
            k += rows[i].n_meta;
            v += rows[i].n_meta;
        }
        rc = db_insert_batch(db, rows, ids, mode, count, out_indices, out_status);
    }
    gv_free(rows);
    gv_free((void *)text);
    return rc;
}

/** @brief Update the row named by @p string_id, or row @p slot without one; -2 when it is not live. */
static int id_update(GV_Database *db, const char *string_id, size_t slot, const float *data, size_t dimension,
                     const char *const *keys, const char *const *vals, size_t n) {
    if (db == NULL || (n > 0 && (keys == NULL || vals == NULL))) return -1;
    if (n > SIZE_MAX / (2 * sizeof(char *)) - 1) return -1;
    const char **text = (const char **)gv_alloc(2 * (n + 1) * sizeof(*text));
    if (text == NULL) return -1;
    const char **v = text + n + 1;
    n = id_copy_pairs(text, v, 0, keys, vals, n);

    db_wal_batch_begin();
    db_write_lock(db);
    int rc = string_id != NULL && point_id_get(db->id_map, string_id, &slot) != 0 ? -2
           : db_validate_slot_locked(db, slot) != 0                               ? -2
                                                                                  : 0;
    if (rc == 0 && n > 0 && db_row_store(db) == NULL && db->index_type != GV_INDEX_TYPE_SPARSE) {
        GV_LOG_ERROR("this index type cannot change metadata in place; upsert the row instead");
        rc = -1;
    }
    if (rc == 0 && data != NULL) rc = db_update_vector_locked(db, slot, data, dimension);
    if (rc == 0 && n > 0) rc = db_update_vector_metadata_locked(db, slot, text, v, n);
    rc = db_finish_change(db, rc, GV_CDC_UPDATE, GV_EVENT_UPDATE, slot, data, data != NULL ? dimension : 0);
    gv_free((void *)text);
    return rc;
}

int db_update_by_id(GV_Database *db, const char *string_id, const float *data, size_t dimension,
                    const char *const *keys, const char *const *vals, size_t n) {
    if (string_id == NULL) return -1;
    return id_update(db, string_id, 0, data, dimension, keys, vals, n) == 0 ? 0 : -1;
}

int db_update_row(GV_Database *db, size_t vector_index, const float *data, size_t dimension,
                  const char *const *keys, const char *const *vals, size_t n) {
    return id_update(db, NULL, vector_index, data, dimension, keys, vals, n);
}

int db_get_by_id(const GV_Database *db, const char *string_id, float *out, size_t dimension,
                 GV_Metadata **metadata_out, size_t *index_out) {
    if (metadata_out != NULL) *metadata_out = NULL;
    if (db == NULL || string_id == NULL || out == NULL || dimension != db->dimension) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    size_t slot = 0;
    int rc = point_id_get(db->id_map, string_id, &slot) != 0 ? -2
           : db_row_store(db) == NULL                        ? -4
                                                             : db_copy_row_locked(db, slot, out, metadata_out);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    if (rc == 0 && index_out != NULL) *index_out = slot;
    return rc;
}

/** Rows gathered from the source of db_replace_rows, inserted a block at a time. */
typedef struct {
    float *vec;
    GV_BatchItem items[GV_REPLACE_ROWS];
    GV_Metadata *meta[GV_REPLACE_ROWS];
    const char **text[GV_REPLACE_ROWS];
    size_t n;
} ReplaceBlock;

/** @brief Point item @p i at its metadata chain. @return 0, or -1 when out of memory. */
static int replace_pairs(ReplaceBlock *b, size_t i) {
    size_t n = 0;
    for (const GV_Metadata *m = b->meta[i]; m != NULL; m = m->next) n++;
    b->text[i] = NULL;
    b->items[i].n_meta = n;
    if (n == 0) return 0;
    const char **k = b->text[i] = (const char **)gv_alloc(2 * n * sizeof(char *));
    if (k == NULL) return -1;
    size_t at = 0;
    for (const GV_Metadata *m = b->meta[i]; m != NULL; m = m->next, at++) {
        k[at] = m->key;
        k[n + at] = m->value;
    }
    b->items[i].keys = k;
    b->items[i].values = k + n;
    return 0;
}

/** @brief Insert the gathered rows, recording their slots at @p slots, and empty the block. @return 0 or -1. */
static int replace_flush(GV_Database *db, ReplaceBlock *b, size_t *slots, int rc) {
    for (size_t i = 0; i < b->n; i++) {
        slots[i] = SIZE_MAX;
        if (rc == 0) rc = replace_pairs(b, i);
        else b->text[i] = NULL;
    }
    int status[GV_REPLACE_ROWS] = { 0 };
    if (rc == 0 && b->n > 0) {
        rc = db_add_vectors_ex(db, b->items, b->n, slots, status) == (int)b->n ? 0 : -1;
        for (size_t i = 0; i < b->n; i++) {
            if (status[i] != GV_BATCH_OK) slots[i] = SIZE_MAX;
        }
    }
    for (size_t i = 0; i < b->n; i++) {
        gv_free((void *)b->text[i]);
        metadata_free(b->meta[i]);
    }
    b->n = 0;
    return rc;
}

/** @brief 1 when @p db can hand back the vectors it was given. */
static int db_keeps_rows(const GV_Database *db) {
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int keeps = db_row_store(db) != NULL;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return keeps;
}

int64_t db_replace_rows(GV_Database *db, const GV_Database *src) {
    if (db == NULL || src == NULL || db == src || src->dimension != db->dimension) return -1;
    if (!db_keeps_rows(db) || !db_keeps_rows(src)) {
        GV_LOG_ERROR("db_replace_rows: this index type keeps no rows to read back");
        return -1;
    }
    uint64_t epoch = db_compaction_epoch(src);
    size_t from = db_slot_count_shared(src), dim = db->dimension, added = 0;
    size_t *slots = (size_t *)gv_alloc((from + GV_REPLACE_ROWS) * sizeof(size_t));
    ReplaceBlock *b = (ReplaceBlock *)gv_calloc(1, sizeof(*b));
    if (b != NULL) b->vec = (float *)gv_alloc(GV_REPLACE_ROWS * dim * sizeof(float));
    int rc = slots != NULL && b != NULL && b->vec != NULL ? 0 : -1;

    pthread_mutex_lock(&db->maint_mutex);
    size_t had = db_slot_count_shared(db);
    db_wal_batch_begin();
    for (size_t i = 0; i < from && rc == 0; i++) {
        float *at = b->vec + b->n * dim;
        int got = db_get_vector_copy(src, i, at, dim, &b->meta[b->n]);
        if (got == -2) continue;
        if (got != 0) {
            rc = -1;
            break;
        }
        b->items[b->n].data = at;
        b->items[b->n++].dimension = dim;
        if (b->n == GV_REPLACE_ROWS) {
            rc = replace_flush(db, b, slots + added, 0);
            added += GV_REPLACE_ROWS;
        }
    }
    if (b != NULL && b->n > 0) {
        size_t n = b->n;
        rc = replace_flush(db, b, slots + added, rc);
        added += n;
    }
    if (db_compaction_epoch(src) != epoch) {
        GV_LOG_ERROR("db_replace_rows: the source was compacted while it was read");
        rc = -1;
    }
    if (rc == 0) {
        db_write_lock(db);
        for (size_t i = 0; i < added; i++) {
            const char *id = db_get_metadata_value(db, slots[i], GV_ID_META_KEY);
            if (id != NULL && id[0] != '\0') (void)point_id_set(db->id_map, id, slots[i]);
        }
        pthread_rwlock_unlock(&db->rwlock);
        for (size_t i = 0; i < had; i++) (void)db_delete_vector_by_index(db, i);
    } else {
        for (size_t i = 0; i < added; i++) {
            if (slots[i] != SIZE_MAX) (void)db_delete_vector_by_index(db, slots[i]);
        }
    }
    if (db_wal_batch_end() != 0) rc = -1;
    pthread_mutex_unlock(&db->maint_mutex);
    if (b != NULL) gv_free(b->vec);
    gv_free(b);
    gv_free(slots);
    return rc == 0 ? (int64_t)added : -1;
}
