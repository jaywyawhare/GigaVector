/**
 * @file scroll_cursor.c
 * @brief Pages over live rows by row index; rows added after the open lie above snapshot_count and are not returned.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "storage/scroll_cursor.h"
#include "storage/soa_storage.h"
#include "storage/db_internal.h"
#include "core/types.h"

int gv_db_cursor_open(GV_Database *db, const float *query,
                      size_t page_size, GV_ScrollCursor *out)
{
    (void)query;

    if (db == NULL || out == NULL || page_size == 0) {
        return -1;
    }

    pthread_rwlock_rdlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    uint64_t snap = rows != NULL ? (uint64_t)rows->count : 0u;
    out->compaction_epoch = db_compaction_epoch(db);
    pthread_rwlock_unlock(&db->rwlock);

    out->last_id        = 0;
    out->created_at_us  = db_get_time_us();
    out->page_size      = page_size;
    out->exhausted      = 0;
    out->snapshot_count = snap;

    return 0;
}

int gv_db_cursor_next(GV_Database *db, GV_ScrollCursor *cursor,
                      GV_SearchResult *out, size_t *n)
{
    if (db == NULL || cursor == NULL || out == NULL || n == NULL) {
        return -1;
    }

    *n = 0;

    if (cursor->exhausted) {
        return 0;
    }

    pthread_rwlock_rdlock(&db->rwlock);

    GV_SoAStorage *soa = db_row_store(db);

    if (db_compaction_epoch(db) != cursor->compaction_epoch) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    if (soa == NULL) {
        pthread_rwlock_unlock(&db->rwlock);
        cursor->exhausted = 1;
        return 0;
    }

    size_t total = soa->count;
    if (cursor->snapshot_count < (uint64_t)total) {
        total = (size_t)cursor->snapshot_count;
    }

    size_t found = 0;
    size_t i     = (size_t)cursor->last_id;

    while (i < total && found < cursor->page_size) {
        if (!db_row_live_locked(db, soa, i)) {
            i++;
            continue;
        }

        out[found].id            = i;
        out[found].distance      = 0.0f;
        out[found].is_sparse     = 0;
        out[found].sparse_vector = NULL;
        out[found].vector        = NULL;

        found++;
        i++;
    }

    cursor->last_id = (uint64_t)i;
    *n = found;

    if (i >= total) {
        cursor->exhausted = 1;
    }

    pthread_rwlock_unlock(&db->rwlock);
    return 0;
}

void gv_db_cursor_close(GV_ScrollCursor *cursor)
{
    if (cursor == NULL) {
        return;
    }
    memset(cursor, 0, sizeof(*cursor));
}
