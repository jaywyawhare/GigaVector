/**
 * @file snapshot.c
 * @brief Point-in-time snapshot implementation for GigaVector.
 */

#define _POSIX_C_SOURCE 200809L

#include "storage/snapshot.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "core/compat.h"

typedef struct {
    uint64_t snapshot_id;
    uint64_t timestamp_us;
    size_t   vector_count;
    size_t   dimension;
    float   *data;
    char     label[64];
    int      active;
} GV_SnapshotEntry;

struct GV_SnapshotManager {
    GV_SnapshotEntry *entries;
    size_t            count;
    size_t            capacity;
    size_t            max_snapshots;
    uint64_t          next_id;
    /* Serializes all access to entries[]/count: the snapshot API is exposed via
     * the Python FFI with no external lock, so a concurrent snapshot_create
     * (which gv_realloc-grows entries[]) could otherwise race a snapshot_open/
     * _get/_delete reading it. (The data pointer a get returns must still be
     * used before a concurrent delete of that snapshot - an API contract.) */
    pthread_mutex_t   lock;
};

struct GV_Snapshot {
    /* Store the manager + id, NOT a raw pointer into mgr->entries: that array
     * is gv_realloc-grown (moving it) and entries can be deleted, so a cached
     * pointer becomes a use-after-free. Re-resolve on every access instead. */
    const GV_SnapshotManager *mgr;
    uint64_t snapshot_id;
};

#define SNAPSHOT_MAGIC      "GVSNAP"
#define SNAPSHOT_MAGIC_LEN  6
#define SNAPSHOT_VERSION    1
#define INITIAL_CAPACITY    8

static uint64_t now_microseconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static int ensure_capacity(GV_SnapshotManager *mgr)
{
    if (mgr->count < mgr->capacity) {
        return 0;
    }

    size_t new_cap = mgr->capacity == 0 ? INITIAL_CAPACITY : mgr->capacity * 2;
    GV_SnapshotEntry *new_entries = gv_realloc(mgr->entries,
                                            new_cap * sizeof(GV_SnapshotEntry));
    if (!new_entries) {
        return -1;
    }
    mgr->entries  = new_entries;
    mgr->capacity = new_cap;
    return 0;
}

static GV_SnapshotEntry *find_entry(const GV_SnapshotManager *mgr,
                                    uint64_t snapshot_id)
{
    for (size_t i = 0; i < mgr->count; i++) {
        if (mgr->entries[i].active && mgr->entries[i].snapshot_id == snapshot_id) {
            return &mgr->entries[i];
        }
    }
    return NULL;
}

GV_SnapshotManager *snapshot_manager_create(size_t max_snapshots)
{
    GV_SnapshotManager *mgr = gv_calloc(1, sizeof(GV_SnapshotManager));
    if (!mgr) {
        return NULL;
    }
    mgr->max_snapshots = max_snapshots;
    mgr->next_id       = 1;
    if (pthread_mutex_init(&mgr->lock, NULL) != 0) {
        gv_free(mgr);
        return NULL;
    }
    return mgr;
}

void snapshot_manager_destroy(GV_SnapshotManager *mgr)
{
    if (!mgr) {
        return;
    }
    for (size_t i = 0; i < mgr->count; i++) {
        gv_free(mgr->entries[i].data);
    }
    gv_free(mgr->entries);
    pthread_mutex_destroy(&mgr->lock);
    gv_free(mgr);
}

uint64_t snapshot_create(GV_SnapshotManager *mgr, size_t vector_count,
                            const float *vector_data, size_t dimension,
                            const char *label)
{
    if (!mgr) {
        return 0;
    }

    pthread_mutex_lock(&mgr->lock);

    size_t active_count = 0;
    for (size_t i = 0; i < mgr->count; i++) {
        if (mgr->entries[i].active) {
            active_count++;
        }
    }
    if (active_count >= mgr->max_snapshots) {
        pthread_mutex_unlock(&mgr->lock);
        return 0;
    }

    if (ensure_capacity(mgr) != 0) {
        pthread_mutex_unlock(&mgr->lock);
        return 0;
    }

    if ((dimension != 0 && vector_count > SIZE_MAX / dimension) ||
        (vector_count * dimension) > SIZE_MAX / sizeof(float)) {
        pthread_mutex_unlock(&mgr->lock);
        return 0;   /* size would overflow */
    }
    size_t total_floats = vector_count * dimension;
    float *data_copy = NULL;

    if (total_floats > 0) {
        data_copy = gv_alloc(total_floats * sizeof(float));
        if (!data_copy) {
            pthread_mutex_unlock(&mgr->lock);
            return 0;
        }
        memcpy(data_copy, vector_data, total_floats * sizeof(float));
    }

    GV_SnapshotEntry *entry = &mgr->entries[mgr->count];
    entry->snapshot_id  = mgr->next_id;
    entry->timestamp_us = now_microseconds();
    entry->vector_count = vector_count;
    entry->dimension    = dimension;
    entry->data         = data_copy;
    entry->active       = 1;

    memset(entry->label, 0, sizeof(entry->label));
    if (label) {
        strncpy(entry->label, label, sizeof(entry->label) - 1);
    }

    mgr->count++;
    uint64_t id = mgr->next_id++;
    pthread_mutex_unlock(&mgr->lock);
    return id;
}

GV_Snapshot *snapshot_open(GV_SnapshotManager *mgr, uint64_t snapshot_id)
{
    if (!mgr) {
        return NULL;
    }

    pthread_mutex_lock(&mgr->lock);
    GV_SnapshotEntry *entry = find_entry(mgr, snapshot_id);
    pthread_mutex_unlock(&mgr->lock);
    if (!entry) {
        return NULL;
    }

    GV_Snapshot *snap = gv_alloc(sizeof(GV_Snapshot));
    if (!snap) {
        return NULL;
    }
    snap->mgr = mgr;
    snap->snapshot_id = snapshot_id;
    return snap;
}

void snapshot_close(GV_Snapshot *snap)
{
    gv_free(snap);
}

size_t snapshot_count(const GV_Snapshot *snap)
{
    if (!snap) return 0;
    GV_SnapshotManager *mgr = (GV_SnapshotManager *)snap->mgr;
    pthread_mutex_lock(&mgr->lock);
    const GV_SnapshotEntry *entry = find_entry(mgr, snap->snapshot_id);
    size_t n = entry ? entry->vector_count : 0;
    pthread_mutex_unlock(&mgr->lock);
    return n;
}

const float *snapshot_get_vector(const GV_Snapshot *snap, size_t index)
{
    if (!snap) return NULL;
    GV_SnapshotManager *mgr = (GV_SnapshotManager *)snap->mgr;
    pthread_mutex_lock(&mgr->lock);
    const GV_SnapshotEntry *entry = find_entry(mgr, snap->snapshot_id);
    const float *ptr = NULL;
    if (entry && entry->data && index < entry->vector_count) {
        ptr = entry->data + (index * entry->dimension);
    }
    pthread_mutex_unlock(&mgr->lock);
    /* NOTE: caller must use ptr before any concurrent delete of this snapshot
     * (API contract); the lock only protects the entries[] lookup itself. */
    return ptr;
}

size_t snapshot_dimension(const GV_Snapshot *snap)
{
    if (!snap) return 0;
    GV_SnapshotManager *mgr = (GV_SnapshotManager *)snap->mgr;
    pthread_mutex_lock(&mgr->lock);
    const GV_SnapshotEntry *entry = find_entry(mgr, snap->snapshot_id);
    size_t d = entry ? entry->dimension : 0;
    pthread_mutex_unlock(&mgr->lock);
    return d;
}

int snapshot_list(const GV_SnapshotManager *mgr, GV_SnapshotInfo *infos,
                     size_t max_infos)
{
    if (!mgr) {
        return -1;
    }

    GV_SnapshotManager *m = (GV_SnapshotManager *)mgr;
    pthread_mutex_lock(&m->lock);
    size_t written = 0;
    for (size_t i = 0; i < m->count && written < max_infos; i++) {
        if (!m->entries[i].active) {
            continue;
        }
        GV_SnapshotInfo *info = &infos[written];
        info->snapshot_id  = m->entries[i].snapshot_id;
        info->timestamp_us = m->entries[i].timestamp_us;
        info->vector_count = m->entries[i].vector_count;
        memset(info->label, 0, sizeof(info->label));
        memcpy(info->label, m->entries[i].label, sizeof(info->label));
        written++;
    }
    pthread_mutex_unlock(&m->lock);
    return (int)written;
}

int snapshot_delete(GV_SnapshotManager *mgr, uint64_t snapshot_id)
{
    if (!mgr) {
        return -1;
    }

    pthread_mutex_lock(&mgr->lock);
    GV_SnapshotEntry *entry = find_entry(mgr, snapshot_id);
    if (!entry) {
        pthread_mutex_unlock(&mgr->lock);
        return -1;
    }

    gv_free(entry->data);
    size_t idx = (size_t)(entry - mgr->entries);
    memmove(&mgr->entries[idx], &mgr->entries[idx + 1],
            (mgr->count - idx - 1) * sizeof(GV_SnapshotEntry));
    mgr->count--;
    pthread_mutex_unlock(&mgr->lock);
    return 0;
}

int snapshot_save(const GV_SnapshotManager *mgr, FILE *out)
{
    if (!mgr || !out) {
        return -1;
    }

    GV_SnapshotManager *m = (GV_SnapshotManager *)mgr;
    pthread_mutex_lock(&m->lock);
    int ret = -1;
    uint32_t version = SNAPSHOT_VERSION;
    size_t active_count = 0;

    if (fwrite(SNAPSHOT_MAGIC, 1, SNAPSHOT_MAGIC_LEN, out) != SNAPSHOT_MAGIC_LEN) {
        goto done;
    }
    if (write_u32(out, version) != 0) {
        goto done;
    }

    for (size_t i = 0; i < m->count; i++) {
        if (m->entries[i].active) {
            active_count++;
        }
    }

    if (write_size(out, active_count) != 0) {
        goto done;
    }
    if (write_size(out, m->max_snapshots) != 0) {
        goto done;
    }
    if (write_u64(out, m->next_id) != 0) {
        goto done;
    }

    for (size_t i = 0; i < m->count; i++) {
        const GV_SnapshotEntry *e = &m->entries[i];
        if (!e->active) {
            continue;
        }

        if (write_u64(out, e->snapshot_id) != 0) {
            goto done;
        }
        if (write_u64(out, e->timestamp_us) != 0) {
            goto done;
        }
        if (write_size(out, e->vector_count) != 0) {
            goto done;
        }
        if (write_size(out, e->dimension) != 0) {
            goto done;
        }
        if (fwrite(e->label, 1, sizeof(e->label), out) != sizeof(e->label)) {
            goto done;
        }

        size_t total_floats = e->vector_count * e->dimension;
        if (total_floats > 0) {
            if (write_floats(out, e->data, total_floats) != 0) {
                goto done;
            }
        }
    }

    ret = 0;
done:
    pthread_mutex_unlock(&m->lock);
    return ret;
}

int snapshot_load(GV_SnapshotManager **mgr_ptr, FILE *in)
{
    if (!mgr_ptr || !in) {
        return -1;
    }

    char magic[SNAPSHOT_MAGIC_LEN];
    if (fread(magic, 1, SNAPSHOT_MAGIC_LEN, in) != SNAPSHOT_MAGIC_LEN) {
        return -1;
    }
    if (memcmp(magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_LEN) != 0) {
        return -1;
    }

    uint32_t version;
    if (read_u32(in, &version) != 0) {
        return -1;
    }
    if (version != SNAPSHOT_VERSION) {
        return -1;
    }

    size_t active_count;
    size_t max_snapshots;
    uint64_t next_id;

    if (read_size(in, &active_count) != 0) {
        return -1;
    }
    if (read_size(in, &max_snapshots) != 0) {
        return -1;
    }
    if (read_u64(in, &next_id) != 0) {
        return -1;
    }

    GV_SnapshotManager *mgr = snapshot_manager_create(max_snapshots);
    if (!mgr) {
        return -1;
    }
    mgr->next_id = next_id;

    for (size_t i = 0; i < active_count; i++) {
        if (ensure_capacity(mgr) != 0) {
            snapshot_manager_destroy(mgr);
            return -1;
        }

        GV_SnapshotEntry *e = &mgr->entries[mgr->count];
        memset(e, 0, sizeof(*e));

        if (read_u64(in, &e->snapshot_id) != 0) {
            snapshot_manager_destroy(mgr);
            return -1;
        }
        if (read_u64(in, &e->timestamp_us) != 0) {
            snapshot_manager_destroy(mgr);
            return -1;
        }
        if (read_size(in, &e->vector_count) != 0) {
            snapshot_manager_destroy(mgr);
            return -1;
        }
        if (read_size(in, &e->dimension) != 0) {
            snapshot_manager_destroy(mgr);
            return -1;
        }
        if (fread(e->label, 1, sizeof(e->label), in) != sizeof(e->label)) {
            snapshot_manager_destroy(mgr);
            return -1;
        }

        /* Overflow-guard the size (counts are read from the file, i.e. untrusted). */
        if ((e->dimension != 0 && e->vector_count > SIZE_MAX / e->dimension) ||
            (e->vector_count * e->dimension) > SIZE_MAX / sizeof(float)) {
            snapshot_manager_destroy(mgr);
            return -1;
        }
        size_t total_floats = e->vector_count * e->dimension;
        if (!gv_file_has_bytes(in, (uint64_t)total_floats * sizeof(float))) {
            snapshot_manager_destroy(mgr);
            return -1;
        }
        if (total_floats > 0) {
            e->data = gv_alloc(total_floats * sizeof(float));
            if (!e->data) {
                snapshot_manager_destroy(mgr);
                return -1;
            }
            if (read_floats(in, e->data, total_floats) != 0) {
                gv_free(e->data);
                snapshot_manager_destroy(mgr);
                return -1;
            }
        }

        e->active = 1;
        mgr->count++;
    }

    *mgr_ptr = mgr;
    return 0;
}
