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

/** Vectors of one snapshot, shared by its entry and every open handle. */
typedef struct {
    size_t refs;
    float  data[];
} GV_SnapshotRows;

typedef struct {
    uint64_t snapshot_id;
    uint64_t timestamp_us;
    size_t   vector_count;
    size_t   dimension;
    GV_SnapshotRows *rows;
    char     label[64];
    int      active;
} GV_SnapshotEntry;

struct GV_SnapshotManager {
    GV_SnapshotEntry *entries;
    size_t            count;
    size_t            capacity;
    size_t            max_snapshots;
    uint64_t          next_id;
    pthread_mutex_t   lock;
};

struct GV_Snapshot {
    const GV_SnapshotManager *mgr;
    uint64_t snapshot_id;
    GV_SnapshotRows *rows;    /**< Keeps the vectors handed out valid after the snapshot is deleted. */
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

static size_t count_active(const GV_SnapshotManager *mgr)
{
    size_t n = 0;
    for (size_t i = 0; i < mgr->count; i++) {
        n += mgr->entries[i].active != 0;
    }
    return n;
}

/** @brief Room for @p n floats, owned by the caller. */
static GV_SnapshotRows *rows_alloc(size_t n)
{
    GV_SnapshotRows *rows = gv_alloc(sizeof(GV_SnapshotRows) + n * sizeof(float));
    if (rows) rows->refs = 1;
    return rows;
}

/** @brief Drop one reference, freeing the vectors with the last. */
static void rows_release(GV_SnapshotRows *rows)
{
    if (rows && __atomic_sub_fetch(&rows->refs, 1, __ATOMIC_ACQ_REL) == 0) gv_free(rows);
}

/** @brief Floats in @p count vectors of @p dimension; 0, or -1 when their byte size overflows. */
static int snapshot_floats(size_t count, size_t dimension, size_t *total)
{
    if (dimension != 0 && count > (SIZE_MAX - sizeof(GV_SnapshotRows)) / sizeof(float) / dimension) {
        return -1;
    }
    *total = count * dimension;
    return 0;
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
        rows_release(mgr->entries[i].rows);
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

    size_t total_floats = 0;
    if (count_active(mgr) >= mgr->max_snapshots || ensure_capacity(mgr) != 0 ||
        snapshot_floats(vector_count, dimension, &total_floats) != 0) {
        pthread_mutex_unlock(&mgr->lock);
        return 0;
    }
    GV_SnapshotRows *rows = NULL;

    if (total_floats > 0) {
        rows = rows_alloc(total_floats);
        if (!rows) {
            pthread_mutex_unlock(&mgr->lock);
            return 0;
        }
        memcpy(rows->data, vector_data, total_floats * sizeof(float));
    }

    GV_SnapshotEntry *entry = &mgr->entries[mgr->count];
    entry->snapshot_id  = mgr->next_id;
    entry->timestamp_us = now_microseconds();
    entry->vector_count = vector_count;
    entry->dimension    = dimension;
    entry->rows         = rows;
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

    GV_Snapshot *snap = gv_alloc(sizeof(GV_Snapshot));
    if (!snap) {
        return NULL;
    }
    snap->mgr = mgr;
    snap->snapshot_id = snapshot_id;

    pthread_mutex_lock(&mgr->lock);
    const GV_SnapshotEntry *entry = find_entry(mgr, snapshot_id);
    if (entry) {
        snap->rows = entry->rows;
        if (snap->rows) __atomic_add_fetch(&snap->rows->refs, 1, __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&mgr->lock);
    if (!entry) {
        gv_free(snap);
        return NULL;
    }
    return snap;
}

void snapshot_close(GV_Snapshot *snap)
{
    if (!snap) return;
    rows_release(snap->rows);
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
    if (entry && snap->rows && index < entry->vector_count) {
        ptr = snap->rows->data + (index * entry->dimension);
    }
    pthread_mutex_unlock(&mgr->lock);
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

    rows_release(entry->rows);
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

    if (fwrite(SNAPSHOT_MAGIC, 1, SNAPSHOT_MAGIC_LEN, out) != SNAPSHOT_MAGIC_LEN ||
        write_u32(out, SNAPSHOT_VERSION) != 0 || write_size(out, count_active(m)) != 0 ||
        write_size(out, m->max_snapshots) != 0 || write_u64(out, m->next_id) != 0) {
        goto done;
    }

    for (size_t i = 0; i < m->count; i++) {
        const GV_SnapshotEntry *e = &m->entries[i];
        if (!e->active) {
            continue;
        }
        size_t total_floats = e->vector_count * e->dimension;
        if (write_u64(out, e->snapshot_id) != 0 || write_u64(out, e->timestamp_us) != 0 ||
            write_size(out, e->vector_count) != 0 || write_size(out, e->dimension) != 0 ||
            fwrite(e->label, 1, sizeof(e->label), out) != sizeof(e->label) ||
            (total_floats > 0 && write_floats(out, e->rows->data, total_floats) != 0)) {
            goto done;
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
    uint32_t version;
    size_t active_count;
    size_t max_snapshots;
    uint64_t next_id;
    if (fread(magic, 1, SNAPSHOT_MAGIC_LEN, in) != SNAPSHOT_MAGIC_LEN ||
        memcmp(magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_LEN) != 0 ||
        read_u32(in, &version) != 0 || version != SNAPSHOT_VERSION ||
        read_size(in, &active_count) != 0 || read_size(in, &max_snapshots) != 0 ||
        read_u64(in, &next_id) != 0) {
        return -1;
    }

    GV_SnapshotManager *mgr = snapshot_manager_create(max_snapshots);
    if (!mgr) {
        return -1;
    }
    mgr->next_id = next_id;

    for (size_t i = 0; i < active_count; i++) {
        if (ensure_capacity(mgr) != 0) goto fail;
        GV_SnapshotEntry *e = &mgr->entries[mgr->count];
        memset(e, 0, sizeof(*e));
        size_t total_floats = 0;
        if (read_u64(in, &e->snapshot_id) != 0 || read_u64(in, &e->timestamp_us) != 0 ||
            read_size(in, &e->vector_count) != 0 || read_size(in, &e->dimension) != 0 ||
            fread(e->label, 1, sizeof(e->label), in) != sizeof(e->label) ||
            snapshot_floats(e->vector_count, e->dimension, &total_floats) != 0 ||
            !gv_file_has_bytes(in, (uint64_t)total_floats * sizeof(float))) {
            goto fail;
        }
        if (total_floats > 0) {
            e->rows = rows_alloc(total_floats);
            if (!e->rows || read_floats(in, e->rows->data, total_floats) != 0) {
                rows_release(e->rows);
                goto fail;
            }
        }

        e->active = 1;
        mgr->count++;
    }

    *mgr_ptr = mgr;
    return 0;

fail:
    snapshot_manager_destroy(mgr);
    return -1;
}
