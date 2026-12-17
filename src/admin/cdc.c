#define _POSIX_C_SOURCE 200809L

/**
 * @file cdc.c
 * @brief Change Data Capture (CDC) stream implementation.
 *
 * Provides a lock-protected ring buffer of CDC events with both push
 * (callback subscription) and pull (cursor-based polling) interfaces.
 * Optionally persists events to a binary log file for durable replay.
 */

#include "admin/cdc.h"
#include "core/memory.h"
#include "core/utils.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <time.h>
#include <sched.h>

#define MAX_SUBSCRIBERS         32
#define DEFAULT_RING_SIZE       65536
#define DEFAULT_MAX_LOG_SIZE_MB 256

/**
 * @brief Deep-copied event stored in the ring buffer.
 *
 * The ring buffer owns the heap allocations pointed to by @c vector_data
 * and @c metadata_json.  They are freed when the slot is overwritten.
 */
typedef struct {
    uint64_t sequence_number;
    GV_CDCEventType type;
    size_t vector_index;
    uint64_t timestamp;
    float *vector_data;
    size_t dimension;
    char *metadata_json;
    float *vec_buf;
    size_t vec_cap;
    char *meta_buf;
    size_t meta_cap;
    int valid;
} CDCRingEntry;

typedef struct {
    GV_CDCCallback callback;
    void *user_data;
    uint32_t event_mask;
    int in_use;
} CDCSubscriber;

typedef struct {
    uint64_t seq;
    int skip;
    GV_CDCEvent ev;                 /* owns vector_data and metadata_json */
} CDCOwnedEvent;

typedef struct {
    CDCOwnedEvent *items;
    size_t count;
    size_t cap;
} CDCEventList;

struct GV_CDCStream {
    CDCRingEntry *ring;
    size_t ring_size;
    size_t head;                    /* next write position */
    uint64_t next_sequence;         /* next sequence to become visible */
    uint64_t next_reserve;          /* next sequence handed out by cdc_reserve */
    CDCEventList pending;           /* reserved events waiting for earlier sequences, sorted */
    CDCEventList outbox;            /* visible events awaiting persistence / callbacks, in order */
    int delivering;                 /* 1 while one thread drains the outbox */

    CDCSubscriber subscribers[MAX_SUBSCRIBERS];

    int persist_to_file;
    char *log_path;
    size_t max_log_size_bytes;
    FILE *log_fp;
    size_t log_bytes_written;
    int include_vector_data;

    pthread_mutex_t mutex;
};

static void  free_ring_entry(CDCRingEntry *entry);
static int   store_event(CDCRingEntry *dst, const GV_CDCEvent *src,
                         uint64_t seq, int include_vector_data);
static void  persist_event(GV_CDCStream *stream, const GV_CDCEvent *ev);
static void  cdc_list_clear(CDCEventList *l);

static const GV_CDCConfig DEFAULT_CONFIG = {
    .ring_buffer_size    = DEFAULT_RING_SIZE,
    .persist_to_file     = 0,
    .log_path            = NULL,
    .max_log_size_mb     = DEFAULT_MAX_LOG_SIZE_MB,
    .include_vector_data = 1
};

void cdc_config_init(GV_CDCConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_CDCStream *cdc_create(const GV_CDCConfig *config) {
    GV_CDCConfig cfg = config ? *config : DEFAULT_CONFIG;

    if (cfg.ring_buffer_size == 0) cfg.ring_buffer_size = DEFAULT_RING_SIZE;
    if (cfg.max_log_size_mb == 0)  cfg.max_log_size_mb  = DEFAULT_MAX_LOG_SIZE_MB;

    GV_CDCStream *stream = gv_calloc(1, sizeof(GV_CDCStream));
    if (!stream) return NULL;

    stream->ring = gv_calloc(cfg.ring_buffer_size, sizeof(CDCRingEntry));
    if (!stream->ring) {
        gv_free(stream);
        return NULL;
    }

    stream->ring_size           = cfg.ring_buffer_size;
    stream->head                = 0;
    stream->next_sequence       = 1; /* sequences start at 1 */
    stream->next_reserve        = 1;
    stream->persist_to_file     = cfg.persist_to_file;
    stream->include_vector_data = cfg.include_vector_data;
    stream->max_log_size_bytes  = cfg.max_log_size_mb * 1024ULL * 1024ULL;
    stream->log_fp              = NULL;
    stream->log_bytes_written   = 0;

    if (cfg.log_path) {
        stream->log_path = gv_dup_cstr(cfg.log_path);
        if (!stream->log_path) {
            gv_free(stream->ring);
            gv_free(stream);
            return NULL;
        }
    }

    if (stream->persist_to_file && stream->log_path) {
        stream->log_fp = fopen(stream->log_path, "ab");
        if (!stream->log_fp) {
            fprintf(stderr, "cdc_create: failed to open log file '%s': %s\n",
                    stream->log_path, strerror(errno));
            stream->persist_to_file = 0;
        }
    }

    if (pthread_mutex_init(&stream->mutex, NULL) != 0) {
        if (stream->log_fp) fclose(stream->log_fp);
        gv_free(stream->log_path);
        gv_free(stream->ring);
        gv_free(stream);
        return NULL;
    }

    return stream;
}

void cdc_destroy(GV_CDCStream *stream) {
    if (!stream) return;

    for (size_t i = 0; i < stream->ring_size; i++) {
        free_ring_entry(&stream->ring[i]);
    }
    gv_free(stream->ring);
    cdc_list_clear(&stream->pending);
    cdc_list_clear(&stream->outbox);

    if (stream->log_fp) {
        fflush(stream->log_fp);
        fclose(stream->log_fp);
    }
    gv_free(stream->log_path);

    pthread_mutex_destroy(&stream->mutex);
    gv_free(stream);
}

int cdc_publish(GV_CDCStream *stream, const GV_CDCEvent *event) {
    if (!stream || !event) return -1;
    return cdc_publish_reserved(stream, cdc_reserve(stream), event);
}

uint64_t cdc_reserve(GV_CDCStream *stream) {
    if (!stream) return 0;
    pthread_mutex_lock(&stream->mutex);
    uint64_t seq = stream->next_reserve++;
    pthread_mutex_unlock(&stream->mutex);
    return seq;
}

/** @brief Deep-copy @p src into @p dst (vector data only when @p include_vector_data). */
static int cdc_own_event(CDCOwnedEvent *dst, uint64_t seq, const GV_CDCEvent *src,
                         int include_vector_data) {
    memset(dst, 0, sizeof(*dst));
    dst->seq = seq;
    if (src == NULL) {
        dst->skip = 1;
        return 0;
    }
    dst->ev = *src;
    dst->ev.sequence_number = seq;
    dst->ev.vector_data = NULL;
    dst->ev.metadata_json = NULL;
    dst->ev.dimension = 0;
    if (include_vector_data && src->vector_data && src->dimension > 0) {
        float *v = (float *)gv_alloc(src->dimension * sizeof(float));
        if (!v) return -1;
        memcpy(v, src->vector_data, src->dimension * sizeof(float));
        dst->ev.vector_data = v;
        dst->ev.dimension = src->dimension;
    }
    if (src->metadata_json) {
        char *m = gv_dup_cstr(src->metadata_json);
        if (!m) {
            gv_free((void *)dst->ev.vector_data);
            dst->ev.vector_data = NULL;
            return -1;
        }
        dst->ev.metadata_json = m;
    }
    return 0;
}

/** @brief Release the buffers owned by @p e. */
static void cdc_owned_free(CDCOwnedEvent *e) {
    gv_free((void *)e->ev.vector_data);
    gv_free((void *)e->ev.metadata_json);
    e->ev.vector_data = NULL;
    e->ev.metadata_json = NULL;
}

/** @brief Free every event in @p l and its storage. */
static void cdc_list_clear(CDCEventList *l) {
    for (size_t i = 0; i < l->count; i++) cdc_owned_free(&l->items[i]);
    gv_free(l->items);
    memset(l, 0, sizeof(*l));
}

/** @brief Insert @p e at position @p at of @p l (takes ownership on success). */
static int cdc_list_insert(CDCEventList *l, size_t at, const CDCOwnedEvent *e) {
    if (l->count == l->cap) {
        size_t nc = l->cap ? l->cap * 2 : 16;
        CDCOwnedEvent *grown = (CDCOwnedEvent *)gv_realloc(l->items, nc * sizeof(CDCOwnedEvent));
        if (!grown) return -1;
        l->items = grown;
        l->cap = nc;
    }
    memmove(&l->items[at + 1], &l->items[at], (l->count - at) * sizeof(CDCOwnedEvent));
    l->items[at] = *e;
    l->count++;
    return 0;
}

/** @brief 1 when a subscriber wants @p type or events are persisted; caller holds the mutex. */
static int cdc_wanted_locked(const GV_CDCStream *stream, GV_CDCEventType type) {
    if (stream->persist_to_file && stream->log_fp) return 1;
    for (int i = 0; i < MAX_SUBSCRIBERS; i++) {
        if (stream->subscribers[i].in_use && (stream->subscribers[i].event_mask & (uint32_t)type)) {
            return 1;
        }
    }
    return 0;
}

/** @brief Make @p e (sequence next_sequence) visible in the ring and queue it for delivery; consumes @p e. */
static int cdc_commit_locked(GV_CDCStream *stream, CDCOwnedEvent *e) {
    size_t slot = (size_t)((e->seq - 1) % stream->ring_size);
    int rc = 0;
    if (e->skip) {
        stream->ring[slot].valid = 0;
    } else if (store_event(&stream->ring[slot], &e->ev, e->seq, stream->include_vector_data) != 0) {
        stream->ring[slot].valid = 0;
        rc = -1;
    }
    stream->next_sequence = e->seq + 1;
    stream->head = (size_t)(e->seq % stream->ring_size);
    if (!e->skip && rc == 0 && cdc_wanted_locked(stream, e->ev.type) &&
        cdc_list_insert(&stream->outbox, stream->outbox.count, e) == 0) {
        return 0;
    }
    cdc_owned_free(e);
    return rc;
}

/** @brief Persist and deliver queued events in order; the caller holds the mutex and returns holding it. */
static void cdc_drain_locked(GV_CDCStream *stream) {
    if (stream->delivering) return;
    stream->delivering = 1;
    while (stream->outbox.count > 0) {
        CDCEventList batch = stream->outbox;
        memset(&stream->outbox, 0, sizeof(stream->outbox));
        CDCSubscriber subs[MAX_SUBSCRIBERS];
        memcpy(subs, stream->subscribers, sizeof(subs));
        int persist = stream->persist_to_file && stream->log_fp;
        pthread_mutex_unlock(&stream->mutex);

        for (size_t k = 0; k < batch.count; k++) {
            const GV_CDCEvent *ev = &batch.items[k].ev;
            if (persist) persist_event(stream, ev);
            for (int i = 0; i < MAX_SUBSCRIBERS; i++) {
                if (subs[i].in_use && (subs[i].event_mask & (uint32_t)ev->type)) {
                    subs[i].callback(ev, subs[i].user_data);
                }
            }
        }
        cdc_list_clear(&batch);
        pthread_mutex_lock(&stream->mutex);
    }
    stream->delivering = 0;
}

int cdc_publish_reserved(GV_CDCStream *stream, uint64_t seq, const GV_CDCEvent *event) {
    if (!stream || seq == 0) return -1;
    CDCOwnedEvent e;
    int rc = cdc_own_event(&e, seq, event, stream->include_vector_data);
    if (rc != 0) cdc_own_event(&e, seq, NULL, 0);

    pthread_mutex_lock(&stream->mutex);
    if (seq < stream->next_sequence || seq >= stream->next_reserve) {
        pthread_mutex_unlock(&stream->mutex);
        cdc_owned_free(&e);
        return -1;
    }
    if (seq == stream->next_sequence) {
        if (cdc_commit_locked(stream, &e) != 0) rc = -1;
    } else {
        size_t at = stream->pending.count;
        while (at > 0 && stream->pending.items[at - 1].seq > seq) at--;
        if (cdc_list_insert(&stream->pending, at, &e) != 0) {
            /* Out of memory: keep the sequence gap-free by publishing a skip marker in place. */
            cdc_owned_free(&e);
            e.skip = 1;
            e.ev.vector_data = NULL;
            e.ev.metadata_json = NULL;
            while (cdc_list_insert(&stream->pending, at, &e) != 0) {
                pthread_mutex_unlock(&stream->mutex);
                sched_yield();
                pthread_mutex_lock(&stream->mutex);
            }
            rc = -1;
        }
    }
    while (stream->pending.count > 0 && stream->pending.items[0].seq == stream->next_sequence) {
        CDCOwnedEvent head = stream->pending.items[0];
        memmove(&stream->pending.items[0], &stream->pending.items[1],
                (stream->pending.count - 1) * sizeof(CDCOwnedEvent));
        stream->pending.count--;
        (void)cdc_commit_locked(stream, &head);
    }
    cdc_drain_locked(stream);
    pthread_mutex_unlock(&stream->mutex);
    return event == NULL ? 0 : rc;
}

int cdc_subscribe(GV_CDCStream *stream, uint32_t event_mask,
                     GV_CDCCallback callback, void *user_data) {
    if (!stream || !callback) return -1;

    pthread_mutex_lock(&stream->mutex);

    int slot = -1;
    for (int i = 0; i < MAX_SUBSCRIBERS; i++) {
        if (!stream->subscribers[i].in_use) {
            slot = i;
            break;
        }
    }

    if (slot < 0) {
        pthread_mutex_unlock(&stream->mutex);
        return -1;
    }

    CDCSubscriber *sub = &stream->subscribers[slot];
    sub->callback   = callback;
    sub->user_data  = user_data;
    sub->event_mask = event_mask ? event_mask : (uint32_t)GV_CDC_ALL;
    sub->in_use     = 1;

    pthread_mutex_unlock(&stream->mutex);
    return slot; /* subscriber_id */
}

int cdc_unsubscribe(GV_CDCStream *stream, int subscriber_id) {
    if (!stream || subscriber_id < 0 || subscriber_id >= MAX_SUBSCRIBERS)
        return -1;

    pthread_mutex_lock(&stream->mutex);

    if (!stream->subscribers[subscriber_id].in_use) {
        pthread_mutex_unlock(&stream->mutex);
        return -1;
    }

    memset(&stream->subscribers[subscriber_id], 0, sizeof(CDCSubscriber));

    pthread_mutex_unlock(&stream->mutex);
    return 0;
}

int cdc_poll(GV_CDCStream *stream, GV_CDCCursor *cursor,
                GV_CDCEvent *events, size_t max_events) {
    if (!stream || !cursor || !events || max_events == 0) return -1;

    pthread_mutex_lock(&stream->mutex);

    int count = 0;

    /*
     * Walk the ring buffer looking for entries whose sequence number is
     * >= cursor->sequence_number.  Because the buffer is circular and
     * entries are written in order, we scan all slots and collect those
     * in range.  We cap the result at max_events.
     *
     * The oldest reachable sequence in the ring is:
     *   next_sequence - min(next_sequence - 1, ring_size)
     * If the cursor is behind that, we clamp it forward.
     */
    uint64_t newest_seq = stream->next_sequence - 1; /* last written */
    if (newest_seq == 0) {
        /* Nothing published yet */
        pthread_mutex_unlock(&stream->mutex);
        return 0;
    }

    uint64_t total_written = stream->next_sequence - 1;
    uint64_t available = total_written < stream->ring_size
                         ? total_written
                         : stream->ring_size;
    uint64_t oldest_seq = total_written - available + 1;

    /* Clamp cursor to oldest available */
    if (cursor->sequence_number < oldest_seq) {
        cursor->sequence_number = oldest_seq;
    }

    /* Iterate from cursor forward */
    for (uint64_t seq = cursor->sequence_number;
         seq <= newest_seq && (size_t)count < max_events;
         seq++) {
        /*
         * Map sequence number to ring index.  Sequences start at 1 and
         * advance with each publish; the ring slot for a given sequence
         * is (seq - 1) % ring_size.
         */
        size_t idx = (size_t)((seq - 1) % stream->ring_size);
        CDCRingEntry *entry = &stream->ring[idx];

        if (!entry->valid || entry->sequence_number != seq) continue;

        GV_CDCEvent *out = &events[count];
        out->sequence_number = entry->sequence_number;
        out->type            = entry->type;
        out->vector_index    = entry->vector_index;
        out->timestamp       = entry->timestamp;
        out->dimension       = entry->dimension;
        out->vector_data     = NULL;
        out->metadata_json   = NULL;

        /*
         * Deep-copy the vector data and metadata out of the ring slot so the
         * caller owns them. The ring slot's buffers may be freed/overwritten
         * by a later cdc_publish() once we release the lock; returning the
         * borrowed pointers would be a use-after-free for the consumer.
         * The caller must release these with cdc_free_events().
         *
         * On allocation failure we stop copying and return the events
         * gathered so far (leaving the cursor advanced only past those),
         * rather than handing back a torn/borrowed event.
         */
        if (entry->vector_data && entry->dimension > 0) {
            size_t nbytes = entry->dimension * sizeof(float);
            float *vcopy = gv_alloc(nbytes);
            if (!vcopy) break;
            memcpy(vcopy, entry->vector_data, nbytes);
            out->vector_data = vcopy;
        }
        if (entry->metadata_json) {
            char *mcopy = gv_dup_cstr(entry->metadata_json);
            if (!mcopy) {
                /* Roll back the partial vector_data copy for this event. */
                gv_free((void *)out->vector_data);
                out->vector_data = NULL;
                break;
            }
            out->metadata_json = mcopy;
        }
        count++;
    }

    /* Advance cursor past the last returned event */
    if (count > 0) {
        cursor->sequence_number = events[count - 1].sequence_number + 1;
    }

    pthread_mutex_unlock(&stream->mutex);
    return count;
}

void cdc_free_events(GV_CDCEvent *events, size_t count) {
    if (!events) return;
    for (size_t i = 0; i < count; i++) {
        /*
         * cdc_poll() deep-copies these buffers with gv_alloc/gv_dup_cstr and
         * hands ownership to the caller. Free them and clear the pointers so
         * a double free via a second call is harmless. The fields are const
         * in the public struct, so cast away const to free.
         */
        gv_free((void *)events[i].vector_data);
        gv_free((void *)events[i].metadata_json);
        events[i].vector_data   = NULL;
        events[i].metadata_json = NULL;
    }
}

GV_CDCCursor cdc_get_cursor(const GV_CDCStream *stream) {
    GV_CDCCursor cursor = { .sequence_number = 0 };
    if (!stream) return cursor;

    GV_CDCStream *s = (GV_CDCStream *)stream;
    pthread_mutex_lock(&s->mutex);
    cursor.sequence_number = s->next_sequence;
    pthread_mutex_unlock(&s->mutex);

    return cursor;
}

GV_CDCCursor cdc_cursor_from_sequence(uint64_t seq) {
    GV_CDCCursor cursor = { .sequence_number = seq };
    return cursor;
}

size_t cdc_pending_count(const GV_CDCStream *stream, const GV_CDCCursor *cursor) {
    if (!stream || !cursor) return 0;

    GV_CDCStream *s = (GV_CDCStream *)stream;
    pthread_mutex_lock(&s->mutex);

    uint64_t next = s->next_sequence;
    if (next <= 1 || cursor->sequence_number >= next) {
        pthread_mutex_unlock(&s->mutex);
        return 0;
    }

    uint64_t total_written = next - 1;
    uint64_t available = total_written < s->ring_size
                         ? total_written
                         : s->ring_size;
    uint64_t oldest_seq = total_written - available + 1;

    uint64_t effective_start = cursor->sequence_number < oldest_seq
                               ? oldest_seq
                               : cursor->sequence_number;

    size_t pending = (size_t)(next - effective_start);

    pthread_mutex_unlock(&s->mutex);
    return pending;
}

static void free_ring_entry(CDCRingEntry *entry) {
    if (!entry) return;

    gv_free(entry->vec_buf);
    gv_free(entry->meta_buf);
    memset(entry, 0, sizeof(CDCRingEntry));
}

/** Copy @p src into ring slot @p dst, reusing the slot's buffers when they are large enough. */
static int store_event(CDCRingEntry *dst, const GV_CDCEvent *src,
                       uint64_t seq, int include_vector_data) {
    if (!dst || !src) return -1;

    dst->valid           = 0;
    dst->sequence_number = seq;
    dst->type            = src->type;
    dst->vector_index    = src->vector_index;
    dst->timestamp       = src->timestamp;
    dst->dimension       = src->dimension;
    dst->vector_data     = NULL;
    dst->metadata_json   = NULL;

    if (include_vector_data && src->vector_data && src->dimension > 0) {
        if (dst->vec_cap < src->dimension) {
            gv_free(dst->vec_buf);
            dst->vec_buf = gv_alloc(src->dimension * sizeof(float));
            dst->vec_cap = dst->vec_buf ? src->dimension : 0;
            if (!dst->vec_buf) return -1;
        }
        memcpy(dst->vec_buf, src->vector_data, src->dimension * sizeof(float));
        dst->vector_data = dst->vec_buf;
    }

    if (src->metadata_json) {
        size_t len = strlen(src->metadata_json) + 1;
        if (dst->meta_cap < len) {
            gv_free(dst->meta_buf);
            dst->meta_buf = gv_alloc(len);
            dst->meta_cap = dst->meta_buf ? len : 0;
            if (!dst->meta_buf) return -1;
        }
        memcpy(dst->meta_buf, src->metadata_json, len);
        dst->metadata_json = dst->meta_buf;
    }

    dst->valid = 1;
    return 0;
}

/**
 * Binary record format (all fields little-endian / native):
 *   [seq_number  : 8 bytes]
 *   [type        : 4 bytes]
 *   [index       : 8 bytes]
 *   [timestamp   : 8 bytes]
 *   [dim         : 8 bytes]
 *   [vector_data : dim * 4 bytes]  (omitted when dim == 0)
 *   [metadata_len: 4 bytes]
 *   [metadata    : metadata_len bytes]
 */
static void persist_event(GV_CDCStream *stream, const GV_CDCEvent *entry) {
    if (!stream->log_fp || !entry) return;
    /* Respect maximum log size */
    if (stream->log_bytes_written >= stream->max_log_size_bytes) return;

    FILE *fp = stream->log_fp;
    size_t written = 0;

    /* seq_number: 8 */
    if (write_u64(fp, entry->sequence_number) == 0) written += 8;

    /* type: 4 */
    if (write_u32(fp, (uint32_t)entry->type) == 0) written += 4;

    /* index: 8 */
    if (write_u64(fp, (uint64_t)entry->vector_index) == 0) written += 8;

    /* timestamp: 8 */
    if (write_u64(fp, entry->timestamp) == 0) written += 8;

    /* dim: 8 */
    if (write_u64(fp, (uint64_t)entry->dimension) == 0) written += 8;

    /* vector_data: dim * 4 */
    if (entry->vector_data && entry->dimension > 0) {
        if (write_floats(fp, entry->vector_data, entry->dimension) == 0)
            written += entry->dimension * sizeof(float);
    }

    /* metadata_len: 4, metadata: N */
    uint32_t meta_len = 0;
    if (entry->metadata_json) {
        meta_len = (uint32_t)strlen(entry->metadata_json);
    }
    if (write_u32(fp, meta_len) == 0) written += 4;

    if (meta_len > 0) {
        if (write_bytes(fp, entry->metadata_json, meta_len) == 0)
            written += meta_len;
    }

    stream->log_bytes_written += written;
}
