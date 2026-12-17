#ifndef GIGAVECTOR_GV_CDC_H
#define GIGAVECTOR_GV_CDC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file cdc.h
 * @brief Change Data Capture (CDC) stream for GigaVector.
 *
 * Streams database mutations (insert, update, delete) to external consumers
 * via callbacks or a ring buffer.  Enables cross-instance replication,
 * event-driven architectures, and audit logging.
 */

/**
 * @brief CDC event types (bitmask).
 */
typedef enum {
    GV_CDC_INSERT   = 1,            /**< Vector inserted. */
    GV_CDC_UPDATE   = 2,            /**< Vector updated. */
    GV_CDC_DELETE   = 4,            /**< Vector deleted. */
    GV_CDC_SNAPSHOT = 8,            /**< Full snapshot marker. */
    GV_CDC_ALL      = 15            /**< All event types. */
} GV_CDCEventType;

typedef struct {
    uint64_t sequence_number;       /**< Monotonically increasing sequence. */
    GV_CDCEventType type;           /**< Event type. */
    size_t vector_index;            /**< Index of the affected vector. */
    uint64_t timestamp;             /**< Unix epoch timestamp (nanoseconds). */
    const float *vector_data;       /**< Vector payload (NULL for delete). */
    size_t dimension;               /**< Number of elements in vector_data. */
    const char *metadata_json;      /**< JSON metadata string (NULL if none). */
} GV_CDCEvent;

/**
 * @brief Callback invoked for each matching CDC event.
 *
 * @param event The CDC event.
 * @param user_data Opaque pointer supplied at subscription time.
 */
typedef void (*GV_CDCCallback)(const GV_CDCEvent *event, void *user_data);

typedef struct {
    size_t ring_buffer_size;        /**< Ring buffer capacity in events (default: 65536). */
    int persist_to_file;            /**< Write events to log file (default: 0). */
    const char *log_path;           /**< Path to persistent log file. */
    size_t max_log_size_mb;         /**< Maximum log file size in MiB (default: 256). */
    int include_vector_data;        /**< Include vector data in events (default: 1). */
} GV_CDCConfig;

typedef struct GV_CDCStream GV_CDCStream;

typedef struct {
    uint64_t sequence_number;       /**< Position in the stream. */
} GV_CDCCursor;

/**
 * @brief Initialize a CDC configuration with sensible defaults.
 *
 * @param config Configuration to initialize.
 */
void cdc_config_init(GV_CDCConfig *config);

/**
 * @brief Create a CDC stream.
 *
 * @param config Stream configuration (NULL for defaults).
 * @return CDC stream handle, or NULL on error.
 */
GV_CDCStream *cdc_create(const GV_CDCConfig *config);

/**
 * @brief Destroy a CDC stream and release all resources.
 *
 * @param stream CDC stream (safe to call with NULL).
 */
void cdc_destroy(GV_CDCStream *stream);

/**
 * @brief Publish an event to the CDC stream.
 *
 * Deep-copies vector data and metadata into the ring buffer.  Notifies
 * all matching subscribers.  If the ring buffer is full the oldest event
 * is overwritten.
 *
 * @param stream CDC stream.
 * @param event  Event to publish.
 * @return 0 on success, -1 on error.
 */
int cdc_publish(GV_CDCStream *stream, const GV_CDCEvent *event);

/** @brief Reserve the next sequence number; publish it later with cdc_publish_reserved (events become visible in sequence order). */
uint64_t cdc_reserve(GV_CDCStream *stream);

/** @brief Publish @p event under the sequence @p seq from cdc_reserve; @p event NULL abandons the reservation. */
int cdc_publish_reserved(GV_CDCStream *stream, uint64_t seq, const GV_CDCEvent *event);

/**
 * @brief Subscribe to CDC events matching a type mask.
 *
 * Up to 32 concurrent subscribers are supported.
 *
 * @param stream     CDC stream.
 * @param event_mask Bitmask of GV_CDCEventType values.
 * @param callback   Function invoked for each matching event.
 * @param user_data  Opaque pointer forwarded to the callback.
 * @return Non-negative subscriber ID on success, -1 on error.
 */
int cdc_subscribe(GV_CDCStream *stream, uint32_t event_mask,
                     GV_CDCCallback callback, void *user_data);

/**
 * @brief Remove a subscription.
 *
 * @param stream        CDC stream.
 * @param subscriber_id ID returned by cdc_subscribe().
 * @return 0 on success, -1 on error.
 */
int cdc_unsubscribe(GV_CDCStream *stream, int subscriber_id);

/**
 * @brief Poll for events starting from a cursor position.
 *
 * Copies up to @p max_events events into the caller-supplied buffer and
 * advances @p cursor past the returned events.  The vector_data and
 * metadata_json pointers in the returned events are DEEP COPIES owned by
 * the caller (not borrowed pointers into the ring buffer), so they remain
 * valid after the ring wraps.  The caller MUST release each returned batch
 * with cdc_free_events() to avoid leaking these buffers.
 *
 * @param stream     CDC stream.
 * @param cursor     In/out cursor (advanced on return).
 * @param events     Output array of events.
 * @param max_events Maximum number of events to return.
 * @return Number of events written (>= 0), or -1 on error.
 */
int cdc_poll(GV_CDCStream *stream, GV_CDCCursor *cursor,
                GV_CDCEvent *events, size_t max_events);

/**
 * @brief Free the deep-copied buffers in events returned by cdc_poll().
 *
 * Frees the vector_data and metadata_json owned by each event and clears
 * the pointers (so a repeated call is a no-op). Does not free the @p events
 * array itself (which is caller-supplied storage).
 *
 * @param events Array of events previously filled by cdc_poll().
 * @param count  Number of events returned by cdc_poll().
 */
void cdc_free_events(GV_CDCEvent *events, size_t count);

/**
 * @brief Get a cursor pointing to the latest position in the stream.
 *
 * A subsequent cdc_poll() with this cursor will return only events
 * published after this call.
 *
 * @param stream CDC stream.
 * @return Cursor at the current head.
 */
GV_CDCCursor cdc_get_cursor(const GV_CDCStream *stream);

/**
 * @brief Construct a cursor from an explicit sequence number.
 *
 * @param seq Sequence number.
 * @return Cursor positioned at @p seq.
 */
GV_CDCCursor cdc_cursor_from_sequence(uint64_t seq);

/**
 * @brief Return the number of events available after @p cursor.
 *
 * @param stream CDC stream.
 * @param cursor Current consumer position.
 * @return Number of pending events, or 0 on error.
 */
size_t cdc_pending_count(const GV_CDCStream *stream, const GV_CDCCursor *cursor);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_CDC_H */
