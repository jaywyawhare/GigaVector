#ifndef GIGAVECTOR_GV_WAL_H
#define GIGAVECTOR_GV_WAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_WAL GV_WAL;

/**
 * @brief Open (or create) a WAL file for a database.
 *
 * The WAL records the database dimension inside its header; opening will
 * validate that the on-disk WAL matches the expected dimension.
 *
 * @param path Filesystem path to the WAL file.
 * @param dimension Expected vector dimension.
 * @param index_type Index type identifier (as uint32_t); validated when nonzero.
 * @return Allocated WAL handle or NULL on failure.
 */
GV_WAL *wal_open(const char *path, size_t dimension, uint32_t index_type);

/**
 * @brief Append an insert operation to the WAL.
 *
 * The vector payload and optional single metadata key/value are persisted.
 *
 * @param wal WAL handle; must be non-NULL.
 * @param data Vector data array.
 * @param dimension Number of elements in @p data.
 * @param metadata_key Optional metadata key; NULL to skip.
 * @param metadata_value Optional metadata value; NULL if key is NULL.
 * @return 0 on success, -1 on I/O or validation failure.
 */
int wal_append_insert(GV_WAL *wal, const float *data, size_t dimension,
                         const char *metadata_key, const char *metadata_value);

/**
 * @brief Append an insert record with any number of metadata pairs.
 * @param wal WAL handle; must be non-NULL.
 * @param data Vector data array.
 * @param dimension Number of elements in @p data.
 * @param metadata_keys Array of metadata keys; NULL if count is 0.
 * @param metadata_values Array of metadata values; NULL if count is 0.
 * @param metadata_count Number of metadata entries (must match array lengths).
 * @return 0 on success, -1 on I/O or validation failure.
 */
int wal_append_insert_rich(GV_WAL *wal, const float *data, size_t dimension,
                               const char *const *metadata_keys, const char *const *metadata_values,
                               size_t metadata_count);

/**
 * @brief Append a delete operation to the WAL.
 *
 * Records the deletion of a vector by its index (insertion order).
 *
 * @param wal WAL handle; must be non-NULL.
 * @param vector_index Index of the vector to delete (0-based insertion order).
 * @return 0 on success, -1 on I/O or validation failure.
 */
int wal_append_delete(GV_WAL *wal, size_t vector_index);

/**
 * @brief Append an update operation to the WAL.
 *
 * Records the update of a vector by its index (insertion order).
 * The vector payload and optional metadata are persisted.
 *
 * @param wal WAL handle; must be non-NULL.
 * @param vector_index Index of the vector to update (0-based insertion order).
 * @param data Vector data array.
 * @param dimension Number of elements in @p data.
 * @param metadata_keys Array of metadata keys; NULL if count is 0.
 * @param metadata_values Array of metadata values; NULL if count is 0.
 * @param metadata_count Number of metadata entries (must match array lengths).
 * @return 0 on success, -1 on I/O or validation failure.
 */
int wal_append_update(GV_WAL *wal, size_t vector_index, const float *data, size_t dimension,
                         const char *const *metadata_keys, const char *const *metadata_values,
                         size_t metadata_count);

/**
 * @brief Append an IVFDisk posting-list assignment (audit / replication hook).
 */
int wal_append_ivfdisk_append(GV_WAL *wal, uint64_t head_id, uint64_t vector_id,
                              const float *data, size_t dimension);

/**
 * @brief Append and flush a plain insert record WITHOUT the fsync durability barrier.
 *
 * Returns 1 when the caller must invoke wal_fsync_deferred() before reporting success, 0 when the record falls inside
 * the wal_set_sync_interval() window, and -1 on error. The caller serialises appends (db->wal_mutex).
 */
int wal_append_insert_deferred(GV_WAL *wal, const float *data, size_t dimension,
                                   const char *metadata_key, const char *metadata_value);

/** @brief Deferred-fsync variant of wal_append_insert_rich (see wal_append_insert_deferred). */
int wal_append_insert_rich_deferred(GV_WAL *wal, const float *data, size_t dimension,
                                    const char *const *metadata_keys,
                                    const char *const *metadata_values, size_t metadata_count);

/** @brief Deferred-fsync variant of wal_append_delete (see wal_append_insert_deferred). */
int wal_append_delete_deferred(GV_WAL *wal, size_t vector_index);

/** @brief Deferred-fsync variant of wal_append_update (see wal_append_insert_deferred). */
int wal_append_update_deferred(GV_WAL *wal, size_t vector_index, const float *data,
                               size_t dimension, const char *const *metadata_keys,
                               const char *const *metadata_values, size_t metadata_count);

/**
 * @brief Complete a deferred append by fsync'ing the WAL; returns 0 on success.
 *
 * Safe to call off the DB write lock: it is serialized against wal_truncate().
 */
int wal_fsync_deferred(GV_WAL *wal);

/** The records a writer still has to see durable before it reports success; keeps the log alive. Zeroed: none. */
typedef struct {
    GV_WAL *wal;
    uint64_t seq;  /**< Last record of the writer. */
    int lost;      /**< Records of another log that were owed before could not be made durable. */
} GV_WalOwed;

/** Told once whether records are durable: @p rc is 0 or -1. */
typedef void (*GV_WalDone)(void *arg, int rc);

/** @brief Note that the newest record of @p wal is owed too; the caller holds a lock that keeps @p wal open. */
void wal_owe(GV_WalOwed *owed, GV_WAL *wal);

/** @brief Move what @p from owes to @p into. */
void wal_owed_join(GV_WalOwed *into, GV_WalOwed *from);

/** @brief Owe nothing any more, without waiting. */
void wal_forget(GV_WalOwed *owed);

/** @brief Wait until the owed records are durable and owe nothing; 0 or -1. Call it without holding a database lock. */
int wal_settle(GV_WalOwed *owed);

/**
 * @brief Have the log's own thread call @p done once the owed records are durable or lost, and owe nothing.
 * @return 0, or -1 with nothing changed: the caller has to wait itself.
 */
int wal_settle_later(GV_WalOwed *owed, GV_WalDone done, void *arg);

/**
 * @brief Whether a flush/fsync has failed on @p wal; a failed WAL rejects further appends.
 * @param wal WAL handle (NULL reports 0).
 * @return 1 if failed, 0 otherwise.
 */
int wal_is_failed(const GV_WAL *wal);

/** @brief Latch @p wal failed so it rejects appends until the next successful truncate. */
void wal_poison(GV_WAL *wal);

/**
 * @brief Append a whole transaction, dense inserts without metadata and deletes by index, as ONE atomic record.
 *
 * Replay applies it all or not at all: a torn or CRC-mismatched record at the tail is discarded in full.
 *
 * @return 0 on success, -1 on error.
 */
int wal_append_txn(GV_WAL *wal, const float *const *inserts, size_t dimension,
                   size_t n_inserts, const uint64_t *delete_indices, size_t n_deletes);

/**
 * @brief Replay a WAL file by invoking a callback for every insert record.
 *
 * The callback is responsible for applying the operation to the in-memory
 * database. Replay stops on the first error.
 *
 * @param path WAL file path.
 * @param expected_dimension Dimension the WAL must match.
 * @param expected_index_type Index type; validated when nonzero (skipped for old WALs).
 * @param on_insert Callback invoked per insert record; must return 0 on success.
 *                   For vectors with multiple metadata entries, this callback may be
 *                   called multiple times (once per metadata entry) or with a vector
 *                   that has all metadata. The implementation handles both cases.
 * @return 0 on success, -1 on I/O or validation failure, or if the callback fails.
 */
int wal_replay(const char *path, size_t expected_dimension,
                  int (*on_insert)(void *ctx, const float *data, size_t dimension,
                                   const char *metadata_key, const char *metadata_value),
                  void *ctx, uint32_t expected_index_type);

/**
 * @brief Replay a WAL file, handing each record with all its metadata pairs to the callback of its type.
 * @param path WAL file path.
 * @param expected_dimension Dimension the WAL must match.
 * @param expected_index_type Index type; validated when nonzero (skipped for old WALs).
 * @param on_insert Callback invoked per insert record; must return 0 on success.
 * @param on_delete Optional callback invoked per delete record; NULL to skip.
 * @param on_update Optional callback invoked per update record; NULL to skip.
 * @param ctx Caller context passed to all callbacks.
 * @return 0 on success, -1 on I/O or validation failure, or if a callback fails.
 */
int wal_replay_rich(const char *path, size_t expected_dimension,
                       int (*on_insert)(void *ctx, const float *data, size_t dimension,
                                        const char *const *metadata_keys, const char *const *metadata_values,
                                        size_t metadata_count),
                       int (*on_delete)(void *ctx, size_t vector_index),
                       int (*on_update)(void *ctx, size_t vector_index, const float *data,
                                        size_t dimension, const char *const *metadata_keys,
                                        const char *const *metadata_values, size_t metadata_count),
                       int (*on_ivfdisk_append)(void *ctx, uint64_t head_id, uint64_t vector_id,
                                                const float *data, size_t dimension),
                       void *ctx, uint32_t expected_index_type);

/**
 * @brief Human-readable dump of WAL contents for debugging.
 *
 * Prints one line per insert record to @p out. Header validation must succeed
 * (magic, version, dimension) or -1 is returned.
 *
 * @param path WAL file path.
 * @param expected_dimension Expected vector dimension (must match the WAL).
 * @param expected_index_type Expected index type; 0 to skip (for old WALs).
 * @param out Output stream; must be non-NULL (e.g., stdout).
 * @return 0 on success, -1 on error.
 */
int wal_dump(const char *path, size_t expected_dimension, uint32_t expected_index_type, FILE *out);

/**
 * @brief Close a WAL handle.
 *
 * Safe to call with NULL; flushes pending data.
 *
 * @param wal WAL handle.
 */
void wal_close(GV_WAL *wal);

/**
 * @brief First half of wal_close(): sync and close the files, so the path can be opened again while others still hold
 *        what they owe to @p wal. Caller excludes appends; wal_close() must follow.
 */
void wal_retire(GV_WAL *wal);

/**
 * @brief Set the fsync interval in records (group commit), after flushing what is pending.
 *
 * 1 (default) fsyncs every record; N risks losing up to the last N - 1 records on power loss.
 */
void wal_set_sync_interval(GV_WAL *wal, size_t interval);

/**
 * @brief Sync the log every @p ms on a background thread instead of per append (0 = per append).
 * @return 0, or -1 when the initial sync or the thread start fails.
 */
int wal_set_sync_period_ms(GV_WAL *wal, unsigned ms);

/** @brief Current sync period in milliseconds (0 = every append durable). */
unsigned wal_get_sync_period_ms(const GV_WAL *wal);

/** @brief Current fsync interval in records (1 = every record durable; 0 for NULL). */
size_t wal_get_sync_interval(const GV_WAL *wal);

/**
 * @brief Truncate the WAL file (used after successful checkpoint/save).
 *
 * @param path WAL file path.
 * @return 0 on success, -1 on error.
 */
int wal_reset(const char *path);

/**
 * @brief Reset an open WAL file to an empty log with a fresh header.
 * @param wal WAL handle; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int wal_truncate(GV_WAL *wal);

/** @brief Open a WAL like wal_open; a newly created (or header-only legacy) log records checkpoint generation @p gen. */
GV_WAL *wal_open_gen(const char *path, size_t dimension, uint32_t index_type, uint64_t gen);

/** @brief Atomically replace the WAL with an empty log stamped with checkpoint generation @p gen; marks the WAL failed on error. */
int wal_truncate_gen(GV_WAL *wal, uint64_t gen);

/** @brief Checkpoint generation the open WAL was last truncated for (header for v5+, legacy .ckptgen sidecar before). */
uint64_t wal_generation(const GV_WAL *wal);

/**
 * @brief Write the empty log wal_rotate() switches to and make everything appended so far durable; blocks nobody.
 * @return 0, or -1 when no rotation can follow.
 */
int wal_rotate_prepare(GV_WAL *wal);

/** First byte of a COMPACT record. */
#define GV_WAL_TYPE_COMPACT 10u

/** Largest log header of any version; a durable mark no higher covers no record. */
#define GV_WAL_HEADER_MAX 48u

/**
 * @brief Seal the log as wal_segment_path(path, generation) and continue in an empty one of the next generation.
 *
 * No fsync happens here: the next group commit makes the sealed log and both renames durable before it
 * acknowledges anything written to the new log. Appends must be excluded and wal_rotate_prepare() must have run.
 * @return 0, or -1 with the old log still in use.
 */
int wal_rotate(GV_WAL *wal);

/** @brief Wait until a finished wal_rotate() is durable; 0 or -1. */
int wal_settle_rotation(GV_WAL *wal);

/** @brief 1 when @p wal holds at least one record. */
int wal_has_records(const GV_WAL *wal);

/** @brief Name of the sealed log of generation @p gen of the log at @p path; 0 or -1. */
int wal_segment_path(const char *path, uint64_t gen, char *out, size_t size);

/** @brief 1 when the sealed log of generation @p gen exists. */
int wal_segment_exists(const char *path, uint64_t gen);

/** @brief Remove the sealed logs older than generation @p gen, oldest first. */
void wal_drop_segments(const char *path, uint64_t gen);

/**
 * @brief Read the header of the log file at @p path; any output may be NULL.
 * @param prev_end Bytes in the log it continues, 0 = none.
 * @param durable The durable mark.
 * @param first_entry Entries logged before this file.
 * @return 0 or -1.
 */
int wal_segment_info(const char *path, uint64_t *gen, uint64_t *prev_end, uint64_t *durable, uint64_t *first_entry);

/** @brief Read the vector dimension and index type the log file at @p path was written with; 0 or -1. */
int wal_file_shape(const char *path, uint32_t *dimension, uint32_t *index_type);

/**
 * @brief Append a COMPACT record: rows with a nonzero @p drop byte leave and the others close the gaps in order.
 * @param deferred Set to 1 when the caller owes a wal_fsync_deferred().
 * @return 0 or -1.
 */
int wal_append_compact(GV_WAL *wal, const uint8_t *drop, size_t rows, int *deferred);

/** @brief Expand the run lengths of a COMPACT record into one byte per row; -1 when they do not cover @p rows rows. */
int wal_compact_runs(const uint8_t *runs, size_t len, size_t rows, uint8_t *drop);

/** @brief Read the legacy "<wal_path>.ckptgen" sidecar of a pre-v5 WAL; 0 if missing or corrupt. */
uint64_t wal_read_ckpt_gen(const char *wal_path);

/**
 * @brief Count WAL records in a file (excluding header).
 */
uint64_t wal_count_entries(const char *path);

/**
 * @brief Current on-disk size of the WAL in bytes (0 if closed/NULL).
 *
 * Used to drive size-based checkpointing and memory accounting.
 */
uint64_t wal_size(const GV_WAL *wal);

/**
 * @brief Read one WAL record by zero-based entry index.
 *
 * On success @p out_buf receives a gv_alloc'd buffer the caller must release
 * with gv_free (not libc free).
 *
 * @return 0 on success, -1 on error or if index out of range.
 */
int wal_read_entry_at(const char *path, uint64_t entry_index, uint8_t *out_type,
                      uint8_t **out_buf, size_t *out_len);

/**
 * @brief Positions wal_read_position() can serve for the log at @p path, counted over every log since the first one.
 *
 * Unlike the index wal_read_entry_at() takes, a position stays the same when a checkpoint starts a new log.
 * @param first Oldest position left; earlier entries were checkpointed away.
 * @param end One past the position of the last entry.
 */
void wal_positions(const char *path, uint64_t *first, uint64_t *end);

/**
 * @brief Read the record at position @p pos (see wal_positions()) from the live log or the one sealed before it.
 * @return 0, 1 when a checkpoint dropped that entry, -1 when it does not exist yet or cannot be read.
 */
int wal_read_position(const char *path, uint64_t pos, uint8_t *out_type, uint8_t **out_buf, size_t *out_len);

/**
 * @brief Append a pre-serialized WAL record (type byte + payload + optional CRC).
 */
int wal_append_raw(GV_WAL *wal, const uint8_t *record, size_t len);

/**
 * @brief Parse and apply one WAL record buffer via replay callbacks.
 */
int wal_apply_record_buffer(const uint8_t *record, size_t len, int has_crc,
                            size_t expected_dimension,
                            int (*on_insert)(void *ctx, const float *data, size_t dimension,
                                             const char *const *metadata_keys,
                                             const char *const *metadata_values,
                                             size_t metadata_count),
                            int (*on_delete)(void *ctx, size_t vector_index),
                            int (*on_update)(void *ctx, size_t vector_index,
                                             const float *data, size_t dimension,
                                             const char *const *metadata_keys,
                                             const char *const *metadata_values,
                                             size_t metadata_count),
                            int (*on_ivfdisk_append)(void *ctx, uint64_t head_id, uint64_t vector_id,
                                                     const float *data, size_t dimension),
                            void *ctx);

#define GV_WAL_SLOT_NONE UINT64_MAX

/**
 * @brief Callbacks driven by wal_replay_ops() / wal_apply_record_ops(); NULL callbacks skip.
 */
typedef struct {
    int (*on_insert)(void *ctx, uint64_t slot, const float *data, size_t dimension,
                     const char *const *metadata_keys, const char *const *metadata_values,
                     size_t metadata_count);
    int (*on_delete)(void *ctx, size_t vector_index);
    int (*on_update)(void *ctx, size_t vector_index, const float *data, size_t dimension,
                     const char *const *metadata_keys, const char *const *metadata_values,
                     size_t metadata_count);
    int (*on_ivfdisk_append)(void *ctx, uint64_t head_id, uint64_t vector_id,
                             const float *data, size_t dimension);
    int (*on_sparse_insert)(void *ctx, uint64_t slot, const uint32_t *indices,
                            const float *values, size_t nnz, const char *const *metadata_keys,
                            const char *const *metadata_values, size_t metadata_count);
    int (*on_sparse_meta)(void *ctx, uint64_t slot, const char *const *metadata_keys,
                          const char *const *metadata_values, size_t metadata_count);
    int (*on_compact)(void *ctx, uint64_t rows, const uint8_t *runs, size_t runs_len);
} GV_WALReplayOps;

/** @brief Deferred-fsync sparse row insert at @p slot (indices must be < the WAL dimension). */
int wal_append_sparse_insert_at_deferred(GV_WAL *wal, uint64_t slot, const uint32_t *indices,
                                         const float *values, size_t nnz,
                                         const char *const *metadata_keys,
                                         const char *const *metadata_values, size_t metadata_count);

/** @brief Deferred-fsync merge of metadata pairs into the sparse row at @p slot. */
int wal_append_sparse_meta_deferred(GV_WAL *wal, uint64_t slot, const char *const *metadata_keys,
                                    const char *const *metadata_values, size_t metadata_count);

/** @brief wal_append_insert_at_deferred() that also deletes the row at @p old_slot: recovery sees both changes or neither. */
int wal_append_replace_at_deferred(GV_WAL *wal, uint64_t slot, uint64_t old_slot, const float *data,
                                   size_t dimension, const char *const *metadata_keys,
                                   const char *const *metadata_values, size_t metadata_count);

/** @brief Deferred-fsync INSERT record that carries the slot the insert was assigned. */
int wal_append_insert_at_deferred(GV_WAL *wal, uint64_t slot, const float *data, size_t dimension,
                                  const char *const *metadata_keys,
                                  const char *const *metadata_values, size_t metadata_count);

/** @brief Durable (fsync'd) variant of wal_append_insert_at_deferred(). */
int wal_append_insert_at(GV_WAL *wal, uint64_t slot, const float *data, size_t dimension,
                         const char *const *metadata_keys, const char *const *metadata_values,
                         size_t metadata_count);

/**
 * @brief Append a whole transaction as one atomic record, with the slot of every insert.
 * @param slots Slot per insert, or NULL for a slot-less TXN record.
 * @return As wal_append_insert_deferred().
 */
int wal_append_txn_at_deferred(GV_WAL *wal, const float *const *inserts, const uint64_t *slots,
                               size_t dimension, size_t n_inserts,
                               const uint64_t *delete_indices, size_t n_deletes);

/** @brief Deferred-fsync variant of wal_append_ivfdisk_append (see wal_append_insert_deferred). */
int wal_append_ivfdisk_append_deferred(GV_WAL *wal, uint64_t head_id, uint64_t vector_id,
                                       const float *data, size_t dimension);

/** @brief Current end-of-log offset, to pass to wal_rollback(). */
uint64_t wal_mark(const GV_WAL *wal);

/**
 * @brief Drop every record appended after @p mark; caller serializes appends.
 * @return 0 on success, -1 on error.
 */
int wal_rollback(GV_WAL *wal, uint64_t mark);

/**
 * @brief Replay a WAL file through @p ops, truncating a torn trailing record.
 * @return 0 on success, -1 on I/O, validation or callback failure.
 */
int wal_replay_ops(const char *path, size_t expected_dimension, const GV_WALReplayOps *ops,
                   void *ctx, uint32_t expected_index_type);

/** @brief wal_replay_ops() that also reports where the intact records of the log end. */
int wal_replay_segment(const char *path, size_t expected_dimension, const GV_WALReplayOps *ops,
                       void *ctx, uint32_t expected_index_type, uint64_t *end_out);

/** @brief Create or replace the log at @p path with an empty one of generation @p gen continuing a log of @p prev_end bytes; 0 or -1. */
int wal_start_after(const char *path, size_t dimension, uint32_t index_type, uint64_t gen, uint64_t prev_end);

/**
 * @brief Validate one serialized WAL record in full, then apply it through @p ops.
 * @return 0 on success, -1 if the record is malformed, -2 if a callback failed.
 */
int wal_apply_record_ops(const uint8_t *record, size_t len, int has_crc,
                         size_t expected_dimension, const GV_WALReplayOps *ops, void *ctx);

#ifdef __cplusplus
}
#endif

#endif
