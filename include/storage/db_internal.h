#ifndef GIGAVECTOR_STORAGE_DB_INTERNAL_H
#define GIGAVECTOR_STORAGE_DB_INTERNAL_H

#include "storage/database.h"
#include <stdint.h>
#include "admin/cdc.h"
#include "admin/webhook.h"
#include "core/atomic_file.h"
#include "core/id_bitmap.h"
#include "storage/wal.h"

/** Metadata key that stores a row's string id. */
#define GV_ID_META_KEY "chunk_id"

size_t db_estimate_vector_memory(size_t dimension);
void   db_update_memory_usage(GV_Database *db);
uint64_t db_get_time_us(void);
/** db_record_latency with a caller-supplied wall-clock @p now_us. */
void db_record_latency_at(GV_Database *db, uint64_t latency_us, int is_insert, uint64_t now_us);
/** Events per second over the last GV_RATE_WINDOW_S seconds; caller holds observability_mutex. */
double db_rate_window_rate(const GV_RateWindow *w, uint64_t now_us);
/** Reset rate windows/recall and allocate the latency histograms (db open). */
void db_stats_init(GV_Database *db);
/** Free the latency histograms (db close / open failure). */
void db_stats_fini(GV_Database *db);

int  db_check_resource_limits(GV_Database *db, size_t additional_vectors,
                               size_t additional_memory);
void db_increment_concurrent_ops(GV_Database *db);
void db_decrement_concurrent_ops(GV_Database *db);
/** Admit one operation against max_concurrent_operations; returns 0 when admitted. */
int  db_try_begin_op(GV_Database *db);
/** Check max_vectors/max_memory for @p additional_vectors; caller holds the write lock. */
int  db_check_capacity_locked(GV_Database *db, size_t additional_vectors);

void db_refresh_count(GV_Database *db);
/** Destroy an index of @p type held as an untyped pointer; NULL is allowed. */
void db_index_free(GV_IndexType type, void *index);
/** Free the indexes, metadata index, text index, rows and snapshot of @p db, leaving the pointers dangling. */
void db_free_rows(GV_Database *db);
/** db_save() for a caller that holds maint_mutex and no other lock of @p db. */
int  db_save_held(GV_Database *db, const char *filepath);
/** Called by tests to learn how far a snapshot or compaction got; NULL otherwise. */
extern void (*db_maint_step_hook)(const char *step);
void db_maint_step(const char *step);

char *db_build_wal_path(const char *filepath);
/** Bring @p db up to date from the logs written after its snapshot and open its live log; 0 or -1. */
int   db_recover_log(GV_Database *db);
/** Remove the logs, sealed logs and id sidecars that belong to the database file @p filepath; 0 or -1. */
int   db_remove_sidecars(const char *filepath);
/** Path of the id sidecar that belongs to snapshot generation @p gen of @p filepath; 0 or -1. */
int   db_ids_path(const char *filepath, uint64_t gen, char *out, size_t size);
/**
 * Drop the slots with a nonzero byte in @p drop (one per row, or NULL for every tombstone) while reads and writes go
 * on, then swap in the renumbered rows; caller holds maint_mutex or is recovering. Needs memory for one more copy of
 * the rows that stay and their index, plus the rows written meanwhile. 0 or -1.
 */
int   db_compact_rows(GV_Database *db, const uint8_t *drop);
/** Log deleted rows until @p db has every slot the compaction @p record counts, and sync; the slots held in @p slots. */
int   db_compact_prepare(GV_Database *db, const uint8_t *record, size_t len, size_t *slots);
/** 1 when the logged compaction @p record already ran on @p db, which had @p before slots just before it; 0, or -1. */
int   db_compact_repeated(GV_Database *db, const uint8_t *record, size_t len, size_t before);
/** Make the IVFDISK postings match the rows after recovery, rewriting the @p n rows in @p changed; 0 or -1. */
int   db_ivfdisk_reconcile(GV_Database *db, const size_t *changed, size_t n);

/**
 * @brief Write the DiskANN graph of the rows as they are now to a temp file, as the graph of snapshot @p gen.
 * @return 0, or -1 with nothing to commit when the graph cannot or need not be kept
 */
int db_diskann_graph_begin(const GV_Database *db, uint64_t gen, GV_AtomicFile *af);
/** @brief Put a graph written by db_diskann_graph_begin() in place; 0 or -1. */
int db_diskann_graph_commit(GV_AtomicFile *af);

/** @brief Append the checksum of everything from the position of @p f on, which must be readable and writable; 0 or -1. */
int db_append_crc(FILE *f);

int db_write_header(FILE *out, uint32_t dimension, uint64_t count,
                    uint32_t version, uint64_t checkpoint_gen);
#define GV_DB_SNAPSHOT_MAGIC 0x47564442u
/** Highest version that is one checksummed stream; newer ones are page files (storage/page_file.h). */
#define GV_DB_SNAPSHOT_STREAM_VERSION 8u
/** Page-file snapshot: vectors, graph, metadata, metadata index, id map and pending deletes, mapped at open. */
#define GV_DB_SNAPSHOT_PAGED_VERSION 9u
enum {
    GV_DB_SEC_HEADER = 1,
    GV_DB_SEC_PENDING = 2,
    GV_DB_SEC_META_INDEX = 4,
    GV_DB_SEC_IDS = 8,
    GV_DB_SEC_IVFDISK = 32,
    GV_DB_SEC_ROW_DELETED = 33,
    GV_DB_SEC_ROW_META = 34,
    GV_DB_SEC_ROW_META_OFF = 35,
    GV_DB_SEC_ROW_VECTORS = 36
};
/** Re-add chunk_id -> row entries the id map lacks. */
void db_recover_id_map(GV_Database *db);
/** db_recover_id_map() for rows [@p from, @p to); at least the read lock held. */
void db_recover_id_rows(GV_Database *db, size_t from, size_t to);
int db_diskann_search(GV_Database *db, const float *query, size_t k,
                      GV_SearchResult *results, GV_DistanceType distance_type,
                      const GV_IdBitmap *allowed);
int db_diskann_range_search(GV_Database *db, const float *query, float radius,
                            GV_SearchResult *results, size_t max_results,
                            GV_DistanceType distance_type);

void db_wal_batch_begin(void);
int db_wal_batch_end(void);
/** 1 while the calling thread is inside a WAL batch. */
int db_wal_batch_active(void);
/** 1 when the calling thread's batch has records that are not known durable. */
int db_wal_batch_owes(void);
/**
 * Close a WAL batch without waiting: 1 when @p done will be called, from another thread, once the batch is durable or
 * lost; 0 or -1 when it is settled already, as from db_wal_batch_end().
 */
int db_wal_batch_end_later(GV_WalDone done, void *arg);
/** Close a WAL batch whose records repeat what the log already holds durably: nobody waits for them. */
void db_wal_batch_drop(void);

/** Something to do once a batch is durable (1) or lost (0). */
typedef struct DbOnSettled {
    struct DbOnSettled *next;
    void (*run)(struct DbOnSettled *self, int durable);  /**< Frees @p self. */
} DbOnSettled;
/** Run @p s when the calling thread's batch settles, after those added before it. */
void db_on_settled(DbOnSettled *s);
/** Replace what the calling thread's batch will run with @p list and return it. */
DbOnSettled *db_on_settled_swap(DbOnSettled *list);
/** Run @p list. */
void db_on_settled_run(DbOnSettled *list, int durable);
int db_add_vector_with_rich_metadata_at(GV_Database *db, const float *data, size_t dimension,
                                        const char *const *metadata_keys,
                                        const char *const *metadata_values,
                                        size_t metadata_count, size_t *out_index);
/** SoA storage that holds the active index's rows. */
GV_SoAStorage *db_row_store(const GV_Database *db);
/** Copy one live row and optionally its metadata (any lock held); same codes as db_get_vector_copy(). */
int db_copy_row_locked(const GV_Database *db, size_t index, float *out, GV_Metadata **metadata_out);
/** Next slot (vector id) the active index assigns; caller holds a lock. */
size_t db_slot_count(const GV_Database *db);
/** db_slot_count() for a caller that holds no lock of @p db. */
size_t db_slot_count_shared(const GV_Database *db);
/** 1 when all @p n floats are finite. */
int db_vector_is_finite(const float *data, size_t n);
/** Apply one insert to the index without logging it; write lock held. */
int db_insert_locked(GV_Database *db, const float *data, size_t dimension,
                     const char *const *keys, const char *const *values, size_t count,
                     size_t *out_slot);
/** Delete @p vector_index from the index and metadata index without logging; write lock held. */
int db_delete_slot_locked(GV_Database *db, size_t vector_index);
/** Give @p vector_index a new vector in the index without logging; write lock held. */
int db_index_update(GV_Database *db, size_t vector_index, const float *new_data, size_t dimension);
/** Feed the ids of @p n results to the tiering access tracker so the hot set drives promotion. */
void db_note_accesses(const GV_Database *db, const GV_SearchResult *r, int n);
/** @brief Copy the metadata of row @p index to @p out for the caller to free; 0, or -1 with NULL there. */
int soa_storage_copy_metadata(const GV_SoAStorage *storage, size_t index, GV_Metadata **out);
/** 1 if row @p id is live: not deleted and visible at the latest committed version (lock held). */
int db_row_live_locked(const GV_Database *db, const GV_SoAStorage *rows, size_t id);

/** Resolves a row under the held write lock; 0 with *slot set, -1 if absent. */
typedef int (*GV_DbSlotResolver)(GV_Database *db, void *ctx, size_t *slot);

/** Resolve and delete one row under a single write lock, so no compaction renumbers it between. */
int db_delete_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx);

/** Resolve one row, replace its vector unless @p data is NULL and merge metadata into it, under a single write lock. */
int db_update_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx, const float *data,
                       const char *const *keys, const char *const *values, size_t n);

/** Insert one vector and map @p point_id to its slot under the same write lock. */
int db_add_vector_with_rich_metadata_id(GV_Database *db, const char *point_id, const float *data,
                                        size_t dimension, const char *const *keys,
                                        const char *const *values, size_t count, size_t *out_index);
/** db_add_vectors_ex() that also maps @p ids[i] (NULL entries: no id) to row i under the same write lock. */
int db_insert_batch(GV_Database *db, const GV_BatchItem *items, const char *const *ids, GV_IdMode mode,
                    size_t count, size_t *out_indices, int *out_status);
/** Insert a sparse row (write lock held), logging it unless replaying; *out_slot gets its slot. */
int db_sparse_insert_locked(GV_Database *db, const uint32_t *indices, const float *values,
                            size_t nnz, const char *const *keys, const char *const *vals,
                            size_t count, size_t *out_slot, GV_WalOwed *owed);
/** Account the result of an append, note in @p owed what has to be synced, and drop wal_mutex; 0 or -1. */
int db_log_end(GV_Database *db, int rc_from_append, GV_WalOwed *owed);
/** Drop the WAL records appended after @p mark, whose operation was not applied, and @p owed unless NULL; write lock held. */
void db_wal_undo_locked(GV_Database *db, uint64_t mark, GV_WalOwed *owed);
/** 0 when @p vector_index names a live row (bounds + tombstone); write lock held. */
int db_validate_slot_locked(const GV_Database *db, size_t vector_index);
/** Take the write lock, first waiting out a running snapshot so a queued writer never holds up queries. */
void db_write_lock(GV_Database *db);
/** @brief Take the read lock ahead of writers that have not queued yet, so nonstop writers cannot starve maintenance. */
void db_maint_read_lock(GV_Database *db);
/** Wait until @p owed is durable, or leave it to the enclosing WAL batch; 0 or -1. */
int db_wal_settle(GV_WalOwed *owed);
/** Toggle thread-local deferred HNSW linking in db_insert_locked; returns the previous value. */
int db_set_hnsw_defer_link(int on);
/** Link deferred HNSW rows under the read lock; caller holds no db lock. */
int db_hnsw_link_slots(GV_Database *db, const size_t *slots, size_t n);
/** Hand freshly reserved HNSW rows to the background linker, or link @p slots now when async indexing is off. */
void db_hnsw_link_later(GV_Database *db, const size_t *slots, size_t n);
/** Link whatever is pending: in the background when async indexing is on, before returning otherwise. */
void db_link_resume(GV_Database *db);
/** Defer linker wake-ups until the matching db_link_release, so a batch never waits on its own linking. */
void db_link_hold(void);
/** End a db_link_hold; the outermost release wakes the linker for the rows it held back. */
void db_link_release(void);
/** Link as many rows as are pending now, without chasing concurrent writers; caller holds no db lock. */
void db_link_catch_up(GV_Database *db);
/** Return once the first @p nodes HNSW nodes are linked, or linking them failed; caller holds no db lock. */
void db_link_until(GV_Database *db, size_t nodes);
/** Write the HNSW links side file now; caller holds no db lock. */
void db_links_checkpoint(GV_Database *db);
/** After a log replay: reuse the links side file for every row it still describes; exclusive access. */
void db_links_adopt(GV_Database *db, size_t snapshot_rows, const size_t *changed, size_t n_changed);
/** Stop and join the background linker; caller holds no db lock. */
void db_linker_stop(GV_Database *db);

/** @brief Open db->wal for the current checkpoint generation and apply the sync period. */
GV_WAL *db_wal_open(GV_Database *db);
/** Reserve the CDC sequence for a change applied under the write lock (0 when no CDC stream). */
uint64_t db_cdc_reserve_locked(GV_Database *db);
/** Abandon a CDC sequence from db_cdc_reserve_locked whose change was not committed. */
void db_cdc_cancel(GV_Database *db, uint64_t seq);
/** Tell the CDC stream and webhooks of a change, under the sequence reserved inside the write lock (0 = assign now). */
void db_emit_change_seq(GV_Database *db, uint64_t seq, GV_CDCEventType cdc_type,
                        GV_EventType event_type, size_t index, const float *data, size_t dimension);
/**
 * End a one-row change made under the write lock inside a WAL batch: release both and publish the change when
 * @p status is 0. Returns @p status, or -1 when the log could not be synced.
 */
int db_finish_change(GV_Database *db, int status, GV_CDCEventType cdc_type, GV_EventType event_type,
                     size_t index, const float *data, size_t dimension);

/** @brief 1 when @p a and @p b name the same file (canonical paths when resolvable). */
int db_same_file(const char *a, const char *b);

#endif
