#ifndef GIGAVECTOR_STORAGE_DB_INTERNAL_H
#define GIGAVECTOR_STORAGE_DB_INTERNAL_H

/* Internal cross-module helpers shared between db_*.c translation units.
   Not part of the public API. */

#include "storage/database.h"
#include <stdint.h>
#include "admin/cdc.h"
#include "admin/webhook.h"
#include "core/id_bitmap.h"

/* db_stats.c */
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

/* db_resource.c */
int  db_check_resource_limits(GV_Database *db, size_t additional_vectors,
                               size_t additional_memory);
void db_increment_concurrent_ops(GV_Database *db);
void db_decrement_concurrent_ops(GV_Database *db);
/** Admit one operation against max_concurrent_operations; returns 0 when admitted. */
int  db_try_begin_op(GV_Database *db);
/** Check max_vectors/max_memory for @p additional_vectors; caller holds the write lock. */
int  db_check_capacity_locked(GV_Database *db, size_t additional_vectors);

/* db_core (database.c) <-> db_io.c / db_maintenance.c */
void db_refresh_count(GV_Database *db);
int  db_save_locked(const GV_Database *db, const char *filepath);

char *db_build_wal_path(const char *filepath);
int   db_replay_wal(GV_Database *db);

int db_write_header(FILE *out, uint32_t dimension, uint64_t count,
                    uint32_t version, uint64_t checkpoint_gen);
void db_fill_ivfdisk_search_vectors(GV_Database *db, GV_SearchResult *results,
                                    int n);
int db_diskann_search(GV_Database *db, const float *query, size_t k,
                      GV_SearchResult *results, GV_DistanceType distance_type,
                      const GV_IdBitmap *allowed);
int db_diskann_range_search(GV_Database *db, const float *query, float radius,
                            GV_SearchResult *results, size_t max_results,
                            GV_DistanceType distance_type);

void db_normalize_vector(GV_Vector *vector);
void db_wal_batch_begin(void);
int db_wal_batch_end(void);
/** 1 while the calling thread is inside a WAL batch. */
int db_wal_batch_active(void);
/** Publish (@p durable) or cancel the change events this thread deferred during its batch. */
void db_emit_flush_deferred(int durable);
int db_add_vector_with_rich_metadata_at(GV_Database *db, const float *data, size_t dimension,
                                        const char *const *metadata_keys,
                                        const char *const *metadata_values,
                                        size_t metadata_count, size_t *out_index);
/** SoA storage that holds the active index's rows. */
GV_SoAStorage *db_row_store(const GV_Database *db);
/** Next slot (vector id) the active index assigns; caller holds a lock. */
size_t db_slot_count(const GV_Database *db);
/** 1 when all @p n floats are finite. */
int db_vector_is_finite(const float *data, size_t n);
/** Apply one insert to the index without logging it; write lock held. */
int db_insert_locked(GV_Database *db, const float *data, size_t dimension,
                     const char *const *keys, const char *const *values, size_t count,
                     int log_routes, GV_WAL **owed, size_t *out_slot);
/** Delete @p vector_index from the index and metadata index without logging; write lock held. */
int db_delete_slot_locked(GV_Database *db, size_t vector_index);
/** 1 if row @p id is live: not deleted and visible at the latest committed version (lock held). */
int db_row_live_locked(const GV_Database *db, const GV_SoAStorage *rows, size_t id);

/** Resolves a row under the held write lock; 0 with *slot set, -1 if absent. */
typedef int (*GV_DbSlotResolver)(GV_Database *db, void *ctx, size_t *slot);

/** Resolve and delete one row under a single write lock, so no compaction renumbers it between. */
int db_delete_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx);

/** Resolve and merge metadata into one row under a single write lock. */
int db_update_metadata_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx,
                                const char *const *keys, const char *const *values, size_t n);

/** Insert one vector and map @p point_id to its slot under the same write lock. */
int db_add_vector_with_rich_metadata_id(GV_Database *db, const char *point_id, const float *data,
                                        size_t dimension, const char *const *keys,
                                        const char *const *values, size_t count, size_t *out_index);
/** Insert a sparse row (write lock held), logging it unless replaying; *out_slot gets its slot. */
int db_sparse_insert_locked(GV_Database *db, const uint32_t *indices, const float *values,
                            size_t nnz, const char *const *keys, const char *const *vals,
                            size_t count, size_t *out_slot);
/** 0 when @p vector_index names a live row (bounds + tombstone); write lock held. */
int db_validate_slot_locked(const GV_Database *db, size_t vector_index);
/** fsync a deferred WAL write now, or defer it to the enclosing WAL batch. */
int db_wal_settle(GV_WAL *wal);
/** Toggle thread-local deferred HNSW linking in db_insert_locked; returns the previous value. */
int db_set_hnsw_defer_link(int on);
/** Link deferred HNSW rows under the read lock; caller holds no db lock. */
int db_hnsw_link_slots(GV_Database *db, const size_t *slots, size_t n);
/** Hand freshly reserved HNSW rows to the background linker, or link @p slots now when async indexing is off. */
void db_hnsw_link_later(GV_Database *db, const size_t *slots, size_t n);
/** Stop and join the background linker; caller holds no db lock. */
void db_linker_stop(GV_Database *db);

/** @brief Open db->wal for the current checkpoint generation and apply the sync period. */
GV_WAL *db_wal_open(GV_Database *db);
void db_emit_change(GV_Database *db, GV_CDCEventType cdc_type,
                     GV_EventType event_type, size_t index,
                     const float *data, size_t dimension);
/** Reserve the CDC sequence for a change applied under the write lock (0 when no CDC stream). */
uint64_t db_cdc_reserve_locked(GV_Database *db);
/** Abandon a CDC sequence from db_cdc_reserve_locked whose change was not committed. */
void db_cdc_cancel(GV_Database *db, uint64_t seq);
/** db_emit_change publishing under the sequence reserved inside the write lock (0 = assign now). */
void db_emit_change_seq(GV_Database *db, uint64_t seq, GV_CDCEventType cdc_type,
                        GV_EventType event_type, size_t index, const float *data, size_t dimension);

#endif
