#ifndef GIGAVECTOR_STORAGE_REPL_LOG_H
#define GIGAVECTOR_STORAGE_REPL_LOG_H

#include <stddef.h>
#include <stdint.h>

#include "storage/database.h"

typedef struct GV_ReplLog GV_ReplLog;

typedef int (*GV_ReplLogEntryFn)(void *ctx, uint64_t index, uint64_t term,
                                 const uint8_t *record, size_t len);

/** @brief Open (creating if needed) the replication log beside @p db's WAL; NULL when the db has no WAL. */
GV_ReplLog *repl_log_open(GV_Database *db);

/** @brief Close the log. */
void repl_log_close(GV_ReplLog *log);

/** @brief Replay the log: reports the applied index and each uncommitted entry; cuts a torn tail. */
int repl_log_load(GV_ReplLog *log, uint64_t *applied_out, GV_ReplLogEntryFn fn, void *ctx);

/** @brief Durably append received entry @p index of @p term; returns only once it may be acked. */
int repl_log_append(GV_ReplLog *log, uint64_t index, uint64_t term, const uint8_t *record,
                    size_t len);

/** @brief Durably discard every uncommitted entry with index >= @p from. */
int repl_log_truncate(GV_ReplLog *log, uint64_t from);

/** @brief Durably record that entries below @p applied are applied, compacting the log when idle. */
int repl_log_commit(GV_ReplLog *log, uint64_t applied, int nothing_pending);

/** @brief Durably record that the compaction at @p index is about to run on @p slots slots; the next commit ends it. */
int repl_log_mark_compact(GV_ReplLog *log, uint64_t index, uint64_t slots);

/** @brief 1 when a compaction was marked and no commit followed, with where it is and the slots it started from. */
int repl_log_marked(const GV_ReplLog *log, uint64_t *index, uint64_t *slots);

#endif
