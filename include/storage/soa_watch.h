#ifndef GIGAVECTOR_GV_SOA_WATCH_H
#define GIGAVECTOR_GV_SOA_WATCH_H

#include <stddef.h>
#include <stdint.h>

#include "core/types.h"
#include "schema/metadata.h"
#include "storage/soa_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Lets a long read of a shared structure happen in short holds of its owner's lock. */
typedef struct {
    void (*enter)(void *ctx);
    void (*leave)(void *ctx);
    void *ctx;
} GV_ReadGate;

/** What changed about a watched row. */
enum {
    GV_SOA_CHANGED_VECTOR = 1,
    GV_SOA_CHANGED_META = 2,
    GV_SOA_CHANGED_STATE = 4  /**< Tombstone or MVCC version. */
};

typedef struct {
    size_t row;
    float *vector;          /**< Vector before the first change, or NULL. */
    GV_Metadata *metadata;  /**< Metadata before the first change when what has GV_SOA_CHANGED_META. */
    unsigned what;
} GV_SoAChange;

/** Changes made to the first rows of a storage since the watch began. */
typedef struct GV_SoAWatch {
    size_t rows;            /**< Only rows below this are recorded. */
    int keep;               /**< Keep the old vectors and metadata, not just the row numbers. */
    int failed;             /**< A change could not be recorded. */
    uint32_t *slots;        /**< Open-addressing table of change index + 1. */
    size_t mask;
    GV_SoAChange *list;
    size_t count, cap;
} GV_SoAWatch;

/** @brief Start recording changes to the current rows of @p st; writers excluded. 0 or -1. */
int soa_watch_begin(GV_SoAStorage *st, GV_SoAWatch *w, int keep);

/** @brief Stop recording and free what was kept; writers excluded. */
void soa_watch_end(GV_SoAStorage *st, GV_SoAWatch *w);

/** @brief Hand the recorded changes to @p out and start over, now for all current rows; writers excluded. 0 or -1. */
int soa_watch_take(GV_SoAStorage *st, GV_SoAWatch *w, GV_SoAChange **out, size_t *n);

/** @brief Copy the vectors rows [@p i, @p i + @p n) had when the watch began; writers excluded. 0 or -1. */
int soa_watch_read_rows(const GV_SoAStorage *st, const GV_SoAWatch *w, size_t i, size_t n, float *out);

/**
 * @brief Write the vectors and metadata the watched rows had when the watch began as snapshot sections.
 * @param on_meta Called outside the gate with each row's serialized metadata (count, then length-prefixed strings), or NULL.
 * @return 0 or -1.
 */
int soa_watch_write_sections(const GV_SoAStorage *st, const GV_SoAWatch *w, const GV_ReadGate *gate, GV_PfWriter *out,
                             uint32_t vec_id, uint32_t off_id, uint32_t meta_id,
                             int (*on_meta)(void *ctx, size_t row, const uint8_t *p, size_t len), void *ctx);

/** @brief Vector @p row had when the watch began if it changed since, else NULL; writers excluded. */
const float *soa_watch_old_vector(const GV_SoAWatch *w, size_t row);

/** @brief Record that row @p index is about to change; called by the storage's own mutators. */
void soa_watch_note(GV_SoAStorage *st, size_t index, unsigned what);

/** @brief Free a row's metadata slot value, which may be NULL or still in the snapshot. */
static inline void soa_metadata_free(GV_Metadata *metadata) {
    if (metadata != GV_SOA_META_LAZY) metadata_free(metadata);
}

#ifdef __cplusplus
}
#endif

#endif
