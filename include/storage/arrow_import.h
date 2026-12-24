#ifndef GIGAVECTOR_ARROW_IMPORT_H
#define GIGAVECTOR_ARROW_IMPORT_H

#include <stdint.h>

#include "storage/database.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file arrow_import.h
 * @brief Add rows straight from Arrow columns, through the Arrow C data interface (no Arrow library needed).
 */

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
};

#endif

/**
 * @brief Add every row of one Arrow record batch.
 *
 * @p schema is a struct ("+s"). The vector column is a fixed-size or variable list of float32 or
 * float64. The id column and every other column, which become metadata under their own name, hold
 * strings, integers, floats, booleans or dictionaries of those; any other type refuses the whole
 * batch before a row is added. A null metadata value is left out and a null id adds its row without one.
 *
 * @param schema        Describes @p batch; neither is released here.
 * @param vector_column Name of the vector column.
 * @param id_column     Name of the id column, or NULL when rows have none.
 * @param mode          What to do with ids already in use.
 * @param out_indices   Optional; receives one slot per row, meaningful where the status is GV_BATCH_OK.
 * @param out_status    Optional; receives one GV_BatchStatus per row.
 * @return Rows added, or -1 when the batch is refused or not durable; gv_last_error() says why.
 */
int64_t db_add_arrow(GV_Database *db, const struct ArrowSchema *schema, const struct ArrowArray *batch,
                     const char *vector_column, const char *id_column, GV_IdMode mode,
                     size_t *out_indices, int *out_status);

#ifdef __cplusplus
}
#endif

#endif
