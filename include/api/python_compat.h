#pragma once

#include "storage/database.h"
#include "admin/replication.h"
#include "storage/wal.h"

#ifdef __cplusplus
extern "C" {
#endif

GV_Database *gv_db_open(const char *filepath, size_t dimension, GV_IndexType index_type);
GV_Database *gv_db_open_with_metric(const char *filepath, size_t dimension, GV_IndexType index_type, GV_DistanceType metric);
void gv_db_close(GV_Database *db);

int gv_db_add_vector(GV_Database *db, const float *data, size_t dimension);
int gv_db_add_vector_with_metadata(GV_Database *db, const float *data, size_t dimension,
                                   const char *metadata_key, const char *metadata_value);

int gv_db_search(const GV_Database *db, const float *query_data, size_t k,
                 GV_SearchResult *results, GV_DistanceType distance_type);

int gv_db_save(const GV_Database *db, const char *filepath);
int gv_db_delete_vector_by_index(GV_Database *db, size_t vector_index);
/** Batch insert with per-item status; forwards to db_add_vectors_ex(). */
int gv_db_add_vectors_ex(GV_Database *db, const GV_BatchItem *items, size_t count,
                         size_t *out_indices, int *out_status);

/** Vector dimension of @p db (0 for NULL). */
size_t gv_database_dimension(const GV_Database *db);
/** Index type of @p db as a GV_IndexType value, -1 for NULL. */
int gv_database_index_type(const GV_Database *db);

#ifdef __cplusplus
}
#endif
