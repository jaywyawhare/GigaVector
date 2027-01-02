/**
 * @file collections.h
 * @brief Named, isolated databases of one directory, opened on demand with a limit on open ones.
 * Files follow the namespace layout: <name>.manifest.json describes a collection and
 * <name>.gvdb holds it, so a namespace manager can load the same directory.
 */
#ifndef GIGAVECTOR_GV_COLLECTIONS_H
#define GIGAVECTOR_GV_COLLECTIONS_H

#include <stddef.h>
#include <stdint.h>

#include "storage/database.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GV_COLLECTION_NAME_MAX 63u
#define GV_COLLECTION_FIELD_MAX 128u
#define GV_COLLECTION_DIMENSION_MAX 65536u

typedef struct GV_Collections GV_Collections;
typedef struct GV_Collection GV_Collection;

typedef enum {
    GV_COLLECTION_OK = 0,
    GV_COLLECTION_NOT_FOUND = -1,
    GV_COLLECTION_EXISTS = -2,
    GV_COLLECTION_INVALID = -3,
    GV_COLLECTION_BUSY = -4,        /**< Every open collection is in use and the limit is reached. */
    GV_COLLECTION_ERROR = -5
} GV_CollectionStatus;

typedef struct {
    char name[GV_COLLECTION_NAME_MAX + 1];
    size_t dimension;
    GV_IndexType index_type;
    size_t max_vectors;                         /**< 0 = unlimited. */
    size_t max_memory_bytes;                    /**< 0 = unlimited. */
    char text_field[GV_COLLECTION_FIELD_MAX];   /**< Metadata field for text search, "" = none. */
    uint64_t created_at;                        /**< Unix seconds. */
} GV_CollectionSpec;

typedef struct {
    size_t max_open;                            /**< Databases open at once (0 -> 64); see collections_set_saver(). */
    int (*attach)(GV_Database *db, const GV_CollectionSpec *spec, void *ctx); /**< Optional, runs after each open; not 0 fails it. */
    void *ctx;
} GV_CollectionsConfig;

/** @brief Serve the collections under @p dir (created when missing); NULL on failure. */
GV_Collections *collections_create(const char *dir, const GV_CollectionsConfig *config);

/** @brief Close every collection (NULL-safe); the caller has released all references. */
void collections_destroy(GV_Collections *c);

/** @brief 1 when @p name is 1..63 characters of [A-Za-z0-9_-] and no reserved device name. */
int collection_name_valid(const char *name);

/** @brief Create a collection from @p spec (created_at is set here). */
GV_CollectionStatus collections_make(GV_Collections *c, const GV_CollectionSpec *spec);

/** @brief Open @p name if needed and take a reference; release it with collection_release(). */
GV_CollectionStatus collections_acquire(GV_Collections *c, const char *name, GV_Collection **out);

/** @brief Take one more reference to a collection the caller already holds. */
void collection_retain(GV_Collection *col);

/** @brief Give a reference back (NULL-safe). */
void collection_release(GV_Collection *col);

/** @brief Drop @p name at once for new callers; its files go when the last reference is released. */
GV_CollectionStatus collections_drop(GV_Collections *c, const char *name);

/** @brief Sorted names of all collections; the caller frees each name and the array. 0 or -1. */
int collections_list(GV_Collections *c, char ***names, size_t *count);

/** @brief Read the description of @p name without opening its database. */
GV_CollectionStatus collections_describe(GV_Collections *c, const char *name, GV_CollectionSpec *out);

/** @brief Call @p fn on every collection that is open now, holding a reference meanwhile. */
void collections_each_open(GV_Collections *c, void (*fn)(GV_Collection *col, void *ctx), void *ctx);

/**
 * @brief Snapshot collections with a long log in the background when they have to close.
 * @p wake(ctx) asks another thread to call collections_save_parked(); it runs under a lock and must not call back.
 * One collection at a time stays open and usable for this, beyond max_open. With @p wake NULL, and while that
 * place is taken, collections close with the log they have. Stop that thread before setting NULL.
 */
void collections_set_saver(GV_Collections *c, void (*wake)(void *ctx), void *ctx);

/** @brief Snapshot the collection waiting for it, if any, then close the longest idle one when one is open too many. */
void collections_save_parked(GV_Collections *c);

/** @brief Number of databases open now. */
size_t collections_open_count(GV_Collections *c);

GV_Database *collection_db(const GV_Collection *col);
const GV_CollectionSpec *collection_spec(const GV_Collection *col);

#ifdef __cplusplus
}
#endif

#endif
