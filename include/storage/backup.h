#ifndef GIGAVECTOR_GV_BACKUP_H
#define GIGAVECTOR_GV_BACKUP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file backup.h
 * @brief Backup and restore utilities for GigaVector.
 *
 * Provides functionality for creating, verifying, and restoring database backups.
 */

struct GV_Database;
typedef struct GV_Database GV_Database;

/* Backup format versions.
 *
 * v1: header + raw vector payload only.
 * v2: v1 + metadata section after the vectors:
 *       uint32_t meta_present; then `vector_count` records (u32 count; {len key; len value} * count).
 * v3: v2 + deleted-slot section between vectors and metadata:
 *       uint64_t deleted_count; uint64_t slot_index[deleted_count].
 * v4: full backups are laid out exactly as v3. Incremental backups (flag 0x04) now carry the
 *     full header (sizes + checksum) followed by:
 *       uint64_t base_vector_count; uint64_t base_created_at; uint64_t total_slots;
 *       char base_checksum[64];
 *       appended vectors (slots base_vector_count .. total_slots-1);
 *       uint64_t update_count; { uint64_t slot; float vector[dim]; } * update_count;
 *       uint64_t deleted_count; uint64_t slot_index[deleted_count];  (final deleted set)
 *       uint32_t meta_present; when 1: uint64_t n; { uint64_t slot; metadata record } * n.
 *     An incremental is a differential against its base: it records the database's complete
 *     state relative to that base (appends, changed vectors, deletes, changed metadata).
 * Readers accept v1..v4; pre-v4 incrementals (no checksum, appended vectors only) are still
 * accepted by backup_merge.
 *
 * Compression and encryption are outer wrappers around the plaintext backup (compress, then
 * encrypt). GV_BACKUP_COMPRESS_LZ4 uses the in-tree LZ77 compressor (storage/compression.h);
 * GV_BACKUP_COMPRESS_ZLIB needs a build with GV_HAVE_ZLIB and is rejected otherwise.
 */
#define GV_BACKUP_VERSION 4
#define GV_BACKUP_VERSION_MIN 1

typedef enum {
    GV_BACKUP_COMPRESS_NONE = 0,    /**< No compression. */
    GV_BACKUP_COMPRESS_ZLIB = 1,    /**< zlib compression. */
    GV_BACKUP_COMPRESS_LZ4 = 2      /**< LZ4 compression (fast). */
} GV_BackupCompression;

typedef struct {
    GV_BackupCompression compression; /**< Compression type (default: NONE). */
    int include_wal;                /**< Include WAL in backup (default: 1). */
    int include_metadata;           /**< Include metadata index (default: 1). */
    int verify_after;               /**< Verify backup after creation (default: 1). */
    const char *encryption_key;     /**< Optional encryption password (NULL = no encryption). */
} GV_BackupOptions;

typedef struct {
    uint32_t version;               /**< Backup format version. */
    uint32_t flags;                 /**< Backup flags. */
    uint64_t created_at;            /**< Creation timestamp. */
    uint64_t vector_count;          /**< Number of vectors. */
    uint32_t dimension;             /**< Vector dimension. */
    uint32_t index_type;            /**< Index type. */
    uint64_t original_size;         /**< Original data size. */
    uint64_t compressed_size;       /**< Compressed size (0 if uncompressed). */
    char checksum[65];              /**< SHA-256 checksum (hex). */
} GV_BackupHeader;

typedef void (*GV_BackupProgressCallback)(size_t current, size_t total, void *user_data);

typedef struct {
    int overwrite;                  /**< Overwrite existing database (default: 0). */
    int verify_checksum;            /**< Verify checksum before restore (default: 1). */
    const char *decryption_key;     /**< Decryption password (NULL if not encrypted). */
} GV_RestoreOptions;

typedef struct {
    int success;                    /**< 1 if successful, 0 if failed. */
    char *error_message;            /**< Error message if failed (NULL if success). */
    uint64_t bytes_processed;       /**< Bytes processed. */
    uint64_t vectors_processed;     /**< Vectors processed. */
    double elapsed_seconds;         /**< Time elapsed. */
    int metadata_complete;          /**< Restore only: 1 if all per-vector metadata was
                                         applied, 0 if a truncated/garbled metadata
                                         section was skipped (vectors still restored).
                                         Always 1 for non-restore operations. */
} GV_BackupResult;

/**
 * @brief Initialize backup options with defaults.
 *
 * @param options Options to initialize.
 */
void backup_options_init(GV_BackupOptions *options);

/**
 * @brief Initialize restore options with defaults.
 *
 * @param options Options to initialize.
 */
void restore_options_init(GV_RestoreOptions *options);

/**
 * @brief Create a backup of a database.
 *
 * @param db Database to backup.
 * @param backup_path Output backup file path.
 * @param options Backup options (NULL for defaults).
 * @param progress Progress callback (NULL to disable).
 * @param user_data User data for progress callback.
 * @return Backup result (caller owns, use backup_result_free).
 */
GV_BackupResult *backup_create(GV_Database *db, const char *backup_path,
                                   const GV_BackupOptions *options,
                                   GV_BackupProgressCallback progress,
                                   void *user_data);

/**
 * @brief Create a backup from a database file.
 *
 * @param db_path Database file path.
 * @param backup_path Output backup file path.
 * @param options Backup options (NULL for defaults).
 * @param progress Progress callback (NULL to disable).
 * @param user_data User data for progress callback.
 * @return Backup result.
 */
GV_BackupResult *backup_create_from_file(const char *db_path, const char *backup_path,
                                             const GV_BackupOptions *options,
                                             GV_BackupProgressCallback progress,
                                             void *user_data);

/**
 * @brief Free backup result.
 *
 * @param result Result to free.
 */
void backup_result_free(GV_BackupResult *result);

/**
 * @brief Restore a database from backup.
 *
 * @param backup_path Backup file path.
 * @param db_path Output database path.
 * @param options Restore options (NULL for defaults).
 * @param progress Progress callback (NULL to disable).
 * @param user_data User data for progress callback.
 * @return Backup result.
 */
GV_BackupResult *backup_restore(const char *backup_path, const char *db_path,
                                    const GV_RestoreOptions *options,
                                    GV_BackupProgressCallback progress,
                                    void *user_data);

/**
 * @brief Restore to an in-memory database.
 *
 * @param backup_path Backup file path.
 * @param options Restore options (NULL for defaults).
 * @param db Output database pointer.
 * @return Backup result.
 */
GV_BackupResult *backup_restore_to_db(const char *backup_path,
                                          const GV_RestoreOptions *options,
                                          GV_Database **db);

/* Native object-store backup (no shelling out). GV_ObjectStore is from
 * storage/object_store.h; a filesystem or S3/GCS backend both work. */
struct GV_ObjectStore;

/**
 * @brief Back up @p db directly into an object store under @p key.
 * @return Backup result (success=1 on success).
 */
GV_BackupResult *backup_to_object_store(GV_Database *db, struct GV_ObjectStore *os,
                                        const char *key, const GV_BackupOptions *options);

/**
 * @brief Restore a database from an object store object @p key into @p db_path.
 * @return Backup result (success=1 on success).
 */
GV_BackupResult *backup_restore_from_object_store(struct GV_ObjectStore *os, const char *key,
                                                  const char *db_path,
                                                  const GV_RestoreOptions *options);

/**
 * @brief Read backup header without full restore.
 *
 * @param backup_path Backup file path.
 * @param header Output header.
 * @return 0 on success, -1 on error.
 */
int backup_read_header(const char *backup_path, GV_BackupHeader *header);

/**
 * @brief Verify backup integrity.
 *
 * @param backup_path Backup file path.
 * @param decryption_key Decryption key (NULL if not encrypted).
 * @return Backup result (success=1 if valid).
 */
GV_BackupResult *backup_verify(const char *backup_path, const char *decryption_key);

/**
 * @brief Get human-readable backup info.
 *
 * @param backup_path Backup file path.
 * @param info_buf Output buffer.
 * @param buf_size Buffer size.
 * @return 0 on success, -1 on error.
 */
int backup_get_info(const char *backup_path, char *info_buf, size_t buf_size);

/**
 * @brief Create an incremental (differential) backup against a full base backup.
 *
 * Records every change since @p base_backup_path was taken: appended rows, changed vectors,
 * the final deleted set and changed metadata. The base is decrypted with
 * options->encryption_key when it is encrypted; the output uses the same key.
 *
 * @param db Database to backup.
 * @param backup_path Output backup file path.
 * @param base_backup_path Path to the base full backup.
 * @param options Backup options.
 * @return Backup result.
 */
GV_BackupResult *backup_create_incremental(GV_Database *db, const char *backup_path,
                                               const char *base_backup_path,
                                               const GV_BackupOptions *options);

/**
 * @brief Merge a full backup and its incrementals into a new full backup (unencrypted inputs).
 *
 * Every incremental must have been taken against @p base_backup_path; the newest one
 * (largest created_at, later array position on ties) defines the merged state. The output
 * is written atomically and never in place.
 *
 * @param base_backup_path Base full backup.
 * @param incremental_paths Array of incremental backup paths.
 * @param incremental_count Number of incremental backups.
 * @param output_path Output merged backup path.
 * @return Backup result.
 */
GV_BackupResult *backup_merge(const char *base_backup_path,
                                  const char **incremental_paths, size_t incremental_count,
                                  const char *output_path);

/** @brief backup_merge for encrypted inputs; @p key decrypts every input and encrypts the output (NULL = plaintext). */
GV_BackupResult *backup_merge_with_key(const char *base_backup_path,
                                       const char **incremental_paths, size_t incremental_count,
                                       const char *output_path, const char *key);

/**
 * @brief Compute checksum of a backup file.
 *
 * @param backup_path Backup file path.
 * @param checksum_out Output buffer (65 bytes for hex + null).
 * @return 0 on success, -1 on error.
 */
int backup_compute_checksum(const char *backup_path, char *checksum_out);

/**
 * @brief Get compression name string.
 *
 * @param compression Compression type.
 * @return Compression name.
 */
const char *backup_compression_string(GV_BackupCompression compression);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_BACKUP_H */
