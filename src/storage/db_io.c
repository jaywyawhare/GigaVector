#include <errno.h>
#include <stdint.h>
#include "core/io_batch.h"
#include "core/compat.h"   /* gv_rename_replace (Windows-safe atomic publish) */
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#include <fcntl.h>
#endif
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#ifndef ssize_t
typedef SSIZE_T ssize_t;
#endif
/* getline() shim provided by core/compat.h (included above) on Windows/MinGW. */
#endif

#include "core/types.h"
#include "core/memory.h"
#include "core/log.h"
#include "core/utils.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/wal.h"
#include "storage/transaction.h"
#include "storage/soa_storage.h"
#include "storage/value_store.h"
#include "search/distance.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "multimodal/metadata_index.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "index/sparse_index.h"
#include "index/flat.h"
#include "index/ivfflat.h"
#include "index/ivfdisk.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "index/pq.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "admin/cdc.h"
#include "admin/webhook.h"
#include "features/json.h"
#include "core/scope.h"
#include "specialized/point_id.h"

static int write_uint32(FILE *out, uint32_t value) {
    return write_u32(out, value);
}


/* WAL checkpoint-generation sidecar: a tiny crash-atomic file next to the WAL
 * recording the generation the WAL was last truncated for. Recovery compares it
 * to the snapshot's generation; if the WAL's generation is older than the
 * snapshot's (a crash between snapshot publish and WAL truncate), its records
 * are already in the snapshot and must NOT be replayed on top of it. Missing or
 * corrupt sidecar => generation 0 (recovery then behaves exactly as before). */
#define WAL_CKPT_GEN_MAGIC 0x434B5047u /* "CKPG" */

int wal_write_ckpt_gen(const char *wal_path, uint64_t gen) {
    char path[1100], tmp[1130];
    if (snprintf(path, sizeof(path), "%s.ckptgen", wal_path) >= (int)sizeof(path)) return -1;
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int ok = (write_u32(f, WAL_CKPT_GEN_MAGIC) == 0 && write_u64(f, gen) == 0);
    if (ok) {
        fflush(f);
#ifndef _WIN32
        if (fsync(fileno(f)) != 0) ok = 0;
#endif
    }
    if (fclose(f) != 0) ok = 0;
    if (!ok) { remove(tmp); return -1; }
    return gv_rename_replace(tmp, path);
}

uint64_t wal_read_ckpt_gen(const char *wal_path) {
    char path[1100];
    if (!wal_path) return 0;
    if (snprintf(path, sizeof(path), "%s.ckptgen", wal_path) >= (int)sizeof(path)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t magic = 0;
    uint64_t gen = 0;
    int ok = (read_u32(f, &magic) == 0 && magic == WAL_CKPT_GEN_MAGIC && read_u64(f, &gen) == 0);
    fclose(f);
    return ok ? gen : 0;
}

/** @brief 1 when @p a and @p b name the same file (canonical paths when resolvable). */
static int db_same_file(const char *a, const char *b) {
    if (strcmp(a, b) == 0) return 1;
#ifdef _WIN32
    char ra[_MAX_PATH], rb[_MAX_PATH];
    return _fullpath(ra, a, sizeof(ra)) && _fullpath(rb, b, sizeof(rb)) && _stricmp(ra, rb) == 0;
#else
    char *ra = realpath(a, NULL);
    char *rb = realpath(b, NULL);
    int same = ra != NULL && rb != NULL && strcmp(ra, rb) == 0;
    gv_libc_free(ra);
    gv_libc_free(rb);
    return same;
#endif
}

/** @brief Create a unique temp file next to @p out_path; returns it opened "wb" and its name in @p tmp. */
static FILE *db_open_temp(const char *out_path, char *tmp, size_t tmp_size) {
    if (snprintf(tmp, tmp_size, "%s.tmpXXXXXX", out_path) >= (int)tmp_size) return NULL;
#ifdef _WIN32
    if (_mktemp_s(tmp, strlen(tmp) + 1) != 0) return NULL;
    return fopen(tmp, "wbx");
#else
    int fd = mkstemp(tmp);
    if (fd < 0) return NULL;
    FILE *f = fdopen(fd, "wb");
    if (f == NULL) {
        close(fd);
        unlink(tmp);
    }
    return f;
#endif
}

static int db_save_locked_impl(const GV_Database *db, const char *filepath);

int db_save_locked(const GV_Database *db, const char *filepath) {
    if (db == NULL) {
        return -1;
    }
    pthread_mutex_lock((pthread_mutex_t *)&db->save_mutex);
    int status = db_save_locked_impl(db, filepath);
    pthread_mutex_unlock((pthread_mutex_t *)&db->save_mutex);
    return status;
}

static int db_save_locked_impl(const GV_Database *db, const char *filepath) {
    const char *out_path = filepath != NULL ? filepath : db->filepath;
    if (out_path == NULL) {
        return -1;
    }

    if (db->dimension == 0 || db->dimension > UINT32_MAX) {
        return -1;
    }

    int checkpoint = db->filepath != NULL && db_same_file(out_path, db->filepath);

    char temp_path[1100];
    FILE *out = db_open_temp(out_path, temp_path, sizeof(temp_path));
    if (out == NULL) {
        GV_LOG_ERROR("db_save: cannot create a temp file next to '%s' (errno=%d)", out_path, errno);
        return -1;
    }

    /* v5 adds the per-vector deleted flag to the sparse-index payload; v7 adds
     * the checkpoint generation (see wal_write_ckpt_gen). The snapshot being
     * published represents generation checkpoint_gen+1. */
    const uint32_t version = 7;
    uint64_t new_gen = checkpoint ? __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE) + 1 : 0;
    int status = db_write_header(out, (uint32_t)db->dimension, db->count, version, new_gen);
    if (status == 0) {
        uint32_t index_type_u32 = (uint32_t)db->index_type;
        if (write_uint32(out, index_type_u32) != 0) {
            status = -1;
        } else if (db->index_type == GV_INDEX_TYPE_KDTREE) {
            if (db->soa_storage == NULL) {
                status = -1;
            } else {
                status = kdtree_save_recursive(db->root, db->soa_storage, out, version);
            }
        } else if (db->index_type == GV_INDEX_TYPE_HNSW) {
            status = gv_hnsw_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_IVFPQ) {
            status = gv_ivfpq_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_SPARSE) {
            status = sparse_index_save(db->sparse_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_FLAT) {
            status = flat_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_IVFFLAT) {
            status = ivfflat_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_IVFSQ8) {
            status = ivfsq8_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_IVFTURBOQUANT) {
            status = ivfturboquant_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_PQ) {
            status = pq_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_LSH) {
            status = lsh_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_RABITQ) {
            status = rabitq_save(db->hnsw_index, out, version);
        } else if (db->index_type == GV_INDEX_TYPE_IVFDISK) {
            if (db->hnsw_index == NULL || db->soa_storage == NULL) {
                status = -1;
            } else {
                status = ivfdisk_save((const GV_IVFDiskIndex *)db->hnsw_index, out, version);
                if (status == 0) {
                    status = soa_storage_save(db->soa_storage, out, version);
                }
            }
        } else if (db->index_type == GV_INDEX_TYPE_DISKANN) {
            /* The Vamana graph is a derived index rebuilt from the vectors on
             * load, so only the SoA vectors are persisted here. */
            status = (db->soa_storage == NULL) ? -1
                     : soa_storage_save(db->soa_storage, out, version);
        } else {
            status = -1;
        }
    }

    if (status != 0) {
        GV_LOG_ERROR("db_save: serialization of index (type %d) to '%s' failed",
                     (int)db->index_type, temp_path);
    }
    if (fclose(out) != 0) {
        GV_LOG_ERROR("db_save: fclose of '%s' failed (errno=%d) - data may not be flushed",
                     temp_path, errno);
        status = -1;
    }

    if (status == 0) {
        FILE *rf = fopen(temp_path, "rb");
        if (rf == NULL) {
            status = -1;
        } else {
            uint32_t crc = gv_crc32_init();
            char buf[65536];
            size_t nread = 0;
            while ((nread = fread(buf, 1, sizeof(buf), rf)) > 0) {
                crc = gv_crc32_update(crc, buf, nread);
            }
            if (ferror(rf)) {
                status = -1;
            }
            fclose(rf);
            if (status == 0) {
                crc = gv_crc32_finish(crc);
                FILE *af = fopen(temp_path, "ab");
                if (af == NULL || write_uint32(af, crc) != 0 || fclose(af) != 0) {
                    status = -1;
                }
            }
        }
    }

    /* Durably flush the temp file's data to disk BEFORE the rename so that a
     * crash after the rename cannot leave a renamed-but-empty file while the
     * WAL (the only other copy) has already been truncated. We must re-open
     * the temp file because the CRC append above already closed it. */
    if (status == 0) {
        FILE *sf = fopen(temp_path, "rb+");
        if (sf == NULL) {
            status = -1;
        } else {
            if (fflush(sf) != 0) {
                status = -1;
            } else {
#ifndef _WIN32
                if (fsync(fileno(sf)) != 0) {
                    GV_LOG_ERROR("db_save: fsync of '%s' failed (errno=%d) - snapshot not durable",
                                 temp_path, errno);
                    status = -1;
                }
#else
                if (_commit(_fileno(sf)) != 0) {
                    status = -1;
                }
#endif
            }
            if (fclose(sf) != 0) {
                status = -1;
            }
        }
    }

    /* Atomically publish the new snapshot; on any error leave the original
     * file untouched and remove the temp file. */
    if (status == 0) {
        if (gv_rename_replace(temp_path, out_path) != 0) {
            GV_LOG_ERROR("db_save: rename('%s' -> '%s') failed (errno=%d) - snapshot not published",
                         temp_path, out_path, errno);
            status = -1;
        }
    }
    if (status != 0) {
        unlink(temp_path);
        return -1;
    }

    if (gv_fsync_parent_dir(out_path) != 0) {
        GV_LOG_ERROR("db_save: fsync of the directory of '%s' failed (errno=%d); WAL retained",
                     out_path, errno);
        return -1;
    }

    if (checkpoint && db->wal != NULL) {
        pthread_mutex_lock((pthread_mutex_t *)&db->wal_mutex);
        int truncate_status = wal_truncate(db->wal);
        if (truncate_status == 0) {
            ((GV_Database *)db)->total_wal_records = 0;
            /* Record that the WAL is now truncated for this checkpoint
             * generation. Written AFTER the snapshot is durable and the WAL is
             * truncated: a crash before this leaves the sidecar's generation
             * below the snapshot's, so recovery skips the (already-snapshotted)
             * WAL instead of double-applying it. */
            if (db->wal_path != NULL) {
                (void)wal_write_ckpt_gen(db->wal_path, new_gen);
            }
            __atomic_store_n(&((GV_Database *)db)->checkpoint_gen, new_gen, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock((pthread_mutex_t *)&db->wal_mutex);
    } else if (checkpoint) {
        if (db->wal_path != NULL && wal_reset(db->wal_path) == 0) {
            (void)wal_write_ckpt_gen(db->wal_path, new_gen);
        }
        __atomic_store_n(&((GV_Database *)db)->checkpoint_gen, new_gen, __ATOMIC_RELEASE);
    }

    /* Persist the chunk_id -> index map to a "{filepath}.ids" sidecar.
     * point_id_save is crash-atomic (temp + fsync + rename), so a failure here
     * means the sidecar wasn't durably written at all (not torn) - and a missing/
     * stale sidecar corrupts chunk_id -> index lookups on reload, so we must
     * surface it. The main snapshot is already durable above, so ordering is safe. */
    if (status == 0 && db->id_map != NULL && point_id_count(db->id_map) > 0) {
        char ids_path[1024];
        int w = snprintf(ids_path, sizeof(ids_path), "%s.ids", out_path);
        if (w <= 0 || (size_t)w >= sizeof(ids_path)) {
            status = -1;
        } else if (point_id_save(db->id_map, ids_path) != 0) {
            GV_LOG_ERROR("db_save: point_id_save to '%s' failed - chunk_id->index map not persisted",
                         ids_path);
            status = -1;
        }
    }

    return status;
}

int db_save(const GV_Database *db, const char *filepath) {
    if (db == NULL) {
        return -1;
    }

    if (__atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST) != 0) {
        (void)db_txn_gc((GV_Database *)db, UINT64_MAX);
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int status = db_save_locked(db, filepath);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return status;
}

int db_wal_checkpoint(GV_Database *db) {
    if (db == NULL || db->wal == NULL || db->filepath == NULL) {
        return -1;  /* nothing to checkpoint (in-memory or no WAL) */
    }
    /* db_save snapshots to the backing file and truncates the WAL (see above). */
    return db_save(db, db->filepath);
}

int db_wal_checkpoint_if_needed(GV_Database *db, size_t threshold_bytes) {
    if (db == NULL || db->wal == NULL || db->filepath == NULL) {
        return 0;  /* nothing to do */
    }
    pthread_mutex_lock(&db->wal_mutex);
    uint64_t sz = wal_size(db->wal);
    pthread_mutex_unlock(&db->wal_mutex);
    if (sz < (uint64_t)threshold_bytes) {
        return 0;
    }
    return (db_wal_checkpoint(db) == 0) ? 1 : -1;
}

int db_export_json(const GV_Database *db, const char *filepath) {
    if (db == NULL || filepath == NULL) {
        return -1;
    }

    FILE *fp = fopen(filepath, "w");
    if (!fp) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);

    int exported = 0;

    if (db->soa_storage != NULL) {
        size_t total = db->soa_storage->count;
        for (size_t i = 0; i < total; i++) {
            if (soa_storage_is_deleted(db->soa_storage, i) == 1) {
                continue;
            }
            const float *data = soa_storage_get_data(db->soa_storage, i);
            if (!data) continue;

            GV_JsonValue *obj = gv_json_object();
            if (!obj) continue;

            gv_json_object_set(obj, "index", gv_json_number((double)i));

            GV_JsonValue *vec_arr = gv_json_array();
            if (vec_arr) {
                for (size_t d = 0; d < db->dimension; d++) {
                    gv_json_array_push(vec_arr, gv_json_number((double)data[d]));
                }
                gv_json_object_set(obj, "vector", vec_arr);
            }

            GV_Metadata *meta = soa_storage_get_metadata(db->soa_storage, i);
            if (meta) {
                GV_JsonValue *meta_obj = gv_json_object();
                if (meta_obj) {
                    GV_Metadata *m = meta;
                    while (m) {
                        gv_json_object_set(meta_obj, m->key, gv_json_string(m->value));
                        m = m->next;
                    }
                    gv_json_object_set(obj, "metadata", meta_obj);
                }
            }

            char *line = gv_json_stringify(obj, false);
            gv_json_free(obj);
            if (line) {
                fprintf(fp, "%s\n", line);
                gv_free(line);
                exported++;
            }
        }
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    fclose(fp);
    return exported;
}

int db_import_json(GV_Database *db, const char *filepath) {
    if (db == NULL || filepath == NULL) {
        return -1;
    }

    FILE *fp = fopen(filepath, "r");
    if (!fp) {
        return -1;
    }

    int imported = 0;
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t line_len;

    db_wal_batch_begin();
    while ((line_len = getline(&line, &line_cap, fp)) != -1) {
        if (line_len <= 1) continue;

        GV_JsonError err;
        GV_JsonValue *obj = gv_json_parse(line, &err);
        if (!obj || obj->type != GV_JSON_OBJECT) {
            gv_json_free(obj);
            continue;
        }

        GV_JsonValue *vec_arr = gv_json_object_get(obj, "vector");
        if (!vec_arr || vec_arr->type != GV_JSON_ARRAY) {
            gv_json_free(obj);
            continue;
        }

        size_t dim = gv_json_array_length(vec_arr);
        if (dim != db->dimension) {
            gv_json_free(obj);
            continue;
        }

        int data_on_heap = 0;
        float *data = (float *)gv_tls_alloc_or_heap(
            dim * sizeof(float), sizeof(float), &data_on_heap);
        if (!data) {
            gv_json_free(obj);
            continue;
        }

        int valid = 1;
        for (size_t d = 0; d < dim; d++) {
            GV_JsonValue *elem = gv_json_array_get(vec_arr, d);
            double val;
            if (!elem || gv_json_get_number(elem, &val) != GV_JSON_OK) {
                valid = 0;
                break;
            }
            data[d] = (float)val;
        }

        if (!valid) {
            gv_tls_free_or_heap(data, data_on_heap);
            gv_json_free(obj);
            continue;
        }

        GV_JsonValue *meta_obj = gv_json_object_get(obj, "metadata");
        int insert_ok = -1;

        if (meta_obj && meta_obj->type == GV_JSON_OBJECT && gv_json_object_length(meta_obj) > 0) {
            size_t meta_count = gv_json_object_length(meta_obj);
            int keys_on_heap = 0;
            int vals_on_heap = 0;
            const char **keys = (const char **)gv_tls_alloc_or_heap(
                meta_count * sizeof(const char *), sizeof(const char *), &keys_on_heap);
            const char **vals = (const char **)gv_tls_alloc_or_heap(
                meta_count * sizeof(const char *), sizeof(const char *), &vals_on_heap);

            if (keys && vals) {
                for (size_t m = 0; m < meta_count; m++) {
                    keys[m] = meta_obj->data.object.entries[m].key;
                    const char *sv = gv_json_get_string(meta_obj->data.object.entries[m].value);
                    vals[m] = sv ? sv : "";
                }
                insert_ok = db_add_vector_with_rich_metadata(db, data, dim,
                                                                 keys, vals, meta_count);
            }
            gv_tls_free_or_heap((void *)keys, keys_on_heap);
            gv_tls_free_or_heap((void *)vals, vals_on_heap);
        } else {
            insert_ok = db_add_vector(db, data, dim);
        }

        gv_tls_free_or_heap(data, data_on_heap);
        gv_json_free(obj);

        if (insert_ok == 0) {
            imported++;
        }
    }

    gv_libc_free(line);
    fclose(fp);
    return db_wal_batch_end() == 0 ? imported : -1;
}

size_t database_count(const GV_Database *db) {
    if (!db) return 0;
    return db->count;
}

size_t database_live_count(const GV_Database *db) {
    if (!db) return 0;
    GV_SoAStorage *rows = db_row_store(db);
    size_t deleted = rows ? rows->deleted_count : 0;
    return deleted < db->count ? db->count - deleted : 0;
}

int database_is_deleted(const GV_Database *db, size_t index) {
    GV_SoAStorage *rows = db_row_store(db);
    if (!rows || index >= rows->count) return -1;
    int d = soa_storage_is_deleted(rows, index);
    return d < 0 ? -1 : (d != 0);
}

size_t database_dimension(const GV_Database *db) {
    if (!db) return 0;
    return db->dimension;
}

const float *database_get_vector(const GV_Database *db, size_t index) {
    GV_SoAStorage *rows = db_row_store(db);
    if (!rows || index >= rows->count) return NULL;
    return soa_storage_get_data(rows, index);
}

int db_get_vector_copy(const GV_Database *db, size_t index, float *out, size_t out_dim,
                       GV_Metadata **metadata_out) {
    if (metadata_out) *metadata_out = NULL;
    if (!db || !out || out_dim != db->dimension) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int rc = 0;
    GV_SoAStorage *rows = db_row_store(db);
    if (!rows || index >= rows->count) {
        rc = -1;
    } else if (soa_storage_is_deleted(rows, index) > 0) {
        rc = -2;
    } else {
        const float *src = soa_storage_get_data(rows, index);
        if (!src) {
            rc = -1;
        } else {
            memcpy(out, src, out_dim * sizeof(float));
            if (metadata_out) {
                GV_Metadata *m = soa_storage_get_metadata(rows, index);
                *metadata_out = metadata_copy(m);
                if (m && !*metadata_out) rc = -3;
            }
        }
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}
