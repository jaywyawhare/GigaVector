/*
 * Crash-safe on-disk Raft log (see raft_log.h).
 *
 * File format: a sequence of records, each a 1-byte tag followed by a payload,
 * little-endian. Current records end with a CRC32 over tag + payload:
 *   META   tag=0x10 : term(u64) voted_for(i32)                     crc(u32)
 *   ENTRY  tag=0x11 : index(u64) term(u64) len(u64) data[len]      crc(u32)
 *   TRUNC  tag=0x12 : keep_upto(u64)                               crc(u32)
 *   COMMIT tag=0x13 : commit_index(u64)                            crc(u32)
 *   SNAP   tag=0x14 : index(u64) term(u64) len(u64) data[len]      crc(u32)
 * Legacy CRC-less records (META=0, ENTRY=1, TRUNC=2) are still read.
 * open() replays records to rebuild the in-memory state, then rewrites the file
 * compacted (META + SNAP + COMMIT + live entries) so it does not grow without bound.
 */

#include "admin/raft_log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/compat.h"   /* gv_rename_replace (Windows-safe atomic replace) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define fsync(fd) _commit(fd)
#else
#include <unistd.h>
#endif

struct GV_RaftLog {
    char         *path;
    FILE         *fp;         /* append handle */
    uint64_t      term;
    int           voted_for;
    uint64_t      commit;
    uint64_t      base_index;
    uint64_t      base_term;
    void         *snap_data;
    size_t        snap_len;
    GV_RaftEntry *entries;
    size_t        count;
    size_t        cap;
    int           failed;     /* a durable write failed; reject further writes */
    int           released;
};

enum {
    REC_META_V1 = 0, REC_ENTRY_V1 = 1, REC_TRUNC_V1 = 2,
    REC_META = 0x10, REC_ENTRY = 0x11, REC_TRUNC = 0x12, REC_COMMIT = 0x13, REC_SNAP = 0x14
};

/* Reject an absurd entry length read from a (possibly corrupt) log file before
 * allocating for it. */
#define RAFT_LOG_MAX_ENTRY (64u * 1024u * 1024u)

static void put_u64(uint8_t *b, uint64_t v) { for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i)); }
static void put_u32(uint8_t *b, uint32_t v) { for (int i = 0; i < 4; i++) b[i] = (uint8_t)(v >> (8 * i)); }
static uint64_t get_u64(const uint8_t *b) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)b[i] << (8 * i);
    return v;
}
static uint32_t get_u32(const uint8_t *b) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)b[i] << (8 * i);
    return v;
}

static int sync_file(FILE *f) {
    if (fflush(f) != 0) return -1;
    return fsync(fileno(f));
}

/** @brief Write one CRC-protected record: tag, fixed header @p hdr, optional payload. */
static int write_record(FILE *f, uint8_t tag, const uint8_t *hdr, size_t hlen,
                        const void *data, size_t dlen) {
    uint32_t crc = gv_crc32_update(gv_crc32_init(), &tag, 1);
    crc = gv_crc32_update(crc, hdr, hlen);
    if (dlen) crc = gv_crc32_update(crc, data, dlen);
    uint8_t c[4];
    put_u32(c, gv_crc32_finish(crc));
    if (fputc(tag, f) == EOF || fwrite(hdr, 1, hlen, f) != hlen) return -1;
    if (dlen && fwrite(data, 1, dlen, f) != dlen) return -1;
    return fwrite(c, 1, 4, f) == 4 ? 0 : -1;
}

static int write_meta(FILE *f, uint64_t term, int voted_for) {
    uint8_t h[12];
    put_u64(h, term);
    put_u32(h + 8, (uint32_t)(int32_t)voted_for);
    return write_record(f, REC_META, h, sizeof(h), NULL, 0);
}

static int write_u64_rec(FILE *f, uint8_t tag, uint64_t v) {
    uint8_t h[8];
    put_u64(h, v);
    return write_record(f, tag, h, sizeof(h), NULL, 0);
}

static int write_blob_rec(FILE *f, uint8_t tag, uint64_t index, uint64_t term,
                          const void *data, size_t len) {
    uint8_t h[24];
    put_u64(h, index);
    put_u64(h + 8, term);
    put_u64(h + 16, (uint64_t)len);
    return write_record(f, tag, h, sizeof(h), data, len);
}

/** @brief Append an entry to the in-memory vector (copying data unless payloads are released). */
static int mem_append(GV_RaftLog *log, uint64_t term, const void *data, size_t len) {
    if (log->count == log->cap) {
        size_t nc = log->cap ? log->cap * 2 : 16;
        GV_RaftEntry *ne = (GV_RaftEntry *)gv_realloc(log->entries, nc * sizeof(GV_RaftEntry));
        if (!ne) return -1;
        log->entries = ne;
        log->cap = nc;
    }
    void *copy = NULL;
    if (len && !log->released) {
        copy = gv_alloc(len);
        if (!copy) return -1;
        memcpy(copy, data, len);
    }
    log->entries[log->count].term = term;
    log->entries[log->count].data = copy;
    log->entries[log->count].len = len;
    log->count++;
    return 0;
}

/** @brief Keep raft indices <= @p keep, never below the snapshot base. */
static void mem_truncate(GV_RaftLog *log, uint64_t keep) {
    if (keep < log->base_index) keep = log->base_index;
    while (log->base_index + log->count > keep) {
        log->count--;
        gv_free(log->entries[log->count].data);
        log->entries[log->count].data = NULL;
    }
}

static void mem_drop_prefix(GV_RaftLog *log, size_t n) {
    if (n > log->count) n = log->count;
    for (size_t i = 0; i < n; i++) gv_free(log->entries[i].data);
    if (log->entries) memmove(log->entries, log->entries + n, (log->count - n) * sizeof(GV_RaftEntry));
    log->count -= n;
}

/** @brief Apply a snapshot at (@p index, @p term) to the in-memory entries. */
static int mem_install_snapshot(GV_RaftLog *log, uint64_t index, uint64_t term,
                                const void *data, size_t len) {
    if (index <= log->base_index) return 0;
    void *copy = NULL;
    if (len) {
        copy = gv_alloc(len);
        if (!copy) return -1;
        memcpy(copy, data, len);
    }
    if (index <= log->base_index + log->count &&
        log->entries[index - log->base_index - 1].term == term)
        mem_drop_prefix(log, (size_t)(index - log->base_index));
    else
        mem_drop_prefix(log, log->count);
    gv_free(log->snap_data);
    log->snap_data = copy;
    log->snap_len = len;
    log->base_index = index;
    log->base_term = term;
    if (log->commit < index) log->commit = index;
    return 0;
}

static void mem_clear(GV_RaftLog *log) {
    for (size_t i = 0; log->entries && i < log->count; i++) gv_free(log->entries[i].data);
    gv_free(log->entries);
    gv_free(log->snap_data);
    log->entries = NULL;
    log->snap_data = NULL;
    log->snap_len = 0;
    log->count = 0;
    log->cap = 0;
}

/** @brief Read @p n bytes and fold them into @p crc. */
static int rd(FILE *fp, void *buf, size_t n, uint32_t *crc) {
    if (n && fread(buf, 1, n, fp) != n) return -1;
    if (crc && n) *crc = gv_crc32_update(*crc, buf, n);
    return 0;
}

/** @brief Read the trailing CRC of a v2 record and compare it with the running value. */
static int rd_crc_ok(FILE *fp, uint32_t crc) {
    uint8_t c[4];
    if (fread(c, 1, 4, fp) != 4) return 0;
    return get_u32(c) == gv_crc32_finish(crc);
}

/** @brief Read a length-prefixed payload of at most RAFT_LOG_MAX_ENTRY bytes. */
static void *rd_payload(FILE *fp, uint64_t len, uint32_t *crc) {
    if (len == 0 || len > RAFT_LOG_MAX_ENTRY) return NULL;
    void *buf = gv_alloc((size_t)len);
    if (!buf) return NULL;
    if (rd(fp, buf, (size_t)len, crc) != 0) { gv_free(buf); return NULL; }
    return buf;
}

static void replay(GV_RaftLog *log, FILE *fp) {
    int tag;
    while ((tag = fgetc(fp)) != EOF) {
        uint8_t t8 = (uint8_t)tag;
        int v2 = tag >= REC_META;
        uint32_t crc = gv_crc32_update(gv_crc32_init(), &t8, 1);
        uint32_t *pc = v2 ? &crc : NULL;
        uint8_t h[24];
        if (tag == REC_META || tag == REC_META_V1) {
            if (rd(fp, h, 12, pc) != 0 || (v2 && !rd_crc_ok(fp, crc))) break;
            log->term = get_u64(h);
            log->voted_for = (int)(int32_t)get_u32(h + 8);
        } else if (tag == REC_ENTRY || tag == REC_ENTRY_V1 || tag == REC_SNAP) {
            if (rd(fp, h, 24, pc) != 0) break;
            uint64_t idx = get_u64(h), term = get_u64(h + 8), len = get_u64(h + 16);
            if (len > RAFT_LOG_MAX_ENTRY) break;
            void *buf = NULL;
            if (len && !(buf = rd_payload(fp, len, pc))) break;
            if (v2 && !rd_crc_ok(fp, crc)) { gv_free(buf); break; }
            int rc;
            if (tag == REC_SNAP) {
                rc = mem_install_snapshot(log, idx, term, buf, (size_t)len);
            } else {
                rc = (idx == log->base_index + log->count + 1)
                    ? mem_append(log, term, buf, (size_t)len) : -1;
            }
            gv_free(buf);
            if (rc != 0) break;
        } else if (tag == REC_TRUNC || tag == REC_TRUNC_V1 || tag == REC_COMMIT) {
            if (rd(fp, h, 8, pc) != 0 || (v2 && !rd_crc_ok(fp, crc))) break;
            uint64_t v = get_u64(h);
            if (tag == REC_COMMIT) {
                if (v > log->commit) log->commit = v;
            } else {
                mem_truncate(log, v);
            }
        } else {
            break;
        }
    }
    if (log->commit > log->base_index + log->count) log->commit = log->base_index + log->count;
}

static int compact_rewrite(const GV_RaftLog *src, const char *path) {
    char tmp[4096];
    int w = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (w < 0 || (size_t)w >= sizeof(tmp)) return -1;
    FILE *out = fopen(tmp, "wb");
    if (!out) return -1;
    int ok = write_meta(out, src->term, src->voted_for) == 0;
    if (ok && src->base_index)
        ok = write_blob_rec(out, REC_SNAP, src->base_index, src->base_term,
                            src->snap_data, src->snap_len) == 0;
    for (size_t i = 0; ok && i < src->count; i++)
        ok = write_blob_rec(out, REC_ENTRY, src->base_index + i + 1, src->entries[i].term,
                            src->entries[i].data, src->entries[i].len) == 0;
    if (ok && src->commit) ok = write_u64_rec(out, REC_COMMIT, src->commit) == 0;
    if (ok && sync_file(out) != 0) ok = 0;
    fclose(out);
    if (!ok) { remove(tmp); return -1; }
    if (gv_rename_replace(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

/** @brief Load the durable state at @p path into a fresh, fully materialised struct. */
static GV_RaftLog *load(const char *path) {
    GV_RaftLog *log = (GV_RaftLog *)gv_calloc(1, sizeof(*log));
    if (!log) return NULL;
    log->voted_for = -1;
    log->path = gv_strdup(path);
    if (!log->path) { gv_free(log); return NULL; }
    FILE *in = fopen(path, "rb");
    if (in) {
        replay(log, in);
        fclose(in);
    }
    return log;
}

static void free_log(GV_RaftLog *log) {
    if (!log) return;
    if (log->fp) fclose(log->fp);
    mem_clear(log);
    gv_free(log->path);
    gv_free(log);
}

GV_RaftLog *raft_log_open(const char *path) {
    if (!path) return NULL;
    GV_RaftLog *log = load(path);
    if (!log) return NULL;
    if (compact_rewrite(log, path) != 0 || !(log->fp = fopen(path, "ab"))) {
        free_log(log);
        return NULL;
    }
    return log;
}

void raft_log_close(GV_RaftLog *log) { free_log(log); }

/* Durability ordering: persist the record (write + fsync) BEFORE mutating the
 * in-memory state, so a failed write never leaves memory and disk disagreeing.
 * Any write failure latches `failed`, after which every write is rejected (the
 * on-disk tail may be torn and must not be appended past). */
int raft_log_set_meta(GV_RaftLog *log, uint64_t term, int voted_for) {
    if (!log || log->failed) return -1;
    if (write_meta(log->fp, term, voted_for) != 0 || sync_file(log->fp) != 0) {
        log->failed = 1;
        return -1;
    }
    log->term = term;
    log->voted_for = voted_for;
    return 0;
}

int raft_log_write(GV_RaftLog *log, uint64_t index, uint64_t term,
                   const void *data, size_t len) {
    if (!log || log->failed) return -1;
    if (index != log->base_index + log->count + 1 || (len && !data)) return -1;
    if (write_blob_rec(log->fp, REC_ENTRY, index, term, data, len) != 0 ||
        mem_append(log, term, data, len) != 0) {
        log->failed = 1;
        return -1;
    }
    return 0;
}

int raft_log_sync(GV_RaftLog *log) {
    if (!log || log->failed) return -1;
    if (sync_file(log->fp) != 0) {
        log->failed = 1;
        return -1;
    }
    return 0;
}

int raft_log_append(GV_RaftLog *log, uint64_t index, uint64_t term,
                    const void *data, size_t len) {
    if (raft_log_write(log, index, term, data, len) != 0) return -1;
    return raft_log_sync(log);
}

int raft_log_set_commit(GV_RaftLog *log, uint64_t commit_index) {
    if (!log || log->failed) return -1;
    if (commit_index <= log->commit) return 0;
    if (write_u64_rec(log->fp, REC_COMMIT, commit_index) != 0) {
        log->failed = 1;
        return -1;
    }
    log->commit = commit_index;
    return 0;
}

void raft_log_release_entries(GV_RaftLog *log) {
    if (!log || log->released) return;
    for (size_t i = 0; i < log->count; i++) {
        gv_free(log->entries[i].data);
        log->entries[i].data = NULL;
    }
    log->released = 1;
}

int raft_log_truncate(GV_RaftLog *log, uint64_t keep_upto) {
    if (!log || log->failed) return -1;
    if (write_u64_rec(log->fp, REC_TRUNC, keep_upto) != 0 || sync_file(log->fp) != 0) {
        log->failed = 1;
        return -1;
    }
    mem_truncate(log, keep_upto);
    return 0;
}

int raft_log_install_snapshot(GV_RaftLog *log, uint64_t index, uint64_t term,
                              const void *data, size_t len) {
    if (!log || log->failed || (len && !data) || len > RAFT_LOG_MAX_ENTRY) return -1;
    if (index <= log->base_index) return 0;
    if (write_blob_rec(log->fp, REC_SNAP, index, term, data, len) != 0 ||
        sync_file(log->fp) != 0) {
        log->failed = 1;
        return -1;
    }
    if (mem_install_snapshot(log, index, term, data, len) != 0) return -1;

    GV_RaftLog *full = load(log->path);
    if (!full) return 0;
    if (compact_rewrite(full, log->path) == 0) {
        FILE *nfp = fopen(log->path, "ab");
        if (nfp) {
            fclose(log->fp);
            log->fp = nfp;
        } else {
            log->failed = 1;
        }
    }
    free_log(full);
    return 0;
}

uint64_t raft_log_term(const GV_RaftLog *log) { return log ? log->term : 0; }
int      raft_log_voted_for(const GV_RaftLog *log) { return log ? log->voted_for : -1; }
uint64_t raft_log_commit(const GV_RaftLog *log) { return log ? log->commit : 0; }
size_t   raft_log_count(const GV_RaftLog *log) { return log ? log->count : 0; }
const GV_RaftEntry *raft_log_entries(const GV_RaftLog *log) {
    return (log && !log->released) ? log->entries : NULL;
}
uint64_t raft_log_snapshot_index(const GV_RaftLog *log) { return log ? log->base_index : 0; }
uint64_t raft_log_snapshot_term(const GV_RaftLog *log) { return log ? log->base_term : 0; }
const void *raft_log_snapshot_data(const GV_RaftLog *log, size_t *len_out) {
    if (len_out) *len_out = log ? log->snap_len : 0;
    return log ? log->snap_data : NULL;
}
