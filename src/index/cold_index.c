/**
 * @file cold_index.c
 * @brief Cold index: manifest, writes, compaction, warming and garbage collection over an object store.
 */

#include "cold_state.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/compat.h"
#include "core/http_client.h"
#include "core/memory.h"
#include "core/utils.h"
#include "index/ivf_base.h"

#define MANIFEST_MAGIC       UINT64_C(0x3154464e4d435647)
#define MANIFEST_VERSION     3u
#define MANIFEST_HEADER      48
#define MANIFEST_SEG_BYTES   56
#define MANIFEST_LOG_BYTES   32
#define MANIFEST_FLOOR_BYTES 16
#define MANIFEST_RETIRED_BYTES 32
#define COMMIT_ATTEMPTS      64
#define GV_COLD_STALE        (-4)

#define COLD_DEFAULT_CACHE   ((uint64_t)4 << 30)
#define COLD_DEFAULT_COPIES  8
#define COLD_DEFAULT_MEMORY  ((uint64_t)1 << 30)
#define COLD_DEFAULT_SEGMENTS 8
#define COLD_MERGE_RATIO     2
#define COLD_WARM_BATCH      ((size_t)64 << 20)
#define COLD_RUN_BATCH       64

static void blob_release(ColdBlob *b) {
    if (!b || atomic_fetch_sub(&b->refs, 1) != 1) return;
    gv_free(atomic_load(&b->data));
    gv_free(atomic_load(&b->extra));
    gv_cold_aux_free(atomic_load(&b->aux));
    gv_free(b);
}

static ColdBlob *blob_new(ColdId id, uint32_t rows, uint32_t dels, uint32_t crc, uint32_t extra_len) {
    ColdBlob *b = (ColdBlob *)gv_calloc(1, sizeof(*b));
    if (!b) return NULL;
    atomic_store(&b->refs, 1);
    b->id = id;
    b->rows = rows;
    b->dels = dels;
    b->crc = crc;
    b->extra_len = extra_len;
    return b;
}

static void seg_release(ColdSeg *s) {
    if (!s || atomic_fetch_sub(&s->refs, 1) != 1) return;
    for (size_t i = 0; s->groups && i < s->root.ngroups; i++) gv_cold_group_free(atomic_load(&s->groups[i]));
    gv_free(s->groups);
    gv_cold_aux_free(atomic_load(&s->aux));
    gv_cold_root_free(&s->root);
    gv_free(s->root_bytes);
    gv_free(s);
}

/** @brief Segment handle over a copy of @p root, which format @p version wrote; NULL when it is malformed. */
static ColdSeg *seg_new(ColdId id, const uint8_t *root, size_t len, size_t dim, uint32_t version) {
    ColdSeg *s = (ColdSeg *)gv_calloc(1, sizeof(*s));
    if (!s) return NULL;
    atomic_store(&s->refs, 1);
    s->id = id;
    s->root_len = len;
    s->version = version;
    s->root_bytes = (uint8_t *)gv_alloc(len ? len : 1);
    if (s->root_bytes) memcpy(s->root_bytes, root, len);
    if (s->root_bytes && gv_cold_root_decode(&s->root, root, len, dim, version) == 0)
        s->groups = gv_calloc(s->root.ngroups, sizeof(*s->groups));
    if (!s->groups) {
        s->root.ngroups = 0;
        seg_release(s);
        return NULL;
    }
    return s;
}

void gv_cold_snap_release(ColdSnap *s) {
    if (!s || atomic_fetch_sub(&s->refs, 1) != 1) return;
    if (s->owner) {
        pthread_mutex_lock(&s->owner->snap_mu);
        if (s->newer) s->newer->older = s->older;
        else s->owner->snaps = s->older;
        if (s->older) s->older->newer = s->newer;
        pthread_mutex_unlock(&s->owner->snap_mu);
    }
    for (size_t i = 0; i < s->nsegs; i++) {
        seg_release(s->segs[i].seg);
        blob_release(s->segs[i].dead);
    }
    for (size_t i = 0; i < s->nlogs; i++) blob_release(s->logs[i]);
    gv_free(s->segs);
    gv_free(s->logs);
    gv_free(atomic_load(&s->pending));
    gv_free(s->retired);
    gv_free(s);
}

/** @brief Current snapshot with a reference the caller must release. */
ColdSnap *gv_cold_snap_acquire(GV_ColdIndex *ci) {
    pthread_mutex_lock(&ci->snap_mu);
    ColdSnap *s = ci->snap;
    atomic_fetch_add(&s->refs, 1);
    pthread_mutex_unlock(&ci->snap_mu);
    return s;
}

/** @brief Make @p s current unless a newer one already is; takes over the caller's reference. */
static void snap_install(GV_ColdIndex *ci, ColdSnap *s) {
    pthread_mutex_lock(&ci->snap_mu);
    ColdSnap *old = s;
    if (!ci->snap || s->seq >= ci->snap->seq) {
        old = ci->snap;
        ci->snap = s;
        s->owner = ci;
        s->older = ci->snaps;
        if (ci->snaps) ci->snaps->newer = s;
        ci->snaps = s;
    }
    pthread_mutex_unlock(&ci->snap_mu);
    gv_cold_snap_release(old);
}

/** @brief Unpublished snapshot with room for the given counts. */
static ColdSnap *snap_new(size_t nsegs, size_t nlogs) {
    ColdSnap *s = (ColdSnap *)gv_calloc(1, sizeof(*s));
    if (!s) return NULL;
    atomic_store(&s->refs, 1);
    s->segs = (ColdSegRef *)gv_calloc(nsegs + 1, sizeof(*s->segs));
    s->logs = (ColdBlob **)gv_calloc(nlogs + 1, sizeof(*s->logs));
    if (!s->segs || !s->logs) {
        gv_cold_snap_release(s);
        return NULL;
    }
    return s;
}

static void snap_add_seg(ColdSnap *s, ColdSeg *seg, ColdBlob *dead) {
    atomic_fetch_add(&seg->refs, 1);
    if (dead) atomic_fetch_add(&dead->refs, 1);
    s->segs[s->nsegs++] = (ColdSegRef){seg, dead};
}

static void snap_add_log(ColdSnap *s, ColdBlob *log) {
    atomic_fetch_add(&log->refs, 1);
    s->logs[s->nlogs++] = log;
}

static int snap_has_token(const ColdSnap *s, ColdId token) {
    for (uint32_t i = 0; i < s->ntokens; i++) {
        if (id_eq(s->tokens[i], token)) return 1;
    }
    return 0;
}

/** @brief Remember @p token as the newest commit, dropping the oldest when full. */
static void snap_push_token(ColdSnap *s, ColdId token) {
    if (s->ntokens == COLD_COMMIT_TOKENS) {
        memmove(s->tokens, s->tokens + 1, (COLD_COMMIT_TOKENS - 1) * sizeof(ColdId));
        s->ntokens--;
    }
    s->tokens[s->ntokens++] = token;
}

static void put_id(uint8_t *p, ColdId id) {
    gv_put_u64(p, id.hi);
    gv_put_u64(p + 8, id.lo);
}

static ColdId get_id(const uint8_t *p) {
    return (ColdId){gv_get_u64(p), gv_get_u64(p + 8)};
}

/** @brief Serialize @p s; gv_alloc'd, or NULL. */
static uint8_t *manifest_encode(const ColdSnap *s, size_t dim, GV_DistanceType metric, size_t *len) {
    size_t n = MANIFEST_HEADER + s->ntokens * 16 + MANIFEST_FLOOR_BYTES + s->nretired * MANIFEST_RETIRED_BYTES + s->nsegs * MANIFEST_SEG_BYTES + s->nlogs * MANIFEST_LOG_BYTES + 4;
    for (size_t i = 0; i < s->nsegs; i++) n += s->segs[i].seg->root_len;
    uint8_t *buf = (uint8_t *)gv_calloc(1, n);
    if (!buf) return NULL;
    gv_put_u64(buf, MANIFEST_MAGIC);
    gv_put_u32(buf + 8, MANIFEST_VERSION);
    gv_put_u32(buf + 12, (uint32_t)dim);
    gv_put_u32(buf + 16, (uint32_t)metric);
    gv_put_u32(buf + 20, s->ntokens);
    gv_put_u64(buf + 24, s->seq);
    gv_put_u32(buf + 32, (uint32_t)s->nsegs);
    gv_put_u32(buf + 36, (uint32_t)s->nlogs);
    gv_put_u32(buf + 40, (uint32_t)s->nretired);
    uint8_t *p = buf + MANIFEST_HEADER;
    for (uint32_t i = 0; i < s->ntokens; i++, p += 16) put_id(p, s->tokens[i]);
    for (size_t i = 0; i < s->nlogs; i++, p += MANIFEST_LOG_BYTES) {
        put_id(p, s->logs[i]->id);
        gv_put_u32(p + 16, s->logs[i]->rows);
        gv_put_u32(p + 20, s->logs[i]->dels);
        gv_put_u32(p + 24, s->logs[i]->crc);
        gv_put_u32(p + 28, s->logs[i]->extra_len);
    }
    gv_put_u64(p, (uint64_t)s->floor_time);
    gv_put_u64(p + 8, s->floor_seq);
    p += MANIFEST_FLOOR_BYTES;
    for (size_t i = 0; i < s->nretired; i++, p += MANIFEST_RETIRED_BYTES) {
        put_id(p, s->retired[i].id);
        gv_put_u64(p + 16, s->retired[i].seq);
        gv_put_u64(p + 24, (uint64_t)s->retired[i].time);
    }
    for (size_t i = 0; i < s->nsegs; i++) {
        const ColdSegRef *r = &s->segs[i];
        put_id(p, r->seg->id);
        gv_put_u64(p + 16, r->seg->root_len);
        if (r->dead) {
            put_id(p + 24, r->dead->id);
            gv_put_u32(p + 40, r->dead->dels);
            gv_put_u32(p + 44, r->dead->crc);
        }
        gv_put_u32(p + 48, r->seg->version);
        p += MANIFEST_SEG_BYTES;
        memcpy(p, r->seg->root_bytes, r->seg->root_len);
        p += r->seg->root_len;
    }
    gv_put_u32(p, gv_cold_crc(buf, n - 4));
    *len = n;
    return buf;
}

/** @brief Blob @p id from @p known if it holds one, else a new handle. */
static ColdBlob *blob_reuse(const ColdSnap *known, ColdId id, uint32_t rows, uint32_t dels, uint32_t crc,
                            uint32_t extra_len) {
    for (size_t i = 0; known && i < known->nlogs + known->nsegs; i++) {
        ColdBlob *b = i < known->nlogs ? known->logs[i] : known->segs[i - known->nlogs].dead;
        if (b && id_eq(b->id, id) && b->rows == rows && b->dels == dels && b->crc == crc && b->extra_len == extra_len) {
            atomic_fetch_add(&b->refs, 1);
            return b;
        }
    }
    return blob_new(id, rows, dels, crc, extra_len);
}

/** @brief Segment @p id from @p known if it holds one, else a new handle. */
static ColdSeg *seg_reuse(const ColdSnap *known, ColdId id, const uint8_t *root, size_t len, size_t dim, uint32_t version) {
    for (size_t i = 0; known && i < known->nsegs; i++) {
        ColdSeg *s = known->segs[i].seg;
        if (id_eq(s->id, id) && s->root_len == len && s->version == version && memcmp(s->root_bytes, root, len) == 0) {
            atomic_fetch_add(&s->refs, 1);
            return s;
        }
    }
    return seg_new(id, root, len, dim, version);
}

/** @brief Parse a manifest, sharing loaded state with @p known; NULL when it is corrupt or from a newer version. */
static ColdSnap *manifest_decode(const uint8_t *buf, size_t len, const ColdSnap *known, size_t *dim_out,
                                 GV_DistanceType *metric_out) {
    uint32_t version = len < MANIFEST_HEADER + 4 ? 0 : gv_get_u32(buf + 8);
    if (version == 0 || gv_get_u64(buf) != MANIFEST_MAGIC || version > MANIFEST_VERSION ||
        gv_get_u32(buf + len - 4) != gv_cold_crc(buf, len - 4))
        return NULL;
    size_t dim = gv_get_u32(buf + 12), left = len - 4 - MANIFEST_HEADER;
    uint32_t metric = gv_get_u32(buf + 16), ntokens = gv_get_u32(buf + 20);
    size_t nsegs = gv_get_u32(buf + 32), nlogs = gv_get_u32(buf + 36), nretired = version > 2 ? gv_get_u32(buf + 40) : 0;
    size_t gone = version > 2 ? MANIFEST_FLOOR_BYTES + nretired * MANIFEST_RETIRED_BYTES : 0;
    if (dim == 0 || dim > COLD_MAX_DIM || metric > GV_DISTANCE_DOT_PRODUCT || ntokens > COLD_COMMIT_TOKENS ||
        nsegs > left / MANIFEST_SEG_BYTES || nlogs > left / MANIFEST_LOG_BYTES ||
        nretired > left / MANIFEST_RETIRED_BYTES ||
        ntokens * 16 + nsegs * MANIFEST_SEG_BYTES + nlogs * MANIFEST_LOG_BYTES + gone > left)
        return NULL;
    ColdSnap *s = snap_new(nsegs, nlogs);
    if (!s) return NULL;
    s->seq = gv_get_u64(buf + 24);
    s->ntokens = ntokens;
    const uint8_t *p = buf + MANIFEST_HEADER, *end = buf + len - 4;
    for (uint32_t i = 0; i < ntokens; i++, p += 16) s->tokens[i] = get_id(p);
    int ok = 1;
    for (size_t i = 0; ok && i < nlogs; i++, p += MANIFEST_LOG_BYTES) {
        uint32_t rows = gv_get_u32(p + 16), dels = gv_get_u32(p + 20);
        uint32_t extra = version > 1 ? gv_get_u32(p + 28) : 0;
        ok = blob_size(rows, dels, dim) + extra <= COLD_MAX_BLOCK && (extra == 0 || (extra > 4 && rows));
        ColdBlob *b = ok ? blob_reuse(known, get_id(p), rows, dels, gv_get_u32(p + 24), extra) : NULL;
        if (b) s->logs[s->nlogs++] = b;
        else ok = 0;
    }
    if (ok && version > 2) {
        s->floor_time = (int64_t)gv_get_u64(p);
        s->floor_seq = gv_get_u64(p + 8);
        p += MANIFEST_FLOOR_BYTES;
        s->retired = (ColdRetired *)gv_alloc((nretired + 1) * sizeof(*s->retired));
        ok = s->retired != NULL;
        for (; ok && s->nretired < nretired; p += MANIFEST_RETIRED_BYTES)
            s->retired[s->nretired++] = (ColdRetired){get_id(p), gv_get_u64(p + 16), (int64_t)gv_get_u64(p + 24)};
    } else {
        s->floor_time = (int64_t)time(NULL);
        s->floor_seq = s->seq;
    }
    for (size_t i = 0; ok && i < nsegs; i++) {
        ok = (size_t)(end - p) >= MANIFEST_SEG_BYTES;
        uint64_t root_len = ok ? gv_get_u64(p + 16) : 0;
        if (!ok || root_len > (uint64_t)(end - p) - MANIFEST_SEG_BYTES) {
            ok = 0;
            break;
        }
        uint32_t dead = gv_get_u32(p + 40), format = version > 1 ? gv_get_u32(p + 48) : 1;
        ok = blob_size(0, dead, dim) <= COLD_MAX_BLOCK && format >= 1 && format <= MANIFEST_VERSION;
        ColdBlob *d = ok && dead ? blob_reuse(known, get_id(p + 24), 0, dead, gv_get_u32(p + 44), 0) : NULL;
        ColdSeg *seg = ok ? seg_reuse(known, get_id(p), p + MANIFEST_SEG_BYTES, (size_t)root_len, dim, format) : NULL;
        ok = seg && (d || !dead);
        if (seg) s->segs[s->nsegs++] = (ColdSegRef){seg, d};
        else blob_release(d);
        p += MANIFEST_SEG_BYTES + root_len;
    }
    if (!ok || p != end) {
        gv_cold_snap_release(s);
        return NULL;
    }
    *dim_out = dim;
    *metric_out = (GV_DistanceType)metric;
    return s;
}

/** @brief Read the manifest from the store; 0 and *@p out, or GV_COLD_*. */
static int manifest_load(GV_ObjectStore *store, const char *key, const ColdSnap *known, ColdSnap **out,
                         size_t *dim, GV_DistanceType *metric) {
    void *data = NULL;
    size_t len = 0;
    char etag[GV_OBJECT_ETAG_MAX];
    int rc = object_store_get_tagged(store, key, &data, &len, etag);
    if (rc != 0) return rc == GV_OBJECT_NOT_FOUND ? GV_COLD_NOT_FOUND : GV_COLD_ERROR;
    ColdSnap *s = etag[0] ? manifest_decode((const uint8_t *)data, len, known, dim, metric) : NULL;
    gv_free(data);
    if (!s) return GV_COLD_ERROR;
    memcpy(s->etag, etag, sizeof(etag));
    *out = s;
    return 0;
}

/** @brief Install the newest manifest, leaving the lease alone; 0 or GV_COLD_*. */
static int snap_refresh(GV_ColdIndex *ci) {
    ColdSnap *cur = gv_cold_snap_acquire(ci), *s = NULL;
    size_t dim = 0;
    GV_DistanceType metric;
    int rc = manifest_load(ci->store, ci->manifest_key, cur, &s, &dim, &metric);
    gv_cold_snap_release(cur);
    if (rc != 0) return rc;
    if (dim != ci->dim || metric != ci->metric) {
        gv_cold_snap_release(s);
        return GV_COLD_ERROR;
    }
    snap_install(ci, s);
    return 0;
}

int cold_index_refresh(GV_ColdIndex *ci) {
    if (!ci) return GV_COLD_ERROR;
    int rc = snap_refresh(ci);
    return rc != 0 ? rc : gv_cold_lease_read(ci) == 0 ? 0 : GV_COLD_ERROR;
}

/** @brief gv_alloc'd "<prefix>/manifest", or NULL. */
static char *manifest_key(const char *prefix) {
    size_t n = strlen(prefix) + sizeof("/manifest");
    char *key = (char *)gv_alloc(n);
    if (key) snprintf(key, n, "%s/manifest", prefix);
    return key;
}

/** @brief 1 when blocks can be used in place as little-endian columns. */
static int host_supported(void) {
    const uint16_t one = 1;
    return *(const uint8_t *)&one == 1;
}

int cold_index_create(GV_ObjectStore *store, const char *prefix, size_t dim, GV_DistanceType metric) {
    if (!store || !prefix || !*prefix || dim == 0 || dim > COLD_MAX_DIM || !host_supported() ||
        (metric != GV_DISTANCE_EUCLIDEAN && metric != GV_DISTANCE_COSINE && metric != GV_DISTANCE_DOT_PRODUCT))
        return GV_COLD_ERROR;
    ColdSnap *s = snap_new(0, 0);
    char *key = manifest_key(prefix);
    uint8_t *buf = NULL;
    size_t len = 0;
    ColdId token;
    int rc = GV_COLD_ERROR;
    if (s && key && gv_cold_id_new(&token) == 0) {
        s->seq = 1;
        snap_push_token(s, token);
        buf = manifest_encode(s, dim, metric, &len);
    }
    if (buf) {
        rc = object_store_put_if_absent(store, key, buf, len, NULL);
        ColdSnap *now = NULL;
        size_t d;
        GV_DistanceType m;
        if (rc != 0 && rc != GV_OBJECT_UNSUPPORTED && manifest_load(store, key, NULL, &now, &d, &m) == 0) {
            rc = snap_has_token(now, token) ? 0 : GV_COLD_CONFLICT;
            gv_cold_snap_release(now);
        }
        if (rc != 0 && rc != GV_COLD_CONFLICT) rc = GV_COLD_ERROR;
    }
    gv_free(buf);
    gv_free(key);
    gv_cold_snap_release(s);
    return rc;
}

/** @brief Scratch directory when the caller names none. */
static const char *default_tmp_dir(void) {
    static const char *const vars[] = {"TMPDIR", "TEMP", "TMP"};
    for (size_t i = 0; i < 3; i++) {
        const char *v = getenv(vars[i]);
        if (v && *v) return v;
    }
    return "/tmp";
}

GV_ColdIndex *cold_index_open(GV_ObjectStore *store, const char *prefix, const GV_ColdConfig *config, int *error) {
    int scratch;
    if (!error) error = &scratch;
    *error = GV_COLD_ERROR;
    if (!store || !prefix || !*prefix || !host_supported()) return NULL;
    GV_ColdConfig cfg = {0};
    if (config) cfg = *config;
    GV_ColdIndex *ci = (GV_ColdIndex *)gv_calloc(1, sizeof(*ci));
    if (!ci) return NULL;
    pthread_mutex_init(&ci->snap_mu, NULL);
    pthread_mutex_init(&ci->commit_mu, NULL);
    pthread_mutex_init(&ci->lease_mu, NULL);
    pthread_mutex_init(&ci->fetch_mu, NULL);
    pthread_cond_init(&ci->fetch_cv, NULL);
    pthread_cond_init(&ci->memory_cv, NULL);
    ci->memory_limit = cfg.memory_bytes ? cfg.memory_bytes : COLD_DEFAULT_MEMORY;
    ci->store = store;
    ci->lease_sec = cfg.lease_sec;
    ci->code_bytes = COLD_FILTER_BYTES;
    ci->max_segments = cfg.max_segments ? cfg.max_segments : COLD_DEFAULT_SEGMENTS;
    ci->cache_bytes = cfg.cache_bytes ? cfg.cache_bytes : COLD_DEFAULT_CACHE;
    ci->rows_per_list = cfg.rows_per_list;
    ci->filter_copies = cfg.filter_copies == GV_COLD_NO_COPIES ? 0 : cfg.filter_copies ? cfg.filter_copies : COLD_DEFAULT_COPIES;
    long cpus = gv_get_cpu_count();
    ci->threads = cfg.build_threads ? cfg.build_threads : (size_t)(cpus > 0 ? cpus : 1);
    atomic_store(&ci->nprobe, cfg.nprobe);
    atomic_store(&ci->rerank, cfg.rerank);
    ColdSnap *first = NULL;
    ci->prefix = gv_dup_cstr(prefix);
    ci->manifest_key = manifest_key(prefix);
    ci->tmp_dir = gv_dup_cstr(cfg.tmp_dir ? cfg.tmp_dir : (cfg.cache_dir ? cfg.cache_dir : default_tmp_dir()));
    if (ci->prefix && ci->manifest_key && ci->tmp_dir)
        *error = manifest_load(store, ci->manifest_key, NULL, &first, &ci->dim, &ci->metric);
    if (first) snap_install(ci, first);
    if (*error == 0 && gv_cold_codec_init(&ci->codec, ci->dim) != 0) *error = GV_COLD_ERROR;
    if (*error == 0 && cfg.cache_dir) {
        ci->cache = gv_cold_cache_open(cfg.cache_dir, ci->cache_bytes);
        if (!ci->cache) *error = GV_COLD_ERROR;
    }
    if (*error == 0 && gv_cold_lease_read(ci) != 0) *error = GV_COLD_ERROR;
    if (*error != 0) {
        cold_index_close(ci);
        return NULL;
    }
    return ci;
}

void cold_index_close(GV_ColdIndex *ci) {
    if (!ci) return;
    gv_cold_lease_end(ci, &ci->lease);
    gv_cold_snap_release(ci->snap);
    gv_cold_cache_close(ci->cache);
    gv_cold_codec_free(&ci->codec);
    pthread_mutex_destroy(&ci->snap_mu);
    pthread_mutex_destroy(&ci->commit_mu);
    pthread_mutex_destroy(&ci->lease_mu);
    pthread_mutex_destroy(&ci->fetch_mu);
    pthread_cond_destroy(&ci->fetch_cv);
    pthread_cond_destroy(&ci->memory_cv);
    gv_id_map_free(&ci->flights);
    gv_free(ci->prefix);
    gv_free(ci->manifest_key);
    gv_free(ci->tmp_dir);
    gv_free(ci);
}

void cold_index_set_search(GV_ColdIndex *ci, size_t nprobe, size_t rerank) {
    if (!ci) return;
    atomic_store(&ci->nprobe, nprobe);
    atomic_store(&ci->rerank, rerank);
}

int cold_index_info(GV_ColdIndex *ci, GV_ColdInfo *out) {
    if (!ci || !out) return GV_COLD_ERROR;
    ColdSnap *s = gv_cold_snap_acquire(ci);
    *out = (GV_ColdInfo){.dimension = ci->dim, .metric = ci->metric, .version = s->seq, .segments = s->nsegs};
    for (size_t i = 0; i < s->nsegs; i++) {
        out->segment_rows += s->segs[i].seg->root.rows;
        if (s->segs[i].dead) out->dead_rows += s->segs[i].dead->dels;
    }
    pthread_mutex_lock(&ci->fetch_mu);
    out->memory_peak = ci->memory_peak;
    pthread_mutex_unlock(&ci->fetch_mu);
    for (size_t i = 0; i < s->nlogs; i++) {
        out->pending_rows += s->logs[i]->rows;
        out->pending_deletes += s->logs[i]->dels;
    }
    gv_cold_snap_release(s);
    return 0;
}

/**
 * @brief Apply @p fn to the newest manifest and install the result with a conditional put, rebasing on conflicts.
 *
 * Every attempt carries the same token, so a put whose outcome was lost is recognised in a later manifest.
 * GV_COLD_ERROR leaves the outcome unknown; *@p attempted says whether any put was sent.
 */
int gv_cold_commit(GV_ColdIndex *ci, ColdMutate fn, void *arg, int *attempted) {
    ColdId token;
    *attempted = 0;
    if (gv_cold_id_new(&token) != 0) return GV_COLD_ERROR;
    uint64_t rng = token.hi;
    int rc = GV_COLD_CONFLICT;
    pthread_mutex_lock(&ci->commit_mu);
    for (int i = 0; i < COMMIT_ATTEMPTS && rc == GV_COLD_CONFLICT; i++) {
        ColdSnap *base = gv_cold_snap_acquire(ci), *next = NULL;
        if (*attempted && snap_has_token(base, token)) {
            gv_cold_snap_release(base);
            rc = 0;
            break;
        }
        rc = fn(ci, base, &next, arg);
        size_t len = 0;
        uint8_t *buf = NULL;
        if (rc == 0) {
            next->seq = base->seq + 1;
            memcpy(next->tokens, base->tokens, sizeof(next->tokens));
            next->ntokens = base->ntokens;
            snap_push_token(next, token);
            buf = gv_cold_retire(base, next) == 0 ? manifest_encode(next, ci->dim, ci->metric, &len) : NULL;
            if (!buf) rc = GV_COLD_ERROR;
        }
        if (rc == 0) {
            *attempted = 1;
            rc = object_store_put_if_match(ci->store, ci->manifest_key, buf, len, base->etag, next->etag);
            if (rc == 0 && next->etag[0]) {
                snap_install(ci, next);
                next = NULL;
            } else {
                if (rc == GV_OBJECT_CONFLICT && i > 0)
                    gv_http_sleep_ms((long)((rng = gv_mix64(rng + 1)) % (uint64_t)(10 << (i < 6 ? i : 6))));
                rc = rc == GV_OBJECT_UNSUPPORTED || snap_refresh(ci) != 0 ? GV_COLD_ERROR : GV_COLD_CONFLICT;
            }
        }
        gv_free(buf);
        gv_cold_snap_release(next);
        gv_cold_snap_release(base);
    }
    pthread_mutex_unlock(&ci->commit_mu);
    return rc;
}

ColdSnap *gv_cold_snap_copy(const ColdSnap *base) {
    ColdSnap *s = snap_new(base->nsegs + 1, base->nlogs + 1);
    if (!s) return NULL;
    for (size_t i = 0; i < base->nsegs; i++) snap_add_seg(s, base->segs[i].seg, base->segs[i].dead);
    for (size_t i = 0; i < base->nlogs; i++) snap_add_log(s, base->logs[i]);
    return s;
}

static int mutate_add_log(GV_ColdIndex *ci, const ColdSnap *base, ColdSnap **next, void *arg) {
    (void)ci;
    *next = gv_cold_snap_copy(base);
    if (!*next) return GV_COLD_ERROR;
    snap_add_log(*next, (ColdBlob *)arg);
    return 0;
}

/** @brief Upload a write object, with the checksummed records @p extra if any; its contents stay in memory. NULL on failure. */
static ColdBlob *blob_upload(GV_ColdIndex *ci, const uint64_t *ids, const float *vectors, size_t rows, size_t dels,
                             const ColdOut *extra, const char *suffix) {
    ColdId id;
    uint64_t size = blob_size(rows, dels, ci->dim);
    size_t extra_len = extra ? extra->len : 0;
    if (size + extra_len > COLD_MAX_BLOCK || gv_cold_id_new(&id) != 0) return NULL;
    uint8_t *data = (uint8_t *)gv_alloc((size_t)size + extra_len), *kept = (uint8_t *)gv_alloc(extra_len + 1);
    char *key = gv_cold_key(ci->prefix, id, suffix);
    ColdBlob *b = NULL;
    if (data && kept && key) {
        gv_put_u32(data, (uint32_t)rows);
        gv_put_u32(data + 4, (uint32_t)dels);
        memcpy(data + 8, ids, (rows + dels) * 8);
        if (rows) memcpy(data + 8 + rows * 8, vectors, rows * ci->dim * sizeof(float));
        if (extra_len) {
            memcpy(data + size, extra->buf, extra_len);
            memcpy(kept, extra->buf, extra_len);
        }
        if (object_store_put(ci->store, key, data, (size_t)size + extra_len) == 0)
            b = blob_new(id, (uint32_t)rows, (uint32_t)dels, gv_cold_crc(data, (size_t)size), (uint32_t)extra_len);
    }
    if (b) atomic_store(&b->data, data);
    else gv_free(data);
    if (b && extra_len) atomic_store(&b->extra, kept);
    else gv_free(kept);
    gv_free(key);
    return b;
}

/** @brief Best-effort delete of an object that was never published. */
static void blob_discard(GV_ColdIndex *ci, const ColdBlob *b, const char *suffix) {
    char *key = b ? gv_cold_key(ci->prefix, b->id, suffix) : NULL;
    if (key) (void)object_store_delete(ci->store, key);
    gv_free(key);
}

/** @brief Upload and commit one write object. */
static int cold_write(GV_ColdIndex *ci, const uint64_t *ids, const float *vectors, size_t rows, size_t dels, const ColdOut *extra) {
    ColdBlob *b = blob_upload(ci, ids, vectors, rows, dels, extra, ".log");
    if (!b) return GV_COLD_ERROR;
    int attempted, rc = gv_cold_commit(ci, mutate_add_log, b, &attempted);
    if (rc != 0 && !attempted) blob_discard(ci, b, ".log");
    blob_release(b);
    return rc;
}

int cold_index_append_docs(GV_ColdIndex *ci, const uint64_t *ids, const float *vectors, const GV_ColdDoc *docs, size_t n) {
    if (!ci || (n && (!ids || !vectors)) || n > UINT32_MAX) return GV_COLD_ERROR;
    for (size_t i = 0; i < n; i++) {
        if (!gv_cold_row_fits(vectors + i * ci->dim, ci->dim)) return GV_COLD_ERROR;
    }
    ColdOut extra = {0}, rec = {0};
    int rc = 0, any = 0;
    for (size_t i = 0; docs && rc == 0 && i < n; i++) {
        rec.len = 0;
        rc = gv_cold_record_encode(&rec, &docs[i]);
        any |= rec.len > 0;
        cold_out_varint(&extra, rec.len);
        cold_out_bytes(&extra, rec.buf, rec.len);
        if (extra.len > COLD_MAX_BLOCK) rc = -1;
    }
    if (any && rc == 0) cold_out_u32(&extra, extra.failed ? 0 : gv_cold_crc(extra.buf, extra.len));
    if (rc != 0 || extra.failed) rc = GV_COLD_ERROR;
    else if (n) rc = cold_write(ci, ids, vectors, n, 0, any ? &extra : NULL);
    gv_free(extra.buf);
    gv_free(rec.buf);
    return rc;
}

int cold_index_append(GV_ColdIndex *ci, const uint64_t *ids, const float *vectors, size_t n) {
    return cold_index_append_docs(ci, ids, vectors, NULL, n);
}

int cold_index_delete(GV_ColdIndex *ci, const uint64_t *ids, size_t n) {
    if (!ci || (n && !ids) || n > UINT32_MAX) return GV_COLD_ERROR;
    return n ? cold_write(ci, ids, NULL, 0, n, NULL) : 0;
}

/** Rows fed to a build: old segments being merged, then pending rows, then the caller's. */
typedef struct {
    GV_ColdIndex *ci;
    ColdSnap *base;
    const ColdPendingSet *pending;
    const uint8_t *merge;   /**< Nonzero for every segment whose rows are read. */
    int old;                /**< Old segments are left to read. */
    ColdLease lease;
    GV_ColdRowFn next;
    GV_ColdDocFn next_docs;
    void *arg;
    GV_ColdDoc *docs;
    ColdIn **log_recs;
    uint8_t *doc_table;
    ColdIn doc_dir;
    uint8_t *doc_block;
    ColdIn doc_in;
    uint32_t doc_left;
    size_t seg;
    size_t group;
    size_t list;
    size_t pending_at;
    uint8_t *codes;
    float *vecs;
    size_t rows;
    size_t row;
    GV_ColdStats st;
} ColdSource;

/** @brief Fetch one checksummed block into a new buffer, bypassing the cache; NULL on failure. */
static uint8_t *source_block(ColdSource *s, const ColdSeg *seg, ColdAddr a) {
    if (a.len < 4 || a.len > COLD_MAX_BLOCK) return NULL;
    ColdFetch f = block_fetch(seg->id, a, (uint8_t *)gv_alloc(a.len));
    f.no_cache = 1;
    if (f.buf && gv_cold_fetch_all(s->ci, &f, 1, &s->st) == 0) return f.buf;
    gv_free(f.buf);
    return NULL;
}

/** @brief Start on segment @p seg's stored records, if it has any; 0 or -1. */
static int source_open_docs(ColdSource *s, ColdSeg *seg) {
    gv_free(s->doc_table);
    s->doc_table = NULL;
    s->doc_left = 0;
    s->doc_in = (ColdIn){0};
    if (seg->root.aux.len == 0) return 0;
    ColdLoad load = {0};
    int rc = gv_cold_load_aux(&load, seg) == 0 && gv_cold_load_run(s->ci, &load, &s->st) == 0 ? 0 : -1;
    gv_cold_load_free(&load);
    if (rc != 0) return -1;
    ColdAddr a = atomic_load(&seg->aux)->docs;
    s->doc_table = source_block(s, seg, a);
    if (s->doc_table) s->doc_dir = (ColdIn){s->doc_table, s->doc_table + a.len - 4, 0};
    return s->doc_table ? 0 : -1;
}

/** @brief Record of the old segments' next row, dead or not; 0 or -1. */
static int source_record(ColdSource *s, const ColdSeg *seg, ColdIn *rec) {
    *rec = (ColdIn){0};
    if (!s->doc_table) return 0;
    if (s->doc_left == 0) {
        s->doc_left = cold_in_u32(&s->doc_dir);
        ColdAddr a = cold_in_addr(&s->doc_dir);
        gv_free(s->doc_block);
        s->doc_block = s->doc_dir.bad || s->doc_left == 0 ? NULL : source_block(s, seg, a);
        if (!s->doc_block) return -1;
        s->doc_in = (ColdIn){s->doc_block, s->doc_block + a.len - 4, 0};
    }
    s->doc_left--;
    uint64_t n = cold_in_varint(&s->doc_in);
    const uint8_t *p = cold_in(&s->doc_in, n);
    if (!p) return -1;
    *rec = (ColdIn){p, p + n, 0};
    return 0;
}

/** @brief Locate the record of every row of every pending log; 0 or -1. */
static int source_log_records(ColdSource *s) {
    s->log_recs = (ColdIn **)gv_calloc(s->base->nlogs + 1, sizeof(*s->log_recs));
    if (!s->log_recs) return -1;
    for (size_t i = 0; i < s->base->nlogs; i++) {
        const ColdBlob *b = s->base->logs[i];
        if (!b->extra_len) continue;
        const uint8_t *extra = atomic_load(&b->extra);
        ColdIn in = {extra, extra + b->extra_len - 4, 0}, *r = (ColdIn *)gv_alloc(b->rows * sizeof(*r));
        s->log_recs[i] = r;
        for (uint32_t row = 0; r && row < b->rows; row++) {
            uint64_t n = cold_in_varint(&in);
            const uint8_t *p = cold_in(&in, n);
            r[row] = (ColdIn){p, p ? p + n : NULL, 0};
        }
        if (!r || in.bad || in.p != in.end) return -1;
    }
    return 0;
}

static void source_free(ColdSource *s) {
    for (size_t i = 0; s->log_recs && i < s->base->nlogs; i++) gv_free(s->log_recs[i]);
    gv_free(s->log_recs);
    gv_free(s->docs);
    gv_free(s->doc_table);
    gv_free(s->doc_block);
    gv_free(s->codes);
    gv_free(s->vecs);
}

/** @brief Read the next list of the old segments; 1, 0 at the end, or -1. */
static int source_next_list(ColdSource *s) {
    GV_ColdIndex *ci = s->ci;
    while (s->seg < s->base->nsegs) {
        ColdSeg *seg = s->base->segs[s->seg].seg;
        if (!s->merge[s->seg] || s->group == seg->root.ngroups) {
            s->seg++;
            s->group = s->list = 0;
            continue;
        }
        if (s->group == 0 && s->list == 0 && source_open_docs(s, seg) != 0) return -1;
        ColdLoad load = {0};
        int rc = gv_cold_load_group(&load, seg, s->group) == 0 ? gv_cold_load_run(ci, &load, &s->st) : -1;
        gv_cold_load_free(&load);
        if (rc != 0) return -1;
        const ColdGroup *g = atomic_load(&seg->groups[s->group]);
        if (s->list == g->count) {
            s->group++;
            s->list = 0;
            continue;
        }
        const ColdList *l = &g->lists[s->list++];
        size_t bytes = (size_t)l->rows * ci->dim * sizeof(float);
        gv_free(s->codes);
        gv_free(s->vecs);
        s->codes = (uint8_t *)gv_alloc(l->codes.len);
        s->vecs = (float *)gv_alloc(bytes);
        if (!s->codes || !s->vecs) return -1;
        ColdFetch f[2] = {block_fetch(seg->id, l->codes, s->codes),
                          {.id = seg->id, .part = l->vec_part, .off = l->vec_off, .len = (uint32_t)bytes,
                           .buf = (uint8_t *)s->vecs, .check = CHECK_NONE, .no_cache = 1}};
        f[0].no_cache = 1;
        if (gv_cold_fetch_all(ci, f, 2, &s->st) != 0) return -1;
        s->rows = l->rows;
        s->row = 0;
        return 1;
    }
    return 0;
}

/** @brief ColdRowSource over the old segments, the pending rows and the caller's rows. */
static long source_rows(void *arg, size_t max, uint64_t *ids, float *vectors, ColdOut *records, uint32_t *rec_len) {
    ColdSource *s = (ColdSource *)arg;
    size_t n = 0, dim = s->ci->dim;
    if (gv_cold_lease_build(s->ci, &s->lease, s->base->seq) != 0) return -1;
    while (s->old && n < max) {
        if (s->row == s->rows) {
            int rc = source_next_list(s);
            if (rc < 0) return -1;
            if (rc == 0) {
                s->old = 0;
                break;
            }
        }
        ColdCodes b;
        gv_cold_codes_map(&b, s->codes, s->rows);
        for (; s->row < s->rows && n < max; s->row++) {
            uint64_t id = gv_get_u64(b.ids + s->row * 8);
            const float *v = s->vecs + s->row * dim;
            ColdIn rec;
            if (source_record(s, s->base->segs[s->seg].seg, &rec) != 0) return -1;
            if (!gv_cold_row_live(&s->base->segs[s->seg], s->pending, id)) continue;
            if (gv_cold_crc(v, dim * sizeof(float)) != gv_get_u32(b.vec_crc + s->row * 4)) return -1;
            ids[n] = id;
            rec_len[n] = (uint32_t)(rec.end - rec.p);
            cold_out_bytes(records, rec.p, rec_len[n]);
            memcpy(vectors + n++ * dim, v, dim * sizeof(float));
        }
    }
    for (; n < max && s->pending_at < s->pending->count; s->pending_at++) {
        const ColdPending *p = &s->pending->items[s->pending_at];
        const ColdBlob *b = s->base->logs[p->log];
        if (p->row >= b->rows) continue;
        ColdIn rec = s->log_recs[p->log] ? s->log_recs[p->log][p->row] : (ColdIn){0};
        ids[n] = p->id;
        rec_len[n] = (uint32_t)(rec.end - rec.p);
        cold_out_bytes(records, rec.p, rec_len[n]);
        memcpy(vectors + n++ * dim, blob_vectors(b, atomic_load(&b->data)) + (size_t)p->row * dim, dim * sizeof(float));
    }
    if (n || (!s->next && !s->next_docs)) return (long)n;
    memset(rec_len, 0, max * sizeof(*rec_len));
    if (s->next) return s->next(s->arg, max, ids, vectors);
    if (!s->docs && !(s->docs = (GV_ColdDoc *)gv_alloc(max * sizeof(*s->docs)))) return -1;
    memset(s->docs, 0, max * sizeof(*s->docs));
    long got = s->next_docs(s->arg, max, ids, vectors, s->docs);
    if (got > (long)max) return -1;
    for (long i = 0; i < got; i++) {
        size_t start = records->len;
        if (gv_cold_record_encode(records, &s->docs[i]) != 0) return -1;
        rec_len[i] = (uint32_t)(records->len - start);
    }
    return got;
}

/** What a build publishes and the state it was built on. */
typedef struct {
    const ColdSnap *base;
    ColdSeg *seg;
    ColdBlob **dead;
    const uint8_t *merge;
} ColdPublish;

/** @brief Swap the consumed state for the new segment, refusing when a rival build changed it meanwhile. */
static int mutate_publish(GV_ColdIndex *ci, const ColdSnap *now, ColdSnap **next, void *arg) {
    (void)ci;
    const ColdPublish *p = (const ColdPublish *)arg;
    const ColdSnap *base = p->base;
    int same = now->nsegs == base->nsegs && now->nlogs >= base->nlogs;
    for (size_t i = 0; same && i < base->nsegs; i++) {
        const ColdBlob *a = base->segs[i].dead, *b = now->segs[i].dead;
        same = id_eq(base->segs[i].seg->id, now->segs[i].seg->id) && !a == !b && (!a || id_eq(a->id, b->id));
    }
    for (size_t i = 0; same && i < base->nlogs; i++) same = id_eq(base->logs[i]->id, now->logs[i]->id);
    if (!same) return GV_COLD_STALE;
    ColdSnap *s = snap_new(base->nsegs + 1, now->nlogs);
    if (!s) return GV_COLD_ERROR;
    for (size_t i = 0; i < base->nsegs; i++) {
        if (p->merge[i]) continue;
        ColdSeg *seg = base->segs[i].seg;
        if (!p->dead[i] || p->dead[i]->dels < seg->root.rows) snap_add_seg(s, seg, p->dead[i]);
    }
    if (p->seg) snap_add_seg(s, p->seg, NULL);
    for (size_t i = base->nlogs; i < now->nlogs; i++) snap_add_log(s, now->logs[i]);
    *next = s;
    return 0;
}

/** @brief Copy to @p out the members of sorted @p ids that segment @p seg holds; 0 or GV_COLD_*. */
static int seg_intersect(GV_ColdIndex *ci, const ColdSeg *seg, const uint64_t *ids, size_t n, uint64_t *out, size_t *count) {
    const ColdRoot *r = &seg->root;
    size_t at = 0;
    int rc = 0;
    GV_ColdStats st = {0};
    *count = 0;
    for (size_t run = 0; rc == 0 && run < r->nruns && at < n;) {
        ColdFetch f[COLD_RUN_BATCH];
        size_t from[COLD_RUN_BATCH], upto[COLD_RUN_BATCH], m = 0;
        for (; run < r->nruns && at < n && m < COLD_RUN_BATCH; run++) {
            while (at < n && ids[at] < r->runs[run].first_id) at++;
            size_t end = at;
            while (end < n && (run + 1 == r->nruns || ids[end] < r->runs[run + 1].first_id)) end++;
            if (end == at) continue;
            ColdAddr a = r->runs[run].addr;
            f[m] = block_fetch(seg->id, a, (uint8_t *)gv_alloc(a.len));
            f[m].no_cache = 1;
            from[m] = at;
            upto[m] = at = end;
            if (!f[m++].buf) rc = GV_COLD_ERROR;
        }
        if (rc == 0) rc = gv_cold_fetch_all(ci, f, m, &st);
        for (size_t i = 0; i < m; i++) {
            const uint64_t *have = (const uint64_t *)(const void *)f[i].buf;
            for (size_t j = from[i]; rc == 0 && j < upto[i]; j++) {
                if (gv_cold_has_id(have, f[i].len / 8, ids[j])) out[(*count)++] = ids[j];
            }
            gv_free(f[i].buf);
        }
    }
    return rc;
}

/** @brief New dead list of one segment once the ids in @p gone are superseded; keeps the old handle when unchanged. */
static int seg_kill(GV_ColdIndex *ci, const ColdSegRef *ref, const uint64_t *gone, size_t n, ColdBlob **out) {
    size_t old = ref->dead ? ref->dead->dels : 0, hits = 0;
    uint64_t *ids = (uint64_t *)gv_alloc((n + old + 1) * sizeof(uint64_t));
    if (!ids) return GV_COLD_ERROR;
    int rc = seg_intersect(ci, ref->seg, gone, n, ids, &hits);
    if (rc == 0 && old) memcpy(ids + hits, blob_ids(atomic_load(&ref->dead->data)), old * sizeof(uint64_t));
    size_t total = 0;
    if (rc == 0) {
        qsort(ids, hits + old, sizeof(uint64_t), gv_cold_cmp_u64);
        for (size_t i = 0; i < hits + old; i++) {
            if (i == 0 || ids[i] != ids[i - 1]) ids[total++] = ids[i];
        }
        if (total == old) {
            *out = ref->dead;
            if (*out) atomic_fetch_add(&(*out)->refs, 1);
        } else {
            *out = blob_upload(ci, ids, NULL, 0, total, NULL, ".dead");
            if (!*out) rc = GV_COLD_ERROR;
        }
    }
    gv_free(ids);
    return rc;
}

/** @brief Dead lists for every segment not in @p merge; 0 or GV_COLD_*. */
static int publish_dead(GV_ColdIndex *ci, const ColdSnap *base, const ColdPendingSet *pending, const ColdBuilt *built,
                        const uint8_t *merge, ColdBlob **dead) {
    size_t n = 0, max = pending->count + (size_t)built->rows;
    uint64_t *gone = (uint64_t *)gv_alloc((max + 1) * sizeof(uint64_t));
    if (!gone) return GV_COLD_ERROR;
    size_t a = 0, b = 0;
    while (a < pending->count || b < built->rows) {
        uint64_t x = a < pending->count ? pending->items[a].id : UINT64_MAX;
        uint64_t y = b < built->rows ? built->ids[b] : UINT64_MAX;
        uint64_t id = x < y ? x : y;
        if (a < pending->count && x == id) a++;
        if (b < built->rows && y == id) b++;
        gone[n++] = id;
    }
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < base->nsegs; i++) if (!merge[i]) rc = seg_kill(ci, &base->segs[i], gone, n, &dead[i]);
    gv_free(gone);
    return rc;
}

/** Which old segments a build takes in. */
typedef enum { MERGE_NONE, MERGE_SMALL, MERGE_ALL } ColdMerge;

/** @brief Rows of a segment that were live at the last compaction. */
static uint64_t seg_live(const ColdSegRef *r) {
    return r->seg->root.rows - (r->dead ? r->dead->dels : 0);
}

/** @brief Mark in @p merge the segments to rewrite along with @p fresh new rows, leaving at most @p most; returns their number. */
static size_t pick_merge(const ColdSnap *s, ColdMerge how, uint64_t fresh, size_t most, uint8_t *merge) {
    size_t n = 0;
    for (size_t i = 0; i < s->nsegs; i++) {
        merge[i] = how == MERGE_ALL || (how == MERGE_SMALL && seg_live(&s->segs[i]) * 2 <= s->segs[i].seg->root.rows);
        if (merge[i]) fresh += seg_live(&s->segs[i]);
        n += merge[i];
    }
    while (how == MERGE_SMALL && n < s->nsegs) {
        size_t least = SIZE_MAX;
        for (size_t i = 0; i < s->nsegs; i++) {
            if (!merge[i] && (least == SIZE_MAX || seg_live(&s->segs[i]) < seg_live(&s->segs[least]))) least = i;
        }
        uint64_t rows = seg_live(&s->segs[least]);
        if (rows > COLD_MERGE_RATIO * fresh && s->nsegs - n + (fresh > 0) <= most) break;
        merge[least] = 1;
        fresh += rows;
        n++;
    }
    return n;
}

/** @brief 1 when a segment in @p merge has dead rows to drop or, in a full merge, an older format. */
static int merge_reclaims(const ColdSnap *s, ColdMerge how, const uint8_t *merge) {
    for (size_t i = 0; i < s->nsegs; i++) {
        if (merge[i] && (s->segs[i].dead || (how == MERGE_ALL && s->segs[i].seg->version < MANIFEST_VERSION))) return 1;
    }
    return 0;
}

/** @brief ColdBuildSpec::alive over a ColdSource. */
static int source_alive(void *arg) {
    ColdSource *s = (ColdSource *)arg;
    return gv_cold_lease_build(s->ci, &s->lease, s->base->seq);
}

/** @brief Build one segment from the pending rows, @p next's rows and the old segments @p how picks; publish it. */
static int cold_rebuild(GV_ColdIndex *ci, GV_ColdRowFn next, GV_ColdDocFn next_docs, void *arg, ColdMerge how) {
    ColdSnap *base = gv_cold_snap_acquire(ci);
    uint8_t *merge = (uint8_t *)gv_calloc(base->nsegs + 1, 1);
    uint64_t fresh = 0;
    for (size_t i = 0; i < base->nlogs; i++) fresh += base->logs[i]->rows;
    size_t merged = merge ? pick_merge(base, how, fresh, ci->max_segments, merge) : 0;
    if (merge && how != MERGE_NONE && base->nlogs == 0 && (merged == 0 || (merged == 1 && !merge_reclaims(base, how, merge)))) {
        gv_free(merge);
        gv_cold_snap_release(base);
        return 0;
    }
    ColdLoad load = {0};
    int rc = merge && gv_cold_load_writes(&load, ci, base, 1) == 0 ? 0 : GV_COLD_ERROR;
    GV_ColdStats st = {0};
    if (rc == 0) rc = gv_cold_load_run(ci, &load, &st);
    gv_cold_load_free(&load);
    ColdSource src = {.ci = ci, .base = base, .merge = merge, .old = merged > 0, .next = next, .next_docs = next_docs, .arg = arg};
    if (rc == 0 && (!(src.pending = gv_cold_pending(base)) || source_log_records(&src) != 0)) rc = GV_COLD_ERROR;
    ColdBuildSpec spec = {.store = ci->store, .prefix = ci->prefix, .tmp_dir = ci->tmp_dir, .dim = ci->dim,
                          .metric = ci->metric, .rows_per_list = ci->rows_per_list, .threads = ci->threads, .filter_copies = ci->filter_copies,
                          .next = source_rows, .alive = source_alive, .arg = &src};
    ColdBuilt built = {0};
    if (rc == 0 && gv_cold_build(&spec, &built) != 0) rc = GV_COLD_ERROR;
    source_free(&src);
    ColdPublish pub = {.base = base, .merge = merge};
    pub.dead = (ColdBlob **)gv_calloc(base->nsegs + 1, sizeof(*pub.dead));
    if (!pub.dead && rc == 0) rc = GV_COLD_ERROR;
    if (rc == 0 && built.rows) {
        pub.seg = seg_new(built.id, built.root, built.root_len, ci->dim, MANIFEST_VERSION);
        if (!pub.seg) rc = GV_COLD_ERROR;
    }
    if (rc == 0) rc = publish_dead(ci, base, src.pending, &built, merge, pub.dead);
    int attempted = 0;
    if (rc == 0 && source_alive(&src) != 0) rc = GV_COLD_ERROR;
    if (rc == 0) rc = gv_cold_commit(ci, mutate_publish, &pub, &attempted);
    if (rc != 0 && !attempted) {
        if (built.rows) gv_cold_built_discard(&spec, &built);
        for (size_t i = 0; pub.dead && i < base->nsegs; i++) {
            if (pub.dead[i] && pub.dead[i] != base->segs[i].dead) blob_discard(ci, pub.dead[i], ".dead");
        }
    }
    for (size_t i = 0; pub.dead && i < base->nsegs; i++) blob_release(pub.dead[i]);
    gv_cold_lease_end(ci, &src.lease);
    gv_free(pub.dead);
    gv_free(merge);
    seg_release(pub.seg);
    gv_cold_built_free(&built);
    gv_cold_snap_release(base);
    if (rc == GV_COLD_STALE) return GV_COLD_CONFLICT;
    return rc == GV_COLD_NOT_FOUND ? GV_COLD_CONFLICT : rc;
}

int cold_index_build(GV_ColdIndex *ci, GV_ColdRowFn next, void *arg) {
    if (!ci || !next) return GV_COLD_ERROR;
    return cold_rebuild(ci, next, NULL, arg, MERGE_NONE);
}

int cold_index_build_docs(GV_ColdIndex *ci, GV_ColdDocFn next, void *arg) {
    if (!ci || !next) return GV_COLD_ERROR;
    return cold_rebuild(ci, NULL, next, arg, MERGE_NONE);
}

int cold_index_compact(GV_ColdIndex *ci, int full) {
    if (!ci) return GV_COLD_ERROR;
    int rc = cold_index_refresh(ci);
    return rc != 0 ? rc : cold_rebuild(ci, NULL, NULL, NULL, full ? MERGE_ALL : MERGE_SMALL);
}

/** @brief Load every group of the snapshot and its pending writes; 0 or GV_COLD_*. */
static int warm_routing(GV_ColdIndex *ci, ColdSnap *s, GV_ColdStats *st) {
    ColdLoad load = {0};
    int rc = gv_cold_load_writes(&load, ci, s, 1) == 0 ? 0 : GV_COLD_ERROR;
    for (size_t i = 0; rc == 0 && i < s->nsegs; i++) {
        rc = gv_cold_load_aux(&load, s->segs[i].seg) == 0 ? 0 : GV_COLD_ERROR;
        for (size_t g = 0; rc == 0 && g < s->segs[i].seg->root.ngroups; g++)
            rc = gv_cold_load_group(&load, s->segs[i].seg, g) == 0 ? 0 : GV_COLD_ERROR;
    }
    if (rc == 0) rc = gv_cold_load_run(ci, &load, st);
    gv_cold_load_free(&load);
    return rc;
}

/**
 * @brief Cache the blocks at the addresses in @p addr within *@p budget; 0 or GV_COLD_*.
 *
 * Those from number @p dict on are dictionary blocks, whose posting regions are appended to @p regions.
 */
static int warm_blocks(GV_ColdIndex *ci, const ColdSeg *s, const ColdOut *addr, size_t dict, ColdOut *regions, ColdCheck check,
                       uint64_t *budget, GV_ColdStats *st) {
    const ColdAddr *a = (const ColdAddr *)(const void *)addr->buf;
    size_t n = addr->len / sizeof(ColdAddr);
    int rc = addr->failed ? GV_COLD_ERROR : 0;
    for (size_t at = 0; rc == 0 && at < n;) {
        ColdLoad load = {0};
        for (size_t bytes = 0; rc == 0 && at < n && bytes < COLD_WARM_BATCH; at++) {
            bytes += a[at].len;
            if (a[at].len > *budget || a[at].len > gv_cold_cache_max_block(ci->cache)) continue;
            *budget -= a[at].len;
            ColdFetch f = block_fetch(s->id, a[at], NULL);
            f.check = check;
            if (gv_cold_load_add(&load, f, LOAD_OWN, NULL, at) != 0) rc = GV_COLD_ERROR;
        }
        if (rc == 0) rc = gv_cold_load_run(ci, &load, st);
        for (size_t i = 0; rc == 0 && i < load.count; i++) {
            if (load.item[i].group >= dict && gv_cold_dict_regions(load.fetch[i].buf, load.fetch[i].len - 4, regions) != 0)
                rc = GV_COLD_ERROR;
        }
        gv_cold_load_free(&load);
    }
    return rc;
}

/** @brief Append @p a to a growable address array held in @p out. */
static void add_addr(ColdOut *out, ColdAddr a) {
    if (a.len) cold_out_bytes(out, &a, sizeof(a));
}

/** @brief Cache the attribute values, row ids, terms and postings of one segment within *@p budget; 0 or GV_COLD_*. */
static int warm_aux(GV_ColdIndex *ci, ColdSeg *s, uint64_t *budget, GV_ColdStats *st) {
    const ColdAux *a = atomic_load(&s->aux);
    if (!a) return 0;
    ColdOut addr = {0}, regions = {0};
    for (uint32_t i = 0; i < a->nkeys; i++) {
        add_addr(&addr, a->keys[i].present.addr);
        add_addr(&addr, a->keys[i].number.addr);
        for (uint32_t j = 0; j < a->keys[i].nblocks; j++) add_addr(&addr, a->keys[i].blocks[j].addr);
    }
    for (uint32_t i = 0; i < a->ndict; i++) add_addr(&addr, a->dict[i].addr);
    int rc = warm_blocks(ci, s, &addr, addr.len / sizeof(ColdAddr) - a->ndict, &regions, CHECK_TRAILER, budget, st);
    for (uint32_t i = 0; i < a->nchunks; i++) add_addr(&regions, a->info[i]);
    if (rc == 0) rc = warm_blocks(ci, s, &regions, SIZE_MAX, NULL, CHECK_NONE, budget, st);
    gv_free(addr.buf);
    gv_free(regions.buf);
    return rc;
}

/** @brief Cache the codes and, within *@p budget, the vector runs of @p n lists of one segment; 0 or GV_COLD_*. */
static int warm_lists(GV_ColdIndex *ci, const ColdSeg *s, const ColdList **l, size_t n, uint64_t *budget, GV_ColdStats *st) {
    ColdFetch *f = (ColdFetch *)gv_calloc(2 * n, sizeof(*f));
    int rc = f ? 0 : GV_COLD_ERROR;
    size_t runs = 0;
    for (size_t i = 0; rc == 0 && i < n; i++) {
        f[i] = block_fetch(s->id, l[i]->codes, (uint8_t *)gv_alloc(l[i]->codes.len));
        if (!f[i].buf) rc = GV_COLD_ERROR;
    }
    if (rc == 0) rc = gv_cold_fetch_all(ci, f, n, st);
    size_t *list_of = (size_t *)gv_alloc(n * sizeof(*list_of));
    if (!list_of) rc = GV_COLD_ERROR;
    for (size_t i = 0; rc == 0 && i < n; i++) {
        uint32_t bytes = l[i]->rows * (uint32_t)(ci->dim * sizeof(float));
        ColdFetch *r = &f[n + runs];
        ColdCacheHit h;
        *r = (ColdFetch){.id = s->id, .part = l[i]->vec_part, .off = l[i]->vec_off, .len = bytes, .no_cache = 1};
        ColdCacheKey key = fetch_key(r, r->off);
        if (bytes > *budget || bytes > gv_cold_cache_max_block(ci->cache)) continue;
        *budget -= bytes;
        if (gv_cold_cache_find(ci->cache, &key, &h) && h.len == bytes) continue;
        r->buf = (uint8_t *)gv_alloc(bytes);
        list_of[runs++] = i;
        if (!r->buf) rc = GV_COLD_ERROR;
    }
    if (rc == 0) rc = gv_cold_fetch_all(ci, f + n, runs, st);
    for (size_t j = 0; rc == 0 && j < runs; j++) {
        const ColdFetch *r = &f[n + j];
        const ColdList *list = l[list_of[j]];
        ColdCodes b;
        gv_cold_codes_map(&b, f[list_of[j]].buf, list->rows);
        size_t row = ci->dim * sizeof(float);
        for (size_t i = 0; rc == 0 && i < list->rows; i++) {
            if (gv_cold_crc(r->buf + i * row, row) != gv_get_u32(b.vec_crc + i * 4)) rc = GV_COLD_ERROR;
        }
        ColdCacheKey key = fetch_key(r, r->off);
        if (rc == 0) gv_cold_cache_put(ci->cache, &key, r->buf, r->len);
    }
    for (size_t i = 0; f && i < 2 * n; i++) gv_free(f[i].buf);
    gv_free(list_of);
    gv_free(f);
    return rc;
}

int cold_index_warm(GV_ColdIndex *ci, uint64_t max_bytes) {
    if (!ci) return GV_COLD_ERROR;
    ColdSnap *s = gv_cold_snap_acquire(ci);
    GV_ColdStats st = {0};
    int rc = warm_routing(ci, s, &st);
    uint64_t budget = ci->cache_bytes / 8 * 7;
    if (max_bytes && max_bytes < budget) budget = max_bytes;
    for (size_t i = 0; ci->cache && i < s->nsegs; i++) {
        uint64_t codes = gv_cold_codes_size((size_t)s->segs[i].seg->root.rows, ci->codec.bits);
        budget = budget > codes ? budget - codes : 0;
    }
    for (size_t i = 0; rc == 0 && ci->cache && i < s->nsegs; i++) rc = warm_aux(ci, s->segs[i].seg, &budget, &st);
    for (size_t i = 0; rc == 0 && ci->cache && i < s->nsegs; i++) {
        const ColdSeg *seg = s->segs[i].seg;
        const ColdList **l = (const ColdList **)gv_alloc((seg->root.nlist + 1) * sizeof(*l));
        size_t n = 0;
        if (!l) rc = GV_COLD_ERROR;
        for (size_t g = 0; rc == 0 && g < seg->root.ngroups; g++) {
            const ColdGroup *grp = atomic_load(&seg->groups[g]);
            for (size_t j = 0; j < grp->count && n < seg->root.nlist; j++) l[n++] = &grp->lists[j];
        }
        for (size_t at = 0; rc == 0 && at < n;) {
            size_t m = 0, bytes = 0;
            while (at + m < n && bytes < COLD_WARM_BATCH) bytes += l[at + m++]->rows * ci->dim * sizeof(float);
            rc = warm_lists(ci, seg, l + at, m, &budget, &st);
            at += m;
        }
        gv_free(l);
    }
    gv_cold_snap_release(s);
    return rc == GV_COLD_NOT_FOUND ? GV_COLD_ERROR : rc;
}
