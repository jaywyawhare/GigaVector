#include "storage/object_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <errno.h>
#include <dirent.h>

#include "core/compat.h"
#include "core/memory.h"
#include "core/atomic_file.h"
#include "core/file_lock.h"
#include "core/io_batch.h"
#include "core/utils.h"
#include "security/auth.h"

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <fcntl.h>
#define gv_mkdir(p) _mkdir(p)
#else
#include <unistd.h>
#include <fcntl.h>
#define gv_mkdir(p) mkdir((p), 0700)
#endif

struct GV_ObjectStore {
    GV_ObjectStoreOps ops;
};

GV_ObjectStore *object_store_wrap(const GV_ObjectStoreOps *ops) {
    if (!ops || !ops->put || !ops->get || !ops->del || !ops->exists) return NULL;
    GV_ObjectStore *os = (GV_ObjectStore *)gv_calloc(1, sizeof(*os));
    if (!os) return NULL;
    os->ops = *ops;
    return os;
}

void object_store_destroy(GV_ObjectStore *os) {
    if (!os) return;
    if (os->ops.destroy) os->ops.destroy(os->ops.ctx);
    gv_free(os);
}

int object_store_put(GV_ObjectStore *os, const char *key, const void *data, size_t len) {
    if (!os || !key) return -1;
    return os->ops.put(os->ops.ctx, key, data, len);
}
int object_store_get(GV_ObjectStore *os, const char *key, void **data_out, size_t *len_out) {
    if (!os || !key || !data_out || !len_out) return -1;
    return os->ops.get(os->ops.ctx, key, data_out, len_out);
}
int object_store_delete(GV_ObjectStore *os, const char *key) {
    if (!os || !key) return -1;
    return os->ops.del(os->ops.ctx, key);
}
int object_store_exists(GV_ObjectStore *os, const char *key) {
    if (!os || !key) return -1;
    return os->ops.exists(os->ops.ctx, key);
}

/** @brief Ranged reads for a backend without a range hook: fetch each distinct object once and slice it. */
static int ranges_from_whole(GV_ObjectStore *os, GV_ObjectRange *r, size_t n) {
    unsigned char *done = (unsigned char *)gv_calloc(n, 1);
    if (!done) return GV_OBJECT_ERROR;
    int rc = 0;
    for (size_t i = 0; i < n; i++) {
        if (done[i]) continue;
        void *data = NULL;
        size_t len = 0;
        int grc = os->ops.get(os->ops.ctx, r[i].key, &data, &len);
        if (grc != 0) {
            int there = os->ops.exists(os->ops.ctx, r[i].key);
            grc = there == 0 ? GV_OBJECT_NOT_FOUND : GV_OBJECT_ERROR;
        }
        for (size_t j = i; j < n; j++) {
            if (done[j] || strcmp(r[j].key, r[i].key) != 0) continue;
            done[j] = 1;
            r[j].status = grc;
            r[j].got = 0;
            if (grc != 0) {
                rc = grc;
                continue;
            }
            if (r[j].off < len) {
                size_t avail = len - (size_t)r[j].off;
                r[j].got = r[j].len < avail ? r[j].len : avail;
                memcpy(r[j].buf, (const char *)data + r[j].off, r[j].got);
            }
        }
        if (grc == 0) gv_free(data);
    }
    gv_free(done);
    return rc;
}

int object_store_get_ranges(GV_ObjectStore *os, GV_ObjectRange *ranges, size_t n) {
    if (!os || (!ranges && n)) return GV_OBJECT_ERROR;
    for (size_t i = 0; i < n; i++) {
        if (!ranges[i].key || (!ranges[i].buf && ranges[i].len)) return GV_OBJECT_ERROR;
        ranges[i].got = 0;
        ranges[i].status = GV_OBJECT_ERROR;
    }
    if (n == 0) return 0;
    return os->ops.get_ranges ? os->ops.get_ranges(os->ops.ctx, ranges, n) : ranges_from_whole(os, ranges, n);
}

int object_store_get_range(GV_ObjectStore *os, const char *key, uint64_t off, size_t len, void *buf, size_t *got) {
    GV_ObjectRange r = {.key = key, .off = off, .len = len, .buf = buf};
    if (!got) return GV_OBJECT_ERROR;
    *got = 0;
    int rc = object_store_get_ranges(os, &r, 1);
    if (rc == 0) *got = r.got;
    return rc;
}

int object_store_get_tagged(GV_ObjectStore *os, const char *key, void **data_out, size_t *len_out,
                            char etag[GV_OBJECT_ETAG_MAX]) {
    if (!os || !key || !data_out || !len_out || !etag) return GV_OBJECT_ERROR;
    if (!os->ops.get_tagged) return GV_OBJECT_UNSUPPORTED;
    return os->ops.get_tagged(os->ops.ctx, key, data_out, len_out, etag);
}

/** @brief Shared body of the two conditional puts; @p if_match NULL means "if absent". */
static int store_put_if(GV_ObjectStore *os, const char *key, const void *data, size_t len,
                        const char *if_match, char *etag_out) {
    char scratch[GV_OBJECT_ETAG_MAX];
    if (!os || !key || !*key || (!data && len)) return GV_OBJECT_ERROR;
    if (!os->ops.put_if) return GV_OBJECT_UNSUPPORTED;
    return os->ops.put_if(os->ops.ctx, key, data, len, if_match, etag_out ? etag_out : scratch);
}

int object_store_put_if_absent(GV_ObjectStore *os, const char *key, const void *data, size_t len,
                               char etag_out[GV_OBJECT_ETAG_MAX]) {
    return store_put_if(os, key, data, len, NULL, etag_out);
}

int object_store_put_if_match(GV_ObjectStore *os, const char *key, const void *data, size_t len,
                              const char *etag, char etag_out[GV_OBJECT_ETAG_MAX]) {
    if (!etag) return GV_OBJECT_ERROR;
    return store_put_if(os, key, data, len, etag, etag_out);
}

int object_store_list(GV_ObjectStore *os, const char *prefix, GV_ObjectListFn fn, void *arg) {
    if (!os || !fn) return GV_OBJECT_ERROR;
    if (!os->ops.list) return GV_OBJECT_UNSUPPORTED;
    return os->ops.list(os->ops.ctx, prefix ? prefix : "", fn, arg);
}

#define FS_LOCK_NAME "%lock"

typedef struct { char *root; } FsCtx;

static char *fs_encode_key(const char *root, const char *key) {
    size_t rl = strlen(root), kl = strlen(key);
    char *path = (char *)gv_alloc(rl + 1 + kl * 3 + 1);
    if (!path) return NULL;
    size_t p = 0;
    memcpy(path, root, rl); p = rl;
    path[p++] = '/';
    static const char hex[] = "0123456789ABCDEF";
    int all_dots = kl > 0 && strspn(key, ".") == kl;
    for (size_t i = 0; i < kl; i++) {
        unsigned char c = (unsigned char)key[i];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || (c == '.' && !all_dots) || c == '_' || c == '-') {
            path[p++] = (char)c;
        } else {
            path[p++] = '%'; path[p++] = hex[c >> 4]; path[p++] = hex[c & 0xF];
        }
    }
    path[p] = '\0';
    return path;
}

/** @brief Take the store-wide write lock, across threads and processes; -1 on failure. */
static int fs_lock(const FsCtx *fs) {
    size_t n = strlen(fs->root) + 1 + sizeof(FS_LOCK_NAME);
    char *path = (char *)gv_alloc(n);
    if (!path) return -1;
    snprintf(path, n, "%s/%s", fs->root, FS_LOCK_NAME);
    int fd = gv_file_lock(path, 1);
    gv_free(path);
    return fd;
}

static int fs_put(void *ctx, const char *key, const void *data, size_t len) {
    FsCtx *fs = (FsCtx *)ctx;
    if (key[0] == '\0' || (len > 0 && data == NULL)) return -1;
    char *path = fs_encode_key(fs->root, key);
    if (!path) return -1;
    int rc = -1;
    int lock = fs_lock(fs);
    if (lock >= 0) {
        rc = gv_atomic_write_file(path, data, len);
        gv_file_unlock(lock);
    }
    gv_free(path);
    return rc;
}

static int fs_get(void *ctx, const char *key, void **data_out, size_t *len_out) {
    FsCtx *fs = (FsCtx *)ctx;
    char *path = fs_encode_key(fs->root, key);
    if (!path) return -1;
    int rc = -1;
    FILE *f = fopen(path, "rb");
#ifdef _WIN32
    for (int i = 0; !f && gv_win32_file_busy(errno, i); i++) f = fopen(path, "rb");
#endif
    if (f) {
        if (fseek(f, 0, SEEK_END) == 0) {
            long sz = ftell(f);
            if (sz >= 0 && fseek(f, 0, SEEK_SET) == 0) {
                void *buf = gv_alloc((size_t)sz ? (size_t)sz : 1);
                if (buf && ((size_t)sz == 0 || fread(buf, 1, (size_t)sz, f) == (size_t)sz)) {
                    *data_out = buf; *len_out = (size_t)sz; rc = 0;
                } else {
                    gv_free(buf);
                }
            }
        }
        fclose(f);
    }
    gv_free(path);
    return rc;
}

static int fs_del(void *ctx, const char *key) {
    FsCtx *fs = (FsCtx *)ctx;
    char *path = fs_encode_key(fs->root, key);
    if (!path) return -1;
    int rc = -1;
    int lock = fs_lock(fs);
    if (lock >= 0) {
        rc = remove(path) == 0 ? 0 : -1;
        gv_file_unlock(lock);
    }
    gv_free(path);
    return rc;
}

static int fs_exists(void *ctx, const char *key) {
    FsCtx *fs = (FsCtx *)ctx;
    char *path = fs_encode_key(fs->root, key);
    if (!path) return -1;
    struct stat st;
    int rc = (stat(path, &st) == 0) ? 1 : 0;
    gv_free(path);
    return rc;
}

/** @brief Tag of an object's contents: their SHA-256 in hex. */
static void fs_etag(const void *data, size_t len, char etag[GV_OBJECT_ETAG_MAX]) {
    unsigned char hash[32];
    auth_sha256(len ? data : "", len, hash);
    auth_to_hex(hash, sizeof(hash), etag);
}

static int fs_get_tagged(void *ctx, const char *key, void **data_out, size_t *len_out,
                         char etag[GV_OBJECT_ETAG_MAX]) {
    if (fs_get(ctx, key, data_out, len_out) != 0)
        return fs_exists(ctx, key) == 0 ? GV_OBJECT_NOT_FOUND : GV_OBJECT_ERROR;
    fs_etag(*data_out, *len_out, etag);
    return 0;
}

static int fs_put_if(void *ctx, const char *key, const void *data, size_t len, const char *if_match,
                     char etag_out[GV_OBJECT_ETAG_MAX]) {
    FsCtx *fs = (FsCtx *)ctx;
    char *path = fs_encode_key(fs->root, key);
    if (!path) return GV_OBJECT_ERROR;
    int rc = GV_OBJECT_ERROR;
    int lock = fs_lock(fs);
    if (lock >= 0) {
        if (!if_match) {
            rc = fs_exists(fs, key) == 0 ? 0 : GV_OBJECT_CONFLICT;
        } else {
            void *cur = NULL;
            size_t cur_len = 0;
            char tag[GV_OBJECT_ETAG_MAX];
            rc = fs_get_tagged(fs, key, &cur, &cur_len, tag);
            if (rc == 0) {
                gv_free(cur);
                if (strcmp(tag, if_match) != 0) rc = GV_OBJECT_CONFLICT;
            } else if (rc == GV_OBJECT_NOT_FOUND) {
                rc = GV_OBJECT_CONFLICT;
            }
        }
        if (rc == 0) rc = gv_atomic_write_file(path, data, len) == 0 ? 0 : GV_OBJECT_ERROR;
        gv_file_unlock(lock);
    }
    if (rc == 0) fs_etag(data, len, etag_out);
    gv_free(path);
    return rc;
}

/** @brief Open @p key for positional reads; the fd, or GV_OBJECT_*. */
static int fs_open_read(const FsCtx *fs, const char *key) {
    char *path = fs_encode_key(fs->root, key);
    if (!path) return GV_OBJECT_ERROR;
#ifdef _WIN32
    int fd = _open(path, _O_RDONLY | _O_BINARY);
    for (int i = 0; fd < 0 && gv_win32_file_busy(errno, i); i++) fd = _open(path, _O_RDONLY | _O_BINARY);
#else
    int fd = open(path, O_RDONLY | O_CLOEXEC);
#endif
    int err = errno;
    gv_free(path);
    if (fd >= 0) return fd;
    return err == ENOENT ? GV_OBJECT_NOT_FOUND : GV_OBJECT_ERROR;
}

static int fs_get_ranges(void *ctx, GV_ObjectRange *r, size_t n) {
    GV_IoRead *io = (GV_IoRead *)gv_calloc(n, sizeof(*io));
    size_t *owner = (size_t *)gv_alloc(n * sizeof(*owner));
    int rc = 0;
    if (!io || !owner) {
        gv_free(io);
        gv_free(owner);
        return GV_OBJECT_ERROR;
    }
    size_t base = 0;
    while (base < n) {
        size_t m = 0, files = 0;
        int last = -1;
        const char *last_key = NULL;
        while (base + m < n && files < 128) {
            GV_ObjectRange *q = &r[base + m];
            if (!last_key || strcmp(last_key, q->key) != 0) {
                last = fs_open_read((const FsCtx *)ctx, q->key);
                last_key = q->key;
                owner[base + m] = 1;
                files++;
            } else {
                owner[base + m] = 0;
            }
            io[base + m] = (GV_IoRead){.fd = last, .buf = q->buf, .len = last >= 0 ? q->len : 0, .off = q->off};
            m++;
        }
        size_t ok = 0;
        for (size_t i = base; i < base + m; i++) {
            if (io[i].fd >= 0) ok++;
        }
        if (ok == m) {
            (void)gv_io_read_batch(io + base, m);
        } else {
            for (size_t i = base; i < base + m; i++) {
                if (io[i].fd >= 0) (void)gv_io_read_batch(io + i, 1);
            }
        }
        for (size_t i = base; i < base + m; i++) {
            int fd = io[i].fd;
            r[i].status = fd < 0 ? fd : (io[i].res < 0 ? GV_OBJECT_ERROR : 0);
            r[i].got = r[i].status == 0 ? (size_t)io[i].res : 0;
            if (r[i].status != 0) rc = r[i].status;
        }
        for (size_t i = base; i < base + m; i++) {
            if (owner[i] && io[i].fd >= 0) close(io[i].fd);
        }
        base += m;
    }
    gv_free(io);
    gv_free(owner);
    return rc;
}

/** @brief Value of hex digit @p c, or -1. */
static int fs_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/** @brief Undo fs_encode_key on a bare file name, in place; -1 when it is not an encoded key. */
static int fs_decode_name(char *name) {
    char *w = name;
    for (const char *p = name; *p; p++) {
        if (*p != '%') {
            *w++ = *p;
            continue;
        }
        int hi = fs_hex(p[1]);
        int lo = hi < 0 ? -1 : fs_hex(p[2]);
        if (lo < 0) return -1;
        *w++ = (char)(hi << 4 | lo);
        p += 2;
    }
    *w = '\0';
    return 0;
}

/** @brief 1 when @p name is a gv_atomic_open temp file ("....<pid>.<seq>.tmp"). */
static int fs_is_temp(const char *name) {
    size_t n = strlen(name);
    if (n < 8 || strcmp(name + n - 4, ".tmp") != 0) return 0;
    const char *p = name + n - 4;
    for (int part = 0; part < 2; part++) {
        const char *end = p;
        while (p > name && p[-1] >= '0' && p[-1] <= '9') p--;
        if (p == end || p == name || p[-1] != '.') return 0;
        p--;
    }
    return 1;
}

static int fs_list(void *ctx, const char *prefix, GV_ObjectListFn fn, void *arg) {
    FsCtx *fs = (FsCtx *)ctx;
    size_t plen = strlen(prefix), rl = strlen(fs->root);
    DIR *d = opendir(fs->root);
    if (!d) return GV_OBJECT_ERROR;
    int rc = 0;
    struct dirent *e;
    while (rc == 0 && (e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0 || fs_is_temp(e->d_name)) continue;
        size_t n = rl + 1 + strlen(e->d_name) + 1;
        char *path = (char *)gv_alloc(n);
        if (!path) {
            rc = GV_OBJECT_ERROR;
            break;
        }
        snprintf(path, n, "%s/%s", fs->root, e->d_name);
        struct stat st;
        char *name = path + rl + 1;
        int usable = stat(path, &st) == 0 && S_ISREG(st.st_mode) && fs_decode_name(name) == 0;
        int stop = usable && strncmp(name, prefix, plen) == 0 &&
                   fn(arg, name, (uint64_t)st.st_size, (int64_t)st.st_mtime) != 0;
        gv_free(path);
        if (stop) break;
    }
    closedir(d);
    return rc;
}

static void fs_destroy(void *ctx) {
    FsCtx *fs = (FsCtx *)ctx;
    if (!fs) return;
    gv_free(fs->root);
    gv_free(fs);
}

GV_ObjectStore *object_store_open_fs(const char *root_dir) {
    if (!root_dir) return NULL;
    gv_mkdir(root_dir);
    struct stat st;
    if (stat(root_dir, &st) != 0) return NULL;
    FsCtx *fs = (FsCtx *)gv_calloc(1, sizeof(*fs));
    if (!fs) return NULL;
    fs->root = gv_dup_cstr(root_dir);
    if (!fs->root) { gv_free(fs); return NULL; }
    GV_ObjectStoreOps ops = {
        .put = fs_put, .get = fs_get, .del = fs_del,
        .exists = fs_exists, .destroy = fs_destroy, .ctx = fs,
        .get_ranges = fs_get_ranges, .get_tagged = fs_get_tagged,
        .put_if = fs_put_if, .list = fs_list,
    };
    GV_ObjectStore *os = object_store_wrap(&ops);
    if (!os) { fs_destroy(fs); return NULL; }
    return os;
}
