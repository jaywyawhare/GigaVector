#ifndef GV_TEST_FAKE_S3_H
#define GV_TEST_FAKE_S3_H

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "core/net_io.h"
#include "security/auth.h"
#include "storage/sigv4.h"

#define FAKE_S3_AK "AKIDTEST"
#define FAKE_S3_SK "fake/secret+key"
#define FAKE_S3_REGION "eu-test-1"
#define FAKE_S3_BUCKET "bkt"
#define FAKE_S3_MAX_CONNS 256

typedef struct FakeObj {
    char *key;
    char *data;
    size_t len;
    char etag[70];
    struct FakeObj *next;
} FakeObj;

typedef struct {
    int listen_fd;
    uint16_t port;
    pthread_t acceptor;
    pthread_t workers[FAKE_S3_MAX_CONNS];
    size_t num_workers;
    pthread_mutex_t mu;
    FakeObj *objects;
    const char *require_token;
    size_t page_size;
    atomic_int stop;
    atomic_int connections;
    atomic_int requests;
    atomic_int bad_signature;
    atomic_int inflight;
    atomic_int max_inflight;
    atomic_int fail_next;
    atomic_int fail_status;
    atomic_int fail_after_apply;
    atomic_int truncate_next;
    atomic_int shift_next;
    atomic_int delay_ms;
} FakeS3;

typedef struct {
    FakeS3 *s;
    int fd;
} FakeConn;

typedef struct {
    char method[8];
    char path[2048];
    char query[4096];
    char *headers;
    char *body;
    size_t body_len;
} FakeReq;

static int fake_header(const FakeReq *r, const char *name, char *out, size_t cap) {
    size_t nl = strlen(name);
    for (const char *p = r->headers; p && *p;) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) > nl && strncasecmp(p, name, nl) == 0 && p[nl] == ':') {
            const char *v = p + nl + 1;
            while (*v == ' ') v++;
            size_t n = (size_t)(eol - v);
            if (n >= cap) n = cap - 1;
            memcpy(out, v, n);
            out[n] = '\0';
            return 1;
        }
        p = eol + 2;
    }
    return 0;
}

static int fake_cmp_str(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int fake_signature_ok(FakeS3 *s, const FakeReq *r) {
    char auth[2048], date[64], sha[80], cred[256], names[512], want[65], canon[4096] = "";
    if (!fake_header(r, "authorization", auth, sizeof(auth)) || !fake_header(r, "x-amz-date", date, sizeof(date)) ||
        !fake_header(r, "x-amz-content-sha256", sha, sizeof(sha)))
        return 0;
    if (sscanf(auth, "AWS4-HMAC-SHA256 Credential=%255[^,],SignedHeaders=%511[^,],Signature=%64s", cred, names, want) != 3)
        return 0;
    char scope[256];
    snprintf(scope, sizeof(scope), "%s/%.8s/%s/s3/aws4_request", FAKE_S3_AK, date, FAKE_S3_REGION);
    if (strcmp(cred, scope) != 0) return 0;
    unsigned char h[32];
    char hex[65];
    auth_sha256(r->body_len ? r->body : "", r->body_len, h);
    auth_to_hex(h, 32, hex);
    if (strcmp(hex, sha) != 0) return 0;
    char token[256];
    if (s->require_token && (!fake_header(r, "x-amz-security-token", token, sizeof(token)) ||
                             strcmp(token, s->require_token) != 0 || !strstr(names, "x-amz-security-token")))
        return 0;

    static const char *const must[] = {"range", "if-match", "if-none-match"};
    for (size_t i = 0; i < 3; i++) {
        char v[256];
        if (fake_header(r, must[i], v, sizeof(v)) && !strstr(names, must[i])) return 0;
    }
    if (!strstr(names, "host")) return 0;

    char q[4096];
    snprintf(q, sizeof(q), "%s", r->query);
    char *params[32];
    size_t np = 0;
    for (char *p = q; *p && np < 32;) {
        params[np++] = p;
        char *amp = strchr(p, '&');
        if (!amp) break;
        *amp = '\0';
        p = amp + 1;
    }
    qsort(params, np, sizeof(params[0]), fake_cmp_str);
    for (size_t i = 0; i < np; i++) {
        if (i) strcat(canon, "&");
        strcat(canon, params[i]);
    }

    GV_SigV4Header hd[16];
    char vals[16][1024];
    size_t nh = 0;
    char *save = names;
    while (save && *save && nh < 16) {
        char *next = strchr(save, ';');
        if (next) *next++ = '\0';
        if (!fake_header(r, save, vals[nh], sizeof(vals[nh]))) return 0;
        hd[nh] = (GV_SigV4Header){save, vals[nh]};
        nh++;
        save = next;
    }
    GV_SigV4Request sig = {.access_key_id = FAKE_S3_AK, .secret_access_key = FAKE_S3_SK, .region = FAKE_S3_REGION,
                           .service = "s3", .amz_date = date, .method = r->method, .path = r->path, .query = canon,
                           .headers = hd, .num_headers = nh, .payload_sha256 = sha};
    char got[65];
    return gv_sigv4_signature(&sig, got) == 0 && strcmp(got, want) == 0;
}

static void fake_decode(char *s) {
    char *w = s;
    for (char *p = s; *p; p++) {
        unsigned v;
        if (*p == '%' && sscanf(p + 1, "%2x", &v) == 1) {
            *w++ = (char)v;
            p += 2;
        } else {
            *w++ = *p;
        }
    }
    *w = '\0';
}

static FakeObj *fake_find(FakeS3 *s, const char *key) {
    for (FakeObj *o = s->objects; o; o = o->next)
        if (strcmp(o->key, key) == 0) return o;
    return NULL;
}

static int fake_reply(int fd, const FakeReq *r, int status, const char *extra, const char *body, size_t len) {
    char head[1024];
    int n = snprintf(head, sizeof(head), "HTTP/1.1 %d X\r\nContent-Length: %zu\r\n%s\r\n", status, len, extra);
    if (gv_net_write_all(fd, head, (size_t)n) != 0) return -1;
    return strcmp(r->method, "HEAD") != 0 && len ? gv_net_write_all(fd, body, len) : 0;
}

static int fake_error(int fd, const FakeReq *r, int status, const char *code) {
    char body[256];
    int n = snprintf(body, sizeof(body), "<Error><Code>%s</Code></Error>", code);
    return fake_reply(fd, r, status, "", body, (size_t)n);
}

static int fake_put(FakeS3 *s, int fd, const FakeReq *r, const char *key) {
    char im[128], extra[128];
    pthread_mutex_lock(&s->mu);
    FakeObj *o = fake_find(s, key);
    int conflict = 0;
    if (fake_header(r, "if-none-match", im, sizeof(im)) && o) conflict = 412;
    if (fake_header(r, "if-match", im, sizeof(im))) conflict = !o ? 404 : (strcmp(im, o->etag) != 0 ? 412 : 0);
    if (!conflict) {
        if (!o) {
            o = (FakeObj *)calloc(1, sizeof(*o));
            o->key = strdup(key);
            o->next = s->objects;
            s->objects = o;
        }
        free(o->data);
        o->data = (char *)malloc(r->body_len + 1);
        memcpy(o->data, r->body, r->body_len);
        o->len = r->body_len;
        unsigned char h[32];
        auth_sha256(r->body_len ? r->body : "", r->body_len, h);
        o->etag[0] = '"';
        auth_to_hex(h, 32, o->etag + 1);
        strcat(o->etag, "\"");
        snprintf(extra, sizeof(extra), "ETag: %s\r\n", o->etag);
    }
    pthread_mutex_unlock(&s->mu);
    if (conflict) return fake_error(fd, r, conflict, conflict == 404 ? "NoSuchKey" : "PreconditionFailed");
    if (atomic_load(&s->fail_after_apply) > 0) {
        atomic_fetch_sub(&s->fail_after_apply, 1);
        return fake_error(fd, r, 500, "InternalError");
    }
    return fake_reply(fd, r, 200, extra, "", 0);
}

static int fake_get(FakeS3 *s, int fd, const FakeReq *r, const char *key) {
    char range[128], extra[256];
    pthread_mutex_lock(&s->mu);
    FakeObj *o = fake_find(s, key);
    size_t len = o ? o->len : 0;
    char *copy = NULL;
    char etag[70] = "";
    if (o) {
        copy = (char *)malloc(len + 1);
        memcpy(copy, o->data, len);
        strcpy(etag, o->etag);
    }
    pthread_mutex_unlock(&s->mu);
    if (!copy) return fake_error(fd, r, 404, "NoSuchKey");
    int status = 200, rc;
    size_t a = 0, b = len ? len - 1 : 0, n = len;
    int en = snprintf(extra, sizeof(extra), "ETag: %s\r\n", etag);
    if (fake_header(r, "range", range, sizeof(range))) {
        sscanf(range, "bytes=%zu-%zu", &a, &b);
        if (a >= len) {
            free(copy);
            return fake_error(fd, r, 416, "InvalidRange");
        }
        if (b >= len) b = len - 1;
        n = b - a + 1;
        status = 206;
        if (atomic_load(&s->shift_next) > 0 && a > 0) {
            atomic_fetch_sub(&s->shift_next, 1);
            a--;
            b--;
        }
        snprintf(extra + en, sizeof(extra) - (size_t)en, "Content-Range: bytes %zu-%zu/%zu\r\n", a, b, len);
    }
    if (atomic_load(&s->truncate_next) > 0 && n > 1) {
        atomic_fetch_sub(&s->truncate_next, 1);
        char head[512];
        int hn = snprintf(head, sizeof(head), "HTTP/1.1 %d X\r\nContent-Length: %zu\r\n%s\r\n", status, n, extra);
        gv_net_write_all(fd, head, (size_t)hn);
        gv_net_write_all(fd, copy + a, n / 2);
        rc = -1;
    } else {
        rc = fake_reply(fd, r, status, extra, copy + a, n);
    }
    free(copy);
    return rc;
}

static int fake_list(FakeS3 *s, int fd, const FakeReq *r) {
    char q[sizeof(r->query) + 1], prefix[1024] = "", after[1024] = "";
    snprintf(q, sizeof(q), "&%s", r->query);
    char *p = strstr(q, "&prefix=");
    if (p) sscanf(p + 8, "%1023[^&]", prefix);
    p = strstr(q, "&continuation-token=");
    if (p) sscanf(p + 20, "%1023[^&]", after);
    fake_decode(prefix);
    fake_decode(after);
    char *xml = (char *)malloc(1 << 20);
    size_t n = (size_t)sprintf(xml, "<ListBucketResult><EncodingType>url</EncodingType>");
    char last[1024];
    snprintf(last, sizeof(last), "%s", after[0] ? after + 1 : "");
    int more = 0;
    pthread_mutex_lock(&s->mu);
    for (size_t i = 0;; i++) {
        FakeObj *best = NULL;
        for (FakeObj *o = s->objects; o; o = o->next) {
            if (strncmp(o->key, prefix, strlen(prefix)) != 0 || strcmp(o->key, last) <= 0) continue;
            if (!best || strcmp(o->key, best->key) < 0) best = o;
        }
        if (!best) break;
        if (i == s->page_size) {
            more = 1;
            break;
        }
        char *enc = gv_sigv4_uri_encode(best->key, 1);
        n += (size_t)sprintf(xml + n, "<Contents><Key>%s</Key><LastModified>2024-01-02T03:04:05.000Z</LastModified>"
                                      "<Size>%zu</Size></Contents>", enc, best->len);
        gv_free(enc);
        snprintf(last, sizeof(last), "%s", best->key);
    }
    pthread_mutex_unlock(&s->mu);
    n += (size_t)sprintf(xml + n, "<IsTruncated>%s</IsTruncated>", more ? "true" : "false");
    if (more) n += (size_t)sprintf(xml + n, "<NextContinuationToken>&amp;%s</NextContinuationToken>", last);
    n += (size_t)sprintf(xml + n, "</ListBucketResult>");
    int rc = fake_reply(fd, r, 200, "", xml, n);
    free(xml);
    return rc;
}

static int fake_dispatch(FakeS3 *s, int fd, FakeReq *r) {
    atomic_fetch_add(&s->requests, 1);
    if (!fake_signature_ok(s, r)) {
        atomic_fetch_add(&s->bad_signature, 1);
        return fake_error(fd, r, 403, "SignatureDoesNotMatch");
    }
    if (atomic_load(&s->fail_next) > 0) {
        atomic_fetch_sub(&s->fail_next, 1);
        return fake_error(fd, r, atomic_load(&s->fail_status), "SlowDown");
    }
    const char *root = "/" FAKE_S3_BUCKET "/";
    if (strncmp(r->path, root, strlen(root)) != 0) return fake_error(fd, r, 404, "NoSuchBucket");
    char key[2048];
    snprintf(key, sizeof(key), "%s", r->path + strlen(root));
    fake_decode(key);
    if (strcmp(r->method, "PUT") == 0) return fake_put(s, fd, r, key);
    if (strcmp(r->method, "DELETE") == 0) {
        pthread_mutex_lock(&s->mu);
        for (FakeObj **pp = &s->objects; *pp; pp = &(*pp)->next) {
            if (strcmp((*pp)->key, key) != 0) continue;
            FakeObj *o = *pp;
            *pp = o->next;
            free(o->key);
            free(o->data);
            free(o);
            break;
        }
        pthread_mutex_unlock(&s->mu);
        return fake_reply(fd, r, 204, "", "", 0);
    }
    return key[0] ? fake_get(s, fd, r, key) : fake_list(s, fd, r);
}

static void *fake_conn_main(void *arg) {
    FakeConn c = *(FakeConn *)arg;
    free(arg);
    size_t cap = 1 << 16, have = 0;
    char *buf = (char *)malloc(cap + 1);
    int open = 1;
    gv_net_set_io_timeout(c.fd, 200);
    while (open && !atomic_load(&c.s->stop)) {
        char *end = NULL;
        size_t need = 0;
        for (;;) {
            buf[have] = '\0';
            end = strstr(buf, "\r\n\r\n");
            if (end) {
                char *cl = strcasestr(buf, "\r\ncontent-length:");
                need = (size_t)(end - buf) + 4 + (cl && cl < end ? strtoul(cl + 17, NULL, 10) : 0);
                if (have >= need) break;
                if (need > cap) {
                    cap = need;
                    buf = (char *)realloc(buf, cap + 1);
                }
            }
            ssize_t n = recv(c.fd, buf + have, cap - have, 0);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) && !atomic_load(&c.s->stop)) continue;
            if (n <= 0) {
                open = 0;
                break;
            }
            have += (size_t)n;
        }
        if (!open) break;
        FakeReq r;
        memset(&r, 0, sizeof(r));
        char target[6144];
        sscanf(buf, "%7s %6143s", r.method, target);
        char *qm = strchr(target, '?');
        if (qm) {
            *qm = '\0';
            snprintf(r.query, sizeof(r.query), "%s", qm + 1);
        }
        snprintf(r.path, sizeof(r.path), "%.2047s", target);
        char *eol = strstr(buf, "\r\n");
        size_t hl = (size_t)(end + 2 - (eol + 2));
        r.headers = (char *)malloc(hl + 1);
        memcpy(r.headers, eol + 2, hl);
        r.headers[hl] = '\0';
        r.body = end + 4;
        r.body_len = need - (size_t)(r.body - buf);
        int now = atomic_fetch_add(&c.s->inflight, 1) + 1;
        int max = atomic_load(&c.s->max_inflight);
        while (now > max && !atomic_compare_exchange_weak(&c.s->max_inflight, &max, now)) {}
        int ms = atomic_load(&c.s->delay_ms);
        if (ms) usleep((useconds_t)ms * 1000);
        open = fake_dispatch(c.s, c.fd, &r) == 0;
        atomic_fetch_sub(&c.s->inflight, 1);
        free(r.headers);
        memmove(buf, buf + need, have - need);
        have -= need;
    }
    free(buf);
    close(c.fd);
    return NULL;
}

static void *fake_accept_main(void *arg) {
    FakeS3 *s = (FakeS3 *)arg;
    while (!atomic_load(&s->stop)) {
        int fd = gv_net_accept_wait(s->listen_fd, 50, NULL, NULL);
        if (fd < 0) continue;
        if (s->num_workers == FAKE_S3_MAX_CONNS) {
            close(fd);
            continue;
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        FakeConn *c = (FakeConn *)malloc(sizeof(*c));
        c->s = s;
        c->fd = fd;
        atomic_fetch_add(&s->connections, 1);
        if (pthread_create(&s->workers[s->num_workers], NULL, fake_conn_main, c) == 0) s->num_workers++;
    }
    return NULL;
}

static int fake_s3_start(FakeS3 *s) {
    memset(s, 0, sizeof(*s));
    s->page_size = 1000;
    atomic_store(&s->fail_status, 503);
    pthread_mutex_init(&s->mu, NULL);
    s->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t al = sizeof(a);
    if (bind(s->listen_fd, (struct sockaddr *)&a, sizeof(a)) != 0 || listen(s->listen_fd, 256) != 0 ||
        getsockname(s->listen_fd, (struct sockaddr *)&a, &al) != 0)
        return -1;
    s->port = ntohs(a.sin_port);
    return pthread_create(&s->acceptor, NULL, fake_accept_main, s);
}

static void fake_s3_stop(FakeS3 *s) {
    atomic_store(&s->stop, 1);
    pthread_join(s->acceptor, NULL);
    for (size_t i = 0; i < s->num_workers; i++) pthread_join(s->workers[i], NULL);
    close(s->listen_fd);
    while (s->objects) {
        FakeObj *o = s->objects;
        s->objects = o->next;
        free(o->key);
        free(o->data);
        free(o);
    }
    pthread_mutex_destroy(&s->mu);
}

#endif
