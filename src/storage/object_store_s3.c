/**
 * @file object_store_s3.c
 * @brief S3-compatible object store backend over the shared HTTP client.
 */

#include "storage/object_store.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/datetime.h"
#include "core/http_client.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "security/auth.h"
#include "storage/sigv4.h"

#define S3_DEFAULT_TIMEOUT_MS 10000
#define S3_DEFAULT_CONNECTIONS 128
#define S3_MAX_HEADERS 8
#define S3_ERROR_BODY_MAX ((size_t)64 * 1024)
#define S3_LIST_BODY_MAX ((size_t)16 * 1024 * 1024)
#define S3_EMPTY_SHA256 "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

typedef struct {
    char *base;
    char *host;
    char *root_path;
    char *prefix;
    char *region;
    char *access_key;
    char *secret_key;
    char *token;
    int verify_tls;
    long timeout_ms;
    size_t max_connections;
    GV_HttpRetryPolicy retry;
    GV_HttpSession *http;
} S3Ctx;

/** One logical request; retried until it completes or attempts run out. */
typedef struct {
    GV_HttpMethod method;
    const char *key;
    const char *query;
    const char *if_match;
    int if_absent;
    int ranged;
    uint64_t off;
    size_t len;
    const void *body;
    size_t body_len;
    size_t max_response;
    char body_sha[65];
    int ambiguous;
    GV_HttpResult rc;
    GV_HttpResponse resp;
} S3Call;

/** Strings one attempt's GV_HttpRequest points into. */
typedef struct {
    char *url;
    char *lines[S3_MAX_HEADERS + 3];
    size_t num_lines;
} S3Wire;

static const char *s3_method_name(GV_HttpMethod m) {
    switch (m) {
        case GV_HTTP_PUT: return "PUT";
        case GV_HTTP_DELETE: return "DELETE";
        case GV_HTTP_HEAD: return "HEAD";
        case GV_HTTP_POST: return "POST";
        default: return "GET";
    }
}

/** @brief gv_alloc'd concatenation of up to four strings; NULL arguments count as "". */
static char *s3_join(const char *a, const char *b, const char *c, const char *d) {
    const char *part[4] = {a, b, c, d};
    size_t len[4], n = 1;
    for (int i = 0; i < 4; i++) {
        len[i] = part[i] ? strlen(part[i]) : 0;
        n += len[i];
    }
    char *out = (char *)gv_alloc(n);
    if (!out) return NULL;
    char *w = out;
    for (int i = 0; i < 4; i++) {
        if (len[i]) memcpy(w, part[i], len[i]);
        w += len[i];
    }
    *w = '\0';
    return out;
}

/** @brief Wipe and free a credential string. */
static void s3_free_secret(char *s) {
    if (!s) return;
    gv_secure_zero(s, strlen(s));
    gv_free(s);
}

static void s3_wire_free(S3Wire *w) {
    gv_free(w->url);
    for (size_t i = 0; i < w->num_lines; i++) s3_free_secret(w->lines[i]);
    memset(w, 0, sizeof(*w));
}

/** @brief Sign @p call for time @p now and describe it in @p req, whose strings live in @p w; 0 or -1. */
static int s3_build(const S3Ctx *s3, const S3Call *call, time_t now, S3Wire *w, GV_HttpRequest *req) {
    memset(w, 0, sizeof(*w));
    struct tm tm;
    char date[32], range[64];
    if (gv_gmtime_utc(&now, &tm) != 0 || strftime(date, sizeof(date), "%Y%m%dT%H%M%SZ", &tm) == 0) return -1;

    char *full = s3_join(s3->prefix, call->key, NULL, NULL);
    char *enc = gv_sigv4_uri_encode(full, 1);
    char *path = enc ? s3_join(s3->root_path, "/", call->key ? enc : "", NULL) : NULL;
    gv_free(full);
    gv_free(enc);
    if (!path) return -1;

    GV_SigV4Header h[S3_MAX_HEADERS];
    size_t n = 0;
    h[n++] = (GV_SigV4Header){"host", s3->host};
    if (call->if_match) h[n++] = (GV_SigV4Header){"if-match", call->if_match};
    if (call->if_absent) h[n++] = (GV_SigV4Header){"if-none-match", "*"};
    if (call->ranged) {
        snprintf(range, sizeof(range), "bytes=%" PRIu64 "-%" PRIu64, call->off, call->off + call->len - 1);
        h[n++] = (GV_SigV4Header){"range", range};
    }
    h[n++] = (GV_SigV4Header){"x-amz-content-sha256", call->body_sha};
    h[n++] = (GV_SigV4Header){"x-amz-date", date};
    if (s3->token) h[n++] = (GV_SigV4Header){"x-amz-security-token", s3->token};

    GV_SigV4Request sig = {
        .access_key_id = s3->access_key, .secret_access_key = s3->secret_key, .region = s3->region,
        .service = "s3", .amz_date = date, .method = s3_method_name(call->method), .path = path,
        .query = call->query ? call->query : "", .headers = h, .num_headers = n, .payload_sha256 = call->body_sha,
    };
    char *auth = gv_sigv4_authorization(&sig);
    int ok = auth != NULL;
    for (size_t i = 0; i < n && ok; i++) {
        char *line = s3_join(h[i].name, ": ", h[i].value, NULL);
        ok = line != NULL;
        if (ok) w->lines[w->num_lines++] = line;
    }
    if (ok) {
        char *line = s3_join("Authorization: ", auth, NULL, NULL);
        ok = line != NULL;
        if (ok) w->lines[w->num_lines++] = line;
    }
    if (ok && call->method == GV_HTTP_PUT) {
        static const char *const extra[] = {"Content-Type: application/octet-stream", "Expect:"};
        for (size_t i = 0; i < 2 && ok; i++) {
            char *line = gv_dup_cstr(extra[i]);
            ok = line != NULL;
            if (ok) w->lines[w->num_lines++] = line;
        }
    }
    if (ok) {
        w->url = s3_join(s3->base, path, call->query && *call->query ? "?" : "", call->query);
        ok = w->url != NULL;
    }
    gv_free(auth);
    gv_free(path);
    if (!ok) {
        s3_wire_free(w);
        return -1;
    }
    *req = (GV_HttpRequest){
        .method = call->method, .url = w->url, .headers = (const char *const *)w->lines, .num_headers = w->num_lines,
        .body = (const char *)call->body, .body_len = call->body_len,
        .stall_ms = s3->timeout_ms, .verify_tls = s3->verify_tls,
        .max_response_bytes = call->max_response,
    };
    return 0;
}

/** @brief Read the decimal at @p p that @p end must follow into @p out; the text after @p end, or NULL. */
static const char *s3_number(const char *p, char end, uint64_t *out) {
    char *stop;
    errno = 0;
    *out = strtoull(p, &stop, 10);
    return errno == 0 && *p >= '0' && *p <= '9' && *stop == end ? stop + (end != '\0') : NULL;
}

/** @brief 1 when a ranged response does not carry the bytes asked for. */
static int s3_range_bad(const S3Call *c) {
    if (!c->ranged || c->rc != GV_HTTP_OK) return 0;
    if (c->resp.status == 200) return c->off != 0 || c->resp.body_len > c->len;
    if (c->resp.status != 206) return 0;
    uint64_t first = 0, last = 0, total = 0;
    const char *p = c->resp.content_range;
    if (strncmp(p, "bytes ", 6) != 0 || !(p = s3_number(p + 6, '-', &first)) || !(p = s3_number(p, '/', &last)) ||
        !s3_number(p, '\0', &total))
        return 1;
    if (first != c->off || last < first || last - first + 1 != c->resp.body_len || c->resp.body_len > c->len) return 1;
    return c->resp.body_len < c->len && last + 1 != total;
}

/** @brief Run @p n calls concurrently, retrying failed ones with backoff. Bodies are freed by s3_calls_free. */
static int s3_run(S3Ctx *s3, S3Call *calls, size_t n) {
    for (size_t i = 0; i < n; i++) {
        S3Call *c = &calls[i];
        memcpy(c->body_sha, S3_EMPTY_SHA256, sizeof(c->body_sha));
        if (c->body_len) {
            unsigned char hash[32];
            auth_sha256(c->body, c->body_len, hash);
            auth_to_hex(hash, sizeof(hash), c->body_sha);
        }
        if (c->max_response < S3_ERROR_BODY_MAX) c->max_response = S3_ERROR_BODY_MAX;
        c->rc = GV_HTTP_ERR_NETWORK;
    }
    GV_HttpRequest *req = (GV_HttpRequest *)gv_calloc(n, sizeof(*req));
    GV_HttpResponse *resp = (GV_HttpResponse *)gv_calloc(n, sizeof(*resp));
    GV_HttpResult *res = (GV_HttpResult *)gv_calloc(n, sizeof(*res));
    S3Wire *wire = (S3Wire *)gv_calloc(n, sizeof(*wire));
    size_t *todo = (size_t *)gv_alloc(n * sizeof(*todo));
    int rc = -1;
    if (!req || !resp || !res || !wire || !todo) goto out;
    for (size_t i = 0; i < n; i++) todo[i] = i;
    uint64_t rng = (uint64_t)time(NULL) ^ (uint64_t)(uintptr_t)calls ^ ((uint64_t)clock() << 20);
    size_t left = n;
    for (int attempt = 0; left > 0; attempt++) {
        time_t now = time(NULL);
        size_t built = 0;
        while (built < left && s3_build(s3, &calls[todo[built]], now, &wire[built], &req[built]) == 0) built++;
        if (built == left) (void)gv_http_session_perform(s3->http, req, resp, res, left);
        for (size_t j = 0; j < built; j++) s3_wire_free(&wire[j]);
        if (built != left) goto out;

        size_t again = 0;
        long wait = 0;
        for (size_t j = 0; j < left; j++) {
            S3Call *c = &calls[todo[j]];
            gv_free(c->resp.body);
            c->rc = res[j];
            c->resp = resp[j];
            int bad = s3_range_bad(c);
            if (bad) c->rc = GV_HTTP_ERR_NETWORK;
            if (!gv_http_should_retry(c->rc, &c->resp) || attempt + 1 >= s3->retry.max_attempts) continue;
            c->ambiguous = 1;
            long d = gv_http_backoff_delay_ms(&s3->retry, attempt, c->resp.retry_after_ms, &rng);
            if (d > wait) wait = d;
            todo[again++] = todo[j];
        }
        left = again;
        if (left) gv_http_sleep_ms(wait);
    }
    rc = 0;
out:
    gv_free(req);
    gv_free(resp);
    gv_free(res);
    gv_free(wire);
    gv_free(todo);
    return rc;
}

static void s3_calls_free(S3Call *calls, size_t n) {
    for (size_t i = 0; i < n; i++) {
        gv_free(calls[i].resp.body);
        calls[i].resp.body = NULL;
    }
}

/** @brief Copy the text of the first <@p tag> in [@p p, @p end) with XML entities decoded; gv_alloc'd, or NULL. */
static char *s3_xml_text(const char *p, const char *end, const char *tag) {
    char open[40], close[40];
    snprintf(open, sizeof(open), "<%s>", tag);
    snprintf(close, sizeof(close), "</%s>", tag);
    const char *a = strstr(p, open);
    if (!a || a >= end) return NULL;
    a += strlen(open);
    const char *b = strstr(a, close);
    if (!b || b > end) return NULL;
    char *out = (char *)gv_alloc((size_t)(b - a) + 1);
    if (!out) return NULL;
    static const struct { const char *name; char c; } ents[] = {
        {"&amp;", '&'}, {"&lt;", '<'}, {"&gt;", '>'}, {"&quot;", '"'}, {"&apos;", '\''}};
    char *w = out;
    while (a < b) {
        size_t step = 1;
        char c = *a;
        for (size_t i = 0; c == '&' && i < sizeof(ents) / sizeof(ents[0]); i++) {
            size_t el = strlen(ents[i].name);
            if ((size_t)(b - a) >= el && memcmp(a, ents[i].name, el) == 0) {
                *w = ents[i].c;
                step = el;
                break;
            }
        }
        if (step == 1) *w = c;
        w++;
        a += step;
    }
    *w = '\0';
    return out;
}

/** @brief Decode %XX and '+' of a url-encoded listing key in place. */
static void s3_url_decode(char *s) {
    char *w = s;
    for (const char *p = s; *p; p++) {
        char hex[3] = {0, 0, 0};
        if (*p == '%' && p[1] && p[2]) {
            hex[0] = p[1];
            hex[1] = p[2];
            char *stop = NULL;
            long v = strtol(hex, &stop, 16);
            if (stop == hex + 2) {
                *w++ = (char)v;
                p += 2;
                continue;
            }
        }
        *w++ = *p == '+' ? ' ' : *p;
    }
    *w = '\0';
}

/** @brief Translate a finished call into 0 or GV_OBJECT_*, logging unexpected failures without URL or headers. */
static int s3_outcome(const S3Call *c) {
    if (c->rc == GV_HTTP_OK) {
        long st = c->resp.status;
        if (st >= 200 && st < 300) return 0;
        int conditional = c->if_match || c->if_absent;
        if (conditional && (st == 412 || st == 409 || st == 404))
            return c->ambiguous ? GV_OBJECT_ERROR : GV_OBJECT_CONFLICT;
        if (st == 404) return GV_OBJECT_NOT_FOUND;
        char *code = c->resp.body ? s3_xml_text(c->resp.body, c->resp.body + c->resp.body_len, "Code") : NULL;
        GV_LOG_WARN("s3: %s failed with status %ld (%.64s)", s3_method_name(c->method), st, code ? code : "no code");
        gv_free(code);
    } else {
        GV_LOG_WARN("s3: %s failed, transport error %d", s3_method_name(c->method), (int)c->rc);
    }
    return GV_OBJECT_ERROR;
}

static int s3_get_ranges(void *ctx, GV_ObjectRange *r, size_t n) {
    S3Call *calls = (S3Call *)gv_calloc(n, sizeof(*calls));
    size_t *map = (size_t *)gv_alloc(n * sizeof(*map));
    int rc = 0;
    if (!calls || !map) {
        gv_free(calls);
        gv_free(map);
        return GV_OBJECT_ERROR;
    }
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (r[i].len == 0) {
            r[i].status = 0;
            continue;
        }
        calls[m] = (S3Call){.method = GV_HTTP_GET, .key = r[i].key, .ranged = 1, .off = r[i].off, .len = r[i].len,
                            .max_response = r[i].len};
        map[m++] = i;
    }
    int ran = m ? s3_run((S3Ctx *)ctx, calls, m) : 0;
    for (size_t j = 0; j < m; j++) {
        GV_ObjectRange *q = &r[map[j]];
        if (ran == 0 && calls[j].rc == GV_HTTP_OK && calls[j].resp.status == 416) {
            q->status = 0;
            continue;
        }
        q->status = ran == 0 ? s3_outcome(&calls[j]) : GV_OBJECT_ERROR;
        if (q->status == 0) {
            q->got = calls[j].resp.body_len;
            memcpy(q->buf, calls[j].resp.body, q->got);
        } else {
            rc = q->status;
        }
    }
    s3_calls_free(calls, m);
    gv_free(calls);
    gv_free(map);
    return rc;
}

/** @brief Run one call; 0 or GV_OBJECT_*. The response stays in @p c for the caller to free. */
static int s3_one(S3Ctx *s3, S3Call *c) {
    return s3_run(s3, c, 1) == 0 ? s3_outcome(c) : GV_OBJECT_ERROR;
}

static int s3_get_tagged(void *ctx, const char *key, void **data_out, size_t *len_out,
                         char etag[GV_OBJECT_ETAG_MAX]) {
    S3Call c = {.method = GV_HTTP_GET, .key = key, .max_response = SIZE_MAX / 4};
    int rc = s3_one((S3Ctx *)ctx, &c);
    if (rc == 0 && c.resp.status != 200) rc = GV_OBJECT_ERROR;
    if (rc == 0) {
        *data_out = c.resp.body;
        *len_out = c.resp.body_len;
        snprintf(etag, GV_OBJECT_ETAG_MAX, "%s", c.resp.etag);
        c.resp.body = NULL;
    }
    s3_calls_free(&c, 1);
    return rc;
}

static int s3_get(void *ctx, const char *key, void **data_out, size_t *len_out) {
    char etag[GV_OBJECT_ETAG_MAX];
    return s3_get_tagged(ctx, key, data_out, len_out, etag);
}

/** @brief PUT @p data, optionally conditional; copies the new tag to @p etag_out when given. */
static int s3_put_call(S3Ctx *s3, const char *key, const void *data, size_t len, const char *if_match,
                       int if_absent, char *etag_out) {
    if (!*key || (len && !data)) return GV_OBJECT_ERROR;
    S3Call c = {.method = GV_HTTP_PUT, .key = key, .body = data, .body_len = len, .if_match = if_match,
                .if_absent = if_absent};
    int rc = s3_one(s3, &c);
    if (rc == 0 && etag_out) snprintf(etag_out, GV_OBJECT_ETAG_MAX, "%s", c.resp.etag);
    s3_calls_free(&c, 1);
    return rc;
}

static int s3_put(void *ctx, const char *key, const void *data, size_t len) {
    return s3_put_call((S3Ctx *)ctx, key, data, len, NULL, 0, NULL);
}

static int s3_put_if(void *ctx, const char *key, const void *data, size_t len, const char *if_match,
                     char etag_out[GV_OBJECT_ETAG_MAX]) {
    return s3_put_call((S3Ctx *)ctx, key, data, len, if_match, if_match == NULL, etag_out);
}

static int s3_del(void *ctx, const char *key) {
    if (!*key) return GV_OBJECT_ERROR;
    S3Call c = {.method = GV_HTTP_DELETE, .key = key};
    int rc = s3_one((S3Ctx *)ctx, &c);
    s3_calls_free(&c, 1);
    return rc;
}

static int s3_exists(void *ctx, const char *key) {
    S3Call c = {.method = GV_HTTP_HEAD, .key = key};
    int rc = s3_one((S3Ctx *)ctx, &c);
    s3_calls_free(&c, 1);
    return rc == 0 ? 1 : (rc == GV_OBJECT_NOT_FOUND ? 0 : -1);
}

/** @brief Report the keys of one listing page; sets *stop when the callback asked to. */
static int s3_list_page(const S3Ctx *s3, const char *xml, size_t len, GV_ObjectListFn fn, void *arg, int *stop) {
    const char *end = xml + len;
    size_t skip = s3->prefix ? strlen(s3->prefix) : 0;
    char *enc = s3_xml_text(xml, end, "EncodingType");
    int url = enc && strcmp(enc, "url") == 0;
    gv_free(enc);
    const char *p = xml;
    while (!*stop && (p = strstr(p, "<Contents>")) != NULL) {
        const char *close = strstr(p, "</Contents>");
        if (!close) return GV_OBJECT_ERROR;
        char *key = s3_xml_text(p, close, "Key");
        char *size = s3_xml_text(p, close, "Size");
        char *when = s3_xml_text(p, close, "LastModified");
        int ok = key && size && when;
        if (ok) {
            if (url) s3_url_decode(key);
            if (strncmp(key, s3->prefix ? s3->prefix : "", skip) == 0)
                *stop = fn(arg, key + skip, strtoull(size, NULL, 10), (int64_t)gv_parse_xs_datetime(when)) != 0;
        }
        gv_free(key);
        gv_free(size);
        gv_free(when);
        if (!ok) return GV_OBJECT_ERROR;
        p = close;
    }
    return 0;
}

static int s3_list(void *ctx, const char *prefix, GV_ObjectListFn fn, void *arg) {
    S3Ctx *s3 = (S3Ctx *)ctx;
    char *full = s3_join(s3->prefix, prefix, NULL, NULL);
    char *enc = gv_sigv4_uri_encode(full, 0);
    char *token = NULL;
    int rc = enc ? 0 : GV_OBJECT_ERROR, stop = 0;
    while (rc == 0 && !stop) {
        char *tok = token ? gv_sigv4_uri_encode(token, 0) : NULL;
        char *head = token ? s3_join("continuation-token=", tok, "&", NULL) : gv_dup_cstr("");
        char *query = head ? s3_join(head, "encoding-type=url&list-type=2&prefix=", enc, NULL) : NULL;
        S3Call c = {.method = GV_HTTP_GET, .query = query, .max_response = S3_LIST_BODY_MAX};
        rc = query && (!token || tok) ? s3_one(s3, &c) : GV_OBJECT_ERROR;
        gv_free(token);
        token = NULL;
        if (rc == 0) {
            const char *xml = c.resp.body, *end = xml + c.resp.body_len;
            rc = s3_list_page(s3, xml, c.resp.body_len, fn, arg, &stop);
            char *more = s3_xml_text(xml, end, "IsTruncated");
            if (!more) rc = GV_OBJECT_ERROR;
            if (rc == 0 && strcmp(more, "true") == 0) {
                token = s3_xml_text(xml, end, "NextContinuationToken");
                if (!token) rc = GV_OBJECT_ERROR;
            } else if (rc == 0) {
                stop = 1;
            }
            gv_free(more);
        }
        s3_calls_free(&c, 1);
        gv_free(query);
        gv_free(head);
        gv_free(tok);
    }
    gv_free(token);
    gv_free(enc);
    gv_free(full);
    return rc;
}

static void s3_destroy(void *ctx) {
    S3Ctx *s3 = (S3Ctx *)ctx;
    if (!s3) return;
    gv_http_session_destroy(s3->http);
    s3_free_secret(s3->access_key);
    s3_free_secret(s3->secret_key);
    s3_free_secret(s3->token);
    gv_free(s3->base);
    gv_free(s3->host);
    gv_free(s3->root_path);
    gv_free(s3->prefix);
    gv_free(s3->region);
    gv_free(s3);
}

/** @brief First non-empty of @p value and the two environment variables (either name may be NULL), or NULL. */
static const char *s3_setting(const char *value, const char *env1, const char *env2) {
    if (value && *value) return value;
    const char *e = env1 ? getenv(env1) : NULL;
    if (e && *e) return e;
    e = env2 ? getenv(env2) : NULL;
    return e && *e ? e : NULL;
}

/** @brief Split @p endpoint into the URL base, Host header and path prefix for @p bucket; 0 or -1. */
static int s3_set_endpoint(S3Ctx *s3, const char *endpoint, const char *bucket, int path_style) {
    const char *sep = strstr(endpoint, "://");
    if (!sep) return -1;
    size_t scheme = (size_t)(sep - endpoint);
    int https = scheme == 5 && memcmp(endpoint, "https", 5) == 0;
    if (!https && !(scheme == 4 && memcmp(endpoint, "http", 4) == 0)) return -1;
    char host[512];
    const char *h = sep + 3;
    size_t n = strcspn(h, "/?#@");
    if (n == 0 || n >= sizeof(host) || (h[n] && strcmp(h + n, "/") != 0)) return -1;
    memcpy(host, h, n);
    host[n] = '\0';
    const char *port = https ? ":443" : ":80";
    size_t pl = strlen(port);
    if (n > pl && strcmp(host + n - pl, port) == 0) host[n - pl] = '\0';
    s3->host = path_style ? gv_dup_cstr(host) : s3_join(bucket, ".", host, NULL);
    s3->base = s3_join(https ? "https" : "http", "://", s3->host, NULL);
    s3->root_path = path_style ? s3_join("/", bucket, NULL, NULL) : gv_dup_cstr("");
    return s3->host && s3->base && s3->root_path ? 0 : -1;
}

GV_ObjectStore *object_store_open_s3(const GV_S3Config *config) {
    if (!config || !config->bucket || !*config->bucket || strpbrk(config->bucket, "/?#%@: ")) return NULL;
    int env_keys = !(config->access_key_id && *config->access_key_id);
    const char *ak = s3_setting(config->access_key_id, "AWS_ACCESS_KEY_ID", NULL);
    const char *sk = s3_setting(config->secret_access_key, "AWS_SECRET_ACCESS_KEY", NULL);
    const char *token = s3_setting(config->session_token, env_keys ? "AWS_SESSION_TOKEN" : NULL, NULL);
    const char *region = s3_setting(config->region, "AWS_REGION", "AWS_DEFAULT_REGION");
    const char *endpoint = s3_setting(config->endpoint, "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL");
    if (!region) region = "us-east-1";
    if (!ak || !sk) return NULL;

    S3Ctx *s3 = (S3Ctx *)gv_calloc(1, sizeof(*s3));
    if (!s3) return NULL;
    char *aws = endpoint ? NULL : s3_join("https://s3.", region, ".amazonaws.com", NULL);
    int ok = (endpoint || aws) && s3_set_endpoint(s3, endpoint ? endpoint : aws, config->bucket, config->path_style) == 0;
    gv_free(aws);
    s3->access_key = gv_dup_cstr(ak);
    s3->secret_key = gv_dup_cstr(sk);
    s3->token = token ? gv_dup_cstr(token) : NULL;
    s3->region = gv_dup_cstr(region);
    s3->prefix = gv_dup_cstr(config->prefix ? config->prefix : "");
    s3->verify_tls = !config->insecure_tls;
    s3->timeout_ms = config->timeout_ms > 0 ? config->timeout_ms : S3_DEFAULT_TIMEOUT_MS;
    s3->max_connections = config->max_connections ? config->max_connections : S3_DEFAULT_CONNECTIONS;
    s3->retry = gv_http_retry_policy_default();
    if (config->max_attempts > 0) s3->retry.max_attempts = config->max_attempts;
    if (config->retry_base_ms > 0) s3->retry.base_delay_ms = config->retry_base_ms;
    s3->http = gv_http_session_create(s3->max_connections);
    ok = ok && s3->access_key && s3->secret_key && (!token || s3->token) && s3->region && s3->prefix && s3->http;
    if (!ok) {
        s3_destroy(s3);
        return NULL;
    }
    GV_ObjectStoreOps ops = {
        .put = s3_put, .get = s3_get, .del = s3_del, .exists = s3_exists, .destroy = s3_destroy, .ctx = s3,
        .get_ranges = s3_get_ranges, .get_tagged = s3_get_tagged, .put_if = s3_put_if, .list = s3_list,
    };
    GV_ObjectStore *os = object_store_wrap(&ops);
    if (!os) s3_destroy(s3);
    return os;
}
