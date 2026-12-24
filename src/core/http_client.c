/**
 * @file http_client.c
 * @brief Shared libcurl HTTP client used by webhook, sso, otlp, llm,
 *        embedding and auto_embed.
 */

#include "core/http_client.h"
#include "core/memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <ctype.h>
#include <time.h>
#include "core/datetime.h"
#ifdef _WIN32
#include <windows.h>
#endif
#ifdef __linux__
#include <unistd.h>
#endif

#define GV_HTTP_DEFAULT_MAX_BYTES (16u * 1024u * 1024u)

#ifdef HAVE_CURL
#include <curl/curl.h>
#include <pthread.h>

/** Growable response accumulator, capped at max_size (aborts the transfer). */
typedef struct {
    char  *data;
    size_t size;
    size_t capacity;
    size_t max_size;
    int    oom;
} GV_HttpAccum;

/** CURLOPT_WRITEFUNCTION that appends into a gv_alloc'd GV_HttpAccum. */
static size_t http_accum_cb(void *contents, size_t size, size_t nmemb, void *userp) {
    size_t realsize = size * nmemb;
    GV_HttpAccum *buf = (GV_HttpAccum *)userp;

    if (buf->size + realsize > buf->max_size) {
        buf->oom = 1;
        return 0;
    }
    if (buf->size + realsize >= buf->capacity) {
        size_t new_capacity = buf->capacity ? buf->capacity * 2 : 4096;
        if (new_capacity < buf->size + realsize + 1) {
            new_capacity = buf->size + realsize + 1;
        }
        if (new_capacity > buf->max_size) {
            new_capacity = buf->max_size + 1;
        }
        char *new_data = (char *)gv_realloc(buf->data, new_capacity);
        if (new_data == NULL) {
            buf->oom = 1;
            return 0;
        }
        buf->data = new_data;
        buf->capacity = new_capacity;
    }

    memcpy(buf->data + buf->size, contents, realsize);
    buf->size += realsize;
    buf->data[buf->size] = '\0';
    return realsize;
}

/** Copy the value of header @p name (lower case, with colon) from @p line into @p out; 1 if it matched and fit. */
static int http_header_value(const char *line, size_t n, const char *name, char *out, size_t cap) {
    size_t nl = strlen(name);
    if (n <= nl) return 0;
    for (size_t i = 0; i < nl; i++) {
        if (tolower((unsigned char)line[i]) != name[i]) return 0;
    }
    const char *v = line + nl, *end = line + n;
    while (v < end && (*v == ' ' || *v == '\t')) v++;
    while (end > v && (end[-1] == '\r' || end[-1] == '\n' || end[-1] == ' ' || end[-1] == '\t')) end--;
    size_t len = (size_t)(end - v);
    if (len >= cap) return 0;
    memcpy(out, v, len);
    out[len] = '\0';
    return 1;
}

/** CURLOPT_HEADERFUNCTION capturing the headers callers can inspect. */
static size_t http_header_cb(char *buffer, size_t size, size_t nitems, void *userp) {
    size_t n = size * nitems;
    GV_HttpResponse *r = (GV_HttpResponse *)userp;
    char val[256];
    if (n >= 5 && memcmp(buffer, "HTTP/", 5) == 0) {
        r->retry_after_ms = -1;
        r->etag[0] = r->content_range[0] = '\0';
    } else if (http_header_value(buffer, n, "retry-after:", val, sizeof(val))) {
        r->retry_after_ms = gv_http_parse_retry_after(val, (int64_t)time(NULL));
    } else if (!http_header_value(buffer, n, "etag:", r->etag, sizeof(r->etag))) {
        (void)http_header_value(buffer, n, "content-range:", r->content_range, sizeof(r->content_range));
    }
    return n;
}

/** Discard callback for callers that do not read the response body. */
static size_t http_discard_cb(void *ptr, size_t size, size_t nmemb, void *ud) {
    (void)ptr; (void)ud;
    return size * nmemb;
}

/** One transfer: its handle and what must outlive it. */
typedef struct {
    CURL *curl;
    struct curl_slist *headers;
    GV_HttpAccum accum;
} GV_HttpCall;

/** Reset @p r to "nothing received". */
static void http_response_init(GV_HttpResponse *r) {
    memset(r, 0, sizeof(*r));
    r->retry_after_ms = -1;
}

#ifdef __linux__
/** @brief CA bundle of this machine, which a libcurl built elsewhere may look for in the wrong place; NULL for curl's own. */
static const char *http_ca_bundle(void) {
    static const char *const paths[] = {
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/ca-bundle.pem",
        "/etc/ssl/cert.pem",
    };
    const char *env = getenv("CURL_CA_BUNDLE");
    if (!env || !*env) env = getenv("SSL_CERT_FILE");
    if (env && *env) return env;
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        if (access(paths[i], R_OK) == 0) return paths[i];
    }
    return NULL;
}
#endif

/** Release @p c's handle, headers and any body not handed to the caller. */
static void http_call_free(GV_HttpCall *c) {
    if (c->curl) curl_easy_cleanup(c->curl);
    curl_slist_free_all(c->headers);
    gv_free(c->accum.data);
    memset(c, 0, sizeof(*c));
}

/** Configure an easy handle for @p request; @p c and @p response must stay in place until http_call_finish. */
static GV_HttpResult http_call_init(GV_HttpCall *c, const GV_HttpRequest *request, GV_HttpResponse *response) {
    memset(c, 0, sizeof(*c));
    c->curl = curl_easy_init();
    if (!c->curl) return GV_HTTP_ERR_INIT;
    CURL *curl = c->curl;

    for (size_t i = 0; i < request->num_headers; i++) {
        struct curl_slist *next = curl_slist_append(c->headers, request->headers[i]);
        if (!next) {
            http_call_free(c);
            return GV_HTTP_ERR_MEMORY;
        }
        c->headers = next;
    }
    c->accum.max_size = request->max_response_bytes ? request->max_response_bytes
                                                    : GV_HTTP_DEFAULT_MAX_BYTES;

    curl_easy_setopt(curl, CURLOPT_URL, request->url);
    if (c->headers) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, c->headers);
    if (request->method == GV_HTTP_POST || request->method == GV_HTTP_PUT) {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)request->body_len);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request->body ? request->body : "");
        if (request->method == GV_HTTP_PUT) curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, "PUT");
    } else if (request->method == GV_HTTP_DELETE) {
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, "DELETE");
    } else if (request->method == GV_HTTP_HEAD) {
        curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);
    }
    if (request->timeout_ms > 0) {
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, request->timeout_ms);
    }
    if (request->stall_ms > 0) {
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, request->stall_ms);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, (request->stall_ms + 999) / 1000);
    }
    if (request->follow_redirects) {
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    }

    if (request->verify_tls) {
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
#ifdef __linux__
        const char *ca = http_ca_bundle();
        if (ca) curl_easy_setopt(curl, CURLOPT_CAINFO, ca);
#endif
    } else {
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);
    }

    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, http_header_cb);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, response);
    if (request->discard_body) {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, http_discard_cb);
    } else {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, http_accum_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &c->accum);
    }
    return GV_HTTP_OK;
}

/** Turn a finished transfer into @p response and release the call. */
static GV_HttpResult http_call_finish(GV_HttpCall *c, CURLcode res, int discard_body, GV_HttpResponse *response) {
    GV_HttpResult rc = GV_HTTP_OK;
    if (res != CURLE_OK) {
        switch (res) {
            case CURLE_OPERATION_TIMEDOUT:
                rc = GV_HTTP_ERR_TIMEOUT;
                break;
            case CURLE_UNSUPPORTED_PROTOCOL:
            case CURLE_URL_MALFORMAT:
            case CURLE_PEER_FAILED_VERIFICATION:
            case CURLE_SSL_CACERT_BADFILE:
            case CURLE_SSL_CERTPROBLEM:
            case CURLE_LOGIN_DENIED:
                rc = GV_HTTP_ERR_REQUEST;
                break;
            default:
                rc = GV_HTTP_ERR_NETWORK;
        }
        if (c->accum.oom) rc = GV_HTTP_ERR_MEMORY;
        http_call_free(c);
        http_response_init(response);
        return rc;
    }
    curl_easy_getinfo(c->curl, CURLINFO_RESPONSE_CODE, &response->status);
    if (!discard_body) {
        if (!c->accum.data) {
            c->accum.data = (char *)gv_calloc(1, 1);
            if (!c->accum.data) rc = GV_HTTP_ERR_MEMORY;
        }
        response->body = c->accum.data;
        response->body_len = c->accum.size;
        c->accum.data = NULL;
    }
    http_call_free(c);
    return rc;
}

GV_HttpResult gv_http_perform(const GV_HttpRequest *request, GV_HttpResponse *response) {
    if (!request || !request->url || !response) return GV_HTTP_ERR_BADARG;
    http_response_init(response);
    GV_HttpCall call;
    GV_HttpResult rc = http_call_init(&call, request, response);
    if (rc != GV_HTTP_OK) return rc;
    CURLcode res = curl_easy_perform(call.curl);
    return http_call_finish(&call, res, request->discard_body, response);
}

#define GV_HTTP_IDLE_HANDLES 64

struct GV_HttpSession {
    pthread_mutex_t mu;
    size_t max_connections;
    CURLM *idle[GV_HTTP_IDLE_HANDLES];
    size_t idle_count;
};

GV_HttpSession *gv_http_session_create(size_t max_connections) {
    GV_HttpSession *s = (GV_HttpSession *)gv_calloc(1, sizeof(*s));
    if (!s) return NULL;
    if (pthread_mutex_init(&s->mu, NULL) != 0) {
        gv_free(s);
        return NULL;
    }
    s->max_connections = max_connections ? max_connections : 1;
    return s;
}

void gv_http_session_destroy(GV_HttpSession *session) {
    if (!session) return;
    for (size_t i = 0; i < session->idle_count; i++) curl_multi_cleanup(session->idle[i]);
    pthread_mutex_destroy(&session->mu);
    gv_free(session);
}

/** Check out a multi handle (and its open connections), or make one. */
static CURLM *http_session_take(GV_HttpSession *s) {
    CURLM *m = NULL;
    pthread_mutex_lock(&s->mu);
    if (s->idle_count) m = s->idle[--s->idle_count];
    pthread_mutex_unlock(&s->mu);
    if (m) return m;
    m = curl_multi_init();
    if (m) {
        long conns = s->max_connections > INT_MAX ? INT_MAX : (long)s->max_connections;
        curl_multi_setopt(m, CURLMOPT_MAX_TOTAL_CONNECTIONS, conns);
        curl_multi_setopt(m, CURLMOPT_MAXCONNECTS, conns);
    }
    return m;
}

/** Return @p m for reuse, closing it when enough handles are idle already. */
static void http_session_give(GV_HttpSession *s, CURLM *m) {
    pthread_mutex_lock(&s->mu);
    int kept = s->idle_count < GV_HTTP_IDLE_HANDLES;
    if (kept) s->idle[s->idle_count++] = m;
    pthread_mutex_unlock(&s->mu);
    if (!kept) curl_multi_cleanup(m);
}

GV_HttpResult gv_http_session_perform(GV_HttpSession *session, const GV_HttpRequest *requests,
                                      GV_HttpResponse *responses, GV_HttpResult *results, size_t n) {
    if (!session || (n && (!requests || !responses || !results))) return GV_HTTP_ERR_BADARG;
    if (n == 0) return GV_HTTP_OK;
    for (size_t i = 0; i < n; i++) {
        http_response_init(&responses[i]);
        results[i] = GV_HTTP_ERR_NETWORK;
    }
    GV_HttpCall *calls = (GV_HttpCall *)gv_calloc(n, sizeof(*calls));
    if (!calls) return GV_HTTP_ERR_MEMORY;
    CURLM *multi = http_session_take(session);
    if (!multi) {
        gv_free(calls);
        return GV_HTTP_ERR_INIT;
    }
    for (size_t i = 0; i < n; i++) {
        results[i] = requests[i].url ? http_call_init(&calls[i], &requests[i], &responses[i]) : GV_HTTP_ERR_BADARG;
        if (results[i] != GV_HTTP_OK) continue;
        curl_easy_setopt(calls[i].curl, CURLOPT_PATH_AS_IS, 1L);
        curl_easy_setopt(calls[i].curl, CURLOPT_HTTP_VERSION, (long)CURL_HTTP_VERSION_1_1);
        curl_easy_setopt(calls[i].curl, CURLOPT_PRIVATE, (char *)&calls[i]);
        if (curl_multi_add_handle(multi, calls[i].curl) != CURLM_OK) {
            http_call_free(&calls[i]);
            results[i] = GV_HTTP_ERR_INIT;
        }
    }
    int running = 1, broken = 0;
    while (running && !broken) {
        broken = curl_multi_perform(multi, &running) != CURLM_OK;
        CURLMsg *msg;
        int left;
        while ((msg = curl_multi_info_read(multi, &left)) != NULL) {
            if (msg->msg != CURLMSG_DONE) continue;
            CURLcode res = msg->data.result;
            CURL *easy = msg->easy_handle;
            char *priv = NULL;
            curl_easy_getinfo(easy, CURLINFO_PRIVATE, &priv);
            size_t i = (size_t)((GV_HttpCall *)(void *)priv - calls);
            curl_multi_remove_handle(multi, easy);
            results[i] = http_call_finish(&calls[i], res, requests[i].discard_body, &responses[i]);
        }
        if (running && !broken) broken = curl_multi_poll(multi, NULL, 0, 1000, NULL) != CURLM_OK;
    }
    GV_HttpResult rc = GV_HTTP_OK;
    for (size_t i = 0; i < n; i++) {
        if (calls[i].curl) {
            curl_multi_remove_handle(multi, calls[i].curl);
            http_call_free(&calls[i]);
            http_response_init(&responses[i]);
            results[i] = GV_HTTP_ERR_NETWORK;
        }
        if (results[i] != GV_HTTP_OK) rc = results[i];
    }
    if (broken) curl_multi_cleanup(multi);
    else http_session_give(session, multi);
    gv_free(calls);
    return rc;
}

int gv_http_available(void) {
    return 1;
}

#else /* !HAVE_CURL -- stub path */

GV_HttpResult gv_http_perform(const GV_HttpRequest *request, GV_HttpResponse *response) {
    if (response) {
        memset(response, 0, sizeof(*response));
        response->retry_after_ms = -1;
    }
    fprintf(stderr, "[http] request to %s unavailable: compiled without libcurl\n",
            (request && request->url) ? request->url : "(null)");
    return GV_HTTP_ERR_NO_CURL;
}

GV_HttpSession *gv_http_session_create(size_t max_connections) {
    (void)max_connections;
    return NULL;
}

void gv_http_session_destroy(GV_HttpSession *session) {
    (void)session;
}

GV_HttpResult gv_http_session_perform(GV_HttpSession *session, const GV_HttpRequest *requests,
                                      GV_HttpResponse *responses, GV_HttpResult *results, size_t n) {
    (void)session;
    (void)requests;
    (void)responses;
    for (size_t i = 0; results && i < n; i++) results[i] = GV_HTTP_ERR_NO_CURL;
    return GV_HTTP_ERR_NO_CURL;
}

int gv_http_available(void) {
    return 0;
}

#endif /* HAVE_CURL */

/** Parse a decimal int at *@p p that ends at @p stop (any char when '\0'); advances past it. */
static int http_take_int(const char **p, char stop, int *out) {
    char *end = NULL;
    long v = strtol(*p, &end, 10);
    if (end == *p || v < INT_MIN || v > INT_MAX) return -1;
    if (stop != '\0') {
        if (*end != stop) return -1;
        end++;
    }
    *out = (int)v;
    *p = end;
    return 0;
}

GV_HttpRetryPolicy gv_http_retry_policy_default(void) {
    GV_HttpRetryPolicy p;
    p.max_attempts = 4;
    p.base_delay_ms = 250;
    p.max_delay_ms = 8000;
    p.max_retry_after_ms = 60000;
    return p;
}

int gv_http_status_is_retryable(long status) {
    if (status == 408 || status == 425 || status == 429) return 1;
    return status >= 500 && status <= 599 && status != 501 && status != 505;
}

long gv_http_parse_retry_after(const char *value, int64_t now_unix) {
    if (!value) return -1;
    while (*value == ' ' || *value == '\t') value++;
    if (isdigit((unsigned char)*value)) {
        char *end = NULL;
        unsigned long long secs = strtoull(value, &end, 10);
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
        if (*end != '\0') return -1;
        if (secs > 86400ULL) secs = 86400ULL;
        return (long)(secs * 1000ULL);
    }
    const char *comma = strchr(value, ',');
    if (!comma) return -1;
    const char *p = comma + 1;
    int day, year, hh, mm, ss;
    if (http_take_int(&p, ' ', &day) != 0) return -1;
    while (*p == ' ') p++;
    char mon[4] = {0};
    for (int i = 0; i < 3; i++) {
        if (!*p) return -1;
        mon[i] = *p++;
    }
    if (http_take_int(&p, ' ', &year) != 0 || http_take_int(&p, ':', &hh) != 0 ||
        http_take_int(&p, ':', &mm) != 0 || http_take_int(&p, '\0', &ss) != 0)
        return -1;
    static const char *const months[] = {"Jan","Feb","Mar","Apr","May","Jun",
                                   "Jul","Aug","Sep","Oct","Nov","Dec"};
    unsigned m = 0;
    for (unsigned i = 0; i < 12; i++) {
        if (strncmp(mon, months[i], 3) == 0) { m = i + 1; break; }
    }
    if (m == 0 || day < 1 || day > 31 || hh < 0 || hh > 23 || mm < 0 || mm > 59 ||
        ss < 0 || ss > 60 || year < 1970)
        return -1;
    int64_t at = gv_days_from_civil(year, (int)m, day) * 86400 +
                 hh * 3600 + mm * 60 + ss;
    int64_t delta = at - now_unix;
    if (delta <= 0) return 0;
    if (delta > 86400) delta = 86400;
    return (long)(delta * 1000);
}

/** xorshift64* step over @p s. */
static uint64_t http_rng_next(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

long gv_http_backoff_delay_ms(const GV_HttpRetryPolicy *policy, int attempt,
                              long retry_after_ms, uint64_t *rng) {
    GV_HttpRetryPolicy def = gv_http_retry_policy_default();
    if (!policy) policy = &def;
    long base = policy->base_delay_ms > 0 ? policy->base_delay_ms : 1;
    long cap = policy->max_delay_ms > 0 ? policy->max_delay_ms : base;
    long ceiling = base;
    for (int i = 0; i < attempt && ceiling < cap; i++) ceiling *= 2;
    if (ceiling > cap) ceiling = cap;
    uint64_t r = rng ? http_rng_next(rng) : 0;
    long delay = ceiling / 2 + (long)(r % (uint64_t)(ceiling / 2 + 1));
    if (retry_after_ms > delay) {
        long ra_cap = policy->max_retry_after_ms > 0 ? policy->max_retry_after_ms : cap;
        delay = retry_after_ms < ra_cap ? retry_after_ms : ra_cap;
    }
    return delay;
}

void gv_http_sleep_ms(long ms) {
    if (ms <= 0) return;
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) != 0) {}
#endif
}

int gv_http_should_retry(GV_HttpResult rc, const GV_HttpResponse *response) {
    if (rc == GV_HTTP_OK) return response && gv_http_status_is_retryable(response->status);
    return rc == GV_HTTP_ERR_TIMEOUT || rc == GV_HTTP_ERR_NETWORK;
}

GV_HttpResult gv_http_perform_retry(const GV_HttpRequest *request,
                                    GV_HttpResponse *response,
                                    const GV_HttpRetryPolicy *policy) {
    GV_HttpRetryPolicy def = gv_http_retry_policy_default();
    if (!policy) policy = &def;
    int attempts = policy->max_attempts > 1 ? policy->max_attempts : 1;
    uint64_t rng = (uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)response << 16) ^
                   (uint64_t)clock();
    GV_HttpResult rc = GV_HTTP_ERR_BADARG;
    for (int i = 0; i < attempts; i++) {
        rc = gv_http_perform(request, response);
        if (!gv_http_should_retry(rc, response) || i + 1 >= attempts) break;
        long delay = gv_http_backoff_delay_ms(policy, i, response->retry_after_ms, &rng);
        gv_free(response->body);
        response->body = NULL;
        response->body_len = 0;
        gv_http_sleep_ms(delay);
    }
    return rc;
}
