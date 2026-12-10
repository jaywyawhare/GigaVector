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

#define GV_HTTP_DEFAULT_MAX_BYTES (16u * 1024u * 1024u)

#ifdef HAVE_CURL
#include <curl/curl.h>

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

/** CURLOPT_HEADERFUNCTION capturing the Retry-After header value. */
static size_t http_header_cb(char *buffer, size_t size, size_t nitems, void *userp) {
    size_t n = size * nitems;
    long *retry_after_ms = (long *)userp;
    static const char name[] = "retry-after:";
    size_t nl = sizeof(name) - 1;
    if (n > nl && n < 256) {
        size_t i = 0;
        while (i < nl && tolower((unsigned char)buffer[i]) == name[i]) i++;
        if (i == nl) {
            char val[256];
            memcpy(val, buffer + nl, n - nl);
            val[n - nl] = '\0';
            *retry_after_ms = gv_http_parse_retry_after(val, (int64_t)time(NULL));
        }
    }
    return n;
}

/** Discard callback for callers that do not read the response body. */
static size_t http_discard_cb(void *ptr, size_t size, size_t nmemb, void *ud) {
    (void)ptr; (void)ud;
    return size * nmemb;
}

GV_HttpResult gv_http_perform(const GV_HttpRequest *request, GV_HttpResponse *response) {
    if (!request || !request->url || !response) return GV_HTTP_ERR_BADARG;

    memset(response, 0, sizeof(*response));
    response->retry_after_ms = -1;

    CURL *curl = curl_easy_init();
    if (!curl) return GV_HTTP_ERR_INIT;

    struct curl_slist *headers = NULL;
    for (size_t i = 0; i < request->num_headers; i++) {
        headers = curl_slist_append(headers, request->headers[i]);
    }

    GV_HttpAccum accum;
    memset(&accum, 0, sizeof(accum));
    accum.max_size = request->max_response_bytes ? request->max_response_bytes
                                                 : GV_HTTP_DEFAULT_MAX_BYTES;

    curl_easy_setopt(curl, CURLOPT_URL, request->url);
    if (headers) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    if (request->method == GV_HTTP_POST) {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)request->body_len);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request->body ? request->body : "");
    }
    if (request->timeout_ms > 0) {
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, request->timeout_ms);
    }
    if (request->follow_redirects) {
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    }

    /* Secure default: verify certificates unless the caller opts out. */
    if (request->verify_tls) {
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    } else {
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);
    }

    /* NOSIGNAL keeps timeouts thread-safe; webhook delivers from a thread pool. */
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    long retry_after_ms = -1;
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, http_header_cb);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &retry_after_ms);

    if (request->discard_body) {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, http_discard_cb);
    } else {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, http_accum_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &accum);
    }

    CURLcode res = curl_easy_perform(curl);

    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        gv_free(accum.data);
        curl_easy_cleanup(curl);
        if (accum.oom) return GV_HTTP_ERR_MEMORY;
        switch (res) {
            case CURLE_OPERATION_TIMEDOUT:
                return GV_HTTP_ERR_TIMEOUT;
            case CURLE_UNSUPPORTED_PROTOCOL:
            case CURLE_URL_MALFORMAT:
            case CURLE_PEER_FAILED_VERIFICATION:
            case CURLE_SSL_CACERT_BADFILE:
            case CURLE_SSL_CERTPROBLEM:
            case CURLE_LOGIN_DENIED:
                return GV_HTTP_ERR_REQUEST;
            default:
                return GV_HTTP_ERR_NETWORK;
        }
    }

    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_easy_cleanup(curl);

    response->status = http_code;
    response->retry_after_ms = retry_after_ms;
    if (!request->discard_body) {
        /* Guarantee a valid NUL-terminated buffer even for an empty body so
         * callers can strstr/parse the result without a NULL check. */
        if (!accum.data) {
            accum.data = (char *)gv_alloc(1);
            if (!accum.data) return GV_HTTP_ERR_MEMORY;
            accum.data[0] = '\0';
        }
        response->body = accum.data;
        response->body_len = accum.size;
    }
    return GV_HTTP_OK;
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

/** Sleep for @p ms milliseconds. */
static void http_sleep_ms(long ms) {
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
        int retryable;
        if (rc == GV_HTTP_OK)
            retryable = gv_http_status_is_retryable(response->status);
        else
            retryable = rc == GV_HTTP_ERR_TIMEOUT || rc == GV_HTTP_ERR_NETWORK;
        if (!retryable || i + 1 >= attempts) break;
        long delay = gv_http_backoff_delay_ms(policy, i, response->retry_after_ms, &rng);
        gv_free(response->body);
        response->body = NULL;
        response->body_len = 0;
        http_sleep_ms(delay);
    }
    return rc;
}
