#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "core/http_client.h"
#include "core/memory.h"
#include "multimodal/provider_http.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_retryable_statuses(void) {
    ASSERT(gv_http_status_is_retryable(429), "429 retryable");
    ASSERT(gv_http_status_is_retryable(503), "503 retryable");
    ASSERT(gv_http_status_is_retryable(500), "500 retryable");
    ASSERT(gv_http_status_is_retryable(408), "408 retryable");
    ASSERT(!gv_http_status_is_retryable(501), "501 not retryable");
    ASSERT(!gv_http_status_is_retryable(200), "200 not retryable");
    ASSERT(!gv_http_status_is_retryable(400), "400 not retryable");
    ASSERT(!gv_http_status_is_retryable(401), "401 not retryable");
    return 0;
}

static int test_parse_retry_after(void) {
    ASSERT(gv_http_parse_retry_after(" 7\r\n", 0) == 7000, "delta seconds with CRLF");
    ASSERT(gv_http_parse_retry_after("0", 0) == 0, "zero seconds");
    ASSERT(gv_http_parse_retry_after("abc", 0) == -1, "garbage rejected");
    ASSERT(gv_http_parse_retry_after("5x", 0) == -1, "trailing junk rejected");
    ASSERT(gv_http_parse_retry_after(NULL, 0) == -1, "NULL rejected");
    ASSERT(gv_http_parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", 784111767) == 10000,
           "HTTP-date 10s in the future");
    ASSERT(gv_http_parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", 784111800) == 0,
           "HTTP-date in the past clamps to 0");
    ASSERT(gv_http_parse_retry_after("Sun, 06 Foo 1994 08:49:37 GMT", 0) == -1,
           "bad month rejected");
    return 0;
}

static int test_backoff_bounds(void) {
    GV_HttpRetryPolicy p = gv_http_retry_policy_default();
    p.base_delay_ms = 100;
    p.max_delay_ms = 1000;
    p.max_retry_after_ms = 5000;
    uint64_t rng = 12345;
    for (int attempt = 0; attempt < 8; attempt++) {
        long ceiling = 100L << attempt;
        if (ceiling > 1000) ceiling = 1000;
        for (int i = 0; i < 50; i++) {
            long d = gv_http_backoff_delay_ms(&p, attempt, -1, &rng);
            ASSERT(d >= ceiling / 2 && d <= ceiling, "jittered delay within [ceil/2, ceil]");
        }
    }
    ASSERT(gv_http_backoff_delay_ms(&p, 0, 3000, &rng) == 3000, "Retry-After raises delay");
    ASSERT(gv_http_backoff_delay_ms(&p, 0, 90000, &rng) == 5000, "Retry-After capped");
    long a = gv_http_backoff_delay_ms(&p, 3, -1, &rng);
    long b = gv_http_backoff_delay_ms(&p, 3, -1, &rng);
    long c = gv_http_backoff_delay_ms(&p, 3, -1, &rng);
    ASSERT(!(a == b && b == c), "delays are jittered");
    return 0;
}

static int test_perform_retry_non_transient(void) {
    GV_HttpRequest req;
    memset(&req, 0, sizeof(req));
    req.method = GV_HTTP_GET;
    req.url = "gvnotaproto://example.invalid/";
    GV_HttpResponse resp;
    GV_HttpRetryPolicy p = gv_http_retry_policy_default();
    p.base_delay_ms = 1;
    p.max_delay_ms = 2;
    GV_HttpResult rc = gv_http_perform_retry(&req, &resp, &p);
    ASSERT(rc != GV_HTTP_OK, "unsupported scheme fails");
    if (gv_http_available()) {
        ASSERT(rc == GV_HTTP_ERR_REQUEST, "unsupported scheme is non-transient");
    } else {
        ASSERT(rc == GV_HTTP_ERR_NO_CURL, "stub build reports NO_CURL");
    }
    ASSERT(resp.body == NULL, "no body on transport failure");
    return 0;
}

static int test_provider_error_message(void) {
    char *m = gv_provider_error_message(
        "{\"error\":{\"message\":\"Rate limit reached\",\"type\":\"requests\"}}");
    ASSERT(m && strcmp(m, "Rate limit reached") == 0, "OpenAI/Anthropic error object");
    gv_free(m);

    m = gv_provider_error_message("{\"error\":\"model not loaded\",\"error_type\":\"x\"}");
    ASSERT(m && strcmp(m, "model not loaded") == 0, "TEI string error");
    gv_free(m);

    m = gv_provider_error_message("[{\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\"}}]");
    ASSERT(m && strcmp(m, "RESOURCE_EXHAUSTED") == 0, "Google array error falls back to status");
    gv_free(m);

    m = gv_provider_error_message(
        "{\"choices\":[{\"message\":{\"content\":\"the word \\\"error\\\" appears here\"}}]}");
    ASSERT(m == NULL, "success body mentioning 'error' in content is not an error");

    m = gv_provider_error_message("{\"error\":null,\"data\":[]}");
    ASSERT(m == NULL, "null error field is not an error");

    m = gv_provider_error_message("not json");
    ASSERT(m == NULL, "non-JSON body has no structured error");
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing retryable statuses...", test_retryable_statuses},
        {"Testing Retry-After parsing...", test_parse_retry_after},
        {"Testing backoff bounds...", test_backoff_bounds},
        {"Testing non-transient failure is not retried...", test_perform_retry_non_transient},
        {"Testing provider error extraction...", test_provider_error_message},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        printf("%s\n", tests[i].name);
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
