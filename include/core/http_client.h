#ifndef GIGAVECTOR_CORE_HTTP_CLIENT_H
#define GIGAVECTOR_CORE_HTTP_CLIENT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_HTTP_GET,
    GV_HTTP_POST,
    GV_HTTP_PUT,
    GV_HTTP_DELETE,
    GV_HTTP_HEAD
} GV_HttpMethod;

typedef enum {
    GV_HTTP_OK = 0,        /**< transport completed; inspect response.status */
    GV_HTTP_ERR_BADARG,    /**< NULL request/response or missing URL */
    GV_HTTP_ERR_INIT,      /**< curl handle could not be created */
    GV_HTTP_ERR_TIMEOUT,   /**< request timed out */
    GV_HTTP_ERR_NETWORK,   /**< any other transport failure */
    GV_HTTP_ERR_MEMORY,    /**< response buffer allocation failed or body exceeded the cap */
    GV_HTTP_ERR_NO_CURL,   /**< built without libcurl */
    GV_HTTP_ERR_REQUEST    /**< non-transient request failure */
} GV_HttpResult;

typedef struct {
    GV_HttpMethod method;
    const char   *url;
    const char *const *headers; /**< array of "Name: Value" strings */
    size_t        num_headers;
    const char   *body;         /**< request body (form-encoded or raw JSON) */
    size_t        body_len;     /**< body length in bytes */
    long          timeout_ms;   /**< total timeout in milliseconds (0 = none) */
    int           verify_tls;   /**< non-zero verifies peer + host certificates */
    int           follow_redirects; /**< non-zero follows 3xx Location headers */
    int           discard_body;     /**< non-zero drops the response body (no buffering) */
    long          stall_ms;         /**< abort when connecting or moving no data for this long, rounded up to 1 s (0 = never) */
    size_t        max_response_bytes; /**< cap on buffered body (0 = default cap) */
} GV_HttpRequest;

typedef struct {
    long   status;    /**< HTTP status code (0 if transport failed) */
    char  *body;      /**< gv_alloc'd, NUL-terminated; NULL when discarded/failed */
    size_t body_len;  /**< body length in bytes */
    long   retry_after_ms; /**< Retry-After in ms, -1 if absent */
    char   etag[128];          /**< ETag value as sent, "" if absent or longer than the buffer */
    char   content_range[96];  /**< Content-Range value, "" if absent */
} GV_HttpResponse;

typedef struct {
    int  max_attempts;   /**< total attempts including the first */
    long base_delay_ms;  /**< backoff base for the first retry */
    long max_delay_ms;   /**< cap on a computed backoff delay */
    long max_retry_after_ms; /**< cap on a server-requested Retry-After delay */
} GV_HttpRetryPolicy;

/** Perform an HTTP request; returns GV_HTTP_OK when the transport completed. */
GV_HttpResult gv_http_perform(const GV_HttpRequest *request,
                              GV_HttpResponse *response);

/** Keep-alive connections shared by successive requests; safe to use from several threads. */
typedef struct GV_HttpSession GV_HttpSession;

/** Open a session running at most @p max_connections requests of one batch at a time; NULL on failure or without libcurl. */
GV_HttpSession *gv_http_session_create(size_t max_connections);

/** Close every connection; no request may be in flight. */
void gv_http_session_destroy(GV_HttpSession *session);

/**
 * Perform @p n requests concurrently, reusing the session's connections. Paths are sent exactly as given.
 * Each request's outcome goes to @p results and @p responses (bodies freed with gv_free).
 * Returns GV_HTTP_OK when every transport completed, else the last failure.
 */
GV_HttpResult gv_http_session_perform(GV_HttpSession *session, const GV_HttpRequest *requests,
                                      GV_HttpResponse *responses, GV_HttpResult *results, size_t n);

/** Return non-zero when a completed attempt with result @p rc and @p response is worth retrying. */
int gv_http_should_retry(GV_HttpResult rc, const GV_HttpResponse *response);

/** Default retry policy: 4 attempts, 250 ms base, 8 s backoff cap, 60 s Retry-After cap. */
GV_HttpRetryPolicy gv_http_retry_policy_default(void);

/** Return non-zero for statuses worth retrying (408, 425, 429 and 5xx except 501/505). */
int gv_http_status_is_retryable(long status);

/** Parse a Retry-After value into milliseconds relative to @p now_unix; -1 when unparseable. */
long gv_http_parse_retry_after(const char *value, int64_t now_unix);

/** Jittered exponential backoff before retry @p attempt, raised to a capped @p retry_after_ms. */
long gv_http_backoff_delay_ms(const GV_HttpRetryPolicy *policy, int attempt,
                              long retry_after_ms, uint64_t *rng);

/** Sleep for @p ms milliseconds; returns at once when @p ms <= 0. */
void gv_http_sleep_ms(long ms);

/** gv_http_perform with bounded retries; a NULL @p policy uses the default. */
GV_HttpResult gv_http_perform_retry(const GV_HttpRequest *request,
                                    GV_HttpResponse *response,
                                    const GV_HttpRetryPolicy *policy);

/** Return non-zero when the HTTP client was compiled with libcurl support. */
int gv_http_available(void);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_CORE_HTTP_CLIENT_H */
