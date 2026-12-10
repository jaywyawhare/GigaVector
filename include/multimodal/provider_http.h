#ifndef GIGAVECTOR_MULTIMODAL_PROVIDER_HTTP_H
#define GIGAVECTOR_MULTIMODAL_PROVIDER_HTTP_H

#include <stddef.h>
#include "core/http_client.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    GV_HttpResult transport;
    long   status;
    char  *body;
    size_t body_len;
    char  *error;
} GV_ProviderReply;

/**
 * @brief POST a JSON body with retries.
 * @return 0 on a 2xx non-error reply, -1 with out->error set otherwise.
 */
int gv_provider_post_json(const char *url, const char *const *headers, size_t num_headers,
                          const char *body, int timeout_seconds, size_t max_response_bytes,
                          const GV_HttpRetryPolicy *policy, GV_ProviderReply *out);

/** @brief Release the strings held by a reply. */
void gv_provider_reply_free(GV_ProviderReply *reply);

/**
 * @brief Extract a provider error message from a JSON response body.
 * @return gv_alloc'd message, or NULL when the body carries no error.
 */
char *gv_provider_error_message(const char *body);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_MULTIMODAL_PROVIDER_HTTP_H */
