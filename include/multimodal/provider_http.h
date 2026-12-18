#ifndef GIGAVECTOR_MULTIMODAL_PROVIDER_HTTP_H
#define GIGAVECTOR_MULTIMODAL_PROVIDER_HTTP_H

#include <stddef.h>
#include "core/http_client.h"
#include "features/json.h"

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

/** @brief gv_json_object_set that takes ownership of @p v (freed on failure); 1 on success. */
int gv_provider_json_set(GV_JsonValue *o, const char *k, GV_JsonValue *v);

/** @brief gv_json_array_push that takes ownership of @p v (freed on failure); 1 on success. */
int gv_provider_json_push(GV_JsonValue *a, GV_JsonValue *v);

/** @brief Stringify @p root when @p ok (NULL otherwise), freeing it either way. */
char *gv_provider_json_finish(GV_JsonValue *root, int ok);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_MULTIMODAL_PROVIDER_HTTP_H */
