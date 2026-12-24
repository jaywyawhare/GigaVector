#include <limits.h>
#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <stdarg.h>
#include <ctype.h>
#include <pthread.h>
#include "core/utils.h"
#include "core/http_client.h"
#include "core/numfmt.h"
#include "multimodal/provider_http.h"

#include "multimodal/llm.h"
#include "features/json.h"

#define MAX_RESPONSE_SIZE (1024 * 1024)
#define DEFAULT_TIMEOUT 30
#define MAX_ERROR_MESSAGE 512

struct GV_LLM {
    GV_LLMConfig config;
    pthread_mutex_t error_mutex;
    char last_error[MAX_ERROR_MESSAGE];
};


/** @brief Token count from provider JSON, clamped to [0, INT_MAX] (NaN gives 0). */
static int llm_tok(double v) {
    if (!(v > 0.0)) return 0;
    return v >= (double)INT_MAX ? INT_MAX : (int)v;
}

static _Thread_local char llm_tls_error[MAX_ERROR_MESSAGE];

/** @brief Record the last error under the instance's error mutex. */
static void set_error(struct GV_LLM *llm, const char *format, ...) {
    if (llm == NULL) return;
    char buf[MAX_ERROR_MESSAGE];
    va_list args;
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    pthread_mutex_lock(&llm->error_mutex);
    memcpy(llm->last_error, buf, sizeof(buf));
    pthread_mutex_unlock(&llm->error_mutex);
}

static int validate_api_key(const char *api_key, GV_LLMProvider provider) {
    if (api_key == NULL || strlen(api_key) < 10) {
        return 0;
    }
    
    switch (provider) {
        case GV_LLM_PROVIDER_OPENAI:
            return (strncmp(api_key, "sk-", 3) == 0);
        case GV_LLM_PROVIDER_ANTHROPIC:
            return (strncmp(api_key, "sk-ant-", 7) == 0);
        case GV_LLM_PROVIDER_GOOGLE:
            return (strlen(api_key) >= 20);
        case GV_LLM_PROVIDER_CUSTOM:
        default:
            return (strlen(api_key) >= 10);
    }
}

static int validate_url(const char *url) {
    if (url == NULL) return 0;
    return (strncmp(url, "http://", 7) == 0 || strncmp(url, "https://", 8) == 0);
}

/** @brief Sampling temperature to send: the configured one, or 0.7 when unset. */
static double llm_temperature(const GV_LLMConfig *config) {
    return config->temperature > 0 ? config->temperature : 0.7;
}

/** @brief True when @p response_format requests JSON output. */
static int llm_json_mode(const char *response_format) {
    return response_format != NULL && strcmp(response_format, "json_object") == 0;
}

/** @brief Role of a message, defaulting to "user". */
static const char *llm_role(const GV_LLMMessage *m) {
    return m->role ? m->role : "user";
}

/** @brief Content of a message, defaulting to "". */
static const char *llm_content(const GV_LLMMessage *m) {
    return m->content ? m->content : "";
}

/** @brief Build an OpenAI-compatible chat completion body. */
static char *build_openai_request(const GV_LLMConfig *config, const GV_LLMMessage *messages,
                                  size_t message_count, const char *response_format) {
    GV_JsonValue *root = gv_json_object();
    if (!root) return NULL;
    int ok = gv_provider_json_set(root, "model", gv_json_string(config->model ? config->model : "gpt-4o-mini"));
    GV_JsonValue *msgs = ok ? gv_json_array() : NULL;
    ok = ok && gv_provider_json_set(root, "messages", msgs);
    for (size_t i = 0; ok && i < message_count; i++) {
        GV_JsonValue *m = gv_json_object();
        ok = gv_provider_json_push(msgs, m) && gv_provider_json_set(m, "role", gv_json_string(llm_role(&messages[i]))) &&
             gv_provider_json_set(m, "content", gv_json_string(llm_content(&messages[i])));
    }
    ok = ok && gv_provider_json_set(root, "temperature", gv_json_number(llm_temperature(config)));
    if (ok && llm_json_mode(response_format)) {
        GV_JsonValue *rf = gv_json_object();
        ok = gv_provider_json_set(root, "response_format", rf) &&
             gv_provider_json_set(rf, "type", gv_json_string("json_object"));
    }
    if (ok && config->max_tokens > 0) {
        ok = gv_provider_json_set(root, "max_tokens", gv_json_number((double)config->max_tokens));
    }
    return gv_provider_json_finish(root, ok);
}

/** @brief Append @p text to a growing system prompt joined by blank lines; returns 0 or -1 on OOM. */
static int llm_append_system(char **sys, size_t *len, const char *text) {
    size_t add = strlen(text);
    size_t sep = *len ? 2 : 0;
    char *grown = (char *)gv_realloc(*sys, *len + sep + add + 1);
    if (!grown) return -1;
    if (sep) memcpy(grown + *len, "\n\n", 2);
    memcpy(grown + *len + sep, text, add + 1);
    *sys = grown;
    *len += sep + add;
    return 0;
}

/** @brief Concatenate every "system" message (plus the JSON-mode instruction) into one prompt; *out NULL when none. */
static int llm_collect_system(const GV_LLMMessage *messages, size_t message_count,
                              const char *json_hint, char **out) {
    char *sys = NULL;
    size_t len = 0;
    for (size_t i = 0; i < message_count; i++) {
        if (strcmp(llm_role(&messages[i]), "system") == 0 &&
            llm_append_system(&sys, &len, llm_content(&messages[i])) != 0) {
            gv_free(sys);
            return -1;
        }
    }
    if (json_hint && llm_append_system(&sys, &len, json_hint) != 0) {
        gv_free(sys);
        return -1;
    }
    *out = sys;
    return 0;
}

/** @brief Build a Gemini generateContent body; system messages go to systemInstruction. */
static char *build_gemini_request(const GV_LLMConfig *config, const GV_LLMMessage *messages,
                                  size_t message_count, const char *response_format) {
    char *sys = NULL;
    if (llm_collect_system(messages, message_count, NULL, &sys) != 0) return NULL;
    GV_JsonValue *root = gv_json_object();
    if (!root) {
        gv_free(sys);
        return NULL;
    }
    int ok = 1;
    if (sys) {
        GV_JsonValue *si = gv_json_object();
        GV_JsonValue *parts = gv_json_array();
        GV_JsonValue *part = gv_json_object();
        if (!gv_provider_json_set(root, "systemInstruction", si)) {
            gv_json_free(parts);
            gv_json_free(part);
            ok = 0;
        } else if (!gv_provider_json_set(si, "parts", parts)) {
            gv_json_free(part);
            ok = 0;
        } else {
            ok = gv_provider_json_push(parts, part) && gv_provider_json_set(part, "text", gv_json_string(sys));
        }
        gv_free(sys);
    }
    GV_JsonValue *contents = ok ? gv_json_array() : NULL;
    ok = ok && gv_provider_json_set(root, "contents", contents);
    for (size_t i = 0; ok && i < message_count; i++) {
        const char *role = llm_role(&messages[i]);
        if (strcmp(role, "system") == 0) continue;
        GV_JsonValue *c = gv_json_object();
        if (!gv_provider_json_push(contents, c) ||
            !gv_provider_json_set(c, "role", gv_json_string(strcmp(role, "assistant") == 0 ? "model" : "user"))) {
            ok = 0;
            break;
        }
        GV_JsonValue *parts = gv_json_array();
        if (!gv_provider_json_set(c, "parts", parts)) {
            ok = 0;
            break;
        }
        GV_JsonValue *part = gv_json_object();
        ok = gv_provider_json_push(parts, part) &&
             gv_provider_json_set(part, "text", gv_json_string(llm_content(&messages[i])));
    }
    GV_JsonValue *gen = ok ? gv_json_object() : NULL;
    ok = ok && gv_provider_json_set(root, "generationConfig", gen) &&
         gv_provider_json_set(gen, "temperature", gv_json_number(llm_temperature(config)));
    if (ok && config->max_tokens > 0) {
        ok = gv_provider_json_set(gen, "maxOutputTokens", gv_json_number((double)config->max_tokens));
    }
    if (ok && llm_json_mode(response_format)) {
        ok = gv_provider_json_set(gen, "responseMimeType", gv_json_string("application/json"));
    }
    return gv_provider_json_finish(root, ok);
}

/** @brief Build an Anthropic Messages body; system messages go to the top-level "system" field. */
static char *build_anthropic_request(const GV_LLMConfig *config, const GV_LLMMessage *messages,
                                     size_t message_count, const char *response_format) {
    char *sys = NULL;
    if (llm_collect_system(messages, message_count,
                           llm_json_mode(response_format)
                               ? "Respond only with valid JSON. No markdown, no explanation."
                               : NULL,
                           &sys) != 0) {
        return NULL;
    }
    GV_JsonValue *root = gv_json_object();
    if (!root) {
        gv_free(sys);
        return NULL;
    }
    int ok = gv_provider_json_set(root, "model",
                                  gv_json_string(config->model ? config->model : "claude-3-haiku-20240307")) &&
             gv_provider_json_set(root, "max_tokens",
                                  gv_json_number((double)(config->max_tokens > 0 ? config->max_tokens : 4096)));
    if (ok && config->temperature > 0) {
        ok = gv_provider_json_set(root, "temperature",
                                  gv_json_number(config->temperature > 1.0 ? 1.0 : config->temperature));
    }
    if (ok && sys) ok = gv_provider_json_set(root, "system", gv_json_string(sys));
    gv_free(sys);
    GV_JsonValue *msgs = ok ? gv_json_array() : NULL;
    ok = ok && gv_provider_json_set(root, "messages", msgs);
    for (size_t i = 0; ok && i < message_count; i++) {
        const char *role = llm_role(&messages[i]);
        if (strcmp(role, "system") == 0) continue;
        GV_JsonValue *m = gv_json_object();
        ok = gv_provider_json_push(msgs, m) &&
             gv_provider_json_set(m, "role", gv_json_string(strcmp(role, "assistant") == 0 ? "assistant" : "user")) &&
             gv_provider_json_set(m, "content", gv_json_string(llm_content(&messages[i])));
    }
    return gv_provider_json_finish(root, ok);
}

/** @brief True when @p model is safe to splice into a URL path segment. */
static int llm_model_name_ok(const char *model) {
    if (model == NULL || *model == '\0') return 0;
    for (const char *p = model; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '-' || c == '_' || c == '.' || c == '/' || c == ':' || c == '@')) {
            return 0;
        }
    }
    return 1;
}

/** @brief Number at @p key of @p object, or 0 when either is absent or of another type. */
static double llm_num(const GV_JsonValue *object, const char *key) {
    double v = 0.0;
    gv_json_get_number(gv_json_object_get(object, key), &v);
    return v;
}

/** @brief Fill @p out with a copy of @p content and the finish flag, and clear its token counts; -1 when there is no content. */
static int llm_fill_response(GV_LLMResponse *out, const char *content, const GV_JsonValue *finish,
                             const char *finish_ok) {
    if (content == NULL) return -1;
    out->content = gv_dup_cstr(content);
    if (out->content == NULL) return -1;
    const char *reason = gv_json_get_string(finish);
    out->finish_reason = reason && strcmp(reason, finish_ok) == 0;
    out->input_tokens = 0;
    out->output_tokens = 0;
    out->cache_read_tokens = 0;
    out->cache_write_tokens = 0;
    out->token_count = 0;
    return 0;
}

/** @brief Token counts of a provider whose prompt count includes the cached tokens. */
static void llm_fill_usage(GV_LLMResponse *out, double prompt, double completion, double cached, double total) {
    if (cached > prompt) cached = prompt;
    out->cache_read_tokens = llm_tok(cached);
    out->input_tokens = llm_tok(prompt - cached);
    out->output_tokens = llm_tok(completion);
    out->token_count = llm_tok(total > 0.0 ? total : prompt + completion);
}

static int parse_openai_response(const GV_JsonValue *root, GV_LLMResponse *out) {
    if (llm_fill_response(out, gv_json_get_string_path(root, "choices.0.message.content"),
                          gv_json_get_path(root, "choices.0.finish_reason"), "stop") != 0) {
        return -1;
    }
    const GV_JsonValue *usage = gv_json_object_get(root, "usage");
    llm_fill_usage(out, llm_num(usage, "prompt_tokens"), llm_num(usage, "completion_tokens"),
                   llm_num(gv_json_object_get(usage, "prompt_tokens_details"), "cached_tokens"),
                   llm_num(usage, "total_tokens"));
    return 0;
}

static int parse_gemini_response(const GV_JsonValue *root, GV_LLMResponse *out) {
    if (llm_fill_response(out, gv_json_get_string_path(root, "candidates.0.content.parts.0.text"),
                          gv_json_get_path(root, "candidates.0.finishReason"), "STOP") != 0) {
        return -1;
    }
    const GV_JsonValue *usage = gv_json_object_get(root, "usageMetadata");
    llm_fill_usage(out, llm_num(usage, "promptTokenCount"), llm_num(usage, "candidatesTokenCount"),
                   llm_num(usage, "cachedContentTokenCount"), llm_num(usage, "totalTokenCount"));
    return 0;
}

static int parse_anthropic_response(const GV_JsonValue *root, GV_LLMResponse *out) {
    const GV_JsonValue *blocks = gv_json_object_get(root, "content");
    const char *text = NULL;
    for (size_t i = 0, n = gv_json_array_length(blocks); i < n; i++) {
        const GV_JsonValue *block = gv_json_array_get(blocks, i);
        const char *type = gv_json_get_string(gv_json_object_get(block, "type"));
        if (type && strcmp(type, "text") == 0) {
            text = gv_json_get_string(gv_json_object_get(block, "text"));
            break;
        }
    }
    if (llm_fill_response(out, text, gv_json_object_get(root, "stop_reason"), "end_turn") != 0) return -1;

    const GV_JsonValue *usage = gv_json_object_get(root, "usage");
    const GV_JsonValue *creation = gv_json_object_get(usage, "cache_creation");
    double input = llm_num(usage, "input_tokens");
    double output = llm_num(usage, "output_tokens");
    double cache_read = llm_num(usage, "cache_read_input_tokens");
    double write = llm_num(usage, "cache_creation_input_tokens");
    double write_5m = llm_num(creation, "ephemeral_5m_input_tokens");
    double write_1h = llm_num(creation, "ephemeral_1h_input_tokens");
    int split = write_5m > 0.0 || write_1h > 0.0;
    if (split) write = write_5m + write_1h;
    out->cache_write_5m_tokens = split ? llm_tok(write_5m) : 0;
    out->cache_write_1h_tokens = split ? llm_tok(write_1h) : 0;
    out->input_tokens = llm_tok(input);
    out->output_tokens = llm_tok(output);
    out->cache_read_tokens = llm_tok(cache_read);
    out->cache_write_tokens = llm_tok(write);
    out->token_count = llm_tok(input + output + cache_read + write);
    return 0;
}

GV_LLM *llm_create(const GV_LLMConfig *config) {
    if (config == NULL) {
        return NULL;
    }
    
    if (config->api_key == NULL) {
        return NULL;
    }
    
    if (!validate_api_key(config->api_key, config->provider)) {
        return NULL;
    }

    if (config->base_url != NULL && !validate_url(config->base_url)) {
        return NULL;
    }

    if (config->provider == GV_LLM_PROVIDER_CUSTOM && config->base_url == NULL) {
        return NULL;
    }

    GV_LLM *llm = (GV_LLM *)gv_alloc(sizeof(GV_LLM));
    if (llm == NULL) {
        return NULL;
    }

    memset(llm, 0, sizeof(GV_LLM));
    llm->config = *config;
    llm->config.api_key = NULL;
    llm->config.model = NULL;
    llm->config.base_url = NULL;
    llm->config.custom_prompt = NULL;
    if (pthread_mutex_init(&llm->error_mutex, NULL) != 0) {
        gv_free(llm);
        return NULL;
    }

    int ok = (llm->config.api_key = gv_dup_cstr(config->api_key)) != NULL;
    if (config->model) ok &= (llm->config.model = gv_dup_cstr(config->model)) != NULL;
    if (config->base_url) ok &= (llm->config.base_url = gv_dup_cstr(config->base_url)) != NULL;
    if (config->custom_prompt)
        ok &= (llm->config.custom_prompt = gv_dup_cstr(config->custom_prompt)) != NULL;

    if (!ok || !gv_http_available()) {
        llm_destroy(llm);
        return NULL;
    }
    return llm;
}

void llm_destroy(GV_LLM *llm) {
    if (llm == NULL) {
        return;
    }
    if (llm->config.api_key) {
        gv_secure_zero(llm->config.api_key, strlen(llm->config.api_key));
        gv_free(llm->config.api_key);
    }
    gv_free(llm->config.model);
    gv_free(llm->config.base_url);
    gv_free(llm->config.custom_prompt);
    pthread_mutex_destroy(&llm->error_mutex);
    gv_free(llm);
}

char *llm_build_request_json(const GV_LLMConfig *config, const GV_LLMMessage *messages,
                             size_t message_count, const char *response_format) {
    if (config == NULL || messages == NULL || message_count == 0) return NULL;
    switch (config->provider) {
        case GV_LLM_PROVIDER_ANTHROPIC:
            return build_anthropic_request(config, messages, message_count, response_format);
        case GV_LLM_PROVIDER_GOOGLE:
            return build_gemini_request(config, messages, message_count, response_format);
        case GV_LLM_PROVIDER_OPENAI:
        case GV_LLM_PROVIDER_CUSTOM:
            return build_openai_request(config, messages, message_count, response_format);
        default:
            return NULL;
    }
}

int llm_generate_response(GV_LLM *llm, const GV_LLMMessage *messages, size_t message_count,
                              const char *response_format, GV_LLMResponse *response) {
    if (llm == NULL) {
        return GV_LLM_ERROR_NULL_POINTER;
    }
    if (messages == NULL) {
        set_error(llm, "Messages array is NULL");
        return GV_LLM_ERROR_NULL_POINTER;
    }
    if (response == NULL) {
        set_error(llm, "Response pointer is NULL");
        return GV_LLM_ERROR_NULL_POINTER;
    }
    if (message_count == 0) {
        set_error(llm, "Message count is zero");
        return GV_LLM_ERROR_INVALID_CONFIG;
    }
    
    memset(response, 0, sizeof(GV_LLMResponse));

    char *request_json = NULL;
    const char *url = NULL;
    const char *auth_header = NULL;
    char url_buf[512];

    switch (llm->config.provider) {
        case GV_LLM_PROVIDER_OPENAI:
            request_json = build_openai_request(&llm->config, messages, message_count, response_format);
            url = llm->config.base_url ? llm->config.base_url : "https://api.openai.com/v1/chat/completions";
            auth_header = "Authorization: Bearer ";
            break;
            
        case GV_LLM_PROVIDER_ANTHROPIC:
            request_json = build_anthropic_request(&llm->config, messages, message_count, response_format);
            url = llm->config.base_url ? llm->config.base_url : "https://api.anthropic.com/v1/messages";
            auth_header = "x-api-key: ";
            break;
            
        case GV_LLM_PROVIDER_GOOGLE: {
            const char *model = llm->config.model ? llm->config.model : "gemini-2.5-flash";
            if (!llm->config.base_url && !llm_model_name_ok(model)) {
                set_error(llm, "Invalid Gemini model name");
                return GV_LLM_ERROR_INVALID_CONFIG;
            }
            if (llm->config.base_url) {
                url = llm->config.base_url;
            } else {
                snprintf(url_buf, sizeof(url_buf),
                        "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent",
                        model);
                url = url_buf;
            }
            request_json = build_gemini_request(&llm->config, messages, message_count, response_format);
            auth_header = "x-goog-api-key: ";
            break;
        }
            
        case GV_LLM_PROVIDER_CUSTOM:
            request_json = build_openai_request(&llm->config, messages, message_count, response_format);
            url = llm->config.base_url ? llm->config.base_url : "http://localhost:8000/v1/chat/completions";
            auth_header = "Authorization: Bearer ";
            break;
            
        default:
            set_error(llm, "Unknown provider type");
            return GV_LLM_ERROR_INVALID_CONFIG;
    }
    
    if (request_json == NULL) {
        set_error(llm, "Failed to build request JSON");
        return GV_LLM_ERROR_MEMORY_ALLOCATION;
    }
    
    if (llm->config.api_key == NULL) {
        gv_free(request_json);
        set_error(llm, "API key is NULL");
        return GV_LLM_ERROR_INVALID_API_KEY;
    }

    char auth_buf[1024];
    snprintf(auth_buf, sizeof(auth_buf), "%s%s", auth_header, llm->config.api_key);

    const char *headers[3];
    size_t num_headers = 0;
    headers[num_headers++] = "Content-Type: application/json";
    if (llm->config.provider == GV_LLM_PROVIDER_ANTHROPIC) {
        headers[num_headers++] = "anthropic-version: 2023-06-01";
    }
    headers[num_headers++] = auth_buf;

    GV_HttpRetryPolicy retry = gv_http_retry_policy_default();
    GV_ProviderReply reply;
    int post_rc = gv_provider_post_json(url, headers, num_headers, request_json,
                                        llm->config.timeout_seconds > 0
                                            ? llm->config.timeout_seconds : DEFAULT_TIMEOUT,
                                        MAX_RESPONSE_SIZE, &retry, &reply);
    gv_free(request_json);

    if (post_rc != 0) {
        int code;
        switch (reply.transport) {
            case GV_HTTP_OK:
                code = (reply.status == 401 || reply.status == 403)
                           ? GV_LLM_ERROR_INVALID_API_KEY : GV_LLM_ERROR_INVALID_RESPONSE;
                set_error(llm, "API error: %s", reply.error ? reply.error : "unknown");
                break;
            case GV_HTTP_ERR_TIMEOUT:
                code = GV_LLM_ERROR_TIMEOUT;
                set_error(llm, "Request timeout");
                break;
            case GV_HTTP_ERR_NO_CURL:
                code = GV_LLM_ERROR_CURL_INIT;
                set_error(llm, "CURL support not compiled in");
                break;
            case GV_HTTP_ERR_INIT:
                code = GV_LLM_ERROR_CURL_INIT;
                set_error(llm, "HTTP client initialization failed");
                break;
            case GV_HTTP_ERR_REQUEST:
                code = GV_LLM_ERROR_INVALID_URL;
                set_error(llm, "Request rejected: %s", reply.error ? reply.error : "bad URL or TLS");
                break;
            case GV_HTTP_ERR_MEMORY:
                code = GV_LLM_ERROR_RESPONSE_TOO_LARGE;
                set_error(llm, "Response exceeds maximum size (%d bytes)", MAX_RESPONSE_SIZE);
                break;
            default:
                code = GV_LLM_ERROR_NETWORK;
                set_error(llm, "Network error");
                break;
        }
        gv_provider_reply_free(&reply);
        return code;
    }

    GV_JsonValue *root = gv_json_parse(reply.body, NULL);
    gv_provider_reply_free(&reply);

    int parse_result = GV_LLM_ERROR_PARSE_FAILED;
    switch (llm->config.provider) {
        case GV_LLM_PROVIDER_OPENAI:
        case GV_LLM_PROVIDER_CUSTOM:
            parse_result = parse_openai_response(root, response);
            break;
        case GV_LLM_PROVIDER_ANTHROPIC:
            parse_result = parse_anthropic_response(root, response);
            break;
        case GV_LLM_PROVIDER_GOOGLE:
            parse_result = parse_gemini_response(root, response);
            break;
        default:
            set_error(llm, "Unsupported provider for parsing");
            break;
    }

    gv_json_free(root);

    if (parse_result != 0) {
        set_error(llm, "Failed to parse LLM response");
        return GV_LLM_ERROR_PARSE_FAILED;
    }

    if (response->content == NULL) {
        set_error(llm, "Response content is NULL");
        return GV_LLM_ERROR_INVALID_RESPONSE;
    }

    return GV_LLM_SUCCESS;
}

const char *llm_get_last_error(GV_LLM *llm) {
    if (llm == NULL) {
        return NULL;
    }
    pthread_mutex_lock(&llm->error_mutex);
    memcpy(llm_tls_error, llm->last_error, sizeof(llm_tls_error));
    pthread_mutex_unlock(&llm->error_mutex);
    return llm_tls_error[0] ? llm_tls_error : NULL;
}

const char *llm_error_string(int error_code) {
    switch (error_code) {
        case GV_LLM_SUCCESS:
            return "Success";
        case GV_LLM_ERROR_NULL_POINTER:
            return "Null pointer error";
        case GV_LLM_ERROR_INVALID_CONFIG:
            return "Invalid configuration";
        case GV_LLM_ERROR_INVALID_API_KEY:
            return "Invalid API key";
        case GV_LLM_ERROR_INVALID_URL:
            return "Invalid URL";
        case GV_LLM_ERROR_MEMORY_ALLOCATION:
            return "Memory allocation failed";
        case GV_LLM_ERROR_CURL_INIT:
            return "CURL initialization failed";
        case GV_LLM_ERROR_NETWORK:
            return "Network error";
        case GV_LLM_ERROR_TIMEOUT:
            return "Request timeout";
        case GV_LLM_ERROR_RESPONSE_TOO_LARGE:
            return "Response too large";
        case GV_LLM_ERROR_PARSE_FAILED:
            return "Failed to parse response";
        case GV_LLM_ERROR_INVALID_RESPONSE:
            return "Invalid response";
        case GV_LLM_ERROR_CUSTOM_URL_REQUIRED:
            return "Custom provider requires base_url";
        default:
            return "Unknown error";
    }
}

void llm_response_free(GV_LLMResponse *response) {
    if (response == NULL) {
        return;
    }
    gv_free(response->content);
    memset(response, 0, sizeof(GV_LLMResponse));
}

void llm_message_free(GV_LLMMessage *message) {
    if (message == NULL) {
        return;
    }
    gv_free(message->role);
    gv_free(message->content);
    memset(message, 0, sizeof(GV_LLMMessage));
}

void llm_messages_free(GV_LLMMessage *messages, size_t count) {
    if (messages == NULL) {
        return;
    }
    for (size_t i = 0; i < count; i++) {
        llm_message_free(&messages[i]);
    }
    gv_free(messages);
}

