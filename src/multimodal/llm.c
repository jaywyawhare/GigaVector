#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <stdarg.h>
#include "core/utils.h"
#include "core/http_client.h"
#include "core/numfmt.h"
#include "multimodal/provider_http.h"

#include "multimodal/llm.h"
#include "features/json.h"

#define MAX_RESPONSE_SIZE (1024 * 1024)  // 1MB max response
#define DEFAULT_TIMEOUT 30
#define MAX_ERROR_MESSAGE 512

// Define struct before helper functions that use it
struct GV_LLM {
    GV_LLMConfig config;
    char *last_error;   // Last error message
};

static void set_error(struct GV_LLM *llm, const char *format, ...) {
    if (llm == NULL) return;
    if (llm->last_error) {
        gv_free(llm->last_error);
    }
    llm->last_error = (char *)gv_alloc(MAX_ERROR_MESSAGE);
    if (llm->last_error == NULL) return;
    
    va_list args;
    va_start(args, format);
    vsnprintf(llm->last_error, MAX_ERROR_MESSAGE, format, args);
    va_end(args);
}

static int validate_api_key(const char *api_key, GV_LLMProvider provider) {
    if (api_key == NULL || strlen(api_key) < 10) {
        return 0;
    }
    
    switch (provider) {
        case GV_LLM_PROVIDER_OPENAI:
            // OpenAI keys start with "sk-"
            return (strncmp(api_key, "sk-", 3) == 0);
        case GV_LLM_PROVIDER_ANTHROPIC:
            // Anthropic keys start with "sk-ant-"
            return (strncmp(api_key, "sk-ant-", 7) == 0);
        case GV_LLM_PROVIDER_GOOGLE:
            // Google API keys are typically 39+ characters and may start with AIza
            return (strlen(api_key) >= 20);
        case GV_LLM_PROVIDER_CUSTOM:
        default:
            // For custom providers, just check minimum length
            return (strlen(api_key) >= 10);
    }
}

static int validate_url(const char *url) {
    if (url == NULL) return 0;
    // Basic URL validation: must start with http:// or https://
    return (strncmp(url, "http://", 7) == 0 || strncmp(url, "https://", 8) == 0);
}

static size_t json_escape_size(const char *str) {
    size_t size = 0;
    for (const char *p = str; *p; p++) {
        switch (*p) {
            case '"': case '\\': case '\n': case '\r': case '\t': case '\b': case '\f':
                size += 2;  // Escaped: \x
                break;
            default:
                if ((unsigned char)*p < 0x20) {
                    size += 6;  // Unicode escape: \uXXXX
                } else {
                    size += 1;
                }
                break;
        }
    }
    return size;
}


static char *build_openai_request(const GV_LLMConfig *config, const GV_LLMMessage *messages, 
                                   size_t message_count, const char *response_format) {
    size_t total_size = 256;  // Base JSON structure
    const char *model = config->model ? config->model : "gpt-4o-mini";
    total_size += strlen(model);
    
    for (size_t i = 0; i < message_count; i++) {
        total_size += 32;  // Role and structure
        const char *role = messages[i].role ? messages[i].role : "user";
        total_size += strlen(role);
        const char *content = messages[i].content ? messages[i].content : "";
        total_size += json_escape_size(content);  // Escaped content size
    }
    
    total_size += 128;  // Temperature, max_tokens, etc.
    if (response_format && strcmp(response_format, "json_object") == 0) {
        total_size += 50;
    }
    
    char *json = (char *)gv_alloc(total_size);
    if (json == NULL) return NULL;
    
    size_t pos = 0;
    int written = snprintf(json + pos, total_size - pos, "{\"model\":\"%s\",\"messages\":[", model);
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;
    
    for (size_t i = 0; i < message_count; i++) {
        if (i > 0) {
            if (pos >= total_size - 1) {
                gv_free(json);
                return NULL;
            }
            json[pos++] = ',';
            json[pos] = '\0';
        }
        const char *role = messages[i].role ? messages[i].role : "user";
        written = snprintf(json + pos, total_size - pos, "{\"role\":\"%s\",\"content\":\"", role);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
        
        const char *content = messages[i].content ? messages[i].content : "";
        size_t content_escaped_size = json_escape_size(content);
        char *escaped = (char *)gv_alloc(content_escaped_size + 1);
        if (escaped == NULL) {
            gv_free(json);
            return NULL;
        }
        gv_json_escape(escaped, content_escaped_size + 1, content);
        written = snprintf(json + pos, total_size - pos, "%s", escaped);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(escaped);
            gv_free(json);
            return NULL;
        }
        pos += written;
        gv_free(escaped);
        
        written = snprintf(json + pos, total_size - pos, "\"}");
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }
    
    char temp_str[32];
    gv_snprintf_c(temp_str, sizeof(temp_str), "%.2f", config->temperature > 0 ? config->temperature : 0.7);
    written = snprintf(json + pos, total_size - pos, "],\"temperature\":%s", temp_str);
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;
    
    if (response_format && strcmp(response_format, "json_object") == 0) {
        written = snprintf(json + pos, total_size - pos, ",\"response_format\":{\"type\":\"json_object\"}");
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }
    
    if (config->max_tokens > 0) {
        written = snprintf(json + pos, total_size - pos, ",\"max_tokens\":%d", config->max_tokens);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }
    
    written = snprintf(json + pos, total_size - pos, "}");
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    return json;
}

static char *build_gemini_request(const GV_LLMConfig *config, const GV_LLMMessage *messages,
                                  size_t message_count, const char *response_format) {
    // Gemini API format: {"contents": [{"parts": [{"text": "..."}]}]}
    size_t total_size = 256;  // Base JSON structure

    for (size_t i = 0; i < message_count; i++) {
        total_size += 64;  // Structure overhead
        const char *content = messages[i].content ? messages[i].content : "";
        total_size += json_escape_size(content);
    }
    
    total_size += 128;  // Generation config
    
    char *json = (char *)gv_alloc(total_size);
    if (json == NULL) return NULL;
    
    size_t pos = 0;
    int written = snprintf(json + pos, total_size - pos, "{\"contents\":[");
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;
    
    for (size_t i = 0; i < message_count; i++) {
        if (i > 0) {
            if (pos >= total_size - 1) {
                gv_free(json);
                return NULL;
            }
            json[pos++] = ',';
            json[pos] = '\0';
        }
        
        const char *role = messages[i].role ? messages[i].role : "user";
        // Gemini uses "user" or "model" roles
        const char *gemini_role = (strcmp(role, "assistant") == 0) ? "model" : "user";
        
        written = snprintf(json + pos, total_size - pos, "{\"role\":\"%s\",\"parts\":[{\"text\":\"", gemini_role);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
        
        const char *content = messages[i].content ? messages[i].content : "";
        size_t content_escaped_size = json_escape_size(content);
        char *escaped = (char *)gv_alloc(content_escaped_size + 1);
        if (escaped == NULL) {
            gv_free(json);
            return NULL;
        }
        gv_json_escape(escaped, content_escaped_size + 1, content);
        written = snprintf(json + pos, total_size - pos, "%s", escaped);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(escaped);
            gv_free(json);
            return NULL;
        }
        pos += written;
        gv_free(escaped);
        
        written = snprintf(json + pos, total_size - pos, "\"}]}");
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }
    
    written = snprintf(json + pos, total_size - pos, "]");
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;

    char temp_str[32];
    gv_snprintf_c(temp_str, sizeof(temp_str), "%.2f", config->temperature > 0 ? config->temperature : 0.7);
    written = snprintf(json + pos, total_size - pos, ",\"generationConfig\":{\"temperature\":%s", temp_str);
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;
    
    if (config->max_tokens > 0) {
        written = snprintf(json + pos, total_size - pos, ",\"maxOutputTokens\":%d", config->max_tokens);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }

    if (response_format && strcmp(response_format, "json_object") == 0) {
        written = snprintf(json + pos, total_size - pos,
                           ",\"responseMimeType\":\"application/json\"");
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }

    written = snprintf(json + pos, total_size - pos, "}}");
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    return json;
}

static char *build_anthropic_request(const GV_LLMConfig *config, const GV_LLMMessage *messages,
                                     size_t message_count, const char *response_format) {
    size_t total_size = 256;  // Base JSON structure
    const char *model = config->model ? config->model : "claude-3-haiku-20240307";
    total_size += strlen(model);
    
    for (size_t i = 0; i < message_count; i++) {
        total_size += 32;  // Role and structure
        const char *role = messages[i].role ? messages[i].role : "user";
        total_size += strlen(role);
        const char *content = messages[i].content ? messages[i].content : "";
        total_size += json_escape_size(content);  // Escaped content size
    }
    
    total_size += 64;  // max_tokens
    total_size += 128; // response_format system prompt

    char *json = (char *)gv_alloc(total_size);
    if (json == NULL) return NULL;

    size_t pos = 0;
    int written = snprintf(json + pos, total_size - pos, "{\"model\":\"%s\",\"max_tokens\":%d",
                    model, config->max_tokens > 0 ? config->max_tokens : 4096);
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;

    /* Anthropic uses a top-level "system" field for JSON mode instruction */
    if (response_format && strcmp(response_format, "json_object") == 0) {
        written = snprintf(json + pos, total_size - pos,
                           ",\"system\":\"Respond only with valid JSON. No markdown, no explanation.\"");
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }

    written = snprintf(json + pos, total_size - pos, ",\"messages\":[");
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    pos += written;
    
    for (size_t i = 0; i < message_count; i++) {
        if (i > 0) {
            if (pos >= total_size - 1) {
                gv_free(json);
                return NULL;
            }
            json[pos++] = ',';
            json[pos] = '\0';
        }
        const char *role = messages[i].role ? messages[i].role : "user";
        written = snprintf(json + pos, total_size - pos, "{\"role\":\"%s\",\"content\":\"", role);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
        
        const char *content = messages[i].content ? messages[i].content : "";
        size_t content_escaped_size = json_escape_size(content);
        char *escaped = (char *)gv_alloc(content_escaped_size + 1);
        if (escaped == NULL) {
            gv_free(json);
            return NULL;
        }
        gv_json_escape(escaped, content_escaped_size + 1, content);
        written = snprintf(json + pos, total_size - pos, "%s", escaped);
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(escaped);
            gv_free(json);
            return NULL;
        }
        pos += written;
        gv_free(escaped);
        
        written = snprintf(json + pos, total_size - pos, "\"}");
        if (written < 0 || (size_t)written >= total_size - pos) {
            gv_free(json);
            return NULL;
        }
        pos += written;
    }
    
    written = snprintf(json + pos, total_size - pos, "]}");
    if (written < 0 || (size_t)written >= total_size - pos) {
        gv_free(json);
        return NULL;
    }
    return json;
}

static int parse_openai_response(const char *response_json, GV_LLMResponse *out) {
    GV_JsonError err;
    GV_JsonValue *root = gv_json_parse(response_json, &err);
    if (root == NULL) {
        return -1;
    }

    // OpenAI format: {"choices": [{"message": {"content": "..."}}]}
    // Navigate to choices[0].message.content
    const char *content = gv_json_get_string_path(root, "choices.0.message.content");
    if (content == NULL) {
        gv_json_free(root);
        return -1;
    }

    out->content = gv_dup_cstr(content);
    if (out->content == NULL) {
        gv_json_free(root);
        return -1;
    }

    out->finish_reason = 0;
    GV_JsonValue *finish = gv_json_get_path(root, "choices.0.finish_reason");
    if (finish && gv_json_is_string(finish)) {
        const char *reason = gv_json_get_string(finish);
        if (reason && strcmp(reason, "stop") == 0) {
            out->finish_reason = 1;
        }
    }

    out->input_tokens = 0;
    out->output_tokens = 0;
    out->cache_read_tokens = 0;
    out->cache_write_tokens = 0;
    out->token_count = 0;
    GV_JsonValue *usage = gv_json_object_get(root, "usage");
    if (usage && gv_json_is_object(usage)) {
        double prompt_tokens = 0.0;
        double completion_tokens = 0.0;
        double cached_tokens = 0.0;
        double total_tokens = 0.0;
        GV_JsonValue *prompt = gv_json_object_get(usage, "prompt_tokens");
        GV_JsonValue *completion = gv_json_object_get(usage, "completion_tokens");
        GV_JsonValue *total = gv_json_object_get(usage, "total_tokens");
        GV_JsonValue *details = gv_json_object_get(usage, "prompt_tokens_details");
        if (prompt && gv_json_is_number(prompt)) {
            gv_json_get_number(prompt, &prompt_tokens);
        }
        if (completion && gv_json_is_number(completion)) {
            gv_json_get_number(completion, &completion_tokens);
        }
        if (total && gv_json_is_number(total)) {
            gv_json_get_number(total, &total_tokens);
        }
        if (details && gv_json_is_object(details)) {
            GV_JsonValue *cached = gv_json_object_get(details, "cached_tokens");
            if (cached && gv_json_is_number(cached)) {
                gv_json_get_number(cached, &cached_tokens);
            }
        }
        if (cached_tokens > prompt_tokens) cached_tokens = prompt_tokens;
        out->cache_read_tokens = (int)cached_tokens;
        out->input_tokens = (int)(prompt_tokens - cached_tokens);
        out->output_tokens = (int)completion_tokens;
        if (total_tokens > 0.0) {
            out->token_count = (int)total_tokens;
        } else {
            out->token_count = (int)(prompt_tokens + completion_tokens);
        }
    }

    gv_json_free(root);
    return 0;
}

static int parse_gemini_response(const char *response_json, GV_LLMResponse *out) {
    GV_JsonError err;
    GV_JsonValue *root = gv_json_parse(response_json, &err);
    if (root == NULL) {
        return -1;
    }

    // Gemini format: {"candidates": [{"content": {"parts": [{"text": "..."}]}}]}
    // Navigate to candidates[0].content.parts[0].text
    const char *content = gv_json_get_string_path(root, "candidates.0.content.parts.0.text");
    if (content == NULL) {
        gv_json_free(root);
        return -1;
    }

    out->content = gv_dup_cstr(content);
    if (out->content == NULL) {
        gv_json_free(root);
        return -1;
    }

    out->finish_reason = 0;
    GV_JsonValue *finish = gv_json_get_path(root, "candidates.0.finishReason");
    if (finish && gv_json_is_string(finish)) {
        const char *reason = gv_json_get_string(finish);
        if (reason && strcmp(reason, "STOP") == 0) {
            out->finish_reason = 1;
        }
    }

    out->input_tokens = 0;
    out->output_tokens = 0;
    out->cache_read_tokens = 0;
    out->cache_write_tokens = 0;
    out->token_count = 0;
    GV_JsonValue *usage = gv_json_object_get(root, "usageMetadata");
    if (usage && gv_json_is_object(usage)) {
        double prompt_tokens = 0.0;
        double completion_tokens = 0.0;
        double cached_tokens = 0.0;
        double total_tokens = 0.0;
        GV_JsonValue *prompt = gv_json_object_get(usage, "promptTokenCount");
        GV_JsonValue *completion = gv_json_object_get(usage, "candidatesTokenCount");
        GV_JsonValue *total = gv_json_object_get(usage, "totalTokenCount");
        GV_JsonValue *cached = gv_json_object_get(usage, "cachedContentTokenCount");
        if (prompt && gv_json_is_number(prompt)) {
            gv_json_get_number(prompt, &prompt_tokens);
        }
        if (completion && gv_json_is_number(completion)) {
            gv_json_get_number(completion, &completion_tokens);
        }
        if (total && gv_json_is_number(total)) {
            gv_json_get_number(total, &total_tokens);
        }
        if (cached && gv_json_is_number(cached)) {
            gv_json_get_number(cached, &cached_tokens);
        }
        if (cached_tokens > prompt_tokens) cached_tokens = prompt_tokens;
        out->cache_read_tokens = (int)cached_tokens;
        out->input_tokens = (int)(prompt_tokens - cached_tokens);
        out->output_tokens = (int)completion_tokens;
        if (total_tokens > 0.0) {
            out->token_count = (int)total_tokens;
        } else {
            out->token_count = (int)(prompt_tokens + completion_tokens);
        }
    }

    gv_json_free(root);
    return 0;
}

static int parse_anthropic_response(const char *response_json, GV_LLMResponse *out) {
    GV_JsonError err;
    GV_JsonValue *root = gv_json_parse(response_json, &err);
    if (root == NULL) {
        return -1;
    }

    // Anthropic format: {"content": [{"type": "text", "text": "..."}]}
    // Navigate to content[0].text
    GV_JsonValue *content_array = gv_json_object_get(root, "content");
    if (content_array == NULL || !gv_json_is_array(content_array)) {
        gv_json_free(root);
        return -1;
    }

    // Find first text block in the content array
    const char *text_content = NULL;
    size_t array_len = gv_json_array_length(content_array);
    for (size_t i = 0; i < array_len; i++) {
        GV_JsonValue *block = gv_json_array_get(content_array, i);
        if (block && gv_json_is_object(block)) {
            GV_JsonValue *type_val = gv_json_object_get(block, "type");
            if (type_val && gv_json_is_string(type_val)) {
                const char *type = gv_json_get_string(type_val);
                if (type && strcmp(type, "text") == 0) {
                    text_content = gv_json_get_string(gv_json_object_get(block, "text"));
                    break;
                }
            }
        }
    }

    if (text_content == NULL) {
        gv_json_free(root);
        return -1;
    }

    out->content = gv_dup_cstr(text_content);
    if (out->content == NULL) {
        gv_json_free(root);
        return -1;
    }

    out->finish_reason = 0;
    GV_JsonValue *stop_reason = gv_json_object_get(root, "stop_reason");
    if (stop_reason && gv_json_is_string(stop_reason)) {
        const char *reason = gv_json_get_string(stop_reason);
        if (reason && strcmp(reason, "end_turn") == 0) {
            out->finish_reason = 1;
        }
    }

    out->input_tokens = 0;
    out->output_tokens = 0;
    out->cache_read_tokens = 0;
    out->cache_write_tokens = 0;
    out->cache_write_5m_tokens = 0;
    out->cache_write_1h_tokens = 0;
    out->token_count = 0;
    GV_JsonValue *usage = gv_json_object_get(root, "usage");
    if (usage && gv_json_is_object(usage)) {
        double input_tokens = 0.0;
        double output_tokens = 0.0;
        double cache_read = 0.0;
        double cache_write = 0.0;
        double cache_write_5m = 0.0;
        double cache_write_1h = 0.0;
        GV_JsonValue *input = gv_json_object_get(usage, "input_tokens");
        GV_JsonValue *output = gv_json_object_get(usage, "output_tokens");
        GV_JsonValue *cache_read_val = gv_json_object_get(usage, "cache_read_input_tokens");
        GV_JsonValue *cache_write_val = gv_json_object_get(usage, "cache_creation_input_tokens");
        GV_JsonValue *cache_creation = gv_json_object_get(usage, "cache_creation");
        if (input && gv_json_is_number(input)) {
            gv_json_get_number(input, &input_tokens);
        }
        if (output && gv_json_is_number(output)) {
            gv_json_get_number(output, &output_tokens);
        }
        if (cache_read_val && gv_json_is_number(cache_read_val)) {
            gv_json_get_number(cache_read_val, &cache_read);
        }
        if (cache_write_val && gv_json_is_number(cache_write_val)) {
            gv_json_get_number(cache_write_val, &cache_write);
        }
        if (cache_creation && gv_json_is_object(cache_creation)) {
            GV_JsonValue *ephemeral_5m =
                gv_json_object_get(cache_creation, "ephemeral_5m_input_tokens");
            GV_JsonValue *ephemeral_1h =
                gv_json_object_get(cache_creation, "ephemeral_1h_input_tokens");
            if (ephemeral_5m && gv_json_is_number(ephemeral_5m)) {
                gv_json_get_number(ephemeral_5m, &cache_write_5m);
            }
            if (ephemeral_1h && gv_json_is_number(ephemeral_1h)) {
                gv_json_get_number(ephemeral_1h, &cache_write_1h);
            }
        }
        out->input_tokens = (int)input_tokens;
        out->output_tokens = (int)output_tokens;
        out->cache_read_tokens = (int)cache_read;
        if (cache_write_5m > 0.0 || cache_write_1h > 0.0) {
            out->cache_write_5m_tokens = (int)cache_write_5m;
            out->cache_write_1h_tokens = (int)cache_write_1h;
            out->cache_write_tokens = (int)(cache_write_5m + cache_write_1h);
        } else {
            out->cache_write_tokens = (int)cache_write;
        }
        out->token_count = (int)(input_tokens + output_tokens + cache_read
                               + (cache_write_5m > 0.0 || cache_write_1h > 0.0
                                  ? cache_write_5m + cache_write_1h
                                  : cache_write));
    }

    gv_json_free(root);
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

    // Custom provider requires base_url
    if (config->provider == GV_LLM_PROVIDER_CUSTOM && config->base_url == NULL) {
        return NULL;
    }

    GV_LLM *llm = (GV_LLM *)gv_alloc(sizeof(GV_LLM));
    if (llm == NULL) {
        return NULL;
    }

    memset(llm, 0, sizeof(GV_LLM));
    llm->config = *config;
    llm->last_error = NULL;

    if (config->api_key) {
        llm->config.api_key = gv_dup_cstr(config->api_key);
        if (llm->config.api_key == NULL) {
            gv_free(llm);
            return NULL;
        }
    }
    if (config->model) {
        llm->config.model = gv_dup_cstr(config->model);
        if (llm->config.model == NULL) {
            gv_free(llm->config.api_key);
            gv_free(llm);
            return NULL;
        }
    }
    if (config->base_url) {
        llm->config.base_url = gv_dup_cstr(config->base_url);
        if (llm->config.base_url == NULL) {
            gv_free(llm->config.api_key);
            gv_free(llm->config.model);
            gv_free(llm);
            return NULL;
        }
    }
    if (config->custom_prompt) {
        llm->config.custom_prompt = gv_dup_cstr(config->custom_prompt);
        if (llm->config.custom_prompt == NULL) {
            gv_free(llm->config.api_key);
            gv_free(llm->config.model);
            gv_free(llm->config.base_url);
            gv_free(llm);
            return NULL;
        }
    }

    /* No HTTP transport means the service can never issue a request. */
    if (!gv_http_available()) {
        gv_free(llm->config.api_key);
        gv_free(llm->config.model);
        gv_free(llm->config.base_url);
        gv_free(llm->config.custom_prompt);
        gv_free(llm->last_error);
        gv_free(llm);
        return NULL;
    }

    return llm;
}

void llm_destroy(GV_LLM *llm) {
    if (llm == NULL) {
        return;
    }

    // Securely clear API key from memory
    if (llm->config.api_key) {
        gv_secure_zero(llm->config.api_key, strlen(llm->config.api_key));
        gv_free(llm->config.api_key);
    }
    
    gv_free(llm->config.model);
    gv_free(llm->config.base_url);
    gv_free(llm->config.custom_prompt);
    gv_free(llm->last_error);
    gv_free(llm);
}

int llm_generate_response(GV_LLM *llm, const GV_LLMMessage *messages, size_t message_count,
                              const char *response_format, GV_LLMResponse *response) {
    /* response_format: "json_object" for JSON mode (supported by all providers) */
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
            // Google Gemini API
            const char *model = llm->config.model ? llm->config.model : "gemini-2.5-flash";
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
            // Custom providers default to OpenAI-compatible endpoint
            // For custom, try OpenAI format first (most common)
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

    char auth_buf[1024];  // Increased size for longer API keys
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

    GV_HttpResponse resp = { .status = reply.status, .body = reply.body,
                             .body_len = reply.body_len, .retry_after_ms = -1 };
    reply.body = NULL;
    gv_provider_reply_free(&reply);

    int parse_result = GV_LLM_ERROR_PARSE_FAILED;
    switch (llm->config.provider) {
        case GV_LLM_PROVIDER_OPENAI:
        case GV_LLM_PROVIDER_CUSTOM:
            // OpenAI and custom providers use OpenAI-compatible format
            parse_result = parse_openai_response(resp.body, response);
            break;
        case GV_LLM_PROVIDER_ANTHROPIC:
            parse_result = parse_anthropic_response(resp.body, response);
            break;
        case GV_LLM_PROVIDER_GOOGLE:
            parse_result = parse_gemini_response(resp.body, response);
            break;
        default:
            set_error(llm, "Unsupported provider for parsing");
            break;
    }

    gv_free(resp.body);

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
    return llm->last_error;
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

