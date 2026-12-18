/**
 * @file provider_http.c
 * @brief JSON-over-HTTP transport shared by the LLM and embedding providers.
 */

#include "multimodal/provider_http.h"
#include "core/memory.h"
#include "core/utils.h"
#include "features/json.h"

#include <stdio.h>
#include <string.h>

/** Return a gv_alloc'd copy of the message held by an "error" JSON value. */
static char *provider_error_from_value(const GV_JsonValue *err) {
    if (!err || gv_json_is_null(err)) return NULL;
    if (gv_json_is_string(err)) return gv_dup_cstr(gv_json_get_string(err));
    if (gv_json_is_object(err)) {
        const char *msg = gv_json_get_string(gv_json_object_get(err, "message"));
        if (!msg) msg = gv_json_get_string(gv_json_object_get(err, "type"));
        if (!msg) msg = gv_json_get_string(gv_json_object_get(err, "status"));
        return gv_dup_cstr(msg ? msg : "unspecified provider error");
    }
    if (gv_json_is_bool(err)) {
        bool b = false;
        gv_json_get_bool(err, &b);
        return b ? gv_dup_cstr("unspecified provider error") : NULL;
    }
    return gv_dup_cstr("unspecified provider error");
}

/** Parse an error message out of @p body; @p lenient also accepts top-level "message"/"detail". */
static char *provider_extract(const char *body, int lenient) {
    if (!body || !*body) return NULL;
    GV_JsonError jerr;
    GV_JsonValue *root = gv_json_parse(body, &jerr);
    if (!root) return NULL;
    const GV_JsonValue *obj = root;
    if (gv_json_is_array(root) && gv_json_array_length(root) > 0)
        obj = gv_json_array_get(root, 0);
    char *msg = NULL;
    if (obj && gv_json_is_object(obj)) {
        msg = provider_error_from_value(gv_json_object_get(obj, "error"));
        if (!msg && lenient) {
            const char *m = gv_json_get_string(gv_json_object_get(obj, "message"));
            if (!m) m = gv_json_get_string(gv_json_object_get(obj, "detail"));
            if (m) msg = gv_dup_cstr(m);
        }
    }
    gv_json_free(root);
    return msg;
}

char *gv_provider_error_message(const char *body) {
    return provider_extract(body, 0);
}

/** Format "HTTP <status>: <message>" (or a transport description) into a gv_alloc'd string. */
static char *provider_describe(const GV_ProviderReply *r, const char *body) {
    char buf[512];
    if (r->transport != GV_HTTP_OK) {
        const char *what = "network error";
        switch (r->transport) {
            case GV_HTTP_ERR_TIMEOUT: what = "request timeout"; break;
            case GV_HTTP_ERR_NO_CURL: what = "compiled without libcurl"; break;
            case GV_HTTP_ERR_MEMORY:  what = "response too large or out of memory"; break;
            case GV_HTTP_ERR_BADARG:  what = "invalid request"; break;
            case GV_HTTP_ERR_INIT:    what = "HTTP client initialization failed"; break;
            case GV_HTTP_ERR_REQUEST: what = "request rejected (bad URL, protocol or TLS verification)"; break;
            default: break;
        }
        snprintf(buf, sizeof(buf), "%s", what);
        return gv_dup_cstr(buf);
    }
    char *msg = provider_extract(body, 1);
    if (msg) {
        snprintf(buf, sizeof(buf), "HTTP %ld: %s", r->status, msg);
        gv_free(msg);
    } else {
        snprintf(buf, sizeof(buf), "HTTP %ld", r->status);
    }
    return gv_dup_cstr(buf);
}

int gv_provider_post_json(const char *url, const char *const *headers, size_t num_headers,
                          const char *body, int timeout_seconds, size_t max_response_bytes,
                          const GV_HttpRetryPolicy *policy, GV_ProviderReply *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!url || !body) {
        out->transport = GV_HTTP_ERR_BADARG;
        out->error = gv_dup_cstr("invalid request");
        return -1;
    }
    GV_HttpRequest req = {
        .method = GV_HTTP_POST,
        .url = url,
        .headers = headers,
        .num_headers = num_headers,
        .body = body,
        .body_len = strlen(body),
        .timeout_ms = (long)(timeout_seconds > 0 ? timeout_seconds : 30) * 1000L,
        .verify_tls = 1,
        .max_response_bytes = max_response_bytes,
    };
    GV_HttpResponse resp;
    out->transport = gv_http_perform_retry(&req, &resp, policy);
    out->status = resp.status;
    int ok = out->transport == GV_HTTP_OK && resp.status >= 200 && resp.status < 300;
    if (ok) {
        char *msg = gv_provider_error_message(resp.body);
        if (msg) {
            char buf[512];
            snprintf(buf, sizeof(buf), "HTTP %ld: %s", resp.status, msg);
            gv_free(msg);
            out->error = gv_dup_cstr(buf);
            gv_free(resp.body);
            return -1;
        }
        out->body = resp.body;
        out->body_len = resp.body_len;
        return 0;
    }
    out->error = provider_describe(out, resp.body);
    gv_free(resp.body);
    return -1;
}

void gv_provider_reply_free(GV_ProviderReply *reply) {
    if (!reply) return;
    gv_free(reply->body);
    gv_free(reply->error);
    reply->body = NULL;
    reply->error = NULL;
}

int gv_provider_json_set(GV_JsonValue *o, const char *k, GV_JsonValue *v) {
    if (!v) return 0;
    if (gv_json_object_set(o, k, v) != GV_JSON_OK) { gv_json_free(v); return 0; }
    return 1;
}

int gv_provider_json_push(GV_JsonValue *a, GV_JsonValue *v) {
    if (!v) return 0;
    if (gv_json_array_push(a, v) != GV_JSON_OK) { gv_json_free(v); return 0; }
    return 1;
}

char *gv_provider_json_finish(GV_JsonValue *root, int ok) {
    char *out = ok ? gv_json_stringify(root, false) : NULL;
    gv_json_free(root);
    return out;
}
