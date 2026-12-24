/**
 * @file rest_step.h
 * @brief One-line request/answer checks for the REST route tests.
 */
#ifndef GV_TESTS_REST_STEP_H
#define GV_TESTS_REST_STEP_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/rest_handlers.h"
#include "core/memory.h"

static int g_failed;

/** @brief Send "METHOD /path[?query]" and return the answer. */
__attribute__((unused)) static GV_HttpResponse *rest_send(const GV_HandlerContext *ctx, const char *line, const char *body) {
    static const struct { const char *name; GV_HttpMethod m; } methods[] = {
        {"GET ", GV_HTTP_GET}, {"POST ", GV_HTTP_POST}, {"PUT ", GV_HTTP_PUT}, {"DELETE ", GV_HTTP_DELETE},
    };
    GV_HttpRequest r;
    memset(&r, 0, sizeof(r));
    for (size_t i = 0; i < 4; i++) {
        size_t n = strlen(methods[i].name);
        if (strncmp(line, methods[i].name, n) != 0) continue;
        r.method = methods[i].m;
        r.url = line + n;
    }
    const char *q = r.url ? strchr(r.url, '?') : NULL;
    r.query_string = q ? q + 1 : NULL;
    r.body = body;
    r.body_length = body ? strlen(body) : 0;
    return rest_route(ctx, &r);
}

/** @brief Check status and that the body holds @p want (or lacks it, when it starts with '!'). */
__attribute__((unused)) static void rest_check(const GV_HandlerContext *ctx, int at, const char *line, const char *body, int status,
                       const char *want) {
    GV_HttpResponse *resp = rest_send(ctx, line, body);
    const char *got = resp && resp->body ? resp->body : "(none)";
    int ok = resp && (int)resp->status == status;
    if (ok && want) ok = want[0] == '!' ? strstr(got, want + 1) == NULL : strstr(got, want) != NULL;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "line %d: %s %.200s\n  want %d %s\n  got  %d %.400s\n", at, line, body ? body : "", status,
                want ? want : "", resp ? (int)resp->status : 0, got);
    }
    rest_response_free(resp);
}

#define STEP(ctx, line, body, status, want) rest_check((ctx), __LINE__, (line), (body), (status), (want))
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            g_failed++;                                                    \
            fprintf(stderr, "line %d: %s\n", __LINE__, #cond);             \
        }                                                                  \
    } while (0)

/** @brief Run a named test function and report it. */
static void rest_run(const char *name, void (*fn)(void)) {
    int before = g_failed;
    fn();
    printf("  %-4s %s\n", g_failed == before ? "OK" : "FAIL", name);
}
#define RUN(fn) rest_run(#fn, fn)

#endif
