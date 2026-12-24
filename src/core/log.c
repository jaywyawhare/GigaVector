/**
 * @file log.c
 * @brief Failure logging hook; one mutex guards the hook and the level.
 */

#include "core/log.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local char tl_error[512];

const char *gv_last_error(void) {
    return tl_error;
}

void gv_last_error_clear(void) {
    tl_error[0] = '\0';
}

/** @brief Append @p msg to this thread's error text, whole or not at all once something is there. */
static void last_error_add(const char *msg) {
    size_t have = strlen(tl_error), room = sizeof(tl_error) - have;
    if (have == 0) snprintf(tl_error, sizeof(tl_error), "%s", msg);
    else if (strlen(msg) + 2 < room) snprintf(tl_error + have, room, "; %s", msg);
}

static pthread_mutex_t g_log_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_log_once = PTHREAD_ONCE_INIT;

static GV_LogHook g_hook = NULL;
static void *g_ctx = NULL;
static int g_max_level = GV_LOG_ERROR;

static const char *level_name(int level) {
    switch (level) {
        case GV_LOG_ERROR: return "ERROR";
        case GV_LOG_WARN:  return "WARN";
        case GV_LOG_INFO:  return "INFO";
        case GV_LOG_DEBUG: return "DEBUG";
        default:           return "?";
    }
}

static void gv_log_stderr_sink(int level, const char *file, int line,
                               const char *msg, void *ctx) {
    (void)ctx;
    fprintf(stderr, "[gv][%s] %s:%d: %s\n", level_name(level),
            file ? file : "?", line, msg ? msg : "");
    fflush(stderr);
}

static void gv_log_init_once(void) {
    int level = GV_LOG_ERROR;
    const char *lvl_env = getenv("GV_LOG_LEVEL");
    if (lvl_env != NULL && lvl_env[0] != '\0') {
        char *end = NULL;
        long v = strtol(lvl_env, &end, 10);
        if (end != lvl_env && v >= GV_LOG_ERROR && v <= GV_LOG_DEBUG) {
            level = (int)v;
        }
    }

    GV_LogHook hook = NULL;
    const char *stderr_env = getenv("GV_LOG_STDERR");
    if (stderr_env != NULL) {
        hook = gv_log_stderr_sink;
    }

    pthread_mutex_lock(&g_log_mutex);
    g_max_level = level;
    if (hook != NULL) {
        g_hook = hook;
        g_ctx = NULL;
    }
    pthread_mutex_unlock(&g_log_mutex);
}

void gv_log_set_hook(GV_LogHook hook, void *ctx) {
    pthread_once(&g_log_once, gv_log_init_once);
    pthread_mutex_lock(&g_log_mutex);
    g_hook = hook;
    g_ctx = ctx;
    pthread_mutex_unlock(&g_log_mutex);
}

void gv_log_set_level(int max_level) {
    pthread_once(&g_log_once, gv_log_init_once);
    if (max_level < GV_LOG_ERROR) {
        max_level = GV_LOG_ERROR;
    } else if (max_level > GV_LOG_DEBUG) {
        max_level = GV_LOG_DEBUG;
    }
    pthread_mutex_lock(&g_log_mutex);
    g_max_level = max_level;
    pthread_mutex_unlock(&g_log_mutex);
}

void gv_log_emit(int level, const char *file, int line, const char *fmt, ...) {
    pthread_once(&g_log_once, gv_log_init_once);

    pthread_mutex_lock(&g_log_mutex);
    GV_LogHook hook = g_hook;
    void *ctx = g_ctx;
    int max_level = g_max_level;
    pthread_mutex_unlock(&g_log_mutex);

    int wanted = hook != NULL && level <= max_level;
    if (!wanted && level != GV_LOG_ERROR) return;

    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    const char *safe_fmt = fmt != NULL ? fmt : "";
    int n = vsnprintf(buf, sizeof(buf), safe_fmt, ap);
    va_end(ap);
    if (n < 0) {
        buf[0] = '\0';
    }

    if (level == GV_LOG_ERROR) last_error_add(buf);
    if (wanted) hook(level, file, line, buf, ctx);
}
