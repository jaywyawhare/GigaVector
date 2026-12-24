#ifndef GIGAVECTOR_CORE_LOG_H
#define GIGAVECTOR_CORE_LOG_H

/**
 * @file log.h
 * @brief Failure logging hook, safe to use from any thread.
 *
 * Without a hook, gv_log_emit() only records errors for gv_last_error(); GV_LOG_STDERR (any value) also prints them.
 * The level is GV_LOG_ERROR unless GV_LOG_LEVEL (0-3) says otherwise.
 */

#include <stdarg.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Severity levels, ordered most- to least-severe. */
enum {
    GV_LOG_ERROR = 0,
    GV_LOG_WARN = 1,
    GV_LOG_INFO = 2,
    GV_LOG_DEBUG = 3
};

/**
 * Logging hook. Receives the already-formatted message.
 *
 * @param level One of the GV_LOG_* level constants.
 * @param file  Source file the log originated from (__FILE__).
 * @param line  Source line the log originated from (__LINE__).
 * @param msg   Formatted, NUL-terminated message (bounded length).
 * @param ctx   Opaque context registered alongside the hook.
 */
typedef void (*GV_LogHook)(int level, const char *file, int line,
                           const char *msg, void *ctx);

/**
 * Install (or clear, with hook == NULL) the global logging hook. Thread-safe.
 * The ctx pointer is passed back verbatim to every hook invocation.
 */
void gv_log_set_hook(GV_LogHook hook, void *ctx);

/**
 * Set the maximum level that will be emitted. Messages with a numerically
 * larger level (less severe) than max_level are suppressed. Thread-safe.
 */
void gv_log_set_level(int max_level);

/**
 * Format (printf-style) and emit a log record. Without a hook, or when the level is
 * suppressed, only errors are kept (gv_last_error). Formats into a bounded stack buffer via vsnprintf;
 * callers need not worry about buffer management. Thread-safe.
 */
void gv_log_emit(int level, const char *file, int line, const char *fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 4, 5)))
#endif
    ;

/**
 * @brief Error messages this thread logged since gv_last_error_clear(), oldest first and joined by "; ".
 *
 * Kept whether or not a hook is installed, so a failed db_open() can say why. Never NULL; "" when
 * there were none. Valid until the thread's next error or clear.
 */
const char *gv_last_error(void);

/** @brief Forget this thread's error messages; db_open() and its variants start with this. */
void gv_last_error_clear(void);

/** Convenience macros capturing the call site automatically. */
#define GV_LOG_ERROR(fmt, ...) \
    gv_log_emit(GV_LOG_ERROR, __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define GV_LOG_WARN(fmt, ...) \
    gv_log_emit(GV_LOG_WARN, __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define GV_LOG_INFO(fmt, ...) \
    gv_log_emit(GV_LOG_INFO, __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define GV_LOG_DEBUG(fmt, ...) \
    gv_log_emit(GV_LOG_DEBUG, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_CORE_LOG_H */
