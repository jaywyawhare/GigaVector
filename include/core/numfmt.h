#ifndef GV_NUMFMT_H
#define GV_NUMFMT_H

#include <stdarg.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** strtod() in the C locale. */
double gv_strtod_c(const char *s, char **end);

/** strtof() in the C locale. */
float gv_strtof_c(const char *s, char **end);

/** atof() in the C locale (0.0 when @p s is NULL or not a number). */
double gv_atof_c(const char *s);

/** snprintf() in the C locale; same return contract as snprintf. */
int gv_snprintf_c(char *buf, size_t cap, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

/** vsnprintf() in the C locale. */
int gv_vsnprintf_c(char *buf, size_t cap, const char *fmt, va_list ap);

/** Format @p v with round-trip precision ("%.17g") in the C locale; returns snprintf's result. */
int gv_fmt_double_c(char *buf, size_t cap, double v);

#ifdef __cplusplus
}
#endif

#endif
