#ifndef GV_NUMFMT_H
#define GV_NUMFMT_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** strtod() in the C locale. */
double gv_strtod_c(const char *s, char **end);

/** strtof() in the C locale. */
float gv_strtof_c(const char *s, char **end);

/** atof() in the C locale (0.0 when @p s is NULL or not a number). */
double gv_atof_c(const char *s);

/** Append the digits at @p p to @p w (modulo 2^64) and return the first character after them, at most @p end. */
const char *gv_scan_digits(const char *p, const char *end, uint64_t *w);

/** The double nearest to @p w / 10^@p q; 0, or -1 when this range is left to strtod(). */
int gv_decimal(uint64_t w, int q, double *out);

/** snprintf() in the C locale; same return contract as snprintf. */
int gv_snprintf_c(char *buf, size_t cap, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

/** vsnprintf() in the C locale. */
int gv_vsnprintf_c(char *buf, size_t cap, const char *fmt, va_list ap);

/** Format @p v with round-trip precision ("%.17g") in the C locale; returns snprintf's result. */
int gv_fmt_double_c(char *buf, size_t cap, double v);

/** Format @p v with the fewest significant digits (15 to 17) that read back unchanged; whole numbers end in ".0". */
int gv_fmt_double_short(char *buf, size_t cap, double v);

/** Format @p v with the fewest significant digits (6 to 9) that read back as the same float; whole numbers end in ".0". */
int gv_fmt_float_short(char *buf, size_t cap, float v);

#ifdef __cplusplus
}
#endif

#endif
