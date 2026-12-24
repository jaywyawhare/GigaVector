#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "core/numfmt.h"

#include <locale.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)

/** Process-wide "C" numeric locale, created once (lock-free publish). */
static _locale_t gv_c_locale(void) {
    static _locale_t s_c_locale_win;
    _locale_t l = __atomic_load_n(&s_c_locale_win, __ATOMIC_ACQUIRE);
    if (l) return l;
    _locale_t fresh = _create_locale(LC_NUMERIC, "C");
    _locale_t expected = NULL;
    if (!__atomic_compare_exchange_n(&s_c_locale_win, &expected, fresh, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE)) {
        _free_locale(fresh);
        return expected;
    }
    return fresh;
}

double gv_strtod_c(const char *s, char **end) { return _strtod_l(s, end, gv_c_locale()); }

float gv_strtof_c(const char *s, char **end) { return (float)_strtod_l(s, end, gv_c_locale()); }

int gv_vsnprintf_c(char *buf, size_t cap, const char *fmt, va_list ap) {
    return _vsnprintf_l(buf, cap, fmt, gv_c_locale(), ap);
}

#else

#if defined(__APPLE__)
#include <xlocale.h>
#endif

/** Process-wide "C" numeric locale, created once (lock-free publish). */
static locale_t gv_c_locale(void) {
    static locale_t s_c_locale;
    locale_t l = __atomic_load_n(&s_c_locale, __ATOMIC_ACQUIRE);
    if (l) return l;
    locale_t fresh = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!fresh) return (locale_t)0;
    locale_t expected = (locale_t)0;
    if (!__atomic_compare_exchange_n(&s_c_locale, &expected, fresh, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE)) {
        freelocale(fresh);
        return expected;
    }
    return fresh;
}

#if defined(__GLIBC__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || \
    defined(__OpenBSD__) || defined(__DragonFly__)
#define GV_HAVE_STRTOD_L 1
#endif

#ifdef GV_HAVE_STRTOD_L
/** @brief strtod() in the cached C locale via strtod_l, no per-call thread-locale switch. */
double gv_strtod_c(const char *s, char **end) {
    locale_t c = gv_c_locale();
    return c ? strtod_l(s, end, c) : strtod(s, end);
}

/** @brief strtof() in the cached C locale via strtof_l. */
float gv_strtof_c(const char *s, char **end) {
    locale_t c = gv_c_locale();
    return c ? strtof_l(s, end, c) : strtof(s, end);
}
#else
/** @brief strtod() under a temporary uselocale() switch to the C locale. */
double gv_strtod_c(const char *s, char **end) {
    locale_t c = gv_c_locale();
    locale_t old = c ? uselocale(c) : (locale_t)0;
    double v = strtod(s, end);
    if (c) uselocale(old);
    return v;
}

/** @brief strtof() under a temporary uselocale() switch to the C locale. */
float gv_strtof_c(const char *s, char **end) {
    locale_t c = gv_c_locale();
    locale_t old = c ? uselocale(c) : (locale_t)0;
    float v = strtof(s, end);
    if (c) uselocale(old);
    return v;
}
#endif

/** @brief vsnprintf() in the C locale. */
int gv_vsnprintf_c(char *buf, size_t cap, const char *fmt, va_list ap) {
    locale_t c = gv_c_locale();
#if defined(__APPLE__) || defined(__FreeBSD__)
    if (c) return vsnprintf_l(buf, cap, c, fmt, ap);
#endif
    locale_t old = c ? uselocale(c) : (locale_t)0;
    int n = vsnprintf(buf, cap, fmt, ap);
    if (c) uselocale(old);
    return n;
}

#endif

double gv_atof_c(const char *s) {
    return s ? gv_strtod_c(s, NULL) : 0.0;
}

int gv_snprintf_c(char *buf, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = gv_vsnprintf_c(buf, cap, fmt, ap);
    va_end(ap);
    return n;
}

int gv_fmt_double_c(char *buf, size_t cap, double v) {
    return gv_snprintf_c(buf, cap, "%.17g", v);
}

/** @brief Mark a whole number of @p n characters in @p buf as a float by adding ".0", as most languages print it. */
static int fmt_mark_float(char *buf, size_t cap, int n) {
    if (n <= 0 || (size_t)n + 2 >= cap || strspn(buf, "-0123456789") != (size_t)n) return n;
    memcpy(buf + n, ".0", 3);
    return n + 2;
}

int gv_fmt_double_short(char *buf, size_t cap, double v) {
    int n = 0;
    for (int digits = 15; digits <= 17; digits++) {
        n = gv_snprintf_c(buf, cap, "%.*g", digits, v);
        if (gv_strtod_c(buf, NULL) == v) break;
    }
    return fmt_mark_float(buf, cap, n);
}

int gv_fmt_float_short(char *buf, size_t cap, float v) {
    int n = 0;
    for (int digits = 6; digits <= 9; digits++) {
        n = gv_snprintf_c(buf, cap, "%.*g", digits, (double)v);
        if (gv_strtof_c(buf, NULL) == v) break;
    }
    return fmt_mark_float(buf, cap, n);
}
