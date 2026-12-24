#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "core/numfmt.h"

#include <float.h>
#include <locale.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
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
    va_list again;
    va_copy(again, ap);
    int n = cap ? _vsnprintf_l(buf, cap, fmt, gv_c_locale(), ap) : -1;
    if (n < 0 || (size_t)n >= cap) {
        if (cap) buf[cap - 1] = '\0';
        n = _vscprintf_l(fmt, gv_c_locale(), again);
    }
    va_end(again);
    return n;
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

#define FMT_ROOM 32

#if defined(__SIZEOF_INT128__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
__extension__ typedef unsigned __int128 NumWide;

#define FIVE_MAX 27

#define RECIPROCAL(five, up) {(five) << (up), (uint64_t)(~(NumWide)0 / ((five) << (up))), (up)}

/** Powers of five shifted to 64 bits, the low half of floor((2^128 - 1) / power), and the shift. */
static const struct {
    uint64_t power, inverse;
    int up;
} FIVES[FIVE_MAX + 1] = {
    RECIPROCAL(UINT64_C(1), 63), RECIPROCAL(UINT64_C(5), 61), RECIPROCAL(UINT64_C(25), 59),
    RECIPROCAL(UINT64_C(125), 57), RECIPROCAL(UINT64_C(625), 54), RECIPROCAL(UINT64_C(3125), 52),
    RECIPROCAL(UINT64_C(15625), 50), RECIPROCAL(UINT64_C(78125), 47), RECIPROCAL(UINT64_C(390625), 45),
    RECIPROCAL(UINT64_C(1953125), 43), RECIPROCAL(UINT64_C(9765625), 40), RECIPROCAL(UINT64_C(48828125), 38),
    RECIPROCAL(UINT64_C(244140625), 36), RECIPROCAL(UINT64_C(1220703125), 33),
    RECIPROCAL(UINT64_C(6103515625), 31), RECIPROCAL(UINT64_C(30517578125), 29),
    RECIPROCAL(UINT64_C(152587890625), 26), RECIPROCAL(UINT64_C(762939453125), 24),
    RECIPROCAL(UINT64_C(3814697265625), 22), RECIPROCAL(UINT64_C(19073486328125), 19),
    RECIPROCAL(UINT64_C(95367431640625), 17), RECIPROCAL(UINT64_C(476837158203125), 15),
    RECIPROCAL(UINT64_C(2384185791015625), 12), RECIPROCAL(UINT64_C(11920928955078125), 10),
    RECIPROCAL(UINT64_C(59604644775390625), 8), RECIPROCAL(UINT64_C(298023223876953125), 5),
    RECIPROCAL(UINT64_C(1490116119384765625), 3), RECIPROCAL(UINT64_C(7450580596923828125), 1)};

static const uint64_t TEN[18] = {
    1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000,
    1000000000000, 10000000000000, 100000000000000, 1000000000000000, 10000000000000000, 100000000000000000};

/** @brief First @p digits (1 to 17) decimal digits of @p v > 0, rounded half to even, and the exponent of the first; 0 when out of range. */
static uint64_t decimal_digits(double v, int digits, int *exponent) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    uint64_t mantissa = (bits & ((UINT64_C(1) << 52) - 1)) | UINT64_C(1) << 52;
    int e2 = (int)(bits >> 52) - 1075;
    int x = (int)floor((double)((int64_t)bits - (INT64_C(1023) << 52)) * 0x1p-52 * 0.30102999566398120);
    for (;; x++) {
        int scale = digits - 1 - x;
        if (scale < 0 || scale > FIVE_MAX) return 0;
        NumWide n = (NumWide)mantissa * (FIVES[scale].power >> FIVES[scale].up);
        int shift = -(e2 + scale);
        uint64_t q = shift > 0 ? (uint64_t)(n >> shift) : (uint64_t)(n << -shift);
        if (q >= TEN[digits]) continue;
        if (shift > 0) {
            NumWide rest = n - ((NumWide)q << shift), half = (NumWide)1 << (shift - 1);
            q += rest > half || (rest == half && (q & 1));
        }
        *exponent = q == TEN[digits] ? x + 1 : x;
        return q == TEN[digits] ? TEN[digits - 1] : q;
    }
}

/** @brief The eight decimal digits of @p v as text, first digit in the lowest byte. */
static uint64_t eight_digits(uint32_t v) {
    uint64_t x = v / 10000 | (uint64_t)(v % 10000) << 32;
    uint64_t high = (x * 10486 >> 20) & UINT64_C(0x7f0000007f);
    x = high | (x - high * 100) << 16;
    high = (x * 103 >> 10) & UINT64_C(0x000f000f000f000f);
    return (high | (x - high * 10) << 8) + UINT64_C(0x3030303030303030);
}

/** @brief What "%.*g" prints for @p v, written to @p out (at least FMT_ROOM bytes); 0 when it is left to snprintf. */
static int fmt_general(char *out, double v, int digits) {
    double a = fabs(v);
    if (!(a >= 1e-10 && a < 1e17)) return 0;
    int x;
    uint64_t d = decimal_digits(a, digits, &x);
    if (d == 0 || x >= digits) return 0;
    char text[24] = {0};
    int n = digits, i = digits;
    for (; i >= 8; d /= 100000000) {
        uint64_t eight = eight_digits((uint32_t)(d % 100000000));
        memcpy(text + (i -= 8), &eight, 8);
    }
    for (; i > 0; d /= 10) text[--i] = (char)('0' + d % 10);
    while (n > 1 && text[n - 1] == '0') n--;
    char *p = out;
    *p = '-';
    p += v < 0;
    int whole = x < -4 ? 1 : x + 1;
    if (whole > 0) {
        memcpy(p, text, 24);
        p += whole;
        if (n > whole) {
            memcpy(p + 1, text + whole, 24 - (size_t)whole);
            *p = '.';
            p += 1 + n - whole;
        }
    } else {
        memcpy(p, "0.00000", 8);
        p += 2 - whole;
        memcpy(p, text, 24);
        p += n;
    }
    if (x < -4) {
        *p++ = 'e';
        *p++ = '-';
        *p++ = (char)('0' + -x / 10);
        *p++ = (char)('0' + -x % 10);
    }
    *p = '\0';
    return (int)(p - out);
}

/** @brief gv_decimal() for 0 <= q <= 27 and w > 0: a division by a stored reciprocal (Moller and Granlund). */
static double decimal_ratio(uint64_t w, int q) {
    int up = __builtin_clzll(w);
    uint64_t den = FIVES[q].power;
    NumWide num = (NumWide)(w << up) << 63;
    uint64_t high = (uint64_t)(num >> 64), low = (uint64_t)num;
    NumWide guess = (NumWide)FIVES[q].inverse * high + num;
    uint64_t quot = (uint64_t)(guess >> 64) + 1, rest = low - quot * den;
    if (rest > (uint64_t)guess) {
        quot--;
        rest += den;
    }
    if (rest >= den) {
        quot++;
        rest -= den;
    }
    quot |= rest != 0;
    uint64_t scale = (uint64_t)(1023 - 63 + FIVES[q].up - up - q) << 52;
    double power;
    memcpy(&power, &scale, sizeof(power));
    return (double)quot * power;
}

/** @brief Whether the eight characters loaded into @p x are all digits. */
static int all_digits(uint64_t x) {
    return ((x & UINT64_C(0xf0f0f0f0f0f0f0f0)) |
            ((x + UINT64_C(0x0606060606060606)) & UINT64_C(0xf0f0f0f0f0f0f0f0)) >> 4) == UINT64_C(0x3333333333333333);
}

const char *gv_scan_digits(const char *p, const char *end, uint64_t *w) {
    uint64_t x;
    while (end - p >= 8 && (memcpy(&x, p, 8), all_digits(x))) {
        x = (x & UINT64_C(0x0f0f0f0f0f0f0f0f)) * 2561 >> 8;
        x = (x & UINT64_C(0x00ff00ff00ff00ff)) * 6553601 >> 16;
        x = (x & UINT64_C(0x0000ffff0000ffff)) * UINT64_C(42949672960001) >> 32;
        *w = *w * 100000000 + x;
        p += 8;
    }
    for (; p < end && *p >= '0' && *p <= '9'; p++) *w = *w * 10 + (uint64_t)(*p - '0');
    return p;
}

int gv_decimal(uint64_t w, int q, double *out) {
    if (q < 0 || q > FIVE_MAX) return -1;
    *out = w ? decimal_ratio(w, q) : 0.0;
    return 0;
}
#else
static int fmt_general(char *out, double v, int digits) {
    (void)out;
    (void)v;
    (void)digits;
    return 0;
}

const char *gv_scan_digits(const char *p, const char *end, uint64_t *w) {
    for (; p < end && *p >= '0' && *p <= '9'; p++) *w = *w * 10 + (uint64_t)(*p - '0');
    return p;
}

int gv_decimal(uint64_t w, int q, double *out) {
    static const double tens[] = {1e0, 1e1, 1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                  1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
    if (FLT_EVAL_METHOD != 0 || q < 0 || q > 15 || w >= UINT64_C(1000000000000000)) return -1;
    *out = (double)w / tens[q];
    return 0;
}
#endif

/** @brief snprintf("%.*g") in the C locale. */
static int fmt_digits(char *buf, size_t cap, double v, int digits) {
    int n = cap >= FMT_ROOM ? fmt_general(buf, v, digits) : 0;
    return n ? n : gv_snprintf_c(buf, cap, "%.*g", digits, v);
}

int gv_fmt_double_c(char *buf, size_t cap, double v) {
    return fmt_digits(buf, cap, v, 17);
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
        n = fmt_digits(buf, cap, v, digits);
        if (gv_strtod_c(buf, NULL) == v) break;
    }
    return fmt_mark_float(buf, cap, n);
}

int gv_fmt_float_short(char *buf, size_t cap, float v) {
    int n = 0;
    for (int digits = 6; digits <= 9; digits++) {
        n = fmt_digits(buf, cap, (double)v, digits);
        if (gv_strtof_c(buf, NULL) == v) break;
    }
    return fmt_mark_float(buf, cap, n);
}
