#include <locale.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "core/compat.h"
#include "core/numfmt.h"

#define ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1; \
        } \
    } while (0)

/** Switch LC_NUMERIC to a locale with a ',' decimal point; returns 0 when none is installed. */
static int use_comma_locale(void) {
    static const char *const names[] = {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8",
                                        "fr_FR.utf8", "nl_NL.UTF-8", "German_Germany.1252"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (setlocale(LC_NUMERIC, names[i]) != NULL) {
            const struct lconv *lc = localeconv();
            if (lc && lc->decimal_point && strcmp(lc->decimal_point, ",") == 0) return 1;
        }
    }
    setlocale(LC_NUMERIC, "C");
    return 0;
}

static int check_c_locale_io(void) {
    char *end = NULL;
    double v = gv_strtod_c("1.5e3xyz", &end);
    ASSERT(fabs(v - 1500.0) < 1e-9, "strtod_c parses '.' decimal");
    ASSERT(end != NULL && strcmp(end, "xyz") == 0, "strtod_c end pointer");
    float f = gv_strtof_c("0.25", NULL);
    ASSERT(fabsf(f - 0.25f) < 1e-7f, "strtof_c parses '.' decimal");
    ASSERT(fabs(gv_atof_c("-2.75") + 2.75) < 1e-12, "atof_c");
    ASSERT(gv_atof_c(NULL) == 0.0, "atof_c(NULL)");

    char buf[64];
    gv_snprintf_c(buf, sizeof(buf), "%.2f|%g", 3.25, 0.5);
    ASSERT(strcmp(buf, "3.25|0.5") == 0, "snprintf_c prints '.' decimal");
    gv_fmt_double_c(buf, sizeof(buf), 0.1);
    ASSERT(strchr(buf, ',') == NULL && fabs(gv_strtod_c(buf, NULL) - 0.1) == 0.0,
           "fmt_double_c round-trips exactly");
    return 0;
}

static int test_numfmt(void) {
    if (check_c_locale_io() != 0) return -1;
    if (use_comma_locale()) {
        if (check_c_locale_io() != 0) return -1;
        char buf[32];
        snprintf(buf, sizeof(buf), "%.1f", 1.5);
        ASSERT(strcmp(buf, "1,5") == 0, "comma locale really active");
        setlocale(LC_NUMERIC, "C");
    } else {
        fprintf(stderr, "note: no comma-decimal locale installed; C-locale path only\n");
    }
    return 0;
}

/** @brief Next value of a xorshift sequence. */
static uint64_t next_random(uint64_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

/** @brief gv_fmt_double_c prints what snprintf does, and gv_decimal reads it as strtod does. */
static int check_exact(double v) {
    char want[64], got[64];
    snprintf(want, sizeof(want), "%.17g", v);
    ASSERT(gv_fmt_double_c(got, sizeof(got), v) == (int)strlen(want) && strcmp(got, want) == 0, want);
    if (fabs(v) >= 100.0) return 0;
    snprintf(want, sizeof(want), "%.17f", fabs(v));
    const char *dot = strchr(want, '.'), *end = want + strlen(want);
    uint64_t w = 0;
    ASSERT(gv_scan_digits(want, end, &w) == dot && gv_scan_digits(dot + 1, end, &w) == end, "digits end at the dot");
    double back = 0.0, exact = strtod(want, NULL);
    if (gv_decimal(w, (int)(end - dot - 1), &back) != 0) return 0;
    ASSERT(memcmp(&back, &exact, sizeof(back)) == 0, want);
    return 0;
}

static int test_exact_decimals(void) {
    static const double edges[] = {0.0, -0.0, 1.0, -1.0, 0.1, 0.5, 1e-4, 9.9999999999999991e-05, 1e-5, 1e-10,
        9.9999999999999994e-11, 1e15, 1e16, 9999999999999998.0, 99999999999999984.0, 1e17, 1e22, 1e300, 5e-324,
        9007199254740991.0, 9007199254740993.0, 0.99999999999999989, 1.0000000000000002, 123456789012345680.0};
    uint64_t state = 88172645463325252u;
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++) if (check_exact(edges[i]) != 0) return -1;
    for (int i = 0; i < 200000; i++) {
        uint64_t r = next_random(&state), exponent = 1023 - 40 + next_random(&state) % 100;
        uint64_t bits = (r & 0x800fffffffffffffu) | exponent << 52;
        double v;
        memcpy(&v, &bits, sizeof(v));
        if (check_exact(v) != 0 || check_exact((double)(float)v) != 0) return -1;
        if (check_exact((double)(int64_t)(r % 2000000) / 1000.0) != 0) return -1;
    }
    double out;
    ASSERT(gv_decimal(1, -1, &out) != 0 && gv_decimal(1, 28, &out) != 0, "other powers are refused");
    char small[4];
    ASSERT(gv_fmt_double_c(small, sizeof(small), 0.125) == 5 && strcmp(small, "0.1") == 0, "a short buffer is cut");
    return 0;
}

static int test_cpu_count(void) {
    long n = gv_get_cpu_count();
    ASSERT(n >= 1, "cpu count >= 1");
    ASSERT(gv_get_cpu_count() == n, "cpu count is stable (cached)");
#if !defined(_WIN32) && defined(_SC_NPROCESSORS_ONLN)
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    ASSERT(online < 1 || n <= online, "cpu count never exceeds online CPUs");
#endif
    return 0;
}

int main(void) {
    if (test_numfmt() != 0) return 1;
    if (test_exact_decimals() != 0) return 1;
    if (test_cpu_count() != 0) return 1;
    fprintf(stderr, "OK: numfmt/cpu-count tests passed\n");
    return 0;
}
