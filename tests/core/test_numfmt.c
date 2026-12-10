#include <locale.h>
#include <math.h>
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
    if (test_cpu_count() != 0) return 1;
    fprintf(stderr, "OK: numfmt/cpu-count tests passed\n");
    return 0;
}
