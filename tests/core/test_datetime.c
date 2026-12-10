#include <stdio.h>
#include <stdint.h>
#include "core/datetime.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_valid_utc(void) {
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00Z") == 1710505800ULL, "Z suffix");
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00") == 1710505800ULL, "no zone is UTC");
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00.123456Z") == 1710505800ULL, "fraction");
    ASSERT(gv_parse_xs_datetime("2000-01-01T00:00:00Z") == 946684800ULL, "y2k");
    ASSERT(gv_parse_xs_datetime("2099-12-31T23:59:59Z") == 4102444799ULL, "far future");
    ASSERT(gv_parse_xs_datetime("1970-01-01T00:00:01Z") == 1ULL, "just after epoch");
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00Z\" Foo=\"x") == 1710505800ULL,
           "trailing XML ignored");
    return 0;
}

static int test_offsets(void) {
    ASSERT(gv_parse_xs_datetime("2024-03-15T18:00:00+05:30") == 1710505800ULL, "positive offset");
    ASSERT(gv_parse_xs_datetime("2024-03-15T07:30:00-05:00") == 1710505800ULL, "negative offset");
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00+24:00") == 0, "offset hour out of range");
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00+0530") == 0, "offset without colon");
    return 0;
}

static int test_calendar_ranges(void) {
    ASSERT(gv_parse_xs_datetime("2024-02-29T00:00:00Z") == 1709164800ULL, "leap day");
    ASSERT(gv_parse_xs_datetime("2023-02-29T00:00:00Z") == 0, "not a leap year");
    ASSERT(gv_parse_xs_datetime("2100-02-29T00:00:00Z") == 0, "century is not leap");
    ASSERT(gv_parse_xs_datetime("2024-13-01T00:00:00Z") == 0, "month 13");
    ASSERT(gv_parse_xs_datetime("2024-04-31T00:00:00Z") == 0, "april 31");
    ASSERT(gv_parse_xs_datetime("2024-01-01T24:00:00Z") == 0, "hour 24");
    ASSERT(gv_parse_xs_datetime("2024-01-01T00:60:00Z") == 0, "minute 60");
    return 0;
}

static int test_malformed(void) {
    ASSERT(gv_parse_xs_datetime(NULL) == 0, "NULL");
    ASSERT(gv_parse_xs_datetime("") == 0, "empty");
    ASSERT(gv_parse_xs_datetime("2024-03-15") == 0, "date only");
    ASSERT(gv_parse_xs_datetime("2024-3-15T12:30:00Z") == 0, "short month");
    ASSERT(gv_parse_xs_datetime("2024-03-15 12:30:00Z") == 0, "space separator");
    ASSERT(gv_parse_xs_datetime("2024-03-15T12:30:00.Z") == 0, "empty fraction");
    ASSERT(gv_parse_xs_datetime("1969-12-31T23:59:59Z") == 0, "before epoch");
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing valid_utc...",       test_valid_utc},
        {"Testing offsets...",         test_offsets},
        {"Testing calendar_ranges...", test_calendar_ranges},
        {"Testing malformed...",       test_malformed},
    };
    int n = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;
    for (int i = 0; i < n; i++) {
        printf("%s", tests[i].name);
        if (tests[i].fn() == 0) { printf(" OK\n"); passed++; }
        else { printf(" FAILED\n"); }
    }
    return passed == n ? 0 : 1;
}
