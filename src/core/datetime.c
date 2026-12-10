/**
 * @file datetime.c
 * @brief Strict xs:dateTime parsing with pure UTC calendar arithmetic.
 */
#include "core/datetime.h"

/** Read exactly @p n ASCII digits at *p into *out and advance past them; 0 on success. */
static int read_digits(const char **p, int n, int *out) {
    int v = 0;
    for (int i = 0; i < n; i++) {
        char c = (*p)[i];
        if (c < '0' || c > '9') return -1;
        v = v * 10 + (c - '0');
    }
    *p += n;
    *out = v;
    return 0;
}

int64_t gv_days_from_civil(int64_t y, int m, int d) {
    y -= m <= 2;
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    int64_t yoe = y - era * 400;
    int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

uint64_t gv_parse_xs_datetime(const char *ts) {
    static const int mdays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int year, month, day, hour, min, sec;
    const char *p = ts;
    if (!p || read_digits(&p, 4, &year) || *p++ != '-' || read_digits(&p, 2, &month) ||
        *p++ != '-' || read_digits(&p, 2, &day) || *p++ != 'T' ||
        read_digits(&p, 2, &hour) || *p++ != ':' || read_digits(&p, 2, &min) ||
        *p++ != ':' || read_digits(&p, 2, &sec)) {
        return 0;
    }
    if (*p == '.') {
        p++;
        if (*p < '0' || *p > '9') return 0;
        while (*p >= '0' && *p <= '9') p++;
    }
    int64_t offset = 0;
    if (*p == '+' || *p == '-') {
        int sign = (*p++ == '-') ? -1 : 1;
        int oh, om;
        if (read_digits(&p, 2, &oh) || *p++ != ':' || read_digits(&p, 2, &om) ||
            oh > 23 || om > 59) {
            return 0;
        }
        offset = sign * (int64_t)(oh * 3600 + om * 60);
    }

    int leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    if (month < 1 || month > 12 || day < 1 ||
        day > mdays[month - 1] + (month == 2 && leap) ||
        hour > 23 || min > 59 || sec > 60) {
        return 0;
    }

    int64_t t = gv_days_from_civil(year, month, day) * 86400 + hour * 3600 + min * 60 + sec - offset;
    return t > 0 ? (uint64_t)t : 0;
}
