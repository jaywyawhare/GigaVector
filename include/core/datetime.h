#ifndef GIGAVECTOR_GV_DATETIME_H
#define GIGAVECTOR_GV_DATETIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Days from 1970-01-01 to the proleptic Gregorian date @p y-@p m-@p d.
 * @return Signed day count.
 */
int64_t gv_days_from_civil(int64_t y, int m, int d);

/**
 * @brief Strictly parse an xs:dateTime (zone optional, UTC default) into a Unix epoch.
 * @param ts Timestamp text.
 * @return Seconds since the epoch, or 0 if malformed or not after the epoch.
 */
uint64_t gv_parse_xs_datetime(const char *ts);

#ifdef __cplusplus
}
#endif

#endif
