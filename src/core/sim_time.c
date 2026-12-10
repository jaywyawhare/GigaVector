/**
 * @file sim_time.c
 * @brief Injectable virtual clock for deterministic simulation testing.
 */

#include "core/sim_time.h"

#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#endif

static int g_time_mode = GV_TIME_WALL;
static uint64_t g_sim_sec = 1700000000ULL;
static uint64_t g_sim_ms = 1700000000000ULL;

void gv_sim_time_set_mode(GV_TimeMode mode) {
    __atomic_store_n(&g_time_mode, (int)mode, __ATOMIC_RELAXED);
}

GV_TimeMode gv_sim_time_get_mode(void) {
    return (GV_TimeMode)__atomic_load_n(&g_time_mode, __ATOMIC_RELAXED);
}

void gv_sim_time_reset(uint64_t start_sec) {
    __atomic_store_n(&g_sim_ms, start_sec * 1000ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_sim_sec, start_sec, __ATOMIC_RELAXED);
}

void gv_sim_time_advance_sec(uint64_t delta_sec) {
    __atomic_add_fetch(&g_sim_ms, delta_sec * 1000ULL, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_sim_sec, delta_sec, __ATOMIC_RELAXED);
}

void gv_sim_time_advance_ms(uint64_t delta_ms) {
    uint64_t ms = __atomic_add_fetch(&g_sim_ms, delta_ms, __ATOMIC_RELAXED);
    __atomic_store_n(&g_sim_sec, ms / 1000ULL, __ATOMIC_RELAXED);
}

uint64_t gv_time_now_sec(void) {
    if (gv_sim_time_get_mode() == GV_TIME_SIM) {
        return __atomic_load_n(&g_sim_sec, __ATOMIC_RELAXED);
    }
    return (uint64_t)time(NULL);
}

uint64_t gv_time_now_ms(void) {
    if (gv_sim_time_get_mode() == GV_TIME_SIM) {
        return __atomic_load_n(&g_sim_ms, __ATOMIC_RELAXED);
    }
    return (uint64_t)time(NULL) * 1000ULL;
}

void gv_time_sleep_ms(uint32_t ms) {
    if (gv_sim_time_get_mode() == GV_TIME_SIM) {
        gv_sim_time_advance_ms(ms);
        return;
    }
#ifndef _WIN32
    if (ms > 0) {
        usleep((useconds_t)ms * 1000U);
    }
#endif
}
