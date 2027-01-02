/**
 * @file maintenance.h
 * @brief Background thread that runs one periodic maintenance pass for a server.
 */
#ifndef GIGAVECTOR_GV_MAINTENANCE_H
#define GIGAVECTOR_GV_MAINTENANCE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Maintenance GV_Maintenance;

/** @brief Call @p pass(ctx) every @p interval_sec seconds on a new thread; NULL on failure or a zero interval. */
GV_Maintenance *maintenance_start(size_t interval_sec, void (*pass)(void *ctx), void *ctx);

/** @brief Have the thread call @p task(ctx) once as soon as it is free, without moving the next pass (NULL-safe). */
void maintenance_run_soon(GV_Maintenance *m, void (*task)(void *ctx));

/** @brief Stop the thread, waiting for a running pass, and free it (NULL-safe). */
void maintenance_stop(GV_Maintenance *m);

#ifdef __cplusplus
}
#endif

#endif
