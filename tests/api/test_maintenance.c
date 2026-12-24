#include <stdio.h>

#include "api/maintenance.h"
#include "../test_tmp.h"

#ifdef _WIN32
#define nap() Sleep(50)
#else
#define nap() usleep(50000)
#endif

static int g_passes;

static void count_pass(void *ctx) {
    __atomic_add_fetch((int *)ctx, 1, __ATOMIC_RELAXED);
}

int main(void) {
    if (maintenance_start(0, count_pass, &g_passes) != NULL || maintenance_start(1, NULL, NULL) != NULL) {
        fprintf(stderr, "FAIL: a zero interval or no pass starts no thread\n");
        return 1;
    }
    maintenance_stop(NULL);

    GV_Maintenance *idle = maintenance_start(3600, count_pass, &g_passes);
    maintenance_stop(idle);
    if (idle == NULL || g_passes != 0) {
        fprintf(stderr, "FAIL: stopping early runs no pass\n");
        return 1;
    }

    GV_Maintenance *m = maintenance_start(1, count_pass, &g_passes);
    for (int i = 0; i < 200 && __atomic_load_n(&g_passes, __ATOMIC_RELAXED) < 2; i++) nap();
    maintenance_stop(m);
    int seen = g_passes;
    if (seen < 2) {
        fprintf(stderr, "FAIL: the pass repeats, ran %d\n", seen);
        return 1;
    }
    printf("maintenance: %d passes\n", seen);
    return 0;
}
