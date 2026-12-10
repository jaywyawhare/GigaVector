#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "storage/database.h"

#define ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1; \
        } \
    } while (0)

static int test_db_alloc_tracked(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open");

    size_t n0 = db->memory_pool.live_allocs;
    size_t b0 = db->memory_pool.live_bytes;
    void *a = gv_db_alloc(db, 64);
    ASSERT(a != NULL, "alloc a");
    ASSERT(db->memory_pool.live_allocs == n0 + 1, "track a");
    ASSERT(db->memory_pool.live_bytes >= b0 + 64, "bytes a");
    void *b = gv_db_calloc(db, 4, 8);
    ASSERT(b != NULL, "alloc b");
    ASSERT(db->memory_pool.live_allocs == n0 + 2, "track b");

    gv_db_free(db, a);
    ASSERT(db->memory_pool.live_allocs == n0 + 1, "gv_free a");
    gv_db_free(db, b);
    ASSERT(db->memory_pool.live_allocs == n0, "gv_free b");
    ASSERT(db->memory_pool.live_bytes == b0, "bytes back to baseline");

    db_close(db);
    return 0;
}

static int test_db_realloc_accounting(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open");
    size_t n0 = db->memory_pool.live_allocs;
    size_t b0 = db->memory_pool.live_bytes;

    unsigned char *p = (unsigned char *)gv_db_realloc(db, NULL, 32);
    ASSERT(p != NULL, "realloc(NULL) allocates");
    ASSERT(db->memory_pool.live_allocs == n0 + 1, "realloc(NULL) tracked");
    for (int i = 0; i < 32; i++) p[i] = (unsigned char)i;
    for (size_t sz = 64; sz <= (1u << 21); sz *= 4) {
        unsigned char *q = (unsigned char *)gv_db_realloc(db, p, sz);
        ASSERT(q != NULL, "grow");
        for (int i = 0; i < 32; i++) ASSERT(q[i] == (unsigned char)i, "content kept");
        p = q;
        ASSERT(db->memory_pool.live_allocs == n0 + 1, "still one block");
        ASSERT(db->memory_pool.live_bytes >= b0 + sz, "bytes follow growth");
    }
    gv_db_free(db, p);
    ASSERT(db->memory_pool.live_allocs == n0, "freed");
    ASSERT(db->memory_pool.live_bytes == b0, "bytes back to baseline");

    db_close(db);
    return 0;
}

static int test_db_alloc_limit(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open");

    GV_ResourceLimits limits = {0};
    limits.max_memory_bytes = 32;
    ASSERT(db_set_resource_limits(db, &limits) == 0, "set limits");

    void *big = gv_db_alloc(db, 64);
    ASSERT(big == NULL, "alloc over limit fails");

    db_close(db);
    return 0;
}

int main(void) {
    struct {
        const char *name;
        int (*fn)(void);
    } tests[] = {
        {"test_db_alloc_tracked", test_db_alloc_tracked},
        {"test_db_realloc_accounting", test_db_realloc_accounting},
        {"test_db_alloc_limit", test_db_alloc_limit},
    };

    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        fprintf(stderr, "RUN %s\n", tests[i].name);
        if (tests[i].fn() != 0) {
            return 1;
        }
    }
    fprintf(stderr, "OK: memory tests passed\n");
    return 0;
}
