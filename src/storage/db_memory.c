#include <stdint.h>
#include <string.h>

#include "core/memory.h"
#include "core/tcalloc.h"
#include "storage/database.h"

/** Atomically subtract @p v from @p ctr, saturating at zero. */
static void db_mem_sub_sat(size_t *ctr, size_t v) {
    size_t cur = __atomic_load_n(ctr, __ATOMIC_RELAXED);
    size_t next;
    do {
        next = cur > v ? cur - v : 0;
    } while (!__atomic_compare_exchange_n(ctr, &cur, next, 1, __ATOMIC_RELAXED,
                                          __ATOMIC_RELAXED));
}

/** Apply byte and block-count deltas to @p db's pool counters. */
static void db_mem_account(GV_Database *db, size_t add_bytes, size_t sub_bytes,
                           size_t add_allocs, size_t sub_allocs) {
    GV_Memory *m = &db->memory_pool;
    if (add_bytes) __atomic_add_fetch(&m->live_bytes, add_bytes, __ATOMIC_RELAXED);
    if (sub_bytes) db_mem_sub_sat(&m->live_bytes, sub_bytes);
    if (add_allocs) __atomic_add_fetch(&m->live_allocs, add_allocs, __ATOMIC_RELAXED);
    if (sub_allocs) db_mem_sub_sat(&m->live_allocs, sub_allocs);
}

void *gv_db_alloc(GV_Database *db, size_t size) {
    if (db == NULL || size == 0) {
        return NULL;
    }
    if (db_check_resource_limits(db, 0, size) != 0) {
        return NULL;
    }
    void *ptr = gv_alloc(size);
    if (ptr != NULL) {
        db_mem_account(db, gv_tc_usable_size(ptr), 0, 1, 0);
    }
    return ptr;
}

void *gv_db_calloc(GV_Database *db, size_t nmemb, size_t size) {
    if (db == NULL || nmemb == 0 || size == 0) {
        return NULL;
    }
    if (nmemb > SIZE_MAX / size) {
        return NULL;
    }
    if (db_check_resource_limits(db, 0, nmemb * size) != 0) {
        return NULL;
    }
    void *ptr = gv_calloc(nmemb, size);
    if (ptr != NULL) {
        db_mem_account(db, gv_tc_usable_size(ptr), 0, 1, 0);
    }
    return ptr;
}

void gv_db_free(GV_Database *db, void *ptr) {
    if (ptr == NULL) {
        return;
    }
    if (db != NULL) {
        db_mem_account(db, 0, gv_tc_usable_size(ptr), 0, 1);
    }
    gv_free(ptr);
}

void *gv_db_realloc(GV_Database *db, void *ptr, size_t size) {
    if (db == NULL || size == 0) {
        return NULL;
    }
    size_t old = gv_tc_usable_size(ptr);
    if (size > old && db_check_resource_limits(db, 0, size - old) != 0) {
        return NULL;
    }
    void *next = gv_realloc(ptr, size);
    if (next == NULL) {
        return NULL;
    }
    db_mem_account(db, gv_tc_usable_size(next), old, ptr == NULL ? 1 : 0, 0);
    return next;
}

void *gv_pool_alloc(GV_Database *db, size_t size) {
    return db != NULL ? gv_db_alloc(db, size) : gv_alloc(size);
}

void *gv_pool_calloc(GV_Database *db, size_t nmemb, size_t size) {
    return db != NULL ? gv_db_calloc(db, nmemb, size) : gv_calloc(nmemb, size);
}

void *gv_pool_realloc(GV_Database *db, void *ptr, size_t size) {
    return db != NULL ? gv_db_realloc(db, ptr, size) : gv_realloc(ptr, size);
}

void gv_pool_free(GV_Database *db, void *ptr) {
    if (db != NULL) {
        gv_db_free(db, ptr);
        return;
    }
    gv_free(ptr);
}
