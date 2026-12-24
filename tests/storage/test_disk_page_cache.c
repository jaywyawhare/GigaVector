#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <pthread.h>

#include "core/memory.h"
#include "storage/disk_page_cache.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static void fill_buf(uint8_t *buf, size_t len, uint8_t marker) {
    for (size_t i = 0; i < len; i++) buf[i] = marker;
}

static int test_create_destroy(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(1024);
    ASSERT(cache != NULL, "create should succeed");

    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.max_bytes == 1024, "max_bytes should be 1024");
    ASSERT(st.cached_entries == 0, "empty cache has no entries");
    ASSERT(st.used_bytes == 0, "empty cache uses no bytes");

    gv_disk_page_cache_destroy(cache);
    gv_disk_page_cache_destroy(NULL);
    return 0;
}

static int test_insert_lookup(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(1024);
    ASSERT(cache != NULL, "create should succeed");

    uint8_t data[64];
    fill_buf(data, sizeof(data), 0xAB);

    ASSERT(gv_disk_page_cache_insert(cache, "page-a", data, sizeof(data)) == 0,
           "insert should succeed");

    size_t len = 0;
    const uint8_t *got = gv_disk_page_cache_lookup(cache, "page-a", &len);
    ASSERT(got != NULL, "lookup should hit");
    ASSERT(len == sizeof(data), "lookup length should match");
    ASSERT(memcmp(got, data, sizeof(data)) == 0, "lookup data should match");

    ASSERT(gv_disk_page_cache_lookup(cache, "missing", &len) == NULL,
           "lookup of missing key should return NULL");

    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.cache_hits == 1, "one hit recorded");
    ASSERT(st.cache_misses == 1, "one miss recorded");
    ASSERT(st.cached_entries == 1, "one entry cached");
    ASSERT(st.used_bytes == sizeof(data), "used bytes tracked");

    gv_disk_page_cache_destroy(cache);
    return 0;
}

static int test_zero_len_and_null_reject(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(1024);
    ASSERT(cache != NULL, "create should succeed");
    uint8_t data[8] = {0};

    ASSERT(gv_disk_page_cache_insert(cache, "k", data, 0) == -1,
           "zero-length insert must be rejected");
    ASSERT(gv_disk_page_cache_insert(cache, NULL, data, 8) == -1,
           "NULL key insert must be rejected");
    ASSERT(gv_disk_page_cache_insert(cache, "k", NULL, 8) == -1,
           "NULL data insert must be rejected");
    ASSERT(gv_disk_page_cache_insert(NULL, "k", data, 8) == -1,
           "NULL cache insert must be rejected");

    GV_DiskPageCache *zero = gv_disk_page_cache_create(0);
    ASSERT(zero != NULL, "create with 0 max_bytes should succeed");
    ASSERT(gv_disk_page_cache_insert(zero, "k", data, 8) == -1,
           "insert into zero-capacity cache must be rejected");
    gv_disk_page_cache_destroy(zero);

    gv_disk_page_cache_destroy(cache);
    return 0;
}

static int test_eviction_lru(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(128);
    ASSERT(cache != NULL, "create should succeed");

    uint8_t a[64], b[64], c[64];
    fill_buf(a, 64, 0x11);
    fill_buf(b, 64, 0x22);
    fill_buf(c, 64, 0x33);

    ASSERT(gv_disk_page_cache_insert(cache, "a", a, 64) == 0, "insert a");
    ASSERT(gv_disk_page_cache_insert(cache, "b", b, 64) == 0, "insert b");

    size_t len = 0;
    ASSERT(gv_disk_page_cache_lookup(cache, "a", &len) != NULL, "a should be present");

    ASSERT(gv_disk_page_cache_insert(cache, "c", c, 64) == 0, "insert c");

    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.cached_entries == 2, "cache should hold exactly two entries");
    ASSERT(st.used_bytes <= st.max_bytes, "used bytes must respect the bound");

    ASSERT(gv_disk_page_cache_lookup(cache, "a", &len) != NULL, "a survived (recently used)");
    ASSERT(gv_disk_page_cache_lookup(cache, "c", &len) != NULL, "c present (just inserted)");
    ASSERT(gv_disk_page_cache_lookup(cache, "b", &len) == NULL, "b evicted (LRU)");

    gv_disk_page_cache_destroy(cache);
    return 0;
}

static int test_replace_same_key(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(1024);
    ASSERT(cache != NULL, "create should succeed");

    uint8_t small[16], big[128];
    fill_buf(small, sizeof(small), 0x01);
    fill_buf(big, sizeof(big), 0x02);

    ASSERT(gv_disk_page_cache_insert(cache, "k", small, sizeof(small)) == 0, "insert small");
    ASSERT(gv_disk_page_cache_insert(cache, "k", big, sizeof(big)) == 0, "replace with big");

    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.cached_entries == 1, "replacing same key keeps one entry");
    ASSERT(st.used_bytes == sizeof(big), "used bytes reflect the larger value");

    size_t len = 0;
    const uint8_t *got = gv_disk_page_cache_lookup(cache, "k", &len);
    ASSERT(got != NULL && len == sizeof(big), "lookup returns replaced length");
    ASSERT(memcmp(got, big, sizeof(big)) == 0, "lookup returns replaced data");

    gv_disk_page_cache_destroy(cache);
    return 0;
}

static int test_remove_and_reinsert(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(256);
    ASSERT(cache != NULL, "create should succeed");

    uint8_t a[64], b[64];
    fill_buf(a, 64, 0xAA);
    fill_buf(b, 64, 0xBB);

    ASSERT(gv_disk_page_cache_insert(cache, "a", a, 64) == 0, "insert a");
    ASSERT(gv_disk_page_cache_insert(cache, "b", b, 64) == 0, "insert b");

    size_t len = 0;
    gv_disk_page_cache_remove(cache, "a");
    ASSERT(gv_disk_page_cache_lookup(cache, "a", &len) == NULL, "a removed");
    ASSERT(gv_disk_page_cache_lookup(cache, "b", &len) != NULL, "b still present");

    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.cached_entries == 1, "one entry after removal");
    ASSERT(st.used_bytes == 64, "used bytes updated after removal");

    ASSERT(gv_disk_page_cache_insert(cache, "a", a, 64) == 0, "reinsert a");
    ASSERT(gv_disk_page_cache_lookup(cache, "a", &len) != NULL, "a present after reinsert");

    gv_disk_page_cache_remove(cache, "does-not-exist");
    gv_disk_page_cache_remove(NULL, "a");

    gv_disk_page_cache_destroy(cache);
    return 0;
}

static int test_set_max_bytes_shrinks(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(256);
    ASSERT(cache != NULL, "create should succeed");

    uint8_t a[64], b[64], c[64];
    fill_buf(a, 64, 1);
    fill_buf(b, 64, 2);
    fill_buf(c, 64, 3);
    ASSERT(gv_disk_page_cache_insert(cache, "a", a, 64) == 0, "insert a");
    ASSERT(gv_disk_page_cache_insert(cache, "b", b, 64) == 0, "insert b");
    ASSERT(gv_disk_page_cache_insert(cache, "c", c, 64) == 0, "insert c");

    gv_disk_page_cache_set_max_bytes(cache, 64);

    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.max_bytes == 64, "max_bytes updated");
    ASSERT(st.used_bytes <= 64, "used bytes respect shrunken bound");
    ASSERT(st.cached_entries == 1, "only one entry fits after shrink");

    gv_disk_page_cache_destroy(cache);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

static uint8_t *owned_buf(size_t len, uint8_t marker) {
    uint8_t *b = (uint8_t *)gv_alloc(len);
    if (b) fill_buf(b, len, marker);
    return b;
}

static int test_pinned_block_survives_eviction(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(100);
    uint64_t k1[2] = {1, 0}, k2[2] = {2, 0};
    GV_DiskPageRef *a = gv_disk_page_cache_adopt(cache, k1, sizeof(k1), owned_buf(64, 0x5A), 64);
    ASSERT(a != NULL, "adopt returns a pinned block");
    GV_DiskPageRef *b = gv_disk_page_cache_adopt(cache, k2, sizeof(k2), owned_buf(64, 0x6B), 64);
    ASSERT(b != NULL, "second block");
    ASSERT(gv_disk_page_cache_acquire(cache, k1, sizeof(k1)) == NULL, "first block was evicted");
    size_t len = 0;
    const uint8_t *d = gv_disk_page_ref_data(a, &len);
    ASSERT(len == 64 && d[0] == 0x5A && d[63] == 0x5A, "evicted block still readable through its pin");
    GV_DiskPageRef *again = gv_disk_page_cache_adopt(cache, k2, sizeof(k2), owned_buf(32, 0x7C), 32);
    ASSERT(again == b, "the stored block wins over a duplicate");
    gv_disk_page_ref_release(again);
    gv_disk_page_ref_release(a);
    GV_DiskPageRef *big = gv_disk_page_cache_adopt(cache, k1, sizeof(k1), owned_buf(4096, 0x11), 4096);
    ASSERT(big != NULL && gv_disk_page_ref_data(big, &len)[4095] == 0x11, "oversized block is pinned, not cached");
    gv_disk_page_ref_release(big);
    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.used_bytes == 64 && st.cached_entries == 1, "oversized block did not flush the cache");
    gv_disk_page_cache_remove_key(cache, k2, sizeof(k2));
    ASSERT(gv_disk_page_ref_data(b, NULL)[0] == 0x6B, "removed block still readable through its pin");
    gv_disk_page_cache_destroy(cache);
    gv_disk_page_ref_release(b);
    return 0;
}

static int test_offered_pages_yield_to_blocks(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(1024);
    uint8_t page[64];
    for (uint64_t k = 0; k < 400; k++) {
        uint64_t key[2] = {1, k};
        fill_buf(page, sizeof(page), (uint8_t)k);
        gv_disk_page_ref_release(gv_disk_page_cache_acquire(cache, key, sizeof(key)));
        gv_disk_page_cache_offer(cache, key, sizeof(key), page, sizeof(page));
    }
    GV_DiskPageCacheStats st;
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.used_bytes == 1024 && st.cached_entries == 16, "offered pages fill the cache and no more");
    size_t late = 0;
    for (uint64_t k = 0; k < 400; k++) {
        uint64_t key[2] = {1, k};
        GV_DiskPageRef *r = gv_disk_page_cache_acquire(cache, key, sizeof(key));
        if (!r) continue;
        ASSERT(gv_disk_page_ref_data(r, NULL)[0] == (uint8_t)k, "an offered page holds its own bytes");
        gv_disk_page_ref_release(r);
        late += k >= 16;
    }
    ASSERT(late > 0, "a full cache still takes some offers");
    for (uint64_t k = 0; k < 2; k++) {
        gv_disk_page_ref_release(gv_disk_page_cache_adopt(cache, &k, sizeof(k), owned_buf(512, 0x33), 512));
    }
    for (uint64_t k = 0; k < 100; k++) {
        uint64_t key[2] = {2, k};
        gv_disk_page_cache_offer(cache, key, sizeof(key), page, sizeof(page));
        gv_disk_page_ref_release(gv_disk_page_cache_acquire(cache, key, sizeof(key)));
    }
    gv_disk_page_cache_get_stats(cache, &st);
    ASSERT(st.used_bytes == 1024 && st.cached_entries == 2, "offers never displace a block");
    gv_disk_page_cache_destroy(cache);
    return 0;
}

static int test_many_small_pages(void) {
    GV_DiskPageCache *cache = gv_disk_page_cache_create(1024 * 1024);
    uint8_t page[16];
    for (uint64_t k = 0; k < 20000; k++) {
        memcpy(page, &k, sizeof(k));
        gv_disk_page_cache_offer(cache, &k, sizeof(k), page, sizeof(page));
    }
    for (uint64_t k = 0; k < 20000; k++) {
        GV_DiskPageRef *r = gv_disk_page_cache_acquire(cache, &k, sizeof(k));
        ASSERT(r != NULL && memcmp(gv_disk_page_ref_data(r, NULL), &k, sizeof(k)) == 0, "every page is found after the table grew");
        gv_disk_page_ref_release(r);
    }
    gv_disk_page_cache_destroy(cache);
    return 0;
}

static void *cache_hammer(void *arg) {
    GV_DiskPageCache *cache = (GV_DiskPageCache *)arg;
    uint64_t x = (uint64_t)(uintptr_t)&x | 1;
    for (int i = 0; i < 20000; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        uint64_t key = x % 300;
        GV_DiskPageRef *r = gv_disk_page_cache_acquire(cache, &key, sizeof(key));
        if (!r) r = gv_disk_page_cache_adopt(cache, &key, sizeof(key), owned_buf(1024, (uint8_t)key), 1024);
        size_t len = 0;
        const uint8_t *d = gv_disk_page_ref_data(r, &len);
        if (!d || len != 1024 || d[0] != (uint8_t)key || d[1023] != (uint8_t)key) return arg;
        gv_disk_page_ref_release(r);
        if (x % 97 == 0) gv_disk_page_cache_remove_key(cache, &key, sizeof(key));
    }
    return NULL;
}

static int test_concurrent_pins(void) {
    size_t caps[2] = { 100 * 1024, 64u << 20 };
    for (int c = 0; c < 2; c++) {
        GV_DiskPageCache *cache = gv_disk_page_cache_create(caps[c]);
        pthread_t th[6];
        int bad = 0;
        for (int i = 0; i < 6; i++) ASSERT(pthread_create(&th[i], NULL, cache_hammer, cache) == 0, "thread");
        for (int i = 0; i < 6; i++) { void *r; pthread_join(th[i], &r); bad |= r != NULL; }
        ASSERT(!bad, "every reader saw its own block");
        GV_DiskPageCacheStats st;
        gv_disk_page_cache_get_stats(cache, &st);
        ASSERT(st.used_bytes <= st.max_bytes && st.used_bytes == st.cached_entries * 1024, "accounting holds");
        gv_disk_page_cache_destroy(cache);
    }
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing disk page cache create/destroy...",   test_create_destroy},
        {"Testing disk page cache insert/lookup...",    test_insert_lookup},
        {"Testing disk page cache reject invalid...",   test_zero_len_and_null_reject},
        {"Testing disk page cache LRU eviction...",      test_eviction_lru},
        {"Testing disk page cache replace same key...", test_replace_same_key},
        {"Testing disk page cache remove/reinsert...",  test_remove_and_reinsert},
        {"Testing disk page cache set_max_bytes...",    test_set_max_bytes_shrinks},
        {"Testing disk page cache pinned blocks...",    test_pinned_block_survives_eviction},
        {"Testing disk page cache offered pages...",    test_offered_pages_yield_to_blocks},
        {"Testing disk page cache many pages...",       test_many_small_pages},
        {"Testing disk page cache concurrent pins...",  test_concurrent_pins},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
