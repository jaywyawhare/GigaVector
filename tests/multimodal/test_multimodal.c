#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include "multimodal/multimodal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static const char *test_storage_dir(void) {
    static char path[512];
    static int initialized = 0;
    if (!initialized) {
        if (gv_test_make_temp_path(path, sizeof(path), "test_multimodal", "") != 0) {
            return NULL;
        }
        if (gv_test_mkdir(path) != 0) {
            return NULL;
        }
        initialized = 1;
    }
    return path;
}

static int test_media_config_init(void) {
    GV_MediaConfig config;
    memset(&config, 0, sizeof(config));
    media_config_init(&config);

    ASSERT(config.storage_dir == NULL, "default storage_dir should be NULL");
    ASSERT(config.max_blob_size_mb == 100, "default max_blob_size_mb should be 100");
    ASSERT(config.deduplicate == 1, "default deduplicate should be 1");
    ASSERT(config.compress_blobs == 0, "default compress_blobs should be 0");

    return 0;
}

static int test_media_create_destroy(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation should succeed");

    media_destroy(store);

    media_destroy(NULL);
    return 0;
}

static int test_media_store_blob(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const unsigned char blob_data[] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
                                       0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07};
    int rc = media_store_blob(store, 0, GV_MEDIA_IMAGE, blob_data, sizeof(blob_data),
                                  "test.png", "image/png");
    ASSERT(rc == 0, "storing blob should succeed");

    ASSERT(media_count(store) == 1, "should have 1 media entry");

    media_destroy(store);
    return 0;
}

static int test_media_retrieve(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const unsigned char original[] = {0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE};
    int rc = media_store_blob(store, 10, GV_MEDIA_BLOB, original, sizeof(original),
                                  "data.bin", "application/octet-stream");
    ASSERT(rc == 0, "storing blob should succeed");

    unsigned char buffer[256];
    size_t actual_size = 0;
    rc = media_retrieve(store, 10, buffer, sizeof(buffer), &actual_size);
    ASSERT(rc == 0, "retrieving blob should succeed");
    ASSERT(actual_size == sizeof(original), "retrieved size should match original");
    ASSERT(memcmp(buffer, original, sizeof(original)) == 0, "retrieved data should match original");

    media_destroy(store);
    return 0;
}

static int test_media_get_info(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const unsigned char data[] = {0x01, 0x02, 0x03, 0x04};
    int rc = media_store_blob(store, 5, GV_MEDIA_AUDIO, data, sizeof(data),
                                  "clip.wav", "audio/wav");
    ASSERT(rc == 0, "storing blob should succeed");

    GV_MediaEntry entry;
    memset(&entry, 0, sizeof(entry));
    rc = media_get_info(store, 5, &entry);
    ASSERT(rc == 0, "getting info should succeed");
    ASSERT(entry.vector_index == 5, "vector_index should be 5");
    ASSERT(entry.type == GV_MEDIA_AUDIO, "type should be AUDIO");
    ASSERT(entry.file_size == sizeof(data), "file_size should match data size");
    ASSERT(strlen(entry.hash) == 64, "hash should be 64 hex chars");

    if (entry.filename) {
        ASSERT(strcmp(entry.filename, "clip.wav") == 0, "filename should match");
        gv_free(entry.filename);
    }
    if (entry.mime_type) {
        ASSERT(strcmp(entry.mime_type, "audio/wav") == 0, "mime_type should match");
        gv_free(entry.mime_type);
    }

    media_destroy(store);
    return 0;
}

static int test_media_exists_and_delete(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const unsigned char data[] = {0xAA, 0xBB, 0xCC};
    media_store_blob(store, 20, GV_MEDIA_DOCUMENT, data, sizeof(data),
                        "doc.pdf", "application/pdf");

    ASSERT(media_exists(store, 20) == 1, "blob should exist at index 20");
    ASSERT(media_exists(store, 99) == 0, "blob should not exist at index 99");

    int rc = media_delete(store, 20);
    ASSERT(rc == 0, "deleting blob should succeed");
    ASSERT(media_exists(store, 20) == 0, "blob should not exist after deletion");
    ASSERT(media_count(store) == 0, "count should be 0 after deletion");

    media_destroy(store);
    return 0;
}

static int test_media_total_size(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    ASSERT(media_total_size(store) == 0, "empty store should have 0 total size");

    const unsigned char data1[] = {0x01, 0x02, 0x03, 0x04, 0x05};
    const unsigned char data2[] = {0x10, 0x20, 0x30};

    media_store_blob(store, 0, GV_MEDIA_BLOB, data1, sizeof(data1), NULL, NULL);
    media_store_blob(store, 1, GV_MEDIA_BLOB, data2, sizeof(data2), NULL, NULL);

    size_t total = media_total_size(store);
    ASSERT(total == sizeof(data1) + sizeof(data2),
           "total size should equal sum of stored blob sizes");

    media_destroy(store);
    return 0;
}

static int test_media_get_path(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");

    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const unsigned char data[] = {0xFF, 0xFE, 0xFD};
    media_store_blob(store, 7, GV_MEDIA_IMAGE, data, sizeof(data),
                        "img.jpg", "image/jpeg");

    char path[512];
    int rc = media_get_path(store, 7, path, sizeof(path));
    ASSERT(rc == 0, "getting path should succeed");
    ASSERT(strlen(path) > 0, "path should be non-empty");
    ASSERT(strstr(path, config.storage_dir) != NULL, "path should contain storage_dir");

    media_destroy(store);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

static int file_present(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int test_media_dedup_refcount(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");
    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const char blob[] = "refcount-shared-blob-payload";
    ASSERT(media_store_blob(store, 10, GV_MEDIA_BLOB, blob, sizeof(blob), NULL, NULL) == 0, "store a");
    ASSERT(media_store_blob(store, 11, GV_MEDIA_BLOB, blob, sizeof(blob), NULL, NULL) == 0, "store b");
    ASSERT(media_store_blob(store, 11, GV_MEDIA_BLOB, blob, sizeof(blob), NULL, NULL) != 0, "duplicate index rejected");

    char path[1024];
    ASSERT(media_get_path(store, 10, path, sizeof(path)) == 0, "path");
    ASSERT(media_delete(store, 10) == 0, "delete a");
    ASSERT(file_present(path), "blob kept while still referenced");
    ASSERT(media_delete(store, 11) == 0, "delete b");
    ASSERT(!file_present(path), "blob removed after last reference");

    media_destroy(store);
    return 0;
}

static int test_media_remap_indices(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");
    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const char a[] = "remap-blob-a", b[] = "remap-blob-b", c[] = "remap-blob-c";
    ASSERT(media_store_blob(store, 0, GV_MEDIA_BLOB, a, sizeof(a), NULL, NULL) == 0, "store 0");
    ASSERT(media_store_blob(store, 2, GV_MEDIA_BLOB, b, sizeof(b), NULL, NULL) == 0, "store 2");
    ASSERT(media_store_blob(store, 5, GV_MEDIA_BLOB, c, sizeof(c), NULL, NULL) == 0, "store 5");

    size_t collide[3] = {1, GV_MEDIA_INDEX_DROPPED, 1};
    ASSERT(media_remap_indices(store, collide, 3) != 0, "colliding remap rejected");
    ASSERT(media_exists(store, 0) == 1 && media_exists(store, 2) == 1, "store unchanged after rejected remap");

    char path0[1024];
    ASSERT(media_get_path(store, 0, path0, sizeof(path0)) == 0, "path 0");
    size_t map[3] = {GV_MEDIA_INDEX_DROPPED, GV_MEDIA_INDEX_DROPPED, 0};
    ASSERT(media_remap_indices(store, map, 3) == 0, "remap");
    ASSERT(media_count(store) == 2, "dropped entry removed");
    ASSERT(!file_present(path0), "dropped blob removed");
    ASSERT(media_exists(store, 0) == 1, "2 -> 0");
    ASSERT(media_exists(store, 2) == 0, "old key gone");
    ASSERT(media_exists(store, 5) == 1, "unmapped index kept");

    char buf[64];
    size_t got = 0;
    ASSERT(media_retrieve(store, 0, buf, sizeof(buf), &got) == 0 && got == sizeof(b) &&
           memcmp(buf, b, sizeof(b)) == 0, "remapped content");

    media_delete(store, 0);
    media_delete(store, 5);
    media_destroy(store);
    return 0;
}

static int test_media_index_roundtrip_refcounts(void) {
    GV_MediaConfig config;
    media_config_init(&config);
    config.storage_dir = test_storage_dir();
    ASSERT(config.storage_dir != NULL, "temp storage dir");
    GV_MediaStore *store = media_create(&config);
    ASSERT(store != NULL, "media store creation");

    const char blob[] = "roundtrip-shared-blob";
    ASSERT(media_store_blob(store, 1, GV_MEDIA_BLOB, blob, sizeof(blob), "x", "a/b") == 0, "store 1");
    ASSERT(media_store_blob(store, 2, GV_MEDIA_BLOB, blob, sizeof(blob), "y", NULL) == 0, "store 2");

    char idx[1024];
    snprintf(idx, sizeof(idx), "%s/media.idx", config.storage_dir);
    ASSERT(media_save_index(store, idx) == 0, "save index");
    media_destroy(store);

    store = media_load_index(idx, config.storage_dir);
    ASSERT(store != NULL, "load index");
    ASSERT(media_count(store) == 2, "count after load");
    char path[1024];
    ASSERT(media_get_path(store, 1, path, sizeof(path)) == 0, "path");
    ASSERT(media_delete(store, 1) == 0, "delete 1");
    ASSERT(file_present(path), "loaded refcount keeps shared blob");
    ASSERT(media_delete(store, 2) == 0, "delete 2");
    ASSERT(!file_present(path), "blob removed after last loaded reference");
    media_destroy(store);
    remove(idx);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing media config init...", test_media_config_init},
        {"Testing media create/destroy...", test_media_create_destroy},
        {"Testing media store blob...", test_media_store_blob},
        {"Testing media retrieve...", test_media_retrieve},
        {"Testing media get info...", test_media_get_info},
        {"Testing media exists and delete...", test_media_exists_and_delete},
        {"Testing media total size...", test_media_total_size},
        {"Testing media get path...", test_media_get_path},
        {"Testing media dedup refcount...", test_media_dedup_refcount},
        {"Testing media remap indices...", test_media_remap_indices},
        {"Testing media index roundtrip refcounts...", test_media_index_roundtrip_refcounts},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
