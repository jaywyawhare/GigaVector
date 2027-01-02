#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "admin/cdc.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/wal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int g_callback_count = 0;
static GV_CDCEventType g_last_event_type = 0;

static void test_callback(const GV_CDCEvent *event, void *user_data) {
    (void)user_data;
    g_callback_count++;
    g_last_event_type = event->type;
}

static int test_config_init(void) {
    GV_CDCConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    cdc_config_init(&cfg);
    ASSERT(cfg.ring_buffer_size == 65536, "ring_buffer_size default should be 65536");
    ASSERT(cfg.persist_to_file == 0,      "persist_to_file default should be 0");
    ASSERT(cfg.max_log_size_mb == 256,    "max_log_size_mb default should be 256");
    ASSERT(cfg.include_vector_data == 1,  "include_vector_data default should be 1");
    return 0;
}

static int test_create_destroy(void) {
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(stream != NULL, "cdc_create(NULL) should succeed");
    cdc_destroy(stream);

    GV_CDCConfig cfg;
    cdc_config_init(&cfg);
    stream = cdc_create(&cfg);
    ASSERT(stream != NULL, "cdc_create with config should succeed");
    cdc_destroy(stream);

    cdc_destroy(NULL);
    return 0;
}

static int test_publish_and_poll(void) {
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(stream != NULL, "create");

    GV_CDCCursor cursor = cdc_get_cursor(stream);

    float vec[] = {1.0f, 2.0f, 3.0f};
    GV_CDCEvent event;
    memset(&event, 0, sizeof(event));
    event.type = GV_CDC_INSERT;
    event.vector_index = 42;
    event.vector_data = vec;
    event.dimension = 3;
    event.metadata_json = "{\"tag\":\"test\"}";

    ASSERT(cdc_publish(stream, &event) == 0, "publish insert");

    GV_CDCEvent polled[4];
    memset(polled, 0, sizeof(polled));
    int n = cdc_poll(stream, &cursor, polled, 4);
    ASSERT(n == 1, "poll should return 1 event");
    ASSERT(polled[0].type == GV_CDC_INSERT, "polled event type should be INSERT");
    ASSERT(polled[0].vector_index == 42, "polled event vector_index should be 42");

    cdc_free_events(polled, (size_t)n);
    cdc_destroy(stream);
    return 0;
}

static int test_subscribe_and_callback(void) {
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(stream != NULL, "create");

    g_callback_count = 0;
    g_last_event_type = 0;

    int sub_id = cdc_subscribe(stream, GV_CDC_INSERT | GV_CDC_DELETE,
                                  test_callback, NULL);
    ASSERT(sub_id >= 0, "subscribe should return non-negative ID");

    float vec[] = {1.0f};
    GV_CDCEvent evt;
    memset(&evt, 0, sizeof(evt));
    evt.type = GV_CDC_INSERT;
    evt.vector_index = 0;
    evt.vector_data = vec;
    evt.dimension = 1;
    ASSERT(cdc_publish(stream, &evt) == 0, "publish insert");
    ASSERT(g_callback_count == 1, "callback should have been invoked once");
    ASSERT(g_last_event_type == GV_CDC_INSERT, "last event type should be INSERT");

    ASSERT(cdc_unsubscribe(stream, sub_id) == 0, "unsubscribe");

    evt.type = GV_CDC_DELETE;
    evt.vector_data = NULL;
    ASSERT(cdc_publish(stream, &evt) == 0, "publish delete");
    ASSERT(g_callback_count == 1, "callback count should still be 1 after unsubscribe");

    cdc_destroy(stream);
    return 0;
}

static int test_cursor_from_sequence(void) {
    GV_CDCCursor c = cdc_cursor_from_sequence(100);
    ASSERT(c.sequence_number == 100, "cursor sequence_number should be 100");

    GV_CDCCursor c0 = cdc_cursor_from_sequence(0);
    ASSERT(c0.sequence_number == 0, "cursor at 0");
    return 0;
}

static int test_pending_count(void) {
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(stream != NULL, "create");

    GV_CDCCursor cursor = cdc_get_cursor(stream);

    ASSERT(cdc_pending_count(stream, &cursor) == 0, "no pending initially");

    float vec[] = {0.5f};
    GV_CDCEvent evt;
    memset(&evt, 0, sizeof(evt));
    evt.type = GV_CDC_INSERT;
    evt.vector_data = vec;
    evt.dimension = 1;
    for (int i = 0; i < 3; i++) {
        evt.vector_index = (size_t)i;
        ASSERT(cdc_publish(stream, &evt) == 0, "publish");
    }

    size_t pending = cdc_pending_count(stream, &cursor);
    ASSERT(pending == 3, "should have 3 pending events");

    GV_CDCEvent buf[2];
    int polled = cdc_poll(stream, &cursor, buf, 2);
    ASSERT(polled == 2, "should poll 2 events");

    pending = cdc_pending_count(stream, &cursor);
    ASSERT(pending == 1, "should have 1 pending after polling 2");

    cdc_free_events(buf, (size_t)polled);
    cdc_destroy(stream);
    return 0;
}

static int test_multiple_event_types(void) {
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(stream != NULL, "create");

    GV_CDCCursor cursor = cdc_get_cursor(stream);

    float vec[] = {1.0f, 2.0f};
    GV_CDCEvent evt;
    memset(&evt, 0, sizeof(evt));
    evt.vector_data = vec;
    evt.dimension = 2;
    evt.vector_index = 0;

    evt.type = GV_CDC_INSERT;
    ASSERT(cdc_publish(stream, &evt) == 0, "publish insert");

    evt.type = GV_CDC_UPDATE;
    ASSERT(cdc_publish(stream, &evt) == 0, "publish update");

    evt.type = GV_CDC_DELETE;
    evt.vector_data = NULL;
    evt.dimension = 0;
    ASSERT(cdc_publish(stream, &evt) == 0, "publish delete");

    GV_CDCEvent polled[8];
    int n = cdc_poll(stream, &cursor, polled, 8);
    ASSERT(n == 3, "should poll 3 events");
    ASSERT(polled[0].type == GV_CDC_INSERT, "first should be INSERT");
    ASSERT(polled[1].type == GV_CDC_UPDATE, "second should be UPDATE");
    ASSERT(polled[2].type == GV_CDC_DELETE, "third should be DELETE");

    cdc_free_events(polled, (size_t)n);
    cdc_destroy(stream);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

/** @brief Metadata updates and upsert-with-metadata each publish exactly one UPDATE event. */
static int test_db_metadata_update_events(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(stream != NULL, "create");
    db_set_cdc_stream(db, stream);
    GV_CDCCursor cursor = cdc_get_cursor(stream);

    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "insert");
    const char *k[1] = {"tag"};
    const char *val[1] = {"x"};
    ASSERT(db_update_vector_metadata(db, 0, k, val, 1) == 0, "metadata update");
    float w[2] = {3.0f, 4.0f};
    ASSERT(db_upsert_with_metadata(db, 0, w, 2, k, val, 1) == 0, "upsert with metadata");

    GV_CDCEvent ev[8];
    memset(ev, 0, sizeof(ev));
    int n = cdc_poll(stream, &cursor, ev, 8);
    ASSERT(n == 3, "insert + two updates");
    ASSERT(ev[0].type == GV_CDC_INSERT, "insert event");
    ASSERT(ev[1].type == GV_CDC_UPDATE && ev[1].vector_index == 0, "metadata update event");
    ASSERT(ev[2].type == GV_CDC_UPDATE && ev[2].dimension == 2, "upsert emits one update with data");
    cdc_free_events(ev, (size_t)n);
    db_set_cdc_stream(db, NULL);
    db_close(db);
    cdc_destroy(stream);
    return 0;
}

/** @brief A follower reports the same updates as its leader, also when the vector did not change. */
static int test_follower_update_events(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_cdc_follow", ".db");
    GV_Database *leader = db_open(path, 2, GV_INDEX_TYPE_FLAT), *follower = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    GV_CDCStream *stream = cdc_create(NULL);
    ASSERT(leader != NULL && follower != NULL && stream != NULL, "open");
    db_set_cdc_stream(follower, stream);
    GV_CDCCursor cursor = cdc_get_cursor(stream);

    float v[2] = {3.0f, 4.0f};
    const char *key = "k", *val = "a";
    ASSERT(db_add_vector(leader, v, 2) == 0 && db_update_vector(leader, 0, v, 2) == 0 &&
           db_update_vector_metadata(leader, 0, &key, &val, 1) == 0, "leader writes");
    uint64_t n = wal_count_entries(db_wal_path(leader));
    ASSERT(n == 3, "three records");
    for (uint64_t i = 0; i < n; i++) {
        uint8_t type, *record = NULL;
        size_t len = 0;
        ASSERT(wal_read_entry_at(db_wal_path(leader), i, &type, &record, &len) == 0, "read record");
        ASSERT(db_apply_wal_record(follower, record, len) == 0, "apply record");
        gv_free(record);
    }
    GV_CDCEvent ev[8];
    memset(ev, 0, sizeof(ev));
    int got = cdc_poll(stream, &cursor, ev, 8);
    ASSERT(got == 2, "one event per update");
    ASSERT(ev[0].type == GV_CDC_UPDATE && ev[0].dimension == 2, "identical vector update carries the vector");
    ASSERT(ev[1].type == GV_CDC_UPDATE && ev[1].dimension == 0, "metadata update");
    ASSERT(strcmp(db_get_metadata_value(follower, 0, "k"), "a") == 0, "metadata applied");
    cdc_free_events(ev, (size_t)got);
    db_set_cdc_stream(follower, NULL);
    db_close(follower);
    db_close(leader);
    cdc_destroy(stream);
    gv_test_remove_db(path);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing config_init...",           test_config_init},
        {"Testing create_destroy...",        test_create_destroy},
        {"Testing publish_and_poll...",      test_publish_and_poll},
        {"Testing subscribe_and_callback..", test_subscribe_and_callback},
        {"Testing cursor_from_sequence...",  test_cursor_from_sequence},
        {"Testing pending_count...",         test_pending_count},
        {"Testing multiple_event_types...",  test_multiple_event_types},
        {"Testing db_metadata_update_events.", test_db_metadata_update_events},
        {"Testing follower_update_events...", test_follower_update_events},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
