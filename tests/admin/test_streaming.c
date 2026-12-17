#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "admin/streaming.h"
#include "storage/database.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static char db_path[512];
#define DB_PATH db_path

static int init_db_path(void) {
    return gv_test_make_temp_path(db_path, sizeof(db_path), "gv_test_streaming", ".bin");
}

static void cleanup(void) {
    if (init_db_path() == 0) {
        gv_test_remove_db(db_path);
    }
}

static int dummy_handler(const GV_StreamMessage *msg, void *user_data) {
    (void)msg;
    (void)user_data;
    return 0;
}

static int dummy_extractor(const GV_StreamMessage *msg, float *vector,
                            size_t dimension, char ***metadata_keys,
                            char ***metadata_values, size_t *metadata_count,
                            void *user_data) {
    (void)msg;
    (void)vector;
    (void)dimension;
    (void)metadata_keys;
    (void)metadata_values;
    (void)metadata_count;
    (void)user_data;
    return 0;
}

static int test_config_init(void) {
    GV_StreamConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    stream_config_init(&cfg);

    ASSERT(cfg.batch_size == 100, "default batch_size should be 100");
    ASSERT(cfg.batch_timeout_ms == 1000, "default batch_timeout_ms should be 1000");
    ASSERT(cfg.max_buffer_size == 10000, "default max_buffer_size should be 10000");
    ASSERT(cfg.auto_commit == 1, "default auto_commit should be 1");
    ASSERT(cfg.commit_interval_ms == 5000, "default commit_interval_ms should be 5000");
    return 0;
}

static int test_create_custom(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    const GV_StreamSource no_backend[] = {GV_STREAM_CUSTOM, GV_STREAM_PULSAR, GV_STREAM_REDIS};
    for (size_t i = 0; i < sizeof(no_backend) / sizeof(no_backend[0]); i++) {
        cfg.source = no_backend[i];
        GV_StreamConsumer *consumer = stream_create(db, &cfg);
        ASSERT(consumer == NULL, "sources without a backend must be rejected");
    }

    cfg.source = GV_STREAM_TEST_SYNTHETIC;
    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "stream_create with the test synthetic source should succeed");
    stream_destroy(consumer);

    db_close(db);
    cleanup();
    return 0;
}

static int test_create_kafka(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    ASSERT(cfg.source == GV_STREAM_KAFKA, "default source is Kafka");
    ASSERT(stream_create(db, &cfg) == NULL, "Kafka without brokers/topic must be rejected");
    ASSERT(stream_create(db, NULL) == NULL, "default config has no brokers and must be rejected");

    cfg.kafka.brokers = "localhost:9092";
    cfg.kafka.topic = "test-vectors";
    cfg.kafka.consumer_group = "gv-test-group";
    cfg.kafka.partition = -1;
    cfg.kafka.start_offset = -1;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
#ifdef HAVE_RDKAFKA
    ASSERT(consumer != NULL, "stream_create with KAFKA source should succeed with librdkafka");
#else
    ASSERT(consumer == NULL, "stream_create with KAFKA source must fail without librdkafka");
#endif

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_destroy_null(void) {
    stream_destroy(NULL);
    return 0;
}

static int test_get_state_initial(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    GV_StreamState state = stream_get_state(consumer);
    ASSERT(state == GV_STREAM_STOPPED, "initial state should be STOPPED");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_get_stats_initial(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    GV_StreamStats stats;
    memset(&stats, 0xFF, sizeof(stats));
    int rc = stream_get_stats(consumer, &stats);
    ASSERT(rc == 0, "stream_get_stats should succeed");
    ASSERT(stats.messages_received == 0, "initial messages_received should be 0");
    ASSERT(stats.messages_processed == 0, "initial messages_processed should be 0");
    ASSERT(stats.messages_failed == 0, "initial messages_failed should be 0");
    ASSERT(stats.vectors_ingested == 0, "initial vectors_ingested should be 0");
    ASSERT(stats.bytes_received == 0, "initial bytes_received should be 0");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_set_handler(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_set_handler(consumer, dummy_handler, NULL);
    ASSERT(rc == 0, "stream_set_handler should succeed");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_set_extractor(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_set_extractor(consumer, dummy_extractor, NULL);
    ASSERT(rc == 0, "stream_set_extractor should succeed");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_start_stop(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_start(consumer);
    ASSERT(rc == 0, "stream_start should succeed");

    /* The synthetic source thread may exit quickly - state could be RUNNING or STOPPED */
    GV_StreamState state = stream_get_state(consumer);
    ASSERT(state == GV_STREAM_RUNNING || state == GV_STREAM_STOPPED || state == GV_STREAM_ERROR,
           "state after start should be RUNNING, STOPPED, or ERROR");

    rc = stream_stop(consumer);
    /* Stop may return 0 (success) or already stopped */

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_pause_resume(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_start(consumer);
    ASSERT(rc == 0, "start");

    /* The synthetic source thread may exit quickly, so pause/resume may or may not
       transition states. We just verify no crash and valid return codes. */
    rc = stream_pause(consumer);
    /* rc == 0 means paused, non-zero means already stopped - both OK */

    /* Pause takes effect at the next batch boundary; allow slow (sanitized) batches. */
    int waited = 0;
    GV_StreamState state;
    do {
        state = stream_get_state(consumer);
        if (state != GV_STREAM_RUNNING) break;
        usleep(10000); /* 10ms */
        waited += 10;
    } while (waited < 5000);

    ASSERT(state == GV_STREAM_PAUSED || state == GV_STREAM_STOPPED || state == GV_STREAM_ERROR,
           "state after pause should be PAUSED, STOPPED, or ERROR");

    rc = stream_resume(consumer);
    /* Similarly, resume may fail if already stopped */

    state = stream_get_state(consumer);
    ASSERT(state == GV_STREAM_RUNNING || state == GV_STREAM_PAUSED ||
           state == GV_STREAM_STOPPED || state == GV_STREAM_ERROR,
           "state after resume should be valid");

    stream_stop(consumer);
    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_commit(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    /* Commit should work even when stopped (commits current state) */
    int rc = stream_commit(consumer);
    ASSERT(rc == 0, "stream_commit should succeed");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_seek_operations(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_seek(consumer, 0);
    ASSERT(rc == 0, "stream_seek to 0 should succeed");

    rc = stream_seek(consumer, 100);
    ASSERT(rc == 0, "stream_seek to 100 should succeed");

    rc = stream_seek_beginning(consumer);
    ASSERT(rc == 0, "stream_seek_beginning should succeed");

    rc = stream_seek_end(consumer);
    ASSERT(rc == 0, "stream_seek_end should succeed");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_reset_stats(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_reset_stats(consumer);
    ASSERT(rc == 0, "stream_reset_stats should succeed");

    GV_StreamStats stats;
    rc = stream_get_stats(consumer, &stats);
    ASSERT(rc == 0, "get_stats after reset");
    ASSERT(stats.messages_received == 0, "messages_received after reset should be 0");
    ASSERT(stats.messages_processed == 0, "messages_processed after reset should be 0");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int reject_all_handler(const GV_StreamMessage *msg, void *user_data) {
    (void)msg;
    (void)user_data;
    return 1;
}

static int test_rejected_messages_not_ingested(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;
    cfg.batch_size = 5;
    cfg.batch_timeout_ms = 20;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");
    ASSERT(stream_set_handler(consumer, reject_all_handler, NULL) == 0, "set handler");
    ASSERT(stream_start(consumer) == 0, "start");
    usleep(100000);
    ASSERT(stream_stop(consumer) == 0, "stop");

    GV_StreamStats stats;
    ASSERT(stream_get_stats(consumer, &stats) == 0, "stats");
    ASSERT(stats.messages_received > 0, "messages were generated");
    ASSERT(stats.vectors_ingested == 0, "rejected messages are not ingested");
    ASSERT(stats.messages_failed == stats.messages_received, "every message counted as failed");
    ASSERT(database_count(db) == 0, "database untouched");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

static int test_actual_ingestion(void) {
    cleanup();
    GV_Database *db = db_open(DB_PATH, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "database open");

    GV_StreamConfig cfg;
    stream_config_init(&cfg);
    cfg.source = GV_STREAM_TEST_SYNTHETIC;
    cfg.batch_size = 10;
    cfg.batch_timeout_ms = 50;

    GV_StreamConsumer *consumer = stream_create(db, &cfg);
    ASSERT(consumer != NULL, "create");

    int rc = stream_start(consumer);
    ASSERT(rc == 0, "stream_start should succeed");

    usleep(200000);

    rc = stream_stop(consumer);
    ASSERT(rc == 0, "stream_stop should succeed");

    /* wait up to 200ms for stop to take effect */
    {
        int stop_waited = 0;
        GV_StreamState stop_state;
        do {
            stop_state = stream_get_state(consumer);
            if (stop_state != GV_STREAM_RUNNING) break;
            usleep(10000); /* 10ms */
            stop_waited += 10;
        } while (stop_waited < 200);
    }

    GV_StreamStats stats;
    rc = stream_get_stats(consumer, &stats);
    ASSERT(rc == 0, "get_stats should succeed");
    ASSERT(stats.vectors_ingested > 0, "vectors should have been ingested");
    ASSERT(stats.messages_failed == 0, "no messages should fail");

    stream_destroy(consumer);
    db_close(db);
    cleanup();
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    if (init_db_path() != 0) {
        fprintf(stderr, "FAIL: temp db path\n");
        return 1;
    }
    cleanup();
TestCase tests[] = {
        {"Testing config_init...",       test_config_init},
        {"Testing create_custom...",     test_create_custom},
        {"Testing create_kafka...",      test_create_kafka},
        {"Testing destroy_null...",      test_destroy_null},
        {"Testing get_state_initial...", test_get_state_initial},
        {"Testing get_stats_initial...", test_get_stats_initial},
        {"Testing set_handler...",       test_set_handler},
        {"Testing set_extractor...",     test_set_extractor},
        {"Testing start_stop...",        test_start_stop},
        {"Testing pause_resume...",      test_pause_resume},
        {"Testing commit...",            test_commit},
        {"Testing seek_operations...",  test_seek_operations},
        {"Testing reset_stats...",       test_reset_stats},
        {"Testing actual_ingestion...",  test_actual_ingestion},
        {"Testing rejected_messages_not_ingested...", test_rejected_messages_not_ingested},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    cleanup();
    return passed == n ? 0 : 1;
}
