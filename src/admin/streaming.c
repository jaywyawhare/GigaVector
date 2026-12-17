/**
 * @file streaming.c
 * @brief Streaming ingestion implementation.
 *
 * GV_STREAM_KAFKA uses librdkafka and exists only in builds with HAVE_RDKAFKA.
 * GV_STREAM_TEST_SYNTHETIC generates deterministic vectors for tests. Every other
 * source, or a Kafka source that cannot be configured, is rejected by stream_create.
 */

#include "admin/streaming.h"
#include "core/memory.h"
#include "storage/database.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include "core/compat.h"

#ifdef HAVE_RDKAFKA
#include <librdkafka/rdkafka.h>
#endif

struct GV_StreamConsumer {
    GV_StreamConfig config;
    GV_Database *db;
    GV_StreamState state;

    /* Callbacks */
    GV_VectorExtractor extractor;
    void *extractor_user_data;
    GV_StreamMessageHandler handler;
    void *handler_user_data;

    /* Statistics */
    GV_StreamStats stats;

    /* Offset tracking */
    int64_t committed_offset;

#ifdef HAVE_RDKAFKA
    rd_kafka_t *rk;
    rd_kafka_topic_partition_list_t *rk_topics;
#endif

    /* Threading */
    pthread_t consumer_thread;
    int thread_running;
    /* The consumer loop polls these between batches without holding the mutex, so
     * every access goes through __atomic_* to stay race-free with stop/pause. */
    int stop_requested;
    int pause_requested;

    pthread_mutex_t mutex;
    pthread_cond_t state_cond;
};

static int default_extractor(const GV_StreamMessage *msg, float *vector,
                              size_t dimension, char ***metadata_keys,
                              char ***metadata_values, size_t *metadata_count,
                              void *user_data) {
    (void)user_data;

    if (!msg || !msg->value || !vector) return -1;

    /* Assume value is raw float array */
    size_t expected_size = dimension * sizeof(float);
    if (msg->value_len < expected_size) return -1;

    memcpy(vector, msg->value, expected_size);

    if (metadata_keys) *metadata_keys = NULL;
    if (metadata_values) *metadata_values = NULL;
    if (metadata_count) *metadata_count = 0;

    return 0;
}

static const GV_StreamConfig DEFAULT_CONFIG = {
    .source = GV_STREAM_KAFKA,
    .batch_size = 100,
    .batch_timeout_ms = 1000,
    .max_buffer_size = 10000,
    .auto_commit = 1,
    .commit_interval_ms = 5000,
    .kafka = {
        .brokers = NULL,
        .topic = NULL,
        .consumer_group = NULL,
        .partition = -1,
        .start_offset = -1,
        .security_protocol = NULL,
        .sasl_mechanism = NULL,
        .sasl_username = NULL,
        .sasl_password = NULL
    }
};

void stream_config_init(GV_StreamConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

/** @brief Callbacks and limits a batch runs with, snapshotted under the consumer mutex. */
typedef struct {
    GV_VectorExtractor extract;
    void *ext_ud;
    GV_StreamMessageHandler handler;
    void *hand_ud;
    size_t batch;
    int auto_commit;
    int64_t base_offset;
} StreamBatchCtx;

/** @brief Snapshot callbacks and config for one batch. */
static void stream_batch_ctx(GV_StreamConsumer *consumer, StreamBatchCtx *ctx) {
    pthread_mutex_lock(&consumer->mutex);
    ctx->extract = consumer->extractor ? consumer->extractor : default_extractor;
    ctx->ext_ud = consumer->extractor_user_data;
    ctx->handler = consumer->handler;
    ctx->hand_ud = consumer->handler_user_data;
    ctx->batch = consumer->config.batch_size ? consumer->config.batch_size : 1;
    ctx->auto_commit = consumer->config.auto_commit;
    ctx->base_offset = consumer->stats.current_offset;
    pthread_mutex_unlock(&consumer->mutex);
}

/** @brief Outcome of one message: ingested, rejected (handler/extractor, skipped for good) or insert failed. */
enum { STREAM_MSG_OK = 0, STREAM_MSG_REJECTED = 1, STREAM_MSG_INSERT_FAILED = 2 };

/** @brief Run handler, extractor and insert for one message; no consumer lock held. */
static int stream_ingest_message(GV_Database *db, const StreamBatchCtx *ctx,
                                 const GV_StreamMessage *msg, float *vec, size_t dimension) {
    if (ctx->handler && ctx->handler(msg, ctx->hand_ud) != 0) return STREAM_MSG_REJECTED;

    char **mkeys = NULL, **mvals = NULL;
    size_t mcount = 0;
    if (ctx->extract(msg, vec, dimension, &mkeys, &mvals, &mcount, ctx->ext_ud) != 0)
        return STREAM_MSG_REJECTED;

    int added = (mcount > 0 && mkeys && mvals)
        ? db_add_vector_with_rich_metadata(db, vec, dimension, (const char **)mkeys,
                                           (const char **)mvals, mcount)
        : db_add_vector(db, vec, dimension);

    if (mkeys || mvals) {
        for (size_t m = 0; m < mcount; m++) {
            if (mkeys) gv_free(mkeys[m]);
            if (mvals) gv_free(mvals[m]);
        }
        gv_free(mkeys);
        gv_free(mvals);
    }
    return added == 0 ? STREAM_MSG_OK : STREAM_MSG_INSERT_FAILED;
}

/** @brief Fold one message outcome into the stats; caller holds the consumer mutex. */
static void stream_count(GV_StreamConsumer *consumer, size_t bytes, int outcome) {
    consumer->stats.messages_received++;
    consumer->stats.bytes_received += bytes;
    if (outcome == STREAM_MSG_OK) {
        consumer->stats.messages_processed++;
        consumer->stats.vectors_ingested++;
    } else {
        consumer->stats.messages_failed++;
    }
}

/**
 * @brief One batch of the test-only synthetic source: deterministic vectors -> handler ->
 * extractor -> db_add_vector. Runs without the consumer mutex except for stats updates.
 * @return 0 to keep running, -1 on a fatal error.
 */
static int stream_process_synthetic_batch(GV_StreamConsumer *consumer) {
    GV_Database *db = consumer->db;
    size_t dimension = database_dimension(db);
    if (dimension == 0) return -1;

    StreamBatchCtx ctx;
    stream_batch_ctx(consumer, &ctx);

    float *vec = (float *)gv_alloc(dimension * sizeof(float));
    const size_t payload_bytes = dimension * sizeof(float);
    unsigned char *payload = (unsigned char *)gv_alloc(payload_bytes);
    if (!vec || !payload) {
        gv_free(vec);
        gv_free(payload);
        return -1;
    }

    size_t done = 0;
    for (; done < ctx.batch && !__atomic_load_n(&consumer->stop_requested, __ATOMIC_SEQ_CST); done++) {
        int64_t off = ctx.base_offset + (int64_t)done;
        for (size_t j = 0; j < dimension; j++) {
            uint64_t mix = (uint64_t)(off * 1315423911u) ^ (uint64_t)j * 2654435761u;
            float x = (float)(mix % 1000u) * 0.001f - 0.5f;
            memcpy(payload + j * sizeof(float), &x, sizeof(float));
        }

        GV_StreamMessage msg;
        memset(&msg, 0, sizeof(msg));
        msg.value = payload;
        msg.value_len = payload_bytes;
        msg.offset = off;
        msg.timestamp = (int64_t)time(NULL);
        msg.partition = 0;

        int outcome = stream_ingest_message(db, &ctx, &msg, vec, dimension);
        pthread_mutex_lock(&consumer->mutex);
        stream_count(consumer, payload_bytes, outcome);
        pthread_mutex_unlock(&consumer->mutex);
    }

    gv_free(payload);
    gv_free(vec);

    pthread_mutex_lock(&consumer->mutex);
    if (consumer->stats.current_offset == ctx.base_offset) {
        consumer->stats.current_offset = ctx.base_offset + (int64_t)done;
        if (ctx.auto_commit) consumer->committed_offset = consumer->stats.current_offset;
    }
    pthread_mutex_unlock(&consumer->mutex);
    return 0;
}

#ifdef HAVE_RDKAFKA
/**
 * @brief Poll and ingest one Kafka batch without holding the consumer mutex.
 *
 * Offsets are stored only for messages that were ingested or permanently rejected. On an insert
 * failure the batch stops, nothing at or after that message is stored, and the partition is
 * rewound to it so it is redelivered on the next batch.
 * @return 0 to keep running, 1 to back off after an insert failure, -1 on a fatal error.
 */
static int stream_process_kafka_batch(GV_StreamConsumer *consumer) {
    GV_Database *db = consumer->db;
    size_t dimension = database_dimension(db);
    if (dimension == 0) return -1;

    StreamBatchCtx ctx;
    stream_batch_ctx(consumer, &ctx);

    float *vec = gv_alloc(dimension * sizeof(float));
    rd_kafka_topic_partition_list_t *done = rd_kafka_topic_partition_list_new(16);
    if (!vec || !done) {
        gv_free(vec);
        if (done) rd_kafka_topic_partition_list_destroy(done);
        return -1;
    }

    int timeout_ms = (int)consumer->config.batch_timeout_ms;
    int any_done = 0, backoff = 0;

    for (size_t i = 0; i < ctx.batch && !__atomic_load_n(&consumer->stop_requested, __ATOMIC_SEQ_CST); i++) {
        rd_kafka_message_t *rkmsg = rd_kafka_consumer_poll(consumer->rk, timeout_ms);
        if (!rkmsg) break;

        if (rkmsg->err) {
            if (rkmsg->err != RD_KAFKA_RESP_ERR__PARTITION_EOF) {
                pthread_mutex_lock(&consumer->mutex);
                consumer->stats.messages_failed++;
                pthread_mutex_unlock(&consumer->mutex);
            }
            rd_kafka_message_destroy(rkmsg);
            continue;
        }

        GV_StreamMessage msg;
        memset(&msg, 0, sizeof(msg));
        msg.value     = rkmsg->payload;
        msg.value_len = rkmsg->len;
        msg.key       = rkmsg->key;
        msg.key_len   = rkmsg->key_len;
        msg.offset    = (int64_t)rkmsg->offset;
        msg.timestamp = (int64_t)(rd_kafka_message_timestamp(rkmsg, NULL) / 1000);
        msg.partition = (int32_t)rkmsg->partition;

        int outcome = stream_ingest_message(db, &ctx, &msg, vec, dimension);
        const char *topic = rd_kafka_topic_name(rkmsg->rkt);

        pthread_mutex_lock(&consumer->mutex);
        stream_count(consumer, rkmsg->len, outcome);
        if (outcome != STREAM_MSG_INSERT_FAILED) consumer->stats.current_offset = msg.offset + 1;
        pthread_mutex_unlock(&consumer->mutex);

        if (outcome == STREAM_MSG_INSERT_FAILED) {
            rd_kafka_topic_partition_list_t *rewind = rd_kafka_topic_partition_list_new(1);
            if (rewind) {
                rd_kafka_topic_partition_list_add(rewind, topic, rkmsg->partition)->offset = rkmsg->offset;
                rd_kafka_error_t *err = rd_kafka_seek_partitions(consumer->rk, rewind, timeout_ms);
                if (err) rd_kafka_error_destroy(err);
                rd_kafka_topic_partition_list_destroy(rewind);
            }
            rd_kafka_message_destroy(rkmsg);
            backoff = 1;
            break;
        }

        rd_kafka_topic_partition_t *tp = rd_kafka_topic_partition_list_find(done, topic, rkmsg->partition);
        if (!tp) tp = rd_kafka_topic_partition_list_add(done, topic, rkmsg->partition);
        tp->offset = rkmsg->offset + 1;
        any_done = 1;
        rd_kafka_message_destroy(rkmsg);
    }

    if (done->cnt > 0) rd_kafka_offsets_store(consumer->rk, done);
    rd_kafka_topic_partition_list_destroy(done);
    gv_free(vec);

    if (ctx.auto_commit && any_done) stream_commit(consumer);
    return backoff;
}
#endif /* HAVE_RDKAFKA */

/** @brief Sleep up to batch_timeout_ms, waking early on pause or stop. */
static void stream_idle(GV_StreamConsumer *consumer) {
    pthread_mutex_lock(&consumer->mutex);
    if (!__atomic_load_n(&consumer->stop_requested, __ATOMIC_SEQ_CST) &&
        !__atomic_load_n(&consumer->pause_requested, __ATOMIC_SEQ_CST)) {
        struct timespec deadline;
        clock_gettime(CLOCK_REALTIME, &deadline);
        long ms = (long)consumer->config.batch_timeout_ms;
        deadline.tv_sec  += ms / 1000;
        deadline.tv_nsec += (ms % 1000) * 1000000L;
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_sec++;
            deadline.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&consumer->state_cond, &consumer->mutex, &deadline);
    }
    pthread_mutex_unlock(&consumer->mutex);
}

/** @brief Consumer thread: pause handling, then one batch from the configured backend per loop. */
static void *consumer_thread_func(void *arg) {
    GV_StreamConsumer *consumer = (GV_StreamConsumer *)arg;

    pthread_mutex_lock(&consumer->mutex);
    consumer->state = GV_STREAM_RUNNING;
    pthread_cond_broadcast(&consumer->state_cond);
    pthread_mutex_unlock(&consumer->mutex);

    int failed = 0;
    while (!__atomic_load_n(&consumer->stop_requested, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&consumer->mutex);
        while (__atomic_load_n(&consumer->pause_requested, __ATOMIC_SEQ_CST) &&
               !__atomic_load_n(&consumer->stop_requested, __ATOMIC_SEQ_CST)) {
            consumer->state = GV_STREAM_PAUSED;
            pthread_cond_wait(&consumer->state_cond, &consumer->mutex);
        }
        if (consumer->state == GV_STREAM_PAUSED) {
            consumer->state = GV_STREAM_RUNNING;
        }
        pthread_mutex_unlock(&consumer->mutex);

        if (__atomic_load_n(&consumer->stop_requested, __ATOMIC_SEQ_CST)) break;

#ifdef HAVE_RDKAFKA
        if (consumer->rk) {
            int rc = stream_process_kafka_batch(consumer);
            failed = rc < 0;
            if (failed) break;
            if (rc > 0) stream_idle(consumer);
            continue;
        }
#endif
        failed = stream_process_synthetic_batch(consumer) != 0;
        if (failed) break;
        stream_idle(consumer);
    }

    pthread_mutex_lock(&consumer->mutex);
    consumer->state = failed ? GV_STREAM_ERROR : GV_STREAM_STOPPED;
    pthread_cond_broadcast(&consumer->state_cond);
    pthread_mutex_unlock(&consumer->mutex);

    return NULL;
}

#ifdef HAVE_RDKAFKA
/** @brief Set one librdkafka property, skipping NULL values; -1 if librdkafka rejects it. */
static int kafka_conf_set(rd_kafka_conf_t *conf, const char *key, const char *value) {
    char errstr[512];
    if (!value) return 0;
    return rd_kafka_conf_set(conf, key, value, errstr, sizeof(errstr)) == RD_KAFKA_CONF_OK ? 0 : -1;
}

/**
 * @brief Create and subscribe the librdkafka consumer. Offsets are stored manually (only after
 * a message is ingested or rejected) and committed by the consumer, never automatically.
 * @return 0 on success, -1 when the configuration is incomplete or librdkafka fails.
 */
static int stream_kafka_open(GV_StreamConsumer *consumer) {
    const GV_KafkaConfig *k = &consumer->config.kafka;
    if (!k->brokers || !k->topic) return -1;

    rd_kafka_conf_t *conf = rd_kafka_conf_new();
    if (!conf) return -1;
    char errstr[512];
    if (kafka_conf_set(conf, "bootstrap.servers", k->brokers) != 0 ||
        kafka_conf_set(conf, "group.id", k->consumer_group ? k->consumer_group : "gigavector") != 0 ||
        kafka_conf_set(conf, "enable.auto.commit", "false") != 0 ||
        kafka_conf_set(conf, "enable.auto.offset.store", "false") != 0 ||
        kafka_conf_set(conf, "auto.offset.reset", k->start_offset == 0 ? "earliest" : "latest") != 0 ||
        kafka_conf_set(conf, "security.protocol", k->security_protocol) != 0 ||
        kafka_conf_set(conf, "sasl.mechanism", k->sasl_mechanism) != 0 ||
        kafka_conf_set(conf, "sasl.username", k->sasl_username) != 0 ||
        kafka_conf_set(conf, "sasl.password", k->sasl_password) != 0) {
        rd_kafka_conf_destroy(conf);
        return -1;
    }

    consumer->rk = rd_kafka_new(RD_KAFKA_CONSUMER, conf, errstr, sizeof(errstr));
    if (!consumer->rk) {
        rd_kafka_conf_destroy(conf);
        return -1;
    }
    rd_kafka_poll_set_consumer(consumer->rk);

    consumer->rk_topics = rd_kafka_topic_partition_list_new(1);
    if (!consumer->rk_topics) goto fail;
    int partition = k->partition >= 0 ? k->partition : RD_KAFKA_PARTITION_UA;
    rd_kafka_topic_partition_t *tp =
        rd_kafka_topic_partition_list_add(consumer->rk_topics, k->topic, partition);
    rd_kafka_resp_err_t err;
    if (k->partition >= 0) {
        tp->offset = k->start_offset < 0 ? RD_KAFKA_OFFSET_STORED : k->start_offset;
        err = rd_kafka_assign(consumer->rk, consumer->rk_topics);
    } else {
        err = rd_kafka_subscribe(consumer->rk, consumer->rk_topics);
    }
    if (err == RD_KAFKA_RESP_ERR_NO_ERROR) return 0;

fail:
    if (consumer->rk_topics) rd_kafka_topic_partition_list_destroy(consumer->rk_topics);
    rd_kafka_destroy(consumer->rk);
    consumer->rk = NULL;
    consumer->rk_topics = NULL;
    return -1;
}
#endif /* HAVE_RDKAFKA */

/** @brief 1 when @p source has a backend in this build. */
static int stream_source_supported(GV_StreamSource source) {
#ifdef HAVE_RDKAFKA
    if (source == GV_STREAM_KAFKA) return 1;
#endif
    return source == GV_STREAM_TEST_SYNTHETIC;
}

GV_StreamConsumer *stream_create(GV_Database *db, const GV_StreamConfig *config) {
    if (!db) return NULL;

    const GV_StreamConfig *cfg = config ? config : &DEFAULT_CONFIG;
    if (!stream_source_supported(cfg->source)) return NULL;

    GV_StreamConsumer *consumer = gv_calloc(1, sizeof(GV_StreamConsumer));
    if (!consumer) return NULL;

    consumer->config = *cfg;
    consumer->db = db;
    consumer->state = GV_STREAM_STOPPED;
    consumer->extractor = default_extractor;

    if (pthread_mutex_init(&consumer->mutex, NULL) != 0) {
        gv_free(consumer);
        return NULL;
    }

    if (pthread_cond_init(&consumer->state_cond, NULL) != 0) {
        pthread_mutex_destroy(&consumer->mutex);
        gv_free(consumer);
        return NULL;
    }

#ifdef HAVE_RDKAFKA
    if (consumer->config.source == GV_STREAM_KAFKA && stream_kafka_open(consumer) != 0) {
        pthread_cond_destroy(&consumer->state_cond);
        pthread_mutex_destroy(&consumer->mutex);
        gv_free(consumer);
        return NULL;
    }
#endif

    return consumer;
}

void stream_destroy(GV_StreamConsumer *consumer) {
    if (!consumer) return;

    stream_stop(consumer);

#ifdef HAVE_RDKAFKA
    if (consumer->rk) {
        rd_kafka_consumer_close(consumer->rk);
        if (consumer->rk_topics) {
            rd_kafka_topic_partition_list_destroy(consumer->rk_topics);
            consumer->rk_topics = NULL;
        }
        rd_kafka_destroy(consumer->rk);
        consumer->rk = NULL;
    }
#endif

    pthread_cond_destroy(&consumer->state_cond);
    pthread_mutex_destroy(&consumer->mutex);
    gv_free(consumer);
}

int stream_start(GV_StreamConsumer *consumer) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);

    if (consumer->thread_running || !stream_source_supported(consumer->config.source)) {
        pthread_mutex_unlock(&consumer->mutex);
        return -1;
    }
#ifdef HAVE_RDKAFKA
    if (consumer->config.source == GV_STREAM_KAFKA && !consumer->rk) {
        pthread_mutex_unlock(&consumer->mutex);
        return -1;
    }
#endif

    __atomic_store_n(&consumer->stop_requested, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&consumer->pause_requested, 0, __ATOMIC_SEQ_CST);
    consumer->thread_running = 1;

    pthread_mutex_unlock(&consumer->mutex);

    if (pthread_create(&consumer->consumer_thread, NULL, consumer_thread_func, consumer) != 0) {
        pthread_mutex_lock(&consumer->mutex);
        consumer->thread_running = 0;
        pthread_mutex_unlock(&consumer->mutex);
        return -1;
    }

    return 0;
}

int stream_stop(GV_StreamConsumer *consumer) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);

    if (!consumer->thread_running) {
        pthread_mutex_unlock(&consumer->mutex);
        return 0;
    }

    __atomic_store_n(&consumer->stop_requested, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&consumer->pause_requested, 0, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&consumer->state_cond);

    pthread_mutex_unlock(&consumer->mutex);

    pthread_join(consumer->consumer_thread, NULL);

    pthread_mutex_lock(&consumer->mutex);
    consumer->thread_running = 0;
    pthread_mutex_unlock(&consumer->mutex);

    return 0;
}

int stream_pause(GV_StreamConsumer *consumer) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);

    if (!consumer->thread_running || consumer->state != GV_STREAM_RUNNING) {
        pthread_mutex_unlock(&consumer->mutex);
        return -1;
    }

    __atomic_store_n(&consumer->pause_requested, 1, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&consumer->state_cond);

    pthread_mutex_unlock(&consumer->mutex);
    return 0;
}

int stream_resume(GV_StreamConsumer *consumer) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);

    if (!consumer->thread_running) {
        pthread_mutex_unlock(&consumer->mutex);
        return -1;
    }

    __atomic_store_n(&consumer->pause_requested, 0, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&consumer->state_cond);

    pthread_mutex_unlock(&consumer->mutex);
    return 0;
}

int stream_set_extractor(GV_StreamConsumer *consumer, GV_VectorExtractor extractor,
                             void *user_data) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);
    consumer->extractor = extractor ? extractor : default_extractor;
    consumer->extractor_user_data = user_data;
    pthread_mutex_unlock(&consumer->mutex);

    return 0;
}

int stream_set_handler(GV_StreamConsumer *consumer, GV_StreamMessageHandler handler,
                           void *user_data) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);
    consumer->handler = handler;
    consumer->handler_user_data = user_data;
    pthread_mutex_unlock(&consumer->mutex);

    return 0;
}

GV_StreamState stream_get_state(GV_StreamConsumer *consumer) {
    if (!consumer) return (GV_StreamState)-1;

    pthread_mutex_lock(&consumer->mutex);
    GV_StreamState state = consumer->state;
    pthread_mutex_unlock(&consumer->mutex);

    return state;
}

int stream_get_stats(GV_StreamConsumer *consumer, GV_StreamStats *stats) {
    if (!consumer || !stats) return -1;

    pthread_mutex_lock(&consumer->mutex);
    *stats = consumer->stats;
    pthread_mutex_unlock(&consumer->mutex);

    return 0;
}

int stream_reset_stats(GV_StreamConsumer *consumer) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);
    memset(&consumer->stats, 0, sizeof(consumer->stats));
    pthread_mutex_unlock(&consumer->mutex);

    return 0;
}

int stream_commit(GV_StreamConsumer *consumer) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);
    int64_t offset = consumer->stats.current_offset;
#ifdef HAVE_RDKAFKA
    rd_kafka_t *rk = consumer->rk;
#endif
    pthread_mutex_unlock(&consumer->mutex);

#ifdef HAVE_RDKAFKA
    if (rk) {
        rd_kafka_resp_err_t err = rd_kafka_commit(rk, NULL, 0);
        if (err != RD_KAFKA_RESP_ERR_NO_ERROR && err != RD_KAFKA_RESP_ERR__NO_OFFSET) return -1;
    }
#endif
    pthread_mutex_lock(&consumer->mutex);
    consumer->committed_offset = offset;
    pthread_mutex_unlock(&consumer->mutex);
    return 0;
}

int stream_seek(GV_StreamConsumer *consumer, int64_t offset) {
    if (!consumer) return -1;

    pthread_mutex_lock(&consumer->mutex);
    consumer->stats.current_offset = offset;
    pthread_mutex_unlock(&consumer->mutex);

    return 0;
}

int stream_seek_beginning(GV_StreamConsumer *consumer) {
    return stream_seek(consumer, 0);
}

int stream_seek_end(GV_StreamConsumer *consumer) {
    return stream_seek(consumer, -1);
}
