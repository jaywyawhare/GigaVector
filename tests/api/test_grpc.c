#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include "api/grpc.h"
#include "index/ivfdisk.h"
#include "storage/database.h"
#include "../test_tmp.h"
#include <math.h>
#include <stdint.h>
#ifndef _WIN32
#include <errno.h>
#include <pthread.h>
#include <sys/time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include "api/rest_handlers.h"
#include "core/utils.h"
#endif

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_grpc_config_init(void) {
    GV_GrpcConfig config;
    memset(&config, 0xFF, sizeof(config));
    grpc_config_init(&config);

    ASSERT(config.port == 50051, "default port should be 50051");
    ASSERT(config.bind_address != NULL, "default bind_address should not be NULL");
    ASSERT(strcmp(config.bind_address, "0.0.0.0") == 0, "default bind_address should be 0.0.0.0");
    ASSERT(config.max_connections > 0, "default max_connections should be positive");
    ASSERT(config.max_message_bytes > 0, "default max_message_bytes should be positive");
    ASSERT(config.thread_pool_size > 0, "default thread_pool_size should be positive");
    ASSERT(config.enable_compression == 0, "default enable_compression should be 0");
    return 0;
}

static int test_grpc_config_init_idempotent(void) {
    GV_GrpcConfig c1, c2;
    memset(&c1, 0, sizeof(c1));
    memset(&c2, 0, sizeof(c2));
    grpc_config_init(&c1);
    grpc_config_init(&c2);
    ASSERT(c1.port == c2.port, "port should match on repeated init");
    ASSERT(c1.max_connections == c2.max_connections, "max_connections should match");
    ASSERT(c1.thread_pool_size == c2.thread_pool_size, "thread_pool_size should match");
    return 0;
}

static int test_grpc_create_destroy(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");

    GV_GrpcConfig config;
    grpc_config_init(&config);

    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create should succeed");

    grpc_destroy(server);
    db_close(db);

    grpc_destroy(NULL);
    return 0;
}

static int test_grpc_create_null_db(void) {
    GV_GrpcConfig config;
    grpc_config_init(&config);

    GV_GrpcServer *server = grpc_create(NULL, &config);
    ASSERT(server == NULL, "grpc_create with NULL db should return NULL");
    return 0;
}

static int test_grpc_is_running_before_start(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");

    GV_GrpcConfig config;
    grpc_config_init(&config);

    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create should succeed");

    int running = grpc_is_running(server);
    ASSERT(running == 0, "server should not be running before start");

    ASSERT(grpc_is_running(NULL) == 0, "is_running(NULL) should return 0");

    grpc_destroy(server);
    db_close(db);
    return 0;
}

static int test_grpc_error_string_all_codes(void) {
    const char *s;

    s = grpc_error_string(GV_GRPC_OK);
    ASSERT(s != NULL, "error_string for OK should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_NULL);
    ASSERT(s != NULL, "error_string for ERROR_NULL should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_CONFIG);
    ASSERT(s != NULL, "error_string for ERROR_CONFIG should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_RUNNING);
    ASSERT(s != NULL, "error_string for ERROR_RUNNING should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_NOT_RUNNING);
    ASSERT(s != NULL, "error_string for ERROR_NOT_RUNNING should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_START);
    ASSERT(s != NULL, "error_string for ERROR_START should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_MEMORY);
    ASSERT(s != NULL, "error_string for ERROR_MEMORY should not be NULL");

    s = grpc_error_string(GV_GRPC_ERROR_BIND);
    ASSERT(s != NULL, "error_string for ERROR_BIND should not be NULL");

    s = grpc_error_string(-999);
    ASSERT(s != NULL, "error_string for unknown code should not be NULL");
    return 0;
}

static int test_grpc_error_strings_distinct(void) {
    const char *ok = grpc_error_string(GV_GRPC_OK);
    const char *null_err = grpc_error_string(GV_GRPC_ERROR_NULL);
    ASSERT(strcmp(ok, null_err) != 0, "OK and ERROR_NULL should have different messages");

    const char *config_err = grpc_error_string(GV_GRPC_ERROR_CONFIG);
    const char *bind_err = grpc_error_string(GV_GRPC_ERROR_BIND);
    ASSERT(strcmp(config_err, bind_err) != 0, "ERROR_CONFIG and ERROR_BIND should differ");
    return 0;
}

static int test_grpc_encode_search_request(void) {
    float query[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint8_t buf[1024];
    size_t out_len = 0;

    int rc = grpc_encode_search_request(query, 4, 10, 0, buf, sizeof(buf), &out_len);
    ASSERT(rc == 0, "encode_search_request should succeed");
    ASSERT(out_len > 0, "encoded length should be > 0");

    float *decoded_query = NULL;
    size_t decoded_dim = 0, decoded_k = 0;
    int decoded_dist_type = -1;

    rc = grpc_decode_search_request(buf, out_len,
                                        &decoded_query, &decoded_dim, &decoded_k, &decoded_dist_type);
    ASSERT(rc == 0, "decode_search_request should succeed");
    ASSERT(decoded_dim == 4, "decoded dimension should be 4");
    ASSERT(decoded_k == 10, "decoded k should be 10");
    ASSERT(decoded_dist_type == 0, "decoded distance_type should be 0");
    ASSERT(decoded_query != NULL, "decoded query should not be NULL");

    for (size_t i = 0; i < 4; i++) {
        ASSERT(decoded_query[i] == query[i], "decoded query values should match");
    }

    gv_free(decoded_query);
    return 0;
}

static int test_grpc_encode_search_request_large_k(void) {
    float query[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    uint8_t buf[2048];
    size_t out_len = 0;

    int rc = grpc_encode_search_request(query, 8, 1000, 1, buf, sizeof(buf), &out_len);
    ASSERT(rc == 0, "encode with large k should succeed");
    ASSERT(out_len > 0, "encoded length should be > 0");

    float *decoded_query = NULL;
    size_t decoded_dim = 0, decoded_k = 0;
    int decoded_dist_type = -1;

    rc = grpc_decode_search_request(buf, out_len,
                                        &decoded_query, &decoded_dim, &decoded_k, &decoded_dist_type);
    ASSERT(rc == 0, "decode should succeed");
    ASSERT(decoded_dim == 8, "decoded dimension should be 8");
    ASSERT(decoded_k == 1000, "decoded k should be 1000");
    ASSERT(decoded_dist_type == 1, "decoded distance_type should be 1");

    gv_free(decoded_query);
    return 0;
}

static int test_grpc_encode_search_request_small_buf(void) {
    float query[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint8_t buf[4];
    size_t out_len = 0;

    int rc = grpc_encode_search_request(query, 4, 10, 0, buf, sizeof(buf), &out_len);
    ASSERT(rc != 0, "encode with too-small buffer should fail");
    return 0;
}

static int test_grpc_decode_search_request_invalid(void) {
    float *query = NULL;
    size_t dim = 0, k = 0;
    int dist_type = 0;

    uint8_t short_buf[4] = {0x00, 0x00, 0x00, 0x04};
    int rc = grpc_decode_search_request(short_buf, sizeof(short_buf),
                                            &query, &dim, &k, &dist_type);
    ASSERT(rc != 0, "decode of too-short data should fail");

    uint8_t dummy[1] = {0};
    rc = grpc_decode_search_request(dummy, 0, &query, &dim, &k, &dist_type);
    ASSERT(rc != 0, "decode with zero length should fail");

    rc = grpc_decode_search_request(NULL, 10, &query, &dim, &k, &dist_type);
    ASSERT(rc != 0, "decode with NULL buffer should fail");

    uint8_t trunc_buf[12] = {0};
    trunc_buf[3] = 100;
    rc = grpc_decode_search_request(trunc_buf, sizeof(trunc_buf),
                                        &query, &dim, &k, &dist_type);
    ASSERT(rc != 0, "decode with truncated payload should fail");
    return 0;
}

static int test_grpc_encode_add_request(void) {
    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint8_t buf[1024];
    size_t out_len = 0;

    int rc = grpc_encode_add_request(data, 4, buf, sizeof(buf), &out_len);
    ASSERT(rc == 0, "encode_add_request should succeed");
    ASSERT(out_len > 0, "encoded length should be > 0");
    return 0;
}

static int test_grpc_encode_add_request_small_buf(void) {
    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint8_t buf[2];
    size_t out_len = 0;

    int rc = grpc_encode_add_request(data, 4, buf, sizeof(buf), &out_len);
    ASSERT(rc != 0, "encode_add_request with too-small buffer should fail");
    return 0;
}

static int test_grpc_encode_ivfdisk_train_request(void) {
    float data[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    uint8_t buf[64];
    size_t out_len = 0;

    int rc = grpc_encode_ivfdisk_train_request(data, 2, 4, buf, sizeof(buf), &out_len);
    ASSERT(rc == 0, "encode ivfdisk train should succeed");
    ASSERT(out_len == 8 + 2 * 4 * sizeof(float), "payload length");
    return 0;
}

static int test_grpc_client_ivfdisk_train(void) {
#ifndef _WIN32
    char db_path[256];
    if (gv_test_make_temp_path(db_path, sizeof(db_path), "gv_grpc_ivf", ".gv") != 0) return 0;
    remove(db_path);

    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    cfg.nlist = 4;
    cfg.nprobe = 2;

    GV_Database *db = db_open_with_ivfdisk_config(db_path, 4, GV_INDEX_TYPE_IVFDISK, &cfg);
    ASSERT(db != NULL, "open ivfdisk db");

    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.port = 50178;
    config.bind_address = "127.0.0.1";
    config.allow_unauthenticated = 1;

    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create");

    if (grpc_start(server) != 0) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        grpc_destroy(server);
        db_close(db);
        remove(db_path);
        return 0;
    }

    float train[16] = {
        0.f, 0.f, 0.f, 0.f,
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        1.f, 1.f, 0.f, 0.f,
    };
    int rc = grpc_client_ivfdisk_train("127.0.0.1", 50178, train, 4, 4, 5000);
    ASSERT(rc == 0, "client ivfdisk train should succeed");

    float v[4] = {0.1f, 0.1f, 0.f, 0.f};
    ASSERT(db_add_vector(db, v, 4) == 0, "insert after remote train");

    grpc_stop(server);
    grpc_destroy(server);
    db_close(db);
    remove(db_path);
    return 0;
#else
    printf("(SKIPPED - POSIX gRPC client not available on Windows)\n");
    return 0;
#endif
}

static int test_grpc_get_stats_initial(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");

    GV_GrpcConfig config;
    grpc_config_init(&config);

    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create should succeed");

    GV_GrpcStats stats;
    memset(&stats, 0xFF, sizeof(stats));
    int rc = grpc_get_stats(server, &stats);
    ASSERT(rc == 0, "get_stats should succeed");
    ASSERT(stats.total_requests == 0, "initial total_requests should be 0");
    ASSERT(stats.active_connections == 0, "initial active_connections should be 0");
    ASSERT(stats.bytes_sent == 0, "initial bytes_sent should be 0");
    ASSERT(stats.bytes_received == 0, "initial bytes_received should be 0");
    ASSERT(stats.errors == 0, "initial errors should be 0");

    grpc_destroy(server);
    db_close(db);
    return 0;
}

static int test_grpc_get_stats_null(void) {
    GV_GrpcStats stats;
    int rc = grpc_get_stats(NULL, &stats);
    ASSERT(rc == -1, "get_stats(NULL) should return -1");
    return 0;
}

static int test_grpc_start_stop(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");

    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.port = 0;

    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create should succeed");

    int rc = grpc_start(server);
    if (rc != 0) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        grpc_destroy(server);
        db_close(db);
        return 0;
    }

    int running = grpc_is_running(server);
    ASSERT(running == 1, "server should be running after start");

    rc = grpc_start(server);
    ASSERT(rc != 0, "starting already-running server should fail");

    rc = grpc_stop(server);
    ASSERT(rc == 0, "grpc_stop should succeed");

    running = grpc_is_running(server);
    ASSERT(running == 0, "server should not be running after stop");

    rc = grpc_stop(server);
    ASSERT(rc != 0, "stopping already-stopped server should fail");

    grpc_destroy(server);
    db_close(db);
    return 0;
}

static int test_grpc_stop_null(void) {
    int rc = grpc_stop(NULL);
    ASSERT(rc != 0, "grpc_stop(NULL) should fail");

    rc = grpc_start(NULL);
    ASSERT(rc != 0, "grpc_start(NULL) should fail");
    return 0;
}

static int test_grpc_msg_type_values(void) {
    ASSERT(GV_MSG_ADD_VECTOR == 1, "GV_MSG_ADD_VECTOR should be 1");
    ASSERT(GV_MSG_SEARCH == 2, "GV_MSG_SEARCH should be 2");
    ASSERT(GV_MSG_DELETE == 3, "GV_MSG_DELETE should be 3");
    ASSERT(GV_MSG_UPDATE == 4, "GV_MSG_UPDATE should be 4");
    ASSERT(GV_MSG_GET == 5, "GV_MSG_GET should be 5");
    ASSERT(GV_MSG_BATCH_ADD == 6, "GV_MSG_BATCH_ADD should be 6");
    ASSERT(GV_MSG_BATCH_SEARCH == 7, "GV_MSG_BATCH_SEARCH should be 7");
    ASSERT(GV_MSG_STATS == 8, "GV_MSG_STATS should be 8");
    ASSERT(GV_MSG_HEALTH == 9, "GV_MSG_HEALTH should be 9");
    ASSERT(GV_MSG_SAVE == 10, "GV_MSG_SAVE should be 10");
    ASSERT(GV_MSG_IVFDISK_TRAIN == 11, "GV_MSG_IVFDISK_TRAIN should be 11");
    ASSERT(GV_MSG_RESPONSE == 128, "GV_MSG_RESPONSE should be 128");
    return 0;
}

static int test_grpc_search_ef(void) {
#ifndef _WIN32
    enum { N = 3000, DIM = 24, NQ = 30 };
    static float rows[(N + NQ) * DIM];
    uint64_t seed = 7;
    for (size_t i = 0; i < (N + NQ) * DIM; i++) rows[i] = (float)(gv_test_xorshift64(&seed) % 1000) / 1000.0f;
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL && db_add_vectors(db, rows, N, DIM) == 0 && db_wait_indexed(db) == 0, "create graph");
    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.port = 50183;
    config.bind_address = "127.0.0.1";
    config.allow_unauthenticated = 1;
    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create should succeed");
    if (grpc_start(server) != 0) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        grpc_destroy(server);
        db_close(db);
        return 0;
    }
    const size_t efs[2] = {1, 2000};
    int hits[2] = {0, 0};
    for (size_t q = 0; q < NQ; q++) {
        const float *query = rows + (N + q) * DIM;
        float d;
        size_t best = 0;
        gv_test_nearest_l2(rows, N, DIM, query, 1, &d, &best);
        for (int e = 0; e < 2; e++) {
            GV_GrpcSearchResponse resp;
            ASSERT(grpc_client_search_ef("127.0.0.1", 50183, NULL, query, DIM, 1, 0, efs[e], &resp, 5000) == 1, "search with ef");
            hits[e] += resp.indices[0] == best;
            grpc_search_response_free(&resp);
        }
    }
    ASSERT(hits[1] == NQ && hits[0] < NQ, "a wide beam finds what a narrow one misses");
    GV_GrpcSearchResponse resp;
    ASSERT(grpc_client_search_ef("127.0.0.1", 50183, NULL, rows, DIM, 1, 0, 65537, &resp, 5000) == -1, "ef over the limit");
    grpc_stop(server);
    grpc_destroy(server);
    db_close(db);
#endif
    return 0;
}

static int test_grpc_client_search(void) {
#ifndef _WIN32
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");

    float v[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    ASSERT(db_add_vector(db, v, 4) == 0, "add vector for remote search");

    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.port = 50177;
    config.bind_address = "127.0.0.1";
    config.allow_unauthenticated = 1;

    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create should succeed");

    if (grpc_start(server) != 0) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        grpc_destroy(server);
        db_close(db);
        return 0;
    }

    float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_GrpcSearchResponse resp;
    memset(&resp, 0, sizeof(resp));
    int found = grpc_client_search("127.0.0.1", 50177, q, 4, 1, 0, &resp, 5000);
    ASSERT(found == 1, "client search should return one hit");
    ASSERT(resp.count == 1, "response count should be 1");
    ASSERT(resp.indices != NULL && resp.indices[0] == 0, "remote search returns vector index 0");

    grpc_search_response_free(&resp);
    grpc_stop(server);
    grpc_destroy(server);
    db_close(db);
    return 0;
#else
    printf("(SKIPPED - POSIX gRPC client not available on Windows)\n");
    return 0;
#endif
}

static int test_grpc_decode_rejects_nan(void) {
    float query[2] = {1.0f, NAN};
    uint8_t buf[64];
    size_t out_len = 0;
    ASSERT(grpc_encode_search_request(query, 2, 1, 0, buf, sizeof(buf), &out_len) == 0, "encode");
    float *decoded = NULL;
    size_t dim = 0, k = 0;
    int dist = 0;
    ASSERT(grpc_decode_search_request(buf, out_len, &decoded, &dim, &k, &dist) != 0,
           "NaN query must be rejected at decode");
    ASSERT(decoded == NULL, "no buffer on rejection");
    return 0;
}

#ifndef _WIN32
/** @brief Dispatch one frame through the fuzz entry and read the response payload. */
static int grpc_roundtrip_fuzz(GV_GrpcServer *server, uint8_t type, const uint8_t *payload,
                               size_t len, uint8_t *resp, size_t cap, size_t *resp_len) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
    GV_GrpcMessage msg;
    memset(&msg, 0, sizeof(msg));
    msg.length = (uint32_t)(5 + len);
    msg.msg_type = type;
    msg.request_id = 7;
    msg.payload = (uint8_t *)payload;
    msg.payload_len = len;
    int rc = grpc_fuzz_dispatch_message(server, sv[0], &msg);
    close(sv[0]);
    uint8_t frame[4096];
    ssize_t n = rc == 0 ? read(sv[1], frame, sizeof(frame)) : -1;
    close(sv[1]);
    if (n < 9 || (size_t)n - 9 > cap) return -1;
    *resp_len = (size_t)n - 9;
    memcpy(resp, frame + 9, *resp_len);
    return 0;
}

static int test_grpc_wide_ids_and_nan_dispatch(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");
    float v[2] = {1.0f, 0.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "add vector");

    GV_GrpcConfig config;
    grpc_config_init(&config);
    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create");

    uint8_t req[64], resp[256];
    size_t len = 0, rlen = 0;
    ASSERT(grpc_encode_search_request(v, 2, 1, 0, req, sizeof(req), &len) == 0, "encode");
    ASSERT(grpc_roundtrip_fuzz(server, GV_MSG_SEARCH | GV_MSG_FLAG_WIDE_IDS, req, len,
                               resp, sizeof(resp), &rlen) == 0, "wide search roundtrip");
    ASSERT(rlen == 4 + 12, "wide hit is 8-byte id + 4-byte distance");
    ASSERT(resp[3] == 1 && resp[4 + 7] == 0, "one hit with id 0");

    ASSERT(grpc_roundtrip_fuzz(server, GV_MSG_SEARCH, req, len, resp, sizeof(resp), &rlen) == 0,
           "narrow search roundtrip");
    ASSERT(rlen == 4 + 8, "legacy hit is 4-byte id + 4-byte distance");

    float bad[2] = {INFINITY, 0.0f};
    ASSERT(grpc_encode_add_request(bad, 2, req, sizeof(req), &len) == 0, "encode add");
    ASSERT(grpc_roundtrip_fuzz(server, GV_MSG_ADD_VECTOR, req, len, resp, sizeof(resp), &rlen) == 0,
           "add roundtrip");
    ASSERT(rlen >= 4 && (int32_t)(((uint32_t)resp[0] << 24) | ((uint32_t)resp[1] << 16) |
                                  ((uint32_t)resp[2] << 8) | resp[3]) != 0,
           "non-finite vector must be rejected");
    ASSERT(database_count(db) == 1, "rejected vector not stored");

    grpc_destroy(server);
    db_close(db);
    return 0;
}

static int test_grpc_fail_closed_and_token(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "create test database");
    float v[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    ASSERT(db_add_vector(db, v, 4) == 0, "add vector");

    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.port = 50179;
    config.bind_address = "127.0.0.1";
    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create");
    if (grpc_start(server) != 0) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        grpc_destroy(server);
        db_close(db);
        return 0;
    }
    GV_GrpcSearchResponse resp;
    ASSERT(grpc_client_search("127.0.0.1", 50179, v, 4, 1, 0, &resp, 5000) < 0,
           "no credentials configured: search must fail closed");
    grpc_destroy(server);

    config.port = 50180;
    config.auth_token = "s3cret-token";
    server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create with token");
    if (grpc_start(server) != 0) {
        grpc_destroy(server);
        db_close(db);
        return 0;
    }
    ASSERT(grpc_client_search_auth("127.0.0.1", 50180, "wrong", v, 4, 1, 0, &resp, 5000) < 0,
           "wrong token rejected");
    ASSERT(grpc_client_search_auth("127.0.0.1", 50180, "s3cret-token", v, 4, 1, 0, &resp, 5000) == 1,
           "correct token searches");
    ASSERT(resp.indices[0] == 0, "hit id 0");
    grpc_search_response_free(&resp);
    grpc_destroy(server);
    db_close(db);
    return 0;
}

/** @brief Status of a gRPC SAVE to @p path. */
static int32_t save_over_grpc(GV_GrpcServer *server, const char *path) {
    uint8_t resp[300];
    size_t n = 0;
    if (grpc_roundtrip_fuzz(server, GV_MSG_SAVE, (const uint8_t *)path, strlen(path), resp, sizeof(resp), &n) != 0 || n < 4) {
        return -99;
    }
    return (int32_t)gv_get_u32_be(resp);
}

/** @brief Status of a REST POST /save to @p path. */
static int save_over_rest(GV_Database *db, const char *dir, const char *path) {
    GV_ServerConfig cfg;
    server_config_init(&cfg);
    cfg.data_dir = dir;
    GV_HandlerContext ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.db = db;
    ctx.config = &cfg;
    char body[256];
    snprintf(body, sizeof(body), "{\"filepath\":\"%s\"}", path);
    GV_HttpRequest req;
    memset(&req, 0, sizeof(req));
    req.method = GV_HTTP_POST;
    req.url = "/save";
    req.body = body;
    req.body_length = strlen(body);
    GV_HttpResponse *resp = rest_route(&ctx, &req);
    int status = resp ? (int)resp->status : 0;
    rest_response_free(resp);
    return status;
}

static int test_grpc_save_keeps_database_files(void) {
    static const char *const refused[] = {
        "live.gvdb.wal", "./live.gvdb.wal", "live.gvdb.wal.ckptgen", "live.gvdb.text", "live.gvdb.ids",
        "live.gvdb.ids.g3", "live.gvdb.diskann", "live.gvdb.ivfdisk/x", "collections/x.gvdb",
        "Collections/x.gvdb", "sub/collections/x.gvdb", "../x.gvdb", "/x.gvdb",
        "./live.gvdb.ids", ".//live.gvdb.text", "live.gvdb.diskann/", "././/live.gvdb.lock/.", "LIVE.gvdb.IDS",
        "./Live.gvdb.ivfdisk//x", "live.gvdb.repl", ".", "./",
    };
    char dir[256], coll[300], live[300], wal[320], snap[300];
    ASSERT(gv_test_make_temp_path(dir, sizeof(dir), "gv_grpc_save", "") == 0, "temp path");
    snprintf(coll, sizeof(coll), "%s/collections", dir);
    snprintf(live, sizeof(live), "%s/live.gvdb", dir);
    snprintf(wal, sizeof(wal), "%s/live.gvdb.wal", dir);
    snprintf(snap, sizeof(snap), "%s/live.gvdb.bak", dir);
    ASSERT(gv_test_mkdir(dir) == 0 && gv_test_mkdir(coll) == 0, "make directories");

    GV_Database *db = db_open(live, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    float v[2] = {1.0f, 0.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "add");
    size_t before = 0, after = 0;
    unsigned char *was = gv_test_read_file(wal, &before);
    ASSERT(was != NULL && before > 0, "the row is in the log");

    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.data_dir = dir;
    GV_GrpcServer *server = grpc_create(db, &config);
    ASSERT(server != NULL, "grpc_create");
    int bad = 0;
    for (size_t i = 0; i < sizeof(refused) / sizeof(refused[0]); i++) {
        int32_t g = save_over_grpc(server, refused[i]);
        int r = save_over_rest(db, dir, refused[i]);
        if (g != -1 || r != 400) {
            fprintf(stderr, "FAIL: save to %s: grpc %d, rest %d\n", refused[i], (int)g, r);
            bad++;
        }
    }
    unsigned char *now = gv_test_read_file(wal, &after);
    if (!now || after != before || memcmp(was, now, before) != 0) {
        fprintf(stderr, "FAIL: a save replaced the write-ahead log\n");
        bad++;
    }
    free(was);
    free(now);
    if (save_over_grpc(server, "live.gvdb.bak") != 0 || !gv_test_file_exists(snap) ||
        save_over_rest(db, dir, ".//live.gvdb.bak") != 200 || save_over_grpc(server, "live.gvdb") != 0) {
        fprintf(stderr, "FAIL: snapshots and the database file itself can be saved to\n");
        bad++;
    }
    grpc_destroy(server);
    db_close(db);
    gv_test_remove_db(live);
    gv_test_remove_db(snap);
    rmdir(coll);
    rmdir(dir);
    return bad ? -1 : 0;
}

#define SLOW_QUERIES 64u
#define SLOW_ROWS 1024u
#define SLOW_REPLY (9 + 4 + SLOW_QUERIES * 4 + (size_t)SLOW_QUERIES * SLOW_ROWS * 12)

/** @brief A server on @p port whose batch search answers SLOW_REPLY bytes, or NULL. */
static GV_GrpcServer *slow_reader_server(GV_Database **db, uint16_t port, uint32_t timeout_ms) {
    *db = db_open(NULL, 1, GV_INDEX_TYPE_FLAT);
    for (unsigned i = 0; *db && i < SLOW_ROWS; i++) {
        float v = (float)i;
        if (db_add_vector(*db, &v, 1) != 0) return NULL;
    }
    GV_GrpcConfig config;
    grpc_config_init(&config);
    config.port = port;
    config.bind_address = "127.0.0.1";
    config.allow_unauthenticated = 1;
    config.request_timeout_ms = timeout_ms;
    config.thread_pool_size = 1;
    GV_GrpcServer *server = *db ? grpc_create(*db, &config) : NULL;
    if (server && grpc_start(server) != 0) {
        grpc_destroy(server);
        return NULL;
    }
    return server;
}

/** @brief Connect with a small receive window and send @p n batch searches without reading an answer. */
static int slow_reader_connect(uint16_t port, int n) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    int small = 4096;
    struct timeval tv = {5, 0};
    struct sockaddr_in to;
    memset(&to, 0, sizeof(to));
    to.sin_family = AF_INET;
    to.sin_port = htons(port);
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (connect(fd, (struct sockaddr *)&to, sizeof(to)) != 0) {
        close(fd);
        return -1;
    }
    uint8_t req[9 + 16 + SLOW_QUERIES * 4];
    memset(req, 0, sizeof(req));
    gv_put_u32_be(req, sizeof(req) - 4);
    req[4] = GV_MSG_BATCH_SEARCH | GV_MSG_FLAG_WIDE_IDS;
    gv_put_u32_be(req + 9, SLOW_QUERIES);
    gv_put_u32_be(req + 13, 1);
    gv_put_u32_be(req + 17, SLOW_ROWS);
    for (int i = 0; i < n; i++) {
        gv_put_u32_be(req + 5, (uint32_t)i);
        if (write(fd, req, sizeof(req)) != (ssize_t)sizeof(req)) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

/** @brief Read until @p want bytes, the end of the stream or a timeout; *@p ended is 1 when the peer closed. */
static size_t slow_reader_drain(int fd, size_t want, uint8_t head[9], int *ended) {
    static uint8_t buf[65536];
    size_t got = 0;
    *ended = 0;
    while (got < want) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            *ended = n == 0 || errno == ECONNRESET;
            break;
        }
        for (size_t i = got; i < 9 && i - got < (size_t)n; i++) head[i] = buf[i - got];
        got += (size_t)n;
    }
    return got;
}

/** @brief Wait until @p server took a request and closed every connection; -1 after a minute. */
static int wait_until_closed(const GV_GrpcServer *server) {
    GV_GrpcStats stats;
    for (int i = 0; i < 6000; i++) {
        if (grpc_get_stats(server, &stats) == 0 && stats.total_requests > 0 && stats.active_connections == 0) return 0;
        usleep(10000);
    }
    return -1;
}

static int test_grpc_cut_reply_closes_connection(void) {
    GV_Database *db = NULL;
    GV_GrpcServer *server = slow_reader_server(&db, 50181, 300);
    if (!server) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        db_close(db);
        return 0;
    }
    const int requests = 32;
    int fd = slow_reader_connect(50181, requests);
    ASSERT(fd >= 0, "connect and send");
    ASSERT(wait_until_closed(server) == 0, "the server gives up on the reader");
    uint8_t head[9];
    int ended = 0;
    size_t got = slow_reader_drain(fd, SIZE_MAX, head, &ended);
    close(fd);
    grpc_destroy(server);
    db_close(db);
    ASSERT(got > 0 && got < (size_t)requests * SLOW_REPLY, "the reader was too slow for every answer");
    ASSERT(ended, "a connection with a cut answer is closed");
    return 0;
}

static int test_grpc_write_deadline_starts_with_the_reply(void) {
    GV_Database *db = NULL;
    GV_GrpcServer *server = slow_reader_server(&db, 50182, 5000);
    if (!server) {
        printf("(SKIPPED - port binding may be restricted in this environment)\n");
        db_close(db);
        return 0;
    }
    pthread_rwlock_wrlock(&db->rwlock);
    int fd = slow_reader_connect(50182, 1);
    usleep(5500000);
    pthread_rwlock_unlock(&db->rwlock);
    ASSERT(fd >= 0, "connect and send");
    usleep(100000);
    uint8_t head[9] = {0};
    int ended = 0;
    size_t got = slow_reader_drain(fd, SLOW_REPLY, head, &ended);
    close(fd);
    grpc_destroy(server);
    db_close(db);
    ASSERT(got == SLOW_REPLY && gv_get_u32_be(head) + 4 == SLOW_REPLY, "a request that ran long still gets its whole answer");
    return 0;
}
#endif

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing grpc_config_init...", test_grpc_config_init},
        {"Testing grpc_config_init_idempotent...", test_grpc_config_init_idempotent},
        {"Testing grpc_create_destroy...", test_grpc_create_destroy},
        {"Testing grpc_create_null_db...", test_grpc_create_null_db},
        {"Testing grpc_is_running_before_start...", test_grpc_is_running_before_start},
        {"Testing grpc_error_string_all_codes...", test_grpc_error_string_all_codes},
        {"Testing grpc_error_strings_distinct...", test_grpc_error_strings_distinct},
        {"Testing grpc_encode_search_request...", test_grpc_encode_search_request},
        {"Testing grpc_encode_search_large_k...", test_grpc_encode_search_request_large_k},
        {"Testing grpc_encode_search_small_buf...", test_grpc_encode_search_request_small_buf},
        {"Testing grpc_decode_search_invalid...", test_grpc_decode_search_request_invalid},
        {"Testing grpc_encode_add_request...", test_grpc_encode_add_request},
        {"Testing grpc_encode_add_small_buf...", test_grpc_encode_add_request_small_buf},
        {"Testing grpc_encode_ivfdisk_train...", test_grpc_encode_ivfdisk_train_request},
        {"Testing grpc_get_stats_initial...", test_grpc_get_stats_initial},
        {"Testing grpc_get_stats_null...", test_grpc_get_stats_null},
        {"Testing grpc_start_stop...", test_grpc_start_stop},
        {"Testing grpc_stop_null...", test_grpc_stop_null},
        {"Testing grpc_msg_type_values...", test_grpc_msg_type_values},
        {"Testing grpc_client_search...", test_grpc_client_search},
        {"Testing grpc_client_search_ef...", test_grpc_search_ef},
        {"Testing grpc_client_ivfdisk_train...", test_grpc_client_ivfdisk_train},
        {"Testing grpc_decode_rejects_nan...", test_grpc_decode_rejects_nan},
#ifndef _WIN32
        {"Testing grpc_wide_ids_and_nan_dispatch...", test_grpc_wide_ids_and_nan_dispatch},
        {"Testing grpc_fail_closed_and_token...", test_grpc_fail_closed_and_token},
        {"Testing grpc_save_keeps_database_files...", test_grpc_save_keeps_database_files},
        {"Testing grpc_cut_reply_closes_connection...", test_grpc_cut_reply_closes_connection},
        {"Testing grpc_write_deadline_starts_with_the_reply...", test_grpc_write_deadline_starts_with_the_reply},
#endif
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        printf("  %s ", tests[i].name);
        if (tests[i].fn() == 0) {
            printf("OK\n");
            passed++;
        } else {
            printf("FAILED\n");
        }
    }
    printf("\n%d/%d tests passed\n", passed, n);
    return passed == n ? 0 : 1;
}
