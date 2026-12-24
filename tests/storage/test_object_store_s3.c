#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/http_client.h"
#include "core/log.h"
#include "core/memory.h"
#include "storage/object_store.h"
#include "storage/sigv4.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s (line %d)\n", (m), __LINE__); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

#define EMPTY_SHA "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

static void check_vector(const char *name, const GV_SigV4Request *req, const char *want) {
    char got[65] = "";
    int rc = gv_sigv4_signature(req, got);
    if (strcmp(got, want) != 0) printf("  got %s want %s\n", got, want);
    ASSERT(rc == 0 && strcmp(got, want) == 0, name);
}

static void test_sigv4_s3_vectors(void) {
    GV_SigV4Request r = {.access_key_id = "AKIAIOSFODNN7EXAMPLE",
                         .secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                         .region = "us-east-1", .service = "s3", .amz_date = "20130524T000000Z", .query = ""};
    const char *host = "examplebucket.s3.amazonaws.com";

    GV_SigV4Header get[] = {{"host", host}, {"range", "bytes=0-9"}, {"x-amz-content-sha256", EMPTY_SHA},
                            {"x-amz-date", "20130524T000000Z"}};
    r.method = "GET";
    r.path = "/test.txt";
    r.headers = get;
    r.num_headers = 4;
    r.payload_sha256 = EMPTY_SHA;
    check_vector("s3 vector: GET object with range", &r,
                 "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41");
    char *auth = gv_sigv4_authorization(&r);
    ASSERT(auth && strcmp(auth, "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
                                "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date,"
                                "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41") == 0,
           "authorization header layout");
    gv_free(auth);

    const char *put_sha = "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072";
    GV_SigV4Header put[] = {{"date", "Fri, 24 May 2013 00:00:00 GMT"}, {"host", host},
                            {"x-amz-content-sha256", put_sha}, {"x-amz-date", "20130524T000000Z"},
                            {"x-amz-storage-class", "REDUCED_REDUNDANCY"}};
    r.method = "PUT";
    r.path = "/test%24file.text";
    r.headers = put;
    r.num_headers = 5;
    r.payload_sha256 = put_sha;
    check_vector("s3 vector: PUT object", &r, "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd");
    char *enc = gv_sigv4_uri_encode("/test$file.text", 1);
    ASSERT(enc && strcmp(enc, r.path) == 0, "uri encoding of the PUT vector's key");
    gv_free(enc);

    GV_SigV4Header plain[] = {{"host", host}, {"x-amz-content-sha256", EMPTY_SHA}, {"x-amz-date", "20130524T000000Z"}};
    r.method = "GET";
    r.path = "/";
    r.headers = plain;
    r.num_headers = 3;
    r.payload_sha256 = EMPTY_SHA;
    r.query = "lifecycle=";
    check_vector("s3 vector: GET bucket lifecycle", &r,
                 "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543");
    r.query = "max-keys=2&prefix=J";
    check_vector("s3 vector: list objects", &r, "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7");
}

static void test_sigv4_suite_vectors(void) {
    GV_SigV4Header h[] = {{"host", "example.amazonaws.com"}, {"x-amz-date", "20150830T123600Z"}};
    GV_SigV4Request r = {.access_key_id = "AKIDEXAMPLE",
                         .secret_access_key = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
                         .region = "us-east-1", .service = "service", .amz_date = "20150830T123600Z",
                         .method = "GET", .path = "/", .query = "", .headers = h, .num_headers = 2,
                         .payload_sha256 = EMPTY_SHA};
    check_vector("suite vector: get-vanilla", &r, "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31");
    r.query = "Param1=value1&Param2=value2";
    check_vector("suite vector: get-vanilla-query-order-key-case", &r,
                 "b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500");
    r.query = "";
    r.method = "POST";
    check_vector("suite vector: post-vanilla", &r, "5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b");
    ASSERT(gv_sigv4_signature(NULL, (char[65]){0}) != 0, "NULL request refused");
}

#ifndef _WIN32
#include "fake_s3.h"

static char g_log[65536];
static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;

static void capture_log(int level, const char *file, int line, const char *msg, void *ctx) {
    (void)level; (void)file; (void)line; (void)ctx;
    pthread_mutex_lock(&g_log_mu);
    size_t n = strlen(g_log);
    snprintf(g_log + n, sizeof(g_log) - n, "%s\n", msg);
    pthread_mutex_unlock(&g_log_mu);
}

static GV_ObjectStore *open_fake(const FakeS3 *s, const char *secret, const char *token) {
    static _Thread_local char url[64];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u", (unsigned)s->port);
    GV_S3Config c = {.endpoint = url, .region = FAKE_S3_REGION, .bucket = FAKE_S3_BUCKET, .prefix = "pre fix/",
                     .access_key_id = FAKE_S3_AK, .secret_access_key = secret, .session_token = token,
                     .path_style = 1, .max_connections = 16, .retry_base_ms = 1, .timeout_ms = 5000};
    return object_store_open_s3(&c);
}

typedef struct {
    int count;
    uint64_t bytes;
    int64_t mtime;
    int odd;
} ListSeen;

static int on_key(void *arg, const char *key, uint64_t size, int64_t mtime) {
    ListSeen *l = (ListSeen *)arg;
    l->count++;
    l->bytes += size;
    l->mtime = mtime;
    if (strcmp(key, "list/a&b c+d%.bin") == 0) l->odd = 1;
    return 0;
}

static void test_roundtrip(FakeS3 *s, GV_ObjectStore *os) {
    char body[5000];
    for (size_t i = 0; i < sizeof(body); i++) body[i] = (char)(i * 31 + i / 251);
    const char *key = "dir/sub dir/k$y+\xc3\xa9.bin";
    ASSERT(object_store_put(os, key, body, sizeof(body)) == 0, "put");
    ASSERT(object_store_exists(os, key) == 1 && object_store_exists(os, "nope") == 0, "exists");
    void *got = NULL;
    size_t len = 0;
    ASSERT(object_store_get(os, key, &got, &len) == 0 && len == sizeof(body) && memcmp(got, body, len) == 0, "get");
    gv_free(got);
    char tag[GV_OBJECT_ETAG_MAX];
    ASSERT(object_store_get_tagged(os, "nope", &got, &len, tag) == GV_OBJECT_NOT_FOUND, "missing key reported");
    ASSERT(object_store_put(os, "empty", NULL, 0) == 0 && object_store_get(os, "empty", &got, &len) == 0 && len == 0,
           "empty object");
    gv_free(got);

    char buf[256];
    size_t n = 0;
    ASSERT(object_store_get_range(os, key, 100, 50, buf, &n) == 0 && n == 50 && memcmp(buf, body + 100, 50) == 0,
           "range");
    ASSERT(object_store_get_range(os, key, 4990, 50, buf, &n) == 0 && n == 10 && memcmp(buf, body + 4990, 10) == 0,
           "range past the end is short");
    ASSERT(object_store_get_range(os, key, 6000, 50, buf, &n) == 0 && n == 0, "range after the end is empty");
    ASSERT(object_store_get_range(os, "nope", 0, 5, buf, &n) == GV_OBJECT_NOT_FOUND, "range of a missing key");

    atomic_store(&s->delay_ms, 20);
    atomic_store(&s->max_inflight, 0);
    int before = atomic_load(&s->connections);
    char bufs[40][64];
    GV_ObjectRange r[40];
    for (int round = 0; round < 3; round++) {
        for (size_t i = 0; i < 40; i++)
            r[i] = (GV_ObjectRange){.key = key, .off = i * 100, .len = 64, .buf = bufs[i]};
        int ok = object_store_get_ranges(os, r, 40) == 0;
        for (size_t i = 0; i < 40; i++) ok = ok && r[i].got == 64 && memcmp(bufs[i], body + i * 100, 64) == 0;
        ASSERT(ok, "batch of 40 ranges");
    }
    atomic_store(&s->delay_ms, 0);
    int peak = atomic_load(&s->max_inflight);
    ASSERT(peak > 4 && peak <= 16, "batch runs concurrently within max_connections");
    ASSERT(atomic_load(&s->connections) - before <= 16, "connections are reused across batches");
    ASSERT(object_store_delete(os, key) == 0 && object_store_exists(os, key) == 0, "delete");
}

static void test_conditional(FakeS3 *s, GV_ObjectStore *os) {
    char t1[GV_OBJECT_ETAG_MAX], t2[GV_OBJECT_ETAG_MAX];
    ASSERT(object_store_put_if_absent(os, "cas", "one", 3, t1) == 0, "put if absent creates");
    ASSERT(object_store_put_if_absent(os, "cas", "two", 3, NULL) == GV_OBJECT_CONFLICT, "put if absent refuses");
    ASSERT(object_store_put_if_match(os, "cas", "two", 3, t1, t2) == 0 && strcmp(t1, t2) != 0, "put if match");
    ASSERT(object_store_put_if_match(os, "cas", "bad", 3, t1, NULL) == GV_OBJECT_CONFLICT, "stale tag refused");
    ASSERT(object_store_put_if_match(os, "gone", "bad", 3, t1, NULL) == GV_OBJECT_CONFLICT, "if match on a missing key");
    atomic_store(&s->fail_after_apply, 1);
    ASSERT(object_store_put_if_match(os, "cas", "three", 5, t2, NULL) == GV_OBJECT_ERROR,
           "a conflict after a failed attempt is reported as unknown");
}

static void test_faults(FakeS3 *s, GV_ObjectStore *os) {
    char body[4096], buf[4096];
    for (size_t i = 0; i < sizeof(body); i++) body[i] = (char)(i * 7);
    ASSERT(object_store_put(os, "f", body, sizeof(body)) == 0, "put for faults");
    size_t n = 0;
    int before = atomic_load(&s->requests);
    atomic_store(&s->fail_next, 2);
    ASSERT(object_store_get_range(os, "f", 0, 4096, buf, &n) == 0 && n == 4096 && memcmp(buf, body, n) == 0,
           "503 twice then success");
    ASSERT(atomic_load(&s->requests) - before == 3, "exactly two retries");
    atomic_store(&s->fail_next, 100);
    before = atomic_load(&s->requests);
    ASSERT(object_store_get_range(os, "f", 0, 16, buf, &n) == GV_OBJECT_ERROR && n == 0, "endless 503 fails");
    ASSERT(atomic_load(&s->requests) - before == 4, "attempts are bounded");
    atomic_store(&s->fail_next, 0);
    atomic_store(&s->truncate_next, 1);
    memset(buf, 0, sizeof(buf));
    ASSERT(object_store_get_range(os, "f", 0, 4096, buf, &n) == 0 && n == 4096 && memcmp(buf, body, n) == 0,
           "truncated body is refetched");
    atomic_store(&s->truncate_next, 100);
    ASSERT(object_store_get_range(os, "f", 0, 4096, buf, &n) == GV_OBJECT_ERROR && n == 0,
           "a body that is always truncated is an error");
    void *whole = NULL;
    ASSERT(object_store_get(os, "f", &whole, &n) != 0, "truncated whole-object get is an error");
    atomic_store(&s->truncate_next, 0);
    atomic_store(&s->shift_next, 1);
    ASSERT(object_store_get_range(os, "f", 10, 20, buf, &n) == 0 && memcmp(buf, body + 10, 20) == 0,
           "a response for the wrong range is refetched");
    atomic_store(&s->fail_status, 400);
    atomic_store(&s->fail_next, 1);
    before = atomic_load(&s->requests);
    ASSERT(object_store_put(os, "f", "x", 1) == GV_OBJECT_ERROR && atomic_load(&s->requests) - before == 1,
           "a 400 is not retried");
    atomic_store(&s->fail_status, 503);
    atomic_store(&s->fail_next, 2);
    ASSERT(object_store_put(os, "f2", body, sizeof(body)) == 0, "put retries on 503");
}

static void test_listing(FakeS3 *s, GV_ObjectStore *os) {
    s->page_size = 3;
    char key[32];
    for (int i = 0; i < 10; i++) {
        snprintf(key, sizeof(key), "list/%02d", i);
        object_store_put(os, key, "abc", 3);
    }
    object_store_put(os, "list/a&b c+d%.bin", "abc", 3);
    ListSeen l = {0};
    ASSERT(object_store_list(os, "list/", on_key, &l) == 0 && l.count == 11 && l.bytes == 33, "paged listing");
    ASSERT(l.odd, "listed key decoded");
    ASSERT(l.mtime == 1704164645, "listing mtime");
    memset(&l, 0, sizeof(l));
    ASSERT(object_store_list(os, "list/0", on_key, &l) == 0 && l.count == 10, "listing honours the prefix");
}

static void test_credentials(FakeS3 *s) {
    size_t n;
    char buf[8];
    GV_ObjectStore *bad = open_fake(s, "wrong-secret", NULL);
    int before = atomic_load(&s->bad_signature);
    ASSERT(bad && object_store_get_range(bad, "f", 0, 8, buf, &n) == GV_OBJECT_ERROR, "wrong secret refused");
    ASSERT(atomic_load(&s->bad_signature) - before == 1, "a 403 is not retried");
    object_store_destroy(bad);

    s->require_token = "tok/en==";
    GV_ObjectStore *os = open_fake(s, FAKE_S3_SK, "tok/en==");
    ASSERT(os && object_store_get_range(os, "f2", 0, 8, buf, &n) == 0 && n == 8, "session token is sent and signed");
    object_store_destroy(os);

    char url[64];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/", (unsigned)s->port);
    gv_test_setenv("AWS_ACCESS_KEY_ID", FAKE_S3_AK);
    gv_test_setenv("AWS_SECRET_ACCESS_KEY", FAKE_S3_SK);
    gv_test_setenv("AWS_SESSION_TOKEN", "tok/en==");
    gv_test_setenv("AWS_REGION", FAKE_S3_REGION);
    gv_test_setenv("AWS_ENDPOINT_URL_S3", url);
    GV_S3Config env = {.bucket = FAKE_S3_BUCKET, .path_style = 1};
    os = object_store_open_s3(&env);
    ASSERT(os && object_store_exists(os, "pre fix/f2") == 1, "settings come from the environment");
    object_store_destroy(os);
    gv_test_unsetenv("AWS_ACCESS_KEY_ID");
    ASSERT(object_store_open_s3(&env) == NULL, "missing credentials refused");
    env.bucket = "a/b";
    ASSERT(object_store_open_s3(&env) == NULL && object_store_open_s3(NULL) == NULL, "bad bucket refused");
    s->require_token = NULL;
}

static void test_s3_backend(void) {
    static FakeS3 s;
    ASSERT(fake_s3_start(&s) == 0, "fake s3 starts");
    gv_log_set_hook(capture_log, NULL);
    gv_log_set_level(GV_LOG_DEBUG);
    GV_ObjectStore *os = open_fake(&s, FAKE_S3_SK, NULL);
    ASSERT(os != NULL, "open s3 store");
    if (os) {
        test_roundtrip(&s, os);
        test_conditional(&s, os);
        test_faults(&s, os);
        test_listing(&s, os);
        ASSERT(atomic_load(&s.bad_signature) == 0, "every request was signed correctly");
        test_credentials(&s);
        object_store_destroy(os);
    }
    gv_log_set_hook(NULL, NULL);
    fake_s3_stop(&s);
    ASSERT(strstr(g_log, "status 403") != NULL, "failures are logged");
    ASSERT(!strstr(g_log, FAKE_S3_SK) && !strstr(g_log, "wrong-secret") && !strstr(g_log, FAKE_S3_AK) &&
               !strstr(g_log, "tok/en") && !strstr(g_log, "Signature="), "no credential reaches the log");
}
#endif

int main(void) {
    test_sigv4_s3_vectors();
    test_sigv4_suite_vectors();
#ifndef _WIN32
    if (gv_http_available()) test_s3_backend();
    else printf("skip: built without libcurl\n");
#endif
    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL S3 TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
