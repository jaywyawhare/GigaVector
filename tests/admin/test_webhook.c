#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "admin/webhook.h"
#include "core/http_client.h"
#ifndef _WIN32
#include "core/net_io.h"
#endif

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int g_callback_count = 0;
static GV_EventType g_last_event_type = 0;
static size_t g_last_vector_index = 0;

static void test_callback(const GV_Event *event, void *user_data) {
    g_callback_count++;
    g_last_event_type = event->event_type;
    g_last_vector_index = event->vector_index;
    (void)user_data;
}

static int test_webhook_create_destroy(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation should succeed");

    webhook_destroy(mgr);

    webhook_destroy(NULL);
    return 0;
}

static int test_webhook_register_unregister(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    GV_WebhookConfig config;
    memset(&config, 0, sizeof(config));
    config.url = "http://localhost:9999/hook";
    config.event_mask = GV_EVENT_INSERT;
    config.secret = NULL;
    config.max_retries = 3;
    config.timeout_ms = 5000;
    config.active = 1;

    int rc = webhook_register(mgr, "hook1", &config);
    ASSERT(rc == 0, "registering webhook should succeed");

    rc = webhook_unregister(mgr, "hook1");
    ASSERT(rc == 0, "unregistering webhook should succeed");

    webhook_destroy(mgr);
    return 0;
}

static int test_webhook_list(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    GV_WebhookConfig config;
    memset(&config, 0, sizeof(config));
    config.url = "http://localhost:9999/a";
    config.event_mask = GV_EVENT_ALL;
    config.active = 1;

    webhook_register(mgr, "hook_a", &config);

    config.url = "http://localhost:9999/b";
    webhook_register(mgr, "hook_b", &config);

    char **ids = NULL;
    size_t count = 0;
    int rc = webhook_list(mgr, &ids, &count);
    ASSERT(rc == 0, "listing webhooks should succeed");
    ASSERT(count == 2, "should have 2 registered webhooks");

    webhook_free_list(ids, count);
    webhook_destroy(mgr);
    return 0;
}

static int test_webhook_pause_resume(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    GV_WebhookConfig config;
    memset(&config, 0, sizeof(config));
    config.url = "http://localhost:9999/hook";
    config.event_mask = GV_EVENT_INSERT;
    config.active = 1;

    webhook_register(mgr, "hook1", &config);

    int rc = webhook_pause(mgr, "hook1");
    ASSERT(rc == 0, "pausing webhook should succeed");

    rc = webhook_resume(mgr, "hook1");
    ASSERT(rc == 0, "resuming webhook should succeed");

    webhook_destroy(mgr);
    return 0;
}

static int test_webhook_subscribe_callback(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    g_callback_count = 0;
    g_last_event_type = 0;
    g_last_vector_index = 0;

    int rc = webhook_subscribe(mgr, GV_EVENT_ALL, test_callback, NULL);
    ASSERT(rc == 0, "subscribing callback should succeed");

    GV_Event event;
    memset(&event, 0, sizeof(event));
    event.event_type = GV_EVENT_INSERT;
    event.vector_index = 42;
    event.timestamp = 1000;
    event.collection = NULL;

    rc = webhook_fire(mgr, &event);
    ASSERT(rc == 0, "firing event should succeed");
    ASSERT(g_callback_count == 1, "callback should have been invoked once");
    ASSERT(g_last_event_type == GV_EVENT_INSERT, "callback should receive INSERT event");
    ASSERT(g_last_vector_index == 42, "callback should receive correct vector index");

    webhook_destroy(mgr);
    return 0;
}

static int test_webhook_unsubscribe(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    g_callback_count = 0;

    webhook_subscribe(mgr, GV_EVENT_ALL, test_callback, NULL);

    int rc = webhook_unsubscribe(mgr, test_callback);
    ASSERT(rc == 0, "unsubscribing callback should succeed");

    GV_Event event;
    memset(&event, 0, sizeof(event));
    event.event_type = GV_EVENT_DELETE;
    event.vector_index = 99;
    event.timestamp = 2000;

    webhook_fire(mgr, &event);
    ASSERT(g_callback_count == 0, "callback should not be invoked after unsubscribe");

    webhook_destroy(mgr);
    return 0;
}

static int test_webhook_event_mask_filter(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    g_callback_count = 0;

    webhook_subscribe(mgr, GV_EVENT_INSERT, test_callback, NULL);

    GV_Event event;
    memset(&event, 0, sizeof(event));

    event.event_type = GV_EVENT_DELETE;
    event.vector_index = 10;
    event.timestamp = 3000;
    webhook_fire(mgr, &event);

    event.event_type = GV_EVENT_INSERT;
    event.vector_index = 20;
    event.timestamp = 3001;
    webhook_fire(mgr, &event);

    ASSERT(g_callback_count >= 1, "INSERT callback should have been invoked");

    webhook_destroy(mgr);
    return 0;
}

static int test_webhook_stats(void) {
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL, "webhook manager creation");

    GV_WebhookStats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = webhook_get_stats(mgr, &stats);
    ASSERT(rc == 0, "getting stats should succeed");
    ASSERT(stats.events_fired == 0, "initial events_fired should be 0");

    webhook_destroy(mgr);
    return 0;
}

#ifndef _WIN32
/** @brief Accept one request on @p listen_fd, answer 200 and copy its body to @p body; 0 or -1. */
static int receive_body(int listen_fd, char *body, size_t cap) {
    int fd = gv_net_accept_wait(listen_fd, 10000, NULL, NULL);
    if (fd < 0) return -1;
    gv_net_set_io_timeout(fd, 10000);
    char req[4096];
    size_t len = 0;
    int rc = -1;
    while (len < sizeof(req) - 1) {
        ssize_t n = read(fd, req + len, sizeof(req) - 1 - len);
        if (n <= 0) break;
        len += (size_t)n;
        req[len] = '\0';
        const char *head = strstr(req, "\r\n\r\n"), *length = strstr(req, "Content-Length: ");
        if (!head || !length || strlen(head + 4) < strtoul(length + 16, NULL, 10)) continue;
        snprintf(body, cap, "%s", head + 4);
        const char *ok = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        rc = gv_net_write_all(fd, ok, strlen(ok));
        break;
    }
    close(fd);
    return rc;
}

static int test_webhook_payload_escaped(void) {
    if (!gv_http_available()) return 0;
    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t addr_len = sizeof(addr);
    ASSERT(bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(listen_fd, 4) == 0 &&
           getsockname(listen_fd, (struct sockaddr *)&addr, &addr_len) == 0, "listen on loopback");

    char url[64];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/", (unsigned)ntohs(addr.sin_port));
    GV_WebhookConfig config;
    memset(&config, 0, sizeof(config));
    config.url = url;
    config.event_mask = GV_EVENT_INSERT;
    config.timeout_ms = 10000;
    config.active = 1;
    GV_WebhookManager *mgr = webhook_create();
    ASSERT(mgr != NULL && webhook_register(mgr, "hook", &config) == 0, "webhook registration");

    char body[512] = "";
    GV_Event event = {.event_type = GV_EVENT_INSERT, .vector_index = 7, .timestamp = 9,
                      .collection = "a\",\"index\":1,\"x\\\n\x01"};
    int fired = webhook_fire(mgr, &event), received = receive_body(listen_fd, body, sizeof(body));
    webhook_destroy(mgr);
    close(listen_fd);
    ASSERT(fired == 0 && received == 0, "webhook delivery");
    ASSERT(strcmp(body, "{\"event\":\"insert\",\"index\":7,\"timestamp\":9,\"collection\":"
                        "\"a\\\",\\\"index\\\":1,\\\"x\\\\\\n\\u0001\"}") == 0, "collection name escaped");
    return 0;
}
#endif

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing webhook create/destroy...", test_webhook_create_destroy},
        {"Testing webhook register/unregister...", test_webhook_register_unregister},
        {"Testing webhook list...", test_webhook_list},
        {"Testing webhook pause/resume...", test_webhook_pause_resume},
        {"Testing webhook subscribe callback...", test_webhook_subscribe_callback},
        {"Testing webhook unsubscribe...", test_webhook_unsubscribe},
        {"Testing webhook event mask filter...", test_webhook_event_mask_filter},
        {"Testing webhook stats...", test_webhook_stats},
#ifndef _WIN32
        {"Testing webhook payload escaping...", test_webhook_payload_escaped},
#endif
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
