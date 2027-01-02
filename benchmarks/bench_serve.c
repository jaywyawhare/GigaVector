/**
 * @file bench_serve.c
 * @brief Searches per second, slowest 1% and recall of a running gvserver over HTTP, by client count and batch size.
 *
 * Usage: bench_serve <port> <query.fbin> <truth.ibin> <clients,...> <batch,...> <ef,...> [seconds] [warm-up seconds]
 * Batch 0 sends single searches. Row numbers in the answers are compared with the truth file, so the server must hold
 * the rows in file order. Vectors travel as base64 float32 text. Queries of the first half of the file warm up, the
 * rest are measured. With BENCH_PID set to the server's process id, its cycles per search are printed on macOS.
 */
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "bench_util.h"

#define K 10u

static uint32_t nq, dim, truth_dim;
static float *queries;
static uint32_t *truth;
static int port;

typedef struct {
    size_t batch, ef, at, from, to, done, hits, nlat;
    double until, *lat;
} Client;

static void *load(const char *path, uint32_t *n, uint32_t *d) {
    FILE *f = fopen(path, "rb");
    if (!f || fread(n, 4, 1, f) != 1 || fread(d, 4, 1, f) != 1) exit(fprintf(stderr, "cannot read %s\n", path));
    void *v = malloc((size_t)*n * *d * 4);
    if (!v || fread(v, 4, (size_t)*n * *d, f) != (size_t)*n * *d) exit(fprintf(stderr, "short read of %s\n", path));
    fclose(f);
    return v;
}

/** @brief Write @p n bytes, a multiple of 3, as base64; returns the end. */
static char *base64(const unsigned char *s, size_t n, char *o) {
    static const char a[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < n; i += 3) {
        uint32_t x = (uint32_t)s[i] << 16 | (uint32_t)s[i + 1] << 8 | s[i + 2];
        *o++ = a[x >> 18];
        *o++ = a[x >> 12 & 63];
        *o++ = a[x >> 6 & 63];
        *o++ = a[x & 63];
    }
    return o;
}

static void send_all(int fd, const char *p, size_t n) {
    for (ssize_t w; n > 0; p += w, n -= (size_t)w)
        if ((w = send(fd, p, n, 0)) <= 0) exit(fprintf(stderr, "send failed\n"));
}

/** @brief Read one response into @p buf and return its body, NUL-terminated. */
static char *read_answer(int fd, char *buf, size_t cap) {
    size_t n = 0, want = 0;
    char *body = NULL;
    while (!body || n < want) {
        ssize_t r = recv(fd, buf + n, cap - 1 - n, 0);
        if (r <= 0) exit(fprintf(stderr, "recv failed\n"));
        n += (size_t)r;
        buf[n] = 0;
        if (body || !(body = strstr(buf, "\r\n\r\n"))) continue;
        body += 4;
        char *len = strcasestr(buf, "content-length:");
        if (strncmp(buf, "HTTP/1.1 200", 12) != 0 || !len) exit(fprintf(stderr, "bad answer: %.300s\n", buf));
        want = (size_t)(body - buf) + strtoull(len + 15, NULL, 10);
    }
    return body;
}

static void *client_run(void *arg) {
    Client *c = arg;
    size_t b = c->batch ? c->batch : 1, cap = b * (dim * 6 + 2048) + 4096;
    char *req = malloc(cap), *body = malloc(cap), *ans = malloc(cap);
    struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    int fd = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
    if (connect(fd, (struct sockaddr *)&to, sizeof(to)) != 0) exit(fprintf(stderr, "cannot connect\n"));
    for (double t = now_s(); t < c->until;) {
        char *o = body + sprintf(body, "{\"k\":%u,\"ef_search\":%zu,\"distance\":\"cosine\",\"include_metadata\":false,%s", K, c->ef,
                                 c->batch ? "\"queries\":[" : "\"query\":");
        for (size_t i = 0; i < b; i++) {
            if (i) *o++ = ',';
            *o++ = '"';
            o = base64((unsigned char *)(queries + (c->from + (c->at + i) % (c->to - c->from)) * dim), dim * 4, o);
            *o++ = '"';
        }
        o += sprintf(o, c->batch ? "]}" : "}");
        int h = sprintf(req, "POST /search%s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n",
                        c->batch ? "/batch" : "", (size_t)(o - body));
        memcpy(req + h, body, (size_t)(o - body));
        double t0 = now_s();
        send_all(fd, req, (size_t)h + (size_t)(o - body));
        char *p = read_answer(fd, ans, cap);
        t = now_s();
        if (c->nlat < 100000) c->lat[c->nlat++] = (t - t0) * 1e3;
        for (size_t i = 0; i < b; i++) {
            const uint32_t *g = truth + (c->from + (c->at + i) % (c->to - c->from)) * truth_dim;
            for (size_t r = 0; r < K && (p = strstr(p, "\"index\":")) != NULL; r++) {
                uint32_t id = (uint32_t)strtoul(p += 8, NULL, 10);
                for (size_t j = 0; j < K; j++) c->hits += id == g[j];
            }
            if (!p) exit(fprintf(stderr, "answer without rows: %.300s\n", ans));
        }
        c->at += b;
        c->done += b;
    }
    close(fd);
    free(req);
    free(body);
    free(ans);
    return NULL;
}

static void run(size_t clients, size_t batch, size_t ef, size_t from, size_t to, double secs, const char *what) {
    Client c[64];
    pthread_t th[64];
    double t0 = now_s(), *lat = malloc(clients * 100000 * sizeof(double));
    size_t done = 0, hits = 0, n = 0;
    int pid = getenv("BENCH_PID") ? atoi(getenv("BENCH_PID")) : 0;
    double cy0, in0, cy1, in1;
    process_work(pid, &cy0, &in0);
    for (size_t i = 0; i < clients; i++) {
        c[i] = (Client){.batch = batch, .ef = ef, .at = i * (to - from) / clients, .from = from, .to = to, .until = t0 + secs,
                        .lat = malloc(100000 * sizeof(double))};
        pthread_create(&th[i], NULL, client_run, &c[i]);
    }
    for (size_t i = 0; i < clients; i++) {
        pthread_join(th[i], NULL);
        done += c[i].done;
        hits += c[i].hits;
        memcpy(lat + n, c[i].lat, c[i].nlat * sizeof(double));
        n += c[i].nlat;
        free(c[i].lat);
    }
    double dt = now_s() - t0;
    process_work(pid, &cy1, &in1);
    qsort(lat, n, sizeof(double), cmp_double);
    printf("%sclients %2zu batch %4zu ef %4zu | %9.0f /s | p50 %8.3f p99 %8.3f ms | recall %.4f | %8.0f cycles /search\n", what, clients, batch, ef,
           (double)done / dt, lat[n / 2], lat[n * 99 / 100], (double)hits / (double)(done * K), pid ? (cy1 - cy0) / (double)done : 0.0);
    fflush(stdout);
    free(lat);
}

static size_t next_num(const char **s) {
    char *end;
    size_t v = strtoull(*s, &end, 10);
    *s = *end ? end + 1 : end;
    return v;
}

int main(int argc, char **argv) {
    if (argc < 7) return fprintf(stderr, "usage: %s port query truth clients batches efs [seconds] [warm-up seconds]\n", argv[0]);
    uint32_t tn;
    port = atoi(argv[1]);
    queries = load(argv[2], &nq, &dim);
    truth = load(argv[3], &tn, &truth_dim);
    if (dim % 3 || tn < nq) return fprintf(stderr, "need a dimension divisible by 3 and truth for every query\n");
    double secs = argc > 7 ? atof(argv[7]) : 1.5, warm = argc > 8 ? atof(argv[8]) : 2.0;
    run(1, 100, 200, 0, nq / 2, warm, "warm up: ");
    for (const char *es = argv[6]; *es;) {
        size_t ef = next_num(&es);
        for (const char *bs = argv[5]; *bs;) {
            size_t b = next_num(&bs);
            for (const char *cs = argv[4]; *cs;) run(next_num(&cs), b, ef, nq / 2, nq, secs, "");
        }
    }
    return 0;
}
