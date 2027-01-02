/**
 * @file test_rest_points.c
 * @brief String ids, listing, filters, text, hybrid, SQL, training and backups over the REST router.
 */
#include <pthread.h>
#include <sys/stat.h>

#include "api/api_policy.h"
#include "api/rest_internal.h"
#include "rest_step.h"
#include "storage/backup.h"
#include "../test_tmp.h"

static GV_ServerConfig g_cfg;

/** @brief A context over a fresh in-memory database of dimension 2. */
static GV_HandlerContext fresh(GV_IndexType type) {
    server_config_init(&g_cfg);
    GV_HandlerContext ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.config = &g_cfg;
    ctx.db = db_open(NULL, 2, type);
    CHECK(ctx.db != NULL);
    return ctx;
}

static void done(GV_HandlerContext *ctx) {
    db_close(ctx->db);
}

static void test_ids_crud(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    STEP(&c, "POST /vectors", "{\"id\":\"a/b c\",\"data\":[1,0],\"metadata\":{\"t\":\"x\",\"n\":3}}", 201, "\"indices\":[0]");
    STEP(&c, "POST /vectors", "{\"id\":\"a/b c\",\"data\":[2,0]}", 409, "id_exists");
    STEP(&c, "GET /vectors/id/a/b c", NULL, 200, "\"id\":\"a/b c\"");
    STEP(&c, "GET /vectors/0", NULL, 200, "\"id\":\"a/b c\"");
    STEP(&c, "GET /vectors/id/none", NULL, 404, "not_found");
    STEP(&c, "PUT /vectors/id/a/b c", "{\"metadata\":{\"t\":\"y\"}}", 200, NULL);
    STEP(&c, "GET /vectors/id/a/b c", NULL, 200, "\"t\":\"y\"");
    STEP(&c, "GET /vectors/id/a/b c", NULL, 200, "\"n\":\"3\"");
    STEP(&c, "PUT /vectors/id/a/b c", "{\"data\":[5,5]}", 200, NULL);
    STEP(&c, "GET /vectors/id/a/b c", NULL, 200, "\"data\":[5,5]");
    STEP(&c, "PUT /vectors/id/none", "{\"data\":[5,5]}", 404, NULL);
    STEP(&c, "POST /search", "{\"query\":[5,5],\"k\":1}", 200, "\"id\":\"a/b c\"");
    STEP(&c, "POST /search/range", "{\"query\":[5,5],\"radius\":1}", 200, "\"id\":\"a/b c\"");
    STEP(&c, "POST /search/batch", "{\"queries\":[[5,5]],\"k\":1}", 200, "\"id\":\"a/b c\"");
    STEP(&c, "DELETE /vectors/id/a/b c", NULL, 200, "\"deleted_id\"");
    STEP(&c, "DELETE /vectors/id/a/b c", NULL, 404, NULL);
    STEP(&c, "GET /vectors/id/a/b c", NULL, 404, NULL);
    STEP(&c, "POST /vectors", "{\"id\":\"a/b c\",\"data\":[1,0]}", 201, NULL);
    STEP(&c, "GET /vectors/id/never-stored", NULL, 404, "Vector not found");
    done(&c);
}

/** @brief The routes take a vector as base64 float32 text: AACAPwAAAAA= is [1,0], AACgQAAAoEA= is [5,5]. */
static void test_packed_vectors(void) {
    static const char *const bad[] = {"AACAPwAAAA*=", "AACA=wAAAAA=", "AACAPwAAwH8=", "AACAfwAAAAA=", "AACA_wAAAAA=",
                                      "AACAPwAAAAB="};
    static const char *const sizes[] = {"", "AACAPw==", "AACAPwAAAAA", "AACAPwAAAAAA", "AACAPwAAAAAAAAAA", "===="};
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_FLAT);
    char body[200];
    STEP(&c, "POST /vectors", "{\"id\":\"a\",\"data\":\"AACAPwAAAAA=\"}", 201, "\"indices\":[0]");
    STEP(&c, "GET /vectors/id/a", NULL, 200, "\"data\":[1,0]");
    STEP(&c, "PUT /vectors/id/a", "{\"data\":\"AACgQAAAoEA=\"}", 200, NULL);
    STEP(&c, "GET /vectors/id/a", NULL, 200, "\"data\":[5,5]");
    STEP(&c, "POST /vectors", "{\"vectors\":[{\"data\":\"AACAPwAAAAA=\"},{\"data\":[2,0]},{\"data\":\"AACAPw==\"},{\"data\":\"AACAPwAAwH8=\"}]}",
         200, "\"errors\":[{\"item\":2,\"error\":\"dimension mismatch\"},{\"item\":3,\"error\":\"vector values must be finite numbers\"}]");
    STEP(&c, "POST /vectors/upsert", "{\"vectors\":[{\"id\":\"a\",\"data\":\"AACgQAAAoEA=\"}]}", 200, "\"upserted\":1");
    STEP(&c, "POST /search", "{\"query\":\"AACgQAAAoEA=\",\"k\":1}", 200, "\"id\":\"a\",\"distance\":0");
    STEP(&c, "POST /search/range", "{\"query\":\"AACgQAAAoEA=\",\"radius\":1}", 200, "\"id\":\"a\"");
    STEP(&c, "POST /search/batch", "{\"queries\":[\"AACgQAAAoEA=\",[5,5]],\"k\":1}", 200, "\"query_count\":2");
    STEP(&c, "POST /search/batch", "{\"queries\":[\"AACAPw==\"],\"k\":1}", 400, "invalid_vector");
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        snprintf(body, sizeof(body), "{\"query\":\"%s\",\"data\":\"%s\",\"k\":1}", bad[i], bad[i]);
        STEP(&c, "POST /search", body, 400, "invalid_vector");
        STEP(&c, "POST /vectors", body, 400, "invalid_vector");
        STEP(&c, "PUT /vectors/id/a", body, 400, "invalid_vector");
    }
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        snprintf(body, sizeof(body), "{\"query\":\"%s\",\"data\":\"%s\",\"k\":1}", sizes[i], sizes[i]);
        STEP(&c, "POST /search", body, 400, "dimension_mismatch");
        STEP(&c, "POST /vectors", body, 400, "dimension_mismatch");
        STEP(&c, "PUT /vectors/id/a", body, 400, "dimension_mismatch");
    }
    done(&c);
}

/** @brief Every byte pattern and padding length decodes to the floats that were packed. */
static void test_packed_round_trip(void) {
    static const char abc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    unsigned state = 7;
    for (size_t dim = 1; dim <= 64; dim++) {
        unsigned char raw[64 * 4 + 3] = {0};
        char text[400];
        float want[64], got[64];
        size_t n = dim * 4, len = 0;
        for (size_t i = 0; i < dim; i++) {
            uint32_t bits = (state = state * 1664525u + 1013904223u) & 0xBFFFFFFFu;
            memcpy(&want[i], &bits, sizeof(bits));
            for (int b = 0; b < 4; b++) raw[i * 4 + (size_t)b] = (unsigned char)(bits >> (8 * b));
        }
        for (size_t i = 0; i < n; i += 3, len += 4) {
            unsigned w = (unsigned)raw[i] << 16 | (unsigned)raw[i + 1] << 8 | raw[i + 2];
            for (int j = 0; j < 4; j++) text[len + (size_t)j] = i + (size_t)j > n ? '=' : abc[w >> (18 - 6 * j) & 63];
        }
        text[len] = '\0';
        GV_JsonValue *v = gv_json_string(text);
        CHECK(rest_vector_length(v) == dim);
        CHECK(rest_parse_vector(v, dim, got) == 0 && memcmp(got, want, n) == 0);
        gv_json_free(v);
    }
}

static void test_text_is_utf8(void) {
    static const char *const bad[] = {"\\ud800", "\\udc00", "\\ud800x", "\\udc00\\ud800", "\xff", "\xc0\xaf", "\xe0\x80\x80",
                                      "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xe2\x82", "a\x80"};
    static const char *const good[] = {"\\ud83d\\ude00", "\xf0\x9f\x98\x80", "\xc3\xa9", "\\u00e9", "\xe2\x82\xac", "\xed\x9f\xbf", "\xf4\x8f\xbf\xbf"};
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    char body[200];
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        snprintf(body, sizeof(body), "{\"id\":\"a\",\"data\":[1,0],\"metadata\":{\"t\":\"%s\"}}", bad[i]);
        STEP(&c, "POST /vectors", body, 400, "invalid_json");
        snprintf(body, sizeof(body), "{\"id\":\"a\",\"data\":[1,0],\"metadata\":{\"%s\":\"t\"}}", bad[i]);
        STEP(&c, "POST /vectors/upsert", body, 400, "invalid_json");
        snprintf(body, sizeof(body), "{\"id\":\"%s\",\"data\":[1,0]}", bad[i]);
        STEP(&c, "POST /vectors", body, 400, "invalid_json");
    }
    CHECK(database_count(c.db) == 0);
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        snprintf(body, sizeof(body), "{\"id\":\"g%zu\",\"data\":[1,0],\"metadata\":{\"t\":\"%s\"}}", i, good[i]);
        STEP(&c, "POST /vectors", body, 201, NULL);
    }
    const float v[2] = {5, 5};
    CHECK(db_add_vector_with_metadata(c.db, v, 2, "t", "old \xff") == 0);
    STEP(&c, "POST /search", "{\"query\":[5,5],\"k\":1}", 200, "old \xff");
    done(&c);
}

static void test_upsert(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    STEP(&c, "POST /vectors/upsert", "{\"id\":\"a\",\"data\":[1,0],\"metadata\":{\"t\":\"x\",\"u\":\"1\"}}", 201, "\"created\":1");
    STEP(&c, "POST /vectors/upsert", "{\"id\":\"a\",\"data\":[2,0],\"metadata\":{\"t\":\"z\"}}", 200, "\"created\":0");
    STEP(&c, "GET /vectors/id/a", NULL, 200, "\"data\":[2,0]");
    STEP(&c, "GET /vectors/id/a", NULL, 200, "!\"u\"");
    CHECK(database_live_count(c.db) == 1);
    STEP(&c, "POST /vectors/upsert", "{\"data\":[2,0]}", 400, "invalid_id");
    STEP(&c, "POST /vectors/upsert",
         "{\"vectors\":[{\"id\":\"a\",\"data\":[3,0]},{\"id\":\"b\",\"data\":[4,0]},{\"id\":\"c\",\"data\":[4]}]}", 200,
         "\"upserted\":2,\"created\":1,\"failed\":1");
    STEP(&c, "POST /vectors", "{\"vectors\":[{\"id\":\"b\",\"data\":[3,0]},{\"id\":\"d\",\"data\":[4,0]},{\"data\":[9,9]}]}",
         200, "id already exists");
    CHECK(database_live_count(c.db) == 4);
    STEP(&c, "POST /vectors/get", "{\"ids\":[\"b\",\"nope\",\"d\"]}", 200, "\"missing\":[\"nope\"]");
    STEP(&c, "POST /vectors/get", "{\"ids\":[\"b\"],\"include_vectors\":false}", 200, "!\"data\"");
    STEP(&c, "POST /vectors/delete", "{\"ids\":[\"b\",\"nope\"]}", 200, "\"deleted\":1,\"missing\":[\"nope\"]");
    CHECK(database_live_count(c.db) == 3);
    done(&c);
}

static void test_hostile_ids(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_FLAT);
    char body[700], id[301];
    memset(id, 'x', 300);
    id[300] = '\0';
    snprintf(body, sizeof(body), "{\"id\":\"%s\",\"data\":[1,0]}", id);
    STEP(&c, "POST /vectors", body, 400, "invalid_id");
    snprintf(body, sizeof(body), "GET /vectors/id/%s", id);
    STEP(&c, body, NULL, 400, "invalid_id");
    STEP(&c, "POST /vectors", "{\"id\":\"\",\"data\":[1,0]}", 400, "invalid_id");
    STEP(&c, "POST /vectors", "{\"id\":7,\"data\":[1,0]}", 400, "invalid_id");
    STEP(&c, "POST /vectors", "{\"id\":\"a\\u0000b\",\"data\":[1,0]}", 400, "invalid_json");
    STEP(&c, "POST /vectors", "{\"id\":\"a\\nb\",\"data\":[1,0]}", 400, "invalid_id");
    STEP(&c, "POST /vectors", "{\"id\":\"\xff\",\"data\":[1,0]}", 400, "invalid_json");
    STEP(&c, "POST /vectors", "{\"id\":\"a\",\"data\":[1,0],\"metadata\":{\"chunk_id\":\"b\"}}", 400, "reserved");
    STEP(&c, "POST /vectors/get", "{\"ids\":[]}", 400, NULL);
    STEP(&c, "POST /vectors/get", "{\"ids\":[1]}", 400, NULL);
    STEP(&c, "POST /vectors/get", "[]", 400, NULL);
    STEP(&c, "POST /vectors/delete", "{}", 400, NULL);
    STEP(&c, "POST /vectors/delete", "{\"ids\":[\"a\"],\"filter\":\"a == 1\"}", 400, NULL);
    CHECK(database_count(c.db) == 0);
    done(&c);
}

static void test_ids_survive_compaction(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    char body[128], line[64];
    for (int i = 0; i < 40; i++) {
        snprintf(body, sizeof(body), "{\"id\":\"r%d\",\"data\":[%d,0]}", i, i);
        STEP(&c, "POST /vectors", body, 201, NULL);
    }
    for (int i = 0; i < 30; i++) {
        snprintf(line, sizeof(line), "DELETE /vectors/id/r%d", i);
        STEP(&c, line, NULL, 200, NULL);
    }
    STEP(&c, "POST /compact", NULL, 200, NULL);
    CHECK(database_count(c.db) == 10);
    STEP(&c, "GET /vectors/id/r35", NULL, 200, "\"data\":[35,0]");
    STEP(&c, "GET /vectors/35", NULL, 404, NULL);
    STEP(&c, "PUT /vectors/35", "{\"data\":[1,1]}", 404, NULL);
    STEP(&c, "PUT /vectors/id/r35", "{\"data\":[35,1]}", 200, NULL);
    STEP(&c, "POST /search", "{\"query\":[35,1],\"k\":1}", 200, "\"id\":\"r35\"");
    done(&c);
}

/** @brief The next_cursor of a listing, or "" at the end. */
static void page(const GV_HandlerContext *c, const char *body, char *cursor, size_t *rows, int *status) {
    GV_HttpResponse *r = rest_send(c, "POST /vectors/list", body);
    GV_JsonValue *j = gv_json_parse(r->body, NULL);
    const char *next = gv_json_get_string(gv_json_object_get(j, "next_cursor"));
    snprintf(cursor, 700, "%s", next ? next : "");
    *rows = gv_json_array_length(gv_json_object_get(j, "vectors"));
    *status = (int)r->status;
    gv_json_free(j);
    rest_response_free(r);
}

/** @brief A filtered listing long enough to use the metadata index finds the rows a scan finds, page by page. */
static void test_long_listing(void) {
    static const char *const filters[] = {"{\"m\":\"3\"}", "\"m == \\\"3\\\" AND n >= 100\"", "\"n > 4900\"", "\"NOT m == \\\"3\\\"\"",
                                          "{\"m\":\"none\"}"};
    enum { ROWS = 5000 };
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_FLAT);
    char body[900], cursor[700];
    size_t want[5] = {0}, rows;
    for (int i = 0; i < ROWS; i++) {
        char m[16], n[16];
        const char *keys[] = {"m", "n"}, *values[] = {m, n};
        float x[2] = {(float)i, 0};
        snprintf(m, sizeof(m), "%d", i % 700);
        snprintf(n, sizeof(n), "%d", i);
        CHECK(db_add_vector_with_rich_metadata(c.db, x, 2, keys, values, 2) == 0);
    }
    for (int i = 0; i < ROWS; i += 9) CHECK(db_delete_vector_by_index(c.db, (size_t)i) == 0);
    for (int i = 0; i < ROWS; i++) {
        if (i % 9 == 0) continue;
        want[0] += i % 700 == 3;
        want[1] += i % 700 == 3 && i >= 100;
        want[2] += i > 4900;
        want[3] += i % 700 != 3;
    }
    for (size_t f = 0; f < 5; f++) {
        size_t total = 0;
        int status = 0, pages = 0;
        cursor[0] = 0;
        do {
            snprintf(body, sizeof(body), "{\"limit\":%d,\"filter\":%s%s%s%s}", f == 3 ? 1000 : 2, filters[f], cursor[0] ? ",\"cursor\":\"" : "",
                     cursor, cursor[0] ? "\"" : "");
            page(&c, body, cursor, &rows, &status);
            CHECK(status == 200);
            total += rows;
        } while (cursor[0] && status == 200 && ++pages < ROWS);
        CHECK(total == want[f]);
    }
    done(&c);
}

typedef struct {
    GV_Database *db;
    int stop;
} RowFlip;

static void *flip_rows(void *arg) {
    RowFlip *f = (RowFlip *)arg;
    const char *key = "a", *values[] = {"x", "y"};
    for (int i = 0; !__atomic_load_n(&f->stop, __ATOMIC_RELAXED); i++) {
        for (size_t slot = 0; slot < 400; slot += 7) (void)db_update_vector_metadata(f->db, slot, &key, &values[i % 2], 1);
    }
    return NULL;
}

/** @brief A filtered page holds only rows that match, even while other writers change them. */
static void test_listing_during_updates(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_FLAT);
    const char *key = "a", *value = "x";
    float x[2] = {1, 2};
    for (int i = 0; i < 400; i++) CHECK(db_add_vector_with_rich_metadata(c.db, x, 2, &key, &value, 1) == 0);
    RowFlip f = {c.db, 0};
    pthread_t th;
    CHECK(pthread_create(&th, NULL, flip_rows, &f) == 0);
    for (int i = 0; i < 500; i++) {
        GV_HttpResponse *r = rest_send(&c, "POST /vectors/list", "{\"limit\":1000,\"filter\":\"a == \\\"x\\\"\"}");
        CHECK(r && r->status == 200 && strstr(r->body, "\"a\":\"y\"") == NULL);
        rest_response_free(r);
    }
    __atomic_store_n(&f.stop, 1, __ATOMIC_RELAXED);
    pthread_join(th, NULL);
    done(&c);
}

static void test_listing(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    char body[900], cursor[700] = "", first[700];
    for (int i = 0; i < 25; i++) {
        snprintf(body, sizeof(body), "{\"id\":\"r%d\",\"data\":[%d,0],\"metadata\":{\"m\":\"%d\"}}", i, i, i % 2);
        STEP(&c, "POST /vectors", body, 201, NULL);
    }
    size_t rows = 0, total = 0;
    int status = 0, pages = 0;
    do {
        snprintf(body, sizeof(body), cursor[0] ? "{\"limit\":10,\"cursor\":\"%s\"}" : "{\"limit\":10}", cursor);
        page(&c, body, cursor, &rows, &status);
        CHECK(status == 200);
        total += rows;
        if (pages == 0) snprintf(first, sizeof(first), "%s", cursor);
    } while (cursor[0] && ++pages < 10);
    CHECK(total == 25);
    STEP(&c, "GET /vectors?limit=3&include_vectors=true", NULL, 200, "\"data\":[2,0]");
    STEP(&c, "GET /vectors?limit=100&filter=m%20%3D%3D%20%221%22", NULL, 200, "\"count\":12");
    STEP(&c, "POST /vectors/list", "{\"filter\":{\"m\":\"0\"}}", 200, "\"count\":13");
    STEP(&c, "GET /vectors?limit=0", NULL, 400, NULL);
    STEP(&c, "GET /vectors?limit=1001", NULL, 400, NULL);
    STEP(&c, "GET /vectors?filter=%28%28", NULL, 400, "invalid_filter");
    STEP(&c, "GET /vectors?cursor=zz", NULL, 400, "invalid_cursor");
    STEP(&c, "POST /vectors/list", "{\"cursor\":5}", 400, "invalid_cursor");
    static const struct { const char *name, *error; } options[] = {
        {"filter", "invalid_filter"}, {"cursor", "invalid_cursor"}, {"limit", "invalid_request"},
        {"include_vectors", "invalid_request"}, {"include_metadata", "invalid_request"}};
    for (size_t i = 0; i < sizeof(options) / sizeof(options[0]); i++) {
        char line[4200];
        int n = snprintf(line, sizeof(line), "GET /vectors?%s=", options[i].name);
        memset(line + n, '1', 4096);
        line[n + 4096] = '\0';
        STEP(&c, line, NULL, 400, options[i].error);
        snprintf(line + n, sizeof(line) - (size_t)n, "%%zz");
        STEP(&c, line, NULL, 400, options[i].error);
    }

    STEP(&c, "POST /vectors/delete", "{\"ids\":[\"r3\",\"r4\",\"r5\"]}", 200, "\"deleted\":3");
    STEP(&c, "POST /compact", NULL, 200, NULL);
    snprintf(body, sizeof(body), "{\"limit\":100,\"cursor\":\"%s\"}", first);
    page(&c, body, cursor, &rows, &status);
    CHECK(status == 200 && rows == 15 && database_count(c.db) == 22);
    STEP(&c, "POST /vectors/delete", "{\"ids\":[\"r7\",\"r8\",\"r9\"]}", 200, "\"deleted\":3");
    STEP(&c, "POST /compact", NULL, 200, NULL);
    page(&c, body, cursor, &rows, &status);
    CHECK(status == 409);
    done(&c);
}

static void test_filters_everywhere(void) {
    static const GV_IndexType types[] = {GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_FLAT, GV_INDEX_TYPE_KDTREE, GV_INDEX_TYPE_LSH,
                                         GV_INDEX_TYPE_RABITQ};
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        GV_HandlerContext c = fresh(types[t]);
        char body[256];
        for (int i = 0; i < 20; i++) {
            snprintf(body, sizeof(body), "{\"data\":[%d,1],\"metadata\":{\"n\":%d,\"m\":\"%s\"}}", i, i, i % 2 ? "odd" : "even");
            STEP(&c, "POST /vectors", body, 201, NULL);
        }
        STEP(&c, "POST /search", "{\"query\":[0,1],\"k\":3,\"filter\":\"n >= 5 AND m == \\\"odd\\\"\"}", 200, "\"n\":\"5\"");
        STEP(&c, "POST /search", "{\"query\":[0,1],\"k\":3,\"filter\":{\"m\":\"odd\"}}", 200, "!\"even\"");
        STEP(&c, "POST /search/range", "{\"query\":[0,1],\"radius\":4.5,\"filter\":{\"m\":\"odd\"}}", 200, "!\"even\"");
        STEP(&c, "POST /search/batch",
             "{\"queries\":[[0,1],[19,1]],\"k\":2,\"filter\":{\"m\":\"odd\"},\"include_metadata\":true}", 200, "!\"even\"");
        STEP(&c, "POST /search", "{\"query\":[0,1],\"filter\":\"n >\"}", 400, "invalid_filter");
        STEP(&c, "POST /search", "{\"query\":[0,1],\"filter\":{\"a b\":\"1\",\"c\":\"2\"}}", 400, "invalid_filter");
        STEP(&c, "POST /search", "{\"query\":[0,1],\"filter\":[1]}", 400, "invalid_filter");
        STEP(&c, "POST /vectors/delete", "{\"filter\":\"n < 5\"}", 200, "\"deleted\":5");
        STEP(&c, "POST /vectors/delete", "{\"filter\":{\"m\":\"even\"}}", 200, "\"deleted\":7");
        STEP(&c, "POST /vectors/delete", "{\"filter\":{}}", 400, "invalid_filter");
        STEP(&c, "POST /vectors/delete", "{\"filter\":\"\"}", 400, "invalid_filter");
        if (database_live_count(c.db) != 8) fprintf(stderr, "index type %d\n", (int)types[t]);
        CHECK(database_live_count(c.db) == 8);
        done(&c);
    }
}

static void test_search_tuning(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    STEP(&c, "POST /vectors", "{\"data\":[1,0]}", 201, NULL);
    STEP(&c, "POST /search", "{\"query\":[1,0],\"ef_search\":400,\"nprobe\":8}", 200, "\"count\":1");
    STEP(&c, "POST /search/batch", "{\"queries\":[[1,0]],\"ef_search\":10}", 200, "\"query_count\":1");
    STEP(&c, "POST /search", "{\"query\":[1,0],\"ef_search\":0}", 400, NULL);
    STEP(&c, "POST /search", "{\"query\":[1,0],\"ef_search\":1e9}", 400, NULL);
    STEP(&c, "POST /search", "{\"query\":[1,0],\"ef_search\":1.5}", 400, NULL);
    STEP(&c, "POST /search", "{\"query\":[1,0],\"k\":65537}", 400, NULL);
    STEP(&c, "POST /search", "{\"query\":[1,0],\"distance\":\"nope\"}", 400, "invalid_distance");
    STEP(&c, "POST /search", "{\"query\":[1],\"k\":1}", 400, "dimension_mismatch");
    done(&c);
}

static void test_text_and_hybrid(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    STEP(&c, "POST /search/text", "{\"query\":\"cat\"}", 400, "text_search_disabled");
    CHECK(rest_text_enable(c.db, "body") == 0);
    STEP(&c, "POST /vectors", "{\"id\":\"cat\",\"data\":[1,0],\"metadata\":{\"body\":\"a small cat sleeps\",\"g\":\"p\"}}", 201, NULL);
    STEP(&c, "POST /vectors", "{\"id\":\"dog\",\"data\":[0,1],\"metadata\":{\"body\":\"a large dog runs\",\"g\":\"q\"}}", 201, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"cat\"}", 200, "\"id\":\"cat\"");
    STEP(&c, "POST /search/text", "{\"query\":\"cat\"}", 200, "\"count\":1");
    STEP(&c, "POST /search/text", "{\"query\":\"cat dog\",\"filter\":{\"g\":\"q\"}}", 200, "!\"id\":\"cat\"");
    STEP(&c, "POST /vectors", "{\"id\":\"cat2\",\"data\":[2,0],\"metadata\":{\"body\":\"another cat\",\"g\":\"p\"}}", 201, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"cat\"}", 200, "\"count\":2");
    STEP(&c, "PUT /vectors/id/cat2", "{\"metadata\":{\"body\":\"now a bird\"}}", 200, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"cat\"}", 200, "\"count\":1");
    STEP(&c, "POST /search/text", "{\"query\":\"bird\"}", 200, "\"id\":\"cat2\"");
    STEP(&c, "DELETE /vectors/id/cat", NULL, 200, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"cat\"}", 200, "\"count\":0");
    STEP(&c, "POST /compact", NULL, 200, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"dog\"}", 200, "\"id\":\"dog\"");
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"k\":2}", 200, "\"text_score\"");
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"k\":2}", 200, "\"id\":\"cat2\"");
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"k\":1,\"fusion\":\"linear\",\"vector_weight\":0}", 200, "\"id\":\"dog\"");
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"fusion\":\"dbsf\"}", 200, NULL);
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"fusion\":\"x\"}", 400, NULL);
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"vector_weight\":-1}", 400, NULL);
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0]}", 400, NULL);
    STEP(&c, "POST /search/hybrid", "{\"text\":\"dog\"}", 400, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"\"}", 400, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"lar\"}", 200, "\"count\":0");
    STEP(&c, "POST /search/text", "{\"query\":\"lar\",\"prefix\":\"last\"}", 200, "\"id\":\"dog\"");
    STEP(&c, "POST /search/text", "{\"query\":\"lar*\",\"prefix\":\"star\"}", 200, "\"id\":\"dog\"");
    STEP(&c, "POST /search/text", "{\"query\":\"brid\",\"fuzzy\":\"auto\"}", 200, "\"id\":\"cat2\"");
    STEP(&c, "POST /search/text", "{\"query\":\"brid\",\"fuzzy\":1}", 200, "\"id\":\"cat2\"");
    STEP(&c, "POST /search/text", "{\"query\":\"large dog\",\"phrase\":true}", 200, "\"count\":1");
    STEP(&c, "POST /search/text", "{\"query\":\"dog large\",\"phrase\":true}", 200, "\"count\":0");
    STEP(&c, "POST /search/text", "{\"query\":\"dog\",\"highlight\":true}", 200, "a large <em>dog</em> runs");
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"highlight\":{\"pre_tag\":\"[\",\"post_tag\":\"]\"}}", 200, "large [dog]");
    STEP(&c, "POST /search/hybrid", "{\"query\":[2,0],\"text\":\"dog\",\"filter\":{\"g\":\"q\"}}", 200, "\"count\":1");
    STEP(&c, "POST /search", "{\"query\":[5,4],\"k\":1}", 200, "\"distance\":5,");
    STEP(&c, "POST /search/hybrid", "{\"query\":[5,4],\"text\":\"bird\",\"k\":1}", 200, "\"distance\":5,");
    STEP(&c, "POST /search/text", "{\"query\":\"dog\",\"prefix\":\"x\"}", 400, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"dog\",\"fuzzy\":3}", 400, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"dog\",\"phrase\":1}", 400, NULL);
    STEP(&c, "POST /search/text", "{\"query\":\"dog\",\"highlight\":{\"max_length\":0}}", 400, NULL);
    done(&c);
}

static void test_sql(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_FLAT);
    STEP(&c, "POST /vectors", "{\"id\":\"a\",\"data\":[1,0],\"metadata\":{\"n\":1}}", 201, NULL);
    STEP(&c, "POST /vectors", "{\"id\":\"b\",\"data\":[2,0],\"metadata\":{\"n\":2}}", 201, NULL);
    STEP(&c, "POST /sql", "{\"query\":\"SELECT * FROM vectors WHERE n = 2;\"}", 200, "\"id\":\"b\"");
    STEP(&c, "POST /sql", "{\"query\":\"SELECT COUNT(*) FROM vectors\"}", 200, "\"values\":[\"2\"]");
    STEP(&c, "POST /sql", "{\"query\":\"UPDATE vectors SET n = 5 WHERE n = 2\"}", 200, "\"affected\":1");
    STEP(&c, "POST /sql", "{\"query\":\"UPDATE vectors SET chunk_id = 'z' WHERE n = 1\"}", 400, "chunk_id");
    STEP(&c, "POST /sql", "{\"query\":\"SELECT * FROM vectors LIMIT 10001\"}", 400, NULL);
    STEP(&c, "POST /sql", "{\"query\":\"SELECT * FROM vectors OFFSET 1\"}", 400, NULL);
    STEP(&c, "POST /sql", "{\"query\":\"SELECT\"}", 400, "sql_error");
    STEP(&c, "POST /sql", "{\"query\":\"SELECT * FROM vectors; DELETE FROM vectors WHERE n = 1\"}", 400, "sql_error");
    STEP(&c, "POST /sql", "{}", 400, NULL);
    STEP(&c, "POST /sql", "{\"query\":\"DELETE FROM vectors WHERE n = 5\"}", 200, "\"affected\":1");
    g_cfg.read_only = 1;
    STEP(&c, "POST /sql", "{\"query\":\"DELETE FROM vectors WHERE n = 1\"}", 403, NULL);
    STEP(&c, "POST /sql", "{\"query\":\"SELECT * FROM vectors\"}", 200, "\"row_count\":1");
    done(&c);
}

static void test_train(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    STEP(&c, "POST /train", "{\"vectors\":[[1,0]]}", 400, "no_training");
    done(&c);
    c = fresh(GV_INDEX_TYPE_IVFFLAT);
    char *body = (char *)malloc(40000);
    size_t n = (size_t)snprintf(body, 40000, "{\"vectors\":[");
    for (int i = 0; i < 1000; i++) n += (size_t)snprintf(body + n, 40000 - n, "%s[%d,%d]", i ? "," : "", i % 37, i % 11);
    snprintf(body + n, 40000 - n, "]}");
    STEP(&c, "POST /train", body, 200, "Index trained");
    STEP(&c, "POST /vectors", "{\"id\":\"a\",\"data\":[3,4]}", 201, NULL);
    STEP(&c, "POST /search", "{\"query\":[3,4],\"k\":1,\"nprobe\":64}", 200, "\"id\":\"a\"");
    STEP(&c, "POST /train", "{\"vectors\":[[1]]}", 400, NULL);
    STEP(&c, "POST /train", "{\"vectors\":[\"AACAPw==\"]}", 400, "invalid_vector");
    STEP(&c, "POST /train", "{\"vectors\":[]}", 400, NULL);
    free(body);
    done(&c);
}

static void test_backup(void) {
    char dir[512], path[700], restored[700];
    CHECK(gv_test_make_temp_path(dir, sizeof(dir), "gv_rest_backup", "") == 0);
    rmdir(dir);
#ifdef _WIN32
    CHECK(_mkdir(dir) == 0);
#else
    CHECK(mkdir(dir, 0700) == 0);
#endif
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_FLAT);
    STEP(&c, "POST /vectors", "{\"id\":\"a\",\"data\":[1,0]}", 201, NULL);
    STEP(&c, "POST /backup", NULL, 400, "backup_disabled");
    c.backup_dir = dir;
    STEP(&c, "POST /backup", "{\"name\":\"../x\"}", 400, "invalid_name");
    STEP(&c, "POST /backup", "{\"name\":\"a/b\"}", 400, "invalid_name");
    STEP(&c, "POST /backup", "{\"name\":\".hidden\"}", 400, "invalid_name");
    STEP(&c, "POST /backup", "{\"name\":4}", 400, "invalid_name");
    STEP(&c, "POST /backup", "{\"name\":\"one\"}", 200, "main-one.gvbak");
    STEP(&c, "POST /backup", "{\"name\":\"one\"}", 409, "backup_exists");
    snprintf(path, sizeof(path), "%s/main-one.gvbak", dir);
    snprintf(restored, sizeof(restored), "%s/restored.gvdb", dir);
    GV_BackupResult *r = backup_restore(path, restored, NULL, NULL, NULL);
    CHECK(r && r->success);
    backup_result_free(r);
    GV_Database *db = db_open(restored, 2, GV_INDEX_TYPE_FLAT);
    CHECK(db && database_live_count(db) == 1);
    db_close(db);
    remove(path);
    done(&c);
}

typedef struct {
    GV_HandlerContext *c;
    int from;
} Worker;

static void *hammer(void *arg) {
    Worker *w = (Worker *)arg;
    char body[160], line[64];
    for (int i = 0; i < 150; i++) {
        int n = w->from + i % 25;
        snprintf(body, sizeof(body), "{\"id\":\"r%d\",\"data\":[%d,%d],\"metadata\":{\"body\":\"word%d\"}}", n, n, i, n);
        rest_response_free(rest_send(w->c, "POST /vectors/upsert", body));
        snprintf(line, sizeof(line), "GET /vectors/id/r%d", n);
        GV_HttpResponse *r = rest_send(w->c, line, NULL);
        snprintf(body, sizeof(body), "\"id\":\"r%d\"", n);
        if (!r || r->status != 200 || !strstr(r->body, body)) __atomic_add_fetch(&g_failed, 1, __ATOMIC_RELAXED);
        rest_response_free(r);
        rest_response_free(rest_send(w->c, "POST /search", "{\"query\":[3,1],\"k\":5}"));
        snprintf(body, sizeof(body), "{\"query\":\"word%d\"}", n);
        rest_response_free(rest_send(w->c, "POST /search/text", body));
        if (i % 40 == 39) rest_response_free(rest_send(w->c, "POST /compact", NULL));
    }
    return NULL;
}

static void test_concurrent_upserts_and_compaction(void) {
    GV_HandlerContext c = fresh(GV_INDEX_TYPE_HNSW);
    CHECK(rest_text_enable(c.db, "body") == 0);
    pthread_t t[4];
    Worker w[4];
    for (int i = 0; i < 4; i++) {
        w[i] = (Worker){&c, i * 25};
        CHECK(pthread_create(&t[i], NULL, hammer, &w[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    CHECK(database_live_count(c.db) == 100);
    STEP(&c, "POST /search/text", "{\"query\":\"word42\"}", 200, "\"id\":\"r42\"");
    done(&c);
}

int main(void) {
    RUN(test_ids_crud);
    RUN(test_packed_vectors);
    RUN(test_packed_round_trip);
    RUN(test_upsert);
    RUN(test_text_is_utf8);
    RUN(test_hostile_ids);
    RUN(test_ids_survive_compaction);
    RUN(test_listing);
    RUN(test_long_listing);
    RUN(test_listing_during_updates);
    RUN(test_filters_everywhere);
    RUN(test_search_tuning);
    RUN(test_text_and_hybrid);
    RUN(test_sql);
    RUN(test_train);
    RUN(test_backup);
    RUN(test_concurrent_upserts_and_compaction);
    return g_failed ? 1 : 0;
}
