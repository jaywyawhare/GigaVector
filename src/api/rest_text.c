/**
 * @file rest_text.c
 * @brief REST text search and hybrid search over the text index of a database.
 */
#include "api/rest_internal.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "core/memory.h"
#include "schema/metadata.h"
#include "search/distance.h"
#include "search/hybrid_search.h"
#include "storage/db_index_ops.h"
#include "storage/db_text.h"

#define REST_TEXT_QUERY_MAX 8192u
#define REST_TEXT_TAG_MAX 64u

int rest_text_enable(GV_Database *db, const char *field) {
    char have[GV_DB_TEXT_FIELD_MAX];
    if (db_text_field(db, have, sizeof(have)) >= 0 && strcmp(have, field) == 0) return 0;
    return db_text_enable(db, field, NULL);
}

/** One ranked row of a text or hybrid answer. */
typedef struct {
    size_t slot;
    double score;
    int by_vector;          /**< The vector side of a hybrid search found it. */
    int by_text;
    double text_score;
} RestRanked;

/** What a text or hybrid request asks for, beside its vector part. */
typedef struct {
    const char *text;
    char *filter;
    int phrase;
    int highlight;
    GV_TextSearchOptions match;
    GV_TextHighlightOptions mark;
} RestTextQuery;

/** @brief Append the ranked rows with ids and the parts @p shape asks for; rows deleted meanwhile are left out. */
static size_t text_emit(RestSb *sb, const GV_Database *db, const RestRanked *hits, size_t n,
                        const RestKnn *q, const RestTextQuery *t) {
    size_t dim = database_dimension(db), emitted = 0;
    float *vec = rest_vectors_alloc(1, dim);
    if (!vec) sb->err = 1;
    for (size_t i = 0; i < n && vec; i++) {
        GV_Metadata *meta = NULL;
        if (db_get_vector_copy(db, hits[i].slot, vec, dim, &meta) != 0) {
            metadata_free(meta);
            continue;
        }
        char id[GV_REST_RESULT_ID_MAX];
        rest_row_id_from_metadata(db, meta, id, sizeof(id));
        rest_sb_puts(sb, emitted++ ? ",{" : "{");
        rest_sb_row(sb, hits[i].slot, id);
        rest_sb_puts(sb, ",\"score\":");
        rest_sb_number(sb, hits[i].score);
        if (hits[i].by_vector) {
            rest_sb_puts(sb, ",\"distance\":");
            rest_sb_number(sb, gv_distance_raw(q->query, vec, dim, q->metric));
        }
        if (hits[i].by_text) {
            rest_sb_puts(sb, ",\"text_score\":");
            rest_sb_number(sb, hits[i].text_score);
        }
        char *marked = t->highlight ? db_text_highlight(db, hits[i].slot, t->text, &t->match, &t->mark) : NULL;
        if (marked) {
            rest_sb_puts(sb, ",\"highlight\":");
            rest_sb_string(sb, marked);
            text_highlight_free(marked);
        }
        rest_sb_row_parts(sb, vec, dim, meta, q->shape);
        rest_sb_puts(sb, "}");
        metadata_free(meta);
    }
    gv_free(vec);
    return emitted;
}

static GV_HttpResponse *text_answer(const GV_Database *db, const RestRanked *hits, size_t n, const RestKnn *q,
                                    const RestTextQuery *t, const struct timespec *start) {
    RestSb sb = {0};
    rest_sb_puts(&sb, "{\"results\":[");
    size_t emitted = text_emit(&sb, db, hits, n, q, t);
    rest_sb_puts(&sb, "],\"count\":");
    rest_sb_number(&sb, (double)emitted);
    rest_sb_puts(&sb, ",\"latency_ms\":");
    rest_sb_number(&sb, rest_elapsed_ms(start));
    rest_sb_puts(&sb, "}");
    return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
}

/** @brief Read the "prefix" and "fuzzy" matching options; NULL when valid. */
static GV_HttpResponse *text_match_parse(const GV_JsonValue *body, GV_TextSearchOptions *out) {
    static const char *const modes[] = {"off", "last", "star"};
    text_search_options_init(out);
    const GV_JsonValue *prefix = gv_json_object_get(body, "prefix"), *fuzzy = gv_json_object_get(body, "fuzzy");
    if (prefix) {
        const char *name = gv_json_get_string(prefix);
        int i = 0;
        while (i < 3 && (!name || strcmp(name, modes[i]) != 0)) i++;
        if (i == 3) return rest_bad_request("invalid_request", "'prefix' must be off, last or star");
        out->prefix = (GV_TextPrefixMode)i;
    }
    if (fuzzy) {
        const char *name = gv_json_get_string(fuzzy);
        size_t edits = 0;
        if (name && strcmp(name, "auto") == 0) {
            out->fuzzy = GV_TEXT_FUZZY_AUTO;
        } else if (rest_json_size(body, "fuzzy", 0, 2, &edits) != 0) {
            return rest_bad_request("invalid_request", "'fuzzy' must be 0, 1, 2 or \"auto\"");
        } else {
            out->fuzzy = (int)edits;
        }
    }
    return NULL;
}

/** @brief Read "highlight": true, or an object with pre_tag, post_tag, max_length and escape_html; NULL when valid. */
static GV_HttpResponse *text_highlight_parse(const GV_JsonValue *body, RestTextQuery *t) {
    const GV_JsonValue *v = gv_json_object_get(body, "highlight");
    bool on = false;
    text_highlight_options_init(&t->mark);
    if (!v || gv_json_is_null(v)) return NULL;
    if (gv_json_is_bool(v)) {
        gv_json_get_bool(v, &on);
        t->highlight = on;
        return NULL;
    }
    const GV_JsonValue *pre = gv_json_object_get(v, "pre_tag"), *post = gv_json_object_get(v, "post_tag");
    const GV_JsonValue *escape = gv_json_object_get(v, "escape_html");
    if (pre) t->mark.pre_tag = gv_json_get_string(pre);
    if (post) t->mark.post_tag = gv_json_get_string(post);
    if (!gv_json_is_object(v) || !t->mark.pre_tag || !t->mark.post_tag || strlen(t->mark.pre_tag) > REST_TEXT_TAG_MAX ||
        strlen(t->mark.post_tag) > REST_TEXT_TAG_MAX || (escape && !gv_json_is_bool(escape)) ||
        rest_json_size(v, "max_length", 1, 65536, &t->mark.max_length) != 0) {
        return rest_bad_request("invalid_request",
                                "'highlight' must be true or {pre_tag, post_tag, max_length, escape_html}");
    }
    if (escape) gv_json_get_bool(escape, &on);
    t->mark.escape_html = on;
    t->highlight = 1;
    return NULL;
}

/** @brief Read the text part of a request, whose words are under @p key; NULL when valid. Free t->filter. */
static GV_HttpResponse *text_query_parse(const GV_Database *db, const GV_JsonValue *body, const char *key,
                                         RestTextQuery *t) {
    memset(t, 0, sizeof(*t));
    if (db_text_field(db, NULL, 0) < 0) {
        return rest_bad_request("text_search_disabled",
                                "No text field is configured (GV_TEXT_FIELD, or text_field of the collection)");
    }
    t->text = gv_json_get_string(gv_json_object_get(body, key));
    if (!t->text || !t->text[0] || strlen(t->text) > REST_TEXT_QUERY_MAX) {
        return rest_bad_request("invalid_request", "The query text must be a string of 1 to 8192 bytes");
    }
    if (rest_filter_text(body, &t->filter) != 0) {
        return rest_bad_request("invalid_filter",
                                "Filter fields must be identifiers and values strings, numbers or booleans");
    }
    GV_HttpResponse *resp = text_match_parse(body, &t->match);
    return resp ? resp : text_highlight_parse(body, t);
}

static GV_HttpResponse *text_failed(void) {
    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed", "Text search failed");
}

/** @brief Run @p search until no compaction renumbers the rows between the search and the reading of its hits. */
static GV_HttpResponse *text_run(const GV_Database *db, const RestKnn *q, const RestTextQuery *t, void *arg,
                                 int (*search)(const GV_Database *, const RestKnn *, const RestTextQuery *, void *,
                                               RestRanked *)) {
    RestRanked *hits = (RestRanked *)gv_calloc(q->k, sizeof(*hits));
    if (!hits) return rest_memory_error();
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    GV_HttpResponse *resp = NULL;
    for (int attempt = 0; attempt < GV_REST_READ_RETRIES; attempt++) {
        uint64_t epoch = db_compaction_epoch(db);
        int n = search(db, q, t, arg, hits);
        rest_response_free(resp);
        resp = n < 0 ? text_failed() : text_answer(db, hits, (size_t)n, q, t, &start);
        if (n < 0 || db_compaction_epoch(db) == epoch) break;
    }
    gv_free(hits);
    return resp;
}

/** @brief Best rows by BM25 for text_run(); @p arg is an array of q->k results. */
static int text_search(const GV_Database *db, const RestKnn *q, const RestTextQuery *t, void *arg, RestRanked *hits) {
    GV_FTResult *found = (GV_FTResult *)arg;
    int n = (t->phrase ? db_text_search_phrase : db_text_search)(db, t->text, q->k, &t->match, t->filter, found);
    for (int i = 0; i < n; i++) hits[i] = (RestRanked){.slot = found[i].doc_id, .score = found[i].score};
    if (n > 0) ft_free_results(found, (size_t)n);
    return n;
}

GV_HttpResponse *rest_handle_search_text(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    RestKnn q;
    RestTextQuery t = {0};
    bool phrase = false;
    resp = rest_knn_parse(body, database_dimension(ctx->db), (RestResultShape){0, 1}, &q);
    if (!resp) resp = text_query_parse(ctx->db, body, "query", &t);
    const GV_JsonValue *whole = gv_json_object_get(body, "phrase");
    if (!resp && whole && !gv_json_is_bool(whole)) resp = rest_bad_request("invalid_request", "'phrase' must be a boolean");
    if (!resp && whole) gv_json_get_bool(whole, &phrase);
    t.phrase = phrase;
    if (!resp) resp = rest_charge_queries(ctx, request, 1);
    GV_FTResult *found = resp ? NULL : (GV_FTResult *)gv_calloc(q.k, sizeof(*found));
    if (!resp) resp = found ? text_run(ctx->db, &q, &t, found, text_search) : rest_memory_error();
    gv_free(found);
    gv_free(t.filter);
    rest_knn_free(&q);
    gv_json_free(body);
    return resp;
}

/** @brief Read the fusion options of a hybrid request; NULL when valid. */
static GV_HttpResponse *hybrid_parse(const GV_JsonValue *body, const RestKnn *q, GV_HybridConfig *f) {
    static const struct { const char *name; GV_FusionType type; } methods[] = {
        {"rrf", GV_FUSION_WEIGHTED_RRF}, {"linear", GV_FUSION_LINEAR}, {"dbsf", GV_FUSION_DBSF},
    };
    size_t most = q->k > GV_REST_MAX_K / 4 ? GV_REST_MAX_K : q->k * 4;
    *f = (GV_HybridConfig){GV_FUSION_WEIGHTED_RRF, 1.0, 1.0, 60.0, q->metric, most < 100 ? 100 : most};
    const GV_JsonValue *name = gv_json_object_get(body, "fusion");
    if (name) {
        size_t i = 0;
        const char *text = gv_json_get_string(name);
        while (i < 3 && (!text || strcmp(text, methods[i].name) != 0)) i++;
        if (i == 3) return rest_bad_request("invalid_request", "'fusion' must be rrf, linear or dbsf");
        f->fusion_type = methods[i].type;
    }
    if (rest_json_double(body, "vector_weight", &f->vector_weight) != 0 ||
        rest_json_double(body, "text_weight", &f->text_weight) != 0 ||
        rest_json_double(body, "rrf_k", &f->rrf_k) != 0 || f->vector_weight < 0 || f->text_weight < 0 ||
        f->vector_weight + f->text_weight <= 0 || f->rrf_k <= 0) {
        return rest_bad_request("invalid_request", "Weights must be non-negative and 'rrf_k' positive");
    }
    if (rest_json_size(body, "candidates", 1, GV_REST_MAX_K, &f->prefetch_k) != 0) {
        return rest_bad_request("invalid_request", "'candidates' must be between 1 and 65536");
    }
    if (f->prefetch_k < q->k) f->prefetch_k = q->k;
    return NULL;
}

typedef struct {
    GV_HybridSearcher *searcher;
    GV_HybridResult *found;
} RestHybrid;

/** @brief Best rows of both searches fused, for text_run(); @p arg is a RestHybrid. */
static int hybrid_run(const GV_Database *db, const RestKnn *q, const RestTextQuery *t, void *arg, RestRanked *hits) {
    (void)db;
    const RestHybrid *h = (const RestHybrid *)arg;
    GV_SearchOverride prev = rest_knn_tune(q);
    int n = hybrid_search_opts(h->searcher, q->query, t->text, q->k, &t->match, t->filter, h->found, NULL);
    gv_search_override_restore(prev);
    for (int i = 0; i < n; i++) {
        const GV_HybridResult *r = &h->found[i];
        hits[i] = (RestRanked){.slot = r->vector_index, .score = r->combined_score, .by_vector = r->vector_rank > 0,
                               .by_text = r->text_rank > 0, .text_score = r->text_score};
    }
    return n;
}

GV_HttpResponse *rest_handle_search_hybrid(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    size_t dim = database_dimension(ctx->db);
    RestKnn q;
    RestTextQuery t = {0};
    GV_HybridConfig f;
    RestHybrid h = {0};
    resp = rest_knn_parse(body, dim, (RestResultShape){0, 1}, &q);
    if (!resp) resp = hybrid_parse(body, &q, &f);
    if (!resp) resp = text_query_parse(ctx->db, body, "text", &t);
    if (!resp) q.query = rest_query_vector(body, dim, &resp);
    if (!resp) resp = rest_charge_queries(ctx, request, 1);
    if (!resp) {
        h.searcher = hybrid_create(ctx->db, NULL, &f);
        h.found = (GV_HybridResult *)gv_calloc(q.k, sizeof(*h.found));
        resp = h.searcher && h.found ? text_run(ctx->db, &q, &t, &h, hybrid_run) : rest_memory_error();
    }
    hybrid_destroy(h.searcher);
    gv_free(h.found);
    gv_free(t.filter);
    rest_knn_free(&q);
    gv_json_free(body);
    return resp;
}
