/**
 * @file text_highlight.c
 * @brief Marks the words of a text that match a query (see bm25.h).
 */

#include "multimodal/text_index.h"
#include "core/memory.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t start, end;
    size_t clause;
} TextSpan;

typedef struct {
    char *s;
    size_t n, cap;
    int bad;
} TextOut;

void text_highlight_options_init(GV_TextHighlightOptions *opts) {
    if (opts) *opts = (GV_TextHighlightOptions){.pre_tag = "<em>", .post_tag = "</em>", .max_length = 160};
}

void text_highlight_free(char *s) { gv_free(s); }

/** @brief Append @p n bytes. */
static void text_out(TextOut *o, const char *s, size_t n) {
    if (o->cap - o->n <= n) {
        size_t cap = (o->cap + n + 32) * 2;
        char *ns = o->bad ? NULL : gv_realloc(o->s, cap);
        if (!ns) {
            o->bad = 1;
            return;
        }
        o->s = ns;
        o->cap = cap;
    }
    memcpy(o->s + o->n, s, n);
    o->n += n;
    o->s[o->n] = '\0';
}

/** @brief Append source text, escaping it for HTML when @p escape is set. */
static void text_out_source(TextOut *o, const char *s, size_t n, int escape) {
    size_t from = 0;
    for (size_t i = 0; escape && i < n; i++) {
        const char *e = s[i] == '&' ? "&amp;" : s[i] == '<' ? "&lt;" : s[i] == '>' ? "&gt;" : s[i] == '"' ? "&quot;"
                      : s[i] == '\'' ? "&#39;" : NULL;
        if (!e) continue;
        text_out(o, s + from, i - from);
        text_out(o, e, strlen(e));
        from = i + 1;
    }
    text_out(o, s + from, n - from);
}

/** @brief List the words of @p words that match a clause; returns their number. */
static size_t text_spans(const GV_TextTokens *words, const GV_TextClause *c, size_t n, TextSpan *out) {
    size_t cnt = 0;
    for (size_t i = 0; i < words->n; i++) {
        for (size_t q = 0; q < n; q++) {
            if (!gv_text_clause_matches(&c[q], words->buf + words->v[i].text)) continue;
            out[cnt++] = (TextSpan){words->v[i].start, words->v[i].end, q};
            break;
        }
    }
    return cnt;
}

/** @brief First of the spans whose passage of @p max bytes holds the most distinct clauses, then the most matches. */
static size_t text_best_span(const TextSpan *s, size_t n, size_t max, size_t *in_clause) {
    size_t best = 0, best_distinct = 0, best_n = 0, distinct = 0, to = 0;
    for (size_t from = 0; from < n; from++) {
        while (to < n && (to == from || s[to].end - s[from].start <= max)) distinct += in_clause[s[to++].clause]++ == 0;
        if (distinct > best_distinct || (distinct == best_distinct && to - from > best_n)) {
            best = from;
            best_distinct = distinct;
            best_n = to - from;
        }
        distinct -= --in_clause[s[from].clause] == 0;
    }
    return best;
}

/** @brief Largest passage of @p max bytes around [@p from, @p to), cut between words of @p words. */
static void text_passage(const GV_TextTokens *words, size_t len, size_t max, size_t *from, size_t *to) {
    size_t a = *from, b = *to, spare = max > b - a ? max - (b - a) : 0;
    size_t left = a > spare / 2 ? a - spare / 2 : 0;
    size_t right = len - left > max ? left + max : len;
    if (right == len && len > max) left = len - max;
    if (right < b) right = b;
    if (left > a) left = a;
    size_t start = left == 0 ? 0 : a, end = right == len ? len : b;
    for (size_t i = 0; i < words->n; i++) {
        if (left > 0 && words->v[i].start >= left && words->v[i].start < start) start = words->v[i].start;
        if (right < len && words->v[i].end <= right && words->v[i].end > end) end = words->v[i].end;
    }
    *from = start;
    *to = end;
}

char *gv_text_highlight(const void *owner, GV_TextAnalyzeFn analyze, const char *query, const char *text,
                        const GV_TextSearchOptions *search, const GV_TextHighlightOptions *opts) {
    GV_TextHighlightOptions o;
    text_highlight_options_init(&o);
    if (opts) o = *opts;
    if (!o.pre_tag || !o.post_tag) return NULL;
    GV_TextTokens q = {0}, words = {0};
    GV_TextClause *clauses = NULL;
    TextSpan *spans = NULL;
    size_t *counts = NULL, n = 0, len = strlen(text), from = 0, to = len;
    TextOut out = {0};
    if (analyze(owner, query, &q) != 0 || analyze(owner, text, &words) != 0 ||
        gv_text_clauses(&q, query, search, &clauses, &n) != 0)
        goto fail;
    spans = gv_alloc((words.n + 1) * sizeof(*spans));
    counts = gv_calloc(n + 1, sizeof(*counts));
    if (!spans || !counts) goto fail;
    size_t cnt = text_spans(&words, clauses, n, spans);
    if (o.max_length && len > o.max_length) {
        size_t best = cnt ? text_best_span(spans, cnt, o.max_length, counts) : 0, last = best;
        while (last + 1 < cnt && spans[last + 1].end - spans[best].start <= o.max_length) last++;
        from = cnt ? spans[best].start : 0;
        to = cnt ? spans[last].end : 0;
        text_passage(&words, len, o.max_length, &from, &to);
    }
    text_out(&out, "", 0);
    for (size_t i = 0; i < cnt; i++) {
        if (spans[i].start < from || spans[i].end > to) continue;
        text_out_source(&out, text + from, spans[i].start - from, o.escape_html);
        text_out(&out, o.pre_tag, strlen(o.pre_tag));
        text_out_source(&out, text + spans[i].start, spans[i].end - spans[i].start, o.escape_html);
        text_out(&out, o.post_tag, strlen(o.post_tag));
        from = spans[i].end;
    }
    text_out_source(&out, text + from, to - from, o.escape_html);
    if (out.bad) goto fail;
    goto done;
fail:
    gv_free(out.s);
    out.s = NULL;
done:
    gv_free(counts);
    gv_free(spans);
    gv_free(clauses);
    gv_text_tokens_free(&words);
    gv_text_tokens_free(&q);
    return out.s;
}
