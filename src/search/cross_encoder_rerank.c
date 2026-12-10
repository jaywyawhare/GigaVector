/**
 * @file cross_encoder_rerank.c
 * @brief Cross-encoder reranking with ONNX and fallback implementations.
 *
 * When an ONNX model is loaded, delegates to onnx_rerank() for true
 * neural cross-encoder scoring. When no model is available (NULL path or
 * ONNX Runtime not compiled in), falls back to a fast TF-IDF-like term
 * overlap score that approximates relevance.
 */

#include "search/cross_encoder_rerank.h"
#include "multimodal/onnx.h"
#include "core/heap.h"
#include "core/memory.h"

#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define CE_MAX_TOKEN_LEN 128
#define CE_MAX_TERMS     512

struct GV_CrossEncoder {
    GV_ONNXModel *model;
    size_t        max_seq_len;
    int           using_fallback;
};

typedef struct {
    char   word[CE_MAX_TOKEN_LEN];
    size_t len;
} CETerm;

/** Return the next lowercase alphabetic token of at least 3 letters from @p *pp into @p token, or 0 at end of text. */
static size_t next_token(const char **pp, char *token) {
    const char *p = *pp;
    for (;;) {
        while (*p && !isalpha((unsigned char)*p)) p++;
        if (!*p) {
            *pp = p;
            return 0;
        }
        size_t tlen = 0;
        while (*p && isalpha((unsigned char)*p) && tlen < CE_MAX_TOKEN_LEN - 1)
            token[tlen++] = (char)tolower((unsigned char)*p++);
        token[tlen] = '\0';
        if (tlen >= 3) {
            *pp = p;
            return tlen;
        }
    }
}

/** Index of @p token among the @p count query terms, or -1. */
static int find_term(const CETerm *terms, size_t count, const char *token, size_t len) {
    for (size_t i = 0; i < count; i++)
        if (terms[i].len == len && memcmp(terms[i].word, token, len) == 0) return (int)i;
    return -1;
}

/* ── Public API ────────────────────────────────────────────────────────── */

GV_CrossEncoder *cross_encoder_create(const char *model_path, size_t max_seq_len) {
    GV_CrossEncoder *ce = (GV_CrossEncoder *)gv_calloc(1, sizeof(GV_CrossEncoder));
    if (!ce) return NULL;

    ce->max_seq_len = max_seq_len > 0 ? max_seq_len : 512;

    if (model_path && onnx_available()) {
        GV_ONNXConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.model_path    = model_path;
        cfg.num_threads   = 4;
        cfg.optimization_level = 2;

        ce->model = onnx_load(&cfg);
        if (ce->model) {
            ce->using_fallback = 0;
            return ce;
        }
    }

    /* Fallback mode: no ONNX model available */
    ce->model = NULL;
    ce->using_fallback = 1;
    return ce;
}

void cross_encoder_destroy(GV_CrossEncoder *ce) {
    if (!ce) return;
    if (ce->model) onnx_destroy(ce->model);
    gv_free(ce);
}

int cross_encoder_rerank_batch(GV_CrossEncoder *ce, const char *query,
                               const char **document_texts, size_t doc_count,
                               float *out_scores) {
    if (!ce || !query) return -1;
    if (doc_count == 0) return 0;
    if (!document_texts || !out_scores) return -1;

    if (!ce->using_fallback && ce->model) {
        return onnx_rerank(ce->model, query, document_texts, doc_count, out_scores);
    }

    size_t qlen = strlen(query);
    size_t qcap = qlen / 3 + 1 < CE_MAX_TERMS ? qlen / 3 + 1 : CE_MAX_TERMS;
    CETerm *terms = (CETerm *)gv_alloc(qcap * sizeof(CETerm));
    if (!terms) return -1;
    size_t qcount = 0;
    char token[CE_MAX_TOKEN_LEN];
    const char *p = query;
    size_t tlen;
    while (qcount < qcap && (tlen = next_token(&p, token)) != 0) {
        if (find_term(terms, qcount, token, tlen) >= 0) continue;
        memcpy(terms[qcount].word, token, tlen + 1);
        terms[qcount++].len = tlen;
    }
    if (qcount == 0) {
        gv_free(terms);
        memset(out_scores, 0, doc_count * sizeof(float));
        return 0;
    }

    float *tf = (float *)gv_calloc(doc_count * qcount + 2 * qcount, sizeof(float));
    if (!tf) {
        gv_free(terms);
        return -1;
    }
    float *df = tf + doc_count * qcount;
    float *idf = df + qcount;
    for (size_t i = 0; i < doc_count; i++) {
        float *row = tf + i * qcount;
        p = document_texts[i] ? document_texts[i] : "";
        while ((tlen = next_token(&p, token)) != 0) {
            int t = find_term(terms, qcount, token, tlen);
            if (t >= 0 && row[t]++ == 0.0f) df[t] += 1.0f;
        }
    }
    for (size_t t = 0; t < qcount; t++)
        idf[t] = logf(((float)doc_count + 1.0f) / (df[t] + 1.0f)) + 1.0f;
    for (size_t i = 0; i < doc_count; i++) {
        const float *row = tf + i * qcount;
        float score = 0.0f;
        for (size_t t = 0; t < qcount; t++) score += row[t] * idf[t];
        out_scores[i] = score / (float)qcount;
    }

    gv_free(tf);
    gv_free(terms);
    return 0;
}

typedef struct {
    size_t index;
    float  score;
} CEScoreEntry;

/** Order entries by score descending, then by original position. */
static int compare_scores_desc(const void *a, const void *b) {
    const CEScoreEntry *ea = (const CEScoreEntry *)a;
    const CEScoreEntry *eb = (const CEScoreEntry *)b;
    if (eb->score > ea->score) return  1;
    if (eb->score < ea->score) return -1;
    return (ea->index > eb->index) - (ea->index < eb->index);
}

int cross_encoder_rerank(GV_CrossEncoder *ce, const char *query,
                         GV_SearchResult *results, size_t count,
                         GV_CrossEncoderTextGetter text_getter, void *user_data) {
    if (!ce || !query || !results || !text_getter) return -1;
    if (count == 0) return 0;

    const char **texts = (const char **)gv_calloc(count, sizeof(char *));
    CEScoreEntry *entries = (CEScoreEntry *)gv_calloc(count, sizeof(CEScoreEntry));
    float *scores = (float *)gv_calloc(count, sizeof(float));
    GV_SearchResult *tmp = (GV_SearchResult *)gv_calloc(count, sizeof(GV_SearchResult));
    int rc = -1;
    if (!texts || !entries || !scores || !tmp) goto out;

    for (size_t i = 0; i < count; i++) {
        texts[i] = text_getter(i, user_data);
        if (!texts[i]) texts[i] = "";
    }
    if (cross_encoder_rerank_batch(ce, query, texts, count, scores) != 0) goto out;

    for (size_t i = 0; i < count; i++) {
        entries[i].index = i;
        entries[i].score = scores[i];
    }
    gv_topk_select(entries, count, sizeof(CEScoreEntry), count, compare_scores_desc);

    for (size_t i = 0; i < count; i++) {
        tmp[i] = results[entries[i].index];
        tmp[i].distance = entries[i].score;
    }
    memcpy(results, tmp, count * sizeof(GV_SearchResult));
    rc = 0;

out:
    gv_free(tmp);
    gv_free(texts);
    gv_free(entries);
    gv_free(scores);
    return rc;
}
