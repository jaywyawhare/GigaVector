/**
 * @file phased_ranking.c
 * @brief Multi-stage phased ranking pipeline implementation.
 *
 * Each phase reorders or drops the previous phase's candidates and passes on at most output_k.
 * Phases are guarded by a rwlock held shared for a whole execution; the
 * per-phase statistics are published under a separate mutex.
 */

#include "search/phased_ranking.h"
#include "core/scope.h"
#include "core/heap.h"
#include "core/memory.h"
#include "search/quant_rerank.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "search/distance.h"
#include "search/ranking.h"
#include "search/mmr.h"
#include "search/filter.h"
#include "core/numfmt.h"
#include "core/types.h"
#include "schema/vector.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <pthread.h>
#include "core/compat.h"

/** Maximum number of phases in a single pipeline. */
#define GV_PIPELINE_MAX_PHASES 8

/** Maximum number of metadata fields one ranking expression may read. */
#define GV_PIPELINE_MAX_SIGNALS 32

/**
 * @brief Internal per-phase statistics recorded during execution.
 */
typedef struct {
    size_t input_count;
    size_t output_count;
    double latency_ms;
} PhaseStats;

/**
 * @brief Opaque pipeline structure.
 */
struct GV_Pipeline {
    const GV_Database *db;

    GV_PhaseConfig phases[GV_PIPELINE_MAX_PHASES];
    GV_RankExpr   *exprs[GV_PIPELINE_MAX_PHASES];
    GV_Filter     *filters[GV_PIPELINE_MAX_PHASES];
    size_t         phase_count;

    PhaseStats     stats[GV_PIPELINE_MAX_PHASES];
    double         total_latency_ms;

    pthread_rwlock_t phase_lock;
    pthread_mutex_t  mutex;
};

/**
 * @brief Internal candidate carried between phases.
 */
typedef struct {
    size_t index;       /**< Database vector index. */
    float  score;       /**< Current score. */
    int    phase_id;    /**< Last phase that touched this candidate. */
} Candidate;

static double timespec_to_ms(const struct timespec *ts) {
    return (double)ts->tv_sec * 1000.0 + (double)ts->tv_nsec / 1.0e6;
}

static double elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return timespec_to_ms(end) - timespec_to_ms(start);
}

/** @brief Turn distance scores into similarities (larger = closer) so score-maximising phases rank correctly. */
static void candidates_to_similarity(Candidate *c, size_t n, GV_DistanceType metric) {
    for (size_t i = 0; i < n; i++) {
        c[i].score = gv_distance_to_similarity(c[i].score, metric);
    }
}

/** Order candidates by score ascending, then by database index. */
static int compare_candidates_asc(const void *a, const void *b) {
    const Candidate *ca = (const Candidate *)a;
    const Candidate *cb = (const Candidate *)b;
    if (ca->score < cb->score) return -1;
    if (ca->score > cb->score) return  1;
    return (ca->index > cb->index) - (ca->index < cb->index);
}

/** Order candidates by score descending, then by database index. */
static int compare_candidates_desc(const void *a, const void *b) {
    const Candidate *ca = (const Candidate *)a;
    const Candidate *cb = (const Candidate *)b;
    if (cb->score > ca->score) return  1;
    if (cb->score < ca->score) return -1;
    return (ca->index > cb->index) - (ca->index < cb->index);
}

/** Keep the best min(output_k, count) candidates in sorted order and store that count. */
static void keep_top(const GV_PhaseConfig *config, Candidate *candidates, size_t count,
                     int (*cmp)(const void *, const void *), size_t *out_count) {
    size_t keep = config->output_k;
    if (keep == 0 || keep > count) keep = count;
    *out_count = gv_topk_select(candidates, count, sizeof(Candidate), keep, cmp);
}

/** Release the compiled expression and filter of every phase. */
static void free_compiled_phases(GV_Pipeline *pipe) {
    for (size_t i = 0; i < pipe->phase_count; i++) {
        rank_expr_destroy(pipe->exprs[i]);
        filter_destroy(pipe->filters[i]);
        pipe->exprs[i] = NULL;
        pipe->filters[i] = NULL;
    }
}

GV_Pipeline *pipeline_create(const void *db) {
    if (!db) return NULL;

    const GV_Database *database = (const GV_Database *)db;
    GV_Pipeline *pipe =
        (GV_Pipeline *)gv_db_calloc((GV_Database *)database, 1, sizeof(GV_Pipeline));
    if (!pipe) return NULL;

    pipe->db = database;
    pipe->phase_count = 0;
    pipe->total_latency_ms = 0.0;

    if (pthread_rwlock_init(&pipe->phase_lock, NULL) != 0) {
        gv_db_free((GV_Database *)database, pipe);
        return NULL;
    }
    if (pthread_mutex_init(&pipe->mutex, NULL) != 0) {
        pthread_rwlock_destroy(&pipe->phase_lock);
        gv_db_free((GV_Database *)database, pipe);
        return NULL;
    }

    return pipe;
}

void pipeline_destroy(GV_Pipeline *pipe) {
    if (!pipe) return;
    GV_Database *db = (GV_Database *)pipe->db;
    free_compiled_phases(pipe);
    pthread_rwlock_destroy(&pipe->phase_lock);
    pthread_mutex_destroy(&pipe->mutex);
    if (db != NULL) {
        gv_db_free(db, pipe);
    } else {
        gv_free(pipe);
    }
}

int pipeline_add_phase(GV_Pipeline *pipe, const GV_PhaseConfig *config) {
    if (!pipe || !config) return -1;

    pthread_rwlock_wrlock(&pipe->phase_lock);

    if (pipe->phase_count >= GV_PIPELINE_MAX_PHASES ||
        (pipe->phase_count == 0 && config->type != GV_PHASE_ANN)) {
        pthread_rwlock_unlock(&pipe->phase_lock);
        return -1;
    }

    size_t phase_id = pipe->phase_count;
    GV_RankExpr *expr = NULL;
    GV_Filter *filter = NULL;
    if (config->type == GV_PHASE_RERANK_EXPR && config->params.expr.expression)
        expr = rank_expr_parse(config->params.expr.expression);
    if (config->type == GV_PHASE_FILTER && config->params.filter.filter_expr)
        filter = filter_parse(config->params.filter.filter_expr);
    if ((config->type == GV_PHASE_RERANK_EXPR &&
         (!expr || rank_expr_signals(expr, NULL, 0) > GV_PIPELINE_MAX_SIGNALS)) ||
        (config->type == GV_PHASE_FILTER && !filter)) {
        rank_expr_destroy(expr);
        filter_destroy(filter);
        pthread_rwlock_unlock(&pipe->phase_lock);
        return -1;
    }
    pipe->phases[phase_id] = *config;
    pipe->exprs[phase_id] = expr;
    pipe->filters[phase_id] = filter;
    pipe->phase_count++;

    pthread_rwlock_unlock(&pipe->phase_lock);
    return (int)phase_id;
}

void pipeline_clear_phases(GV_Pipeline *pipe) {
    if (!pipe) return;

    pthread_rwlock_wrlock(&pipe->phase_lock);
    free_compiled_phases(pipe);
    pipe->phase_count = 0;
    pthread_mutex_lock(&pipe->mutex);
    memset(pipe->stats, 0, sizeof(pipe->stats));
    pipe->total_latency_ms = 0.0;
    pthread_mutex_unlock(&pipe->mutex);
    pthread_rwlock_unlock(&pipe->phase_lock);
}

size_t pipeline_phase_count(const GV_Pipeline *pipe) {
    if (!pipe) return 0;
    return pipe->phase_count;
}

/**
 * @brief Execute the ANN phase: retrieve candidates from the database.
 *
 * @return Number of candidates produced, or -1 on error.
 */
static int execute_ann_phase(const GV_Database *db,
                             const GV_PhaseConfig *config,
                             const float *query, size_t dimension,
                             Candidate **out_candidates) {
    (void)dimension;
    size_t fetch_k = config->output_k;
    if (fetch_k == 0) fetch_k = 100;

    GV_SearchResult *search_res =
        (GV_SearchResult *)gv_calloc(fetch_k, sizeof(GV_SearchResult));
    if (!search_res) return -1;

    GV_DistanceType dist = (GV_DistanceType)config->params.ann.distance_type;
    int found = db_search_ids(db, query, fetch_k, search_res, dist);
    if (found <= 0) {
        gv_free(search_res);
        return (found == 0) ? 0 : -1;
    }

    Candidate *candidates = (Candidate *)gv_alloc((size_t)found * sizeof(Candidate));
    if (!candidates) {
        gv_free(search_res);
        return -1;
    }
    for (int i = 0; i < found; i++) {
        candidates[i].index    = search_res[i].id;
        candidates[i].score    = search_res[i].distance;
        candidates[i].phase_id = 0;
    }
    gv_free(search_res);

    *out_candidates = candidates;
    return found;
}

/** @brief Read metadata field @p key of every candidate as a number into every @p stride-th signal; missing is 0. */
static int load_signal(const GV_Database *db, const char *key, const size_t *ids, size_t count,
                       GV_RankSignal *signals, size_t stride) {
    char **text = (char **)gv_calloc(count, sizeof(char *));
    if (!text) return -1;
    int rc = db_metadata_values_copy(db, ids, count, key, text);
    for (size_t i = 0; i < count; i++) {
        char *end = text[i];
        double value = text[i] ? gv_strtod_c(text[i], &end) : 0.0;
        signals[i * stride].name = key;
        signals[i * stride].value = end != text[i] && *end == '\0' ? value : 0.0;
        gv_free(text[i]);
    }
    gv_free(text);
    return rc;
}

/** Rescore candidates with the phase's compiled expression and keep the top output_k. */
static int execute_rerank_expr_phase(const GV_Database *db, const GV_PhaseConfig *config,
                                     const GV_RankExpr *expr,
                                     int phase_id,
                                     Candidate *candidates, size_t count,
                                     size_t *out_count) {
    if (!expr) return -1;

    const char *names[GV_PIPELINE_MAX_SIGNALS];
    size_t width = rank_expr_signals(expr, names, GV_PIPELINE_MAX_SIGNALS);
    size_t *ids = NULL;
    GV_RankSignal *signals = NULL;
    int rc = 0;
    if (width > 0) {
        ids = (size_t *)gv_alloc(count * sizeof(size_t));
        signals = (GV_RankSignal *)gv_calloc(count, width * sizeof(GV_RankSignal));
        if (!ids || !signals) rc = -1;
        for (size_t i = 0; rc == 0 && i < count; i++) ids[i] = candidates[i].index;
        for (size_t s = 0; rc == 0 && s < width; s++)
            rc = load_signal(db, names[s], ids, count, signals + s, width);
    }
    for (size_t i = 0; rc == 0 && i < count; i++) {
        candidates[i].score = (float)rank_expr_eval(expr, candidates[i].score,
                                                    width ? signals + i * width : NULL, width);
        candidates[i].phase_id = phase_id;
    }
    gv_free(ids);
    gv_free(signals);
    if (rc != 0) return -1;
    keep_top(config, candidates, count, compare_candidates_desc, out_count);
    return 0;
}

static int mmr_phase_run(const GV_Database *db, const GV_PhaseConfig *config,
                         const float *query, size_t dimension, GV_DistanceType metric, int phase_id,
                         const Candidate *candidates, size_t count, size_t keep,
                         Candidate **out_candidates, size_t *out_count);

/** @brief Replace similarities by distances that gv_distance_to_similarity() maps back linearly. */
static void candidates_to_distance(Candidate *c, size_t n, GV_DistanceType metric) {
    float lo = c[0].score, hi = c[0].score;
    for (size_t i = 1; i < n; i++) {
        if (c[i].score < lo) lo = c[i].score;
        if (c[i].score > hi) hi = c[i].score;
    }
    for (size_t i = 0; i < n; i++) {
        float s = hi > lo ? 0.25f + 0.5f * (c[i].score - lo) / (hi - lo) : 0.5f;
        if (metric == GV_DISTANCE_COSINE) c[i].score = 2.0f * (1.0f - s);
        else if (metric == GV_DISTANCE_DOT_PRODUCT) c[i].score = logf(1.0f / s - 1.0f);
        else c[i].score = 1.0f / s - 1.0f;
    }
}

/**
 * @brief Execute MMR diversity reranking phase.
 *
 * Uses mmr_rerank() to select diverse candidates from the current set.
 */
static int execute_rerank_mmr_phase(const GV_Database *db,
                                    const GV_PhaseConfig *config,
                                    const float *query, size_t dimension,
                                    GV_DistanceType metric, int phase_id,
                                    Candidate *candidates, size_t count,
                                    Candidate **out_candidates,
                                    size_t *out_count) {
    size_t keep = config->output_k;
    if (keep == 0 || keep > count) keep = count;
    size_t arena_mark = gv_tls_arena_mark();
    int rc = mmr_phase_run(db, config, query, dimension, metric, phase_id, candidates, count, keep,
                           out_candidates, out_count);
    gv_tls_arena_rewind(arena_mark);
    return rc;
}

/** @brief Body of execute_rerank_mmr_phase; its TLS scratch is released by the caller's rewind. */
static int mmr_phase_run(const GV_Database *db, const GV_PhaseConfig *config,
                         const float *query, size_t dimension, GV_DistanceType metric, int phase_id,
                         const Candidate *candidates, size_t count, size_t keep,
                         Candidate **out_candidates, size_t *out_count) {

    int cand_on_heap = 0;
    float  *cand_vectors = (float *)gv_tls_alloc_or_heap(
        count * dimension * sizeof(float), sizeof(float), &cand_on_heap);
    int idx_on_heap = 0;
    size_t *cand_indices = (size_t *)gv_tls_alloc_or_heap(
        count * sizeof(size_t), sizeof(size_t), &idx_on_heap);
    int dist_on_heap = 0;
    float  *cand_distances = (float *)gv_tls_alloc_or_heap(
        count * sizeof(float), sizeof(float), &dist_on_heap);

    if (!cand_vectors || !cand_indices || !cand_distances) {
        gv_tls_free_or_heap(cand_vectors, cand_on_heap);
        gv_tls_free_or_heap(cand_indices, idx_on_heap);
        gv_tls_free_or_heap(cand_distances, dist_on_heap);
        return -1;
    }

    unsigned char *ok = (unsigned char *)gv_alloc(count ? count : 1);
    if (!ok) {
        gv_tls_free_or_heap(cand_vectors, cand_on_heap);
        gv_tls_free_or_heap(cand_indices, idx_on_heap);
        gv_tls_free_or_heap(cand_distances, dist_on_heap);
        return -1;
    }
    for (size_t i = 0; i < count; i++) cand_indices[i] = candidates[i].index;
    if (db_copy_vectors(db, cand_indices, count, cand_vectors, ok) != 0) memset(ok, 0, count);
    size_t valid = 0;
    for (size_t i = 0; i < count; i++) {
        if (!ok[i]) continue;
        if (valid != i) {
            memmove(cand_vectors + valid * dimension, cand_vectors + i * dimension,
                    dimension * sizeof(float));
        }
        cand_indices[valid]   = candidates[i].index;
        cand_distances[valid] = candidates[i].score;
        valid++;
    }
    gv_free(ok);

    if (valid == 0) {
        gv_tls_free_or_heap(cand_vectors, cand_on_heap);
        gv_tls_free_or_heap(cand_indices, idx_on_heap);
        gv_tls_free_or_heap(cand_distances, dist_on_heap);
        *out_count = 0;
        return 0;
    }

    if (keep > valid) keep = valid;

    GV_MMRConfig mmr_cfg;
    mmr_config_init(&mmr_cfg);
    mmr_cfg.lambda = config->params.mmr.lambda;
    mmr_cfg.distance_type = (int)metric;

    int mmr_on_heap = 0;
    GV_MMRResult *mmr_results = (GV_MMRResult *)gv_tls_alloc_or_heap(
        keep * sizeof(GV_MMRResult), sizeof(GV_MMRResult), &mmr_on_heap);
    if (!mmr_results) {
        gv_tls_free_or_heap(cand_vectors, cand_on_heap);
        gv_tls_free_or_heap(cand_indices, idx_on_heap);
        gv_tls_free_or_heap(cand_distances, dist_on_heap);
        return -1;
    }

    int mmr_count = mmr_rerank(query, dimension,
                                   cand_vectors, cand_indices,
                                   cand_distances, valid,
                                   keep, &mmr_cfg, mmr_results);

    gv_tls_free_or_heap(cand_vectors, cand_on_heap);
    gv_tls_free_or_heap(cand_indices, idx_on_heap);
    gv_tls_free_or_heap(cand_distances, dist_on_heap);

    if (mmr_count < 0) {
        gv_tls_free_or_heap(mmr_results, mmr_on_heap);
        return -1;
    }

    Candidate *new_candidates = (Candidate *)gv_alloc((size_t)(mmr_count > 0 ? mmr_count : 1) * sizeof(Candidate));
    if (!new_candidates) {
        gv_tls_free_or_heap(mmr_results, mmr_on_heap);
        return -1;
    }

    for (int i = 0; i < mmr_count; i++) {
        new_candidates[i].index    = mmr_results[i].index;
        new_candidates[i].score    = mmr_results[i].score;
        new_candidates[i].phase_id = phase_id;
    }

    gv_tls_free_or_heap(mmr_results, mmr_on_heap);

    *out_candidates = new_candidates;
    *out_count = (size_t)mmr_count;
    return 0;
}

/**
 * @brief Execute user-callback reranking phase.
 *
 * Calls the user function on each candidate to produce a new score, then
 * sorts descending and keeps top output_k.
 */
static int execute_rerank_callback_phase(const GV_PhaseConfig *config,
                                         int phase_id,
                                         Candidate *candidates, size_t count,
                                         size_t *out_count) {
    if (!config->params.callback.fn) return -1;

    GV_RerankCallback fn = config->params.callback.fn;
    const void *user_data = config->params.callback.data;

    for (size_t i = 0; i < count; i++) {
        candidates[i].score = fn(candidates[i].index,
                                 candidates[i].score,
                                 user_data);
        candidates[i].phase_id = phase_id;
    }

    keep_top(config, candidates, count, compare_candidates_desc, out_count);
    return 0;
}

/**
 * @brief Execute metadata filter phase.
 *
 * Evaluates a filter expression against each candidate's metadata and
 * removes non-matching candidates.
 */
static int execute_filter_phase(const GV_Database *db,
                                const GV_Filter *filter,
                                int phase_id,
                                Candidate *candidates, size_t count,
                                size_t *out_count) {
    if (!filter) return -1;

    size_t *ids = (size_t *)gv_alloc((count ? count : 1) * sizeof(size_t));
    int *match = (int *)gv_alloc((count ? count : 1) * sizeof(int));
    if (!ids || !match) {
        gv_free(ids);
        gv_free(match);
        return -1;
    }
    for (size_t i = 0; i < count; i++) ids[i] = candidates[i].index;
    if (db_filter_match_ids(db, filter, ids, count, match) != 0) {
        for (size_t i = 0; i < count; i++) match[i] = 0;
    }

    size_t write_idx = 0;
    for (size_t i = 0; i < count; i++) {
        if (match[i] == 1) {
            candidates[write_idx] = candidates[i];
            candidates[write_idx].phase_id = phase_id;
            write_idx++;
        }
    }
    gv_free(ids);
    gv_free(match);
    *out_count = write_idx;
    return 0;
}

/**
 * @brief Execute quantization-aware reranking phase.
 *
 * For each surviving candidate, computes an asymmetric quantized distance
 * (raw float query vs stored code) via quant_distance(), then sorts
 * ascending by the refined score and keeps top output_k.
 *
 * The candidates array is updated in-place: score is replaced with the
 * refined rerank_score.
 */
static int execute_rerank_quant_phase(const GV_Database *db,
                                      const GV_PhaseConfig *config,
                                      const float *query,
                                      GV_DistanceType metric,
                                      int phase_id,
                                      Candidate *candidates, size_t count,
                                      size_t *out_count) {
    if (!config->params.quant.codebook || !config->params.quant.codes ||
        config->params.quant.code_stride == 0) {
        return -1;
    }

    size_t dim = database_dimension(db);
    if (dim == 0) return -1;

    const GV_QuantCodebook *cb    = config->params.quant.codebook;
    const uint8_t          *codes = config->params.quant.codes;
    size_t                  stride = config->params.quant.code_stride;
    size_t                  codes_count = config->params.quant.codes_count;

    GV_QuantQuery prepared;
    if (quant_prepare_query_metric(cb, query, dim, metric, &prepared) != 0) return -1;

    size_t valid = 0;
    for (size_t i = 0; i < count; i++) {
        if (candidates[i].index >= codes_count) continue;
        float refined = quant_distance_prepared(&prepared, codes + candidates[i].index * stride);
        if (isnan(refined)) refined = candidates[i].score;
        candidates[valid].index    = candidates[i].index;
        candidates[valid].score    = refined;
        candidates[valid].phase_id = phase_id;
        valid++;
    }
    quant_query_destroy(&prepared);

    if (valid == 0) {
        *out_count = 0;
        return 0;
    }

    keep_top(config, candidates, valid, compare_candidates_asc, out_count);
    return 0;
}

int pipeline_execute(GV_Pipeline *pipe, const float *query,
                        size_t dimension, size_t final_k,
                        GV_PhasedResult *results) {
    if (!pipe || !query || !results || final_k == 0) return -1;

    pthread_rwlock_rdlock(&pipe->phase_lock);

    if (pipe->phase_count == 0 || pipe->phases[0].type != GV_PHASE_ANN ||
        dimension != database_dimension(pipe->db)) {
        pthread_rwlock_unlock(&pipe->phase_lock);
        return -1;
    }

    PhaseStats stats[GV_PIPELINE_MAX_PHASES];
    double total_latency_ms = 0.0;
    memset(stats, 0, sizeof(stats));

    Candidate *candidates = NULL;
    size_t     cand_count = 0;
    int        rc = 0;
    int        score_is_distance = 0;
    GV_DistanceType score_metric = GV_DISTANCE_EUCLIDEAN;

    for (size_t p = 0; p < pipe->phase_count; p++) {
        const GV_PhaseConfig *cfg = &pipe->phases[p];
        struct timespec t_start, t_end;

        clock_gettime(CLOCK_MONOTONIC, &t_start);

        stats[p].input_count = cand_count;

        switch (cfg->type) {
        case GV_PHASE_ANN: {
            Candidate *ann_cands = NULL;
            int ann_count = execute_ann_phase(pipe->db, cfg, query, dimension, &ann_cands);
            if (ann_count < 0) {
                rc = -1;
            } else {
                gv_free(candidates);
                candidates = ann_cands;
                cand_count = (size_t)ann_count;
                stats[p].input_count = 0;
                score_is_distance = 1;
                score_metric = (GV_DistanceType)cfg->params.ann.distance_type;
            }
            break;
        }

        case GV_PHASE_RERANK_EXPR: {
            if (!candidates || cand_count == 0) break;
            if (score_is_distance) {
                candidates_to_similarity(candidates, cand_count, score_metric);
                score_is_distance = 0;
            }
            size_t new_count = cand_count;
            if (execute_rerank_expr_phase(pipe->db, cfg, pipe->exprs[p], (int)p, candidates,
                                          cand_count, &new_count) < 0) {
                rc = -1;
            } else {
                cand_count = new_count;
            }
            break;
        }

        case GV_PHASE_RERANK_MMR: {
            if (!candidates || cand_count == 0) break;
            if (!score_is_distance) candidates_to_distance(candidates, cand_count, score_metric);
            Candidate *new_cands = NULL;
            size_t new_count = 0;
            if (execute_rerank_mmr_phase(pipe->db, cfg, query, dimension,
                                         score_metric, (int)p, candidates, cand_count,
                                         &new_cands, &new_count) < 0) {
                rc = -1;
            } else {
                gv_free(candidates);
                candidates = new_cands;
                cand_count = new_count;
                score_is_distance = 0;
            }
            break;
        }

        case GV_PHASE_RERANK_CALLBACK: {
            if (!candidates || cand_count == 0) break;
            if (score_is_distance) {
                candidates_to_similarity(candidates, cand_count, score_metric);
                score_is_distance = 0;
            }
            size_t new_count = cand_count;
            if (execute_rerank_callback_phase(cfg, (int)p, candidates,
                                              cand_count, &new_count) < 0) {
                rc = -1;
            } else {
                cand_count = new_count;
            }
            break;
        }

        case GV_PHASE_FILTER: {
            if (!candidates || cand_count == 0) break;
            size_t new_count = cand_count;
            if (execute_filter_phase(pipe->db, pipe->filters[p], (int)p, candidates,
                                     cand_count, &new_count) < 0) {
                rc = -1;
            } else {
                cand_count = new_count;
            }
            break;
        }

        case GV_PHASE_RERANK_QUANT: {
            if (!candidates || cand_count == 0) break;
            size_t new_count = cand_count;
            if (execute_rerank_quant_phase(pipe->db, cfg, query, score_metric, (int)p,
                                           candidates, cand_count,
                                           &new_count) < 0) {
                rc = -1;
            } else {
                cand_count = new_count;
                score_is_distance = 1;
            }
            break;
        }

        default:
            rc = -1;
            break;
        }

        clock_gettime(CLOCK_MONOTONIC, &t_end);

        double phase_ms = elapsed_ms(&t_start, &t_end);
        stats[p].output_count = cand_count;
        stats[p].latency_ms   = phase_ms;
        total_latency_ms     += phase_ms;

        if (rc < 0) break;
    }

    int result_count = 0;
    if (rc == 0 && candidates && cand_count > 0) {
        size_t copy_count = cand_count < final_k ? cand_count : final_k;
        for (size_t i = 0; i < copy_count; i++) {
            results[i].index         = candidates[i].index;
            results[i].score         = candidates[i].score;
            results[i].phase_reached = candidates[i].phase_id;
        }
        result_count = (int)copy_count;
    }

    gv_free(candidates);

    pthread_mutex_lock(&pipe->mutex);
    memcpy(pipe->stats, stats, sizeof(stats));
    pipe->total_latency_ms = total_latency_ms;
    pthread_mutex_unlock(&pipe->mutex);
    pthread_rwlock_unlock(&pipe->phase_lock);

    return (rc < 0) ? -1 : result_count;
}

int pipeline_get_stats(const GV_Pipeline *pipe, GV_PipelineStats *stats) {
    if (!pipe || !stats) return -1;

    memset(stats, 0, sizeof(*stats));

    GV_Pipeline *mut = (GV_Pipeline *)pipe;
    pthread_rwlock_rdlock(&mut->phase_lock);
    size_t n = pipe->phase_count;
    if (n == 0) {
        pthread_rwlock_unlock(&mut->phase_lock);
        return 0;
    }

    stats->phase_input_counts  = gv_calloc(n, sizeof(size_t));
    stats->phase_output_counts = gv_calloc(n, sizeof(size_t));
    stats->phase_latencies_ms  = gv_calloc(n, sizeof(double));

    if (!stats->phase_input_counts || !stats->phase_output_counts ||
        !stats->phase_latencies_ms) {
        pthread_rwlock_unlock(&mut->phase_lock);
        gv_free(stats->phase_input_counts);
        gv_free(stats->phase_output_counts);
        gv_free(stats->phase_latencies_ms);
        memset(stats, 0, sizeof(*stats));
        return -1;
    }

    pthread_mutex_lock(&mut->mutex);
    for (size_t i = 0; i < n; i++) {
        stats->phase_input_counts[i]  = pipe->stats[i].input_count;
        stats->phase_output_counts[i] = pipe->stats[i].output_count;
        stats->phase_latencies_ms[i]  = pipe->stats[i].latency_ms;
    }
    stats->total_latency_ms = pipe->total_latency_ms;
    pthread_mutex_unlock(&mut->mutex);
    pthread_rwlock_unlock(&mut->phase_lock);

    stats->phase_count = n;
    return 0;
}

void pipeline_free_stats(GV_PipelineStats *stats) {
    if (!stats) return;

    gv_free(stats->phase_input_counts);
    gv_free(stats->phase_output_counts);
    gv_free(stats->phase_latencies_ms);

    stats->phase_input_counts  = NULL;
    stats->phase_output_counts = NULL;
    stats->phase_latencies_ms  = NULL;
    stats->phase_count         = 0;
    stats->total_latency_ms    = 0.0;
}
