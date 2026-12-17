/**
 * @file importance.c
 * @brief State-of-the-art importance scoring implementation.
 *
 * Implements a multi-factor importance scoring algorithm based on research from:
 * - BM25 (Okapi) ranking algorithm for statistical term importance
 * - Ebbinghaus forgetting curve for temporal decay
 * - Exponential recency decay for temporal weighting
 * - Spaced repetition (SM-2) for access patterns
 *
 * Key design principle: NO hardcoded keyword lists.
 * All scoring is based on statistical/structural features that are language-agnostic.
 *
 * References:
 * - Robertson & Zaragoza (2009) "The Probabilistic Relevance Framework: BM25 and Beyond"
 * - Ebbinghaus (1885) "Memory: A Contribution to Experimental Psychology"
 * - MemoryBank (Zhong et al., 2024) "Enhancing LLMs with Long-Term Memory"
 */

#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include "core/memory.h"
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <stdio.h>
#include "core/compat.h"
#include "core/utils.h"
#include "core/scope.h"
#include "core/numfmt.h"

#include "search/importance.h"

#define BM25_K1 1.5    /* Term frequency saturation parameter */
#define BM25_B  0.75   /* Length normalization parameter */

typedef struct {
    uint32_t h;
    uint32_t len;
    const char *p;
} WordSlot;

typedef struct {
    WordSlot stack[256];
    WordSlot *slots;
    size_t cap;
    size_t count;
    int frozen;
} WordSet;

typedef struct {
    size_t words;
    size_t unique_words;
    size_t letters;
    size_t sentence_ends;
    int numbers;
    int capitalized;
    double alpha_len_sum;
    double alpha_len_sq;
    int alpha_words;
    int short_words;
    int caps_words;
    int exclamations;
    int questions;
    int quotes;
    int parens;
    int colons;
    int possessives;
    int has_date;
    int sentence_count;
    double sent_len_sum;
    double sent_len_sq;
} TextStats;

/** Case-insensitive compare of two words of equal length. */
static int word_ci_eq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
    return 1;
}

/** Start an empty word set backed by its inline stack slots. */
static void word_set_init(WordSet *s) {
    memset(s->stack, 0, sizeof(s->stack));
    s->slots = s->stack;
    s->cap = sizeof(s->stack) / sizeof(s->stack[0]);
    s->count = 0;
    s->frozen = 0;
}

/** Release any heap slots the word set spilled into. */
static void word_set_fini(WordSet *s) {
    if (s->slots != s->stack) gv_free(s->slots);
}

/** Add a word case-insensitively; words over 63 bytes are ignored and growth stops on OOM. */
static void word_set_add(WordSet *s, const char *w, size_t n) {
    if (s->frozen || n == 0 || n > 63) return;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)tolower((unsigned char)w[i]);
        h *= 16777619u;
    }
    if ((s->count + 1) * 10 >= s->cap * 7) {
        size_t ncap = s->cap * 2;
        WordSlot *ns = (WordSlot *)gv_calloc(ncap, sizeof(WordSlot));
        if (!ns) {
            s->frozen = 1;
            return;
        }
        for (size_t i = 0; i < s->cap; i++) {
            if (!s->slots[i].p) continue;
            size_t j = s->slots[i].h & (ncap - 1);
            while (ns[j].p) j = (j + 1) & (ncap - 1);
            ns[j] = s->slots[i];
        }
        word_set_fini(s);
        s->slots = ns;
        s->cap = ncap;
    }
    size_t j = h & (s->cap - 1);
    while (s->slots[j].p && !(s->slots[j].h == h && s->slots[j].len == n &&
                              word_ci_eq(s->slots[j].p, w, n)))
        j = (j + 1) & (s->cap - 1);
    if (!s->slots[j].p) {
        s->slots[j].h = h;
        s->slots[j].len = (uint32_t)n;
        s->slots[j].p = w;
        s->count++;
    }
}

/** Gather every structural text feature in one pass over @p t; unique words only when @p want_unique. */
static void text_stats(const char *t, size_t len, int want_unique, TextStats *st) {
    memset(st, 0, sizeof(*st));
    WordSet set;
    if (want_unique) word_set_init(&set);
    size_t alnum_start = 0, alpha_start = 0, digit_start = 0;
    int in_alnum = 0, in_alpha = 0, in_digit = 0, all_upper = 0;
    int cap_at_start = 1, cap_word = 0, cap_after_end = 1, sent_words = 0;

    for (size_t i = 0; i <= len; i++) {
        unsigned char c = i < len ? (unsigned char)t[i] : 0;
        int is_alnum = isalnum(c) != 0, is_alpha = isalpha(c) != 0, is_digit = isdigit(c) != 0;

        if (is_alnum && !in_alnum) {
            in_alnum = 1;
            alnum_start = i;
            st->words++;
            sent_words++;
        } else if (!is_alnum && in_alnum) {
            in_alnum = 0;
            if (want_unique) word_set_add(&set, t + alnum_start, i - alnum_start);
        }

        if (is_alpha) {
            st->letters++;
            if (!in_alpha) {
                in_alpha = 1;
                alpha_start = i;
                all_upper = 1;
            }
            if (!isupper(c)) all_upper = 0;
            if (cap_at_start) {
                cap_word = isupper(c) != 0;
                cap_at_start = 0;
            }
        } else if (in_alpha) {
            in_alpha = 0;
            size_t wl = i - alpha_start;
            st->alpha_len_sum += (double)wl;
            st->alpha_len_sq += (double)(wl * wl);
            st->alpha_words++;
            if (wl <= 3) st->short_words++;
            if (all_upper && wl >= 2) st->caps_words++;
        }

        if (is_digit && !in_digit) {
            in_digit = 1;
            digit_start = i;
            st->numbers++;
        } else if (!is_digit && in_digit) {
            in_digit = 0;
            if (digit_start + 4 < len && i + 1 < len && (c == '/' || c == '-') &&
                isdigit((unsigned char)t[i + 1]))
                st->has_date = 1;
        }

        if (is_alpha) continue;
        if (isspace(c)) {
            if (cap_word && !cap_after_end) st->capitalized++;
            cap_at_start = 1;
            cap_word = 0;
            cap_after_end = 0;
        } else if (c == '.' || c == '!' || c == '?') {
            if (cap_word && !cap_after_end) st->capitalized++;
            cap_at_start = 1;
            cap_word = 0;
            cap_after_end = 1;
            st->sentence_ends++;
            if (sent_words > 0) {
                st->sent_len_sum += sent_words;
                st->sent_len_sq += sent_words * sent_words;
                st->sentence_count++;
                sent_words = 0;
            }
            if (c == '!') st->exclamations++;
            if (c == '?') st->questions++;
        } else if (c == '"' || c == '\'') {
            st->quotes++;
            if (c == '\'' && i + 1 < len && (t[i + 1] == 's' || t[i + 1] == 'S')) st->possessives++;
        } else if (c == '(' || c == ')') {
            st->parens++;
        } else if (c == ':') {
            st->colons++;
        }
    }
    if (sent_words > 0) {
        st->sent_len_sum += sent_words;
        st->sent_len_sq += sent_words * sent_words;
        st->sentence_count++;
    }
    if (want_unique) {
        st->unique_words = set.count;
        word_set_fini(&set);
    }
}

static double sigmoid(double x, double midpoint, double steepness) {
    return 1.0 / (1.0 + exp(-steepness * (x - midpoint)));
}

static double clamp(double value, double min_val, double max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

GV_ImportanceConfig importance_config_default(void) {
    GV_ImportanceConfig config;

    /* Component weights (sum to 1.0) */
    config.weights.content_weight = 0.30;
    config.weights.temporal_weight = 0.25;
    config.weights.access_weight = 0.20;
    config.weights.salience_weight = 0.15;
    config.weights.structural_weight = 0.10;

    /* Temporal decay - based on Ebbinghaus curve research */
    config.temporal.half_life_hours = 168.0;        /* 1 week */
    config.temporal.min_decay_factor = 0.1;
    config.temporal.recency_boost_hours = 24.0;     /* 1 day */
    config.temporal.recency_boost_factor = 1.3;

    /* Access patterns - spaced repetition inspired */
    config.access.retrieval_boost_base = 0.05;
    config.access.retrieval_boost_decay = 0.95;
    config.access.optimal_interval_hours = 48.0;    /* 2 days */
    config.access.interval_tolerance = 0.5;
    config.access.max_tracked_accesses = 100;

    /* Content analysis */
    config.content.min_word_count = 5.0;
    config.content.optimal_word_count = 20.0;
    config.content.max_word_count = 100.0;
    config.content.enable_entity_detection = 1;
    config.content.enable_specificity_scoring = 1;

    /* General */
    config.enable_adaptive_weights = 0;
    config.base_score = 0.5;

    return config;
}

/** Type-token ratio, word length and sentence structure score from @p st. */
static double informativeness_from(const TextStats *st) {
    if (st->words == 0) return 0.0;
    double ttr = (double)st->unique_words / (double)st->words;
    double diversity_score = clamp((ttr - 0.2) / 0.6, 0.0, 1.0);
    double avg_word_len = (double)st->letters / (double)st->words;
    double length_score = clamp(1.0 - fabs(avg_word_len - 5.5) / 4.0, 0.0, 1.0);
    double words_per_sentence = (st->sentence_ends > 0) ?
        (double)st->words / (double)st->sentence_ends : (double)st->words;
    double structure_score = clamp(1.0 - fabs(words_per_sentence - 17.5) / 15.0, 0.0, 1.0);
    return 0.4 * diversity_score + 0.3 * length_score + 0.3 * structure_score;
}

/** Numbers, capitals, word-length variance and pattern score from @p st over @p content. */
static double specificity_from(const TextStats *st, const char *content) {
    if (st->words == 0) return 0.0;
    double score = 0.5;
    score += clamp((double)st->numbers / (double)st->words * 0.8, 0.0, 0.2);
    score += clamp((double)st->capitalized / (double)st->words * 0.5, 0.0, 0.2);
    if (st->alpha_words > 1) {
        double mean_len = st->alpha_len_sum / st->alpha_words;
        double variance = (st->alpha_len_sq / st->alpha_words) - (mean_len * mean_len);
        score += clamp((1.0 - exp(-variance / 10.0)) * 0.15, 0.0, 0.15);
    }
    const char *at_pos = strchr(content, '@');
    if (at_pos != NULL && strchr(at_pos, '.') != NULL) score += 0.1;
    if (strstr(content, "://") != NULL || strstr(content, "www.") != NULL) score += 0.1;
    if (st->has_date) score += 0.1;
    score -= clamp((double)st->short_words / (double)st->words * 0.2, 0.0, 0.1);
    return clamp(score, 0.0, 1.0);
}

/** Punctuation, emphasis and sentence-variance salience score from @p st. */
static double salience_from(const TextStats *st) {
    if (st->words == 0) return 0.0;
    double score = 0.0;
    score += clamp((double)st->exclamations * 0.12, 0.0, 0.2);
    score += clamp((double)st->questions * 0.1, 0.0, 0.15);
    score += clamp((double)st->quotes * 0.03, 0.0, 0.1);
    score += clamp((double)st->parens * 0.02, 0.0, 0.05);
    score += clamp((double)st->caps_words / (double)st->words * 1.5, 0.0, 0.2);
    score += clamp((double)st->possessives * 0.1, 0.0, 0.15);
    score += clamp((double)st->colons * 0.08, 0.0, 0.1);
    if (st->sentence_count > 1) {
        double mean_sent = st->sent_len_sum / st->sentence_count;
        double variance = (st->sent_len_sq / st->sentence_count) - (mean_sent * mean_sent);
        score += clamp((1.0 - exp(-variance / 50.0)) * 0.1, 0.0, 0.1);
    }
    return clamp(score, 0.0, 1.0);
}

/** Sigmoid of capitalized-word plus number-sequence density from @p st. */
static double entity_density_from(const TextStats *st) {
    if (st->words == 0) return 0.0;
    double density = (double)(st->capitalized + st->numbers) / (double)st->words;
    return sigmoid(density, 0.15, 15.0);
}

/** Informativeness of @p content via type-token ratio, word length and sentence structure. */
double importance_informativeness(const char *content, size_t len) {
    if (content == NULL || len == 0) return 0.0;
    TextStats st;
    text_stats(content, len, 1, &st);
    return informativeness_from(&st);
}

/** Specificity of @p content from structural features only. */
double importance_specificity(const char *content, size_t len) {
    if (content == NULL || len == 0) return 0.0;
    TextStats st;
    text_stats(content, len, 0, &st);
    return specificity_from(&st, content);
}

/** Salience of @p content from punctuation and emphasis markers. */
double importance_salience(const char *content, size_t len) {
    if (content == NULL || len == 0) return 0.0;
    TextStats st;
    text_stats(content, len, 0, &st);
    return salience_from(&st);
}

/** Entity density of @p content from capitalized words and number sequences. */
double importance_entity_density(const char *content, size_t len) {
    if (content == NULL || len == 0) return 0.0;
    TextStats st;
    text_stats(content, len, 0, &st);
    return entity_density_from(&st);
}

/** Combined content score with a word-count length factor. */
double importance_score_content(const char *content, size_t len) {
    if (content == NULL || len == 0) return 0.0;
    TextStats st;
    text_stats(content, len, 1, &st);
    size_t word_count = st.words;
    double length_factor;
    if (word_count < 5) {
        length_factor = (double)word_count / 5.0;
    } else if (word_count <= 100) {
        length_factor = 1.0;
    } else {
        length_factor = clamp(1.0 - (double)(word_count - 100) / 200.0, 0.5, 1.0);
    }
    double base_score = 0.30 * informativeness_from(&st) +
                        0.25 * specificity_from(&st, content) +
                        0.25 * salience_from(&st) +
                        0.20 * entity_density_from(&st);
    return clamp(base_score * length_factor, 0.0, 1.0);
}

/** Score a short LLM-extracted fact with a 0.4 floor and no length penalty. */
double importance_score_extracted(const char *content, size_t len) {
    if (content == NULL || len == 0) return 0.0;
    TextStats st;
    text_stats(content, len, 1, &st);
    double concrete_bonus = 0.0;
    if (st.words > 0) {
        double concrete_ratio = (double)(st.capitalized + st.numbers) / (double)st.words;
        concrete_bonus = clamp(concrete_ratio * 0.3, 0.0, 0.3);
    }
    double base_score = 0.35 * specificity_from(&st, content) +
                        0.30 * entity_density_from(&st) +
                        0.20 * informativeness_from(&st) +
                        0.15 * concrete_bonus;
    double floor = 0.4;
    return clamp(floor + (1.0 - floor) * base_score, floor, 1.0);
}

/**
 * @brief Calculate temporal decay using Ebbinghaus forgetting curve.
 *
 * Formula: R = e^(-t/S) where S = half_life / ln(2)
 *
 * Based on research from MemoryBank (Zhong et al., 2024).
 */
double importance_temporal_decay(const GV_TemporalDecayConfig *config,
                                     double age_seconds) {
    GV_TemporalDecayConfig default_config;
    if (config == NULL) {
        default_config = importance_config_default().temporal;
        config = &default_config;
    }

    if (age_seconds <= 0) {
        return 1.0;
    }

    double age_hours = age_seconds / 3600.0;

    /* Ebbinghaus forgetting curve: R = e^(-t/S) where S is stability */
    /* We use half-life to compute stability: S = half_life / ln(2) */
    double stability = config->half_life_hours / 0.693147;  /* ln(2) */
    double decay = exp(-age_hours / stability);

    /* Apply minimum decay floor */
    decay = fmax(decay, config->min_decay_factor);

    /* Apply recency boost for very recent memories */
    if (age_hours < config->recency_boost_hours) {
        double recency_factor = 1.0 - (age_hours / config->recency_boost_hours);
        double boost = 1.0 + (config->recency_boost_factor - 1.0) * recency_factor;
        decay = fmin(decay * boost, 1.0);
    }

    return decay;
}

/**
 * @brief Calculate access pattern score based on retrieval history.
 *
 * Inspired by spaced repetition (SM-2 algorithm):
 * - More accesses = more important
 * - Recent access = more important
 * - Optimal spacing = more important
 */
double importance_access_score(const GV_AccessPatternConfig *config,
                                   const GV_AccessHistory *history,
                                   time_t current_time) {
    GV_AccessPatternConfig default_config;
    if (config == NULL) {
        default_config = importance_config_default().access;
        config = &default_config;
    }

    if (history == NULL || history->total_accesses == 0) {
        return 0.0;
    }

    double score = 0.0;

    /* Factor 1: Total retrieval count (log scale for diminishing returns) */
    double retrieval_score = log(1.0 + history->total_accesses) / log(1.0 + 100.0);
    retrieval_score = clamp(retrieval_score, 0.0, 1.0);

    /* Factor 2: Recency of last access */
    double last_access_age = difftime(current_time, history->last_access);
    double recency_score = importance_temporal_decay(NULL, last_access_age);

    /* Factor 3: Average relevance when accessed */
    double relevance_score = history->avg_relevance;

    /* Factor 4: Access interval quality (spaced repetition inspired) */
    double interval_score = 0.5;
    if (history->event_count >= 2) {
        double total_interval = 0.0;
        size_t interval_count = 0;
        for (size_t i = 1; i < history->event_count; i++) {
            double interval = difftime(history->events[i].timestamp,
                                       history->events[i-1].timestamp) / 3600.0;
            total_interval += interval;
            interval_count++;
        }

        if (interval_count > 0) {
            double avg_interval = total_interval / interval_count;
            double interval_ratio = avg_interval / config->optimal_interval_hours;
            /* Best score when interval_ratio is around 1.0 */
            interval_score = exp(-pow(log(interval_ratio + 0.1), 2) / 2.0);
        }
    }

    /* Combine factors */
    score = 0.3 * retrieval_score +
            0.3 * recency_score +
            0.2 * relevance_score +
            0.2 * interval_score;

    return clamp(score, 0.0, 1.0);
}

int importance_record_access(GV_AccessHistory *history,
                                 time_t timestamp,
                                 double relevance,
                                 int access_type) {
    if (history == NULL || !isfinite(relevance)) {
        return -1;
    }
    relevance = clamp(relevance, 0.0, 1.0);

    /* Expand capacity if needed */
    if (history->event_count >= history->event_capacity) {
        size_t new_capacity = history->event_capacity == 0 ? 16 : history->event_capacity * 2;
        if (new_capacity > 100) new_capacity = 100;

        GV_AccessEvent *new_events = gv_realloc(history->events,
                                              new_capacity * sizeof(GV_AccessEvent));
        if (new_events == NULL) {
            return -1;
        }
        history->events = new_events;
        history->event_capacity = new_capacity;
    }

    /* If at capacity, remove oldest event */
    if (history->event_count >= 100) {
        memmove(history->events, history->events + 1,
                (history->event_count - 1) * sizeof(GV_AccessEvent));
        history->event_count--;
    }

    /* Add new event */
    GV_AccessEvent *event = &history->events[history->event_count++];
    event->timestamp = timestamp;
    event->relevance_at_access = relevance;
    event->access_type = access_type;

    /* Update summary stats */
    history->last_access = timestamp;
    history->total_accesses++;

    /* Update running average relevance */
    double n = (double)history->total_accesses;
    history->avg_relevance = ((n - 1) * history->avg_relevance + relevance) / n;

    return 0;
}

int access_history_init(GV_AccessHistory *history, size_t initial_capacity) {
    if (history == NULL) {
        return -1;
    }

    memset(history, 0, sizeof(GV_AccessHistory));

    if (initial_capacity > 0) {
        history->events = gv_calloc(initial_capacity, sizeof(GV_AccessEvent));
        if (history->events == NULL) {
            return -1;
        }
        history->event_capacity = initial_capacity;
    }

    return 0;
}

void access_history_free(GV_AccessHistory *history) {
    if (history == NULL) {
        return;
    }

    gv_free(history->events);
    memset(history, 0, sizeof(GV_AccessHistory));
}

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} AhText;

/** @brief Append printf-formatted text to @p t, growing it as needed; -1 on allocation or format failure. */
static int ah_appendf(AhText *t, const char *fmt, ...) {
    for (;;) {
        va_list ap;
        va_start(ap, fmt);
        int n = gv_vsnprintf_c(t->data + t->len, t->cap - t->len, fmt, ap);
        va_end(ap);
        if (n < 0) return -1;
        if ((size_t)n < t->cap - t->len) {
            t->len += (size_t)n;
            return 0;
        }
        size_t want = t->len + (size_t)n + 1;
        size_t ncap = t->cap * 2 > want ? t->cap * 2 : want;
        char *grown = (char *)gv_realloc(t->data, ncap);
        if (grown == NULL) return -1;
        t->data = grown;
        t->cap = ncap;
    }
}

/** @brief Clamp a relevance value into [0, 1], mapping non-finite input to 0. */
static double ah_sanitize_relevance(double r) {
    if (!isfinite(r)) return 0.0;
    return clamp(r, 0.0, 1.0);
}

char *access_history_serialize(const GV_AccessHistory *history) {
    if (history == NULL) {
        return gv_dup_cstr("{}");
    }

    AhText t = { NULL, 0, 256 + history->event_count * 64 };
    t.data = (char *)gv_alloc(t.cap);
    if (t.data == NULL) {
        return NULL;
    }

    int rc = ah_appendf(&t,
        "{\"total_accesses\":%u,"
        "\"last_access\":%lld,"
        "\"avg_relevance\":%.17g,"
        "\"events\":[",
        history->total_accesses,
        (long long)history->last_access,
        ah_sanitize_relevance(history->avg_relevance));

    for (size_t i = 0; i < history->event_count && rc == 0; i++) {
        rc = ah_appendf(&t, "%s{\"ts\":%lld,\"rel\":%.17g,\"type\":%d}",
                        i > 0 ? "," : "",
                        (long long)history->events[i].timestamp,
                        ah_sanitize_relevance(history->events[i].relevance_at_access),
                        history->events[i].access_type);
    }
    if (rc == 0) rc = ah_appendf(&t, "]}");
    if (rc != 0) {
        gv_free(t.data);
        return NULL;
    }
    return t.data;
}

int access_history_deserialize(const char *json, GV_AccessHistory *history) {
    if (json == NULL || history == NULL) {
        return -1;
    }

    access_history_init(history, 16);

    const char *p;

    p = strstr(json, "\"total_accesses\":");
    if (p) {
        history->total_accesses = (uint32_t)(int)strtol(p + 17, NULL, 10);
    }

    p = strstr(json, "\"last_access\":");
    if (p) {
        history->last_access = (time_t)strtoll(p + 14, NULL, 10);
    }

    p = strstr(json, "\"avg_relevance\":");
    if (p) {
        history->avg_relevance = ah_sanitize_relevance(gv_strtod_c(p + 16, NULL));
    }

    p = strstr(json, "\"events\":[");
    if (p) {
        p += 10;
        while (*p && *p != ']') {
            if (*p == '{') {
                GV_AccessEvent event = {0};
                const char *ts = strstr(p, "\"ts\":");
                const char *rel = strstr(p, "\"rel\":");
                const char *type = strstr(p, "\"type\":");

                if (ts) event.timestamp = (time_t)strtoll(ts + 5, NULL, 10);
                if (rel) event.relevance_at_access = ah_sanitize_relevance(gv_strtod_c(rel + 6, NULL));
                if (type) event.access_type = (int)strtol(type + 7, NULL, 10);

                if (history->event_count >= history->event_capacity) {
                    size_t new_cap = history->event_capacity * 2;
                    GV_AccessEvent *new_events = gv_realloc(history->events,
                                                          new_cap * sizeof(GV_AccessEvent));
                    if (new_events) {
                        history->events = new_events;
                        history->event_capacity = new_cap;
                    }
                }
                if (history->event_count < history->event_capacity) {
                    history->events[history->event_count++] = event;
                }

                p = strchr(p, '}');
                if (p) p++;
            } else {
                p++;
            }
        }
    }

    return 0;
}

int importance_calculate(const GV_ImportanceConfig *config,
                            const GV_ImportanceContext *context,
                            GV_ImportanceResult *result) {
    if (context == NULL || result == NULL) {
        return -1;
    }

    GV_ImportanceConfig default_config;
    if (config == NULL) {
        default_config = importance_config_default();
        config = &default_config;
    }

    memset(result, 0, sizeof(GV_ImportanceResult));

    /* Calculate content-based score */
    if (context->content != NULL && context->content_length > 0) {
        TextStats st;
        text_stats(context->content, context->content_length, 1, &st);
        result->informativeness = informativeness_from(&st);
        result->specificity = specificity_from(&st, context->content);
        result->salience_score = salience_from(&st);
        result->entity_density = entity_density_from(&st);

        result->content_score = 0.35 * result->informativeness +
                                0.25 * result->specificity +
                                0.25 * result->salience_score +
                                0.15 * result->entity_density;

        result->factors_used |= GV_FACTOR_CONTENT;
    } else {
        result->content_score = config->base_score;
    }

    /* Calculate temporal score */
    if (context->creation_time > 0 && context->current_time > 0) {
        double age_seconds = difftime(context->current_time, context->creation_time);
        result->decay_factor = importance_temporal_decay(&config->temporal, age_seconds);

        double age_hours = age_seconds / 3600.0;
        if (age_hours < config->temporal.recency_boost_hours) {
            result->recency_bonus = (1.0 - age_hours / config->temporal.recency_boost_hours) *
                                    (config->temporal.recency_boost_factor - 1.0);
        }

        result->temporal_score = result->decay_factor;
        result->factors_used |= GV_FACTOR_TEMPORAL;
    } else {
        result->temporal_score = 1.0;
        result->decay_factor = 1.0;
    }

    /* Calculate access pattern score */
    if (context->access_history != NULL && context->access_history->total_accesses > 0) {
        result->access_score = importance_access_score(&config->access,
                                                           context->access_history,
                                                           context->current_time);
        result->retrieval_boost = log(1.0 + context->access_history->total_accesses) * 0.1;
        result->factors_used |= GV_FACTOR_ACCESS;
    } else {
        result->access_score = 0.0;
    }

    /* Salience already computed in content analysis */
    result->factors_used |= GV_FACTOR_SALIENCE;

    /* Calculate structural score */
    if (context->relationship_count > 0 ||
        context->incoming_links > 0 ||
        context->outgoing_links > 0) {

        double total_links = (double)(context->incoming_links + context->outgoing_links);
        double link_score = 1.0 - exp(-0.3 * total_links);
        double rel_score = 1.0 - exp(-0.2 * context->relationship_count);

        result->structural_score = 0.6 * link_score + 0.4 * rel_score;
        result->factors_used |= GV_FACTOR_STRUCTURAL;
    } else {
        result->structural_score = 0.0;
    }

    /* Query context boost */
    double query_boost = 0.0;
    if (context->query_context != NULL && context->semantic_similarity > 0.0) {
        query_boost = context->semantic_similarity;
        result->factors_used |= GV_FACTOR_QUERY;
    }

    /* Combine all factors with weights */
    double weighted_sum = 0.0;
    double total_weight = 0.0;

    if (result->factors_used & GV_FACTOR_CONTENT) {
        weighted_sum += config->weights.content_weight * result->content_score;
        total_weight += config->weights.content_weight;
    }

    if (result->factors_used & GV_FACTOR_TEMPORAL) {
        weighted_sum += config->weights.temporal_weight * result->temporal_score;
        total_weight += config->weights.temporal_weight;
    }

    if (result->factors_used & GV_FACTOR_ACCESS) {
        weighted_sum += config->weights.access_weight * result->access_score;
        total_weight += config->weights.access_weight;
    }

    if (result->factors_used & GV_FACTOR_SALIENCE) {
        weighted_sum += config->weights.salience_weight * result->salience_score;
        total_weight += config->weights.salience_weight;
    }

    if (result->factors_used & GV_FACTOR_STRUCTURAL) {
        weighted_sum += config->weights.structural_weight * result->structural_score;
        total_weight += config->weights.structural_weight;
    }

    /* Normalize if not all factors present */
    if (total_weight > 0) {
        result->final_score = weighted_sum / total_weight;
    } else {
        result->final_score = config->base_score;
    }

    /* Apply query context boost if present */
    if (query_boost > 0.0) {
        result->final_score = 0.5 * result->final_score + 0.5 * query_boost;
    }

    /* Confidence based on how many factors were available */
    int factor_count = __builtin_popcount(result->factors_used);
    result->confidence = (double)factor_count / 6.0;

    result->final_score = clamp(result->final_score, 0.0, 1.0);

    return 0;
}

int importance_calculate_batch(const GV_ImportanceConfig *config,
                                   const GV_ImportanceContext *contexts,
                                   GV_ImportanceResult *results,
                                   size_t count) {
    if (contexts == NULL || results == NULL || count == 0) {
        return 0;
    }

    int success_count = 0;
    for (size_t i = 0; i < count; i++) {
        if (importance_calculate(config, &contexts[i], &results[i]) == 0) {
            success_count++;
        }
    }

    return success_count;
}

typedef struct {
    double score;
    size_t idx;
} RerankEntry;

/** Order rerank entries by descending score, then ascending original index. */
static int compare_rerank_desc(const void *a, const void *b) {
    const RerankEntry *x = (const RerankEntry *)a, *y = (const RerankEntry *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

static int importance_rerank_impl(const GV_ImportanceConfig *config,
                                  const GV_ImportanceContext *contexts,
                                  GV_ImportanceResult *results,
                                  size_t *indices,
                                  size_t count,
                                  double similarity_weight) {
    if (contexts == NULL || results == NULL || indices == NULL || count == 0) {
        return -1;
    }

    /* Calculate importance for all */
    importance_calculate_batch(config, contexts, results, count);

    double importance_weight = 1.0 - similarity_weight;
    int scores_on_heap = 0;
    RerankEntry *entries = (RerankEntry *)gv_tls_alloc_or_heap(
        count * sizeof(RerankEntry), sizeof(double), &scores_on_heap);
    if (entries == NULL) {
        return -1;
    }

    for (size_t i = 0; i < count; i++) {
        entries[i].score = importance_weight * results[i].final_score +
                           similarity_weight * contexts[i].semantic_similarity;
        entries[i].idx = i;
    }
    qsort(entries, count, sizeof(RerankEntry), compare_rerank_desc);
    for (size_t i = 0; i < count; i++) indices[i] = entries[i].idx;

    gv_tls_free_or_heap(entries, scores_on_heap);
    return 0;
}

int importance_rerank(const GV_ImportanceConfig *config,
                          const GV_ImportanceContext *contexts,
                          GV_ImportanceResult *results,
                          size_t *indices,
                          size_t count,
                          double similarity_weight) {
    size_t mark = gv_tls_arena_mark();
    int rc = importance_rerank_impl(config, contexts, results, indices, count, similarity_weight);
    gv_tls_arena_rewind(mark);
    return rc;
}
