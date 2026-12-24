/**
 * @file fulltext.c
 * @brief Full-text search implementation with Porter stemming, phrase matching,
 *        multilingual tokenization, and windowed top-k evaluation.
 */

#include "multimodal/fulltext.h"
#include "core/atomic_file.h"
#include "core/bufread.h"
#include "core/memory.h"
#include "core/utils.h"
#include "multimodal/text_index.h"
#include "multimodal/tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FT_MAX_WORD_LEN 256
#define FT_BM25_K1      1.2f
#define FT_BM25_B       0.75f

struct GV_FTIndex {
    GV_FTConfig config;
    GV_BM25Index *ix;
};
static const char *const STOPWORDS_EN[] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "if", "in",
    "into", "is", "it", "its", "no", "not", "of", "on", "or", "our",
    "own", "she", "so", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "up", "us", "was", "we",
    "were", "what", "when", "which", "who", "will", "with", "would",
    "you", "your"
};

static const char *const STOPWORDS_DE[] = {
    "aber", "als", "am", "an", "auch", "auf", "aus", "bei", "bin",
    "bis", "bist", "da", "damit", "dann", "das", "dass", "dein",
    "dem", "den", "der", "des", "die", "dies", "doch", "du", "durch",
    "ein", "eine", "einem", "einen", "einer", "er", "es", "etwas",
    "fur", "hat", "ich", "ihm", "ihn", "ihr", "im", "in", "ist",
    "ja", "kann", "kein", "mein", "mit", "nach", "nicht", "noch",
    "nun", "nur", "ob", "oder", "ohne", "sein", "sich", "sie", "sind",
    "so", "und", "uns", "von", "was", "wer", "wie", "wir", "zu",
    "zum", "zur"
};

static const char *const STOPWORDS_FR[] = {
    "a", "au", "aux", "avec", "c", "ce", "ces", "dans", "de", "des",
    "du", "elle", "en", "est", "et", "eu", "il", "je", "la", "le",
    "les", "leur", "lui", "ma", "mais", "me", "mon", "ne", "ni",
    "nos", "notre", "nous", "on", "ou", "par", "pas", "pour", "qu",
    "que", "qui", "sa", "se", "ses", "si", "son", "sur", "ta", "te",
    "tes", "ton", "tu", "un", "une", "vos", "votre", "vous", "y"
};

static const char *const STOPWORDS_ES[] = {
    "a", "al", "algo", "con", "de", "del", "el", "ella", "en", "es",
    "esa", "ese", "esta", "este", "hay", "la", "las", "lo", "los",
    "me", "mi", "muy", "no", "nos", "o", "para", "pero", "por", "que",
    "se", "si", "sin", "su", "sus", "te", "tu", "tus", "un", "una",
    "usted", "y", "yo"
};

static const char *const STOPWORDS_IT[] = {
    "a", "ai", "al", "alle", "allo", "anche", "che", "chi", "ci",
    "con", "cui", "da", "dal", "dei", "del", "della", "delle", "di",
    "e", "gli", "ha", "ho", "i", "il", "in", "io", "la", "le", "lei",
    "li", "lo", "lui", "ma", "me", "mi", "mia", "mio", "ne", "no",
    "noi", "non", "o", "per", "poi", "se", "si", "su", "suo", "tra",
    "tu", "tuo", "un", "una", "uno", "vi", "voi"
};

static const char *const STOPWORDS_PT[] = {
    "a", "ao", "aos", "as", "com", "da", "das", "de", "do", "dos",
    "e", "ela", "ele", "em", "era", "essa", "esse", "esta", "este",
    "eu", "foi", "ja", "lhe", "me", "meu", "na", "nao", "nas", "no",
    "nos", "o", "os", "ou", "para", "pela", "pelo", "por", "que", "se",
    "sem", "ser", "seu", "sua", "te", "teu", "tu", "um", "uma", "vai",
    "vou"
};

typedef struct {
    const char *const *words;
    size_t count;
} FT_StopList;

#define FT_STOPLIST(list) ((FT_StopList){ list, sizeof(list) / sizeof(list[0]) })

/** @brief Sorted stopword table for @p lang (English for AUTO and unknown languages). */
static FT_StopList ft_stopwords_for_lang(GV_FTLanguage lang) {
    switch (lang) {
        case GV_LANG_GERMAN:     return FT_STOPLIST(STOPWORDS_DE);
        case GV_LANG_FRENCH:     return FT_STOPLIST(STOPWORDS_FR);
        case GV_LANG_SPANISH:    return FT_STOPLIST(STOPWORDS_ES);
        case GV_LANG_ITALIAN:    return FT_STOPLIST(STOPWORDS_IT);
        case GV_LANG_PORTUGUESE: return FT_STOPLIST(STOPWORDS_PT);
        default:                 return FT_STOPLIST(STOPWORDS_EN);
    }
}

/** @brief bsearch comparator matching a word against a stopword entry. */
static int ft_stopword_cmp(const void *key, const void *entry) {
    return strcmp((const char *)key, *(const char *const *)entry);
}

/** @brief Whether lowercase @p word is a stopword of @p lang. */
static int ft_is_stopword(const char *word, GV_FTLanguage lang) {
    FT_StopList list = ft_stopwords_for_lang(lang);
    return bsearch(word, list.words, list.count, sizeof(list.words[0]), ft_stopword_cmp) != NULL;
}

static int porter_is_vowel(char c) {
    c = (char)tolower((unsigned char)c);
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
}

/** @brief Number of vowel-consonant sequences in @p w[0..k]. */
static int porter_measure(const char *w, int k) {
    int n = 0, i = 0;
    while (i <= k && !porter_is_vowel(w[i])) i++;
    for (;; n++) {
        while (i <= k && porter_is_vowel(w[i])) i++;
        if (i > k) return n;
        while (i <= k && !porter_is_vowel(w[i])) i++;
    }
}

static int porter_has_vowel(const char *w, int k) {
    for (int i = 0; i <= k; i++) {
        if (porter_is_vowel(w[i])) return 1;
    }
    return 0;
}

static int porter_ends_double_consonant(const char *w, int k) {
    if (k < 1) return 0;
    if (w[k] != w[k - 1]) return 0;
    return !porter_is_vowel(w[k]);
}

static int porter_cvc(const char *w, int k) {
    if (k < 2) return 0;
    if (porter_is_vowel(w[k])) return 0;
    if (!porter_is_vowel(w[k - 1])) return 0;
    if (porter_is_vowel(w[k - 2])) return 0;
    char c = (char)tolower((unsigned char)w[k]);
    if (c == 'w' || c == 'x' || c == 'y') return 0;
    return 1;
}

static int porter_ends_with(const char *w, int k, const char *suffix) {
    int slen = (int)strlen(suffix);
    if (slen > k + 1) return 0;
    return memcmp(w + k + 1 - slen, suffix, (size_t)slen) == 0;
}

/** @brief End @p w after its byte @p end. */
static void porter_end_at(char *w, int *k, int end) {
    *k = end;
    w[end + 1] = '\0';
}

static void porter_append(char *w, int *k, char c) {
    w[*k + 1] = c;
    porter_end_at(w, k, *k + 1);
}

typedef struct { const char *from, *to; } PorterRule;

/** @brief Replace the first suffix of @p rules that fits, when what stays before it has a positive measure. */
static void porter_replace(char *w, int *k, const PorterRule *rules) {
    if (*k < 1) return;
    for (; rules->from; rules++) {
        if (!porter_ends_with(w, *k, rules->from)) continue;
        int base = *k + 1 - (int)strlen(rules->from), n = (int)strlen(rules->to);
        if (porter_measure(w, base - 1) <= 0) return;
        memcpy(w + base, rules->to, (size_t)n);
        porter_end_at(w, k, base + n - 1);
        return;
    }
}

/** @brief Step 1a: plurals. */
static void porter_step1a(char *w, int *k) {
    if (porter_ends_with(w, *k, "sses") || porter_ends_with(w, *k, "ies")) porter_end_at(w, k, *k - 2);
    else if (!porter_ends_with(w, *k, "ss") && porter_ends_with(w, *k, "s")) porter_end_at(w, k, *k - 1);
}

/** @brief Step 1b: -ed, -ing. */
static void porter_step1b(char *w, int *k) {
    if (porter_ends_with(w, *k, "eed")) {
        if (porter_measure(w, *k - 3) > 0) porter_end_at(w, k, *k - 1);
        return;
    }
    if (porter_ends_with(w, *k, "ed") && porter_has_vowel(w, *k - 2)) porter_end_at(w, k, *k - 2);
    else if (porter_ends_with(w, *k, "ing") && porter_has_vowel(w, *k - 3)) porter_end_at(w, k, *k - 3);
    else return;
    if (porter_ends_with(w, *k, "at") || porter_ends_with(w, *k, "bl") || porter_ends_with(w, *k, "iz")) {
        porter_append(w, k, 'e');
    } else if (porter_ends_double_consonant(w, *k) && w[*k] != 'l' && w[*k] != 's' && w[*k] != 'z') {
        porter_end_at(w, k, *k - 1);
    } else if (porter_measure(w, *k) == 1 && porter_cvc(w, *k)) {
        porter_append(w, k, 'e');
    }
}

/** @brief Step 1c: y becomes i after a vowel. */
static void porter_step1c(char *w, int *k) {
    if (*k > 0 && (w[*k] == 'y' || w[*k] == 'Y') && porter_has_vowel(w, *k - 1)) {
        w[*k] = 'i';
    }
}

/** Step 2: double suffixes mapped to single ones. */
static const PorterRule PORTER_STEP2[] = {
    {"ational", "ate"}, {"tional", "tion"}, {"enci", "ence"},
    {"anci", "ance"}, {"izer", "ize"}, {"abli", "able"},
    {"alli", "al"}, {"entli", "ent"}, {"eli", "e"},
    {"ousli", "ous"}, {"ization", "ize"}, {"ation", "ate"},
    {"ator", "ate"}, {"alism", "al"}, {"iveness", "ive"},
    {"fulness", "ful"}, {"ousness", "ous"}, {"aliti", "al"},
    {"iviti", "ive"}, {"biliti", "ble"}, {NULL, NULL}
};

/** Step 3: -icate, -ative, -alize and the like. */
static const PorterRule PORTER_STEP3[] = {
    {"icate", "ic"}, {"ative", ""}, {"alize", "al"},
    {"iciti", "ic"}, {"ical", "ic"}, {"ful", ""},
    {"ness", ""}, {NULL, NULL}
};

/** @brief Step 4: remove -ance, -ence, -er, -ic and the like; -ion only after s or t. */
static void porter_step4(char *w, int *k) {
    static const char *const suffixes[] = {
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
        "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
        "ous", "ive", "ize", NULL
    };
    if (*k < 1) return;
    for (int i = 0; suffixes[i]; i++) {
        if (!porter_ends_with(w, *k, suffixes[i])) continue;
        int base = *k + 1 - (int)strlen(suffixes[i]);
        int fits = strcmp(suffixes[i], "ion") != 0 || (base >= 1 && (w[base - 1] == 's' || w[base - 1] == 't'));
        if (fits && porter_measure(w, base - 1) > 1) porter_end_at(w, k, base - 1);
        return;
    }
}

/** @brief Step 5a: remove a trailing e. */
static void porter_step5a(char *w, int *k) {
    if (w[*k] == 'e') {
        int m = porter_measure(w, *k - 1);
        if (m > 1 || (m == 1 && !porter_cvc(w, *k - 1))) porter_end_at(w, k, *k - 1);
    }
}

/** @brief Step 5b: ll becomes l. */
static void porter_step5b(char *w, int *k) {
    if (*k > 0 && w[*k] == 'l' && w[*k - 1] == 'l' && porter_measure(w, *k) > 1) porter_end_at(w, k, *k - 1);
}

/** @brief Porter stemmer for one English word. */
static void porter_stem_english(char *w, int len) {
    if (len <= 2) return;
    int k = len - 1;
    porter_step1a(w, &k);
    porter_step1b(w, &k);
    porter_step1c(w, &k);
    porter_replace(w, &k, PORTER_STEP2);
    porter_replace(w, &k, PORTER_STEP3);
    porter_step4(w, &k);
    porter_step5a(w, &k);
    porter_step5b(w, &k);
}

static const char *const SUFFIXES_DE[] = {
    "ungen", "keit", "heit", "lich", "isch", "ung", "ige", "ig",
    "en", "er", "em", "es", "st", "nd", NULL
};

static const char *const SUFFIXES_FR[] = {
    "issement", "ement", "ation", "tion", "ment", "ence", "ance",
    "eux", "eur", "euse", "ier", "iere", "ique", "iste",
    "ite", "ite", "if", "ive", "es", "er", "ee", "ie", "e", NULL
};

static const char *const SUFFIXES_ES[] = {
    "amiento", "imiento", "mente", "mente", "cion", "ci\xc3\xb3n",
    "idad", "ando", "endo", "ador", "edor", "idor", "anza", "encia",
    "ible", "able", "ista", "oso", "osa", "ivo", "iva",
    "ar", "er", "ir", "es", "as", "os", NULL
};

static const char *const SUFFIXES_IT[] = {
    "amento", "imento", "mente", "zione", "atore", "atrice",
    "abile", "ibile", "ismo", "ista", "anza", "enza",
    "oso", "osa", "ivo", "iva", "ita",
    "are", "ere", "ire", "ato", "ito", "uto",
    "ai", "ei", "ci", NULL
};

static const char *const SUFFIXES_PT[] = {
    "amento", "imento", "mente", "c\xc3\xa3o", "cao", "idade",
    "ador", "edor", "idor", "avel", "ivel", "ismo", "ista",
    "oso", "osa", "ivo", "iva",
    "ar", "er", "ir", "as", "es", "os", NULL
};

/** @brief Cut the first of @p suffixes that ends @p w, unless that is all of it; words of up to 3 bytes stay. */
static void stem_suffix(char *w, size_t len, const char *const *suffixes) {
    for (; len > 3 && *suffixes; suffixes++) {
        size_t n = strlen(*suffixes);
        if (len <= n || memcmp(w + len - n, *suffixes, n) != 0) continue;
        w[len - n] = '\0';
        return;
    }
}

int ft_stem(const char *word, GV_FTLanguage lang, char *output, size_t output_size) {
    if (!word || !output || output_size == 0) return -1;

    size_t wlen = strlen(word);
    if (wlen == 0) {
        output[0] = '\0';
        return 0;
    }
    if (wlen >= output_size || wlen >= FT_MAX_WORD_LEN) return -1;

    char buf[FT_MAX_WORD_LEN];
    for (size_t i = 0; i < wlen; i++) {
        buf[i] = (char)tolower((unsigned char)word[i]);
    }
    buf[wlen] = '\0';

    switch (lang) {
        case GV_LANG_ENGLISH:
        case GV_LANG_AUTO:       porter_stem_english(buf, (int)wlen); break;
        case GV_LANG_GERMAN:     stem_suffix(buf, wlen, SUFFIXES_DE); break;
        case GV_LANG_FRENCH:     stem_suffix(buf, wlen, SUFFIXES_FR); break;
        case GV_LANG_SPANISH:    stem_suffix(buf, wlen, SUFFIXES_ES); break;
        case GV_LANG_ITALIAN:    stem_suffix(buf, wlen, SUFFIXES_IT); break;
        case GV_LANG_PORTUGUESE: stem_suffix(buf, wlen, SUFFIXES_PT); break;
        default: break;
    }

    size_t rlen = strlen(buf);
    if (rlen >= output_size) return -1;
    memcpy(output, buf, rlen + 1);
    return 0;
}

typedef struct {
    const GV_FTConfig *config;
    GV_TextTokens *out;
} FT_AnalyzeCtx;

/** @brief Stopword predicate adapter for tokenizer_analyze. */
static int ft_stop_cb(void *ctx, const char *word) {
    return ft_is_stopword(word, ((const FT_AnalyzeCtx *)ctx)->config->language);
}

/** @brief tokenizer_analyze sink: shorten, stem when enabled and append. */
static int ft_sink_cb(void *ctx, const char *word, size_t len, size_t position, size_t start, size_t end) {
    const FT_AnalyzeCtx *ac = ctx;
    char raw[FT_MAX_WORD_LEN], stem[FT_MAX_WORD_LEN];
    if (len >= FT_MAX_WORD_LEN) len = FT_MAX_WORD_LEN - 1;
    memcpy(raw, word, len);
    raw[len] = '\0';
    int stemmed = ac->config->enable_stemming && ft_stem(raw, ac->config->language, stem, sizeof(stem)) == 0;
    return gv_text_tokens_add(ac->out, stemmed ? stem : raw, raw, position, start, end);
}

/** @brief Analyze @p text with the stopwords and stemmer of index @p owner; 0 or -1. */
static int ft_analyze(const void *owner, const char *text, GV_TextTokens *out) {
    const GV_FTIndex *idx = owner;
    GV_TokenizerConfig cfg;
    if (!*text) return 0;
    tokenizer_config_init(&cfg);
    cfg.type = GV_TOKENIZER_SIMPLE;
    cfg.lowercase = 1;
    cfg.remove_stopwords = 1;
    cfg.min_token_length = 1;
    cfg.max_token_length = (size_t)-1;
    FT_AnalyzeCtx ac = {&idx->config, out};
    return tokenizer_analyze(&cfg, text, 0, ft_stop_cb, &ac, ft_sink_cb, &ac);
}

static const GV_FTConfig DEFAULT_FT_CONFIG = {
    .language           = GV_LANG_ENGLISH,
    .enable_stemming    = 1,
    .enable_phrase_match = 1,
    .use_blockmax_wand  = 1,
    .block_size         = 128
};

void ft_config_init(GV_FTConfig *config) {
    if (!config) return;
    *config = DEFAULT_FT_CONFIG;
}

/** @brief Index around the postings @p ix, which it takes over; NULL when out of memory. */
static GV_FTIndex *ft_wrap(const GV_FTConfig *config, GV_BM25Index *ix) {
    GV_FTIndex *idx = ix ? gv_calloc(1, sizeof(*idx)) : NULL;
    if (!idx) {
        bm25_destroy(ix);
        return NULL;
    }
    idx->config = *config;
    if (idx->config.block_size == 0) idx->config.block_size = DEFAULT_FT_CONFIG.block_size;
    idx->ix = ix;
    return idx;
}

GV_FTIndex *ft_create(const GV_FTConfig *config) {
    GV_BM25Config bm;
    if (!config) config = &DEFAULT_FT_CONFIG;
    bm25_config_init(&bm);
    bm.k1 = FT_BM25_K1;
    bm.b = FT_BM25_B;
    return ft_wrap(config, gv_text_create(&bm, config->enable_phrase_match != 0));
}

GV_BM25Index *gv_ft_core(const GV_FTIndex *idx) { return idx->ix; }

void gv_ft_config(const GV_FTIndex *idx, GV_FTConfig *out) { *out = idx->config; }

void ft_destroy(GV_FTIndex *idx) {
    if (!idx) return;
    bm25_destroy(idx->ix);
    gv_free(idx);
}

int ft_add_document(GV_FTIndex *idx, size_t doc_id, const char *text) {
    if (!idx || !text) return -1;
    GV_TextTokens tokens = {0};
    int rc = ft_analyze(idx, text, &tokens) == 0 ? gv_text_put_tokens(idx->ix, doc_id, &tokens) : -1;
    gv_text_tokens_free(&tokens);
    return rc;
}

int ft_remove_document(GV_FTIndex *idx, size_t doc_id) { return idx ? bm25_remove_document(idx->ix, doc_id) : -1; }

int ft_search_opts(const GV_FTIndex *idx, const char *query, size_t limit, const GV_TextSearchOptions *opts,
                   GV_FTResult *results) {
    if (!idx || !query || !results || limit == 0) return -1;
    GV_TextTokens tokens = {0};
    GV_TextClause *clauses = NULL;
    GV_TextLimits limits = {opts ? opts->allow : NULL, opts ? opts->max_expansions : 0, !idx->config.use_blockmax_wand};
    size_t n = 0, docs = ft_doc_count(idx);
    GV_BM25Result *hits = gv_alloc(((limit < docs ? limit : docs) + 1) * sizeof(*hits));
    int rc = -1;
    if (hits && ft_analyze(idx, query, &tokens) == 0 && gv_text_clauses(&tokens, query, opts, &clauses, &n) == 0)
        rc = gv_text_search(idx->ix, clauses, n, limit < docs ? limit : docs, &limits, hits);
    for (int i = 0; i < rc; i++) results[i] = (GV_FTResult){hits[i].doc_id, (float)hits[i].score, NULL, 0};
    gv_free(hits);
    gv_free(clauses);
    gv_text_tokens_free(&tokens);
    return rc;
}

int ft_search(const GV_FTIndex *idx, const char *query, size_t limit, GV_FTResult *results) {
    return ft_search_opts(idx, query, limit, NULL, results);
}

int ft_search_phrase_opts(const GV_FTIndex *idx, const char *phrase, size_t limit, const GV_TextSearchOptions *opts,
                          GV_FTResult *results) {
    if (!idx || !phrase || !results || limit == 0 || !idx->config.enable_phrase_match) return -1;
    GV_TextTokens t = {0};
    GV_TextLimits limits = {opts ? opts->allow : NULL, 0, 0};
    size_t docs = ft_doc_count(idx), k = limit < docs ? limit : docs;
    GV_BM25Result *hits = gv_alloc((k + 1) * sizeof(*hits));
    size_t **starts = gv_alloc((k + 1) * sizeof(*starts)), *counts = gv_alloc((k + 1) * sizeof(*counts));
    GV_TextWord *words = NULL;
    int rc = -1;
    if (hits && starts && counts && ft_analyze(idx, phrase, &t) == 0 &&
        (words = gv_alloc((t.n + 1) * sizeof(*words))) != NULL) {
        for (size_t i = 0; i < t.n; i++) words[i] = (GV_TextWord){t.buf + t.v[i].text, t.v[i].position};
        rc = k ? gv_text_phrase(idx->ix, words, t.n, k, &limits, hits, starts, counts) : 0;
    }
    for (int i = 0; i < rc; i++) results[i] = (GV_FTResult){hits[i].doc_id, (float)hits[i].score, starts[i], counts[i]};
    gv_free(words);
    gv_free(counts);
    gv_free(starts);
    gv_free(hits);
    gv_text_tokens_free(&t);
    return rc;
}

int ft_search_phrase(const GV_FTIndex *idx, const char *phrase, size_t limit, GV_FTResult *results) {
    return ft_search_phrase_opts(idx, phrase, limit, NULL, results);
}

char *ft_highlight(const GV_FTIndex *idx, const char *query, const char *text, const GV_TextSearchOptions *search,
                   const GV_TextHighlightOptions *opts) {
    return idx && query && text ? gv_text_highlight(idx, ft_analyze, query, text, search, opts) : NULL;
}

void ft_free_results(GV_FTResult *results, size_t count) {
    if (!results) return;
    for (size_t i = 0; i < count; i++) {
        gv_free(results[i].match_positions);
        results[i].match_positions = NULL;
        results[i].match_count = 0;
    }
}

size_t ft_doc_count(const GV_FTIndex *idx) {
    if (!idx) return 0;
    pthread_rwlock_rdlock(&idx->ix->rwlock);
    size_t count = idx->ix->live_docs;
    pthread_rwlock_unlock(&idx->ix->rwlock);
    return count;
}

#define FT_MAGIC_STREAM "GV_FT01"
#define FT_MAGIC "GV_FT02"
#define FT_VERSION 2
#define FT_STEMMING 1u
#define FT_PHRASES 2u
#define FT_PRUNING 4u

/** @brief Configuration from its stored form; 0, or -1 when it makes no sense. */
static int ft_config_decode(uint64_t lang, uint64_t flags, uint64_t block_size, GV_FTConfig *c) {
    if (lang > GV_LANG_AUTO || block_size == 0 || block_size > (1u << 20)) return -1;
    c->language = (GV_FTLanguage)lang;
    c->enable_stemming = (flags & FT_STEMMING) != 0;
    c->enable_phrase_match = (flags & FT_PHRASES) != 0;
    c->use_blockmax_wand = (flags & FT_PRUNING) != 0;
    c->block_size = (size_t)block_size;
    return 0;
}

int gv_ft_write(const GV_FTIndex *idx, FILE *fp, const void *extra, size_t extra_len) {
    const GV_FTConfig *c = &idx->config;
    GV_TextFileInfo info = {.magic = FT_MAGIC, .version = FT_VERSION, .extra = extra, .extra_len = extra_len,
                            .user = {(uint64_t)c->language,
                                     (c->enable_stemming ? FT_STEMMING : 0) | (c->enable_phrase_match ? FT_PHRASES : 0) |
                                         (c->use_blockmax_wand ? FT_PRUNING : 0),
                                     c->block_size}};
    pthread_rwlock_rdlock(&idx->ix->rwlock);
    int rc = gv_text_write(idx->ix, fp, &info);
    pthread_rwlock_unlock(&idx->ix->rwlock);
    return rc;
}

GV_FTIndex *gv_ft_open(FILE *fp, const char *path, const void **extra, size_t *extra_len) {
    GV_TextFileInfo info = {.magic = FT_MAGIC, .version = FT_VERSION};
    GV_FTConfig config;
    GV_BM25Index *ix = gv_text_open(fp, path, &info);
    if (ix && (ft_config_decode(info.user[0], info.user[1], info.user[2], &config) != 0 ||
               config.enable_phrase_match != ix->positions)) {
        bm25_destroy(ix);
        return NULL;
    }
    if (extra) *extra = info.extra;
    if (extra_len) *extra_len = info.extra_len;
    return ix ? ft_wrap(&config, ix) : NULL;
}

int ft_save(const GV_FTIndex *idx, const char *path) {
    if (!idx || !path) return -1;
    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, path);
    if (!fp) return -1;
    return gv_atomic_commit(&af, gv_ft_write(idx, fp, NULL, 0) == 0);
}

/** @brief Read one posting of a "GV_FT01" file into @p t, using @p enc as scratch; 0 or -1. */
static int ft_read_posting(GV_FTIndex *idx, GV_BufReader *r, GV_TextTerm *t, uint8_t **enc, size_t *cap) {
    uint64_t id, tf, n, pos;
    if (gv_br_u64(r, &id) != 0 || gv_br_u64(r, &tf) != 0 || gv_br_u64(r, &n) != 0) return -1;
    uint32_t d = id < SIZE_MAX ? gv_text_doc(idx->ix, (size_t)id) : GV_TEXT_ABSENT, prev = 0;
    if (d == GV_TEXT_ABSENT || tf == 0 || tf > idx->ix->len[d] || n != (idx->ix->positions ? tf : 0)) return -1;
    if (n * 5 + 1 > *cap) {
        uint8_t *ne = gv_realloc(*enc, (size_t)n * 10 + 64);
        if (!ne) return -1;
        *enc = ne;
        *cap = (size_t)n * 10 + 64;
    }
    uint8_t *p = *enc;
    for (uint64_t i = 0; i < n; i++) {
        if (gv_br_u64(r, &pos) != 0 || pos >= UINT32_MAX || (i > 0 && pos <= prev)) return -1;
        p = gv_varint_put(p, (uint32_t)pos - prev);
        prev = (uint32_t)pos;
    }
    return gv_text_load_posting(idx->ix, t, id, tf, idx->ix->positions ? *enc : NULL, (uint32_t)(p - *enc));
}

/** @brief Read the body of a "GV_FT01" file into the empty @p idx; 0, or -1 when short or corrupt. */
static int ft_read(GV_FTIndex *idx, GV_BufReader *r) {
    uint64_t docs, terms, total, id, len;
    if (gv_br_u64(r, &docs) != 0 || gv_br_u64(r, &terms) != 0 || gv_br_u64(r, &total) != 0) return -1;
    for (;;) {
        if (gv_br_u64(r, &id) != 0) return -1;
        if (id == UINT64_MAX) break;
        if (gv_br_u64(r, &len) != 0 || gv_text_load_doc(idx->ix, id, len) != 0) return -1;
    }
    uint8_t *enc = NULL;
    size_t cap = 0;
    int rc = 0;
    while (rc == 0) {
        char name[FT_MAX_WORD_LEN];
        uint32_t name_len;
        uint64_t count;
        if (gv_br_str_into(r, name, sizeof(name), &name_len) < 0) rc = -1;
        if (rc != 0 || name_len == 0) break;
        GV_TextTerm *t = gv_br_u64(r, &count) == 0 && count <= idx->ix->live_docs ? gv_text_term_make(idx->ix, name) : NULL;
        if (!t || t->pl.count != 0) rc = -1;
        for (uint64_t i = 0; rc == 0 && i < count; i++) rc = ft_read_posting(idx, r, t, &enc, &cap);
    }
    gv_free(enc);
    return rc == 0 ? gv_text_build_forward(idx->ix) : -1;
}

/** @brief Load the "GV_FT01" file in @p fp from its configuration on; NULL when short or corrupt. */
static GV_FTIndex *ft_load_stream(FILE *fp) {
    uint32_t lang, flags;
    uint64_t block_size;
    GV_FTConfig config;
    GV_BufReader r;
    if (read_u32(fp, &lang) != 0 || read_u32(fp, &flags) != 0 || read_u64(fp, &block_size) != 0 ||
        ft_config_decode(lang, flags, block_size, &config) != 0)
        return NULL;
    GV_FTIndex *idx = ft_create(&config);
    if (!idx) return NULL;
    int rc = gv_br_open(&r, fp, (size_t)1 << 20);
    if (rc == 0) {
        rc = ft_read(idx, &r);
        (void)gv_br_close(&r);
    }
    if (rc == 0) return idx;
    ft_destroy(idx);
    return NULL;
}

GV_FTIndex *ft_load(const char *path) {
    FILE *fp = path ? fopen(path, "rb") : NULL;
    if (!fp) return NULL;
    char magic[7];
    GV_FTIndex *idx = NULL;
    if (fread(magic, 1, 7, fp) == 7) {
        if (memcmp(magic, FT_MAGIC, 7) == 0) idx = gv_ft_open(fp, path, NULL, NULL);
        else if (memcmp(magic, FT_MAGIC_STREAM, 7) == 0) idx = ft_load_stream(fp);
    }
    fclose(fp);
    return idx;
}
