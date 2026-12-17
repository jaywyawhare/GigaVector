/**
 * @file fulltext.c
 * @brief Full-text search implementation with Porter stemming, phrase matching,
 *        multilingual tokenization, and BlockMax WAND optimization.
 */

#include "multimodal/fulltext.h"
#include "multimodal/tokenizer.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/heap.h"
#include "core/utils.h"
#include "core/atomic_file.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <ctype.h>
#include <pthread.h>

#define FT_INITIAL_POSTING_CAP 16
#define FT_INITIAL_POS_CAP     8
#define FT_MAX_WORD_LEN       256
#define FT_BM25_K1            1.2f
#define FT_BM25_B             0.75f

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
    size_t *positions;
    size_t count;
    size_t capacity;
} FT_PositionList;

typedef struct {
    size_t doc_id;
    size_t term_freq;
    size_t doc_length;
    FT_PositionList pos;
} FT_Posting;

typedef struct {
    size_t max_tf;
    size_t min_dl;
} FT_BlockStat;

typedef struct FT_PostingList {
    char *term;
    FT_Posting *postings;
    size_t count;
    size_t capacity;
    FT_BlockStat *blocks;
    size_t block_count;
    size_t block_capacity;
} FT_PostingList;

typedef struct {
    size_t doc_id;
    size_t doc_length;
    FT_PostingList **terms;
    size_t term_count;
    size_t term_capacity;
} FT_DocInfo;

struct GV_FTIndex {
    GV_FTConfig config;

    GV_TermMap terms;
    size_t total_terms;

    FT_DocInfo *docs;
    size_t doc_capacity;
    GV_IdMap doc_slots;
    size_t total_documents;
    size_t total_doc_length;

    pthread_rwlock_t rwlock;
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

/**
 * Measure: the number of consonant-vowel sequences in word[0..k].
 */
static int porter_measure(const char *w, int k) {
    int n = 0;
    int i = 0;
    while (i <= k) {
        char c = (char)tolower((unsigned char)w[i]);
        if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u')
            break;
        i++;
    }
    while (i <= k) {
        while (i <= k) {
            char c = (char)tolower((unsigned char)w[i]);
            if (!(c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'))
                break;
            i++;
        }
        if (i > k) break;
        n++;
        while (i <= k) {
            char c = (char)tolower((unsigned char)w[i]);
            if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u')
                break;
            i++;
        }
    }
    return n;
}

static int porter_is_vowel(char c) {
    c = (char)tolower((unsigned char)c);
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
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

static void porter_set_end(char *w, int *k, const char *suffix, const char *replacement) {
    int slen = (int)strlen(suffix);
    int rlen = (int)strlen(replacement);
    int base = *k + 1 - slen;
    memcpy(w + base, replacement, (size_t)rlen);
    *k = base + rlen - 1;
    w[*k + 1] = '\0';
}

/**
 * Porter stemmer step 1a: plurals.
 */
static void porter_step1a(char *w, int *k) {
    if (porter_ends_with(w, *k, "sses")) {
        *k -= 2; w[*k + 1] = '\0';
    } else if (porter_ends_with(w, *k, "ies")) {
        porter_set_end(w, k, "ies", "i");
    } else if (!porter_ends_with(w, *k, "ss") && porter_ends_with(w, *k, "s")) {
        (*k)--; w[*k + 1] = '\0';
    }
}

/**
 * Porter stemmer step 1b: -ed, -ing.
 */
static void porter_step1b(char *w, int *k) {
    if (porter_ends_with(w, *k, "eed")) {
        if (porter_measure(w, *k - 3) > 0) {
            (*k)--; w[*k + 1] = '\0';
        }
        return;
    }
    int changed = 0;
    if (porter_ends_with(w, *k, "ed") && porter_has_vowel(w, *k - 2)) {
        *k -= 2; w[*k + 1] = '\0'; changed = 1;
    } else if (porter_ends_with(w, *k, "ing") && porter_has_vowel(w, *k - 3)) {
        *k -= 3; w[*k + 1] = '\0'; changed = 1;
    }
    if (changed) {
        if (porter_ends_with(w, *k, "at") || porter_ends_with(w, *k, "bl") ||
            porter_ends_with(w, *k, "iz")) {
            (*k)++; w[*k] = 'e'; w[*k + 1] = '\0';
        } else if (porter_ends_double_consonant(w, *k) &&
                   w[*k] != 'l' && w[*k] != 's' && w[*k] != 'z') {
            w[*k] = '\0'; (*k)--;
        } else if (porter_measure(w, *k) == 1 && porter_cvc(w, *k)) {
            (*k)++; w[*k] = 'e'; w[*k + 1] = '\0';
        }
    }
}

/**
 * Porter stemmer step 1c: y -> i after vowel.
 */
static void porter_step1c(char *w, int *k) {
    if (*k > 0 && (w[*k] == 'y' || w[*k] == 'Y') && porter_has_vowel(w, *k - 1)) {
        w[*k] = 'i';
    }
}

/**
 * Porter stemmer step 2: double suffixes mapped to single.
 */
static void porter_step2(char *w, int *k) {
    if (*k < 1) return;
    struct { const char *from; const char *to; } rules[] = {
        {"ational", "ate"}, {"tional", "tion"}, {"enci", "ence"},
        {"anci", "ance"}, {"izer", "ize"}, {"abli", "able"},
        {"alli", "al"}, {"entli", "ent"}, {"eli", "e"},
        {"ousli", "ous"}, {"ization", "ize"}, {"ation", "ate"},
        {"ator", "ate"}, {"alism", "al"}, {"iveness", "ive"},
        {"fulness", "ful"}, {"ousness", "ous"}, {"aliti", "al"},
        {"iviti", "ive"}, {"biliti", "ble"}, {NULL, NULL}
    };
    for (int i = 0; rules[i].from; i++) {
        if (porter_ends_with(w, *k, rules[i].from)) {
            int base = *k + 1 - (int)strlen(rules[i].from);
            if (porter_measure(w, base - 1) > 0) {
                porter_set_end(w, k, rules[i].from, rules[i].to);
            }
            return;
        }
    }
}

/**
 * Porter stemmer step 3: -icate, -ative, -alize, etc.
 */
static void porter_step3(char *w, int *k) {
    if (*k < 1) return;
    struct { const char *from; const char *to; } rules[] = {
        {"icate", "ic"}, {"ative", ""}, {"alize", "al"},
        {"iciti", "ic"}, {"ical", "ic"}, {"ful", ""},
        {"ness", ""}, {NULL, NULL}
    };
    for (int i = 0; rules[i].from; i++) {
        if (porter_ends_with(w, *k, rules[i].from)) {
            int base = *k + 1 - (int)strlen(rules[i].from);
            if (porter_measure(w, base - 1) > 0) {
                porter_set_end(w, k, rules[i].from, rules[i].to);
            }
            return;
        }
    }
}

/**
 * Porter stemmer step 4: remove -ance, -ence, -er, -ic, etc.
 */
static void porter_step4(char *w, int *k) {
    if (*k < 1) return;
    const char *suffixes[] = {
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
        "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
        "ous", "ive", "ize", NULL
    };
    for (int i = 0; suffixes[i]; i++) {
        if (porter_ends_with(w, *k, suffixes[i])) {
            int base = *k + 1 - (int)strlen(suffixes[i]);
            if (strcmp(suffixes[i], "ion") == 0) {
                /* Special case: -ion requires s or t before it */
                if (base >= 1 && (w[base - 1] == 's' || w[base - 1] == 't')) {
                    if (porter_measure(w, base - 1) > 1) {
                        *k = base - 1;
                        w[*k + 1] = '\0';
                    }
                }
            } else {
                if (porter_measure(w, base - 1) > 1) {
                    *k = base - 1;
                    w[*k + 1] = '\0';
                }
            }
            return;
        }
    }
}

/**
 * Porter stemmer step 5a: remove trailing e.
 */
static void porter_step5a(char *w, int *k) {
    if (w[*k] == 'e') {
        int m = porter_measure(w, *k - 1);
        if (m > 1 || (m == 1 && !porter_cvc(w, *k - 1))) {
            (*k)--; w[*k + 1] = '\0';
        }
    }
}

/**
 * Porter stemmer step 5b: ll -> l.
 */
static void porter_step5b(char *w, int *k) {
    if (*k > 0 && w[*k] == 'l' && w[*k - 1] == 'l' && porter_measure(w, *k) > 1) {
        (*k)--; w[*k + 1] = '\0';
    }
}

/**
 * Full Porter stemmer for a single English word.
 */
static void porter_stem_english(char *w, int len) {
    if (len <= 2) return;
    int k = len - 1;
    porter_step1a(w, &k);
    porter_step1b(w, &k);
    porter_step1c(w, &k);
    porter_step2(w, &k);
    porter_step3(w, &k);
    porter_step4(w, &k);
    porter_step5a(w, &k);
    porter_step5b(w, &k);
}

static void stem_strip_suffix(char *w, int *len, const char *suffix) {
    int slen = (int)strlen(suffix);
    if (*len > slen && memcmp(w + *len - slen, suffix, (size_t)slen) == 0) {
        *len -= slen;
        w[*len] = '\0';
    }
}

static void stem_german(char *w, int len) {
    if (len <= 3) return;
    const char *suffixes[] = {
        "ungen", "keit", "heit", "lich", "isch", "ung", "ige", "ig",
        "en", "er", "em", "es", "st", "nd", NULL
    };
    for (int i = 0; suffixes[i]; i++) {
        int before = len;
        stem_strip_suffix(w, &len, suffixes[i]);
        if (len != before) return;
    }
}

static void stem_french(char *w, int len) {
    if (len <= 3) return;
    const char *suffixes[] = {
        "issement", "ement", "ation", "tion", "ment", "ence", "ance",
        "eux", "eur", "euse", "ier", "iere", "ique", "iste",
        "ite", "ite", "if", "ive", "es", "er", "ee", "ie", "e", NULL
    };
    for (int i = 0; suffixes[i]; i++) {
        int before = len;
        stem_strip_suffix(w, &len, suffixes[i]);
        if (len != before) return;
    }
}

static void stem_spanish(char *w, int len) {
    if (len <= 3) return;
    const char *suffixes[] = {
        "amiento", "imiento", "mente", "mente", "cion", "ci\xc3\xb3n",
        "idad", "ando", "endo", "ador", "edor", "idor", "anza", "encia",
        "ible", "able", "ista", "oso", "osa", "ivo", "iva",
        "ar", "er", "ir", "es", "as", "os", NULL
    };
    for (int i = 0; suffixes[i]; i++) {
        int before = len;
        stem_strip_suffix(w, &len, suffixes[i]);
        if (len != before) return;
    }
}

static void stem_italian(char *w, int len) {
    if (len <= 3) return;
    const char *suffixes[] = {
        "amento", "imento", "mente", "zione", "atore", "atrice",
        "abile", "ibile", "ismo", "ista", "anza", "enza",
        "oso", "osa", "ivo", "iva", "ita",
        "are", "ere", "ire", "ato", "ito", "uto",
        "ai", "ei", "ci", NULL
    };
    for (int i = 0; suffixes[i]; i++) {
        int before = len;
        stem_strip_suffix(w, &len, suffixes[i]);
        if (len != before) return;
    }
}

static void stem_portuguese(char *w, int len) {
    if (len <= 3) return;
    const char *suffixes[] = {
        "amento", "imento", "mente", "c\xc3\xa3o", "cao", "idade",
        "ador", "edor", "idor", "avel", "ivel", "ismo", "ista",
        "oso", "osa", "ivo", "iva",
        "ar", "er", "ir", "as", "es", "os", NULL
    };
    for (int i = 0; suffixes[i]; i++) {
        int before = len;
        stem_strip_suffix(w, &len, suffixes[i]);
        if (len != before) return;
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
    int len = (int)wlen;

    switch (lang) {
        case GV_LANG_ENGLISH:
        case GV_LANG_AUTO:
            porter_stem_english(buf, len);
            break;
        case GV_LANG_GERMAN:
            stem_german(buf, len);
            break;
        case GV_LANG_FRENCH:
            stem_french(buf, len);
            break;
        case GV_LANG_SPANISH:
            stem_spanish(buf, len);
            break;
        case GV_LANG_ITALIAN:
            stem_italian(buf, len);
            break;
        case GV_LANG_PORTUGUESE:
            stem_portuguese(buf, len);
            break;
        default:
            break;
    }

    size_t rlen = strlen(buf);
    if (rlen >= output_size) return -1;
    memcpy(output, buf, rlen + 1);
    return 0;
}

/**
 * Internal token produced during tokenization.
 */
typedef struct {
    char text[FT_MAX_WORD_LEN];
    size_t position;                /* Ordinal position in document. */
} FT_Token;

typedef struct {
    FT_Token *tokens;
    size_t count;
    size_t capacity;
} FT_TokenList;

static void ft_token_list_init(FT_TokenList *tl) {
    memset(tl, 0, sizeof(*tl));
}

static void ft_token_list_free(FT_TokenList *tl) {
    gv_free(tl->tokens);
    memset(tl, 0, sizeof(*tl));
}

static int ft_token_list_push(FT_TokenList *tl, const char *text, size_t pos) {
    if (tl->count >= tl->capacity) {
        size_t new_cap = tl->capacity == 0 ? 32 : tl->capacity * 2;
        FT_Token *buf = gv_realloc(tl->tokens, new_cap * sizeof(FT_Token));
        if (!buf) return -1;
        tl->tokens = buf;
        tl->capacity = new_cap;
    }
    FT_Token *t = &tl->tokens[tl->count++];
    size_t len = strlen(text);
    if (len >= FT_MAX_WORD_LEN) len = FT_MAX_WORD_LEN - 1;
    memcpy(t->text, text, len);
    t->text[len] = '\0';
    t->position = pos;
    return 0;
}

typedef struct {
    GV_FTLanguage lang;
    int do_stem;
    FT_TokenList *out;
} FT_AnalyzeCtx;

/** @brief Stopword predicate adapter for tokenizer_analyze. */
static int ft_stop_cb(void *ctx, const char *word) {
    return ft_is_stopword(word, *(const GV_FTLanguage *)ctx);
}

/** @brief tokenizer_analyze sink: stem (optionally) and append. */
static int ft_sink_cb(void *ctx, const char *word, size_t len, size_t position,
                      size_t offset_start, size_t offset_end) {
    (void)offset_start;
    (void)offset_end;
    FT_AnalyzeCtx *ac = (FT_AnalyzeCtx *)ctx;
    char trimmed[FT_MAX_WORD_LEN];
    if (len >= FT_MAX_WORD_LEN) len = FT_MAX_WORD_LEN - 1;
    memcpy(trimmed, word, len);
    trimmed[len] = '\0';
    char stemmed[FT_MAX_WORD_LEN];
    const char *term = trimmed;
    if (ac->do_stem && ft_stem(trimmed, ac->lang, stemmed, sizeof(stemmed)) == 0)
        term = stemmed;
    return ft_token_list_push(ac->out, term, position);
}

/** @brief Analyze text through the shared tokenizer pipeline with language stopwords and stemming. */
static int ft_tokenize(const char *text, GV_FTLanguage lang,
                        int do_stem, FT_TokenList *out) {
    if (!text || !out) return -1;
    ft_token_list_init(out);
    if (!*text) return 0;

    GV_TokenizerConfig cfg;
    tokenizer_config_init(&cfg);
    cfg.type = GV_TOKENIZER_SIMPLE;
    cfg.lowercase = 1;
    cfg.remove_stopwords = 1;
    cfg.min_token_length = 1;
    cfg.max_token_length = (size_t)-1;

    FT_AnalyzeCtx ac = { lang, do_stem, out };
    if (tokenizer_analyze(&cfg, text, 0, ft_stop_cb, &lang, ft_sink_cb, &ac) != 0) {
        ft_token_list_free(out);
        return -1;
    }
    return 0;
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

/** @brief Look up the posting list of @p term, or NULL. */
static FT_PostingList *ft_find_posting_list(const GV_FTIndex *idx, const char *term) {
    return gv_term_map_get(&idx->terms, term, hash_str(term));
}

/** @brief Look up the posting list of @p term, creating an empty one when absent. */
static FT_PostingList *ft_get_or_create_posting_list(GV_FTIndex *idx, const char *term) {
    uint32_t h = hash_str(term);
    FT_PostingList *pl = gv_term_map_get(&idx->terms, term, h);
    if (pl) return pl;

    pl = gv_calloc(1, sizeof(FT_PostingList));
    if (!pl) return NULL;
    pl->term = gv_dup_cstr(term);
    pl->postings = gv_alloc(FT_INITIAL_POSTING_CAP * sizeof(FT_Posting));
    if (!pl->term || !pl->postings || gv_term_map_insert(&idx->terms, pl->term, h, pl) != 0) {
        gv_free(pl->term);
        gv_free(pl->postings);
        gv_free(pl);
        return NULL;
    }
    pl->capacity = FT_INITIAL_POSTING_CAP;
    idx->total_terms++;
    return pl;
}

/** @brief Look up the info of @p doc_id, or NULL. */
static FT_DocInfo *ft_find_doc_info(const GV_FTIndex *idx, size_t doc_id) {
    size_t slot = gv_id_map_get(&idx->doc_slots, doc_id);
    return slot == GV_ID_MAP_NONE ? NULL : &idx->docs[slot];
}

/** @brief Append an empty info record for the absent @p doc_id. */
static FT_DocInfo *ft_create_doc_info(GV_FTIndex *idx, size_t doc_id) {
    if (idx->total_documents == idx->doc_capacity) {
        size_t ncap = idx->doc_capacity ? idx->doc_capacity * 2 : 64;
        FT_DocInfo *nd = gv_realloc(idx->docs, ncap * sizeof(FT_DocInfo));
        if (!nd) return NULL;
        idx->docs = nd;
        idx->doc_capacity = ncap;
    }
    if (gv_id_map_put(&idx->doc_slots, doc_id, idx->total_documents) != 0) return NULL;
    FT_DocInfo *di = &idx->docs[idx->total_documents++];
    memset(di, 0, sizeof(*di));
    di->doc_id = doc_id;
    return di;
}

/** @brief Record that document @p di has a posting in @p pl; returns 0, or -1 on OOM. */
static int ft_link_doc_term(FT_DocInfo *di, FT_PostingList *pl) {
    if (di->term_count == di->term_capacity) {
        size_t ncap = di->term_capacity ? di->term_capacity * 2 : 8;
        FT_PostingList **nt = gv_realloc(di->terms, ncap * sizeof(*nt));
        if (!nt) return -1;
        di->terms = nt;
        di->term_capacity = ncap;
    }
    di->terms[di->term_count++] = pl;
    return 0;
}

/** @brief Index of the first posting of @p pl whose doc_id is >= @p doc_id. */
static size_t ft_posting_lower_bound(const FT_PostingList *pl, size_t doc_id) {
    size_t lo = 0, hi = pl->count;
    if (hi > 0 && pl->postings[hi - 1].doc_id < doc_id) return hi;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (pl->postings[mid].doc_id < doc_id) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief The posting of @p doc_id in @p pl, or NULL. */
static FT_Posting *ft_find_posting(const FT_PostingList *pl, size_t doc_id) {
    size_t pos = ft_posting_lower_bound(pl, doc_id);
    return pos < pl->count && pl->postings[pos].doc_id == doc_id ? &pl->postings[pos] : NULL;
}

/** @brief Fold the posting at @p pos into its block's (max tf, min doc length) upper-bound stats. */
static void ft_block_note(FT_PostingList *pl, size_t pos, size_t block_size) {
    size_t b = pos / block_size;
    if (b >= pl->block_capacity) {
        size_t ncap = pl->block_capacity ? pl->block_capacity * 2 : 8;
        while (ncap <= b) ncap *= 2;
        FT_BlockStat *nb = gv_realloc(pl->blocks, ncap * sizeof(FT_BlockStat));
        if (!nb) {
            pl->block_count = 0;
            return;
        }
        pl->blocks = nb;
        pl->block_capacity = ncap;
    }
    const FT_Posting *p = &pl->postings[pos];
    if (b >= pl->block_count) {
        if (b > pl->block_count) {
            pl->block_count = 0;
            return;
        }
        pl->blocks[b].max_tf = p->term_freq;
        pl->blocks[b].min_dl = p->doc_length;
        pl->block_count = b + 1;
        return;
    }
    if (p->term_freq > pl->blocks[b].max_tf) pl->blocks[b].max_tf = p->term_freq;
    if (p->doc_length < pl->blocks[b].min_dl) pl->blocks[b].min_dl = p->doc_length;
}

/** @brief Recompute block stats of @p pl from the block holding @p from_pos onward, after postings shifted. */
static void ft_block_rebuild(FT_PostingList *pl, size_t from_pos, size_t block_size) {
    size_t first = from_pos / block_size;
    if (first > pl->block_count) first = 0;
    pl->block_count = first;
    for (size_t i = first * block_size; i < pl->count; i++) {
        ft_block_note(pl, i, block_size);
        if (pl->block_count == 0) return;
    }
}

/** @brief Add one occurrence at @p position of @p pl's term to document @p di, keeping postings sorted. */
static int ft_add_posting(FT_DocInfo *di, FT_PostingList *pl, size_t position,
                           int store_positions, size_t block_size) {
    size_t pos = ft_posting_lower_bound(pl, di->doc_id);
    if (pos < pl->count && pl->postings[pos].doc_id == di->doc_id) {
        FT_Posting *p = &pl->postings[pos];
        p->term_freq++;
        ft_block_note(pl, pos, block_size);
        if (store_positions) {
            FT_PositionList *pl_pos = &p->pos;
            if (pl_pos->count >= pl_pos->capacity) {
                size_t new_cap = pl_pos->capacity == 0 ? FT_INITIAL_POS_CAP : pl_pos->capacity * 2;
                size_t *buf = gv_realloc(pl_pos->positions, new_cap * sizeof(size_t));
                if (!buf) return -1;
                pl_pos->positions = buf;
                pl_pos->capacity = new_cap;
            }
            pl_pos->positions[pl_pos->count++] = position;
        }
        return 0;
    }

    if (pl->count >= pl->capacity) {
        size_t new_cap = pl->capacity * 2;
        FT_Posting *buf = gv_realloc(pl->postings, new_cap * sizeof(FT_Posting));
        if (!buf) return -1;
        pl->postings = buf;
        pl->capacity = new_cap;
    }

    FT_Posting np;
    memset(&np, 0, sizeof(np));
    np.doc_id = di->doc_id;
    np.term_freq = 1;
    np.doc_length = di->doc_length;
    if (store_positions) {
        np.pos.positions = gv_alloc(FT_INITIAL_POS_CAP * sizeof(size_t));
        if (!np.pos.positions) return -1;
        np.pos.capacity = FT_INITIAL_POS_CAP;
        np.pos.positions[0] = position;
        np.pos.count = 1;
    }
    if (ft_link_doc_term(di, pl) != 0) {
        gv_free(np.pos.positions);
        return -1;
    }

    memmove(&pl->postings[pos + 1], &pl->postings[pos], (pl->count - pos) * sizeof(FT_Posting));
    pl->postings[pos] = np;
    pl->count++;
    if (pos + 1 == pl->count) ft_block_note(pl, pos, block_size);
    else ft_block_rebuild(pl, pos, block_size);
    return 0;
}

/** @brief BM25 contribution of one posting given the term's float IDF @p idf. */
static float ft_bm25(float idf, size_t term_freq, size_t doc_length, double avgdl) {
    double tf = (double)term_freq;
    double dl = (double)doc_length;
    double tf_comp = (tf * (FT_BM25_K1 + 1.0)) /
                     (tf + FT_BM25_K1 * (1.0 - FT_BM25_B + FT_BM25_B * (dl / avgdl)));
    return (float)((double)idf * tf_comp);
}

/** @brief Average document length, guarded so dl/avgdl never becomes Inf or NaN. */
static double ft_avgdl(const GV_FTIndex *idx) {
    double avgdl = idx->total_documents > 0 ?
        (double)idx->total_doc_length / (double)idx->total_documents : 1.0;
    return avgdl > 0.0 ? avgdl : 1.0;
}

static float ft_compute_idf(size_t total_docs, size_t doc_freq) {
    double N = (double)total_docs;
    double df = (double)doc_freq;
    return (float)log((N - df + 0.5) / (df + 0.5) + 1.0);
}

GV_FTIndex *ft_create(const GV_FTConfig *config) {
    GV_FTIndex *idx = gv_calloc(1, sizeof(GV_FTIndex));
    if (!idx) return NULL;

    idx->config = config ? *config : DEFAULT_FT_CONFIG;
    if (idx->config.block_size == 0) idx->config.block_size = DEFAULT_FT_CONFIG.block_size;

    if (pthread_rwlock_init(&idx->rwlock, NULL) != 0) {
        gv_free(idx);
        return NULL;
    }

    return idx;
}

/** @brief Free @p pl and everything it owns. */
static void ft_posting_list_free(FT_PostingList *pl) {
    for (size_t j = 0; j < pl->count; j++) gv_free(pl->postings[j].pos.positions);
    gv_free(pl->postings);
    gv_free(pl->blocks);
    gv_free(pl->term);
    gv_free(pl);
}

/** @brief Remove @p pl's term from the term map (backward-shift deletion) and free the list. */
static void ft_posting_list_drop(GV_FTIndex *idx, FT_PostingList *pl) {
    GV_TermMap *m = &idx->terms;
    size_t mask = m->cap - 1;
    size_t i = hash_str(pl->term) & mask;
    while (m->slots[i].key && m->slots[i].val != pl) i = (i + 1) & mask;
    if (!m->slots[i].key) return;
    for (size_t j = (i + 1) & mask; m->slots[j].key; j = (j + 1) & mask) {
        size_t home = m->slots[j].hash & mask;
        if (((j - home) & mask) >= ((j - i) & mask)) {
            m->slots[i] = m->slots[j];
            i = j;
        }
    }
    m->slots[i].key = NULL;
    m->slots[i].val = NULL;
    m->count--;
    idx->total_terms--;
    ft_posting_list_free(pl);
}

void ft_destroy(GV_FTIndex *idx) {
    if (!idx) return;

    for (size_t i = 0; i < idx->terms.cap; i++) {
        if (idx->terms.slots[i].key) ft_posting_list_free(idx->terms.slots[i].val);
    }
    gv_term_map_free(&idx->terms);

    for (size_t i = 0; i < idx->total_documents; i++) gv_free(idx->docs[i].terms);
    gv_free(idx->docs);
    gv_id_map_free(&idx->doc_slots);

    pthread_rwlock_destroy(&idx->rwlock);
    gv_free(idx);
}

/** @brief Drop @p doc_id and its postings under the write lock; returns -1 when it is not indexed. */
static int ft_drop_document(GV_FTIndex *idx, size_t doc_id) {
    size_t slot = gv_id_map_get(&idx->doc_slots, doc_id);
    if (slot == GV_ID_MAP_NONE) return -1;
    FT_DocInfo *di = &idx->docs[slot];

    for (size_t t = 0; t < di->term_count; t++) {
        FT_PostingList *pl = di->terms[t];
        size_t pos = ft_posting_lower_bound(pl, doc_id);
        if (pos < pl->count && pl->postings[pos].doc_id == doc_id) {
            gv_free(pl->postings[pos].pos.positions);
            memmove(&pl->postings[pos], &pl->postings[pos + 1],
                    (pl->count - pos - 1) * sizeof(FT_Posting));
            pl->count--;
            ft_block_rebuild(pl, pos, idx->config.block_size);
        }
        if (pl->count == 0) ft_posting_list_drop(idx, pl);
    }
    gv_free(di->terms);
    idx->total_doc_length -= di->doc_length;

    gv_id_map_remove(&idx->doc_slots, doc_id);
    size_t last = --idx->total_documents;
    if (slot != last) {
        idx->docs[slot] = idx->docs[last];
        gv_id_map_put(&idx->doc_slots, idx->docs[slot].doc_id, slot);
    }
    return 0;
}

int ft_add_document(GV_FTIndex *idx, size_t doc_id, const char *text) {
    if (!idx || !text || doc_id == SIZE_MAX) return -1;

    FT_TokenList tokens;
    if (ft_tokenize(text, idx->config.language, idx->config.enable_stemming, &tokens) != 0) {
        return -1;
    }

    pthread_rwlock_wrlock(&idx->rwlock);

    ft_drop_document(idx, doc_id);
    FT_DocInfo *di = ft_create_doc_info(idx, doc_id);
    if (!di) {
        pthread_rwlock_unlock(&idx->rwlock);
        ft_token_list_free(&tokens);
        return -1;
    }
    di->doc_length = tokens.count;
    idx->total_doc_length += di->doc_length;

    int store_pos = idx->config.enable_phrase_match;
    int rc = 0;
    for (size_t i = 0; i < tokens.count && rc == 0; i++) {
        FT_PostingList *pl = ft_get_or_create_posting_list(idx, tokens.tokens[i].text);
        if (!pl) {
            rc = -1;
        } else if (ft_add_posting(di, pl, tokens.tokens[i].position, store_pos, idx->config.block_size) != 0) {
            if (pl->count == 0) ft_posting_list_drop(idx, pl);
            rc = -1;
        }
    }
    if (rc != 0) ft_drop_document(idx, doc_id);

    pthread_rwlock_unlock(&idx->rwlock);
    ft_token_list_free(&tokens);
    return rc;
}

int ft_remove_document(GV_FTIndex *idx, size_t doc_id) {
    if (!idx) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);
    int rc = ft_drop_document(idx, doc_id);
    pthread_rwlock_unlock(&idx->rwlock);
    return rc;
}

/**
 * @brief Min-heap entry for top-k result collection.
 */
typedef struct {
    float  dist;
    size_t doc_id;
} FT_HeapEntry;

GV_MIN_HEAP_DEFINE(ft_heap, FT_HeapEntry)

typedef struct {
    FT_HeapEntry *entries;
    size_t count;
    size_t capacity;
} FT_MinHeap;

static void ft_heap_init(FT_MinHeap *h, size_t capacity) {
    h->entries = gv_alloc(capacity * sizeof(FT_HeapEntry));
    h->count = 0;
    h->capacity = capacity;
}

static void ft_heap_free(FT_MinHeap *h) {
    gv_free(h->entries);
    h->count = 0;
    h->capacity = 0;
}

static void ft_minheap_push(FT_MinHeap *h, size_t doc_id, float score) {
    ft_heap_push(h->entries, &h->count, h->capacity, (FT_HeapEntry){score, doc_id});
}

static float ft_heap_threshold(const FT_MinHeap *h) {
    if (h->count < h->capacity) return 0.0f;
    return h->entries[0].dist;
}

typedef struct {
    FT_PostingList *pl;
    size_t cursor;
    float idf;
    float max_score;
} FT_TermCursor;

/** @brief Index of the first posting of @p pl at or after @p from whose doc_id is >= @p doc_id (galloping). */
static size_t ft_posting_seek(const FT_PostingList *pl, size_t from, size_t doc_id) {
    size_t n = pl->count;
    if (from >= n || pl->postings[from].doc_id >= doc_id) return from;
    size_t lo = from, step = 1, hi = from + 1;
    while (hi < n && pl->postings[hi].doc_id < doc_id) {
        lo = hi;
        step *= 2;
        hi = n - hi > step ? hi + step : n;
    }
    lo++;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (pl->postings[mid].doc_id < doc_id) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Advance @p tc to the first posting with doc_id >= @p target. */
static void ft_cursor_advance_to(FT_TermCursor *tc, size_t target) {
    tc->cursor = ft_posting_seek(tc->pl, tc->cursor, target);
}

static int ft_cursor_exhausted(const FT_TermCursor *tc) {
    return tc->cursor >= tc->pl->count;
}

static size_t ft_cursor_doc_id(const FT_TermCursor *tc) {
    return tc->cursor < tc->pl->count ? tc->pl->postings[tc->cursor].doc_id : SIZE_MAX;
}

/** @brief Whole-list BM25 upper bound of @p pl: the max of its block bounds, or the tf-saturation bound without stats. */
static float ft_list_max_score(const FT_PostingList *pl, float idf, double avgdl) {
    if (pl->block_count == 0) return idf * (float)(FT_BM25_K1 + 1.0);
    float m = 0.0f;
    for (size_t b = 0; b < pl->block_count; b++) {
        float s = ft_bm25(idf, pl->blocks[b].max_tf, pl->blocks[b].min_dl, avgdl);
        if (s > m) m = s;
    }
    return m;
}

/**
 * @brief Shallow-move @p tc onto the block that would hold @p doc_id without moving the cursor.
 * @return BM25 upper bound of that block; *@p block_last gets the last doc_id it covers (SIZE_MAX when unbounded).
 */
static float ft_cursor_block_bound(const FT_TermCursor *tc, size_t doc_id, size_t block_size,
                                   double avgdl, size_t *block_last) {
    const FT_PostingList *pl = tc->pl;
    size_t pos = ft_posting_seek(pl, tc->cursor, doc_id);
    if (pos >= pl->count) {
        *block_last = SIZE_MAX;
        return 0.0f;
    }
    size_t b = pos / block_size;
    if (pl->block_count == 0 || b >= pl->block_count) {
        *block_last = pl->postings[pl->count - 1].doc_id;
        return tc->max_score;
    }
    size_t end = (b + 1) * block_size;
    if (end > pl->count) end = pl->count;
    *block_last = pl->postings[end - 1].doc_id;
    return ft_bm25(tc->idf, pl->blocks[b].max_tf, pl->blocks[b].min_dl, avgdl);
}

/** @brief Order cursors by current doc_id, exhausted last. */
static int ft_cursor_cmp(const void *a, const void *b) {
    size_t da = ft_cursor_doc_id((const FT_TermCursor *)a);
    size_t db = ft_cursor_doc_id((const FT_TermCursor *)b);
    return (da > db) - (da < db);
}

/** @brief Insertion-sort @p n cursors by current doc_id (few terms, few cursors move per step). */
static void ft_cursor_sort(FT_TermCursor *c, size_t n) {
    for (size_t i = 1; i < n; i++) {
        FT_TermCursor key = c[i];
        size_t j = i;
        while (j > 0 && ft_cursor_cmp(&c[j - 1], &key) > 0) {
            c[j] = c[j - 1];
            j--;
        }
        c[j] = key;
    }
}

/**
 * @brief BlockMax WAND over the query term cursors; read-only on the index.
 *
 * Pivot selection uses each term's whole-list upper bound; block bounds are only consulted for the blocks that
 * cover the pivot doc, and a failed block check skips to the first doc past the nearest block boundary.
 */
static int ft_search_blockmax_wand(const GV_FTIndex *idx, FT_TermCursor *cursors,
                                    size_t ncursors, size_t limit,
                                    FT_MinHeap *heap) {
    size_t block_size = idx->config.block_size;
    double avgdl = ft_avgdl(idx);
    for (size_t i = 0; i < ncursors; i++) {
        cursors[i].max_score = ft_list_max_score(cursors[i].pl, cursors[i].idf, avgdl);
    }

    for (;;) {
        ft_cursor_sort(cursors, ncursors);
        while (ncursors > 0 && ft_cursor_exhausted(&cursors[ncursors - 1])) ncursors--;
        if (ncursors == 0) break;

        int full = heap->count >= limit;
        float threshold = full ? ft_heap_threshold(heap) : -1.0f;

        float prefix_ub = 0.0f;
        size_t pivot = 0;
        for (; pivot < ncursors; pivot++) {
            prefix_ub += cursors[pivot].max_score;
            if (prefix_ub > threshold) break;
        }
        if (pivot >= ncursors) break;

        size_t pivot_doc = ft_cursor_doc_id(&cursors[pivot]);
        size_t last = pivot;
        while (last + 1 < ncursors && ft_cursor_doc_id(&cursors[last + 1]) == pivot_doc) last++;

        if (full) {
            float block_ub = 0.0f;
            size_t next = last + 1 < ncursors ? ft_cursor_doc_id(&cursors[last + 1]) : SIZE_MAX;
            for (size_t i = 0; i <= last; i++) {
                size_t block_last;
                block_ub += ft_cursor_block_bound(&cursors[i], pivot_doc, block_size, avgdl, &block_last);
                if (block_last != SIZE_MAX && block_last + 1 < next) next = block_last + 1;
            }
            if (block_ub <= threshold) {
                if (next == SIZE_MAX) break;
                if (next <= pivot_doc) next = pivot_doc + 1;
                for (size_t i = 0; i <= last; i++) ft_cursor_advance_to(&cursors[i], next);
                continue;
            }
        }

        if (ft_cursor_doc_id(&cursors[0]) == pivot_doc) {
            float doc_score = 0.0f;
            for (size_t i = 0; i <= last; i++) {
                const FT_Posting *p = &cursors[i].pl->postings[cursors[i].cursor];
                doc_score += ft_bm25(cursors[i].idf, p->term_freq, p->doc_length, avgdl);
            }
            if (doc_score > 0.0f) ft_minheap_push(heap, pivot_doc, doc_score);
            for (size_t i = 0; i <= last; i++) cursors[i].cursor++;
        } else {
            for (size_t i = 0; i < pivot; i++) ft_cursor_advance_to(&cursors[i], pivot_doc);
        }
    }

    return 0;
}

/** @brief Collect the distinct texts of @p tokens in first-occurrence order into a new array. */
static const char **ft_unique_terms(const FT_TokenList *tokens, size_t *out_count) {
    size_t cap = 16;
    while (cap < tokens->count * 2) cap <<= 1;
    const char **terms = gv_alloc((tokens->count ? tokens->count : 1) * sizeof(*terms));
    const char **seen = gv_calloc(cap, sizeof(*seen));
    if (!terms || !seen) {
        gv_free(terms);
        gv_free(seen);
        return NULL;
    }
    size_t n = 0;
    for (size_t i = 0; i < tokens->count; i++) {
        const char *text = tokens->tokens[i].text;
        size_t h = hash_str(text) & (cap - 1);
        while (seen[h] && strcmp(seen[h], text) != 0) h = (h + 1) & (cap - 1);
        if (seen[h]) continue;
        seen[h] = text;
        terms[n++] = text;
    }
    gv_free(seen);
    *out_count = n;
    return terms;
}

typedef struct {
    size_t doc_id;
    float score;
} FT_DocScore;

/** @brief Exhaustive term-at-a-time BM25 into an open-addressing doc_id -> score table, then top-k via @p heap. */
static int ft_search_naive(const GV_FTIndex *idx, const char **terms, size_t nterms,
                            FT_MinHeap *heap) {
    size_t total_postings = 0;
    for (size_t t = 0; t < nterms; t++) {
        FT_PostingList *pl = ft_find_posting_list(idx, terms[t]);
        if (pl) total_postings += pl->count;
    }
    if (total_postings == 0) return 0;

    size_t cap = 16;
    while (cap < total_postings * 2) cap <<= 1;
    const size_t mask = cap - 1;
    FT_DocScore *tab = gv_alloc(cap * sizeof(FT_DocScore));
    if (!tab) return -1;
    for (size_t i = 0; i < cap; i++) tab[i].doc_id = SIZE_MAX;

    double avgdl = ft_avgdl(idx);
    for (size_t t = 0; t < nterms; t++) {
        FT_PostingList *pl = ft_find_posting_list(idx, terms[t]);
        if (!pl) continue;
        float idf = ft_compute_idf(idx->total_documents, pl->count);

        for (size_t p = 0; p < pl->count; p++) {
            size_t doc_id = pl->postings[p].doc_id;
            float s = ft_bm25(idf, pl->postings[p].term_freq, pl->postings[p].doc_length, avgdl);

            size_t h = doc_id & mask;
            while (tab[h].doc_id != SIZE_MAX && tab[h].doc_id != doc_id) h = (h + 1) & mask;
            if (tab[h].doc_id == SIZE_MAX) {
                tab[h].doc_id = doc_id;
                tab[h].score = s;
            } else {
                tab[h].score += s;
            }
        }
    }

    for (size_t i = 0; i < cap; i++) {
        if (tab[i].doc_id != SIZE_MAX && tab[i].score > 0.0f) {
            ft_minheap_push(heap, tab[i].doc_id, tab[i].score);
        }
    }

    gv_free(tab);
    return 0;
}

int ft_search(const GV_FTIndex *idx, const char *query, size_t limit,
                 GV_FTResult *results) {
    if (!idx || !query || !results || limit == 0) return -1;

    FT_TokenList tokens;
    if (ft_tokenize(query, idx->config.language, idx->config.enable_stemming, &tokens) != 0) {
        return -1;
    }
    if (tokens.count == 0) {
        ft_token_list_free(&tokens);
        return 0;
    }

    size_t unique_count = 0;
    const char **unique_terms = ft_unique_terms(&tokens, &unique_count);
    FT_MinHeap heap;
    ft_heap_init(&heap, limit);
    if (!unique_terms || !heap.entries) {
        gv_free(unique_terms);
        ft_heap_free(&heap);
        ft_token_list_free(&tokens);
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    int rc = 0;
    if (idx->total_documents > 0 && idx->config.use_blockmax_wand) {
        FT_TermCursor *cursors = gv_calloc(unique_count, sizeof(FT_TermCursor));
        size_t ncursors = 0;
        if (cursors) {
            for (size_t i = 0; i < unique_count; i++) {
                FT_PostingList *pl = ft_find_posting_list(idx, unique_terms[i]);
                if (pl && pl->count > 0) {
                    cursors[ncursors].pl = pl;
                    cursors[ncursors].cursor = 0;
                    cursors[ncursors].idf = ft_compute_idf(idx->total_documents, pl->count);
                    ncursors++;
                }
            }

            if (ncursors > 0) {
                ft_search_blockmax_wand(idx, cursors, ncursors, limit, &heap);
            }
            gv_free(cursors);
        } else {
            rc = -1;
        }
    } else if (idx->total_documents > 0) {
        rc = ft_search_naive(idx, unique_terms, unique_count, &heap);
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);

    int count = rc == 0 ? (int)heap.count : -1;
    for (size_t i = rc == 0 ? heap.count : 0; i-- > 0;) {
        results[i].doc_id = heap.entries[0].doc_id;
        results[i].score = heap.entries[0].dist;
        results[i].match_positions = NULL;
        results[i].match_count = 0;
        heap.entries[0] = heap.entries[--heap.count];
        ft_heap_sift_down(heap.entries, heap.count, 0);
    }

    ft_heap_free(&heap);
    gv_free(unique_terms);
    ft_token_list_free(&tokens);
    return count;
}

/**
 * @brief Whether @p postings hold the phrase, term t at start + @p offsets[t] (offsets keep the
 * gaps left by stopwords), returning every match start.
 */
static int ft_check_phrase(FT_Posting *const *postings, const size_t *offsets, size_t nterms,
                            size_t **match_positions_out, size_t *match_count_out) {
    if (nterms == 0) return 0;

    for (size_t i = 0; i < nterms; i++) {
        if (!postings[i] || postings[i]->pos.count == 0) return 0;
    }

    size_t *match_starts = NULL;
    size_t match_cap = 0;
    size_t match_cnt = 0;

    for (size_t p = 0; p < postings[0]->pos.count; p++) {
        size_t start_pos = postings[0]->pos.positions[p];
        int matched = 1;

        for (size_t t = 1; t < nterms; t++) {
            size_t target = start_pos + offsets[t];
            int found = 0;
            for (size_t q = 0; q < postings[t]->pos.count; q++) {
                if (postings[t]->pos.positions[q] == target) {
                    found = 1;
                    break;
                }
                if (postings[t]->pos.positions[q] > target) break;
            }
            if (!found) { matched = 0; break; }
        }

        if (matched) {
            if (match_positions_out) {
                if (match_cnt >= match_cap) {
                    size_t new_cap = match_cap == 0 ? 8 : match_cap * 2;
                    size_t *tmp = gv_realloc(match_starts, new_cap * sizeof(size_t));
                    if (!tmp) { gv_free(match_starts); return 0; }
                    match_starts = tmp;
                    match_cap = new_cap;
                }
                match_starts[match_cnt] = start_pos;
            }
            match_cnt++;
        }
    }

    if (match_cnt > 0) {
        if (match_positions_out) {
            *match_positions_out = match_starts;
            *match_count_out = match_cnt;
        }
        return 1;
    }

    gv_free(match_starts);
    return 0;
}

/** @brief qsort comparator ordering phrase hits by descending score, then ascending doc_id. */
static int ft_result_cmp(const void *a, const void *b) {
    const GV_FTResult *ra = (const GV_FTResult *)a;
    const GV_FTResult *rb = (const GV_FTResult *)b;
    if (ra->score != rb->score) return ra->score < rb->score ? 1 : -1;
    return (ra->doc_id > rb->doc_id) - (ra->doc_id < rb->doc_id);
}

int ft_search_phrase(const GV_FTIndex *idx, const char *phrase, size_t limit,
                        GV_FTResult *results) {
    if (!idx || !phrase || !results || limit == 0) return -1;
    if (!idx->config.enable_phrase_match) return -1;

    FT_TokenList tokens;
    if (ft_tokenize(phrase, idx->config.language, idx->config.enable_stemming, &tokens) != 0) {
        return -1;
    }
    if (tokens.count == 0) {
        ft_token_list_free(&tokens);
        return 0;
    }

    const char *terms[256];
    size_t offsets[256];
    size_t nterms = 0;
    for (size_t i = 0; i < tokens.count && nterms < 256; i++) {
        offsets[nterms] = tokens.tokens[i].position - tokens.tokens[0].position;
        terms[nterms++] = tokens.tokens[i].text;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    FT_PostingList *lists[256];
    FT_PostingList *rarest = NULL;
    for (size_t i = 0; i < nterms; i++) {
        lists[i] = ft_find_posting_list(idx, terms[i]);
        if (!lists[i] || lists[i]->count == 0) {
            pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
            ft_token_list_free(&tokens);
            return 0;
        }
        if (!rarest || lists[i]->count < rarest->count) rarest = lists[i];
    }
    if (!rarest) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        ft_token_list_free(&tokens);
        return 0;
    }

    GV_FTResult *hits = gv_alloc(rarest->count * sizeof(GV_FTResult));
    if (!hits) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        ft_token_list_free(&tokens);
        return -1;
    }

    double avgdl = ft_avgdl(idx);
    size_t hit_count = 0;
    FT_Posting *postings[256];
    for (size_t i = 0; i < rarest->count; i++) {
        size_t doc_id = rarest->postings[i].doc_id;
        for (size_t t = 0; t < nterms; t++) postings[t] = ft_find_posting(lists[t], doc_id);

        size_t *match_pos = NULL;
        size_t match_cnt = 0;
        if (!ft_check_phrase(postings, offsets, nterms, &match_pos, &match_cnt)) continue;

        float score = 0.0f;
        for (size_t t = 0; t < nterms; t++) {
            score += ft_bm25(ft_compute_idf(idx->total_documents, lists[t]->count),
                             postings[t]->term_freq, postings[t]->doc_length, avgdl);
        }
        hits[hit_count].doc_id = doc_id;
        hits[hit_count].score = score;
        hits[hit_count].match_positions = match_pos;
        hits[hit_count].match_count = match_cnt;
        hit_count++;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);

    qsort(hits, hit_count, sizeof(GV_FTResult), ft_result_cmp);
    size_t result_count = hit_count < limit ? hit_count : limit;
    memcpy(results, hits, result_count * sizeof(GV_FTResult));
    ft_free_results(hits + result_count, hit_count - result_count);

    gv_free(hits);
    ft_token_list_free(&tokens);
    return (int)result_count;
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
    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);
    size_t count = idx->total_documents;
    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return count;
}

/** @brief Serialize @p idx (caller holds the read lock); returns 0, or -1 on a write error. */
static int ft_write(const GV_FTIndex *idx, FILE *fp) {
    if (fwrite("GV_FT01", 1, 7, fp) != 7) return -1;

    uint32_t flags = 0;
    if (idx->config.enable_stemming)    flags |= 0x01;
    if (idx->config.enable_phrase_match) flags |= 0x02;
    if (idx->config.use_blockmax_wand)  flags |= 0x04;
    if (write_u32(fp, (uint32_t)idx->config.language) != 0 || write_u32(fp, flags) != 0 ||
        write_u64(fp, (uint64_t)idx->config.block_size) != 0 ||
        write_u64(fp, (uint64_t)idx->total_documents) != 0 ||
        write_u64(fp, (uint64_t)idx->total_terms) != 0 ||
        write_u64(fp, (uint64_t)idx->total_doc_length) != 0) {
        return -1;
    }

    for (size_t i = 0; i < idx->total_documents; i++) {
        if (write_u64(fp, (uint64_t)idx->docs[i].doc_id) != 0 ||
            write_u64(fp, (uint64_t)idx->docs[i].doc_length) != 0) {
            return -1;
        }
    }
    if (write_u64(fp, UINT64_MAX) != 0) return -1;

    for (size_t i = 0; i < idx->terms.cap; i++) {
        if (!idx->terms.slots[i].key) continue;
        const FT_PostingList *pl = idx->terms.slots[i].val;
        if (pl->count == 0) continue;
        uint32_t term_len = (uint32_t)strlen(pl->term);
        if (write_u32(fp, term_len) != 0 ||
            fwrite(pl->term, 1, term_len, fp) != term_len ||
            write_u64(fp, (uint64_t)pl->count) != 0) {
            return -1;
        }
        for (size_t j = 0; j < pl->count; j++) {
            const FT_Posting *p = &pl->postings[j];
            if (write_u64(fp, (uint64_t)p->doc_id) != 0 ||
                write_u64(fp, (uint64_t)p->term_freq) != 0 ||
                write_u64(fp, (uint64_t)p->pos.count) != 0) {
                return -1;
            }
            for (size_t k = 0; k < p->pos.count; k++) {
                if (write_u64(fp, (uint64_t)p->pos.positions[k]) != 0) return -1;
            }
        }
    }
    return write_u32(fp, 0);
}

int ft_save(const GV_FTIndex *idx, const char *path) {
    if (!idx || !path) return -1;

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, path);
    if (!fp) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);
    int ok = ft_write(idx, fp) == 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);

    return gv_atomic_commit(&af, ok);
}

/** @brief Read the body of a saved index into the empty @p idx; returns 0, or -1 on a short or corrupt file. */
static int ft_read(GV_FTIndex *idx, FILE *fp) {
    uint64_t td, tt, tl;
    if (read_u64(fp, &td) != 0 || read_u64(fp, &tt) != 0 || read_u64(fp, &tl) != 0) return -1;

    for (;;) {
        uint64_t did, dl;
        if (read_u64(fp, &did) != 0) return -1;
        if (did == UINT64_MAX) break;
        if (read_u64(fp, &dl) != 0 || did >= SIZE_MAX || ft_find_doc_info(idx, (size_t)did)) return -1;
        FT_DocInfo *di = ft_create_doc_info(idx, (size_t)did);
        if (!di) return -1;
        di->doc_length = (size_t)dl;
        idx->total_doc_length += (size_t)dl;
    }

    for (;;) {
        uint32_t term_len;
        if (read_u32(fp, &term_len) != 0) return -1;
        if (term_len == 0) return 0;
        if (term_len >= FT_MAX_WORD_LEN) return -1;

        char term[FT_MAX_WORD_LEN];
        uint64_t pcount;
        if (fread(term, 1, term_len, fp) != term_len || read_u64(fp, &pcount) != 0) return -1;
        term[term_len] = '\0';
        if (pcount > idx->total_documents || pcount > UINT64_MAX / 24 ||
            !gv_file_has_bytes(fp, pcount * 24)) return -1;

        FT_PostingList *pl = ft_get_or_create_posting_list(idx, term);
        if (!pl || pl->count != 0) return -1;
        if (pcount > pl->capacity) {
            FT_Posting *buf = gv_realloc(pl->postings, (size_t)pcount * sizeof(FT_Posting));
            if (!buf) return -1;
            pl->postings = buf;
            pl->capacity = (size_t)pcount;
        }

        for (uint64_t j = 0; j < pcount; j++) {
            uint64_t did, tf, pcnt;
            if (read_u64(fp, &did) != 0 || read_u64(fp, &tf) != 0 || read_u64(fp, &pcnt) != 0 ||
                pcnt > tf || pcnt > UINT64_MAX / 8 || !gv_file_has_bytes(fp, pcnt * 8)) {
                return -1;
            }
            FT_DocInfo *di = did < SIZE_MAX ? ft_find_doc_info(idx, (size_t)did) : NULL;
            if (!di || pcnt > di->doc_length || ft_find_posting(pl, (size_t)did)) return -1;

            FT_Posting p;
            memset(&p, 0, sizeof(p));
            p.doc_id = (size_t)did;
            p.term_freq = (size_t)tf;
            p.doc_length = di->doc_length;
            if (pcnt > 0) {
                p.pos.positions = gv_alloc((size_t)pcnt * sizeof(size_t));
                if (!p.pos.positions) return -1;
                p.pos.capacity = (size_t)pcnt;
                for (uint64_t k = 0; k < pcnt; k++) {
                    uint64_t pos;
                    if (read_u64(fp, &pos) != 0) {
                        gv_free(p.pos.positions);
                        return -1;
                    }
                    p.pos.positions[p.pos.count++] = (size_t)pos;
                }
            }
            if (ft_link_doc_term(di, pl) != 0) {
                gv_free(p.pos.positions);
                return -1;
            }
            size_t at = ft_posting_lower_bound(pl, p.doc_id);
            memmove(&pl->postings[at + 1], &pl->postings[at], (pl->count - at) * sizeof(FT_Posting));
            pl->postings[at] = p;
            pl->count++;
        }
        if (pl->count == 0) ft_posting_list_drop(idx, pl);
        else ft_block_rebuild(pl, 0, idx->config.block_size);
    }
}

GV_FTIndex *ft_load(const char *path) {
    if (!path) return NULL;

    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    char magic[7];
    uint32_t lang, flags;
    uint64_t bs;
    if (fread(magic, 1, 7, fp) != 7 || memcmp(magic, "GV_FT01", 7) != 0 ||
        read_u32(fp, &lang) != 0 || read_u32(fp, &flags) != 0 || read_u64(fp, &bs) != 0 ||
        lang > GV_LANG_AUTO || bs == 0 || bs > (1u << 20)) {
        fclose(fp);
        return NULL;
    }

    GV_FTConfig config;
    ft_config_init(&config);
    config.language = (GV_FTLanguage)lang;
    config.enable_stemming = (flags & 0x01) ? 1 : 0;
    config.enable_phrase_match = (flags & 0x02) ? 1 : 0;
    config.use_blockmax_wand = (flags & 0x04) ? 1 : 0;
    config.block_size = (size_t)bs;

    GV_FTIndex *idx = ft_create(&config);
    if (idx && ft_read(idx, fp) != 0) {
        ft_destroy(idx);
        idx = NULL;
    }
    fclose(fp);
    return idx;
}
