/**
 * @file tokenizer.c
 * @brief Text tokenization implementation.
 */

#include "multimodal/tokenizer.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <strings.h>
#endif
#include <ctype.h>
#include "core/compat.h"

struct GV_Tokenizer {
    GV_TokenizerConfig config;
};

static const char *const STOPWORDS[] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "you", "your"
};

#define STOPWORDS_COUNT (sizeof(STOPWORDS) / sizeof(STOPWORDS[0]))

static const GV_TokenizerConfig DEFAULT_CONFIG = {
    .type = GV_TOKENIZER_SIMPLE,
    .lowercase = 1,
    .remove_stopwords = 0,
    .min_token_length = 1,
    .max_token_length = 256
};

void tokenizer_config_init(GV_TokenizerConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_Tokenizer *tokenizer_create(const GV_TokenizerConfig *config) {
    GV_Tokenizer *tokenizer = gv_calloc(1, sizeof(GV_Tokenizer));
    if (!tokenizer) return NULL;

    tokenizer->config = config ? *config : DEFAULT_CONFIG;

    return tokenizer;
}

void tokenizer_destroy(GV_Tokenizer *tokenizer) {
    gv_free(tokenizer);
}

static int is_token_char_whitespace(char c) {
    return !isspace((unsigned char)c);
}

static int is_token_char_simple(char c) {
    return isalnum((unsigned char)c);
}

static int token_list_grow(GV_TokenList *list) {
    size_t new_capacity = list->capacity == 0 ? 16 : list->capacity * 2;
    GV_Token *new_tokens = gv_realloc(list->tokens, new_capacity * sizeof(GV_Token));
    if (!new_tokens) return -1;
    list->tokens = new_tokens;
    list->capacity = new_capacity;
    return 0;
}

/** @brief Default stopword predicate for tokenizer_analyze. */
static int default_stopword(void *ctx, const char *word) {
    (void)ctx;
    return is_stopword(word);
}

int tokenizer_analyze(const GV_TokenizerConfig *config, const char *text,
                      size_t text_len, GV_StopwordFn stopword, void *stop_ctx,
                      GV_TokenSink sink, void *sink_ctx) {
    if (!text || !sink) return -1;
    const GV_TokenizerConfig *cfg = config ? config : &DEFAULT_CONFIG;
    if (text_len == 0) text_len = strlen(text);
    if ((cfg->remove_stopwords || cfg->type == GV_TOKENIZER_STANDARD) && !stopword)
        stopword = default_stopword;

    int (*is_token_char)(char) = cfg->type == GV_TOKENIZER_WHITESPACE
                                     ? is_token_char_whitespace
                                     : is_token_char_simple;

    char stack_buf[256];
    char *heap_buf = NULL;
    size_t heap_cap = 0;
    size_t position = 0;
    size_t i = 0;
    int rc = 0;

    while (i < text_len) {
        while (i < text_len && !is_token_char(text[i])) i++;
        if (i >= text_len) break;
        size_t start = i;
        while (i < text_len && is_token_char(text[i])) i++;
        size_t len = i - start;

        if (len >= cfg->min_token_length && len <= cfg->max_token_length) {
            char *word = stack_buf;
            if (len >= sizeof(stack_buf)) {
                if (len >= heap_cap) {
                    char *nb = gv_realloc(heap_buf, len + 1);
                    if (!nb) { rc = -1; break; }
                    heap_buf = nb;
                    heap_cap = len + 1;
                }
                word = heap_buf;
            }
            if (cfg->lowercase) {
                for (size_t j = 0; j < len; j++)
                    word[j] = (char)tolower((unsigned char)text[start + j]);
            } else {
                memcpy(word, text + start, len);
            }
            word[len] = '\0';

            if (!(stopword && stopword(stop_ctx, word)) &&
                sink(sink_ctx, word, len, position, start, i) != 0) {
                rc = -1;
                break;
            }
        }
        position++;
    }
    gv_free(heap_buf);
    return rc;
}

/** @brief tokenizer_analyze sink that appends to a GV_TokenList. */
static int list_sink(void *ctx, const char *word, size_t len, size_t position,
                     size_t offset_start, size_t offset_end) {
    GV_TokenList *list = (GV_TokenList *)ctx;
    if (list->count >= list->capacity && token_list_grow(list) != 0) return -1;
    char *text = gv_alloc(len + 1);
    if (!text) return -1;
    memcpy(text, word, len + 1);
    GV_Token *token = &list->tokens[list->count++];
    token->text = text;
    token->position = position;
    token->offset_start = offset_start;
    token->offset_end = offset_end;
    return 0;
}

int tokenizer_tokenize(GV_Tokenizer *tokenizer, const char *text,
                          size_t text_len, GV_TokenList *result) {
    if (!tokenizer || !text || !result) return -1;
    memset(result, 0, sizeof(*result));
    if (tokenizer_analyze(&tokenizer->config, text, text_len, NULL, NULL,
                          list_sink, result) != 0) {
        token_list_free(result);
        return -1;
    }
    return 0;
}

void token_list_free(GV_TokenList *list) {
    if (!list) return;

    for (size_t i = 0; i < list->count; i++) {
        gv_free(list->tokens[i].text);
    }
    gv_free(list->tokens);
    memset(list, 0, sizeof(*list));
}

int tokenize_simple(const char *text, GV_TokenList *result) {
    GV_Tokenizer *tokenizer = tokenizer_create(NULL);
    if (!tokenizer) return -1;

    int ret = tokenizer_tokenize(tokenizer, text, 0, result);
    tokenizer_destroy(tokenizer);

    return ret;
}

int token_list_unique(const GV_TokenList *list, char ***unique_tokens, size_t *unique_count) {
    if (!list || !unique_tokens || !unique_count) return -1;

    if (list->count == 0) {
        *unique_tokens = NULL;
        *unique_count = 0;
        return 0;
    }

    size_t cap = 16;
    while (cap < list->count * 2) cap <<= 1;
    char **tokens = gv_alloc(list->count * sizeof(char *));
    char **seen = gv_calloc(cap, sizeof(char *));
    if (!tokens || !seen) {
        gv_free(tokens);
        gv_free(seen);
        return -1;
    }

    size_t count = 0;

    for (size_t i = 0; i < list->count; i++) {
        const char *text = list->tokens[i].text;
        size_t h = hash_str(text) & (cap - 1);
        while (seen[h] && strcmp(seen[h], text) != 0) h = (h + 1) & (cap - 1);
        if (seen[h]) continue;

        tokens[count] = gv_dup_cstr(text);
        if (!tokens[count]) {
            gv_free(seen);
            unique_tokens_free(tokens, count);
            return -1;
        }
        seen[h] = tokens[count];
        count++;
    }
    gv_free(seen);

    if (count < list->count) {
        char **shrunk = gv_realloc(tokens, count * sizeof(char *));
        if (shrunk) tokens = shrunk;
    }

    *unique_tokens = tokens;
    *unique_count = count;
    return 0;
}

void unique_tokens_free(char **tokens, size_t count) {
    if (!tokens) return;
    for (size_t i = 0; i < count; i++) {
        gv_free(tokens[i]);
    }
    gv_free(tokens);
}

/** @brief bsearch comparator matching a word case-insensitively against a stopword entry. */
static int stopword_cmp(const void *key, const void *entry) {
    return strcasecmp((const char *)key, *(const char *const *)entry);
}

int is_stopword(const char *word) {
    if (!word) return 0;
    return bsearch(word, STOPWORDS, STOPWORDS_COUNT, sizeof(STOPWORDS[0]), stopword_cmp) != NULL;
}
