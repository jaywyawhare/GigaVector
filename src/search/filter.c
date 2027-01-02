#include <ctype.h>
#include "core/memory.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "search/filter.h"
#include "core/compat.h"
#include "schema/metadata.h"
#include "core/arena.h"
#include "core/id_bitmap.h"
#include "core/numfmt.h"
#include "multimodal/metadata_index.h"
#include "storage/soa_storage.h"

#define GV_FILTER_MAX_CONJ 16

#define GV_FILTER_ARENA_BYTES (2u * 1024u)
#define GV_FILTER_MAX_DEPTH 64
#define GV_FILTER_MAX_NODES 4096
#define GV_FILTER_MAX_KEYS 16
#define GV_FILTER_SAMPLE 32u              /**< Rows read to guess how many a filter keeps. */
#define GV_FILTER_LIVE_ROWS_PER_VALUE 512u /**< Rows a complement passes over in the time one index value takes. */

#define GV_FILTER_RAD (3.14159265358979323846 / 180.0) /**< Radians per degree. */

typedef enum {
    GV_FILTER_NODE_COMPARISON,
    GV_FILTER_NODE_AND,
    GV_FILTER_NODE_OR,
    GV_FILTER_NODE_NOT
} GV_FilterNodeType;

typedef enum {
    GV_FILTER_OP_EQ,
    GV_FILTER_OP_NE,
    GV_FILTER_OP_LT,
    GV_FILTER_OP_LE,
    GV_FILTER_OP_GT,
    GV_FILTER_OP_GE,
    GV_FILTER_OP_CONTAINS,
    GV_FILTER_OP_PREFIX,
    GV_FILTER_OP_IN,
    GV_FILTER_OP_BETWEEN,
    GV_FILTER_OP_GEORADIUS,
    GV_FILTER_OP_GEOBBOX,
    GV_FILTER_OP_ISNULL,
    GV_FILTER_OP_ISNOTNULL
} GV_FilterOp;

struct GV_FilterNode {
    GV_FilterNodeType type;
    struct GV_FilterNode *left;
    struct GV_FilterNode *right;
    struct GV_FilterNode *child;
    char *key;
    char *value;
    double numeric_value;
    double numeric_value2;
    double numeric_value3;
    double numeric_value4;
    char **values;
    double *num_values;
    size_t n_values;
    int is_numeric;
    int key_slot;
    GV_FilterOp op;
};
typedef struct GV_FilterNode GV_FilterNode;

struct GV_Filter {
    GV_FilterNode *root;
    GV_Arena arena;
    const char *keys[GV_FILTER_MAX_KEYS];
    size_t n_keys;
};

typedef struct {
    const char *input;
    size_t pos;
} GV_FilterLexer;

/** Tokens; TOK_EQ up to TOK_PREFIX are in the order of GV_FilterOp. */
typedef enum {
    TOK_EOF,
    TOK_IDENT,
    TOK_NUMBER,
    TOK_STRING,
    TOK_AND,
    TOK_OR,
    TOK_NOT,
    TOK_EQ,
    TOK_NE,
    TOK_LT,
    TOK_LE,
    TOK_GT,
    TOK_GE,
    TOK_CONTAINS,
    TOK_PREFIX,
    TOK_LPAREN,
    TOK_RPAREN,
    TOK_IN,
    TOK_BETWEEN,
    TOK_GEORADIUS,
    TOK_GEOBBOX,
    TOK_IS,
    TOK_NULL,
    TOK_LBRACK,
    TOK_RBRACK,
    TOK_COMMA,
    TOK_ERROR
} GV_FilterTokenType;

typedef struct {
    GV_FilterTokenType type;
    char *text;
} GV_FilterToken;

static const struct {
    const char *word;
    GV_FilterTokenType type;
} FILTER_KEYWORDS[] = {
    {"AND", TOK_AND}, {"OR", TOK_OR}, {"NOT", TOK_NOT}, {"CONTAINS", TOK_CONTAINS}, {"PREFIX", TOK_PREFIX},
    {"IN", TOK_IN}, {"BETWEEN", TOK_BETWEEN}, {"GEORADIUS", TOK_GEORADIUS}, {"GEOBBOX", TOK_GEOBBOX},
    {"IS", TOK_IS}, {"NULL", TOK_NULL},
};

/** Operators and punctuation; one that starts with another comes first. */
static const struct {
    const char *text;
    GV_FilterTokenType type;
} FILTER_SYMBOLS[] = {
    {"==", TOK_EQ}, {"!=", TOK_NE}, {"<=", TOK_LE}, {">=", TOK_GE}, {"<", TOK_LT}, {">", TOK_GT},
    {"(", TOK_LPAREN}, {")", TOK_RPAREN}, {"[", TOK_LBRACK}, {"]", TOK_RBRACK}, {",", TOK_COMMA},
};

#define FILTER_LEN(a) (sizeof(a) / sizeof((a)[0]))

/** @brief Length of the number literal -?digits[.digits][e[+-]digits] at @p s, 0 if malformed or run into an identifier. */
static size_t filter_lex_number_len(const char *s) {
    size_t i = 0, digits = 0;
    if (s[i] == '-') i++;
    while (isdigit((unsigned char)s[i])) { i++; digits++; }
    if (s[i] == '.') {
        i++;
        while (isdigit((unsigned char)s[i])) { i++; digits++; }
    }
    if (digits == 0) return 0;
    if (s[i] == 'e' || s[i] == 'E') {
        size_t j = i + 1;
        if (s[j] == '+' || s[j] == '-') j++;
        if (!isdigit((unsigned char)s[j])) return 0;
        while (isdigit((unsigned char)s[j])) j++;
        i = j;
    }
    if (isalnum((unsigned char)s[i]) || s[i] == '_' || s[i] == '.') return 0;
    return i;
}

/** @brief Parse a TOK_NUMBER token fully into a finite double; -1 for any other token or a partial/overflowing parse. */
static int filter_tok_number(const GV_FilterToken *t, double *out) {
    if (t->type != TOK_NUMBER || t->text == NULL) return -1;
    char *end = NULL;
    double v = gv_strtod_c(t->text, &end);
    if (end == t->text || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

typedef struct {
    GV_FilterLexer lexer;
    GV_FilterToken current;
    GV_Arena *arena;
    int depth;
    size_t nodes;
} GV_FilterParser;

static char *filter_alloc_text(GV_Arena *arena, const char *src, size_t len) {
    char *text = (char *)gv_arena_alloc(arena, len + 1, 1);
    if (!text) {
        return NULL;
    }
    memcpy(text, src, len);
    text[len] = '\0';
    return text;
}

static GV_FilterToken filter_lexer_next(GV_Arena *arena, GV_FilterLexer *lx) {
    GV_FilterToken tok = {TOK_ERROR, NULL};

    lx->pos += strspn(lx->input + lx->pos, " \t\n\r");
    char c = lx->input[lx->pos];
    if (c == '\0') {
        tok.type = TOK_EOF;
        return tok;
    }

    if (isalpha((unsigned char)c) || c == '_') {
        size_t start = lx->pos;
        lx->pos++;
        while (isalnum((unsigned char)lx->input[lx->pos]) || lx->input[lx->pos] == '_' ||
               lx->input[lx->pos] == '.') {
            lx->pos++;
        }
        tok.text = filter_alloc_text(arena, lx->input + start, lx->pos - start);
        if (!tok.text) return tok;
        tok.type = TOK_IDENT;
        for (size_t i = 0; i < FILTER_LEN(FILTER_KEYWORDS); i++) {
            if (strcasecmp(tok.text, FILTER_KEYWORDS[i].word) == 0) tok.type = FILTER_KEYWORDS[i].type;
        }
        return tok;
    }

    if (c == '"' || c == '\'') {
        char quote = c;
        lx->pos++;
        size_t start = lx->pos;
        while (lx->input[lx->pos] != '\0' && lx->input[lx->pos] != quote) {
            if (lx->input[lx->pos] == '\\' && lx->input[lx->pos + 1] != '\0') {
                lx->pos += 2;
            } else {
                lx->pos++;
            }
        }
        if (lx->input[lx->pos] != quote) return tok;
        size_t len = lx->pos - start;
        char *text = filter_alloc_text(arena, lx->input + start, len);
        if (!text) return tok;
        size_t w = 0;
        for (size_t r = 0; r < len; r++) {
            if (text[r] == '\\' && r + 1 < len &&
                (text[r + 1] == '\\' || text[r + 1] == '"' || text[r + 1] == '\'')) {
                r++;
            }
            text[w++] = text[r];
        }
        text[w] = '\0';
        lx->pos++;

        tok.type = TOK_STRING;
        tok.text = text;
        return tok;
    }

    if (c == '-' || c == '.' || isdigit((unsigned char)c)) {
        size_t len = filter_lex_number_len(lx->input + lx->pos);
        if (len == 0) return tok;
        tok.text = filter_alloc_text(arena, lx->input + lx->pos, len);
        if (tok.text) tok.type = TOK_NUMBER;
        lx->pos += len;
        return tok;
    }

    for (size_t i = 0; i < FILTER_LEN(FILTER_SYMBOLS); i++) {
        size_t len = strlen(FILTER_SYMBOLS[i].text);
        if (strncmp(lx->input + lx->pos, FILTER_SYMBOLS[i].text, len) != 0) continue;
        lx->pos += len;
        tok.type = FILTER_SYMBOLS[i].type;
        break;
    }
    return tok;
}

static void filter_parser_advance(GV_FilterParser *p) {
    p->current = filter_lexer_next(p->arena, &p->lexer);
}

static GV_FilterNode *filter_node_new(GV_FilterParser *p, GV_FilterNodeType type) {
    if (++p->nodes > GV_FILTER_MAX_NODES) return NULL;
    GV_FilterNode *n = (GV_FilterNode *)gv_arena_calloc(p->arena, 1, sizeof(GV_FilterNode));
    if (!n) return NULL;
    n->type = type;
    return n;
}

/** @brief New comparison node of @p op on @p key. */
static GV_FilterNode *filter_cmp_new(GV_FilterParser *p, char *key, GV_FilterOp op) {
    GV_FilterNode *n = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
    if (!n) return NULL;
    n->key = key;
    n->op = op;
    return n;
}

/** @brief Read @p n comma-separated numbers and step past them; -1 on any other token. */
static int filter_parse_numbers(GV_FilterParser *p, double *nums, int n) {
    for (int i = 0; i < n; i++) {
        if (i > 0) {
            if (p->current.type != TOK_COMMA) return -1;
            filter_parser_advance(p);
        }
        if (filter_tok_number(&p->current, &nums[i]) != 0) return -1;
        filter_parser_advance(p);
    }
    return 0;
}

static GV_FilterNode *filter_parse_expr(GV_FilterParser *p);

static GV_FilterNode *filter_parse_primary(GV_FilterParser *p) {
    if (p->current.type == TOK_LPAREN) {
        if (++p->depth > GV_FILTER_MAX_DEPTH) return NULL;
        filter_parser_advance(p);
        GV_FilterNode *node = filter_parse_expr(p);
        p->depth--;
        if (!node) return NULL;
        if (p->current.type != TOK_RPAREN) {
            return NULL;
        }
        filter_parser_advance(p);
        return node;
    }

    if (p->current.type != TOK_IDENT) {
        return NULL;
    }
    char *key = p->current.text;
    filter_parser_advance(p);

    if (p->current.type == TOK_IN) {
        filter_parser_advance(p);
        if (p->current.type != TOK_LBRACK) return NULL;
        filter_parser_advance(p);
        char *tmp[256];
        size_t nv = 0;
        while (p->current.type != TOK_RBRACK) {
            if (p->current.type != TOK_STRING && p->current.type != TOK_NUMBER &&
                p->current.type != TOK_IDENT) return NULL;
            if (nv >= 256) return NULL;
            tmp[nv++] = p->current.text;
            filter_parser_advance(p);
            if (p->current.type == TOK_COMMA) { filter_parser_advance(p); continue; }
            if (p->current.type != TOK_RBRACK) return NULL;
        }
        filter_parser_advance(p);
        GV_FilterNode *node = filter_cmp_new(p, key, GV_FILTER_OP_IN);
        if (!node) return NULL;
        node->n_values = nv;
        node->values = (char **)gv_arena_alloc(p->arena,
                              (nv ? nv : 1) * sizeof(char *), sizeof(char *));
        node->num_values = (double *)gv_arena_alloc(p->arena,
                              (nv ? nv : 1) * sizeof(double), sizeof(double));
        if (!node->values || !node->num_values) return NULL;
        for (size_t i = 0; i < nv; i++) {
            char *end = NULL;
            node->values[i] = tmp[i];
            node->num_values[i] = gv_strtod_c(tmp[i], &end);
            if (end == tmp[i] || *end != '\0') node->num_values[i] = NAN;
        }
        return node;
    }

    if (p->current.type == TOK_BETWEEN) {
        filter_parser_advance(p);
        double lo, hi;
        if (filter_tok_number(&p->current, &lo) != 0) return NULL;
        filter_parser_advance(p);
        if (p->current.type != TOK_AND) return NULL;
        filter_parser_advance(p);
        if (filter_tok_number(&p->current, &hi) != 0) return NULL;
        filter_parser_advance(p);
        GV_FilterNode *node = filter_cmp_new(p, key, GV_FILTER_OP_BETWEEN);
        if (!node) return NULL;
        node->numeric_value = lo;
        node->numeric_value2 = hi;
        node->is_numeric = 1;
        return node;
    }

    if (p->current.type == TOK_GEORADIUS) {
        filter_parser_advance(p);
        double nums[3];
        if (filter_parse_numbers(p, nums, 3) != 0) return NULL;
        if (nums[2] < 0) return NULL;
        GV_FilterNode *node = filter_cmp_new(p, key, GV_FILTER_OP_GEORADIUS);
        if (!node) return NULL;
        node->numeric_value = nums[0];
        node->numeric_value2 = nums[1];
        node->numeric_value3 = nums[2];
        node->numeric_value4 = cos(nums[0] * GV_FILTER_RAD);
        node->is_numeric = 1;
        return node;
    }

    if (p->current.type == TOK_GEOBBOX) {
        filter_parser_advance(p);
        double nums[4];
        if (filter_parse_numbers(p, nums, 4) != 0) return NULL;
        if (nums[0] > nums[2] || nums[1] > nums[3]) return NULL;
        GV_FilterNode *node = filter_cmp_new(p, key, GV_FILTER_OP_GEOBBOX);
        if (!node) return NULL;
        node->numeric_value = nums[0];
        node->numeric_value2 = nums[1];
        node->numeric_value3 = nums[2];
        node->numeric_value4 = nums[3];
        node->is_numeric = 1;
        return node;
    }

    if (p->current.type == TOK_IS) {
        filter_parser_advance(p);
        int negate = 0;
        if (p->current.type == TOK_NOT) { negate = 1; filter_parser_advance(p); }
        if (p->current.type != TOK_NULL) return NULL;
        filter_parser_advance(p);
        return filter_cmp_new(p, key, negate ? GV_FILTER_OP_ISNOTNULL : GV_FILTER_OP_ISNULL);
    }

    GV_FilterTokenType optype = p->current.type;
    if (optype < TOK_EQ || optype > TOK_PREFIX) return NULL;
    filter_parser_advance(p);
    GV_FilterToken val = p->current;
    int numeric = val.type == TOK_NUMBER && optype < TOK_CONTAINS;
    double num = 0.0;
    if (numeric ? filter_tok_number(&val, &num) != 0 : val.type != TOK_STRING && val.type != TOK_IDENT) return NULL;
    filter_parser_advance(p);

    GV_FilterNode *node = filter_cmp_new(p, key, (GV_FilterOp)(optype - TOK_EQ));
    if (!node) return NULL;
    node->value = val.text;
    node->numeric_value = num;
    node->is_numeric = numeric;
    return node;
}

static GV_FilterNode *filter_parse_not(GV_FilterParser *p) {
    if (p->current.type == TOK_NOT) {
        if (++p->depth > GV_FILTER_MAX_DEPTH) return NULL;
        filter_parser_advance(p);
        GV_FilterNode *child = filter_parse_not(p);
        p->depth--;
        if (!child) return NULL;
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_NOT);
        if (!node) {
            return NULL;
        }
        node->child = child;
        return node;
    }
    return filter_parse_primary(p);
}

/** @brief Left-associative run of @p operand separated by @p sep, joined by nodes of @p type. */
static GV_FilterNode *filter_parse_chain(GV_FilterParser *p, GV_FilterTokenType sep, GV_FilterNodeType type,
                                         GV_FilterNode *(*operand)(GV_FilterParser *)) {
    GV_FilterNode *left = operand(p);
    while (left && p->current.type == sep) {
        filter_parser_advance(p);
        GV_FilterNode *right = operand(p);
        GV_FilterNode *node = right ? filter_node_new(p, type) : NULL;
        if (!node) return NULL;
        node->left = left;
        node->right = right;
        left = node;
    }
    return left;
}

static GV_FilterNode *filter_parse_and(GV_FilterParser *p) {
    return filter_parse_chain(p, TOK_AND, GV_FILTER_NODE_AND, filter_parse_not);
}

static GV_FilterNode *filter_parse_expr(GV_FilterParser *p) {
    return filter_parse_chain(p, TOK_OR, GV_FILTER_NODE_OR, filter_parse_and);
}

/** @brief Assign every comparison node a per-filter key slot so evaluation resolves each key once. */
static void filter_intern_keys(GV_Filter *filter, GV_FilterNode *node) {
    if (!node) return;
    if (node->type == GV_FILTER_NODE_COMPARISON) {
        node->key_slot = -1;
        for (size_t i = 0; i < filter->n_keys; i++) {
            if (strcmp(filter->keys[i], node->key) == 0) { node->key_slot = (int)i; return; }
        }
        if (filter->n_keys < GV_FILTER_MAX_KEYS) {
            filter->keys[filter->n_keys] = node->key;
            node->key_slot = (int)filter->n_keys++;
        }
        return;
    }
    filter_intern_keys(filter, node->left);
    filter_intern_keys(filter, node->right);
    filter_intern_keys(filter, node->child);
}

GV_Filter *filter_parse(const char *expr) {
    if (expr == NULL) {
        return NULL;
    }

    GV_Filter *filter = (GV_Filter *)gv_calloc(1, sizeof(GV_Filter));
    if (!filter) {
        return NULL;
    }
    if (gv_arena_init(&filter->arena, GV_FILTER_ARENA_BYTES) != 0) {
        gv_free(filter);
        return NULL;
    }

    GV_FilterParser parser = {.lexer = {.input = expr}, .arena = &filter->arena};
    filter_parser_advance(&parser);
    filter->root = filter_parse_expr(&parser);
    if (!filter->root || parser.current.type != TOK_EOF) {
        filter_destroy(filter);
        return NULL;
    }
    filter_intern_keys(filter, filter->root);
    return filter;
}

typedef struct {
    const char *val;
    double num;
    unsigned char parsed;
    unsigned char has_num;
    unsigned char full_num;
} GV_FilterValue;

typedef struct {
    const GV_Metadata *meta;
    GV_FilterValue slots[GV_FILTER_MAX_KEYS];
    unsigned char resolved[GV_FILTER_MAX_KEYS];
} GV_FilterEvalCtx;

static void filter_value_parse(GV_FilterValue *fv) {
    if (fv->parsed) return;
    fv->parsed = 1;
    if (!fv->val) return;
    char *end = NULL;
    fv->num = gv_strtod_c(fv->val, &end);
    fv->has_num = end != fv->val;
    fv->full_num = fv->has_num && *end == '\0';
}

/** @brief Parse "lat,lon"; 0 on success. */
static int filter_parse_latlon(const char *v, double *lat, double *lon) {
    char *e1 = NULL;
    *lat = gv_strtod_c(v, &e1);
    if (e1 == v || *e1 != ',') return -1;
    char *e2 = NULL;
    *lon = gv_strtod_c(e1 + 1, &e2);
    return e2 == e1 + 1 ? -1 : 0;
}

/** @brief Apply comparison @p node to a present value; shared by row evaluation and index-side bitmap building. */
static int filter_compare(const GV_FilterNode *node, GV_FilterValue *fv) {
    const char *meta_val = fv->val;
    switch (node->op) {
    case GV_FILTER_OP_ISNULL:
        return meta_val[0] == '\0';
    case GV_FILTER_OP_ISNOTNULL:
        return meta_val[0] != '\0';
    case GV_FILTER_OP_IN:
        filter_value_parse(fv);
        for (size_t i = 0; i < node->n_values; i++) {
            if (strcmp(meta_val, node->values[i]) == 0) return 1;
            if (fv->full_num && fv->num == node->num_values[i]) return 1;
        }
        return 0;
    case GV_FILTER_OP_BETWEEN:
        filter_value_parse(fv);
        if (!fv->has_num) return 0;
        return fv->num >= node->numeric_value && fv->num <= node->numeric_value2;
    case GV_FILTER_OP_GEORADIUS: {
        double lat, lon;
        if (filter_parse_latlon(meta_val, &lat, &lon) != 0) return 0;
        const double R = 6371000.0;
        double dlat = (lat - node->numeric_value) * GV_FILTER_RAD;
        double dlon = (lon - node->numeric_value2) * GV_FILTER_RAD;
        double a = sin(dlat / 2) * sin(dlat / 2) +
                   node->numeric_value4 * cos(lat * GV_FILTER_RAD) * sin(dlon / 2) * sin(dlon / 2);
        double dist = 2.0 * R * atan2(sqrt(a), sqrt(1.0 - a));
        return dist <= node->numeric_value3;
    }
    case GV_FILTER_OP_GEOBBOX: {
        double lat, lon;
        if (filter_parse_latlon(meta_val, &lat, &lon) != 0) return 0;
        return lat >= node->numeric_value && lat <= node->numeric_value3 &&
               lon >= node->numeric_value2 && lon <= node->numeric_value4;
    }
    case GV_FILTER_OP_CONTAINS:
        return node->value ? strstr(meta_val, node->value) != NULL : 0;
    case GV_FILTER_OP_PREFIX:
        return node->value ? strncmp(meta_val, node->value, strlen(node->value)) == 0 : 0;
    default:
        break;
    }
    if (node->is_numeric) {
        filter_value_parse(fv);
        if (!fv->has_num) return 0;
        double v = fv->num, ref = node->numeric_value;
        switch (node->op) {
        case GV_FILTER_OP_EQ: return v == ref;
        case GV_FILTER_OP_NE: return v != ref;
        case GV_FILTER_OP_LT: return v < ref;
        case GV_FILTER_OP_LE: return v <= ref;
        case GV_FILTER_OP_GT: return v > ref;
        case GV_FILTER_OP_GE: return v >= ref;
        default: return 0;
        }
    }
    if (!node->value) return 0;
    int cmp = strcmp(meta_val, node->value);
    if (node->op == GV_FILTER_OP_EQ) return cmp == 0;
    if (node->op == GV_FILTER_OP_NE) return cmp != 0;
    return 0;
}

/** @brief Resolve (once per evaluation) the value of a comparison node's key. */
static GV_FilterValue *filter_ctx_value(GV_FilterEvalCtx *ctx, const GV_FilterNode *node,
                                        GV_FilterValue *scratch) {
    int slot = node->key_slot;
    if (slot < 0) {
        memset(scratch, 0, sizeof(*scratch));
        scratch->val = metadata_find(ctx->meta, node->key);
        return scratch;
    }
    if (!ctx->resolved[slot]) {
        ctx->resolved[slot] = 1;
        memset(&ctx->slots[slot], 0, sizeof(ctx->slots[slot]));
        ctx->slots[slot].val = metadata_find(ctx->meta, node->key);
    }
    return &ctx->slots[slot];
}

static int filter_eval_node(const GV_FilterNode *node, GV_FilterEvalCtx *ctx) {
    if (!node) return -1;
    switch (node->type) {
    case GV_FILTER_NODE_AND: {
        int l = filter_eval_node(node->left, ctx);
        if (l <= 0) return l;
        int r = filter_eval_node(node->right, ctx);
        if (r < 0) return r;
        return l && r;
    }
    case GV_FILTER_NODE_OR: {
        int l = filter_eval_node(node->left, ctx);
        if (l < 0) return l;
        if (l == 1) return 1;
        int r = filter_eval_node(node->right, ctx);
        if (r < 0) return r;
        return r ? 1 : 0;
    }
    case GV_FILTER_NODE_NOT: {
        int v = filter_eval_node(node->child, ctx);
        if (v < 0) return v;
        return v ? 0 : 1;
    }
    case GV_FILTER_NODE_COMPARISON: {
        GV_FilterValue scratch;
        GV_FilterValue *fv = filter_ctx_value(ctx, node, &scratch);
        if (!fv->val) return node->op == GV_FILTER_OP_ISNULL ? 1 : 0;
        return filter_compare(node, fv) ? 1 : 0;
    }
    default:
        return -1;
    }
}

int filter_eval_metadata(const GV_Filter *filter, const GV_Metadata *metadata) {
    if (!filter || !filter->root) return -1;
    GV_FilterEvalCtx ctx;
    ctx.meta = metadata;
    memset(ctx.resolved, 0, sizeof(ctx.resolved));
    return filter_eval_node(filter->root, &ctx);
}

int filter_eval(const GV_Filter *filter, const GV_Vector *vector) {
    if (!filter || !filter->root || !vector) {
        return -1;
    }
    return filter_eval_metadata(filter, vector->metadata);
}

typedef struct {
    const GV_FilterNode *node;
    GV_IdBits out;
    int failed;
} GV_FilterBitmapScan;

/** @brief Union the posting of every indexed value of the node's key that satisfies the comparison. */
static int filter_bitmap_visit(const GV_MetadataIndexValue *value, const GV_IdBitmap *ids,
                               void *ctx) {
    GV_FilterBitmapScan *scan = (GV_FilterBitmapScan *)ctx;
    GV_FilterValue fv = {.val = value->value, .num = value->num, .parsed = 1,
                         .has_num = value->has_num != 0, .full_num = value->full_num != 0};
    if (filter_compare(scan->node, &fv) && gv_id_bits_or(&scan->out, ids) != 0) {
        scan->failed = 1;
        return 1;
    }
    return 0;
}

/** Where filter bitmaps come from; without @c rows every condition is read from the index. */
typedef struct {
    const GV_MetadataIndex *mi;
    const GV_SoAStorage *rows;
    int search;                /**< The caller evaluates rows itself, so a negative condition that keeps many rows needs no bitmap. */
} GV_FilterSource;

/** One side of an AND chain; intervals of the same key are joined into one. */
typedef struct {
    const GV_FilterNode *node;
    double lo, hi;
    int open, ranged;
    size_t work;               /**< Index values that finding its rows reads. */
} GV_FilterConj;

/** @brief Numeric interval that comparison @p node accepts; 0 when it is not one. */
static int filter_node_interval(const GV_FilterNode *node, GV_FilterConj *out) {
    double v = node->numeric_value;
    *out = (GV_FilterConj){ .node = node, .lo = -INFINITY, .hi = INFINITY };
    if (node->type != GV_FILTER_NODE_COMPARISON || (node->op != GV_FILTER_OP_BETWEEN && !node->is_numeric)) return 0;
    switch (node->op) {
    case GV_FILTER_OP_EQ: out->lo = out->hi = v; break;
    case GV_FILTER_OP_LT: out->hi = v; out->open = 2; break;
    case GV_FILTER_OP_LE: out->hi = v; break;
    case GV_FILTER_OP_GT: out->lo = v; out->open = 1; break;
    case GV_FILTER_OP_GE: out->lo = v; break;
    case GV_FILTER_OP_BETWEEN: out->lo = v; out->hi = node->numeric_value2; break;
    default: return 0;
    }
    out->ranged = 1;
    return 1;
}

/** @brief Gather the ids of an IN list; 1 when done, 0 when @p node is not one, -1 on OOM. */
static int filter_node_list(const GV_FilterNode *node, const GV_MetadataIndex *mi, GV_IdBits *out) {
    if (node->op != GV_FILTER_OP_IN) return 0;
    for (size_t i = 0; i < node->n_values; i++) {
        if (gv_id_bits_or(out, metadata_index_query_bitmap(mi, node->key, node->values[i])) != 0 ||
            metadata_index_range(mi, node->key, node->num_values[i], node->num_values[i], 4, out) != 0) return -1;
    }
    return 1;
}

/** @brief Gather the rows whose value is not the one @p node names, or not empty; 1 when done, 0 when @p node asks for something else or every value has to be read, -1 on OOM. */
static int filter_node_others(const GV_FilterNode *node, const GV_MetadataIndex *mi, GV_IdBits *out) {
    if (node->op == GV_FILTER_OP_NE && node->is_numeric) {
        if (metadata_index_nan_values(mi, node->key) > 0) return 0;
        return metadata_index_range(mi, node->key, -INFINITY, node->numeric_value, 2, out) != 0 ||
               metadata_index_range(mi, node->key, node->numeric_value, INFINITY, 1, out) != 0 ? -1 : 1;
    }
    if (node->op != GV_FILTER_OP_ISNOTNULL && (node->op != GV_FILTER_OP_NE || !node->value)) return 0;
    const GV_IdBits *present = metadata_index_present(mi, node->key);
    if (!present) return 0;
    if (gv_id_bits_or_diff(out, present, NULL) != 0) return -1;
    gv_id_bits_clear(out, metadata_index_query_bitmap(mi, node->key, node->op == GV_FILTER_OP_NE ? node->value : ""));
    return 1;
}

static GV_IdBitmap *filter_node_bitmap(const GV_FilterNode *node, const GV_FilterSource *src, int *exact);

/** @brief Rows in the interval of @p c. */
static GV_IdBitmap *filter_conj_range(const GV_FilterConj *c, const GV_FilterSource *src) {
    GV_IdBits ids = { 0 };
    int rc = metadata_index_range(src->mi, c->node->key, c->lo, c->hi, c->open, &ids);
    return gv_id_bits_finish(&ids, rc == 0);
}

/** @brief Index values read to find the rows of @p node, SIZE_MAX when the index cannot. */
static size_t filter_node_work(const GV_FilterNode *node, const GV_FilterSource *src) {
    const GV_MetadataIndex *mi = src->mi;
    GV_FilterConj c;
    if (node->type == GV_FILTER_NODE_NOT || (node->type == GV_FILTER_NODE_COMPARISON && node->op == GV_FILTER_OP_ISNULL)) {
        size_t w = !src->rows ? SIZE_MAX : node->child ? filter_node_work(node->child, src) : metadata_index_present_values(mi, node->key);
        return w == SIZE_MAX ? w : w + src->rows->count / GV_FILTER_LIVE_ROWS_PER_VALUE;
    }
    if (node->type != GV_FILTER_NODE_COMPARISON) {
        size_t l = filter_node_work(node->left, src), r = filter_node_work(node->right, src);
        if (node->type == GV_FILTER_NODE_AND) return l < r ? l : r;
        return l > SIZE_MAX - r ? SIZE_MAX : l + r;
    }
    if (filter_node_interval(node, &c)) return metadata_index_range_values(mi, node->key, c.lo, c.hi, c.open);
    if (node->op == GV_FILTER_OP_IN) return node->n_values;
    if (node->op == GV_FILTER_OP_EQ) return metadata_index_count(mi, node->key, node->value) / 64;
    if (node->op == GV_FILTER_OP_NE && node->is_numeric && metadata_index_nan_values(mi, node->key) == 0)
        return metadata_index_range_values(mi, node->key, -INFINITY, node->numeric_value, 2) +
               metadata_index_range_values(mi, node->key, node->numeric_value, INFINITY, 1);
    if (node->op == GV_FILTER_OP_ISNOTNULL || (node->op == GV_FILTER_OP_NE && !node->is_numeric))
        return metadata_index_present_values(mi, node->key);
    return metadata_index_key_values(mi, node->key);
}

/** @brief Add the sides of the AND chain @p node to the @p n conjuncts in @p c; the new number. One too many clears *@p exact. */
static size_t filter_conj_split(const GV_FilterNode *node, GV_FilterConj *c, size_t n, int *exact) {
    if (node->type == GV_FILTER_NODE_AND)
        return filter_conj_split(node->right, c, filter_conj_split(node->left, c, n, exact), exact);
    GV_FilterConj x;
    (void)filter_node_interval(node, &x);
    for (size_t i = 0; x.ranged && i < n; i++) {
        if (!c[i].ranged || strcmp(c[i].node->key, node->key) != 0) continue;
        if (x.lo > c[i].lo || (x.lo == c[i].lo && (x.open & 1))) {
            c[i].lo = x.lo;
            c[i].open = (c[i].open & 2) | (x.open & 1);
        }
        if (x.hi < c[i].hi || (x.hi == c[i].hi && (x.open & 2))) {
            c[i].hi = x.hi;
            c[i].open = (c[i].open & 1) | (x.open & 2);
        }
        return n;
    }
    if (n == GV_FILTER_MAX_CONJ) {
        *exact = 0;
        return n;
    }
    c[n] = x;
    return n + 1;
}

/** @brief Order conjuncts by the index values they read. */
static int filter_conj_cmp(const void *a, const void *b) {
    size_t x = ((const GV_FilterConj *)a)->work, y = ((const GV_FilterConj *)b)->work;
    return (x > y) - (x < y);
}

/** @brief Members of @p in whose row satisfies @p node. */
static GV_IdBitmap *filter_rows_matching(const GV_FilterNode *node, const GV_SoAStorage *rows, const GV_IdBitmap *in) {
    GV_IdBitmap *out = gv_id_bitmap_create();
    GV_FilterEvalCtx ctx;
    for (uint64_t id = gv_id_bitmap_next(in, 0); out && id < rows->count; id = gv_id_bitmap_next(in, id + 1)) {
        ctx.meta = soa_storage_get_metadata(rows, (size_t)id);
        memset(ctx.resolved, 0, sizeof(ctx.resolved));
        if (filter_eval_node(node, &ctx) != 1 || gv_id_bitmap_add(out, id) == 0) continue;
        gv_id_bitmap_free(out);
        out = NULL;
    }
    return out;
}

/** @brief Rows of an AND chain: cheapest side first, and the rows left are checked one by one once that costs less than the next side. */
static GV_IdBitmap *filter_and_bitmap(const GV_FilterNode *node, const GV_FilterSource *src, int *exact) {
    GV_FilterConj c[GV_FILTER_MAX_CONJ];
    GV_IdBitmap *acc = NULL;
    size_t n = filter_conj_split(node, c, 0, exact);
    for (size_t i = 0; i < n; i++)
        c[i].work = c[i].ranged ? metadata_index_range_values(src->mi, c[i].node->key, c[i].lo, c[i].hi, c[i].open)
                                : filter_node_work(c[i].node, src);
    qsort(c, n, sizeof(*c), filter_conj_cmp);
    for (size_t i = 0; i < n; i++) {
        uint64_t left = acc ? gv_id_bitmap_cardinality(acc) : UINT64_MAX;
        if (left == 0) break;
        if (c[i].work == SIZE_MAX) {
            *exact = 0;
            break;
        }
        if (src->rows && acc && c[i].work / GV_FILTER_VALUES_PER_ROW > left) {
            GV_IdBitmap *few = filter_rows_matching(node, src->rows, acc);
            gv_id_bitmap_free(acc);
            *exact = 1;
            return few;
        }
        GV_IdBitmap *b = c[i].ranged ? filter_conj_range(&c[i], src) : filter_node_bitmap(c[i].node, src, exact);
        if (!b) *exact = 0;
        if (!acc || !b) {
            if (!acc) acc = b;
            continue;
        }
        GV_IdBitmap *both = gv_id_bitmap_and(acc, b);
        gv_id_bitmap_free(acc);
        gv_id_bitmap_free(b);
        if (!both) return NULL;
        acc = both;
    }
    return acc;
}

/** @brief 1 when an even sample of the rows says that @p node keeps many of them. */
static int filter_keeps_many(const GV_FilterNode *node, const GV_SoAStorage *rows) {
    size_t hits = 0;
    GV_FilterEvalCtx ctx;
    for (size_t i = 1; i <= GV_FILTER_SAMPLE; i++) {
        size_t id = (size_t)((uint64_t)i * 2654435761u % rows->count);
        if (soa_storage_is_deleted(rows, id) != 0) continue;
        ctx.meta = soa_storage_get_metadata(rows, id);
        memset(ctx.resolved, 0, sizeof(ctx.resolved));
        if (filter_eval_node(node, &ctx) == 1 && ++hits >= GV_FILTER_SAMPLE / 8) return 1;
    }
    return 0;
}

/** @brief Live rows outside the bitmap of @p child, for @p node that negates it; NULL when the index cannot tell or a search does better without. */
static GV_IdBitmap *filter_complement(const GV_FilterNode *node, const GV_FilterNode *child, const GV_FilterSource *src) {
    const GV_SoAStorage *rows = src->rows;
    if (!rows) return NULL;
    if (rows->count == 0) return gv_id_bitmap_create();
    if (src->search && filter_keeps_many(node, rows)) return NULL;
    int exact = 1;
    GV_IdBitmap *drop = filter_node_bitmap(child, src, &exact);
    GV_IdBits ids = { 0 };
    int ok = drop && exact && gv_id_bits_add(&ids, rows->count - 1) == 0;
    if (ok) {
        ids.bits[(rows->count - 1) / 64] = 0;
        ok = gv_id_bits_or(&ids, drop) == 0;
    }
    gv_id_bitmap_free(drop);
    for (size_t w = 0; ok && w < ids.words; w++) ids.bits[w] = w < (rows->count + 63) / 64 ? ~ids.bits[w] : 0;
    if (ok && rows->count % 64) ids.bits[rows->count / 64] &= ((uint64_t)1 << (rows->count % 64)) - 1;
    for (size_t j = 0, at = 0; ok && rows->deleted_count > 0 && at < rows->count; at += soa_storage_segment_rows(rows, j++)) {
        const uint8_t *gone = rows->segs[j].deleted;
        size_t n = soa_storage_segment_rows(rows, j);
        if (n > rows->count - at) n = rows->count - at;
        for (const uint8_t *g = gone; (g = (const uint8_t *)memchr(g, 1, n - (size_t)(g - gone))) != NULL; g++)
            ids.bits[(at + (size_t)(g - gone)) / 64] &= ~((uint64_t)1 << ((at + (size_t)(g - gone)) % 64));
    }
    return gv_id_bits_finish(&ids, ok);
}

/** @brief Candidate bitmap for @p node; NULL when the index cannot bound it. *exact is cleared when it is only a superset. */
static GV_IdBitmap *filter_node_bitmap(const GV_FilterNode *node, const GV_FilterSource *src, int *exact) {
    const GV_MetadataIndex *mi = src->mi;
    if (!node) return NULL;
    switch (node->type) {
    case GV_FILTER_NODE_COMPARISON: {
        if (node->op == GV_FILTER_OP_ISNULL) {
            GV_FilterNode present = *node;
            present.op = GV_FILTER_OP_ISNOTNULL;
            return filter_complement(node, &present, src);
        }
        if (node->op == GV_FILTER_OP_EQ && !node->is_numeric && node->value) {
            const GV_IdBitmap *posting = metadata_index_query_bitmap(mi, node->key, node->value);
            return posting ? gv_id_bitmap_clone(posting) : gv_id_bitmap_create();
        }
        GV_FilterConj c;
        if (filter_node_interval(node, &c)) return filter_conj_range(&c, src);
        GV_IdBits listed = { 0 };
        int in = filter_node_list(node, mi, &listed);
        if (in == 0) in = filter_node_others(node, mi, &listed);
        if (in != 0) return gv_id_bits_finish(&listed, in > 0);
        GV_FilterBitmapScan scan = { .node = node };
        int rc = metadata_index_foreach_key_parsed(mi, node->key, filter_bitmap_visit, &scan);
        return gv_id_bits_finish(&scan.out, rc == 0 && !scan.failed);
    }
    case GV_FILTER_NODE_AND:
        return filter_and_bitmap(node, src, exact);
    case GV_FILTER_NODE_NOT:
        return filter_complement(node, node->child, src);
    case GV_FILTER_NODE_OR: {
        int le = 1, re = 1;
        GV_IdBitmap *l = filter_node_bitmap(node->left, src, &le);
        GV_IdBitmap *r = l ? filter_node_bitmap(node->right, src, &re) : NULL;
        if (!l || !r || gv_id_bitmap_or_into(l, r) != 0) {
            gv_id_bitmap_free(l);
            gv_id_bitmap_free(r);
            return NULL;
        }
        gv_id_bitmap_free(r);
        *exact = *exact && le && re;
        return l;
    }
    default:
        return NULL;
    }
}

/** @brief Resolve @p filter against @p src; *@p exact as for filter_build_bitmap(). */
static GV_IdBitmap *filter_source_bitmap(const GV_Filter *filter, const GV_FilterSource *src, int *exact) {
    int ex = 1;
    GV_IdBitmap *b = (filter && filter->root && src->mi) ? filter_node_bitmap(filter->root, src, &ex) : NULL;
    if (exact) *exact = b ? ex : 0;
    return b;
}

GV_IdBitmap *gv_filter_build_bitmap_rows(const GV_Filter *filter, const struct GV_MetadataIndex *index,
                                         const GV_SoAStorage *rows, int *exact) {
    return filter_source_bitmap(filter, &(GV_FilterSource){ index, rows, 0 }, exact);
}

GV_IdBitmap *gv_filter_build_bitmap_search(const GV_Filter *filter, const struct GV_MetadataIndex *index,
                                           const GV_SoAStorage *rows, int *exact) {
    return filter_source_bitmap(filter, &(GV_FilterSource){ index, rows, 1 }, exact);
}

size_t gv_filter_index_values(const GV_Filter *filter, const struct GV_MetadataIndex *index) {
    return filter && filter->root && index ? filter_node_work(filter->root, &(GV_FilterSource){ .mi = index }) : SIZE_MAX;
}

GV_IdBitmap *filter_build_bitmap(const GV_Filter *filter, const struct GV_MetadataIndex *index,
                                 int *exact) {
    return filter_source_bitmap(filter, &(GV_FilterSource){ .mi = index }, exact);
}

int filter_single_equality(const GV_Filter *filter, const char **key, const char **value) {
    if (!filter || !filter->root) return 0;
    const GV_FilterNode *n = filter->root;
    if (n->type != GV_FILTER_NODE_COMPARISON || n->op != GV_FILTER_OP_EQ || n->is_numeric || !n->value)
        return 0;
    if (key) *key = n->key;
    if (value) *value = n->value;
    return 1;
}

static int filter_visit_node(const GV_FilterNode *node, GV_FilterLeafFn fn, void *ctx) {
    if (!node) return 0;
    if (node->type == GV_FILTER_NODE_COMPARISON) return fn(ctx, node, NULL) ? -1 : 0;
    if (filter_visit_node(node->left, fn, ctx) != 0 || filter_visit_node(node->right, fn, ctx) != 0) return -1;
    return filter_visit_node(node->child, fn, ctx);
}

int gv_filter_visit(const GV_Filter *filter, GV_FilterLeafFn fn, void *ctx) {
    return filter && filter->root && fn ? filter_visit_node(filter->root, fn, ctx) : -1;
}

static int filter_rows_node(const GV_FilterNode *node, size_t nwords, GV_FilterLeafFn fn, void *ctx, uint64_t *out) {
    if (!node) return -1;
    if (node->type == GV_FILTER_NODE_COMPARISON) return fn(ctx, node, out) ? -1 : 0;
    if (node->type == GV_FILTER_NODE_NOT) {
        if (filter_rows_node(node->child, nwords, fn, ctx, out) != 0) return -1;
        for (size_t i = 0; i < nwords; i++) out[i] = ~out[i];
        return 0;
    }
    if (filter_rows_node(node->left, nwords, fn, ctx, out) != 0) return -1;
    uint64_t *right = (uint64_t *)gv_alloc((nwords ? nwords : 1) * sizeof(*right));
    int rc = right ? filter_rows_node(node->right, nwords, fn, ctx, right) : -1;
    for (size_t i = 0; rc == 0 && i < nwords; i++)
        out[i] = node->type == GV_FILTER_NODE_AND ? out[i] & right[i] : out[i] | right[i];
    gv_free(right);
    return rc;
}

int gv_filter_rows(const GV_Filter *filter, size_t nwords, GV_FilterLeafFn fn, void *ctx, uint64_t *out) {
    return filter && filter->root && fn && out ? filter_rows_node(filter->root, nwords, fn, ctx, out) : -1;
}

const char *gv_filter_leaf_key(const GV_FilterLeaf *leaf) {
    return leaf->key;
}

GV_FilterLeafKind gv_filter_leaf_kind(const GV_FilterLeaf *leaf) {
    switch (leaf->op) {
    case GV_FILTER_OP_NE: return leaf->is_numeric ? GV_FILTER_LEAF_NOT_EQUAL_NUM : GV_FILTER_LEAF_NOT_EQUAL;
    case GV_FILTER_OP_ISNOTNULL: return GV_FILTER_LEAF_PRESENT;
    case GV_FILTER_OP_ISNULL: return GV_FILTER_LEAF_ABSENT;
    default: return GV_FILTER_LEAF_MATCH;
    }
}

int gv_filter_leaf_match(const GV_FilterLeaf *leaf, const char *value) {
    if (leaf->op == GV_FILTER_OP_ISNULL || leaf->op == GV_FILTER_OP_ISNOTNULL) return value[0] == '\0';
    GV_FilterValue fv = {.val = value};
    if (leaf->op != GV_FILTER_OP_NE) return filter_compare(leaf, &fv);
    GV_FilterNode equal = *leaf;
    equal.op = GV_FILTER_OP_EQ;
    return filter_compare(&equal, &fv);
}

/** @brief 1 when the string @p v can lie inside @p span. */
static int filter_span_has(const GV_FilterSpan *span, const char *v) {
    GV_FilterValue fv = {.val = v};
    filter_value_parse(&fv);
    int numeric = fv.has_num && !isnan(fv.num);
    if (numeric != (span->numeric != 0)) return 0;
    if (numeric) return fv.num >= span->lo && fv.num <= span->hi;
    return strncmp(span->first, v, span->cut) <= 0 && strncmp(v, span->last, span->cut) <= 0;
}

/** @brief gv_filter_leaf_span() of the numbers in [lo, hi]; an open end excludes its bound. */
static int filter_span_range(const GV_FilterSpan *s, double lo, double hi, int open_lo, int open_hi) {
    if (!s->numeric || (open_lo ? s->hi <= lo : s->hi < lo) || (open_hi ? s->lo >= hi : s->lo > hi)) return 0;
    return (open_lo ? s->lo > lo : s->lo >= lo) && (open_hi ? s->hi < hi : s->hi <= hi) ? 2 : 1;
}

int gv_filter_leaf_span(const GV_FilterLeaf *leaf, const GV_FilterSpan *span) {
    double v = leaf->numeric_value;
    switch (leaf->op) {
    case GV_FILTER_OP_EQ:
    case GV_FILTER_OP_NE:
        if (leaf->is_numeric) return filter_span_range(span, v, v, 0, 0);
        return leaf->value ? filter_span_has(span, leaf->value) : 0;
    case GV_FILTER_OP_ISNULL:
    case GV_FILTER_OP_ISNOTNULL:
        return filter_span_has(span, "");
    case GV_FILTER_OP_IN:
        for (size_t i = 0; i < leaf->n_values; i++) {
            if (filter_span_has(span, leaf->values[i])) return 1;
        }
        return 0;
    case GV_FILTER_OP_LT: return leaf->is_numeric ? filter_span_range(span, -INFINITY, v, 0, 1) : 0;
    case GV_FILTER_OP_LE: return leaf->is_numeric ? filter_span_range(span, -INFINITY, v, 0, 0) : 0;
    case GV_FILTER_OP_GT: return leaf->is_numeric ? filter_span_range(span, v, INFINITY, 1, 0) : 0;
    case GV_FILTER_OP_GE: return leaf->is_numeric ? filter_span_range(span, v, INFINITY, 0, 0) : 0;
    case GV_FILTER_OP_BETWEEN: return filter_span_range(span, v, leaf->numeric_value2, 0, 0);
    default: return 1;
    }
}

void filter_destroy(GV_Filter *filter) {
    if (!filter) return;
    gv_arena_fini(&filter->arena);
    gv_free(filter);
}
