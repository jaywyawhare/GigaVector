#include <ctype.h>
#include "core/memory.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "search/filter.h"
#include "schema/metadata.h"
#include "core/arena.h"
#include "core/id_bitmap.h"
#include "core/numfmt.h"
#include "multimodal/metadata_index.h"

#define GV_FILTER_ARENA_BYTES (2u * 1024u)
#define GV_FILTER_MAX_DEPTH 64
#define GV_FILTER_MAX_NODES 4096
#define GV_FILTER_MAX_KEYS 16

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
    GV_FILTER_OP_IN,       /* field IN [v1, v2, ...] - set membership */
    GV_FILTER_OP_BETWEEN,  /* field BETWEEN lo AND hi - inclusive numeric range */
    GV_FILTER_OP_GEORADIUS, /* field GEORADIUS lat, lon, meters - great-circle radius */
    GV_FILTER_OP_GEOBBOX,   /* field GEOBBOX minLat, minLon, maxLat, maxLon - box */
    GV_FILTER_OP_ISNULL,    /* field IS NULL - payload key absent */
    GV_FILTER_OP_ISNOTNULL  /* field IS NOT NULL - payload key present */
} GV_FilterOp;

typedef struct GV_FilterNode {
    GV_FilterNodeType type;
    struct GV_FilterNode *left;
    struct GV_FilterNode *right;
    struct GV_FilterNode *child; /* for NOT */
    char *key;
    char *value;
    double numeric_value;
    double numeric_value2;        /* upper bound for BETWEEN; center lon for GEORADIUS */
    double numeric_value3;        /* radius for GEORADIUS; max lat for GEOBBOX */
    double numeric_value4;
    char **values;               /* arena-allocated list for IN */
    double *num_values;
    size_t n_values;
    int is_numeric;
    int key_slot;
    GV_FilterOp op;
} GV_FilterNode;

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

typedef enum {
    TOK_EOF,
    TOK_IDENT,
    TOK_NUMBER,
    TOK_STRING,
    TOK_AND,
    TOK_OR,
    TOK_NOT,
    TOK_CONTAINS,
    TOK_PREFIX,
    TOK_EQ,
    TOK_NE,
    TOK_LT,
    TOK_LE,
    TOK_GT,
    TOK_GE,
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

static void filter_free_token(GV_FilterToken *tok) {
    if (tok) {
        tok->text = NULL;
    }
}

static void filter_lexer_skip_ws(GV_FilterLexer *lx) {
    while (lx->input[lx->pos] != '\0' &&
           (lx->input[lx->pos] == ' ' || lx->input[lx->pos] == '\t' ||
            lx->input[lx->pos] == '\n' || lx->input[lx->pos] == '\r')) {
        lx->pos++;
    }
}

static int filter_match_kw(const char *s, size_t len, const char *kw) {
    size_t kwlen = strlen(kw);
    if (len != kwlen) return 0;
    for (size_t i = 0; i < len; ++i) {
        if ((char)tolower((unsigned char)s[i]) != (char)tolower((unsigned char)kw[i])) {
            return 0;
        }
    }
    return 1;
}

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
    GV_FilterToken tok;
    tok.type = TOK_EOF;
    tok.text = NULL;

    filter_lexer_skip_ws(lx);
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
        size_t len = lx->pos - start;
        char *text = filter_alloc_text(arena, lx->input + start, len);
        if (!text) {
            tok.type = TOK_ERROR;
            return tok;
        }

        if (filter_match_kw(text, len, "AND")) {
            tok.type = TOK_AND;
        } else if (filter_match_kw(text, len, "OR")) {
            tok.type = TOK_OR;
        } else if (filter_match_kw(text, len, "NOT")) {
            tok.type = TOK_NOT;
        } else if (filter_match_kw(text, len, "CONTAINS")) {
            tok.type = TOK_CONTAINS;
        } else if (filter_match_kw(text, len, "PREFIX")) {
            tok.type = TOK_PREFIX;
        } else if (filter_match_kw(text, len, "IN")) {
            tok.type = TOK_IN;
        } else if (filter_match_kw(text, len, "BETWEEN")) {
            tok.type = TOK_BETWEEN;
        } else if (filter_match_kw(text, len, "GEORADIUS")) {
            tok.type = TOK_GEORADIUS;
        } else if (filter_match_kw(text, len, "GEOBBOX")) {
            tok.type = TOK_GEOBBOX;
        } else if (filter_match_kw(text, len, "IS")) {
            tok.type = TOK_IS;
        } else if (filter_match_kw(text, len, "NULL")) {
            tok.type = TOK_NULL;
        } else {
            tok.type = TOK_IDENT;
            tok.text = text;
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
        if (lx->input[lx->pos] != quote) {
            tok.type = TOK_ERROR;
            return tok;
        }
        size_t len = lx->pos - start;
        char *text = filter_alloc_text(arena, lx->input + start, len);
        if (!text) {
            tok.type = TOK_ERROR;
            return tok;
        }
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
        size_t start = lx->pos;
        size_t len = filter_lex_number_len(lx->input + start);
        if (len == 0) {
            tok.type = TOK_ERROR;
            return tok;
        }
        lx->pos += len;
        char *text = filter_alloc_text(arena, lx->input + start, len);
        if (!text) {
            tok.type = TOK_ERROR;
            return tok;
        }
        tok.type = TOK_NUMBER;
        tok.text = text;
        return tok;
    }

    if (c == '=' && lx->input[lx->pos + 1] == '=') {
        lx->pos += 2;
        tok.type = TOK_EQ;
        return tok;
    }
    if (c == '!' && lx->input[lx->pos + 1] == '=') {
        lx->pos += 2;
        tok.type = TOK_NE;
        return tok;
    }
    if (c == '<') {
        if (lx->input[lx->pos + 1] == '=') {
            lx->pos += 2;
            tok.type = TOK_LE;
        } else {
            lx->pos++;
            tok.type = TOK_LT;
        }
        return tok;
    }
    if (c == '>') {
        if (lx->input[lx->pos + 1] == '=') {
            lx->pos += 2;
            tok.type = TOK_GE;
        } else {
            lx->pos++;
            tok.type = TOK_GT;
        }
        return tok;
    }
    if (c == '(') {
        lx->pos++;
        tok.type = TOK_LPAREN;
        return tok;
    }
    if (c == ')') {
        lx->pos++;
        tok.type = TOK_RPAREN;
        return tok;
    }
    if (c == '[') {
        lx->pos++;
        tok.type = TOK_LBRACK;
        return tok;
    }
    if (c == ']') {
        lx->pos++;
        tok.type = TOK_RBRACK;
        return tok;
    }
    if (c == ',') {
        lx->pos++;
        tok.type = TOK_COMMA;
        return tok;
    }

    lx->pos++;
    tok.type = TOK_ERROR;
    return tok;
}

static void filter_parser_advance(GV_FilterParser *p) {
    filter_free_token(&p->current);
    p->current = filter_lexer_next(p->arena, &p->lexer);
}

static int filter_expect(GV_FilterParser *p, GV_FilterTokenType type) {
    if (p->current.type != type) {
        return 0;
    }
    return 1;
}

static GV_FilterNode *filter_node_new(GV_FilterParser *p, GV_FilterNodeType type) {
    if (++p->nodes > GV_FILTER_MAX_NODES) return NULL;
    GV_FilterNode *n = (GV_FilterNode *)gv_arena_calloc(p->arena, 1, sizeof(GV_FilterNode));
    if (!n) return NULL;
    n->type = type;
    return n;
}

static GV_FilterNode *filter_parse_expr(GV_FilterParser *p);

static GV_FilterNode *filter_parse_primary(GV_FilterParser *p) {
    if (p->current.type == TOK_LPAREN) {
        if (++p->depth > GV_FILTER_MAX_DEPTH) return NULL;
        filter_parser_advance(p);
        GV_FilterNode *node = filter_parse_expr(p);
        p->depth--;
        if (!node) return NULL;
        if (!filter_expect(p, TOK_RPAREN)) {
            return NULL;
        }
        filter_parser_advance(p);
        return node;
    }

    if (p->current.type != TOK_IDENT) {
        return NULL;
    }
    char *key = p->current.text;
    p->current.text = NULL;
    filter_parser_advance(p);

    /* field IN [v1, v2, ...] - set membership (string or numeric). */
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
            p->current.text = NULL;
            filter_parser_advance(p);
            if (p->current.type == TOK_COMMA) { filter_parser_advance(p); continue; }
            if (p->current.type != TOK_RBRACK) return NULL;
        }
        filter_parser_advance(p); /* consume ] */
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
        if (!node) return NULL;
        node->key = key;
        node->op = GV_FILTER_OP_IN;
        node->n_values = nv;
        node->values = (char **)gv_arena_alloc(p->arena,
                              (nv ? nv : 1) * sizeof(char *), sizeof(char *));
        node->num_values = (double *)gv_arena_alloc(p->arena,
                              (nv ? nv : 1) * sizeof(double), sizeof(double));
        if (!node->values || !node->num_values) return NULL;
        for (size_t i = 0; i < nv; i++) {
            char *end = NULL;
            node->values[i] = tmp[i];
            node->num_values[i] = tmp[i] ? gv_strtod_c(tmp[i], &end) : NAN;
            if (tmp[i] && (end == tmp[i] || *end != '\0')) node->num_values[i] = NAN;
        }
        return node;
    }

    /* field BETWEEN lo AND hi - inclusive numeric range. */
    if (p->current.type == TOK_BETWEEN) {
        filter_parser_advance(p);
        double lo, hi;
        if (filter_tok_number(&p->current, &lo) != 0) return NULL;
        filter_parser_advance(p);
        if (p->current.type != TOK_AND) return NULL;
        filter_parser_advance(p);
        if (filter_tok_number(&p->current, &hi) != 0) return NULL;
        filter_parser_advance(p);
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
        if (!node) return NULL;
        node->key = key;
        node->op = GV_FILTER_OP_BETWEEN;
        node->numeric_value = lo;
        node->numeric_value2 = hi;
        node->is_numeric = 1;
        return node;
    }

    /* field GEORADIUS lat, lon, meters - the field stores "lat,lon" and matches
     * when within `meters` great-circle distance of the given center. */
    if (p->current.type == TOK_GEORADIUS) {
        filter_parser_advance(p);
        double nums[3];
        for (int i = 0; i < 3; i++) {
            if (filter_tok_number(&p->current, &nums[i]) != 0) return NULL;
            filter_parser_advance(p);
            if (i < 2) {
                if (p->current.type != TOK_COMMA) return NULL;
                filter_parser_advance(p);
            }
        }
        if (nums[2] < 0) return NULL; /* radius must be non-negative */
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
        if (!node) return NULL;
        node->key = key;
        node->op = GV_FILTER_OP_GEORADIUS;
        node->numeric_value = nums[0];   /* center lat  */
        node->numeric_value2 = nums[1];  /* center lon  */
        node->numeric_value3 = nums[2];  /* radius (m)  */
        node->numeric_value4 = cos(nums[0] * (3.14159265358979323846 / 180.0));
        node->is_numeric = 1;
        return node;
    }

    /* field GEOBBOX minLat, minLon, maxLat, maxLon - the field stores "lat,lon"
     * and matches when the point falls inside the axis-aligned box. */
    if (p->current.type == TOK_GEOBBOX) {
        filter_parser_advance(p);
        double nums[4];
        for (int i = 0; i < 4; i++) {
            if (filter_tok_number(&p->current, &nums[i]) != 0) return NULL;
            filter_parser_advance(p);
            if (i < 3) {
                if (p->current.type != TOK_COMMA) return NULL;
                filter_parser_advance(p);
            }
        }
        if (nums[0] > nums[2] || nums[1] > nums[3]) return NULL; /* min must be <= max */
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
        if (!node) return NULL;
        node->key = key;
        node->op = GV_FILTER_OP_GEOBBOX;
        node->numeric_value = nums[0];   /* min lat */
        node->numeric_value2 = nums[1];  /* min lon */
        node->numeric_value3 = nums[2];  /* max lat */
        node->numeric_value4 = nums[3];  /* max lon */
        node->is_numeric = 1;
        return node;
    }

    /* field IS NULL / field IS NOT NULL - payload key presence test. */
    if (p->current.type == TOK_IS) {
        filter_parser_advance(p);
        int negate = 0;
        if (p->current.type == TOK_NOT) { negate = 1; filter_parser_advance(p); }
        if (p->current.type != TOK_NULL) return NULL;
        filter_parser_advance(p);
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
        if (!node) return NULL;
        node->key = key;
        node->op = negate ? GV_FILTER_OP_ISNOTNULL : GV_FILTER_OP_ISNULL;
        return node;
    }

    GV_FilterOp op;
    if (p->current.type == TOK_EQ) {
        op = GV_FILTER_OP_EQ;
    } else if (p->current.type == TOK_NE) {
        op = GV_FILTER_OP_NE;
    } else if (p->current.type == TOK_LT) {
        op = GV_FILTER_OP_LT;
    } else if (p->current.type == TOK_LE) {
        op = GV_FILTER_OP_LE;
    } else if (p->current.type == TOK_GT) {
        op = GV_FILTER_OP_GT;
    } else if (p->current.type == TOK_GE) {
        op = GV_FILTER_OP_GE;
    } else if (p->current.type == TOK_CONTAINS) {
        op = GV_FILTER_OP_CONTAINS;
    } else if (p->current.type == TOK_PREFIX) {
        op = GV_FILTER_OP_PREFIX;
    } else {
        return NULL;
    }
    GV_FilterTokenType optype = p->current.type;
    filter_parser_advance(p);

    if (optype == TOK_CONTAINS || optype == TOK_PREFIX) {
        if (p->current.type != TOK_STRING && p->current.type != TOK_IDENT) {
            return NULL;
        }
        char *val = p->current.text;
        p->current.text = NULL;
        filter_parser_advance(p);

        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
        if (!node) {
            return NULL;
        }
        node->key = key;
        node->value = val;
        node->is_numeric = 0;
        node->op = op;
        return node;
    }

    if (p->current.type != TOK_STRING && p->current.type != TOK_NUMBER &&
        p->current.type != TOK_IDENT) {
        return NULL;
    }
    double num = 0.0;
    if (p->current.type == TOK_NUMBER && filter_tok_number(&p->current, &num) != 0) return NULL;
    char *val = p->current.text;
    p->current.text = NULL;
    GV_FilterTokenType vtype = p->current.type;
    filter_parser_advance(p);

    GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_COMPARISON);
    if (!node) {
        return NULL;
    }
    node->key = key;
    node->value = val;
    node->op = op;
    if (vtype == TOK_NUMBER) {
        node->numeric_value = num;
        node->is_numeric = 1;
    } else {
        node->is_numeric = 0;
    }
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

static GV_FilterNode *filter_parse_and(GV_FilterParser *p) {
    GV_FilterNode *left = filter_parse_not(p);
    if (!left) return NULL;
    while (p->current.type == TOK_AND) {
        filter_parser_advance(p);
        GV_FilterNode *right = filter_parse_not(p);
        if (!right) {
            return NULL;
        }
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_AND);
        if (!node) {
            return NULL;
        }
        node->left = left;
        node->right = right;
        left = node;
    }
    return left;
}

static GV_FilterNode *filter_parse_expr(GV_FilterParser *p) {
    GV_FilterNode *left = filter_parse_and(p);
    if (!left) return NULL;
    while (p->current.type == TOK_OR) {
        filter_parser_advance(p);
        GV_FilterNode *right = filter_parse_and(p);
        if (!right) {
            return NULL;
        }
        GV_FilterNode *node = filter_node_new(p, GV_FILTER_NODE_OR);
        if (!node) {
            return NULL;
        }
        node->left = left;
        node->right = right;
        left = node;
    }
    return left;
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

    GV_Filter *filter = (GV_Filter *)gv_alloc(sizeof(GV_Filter));
    if (!filter) {
        return NULL;
    }
    memset(filter, 0, sizeof(*filter));
    if (gv_arena_init(&filter->arena, GV_FILTER_ARENA_BYTES) != 0) {
        gv_free(filter);
        return NULL;
    }

    GV_FilterParser parser;
    parser.lexer.input = expr;
    parser.lexer.pos = 0;
    parser.current.type = TOK_EOF;
    parser.current.text = NULL;
    parser.arena = &filter->arena;
    parser.depth = 0;
    parser.nodes = 0;
    filter_parser_advance(&parser);

    GV_FilterNode *root = filter_parse_expr(&parser);
    if (!root || parser.current.type != TOK_EOF) {
        filter_free_token(&parser.current);
        gv_arena_fini(&filter->arena);
        gv_free(filter);
        return NULL;
    }
    filter_free_token(&parser.current);

    filter->root = root;
    filter_intern_keys(filter, root);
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
            const char *cand = node->values[i];
            if (!cand) continue;
            if (strcmp(meta_val, cand) == 0) return 1;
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
        const double rad = 3.14159265358979323846 / 180.0;
        double dlat = (lat - node->numeric_value) * rad;
        double dlon = (lon - node->numeric_value2) * rad;
        double a = sin(dlat / 2) * sin(dlat / 2) +
                   node->numeric_value4 * cos(lat * rad) * sin(dlon / 2) * sin(dlon / 2);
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
    GV_IdBitmap *out;
    int failed;
} GV_FilterBitmapScan;

/** @brief Union the posting of every indexed value of the node's key that satisfies the comparison. */
static int filter_bitmap_visit(const GV_MetadataIndexValue *value, const GV_IdBitmap *ids,
                               void *ctx) {
    GV_FilterBitmapScan *scan = (GV_FilterBitmapScan *)ctx;
    GV_FilterValue fv;
    memset(&fv, 0, sizeof(fv));
    fv.val = value->value;
    fv.num = value->num;
    fv.parsed = 1;
    fv.has_num = (unsigned char)(value->has_num != 0);
    fv.full_num = (unsigned char)(value->full_num != 0);
    if (filter_compare(scan->node, &fv) && gv_id_bitmap_or_into(scan->out, ids) != 0) {
        scan->failed = 1;
        return 1;
    }
    return 0;
}

/** @brief Candidate bitmap for @p node; NULL when the index cannot bound it. *exact is cleared when it is only a superset. */
static GV_IdBitmap *filter_node_bitmap(const GV_FilterNode *node, const GV_MetadataIndex *mi,
                                       int *exact) {
    if (!node) return NULL;
    switch (node->type) {
    case GV_FILTER_NODE_COMPARISON: {
        if (node->op == GV_FILTER_OP_ISNULL) return NULL;
        if (node->op == GV_FILTER_OP_EQ && !node->is_numeric && node->value) {
            const GV_IdBitmap *posting = metadata_index_query_bitmap(mi, node->key, node->value);
            return posting ? gv_id_bitmap_clone(posting) : gv_id_bitmap_create();
        }
        GV_FilterBitmapScan scan = { node, gv_id_bitmap_create(), 0 };
        if (!scan.out) return NULL;
        if (metadata_index_foreach_key_parsed(mi, node->key, filter_bitmap_visit, &scan) != 0 || scan.failed) {
            gv_id_bitmap_free(scan.out);
            return NULL;
        }
        return scan.out;
    }
    case GV_FILTER_NODE_AND: {
        int le = 1, re = 1;
        GV_IdBitmap *l = filter_node_bitmap(node->left, mi, &le);
        GV_IdBitmap *r = filter_node_bitmap(node->right, mi, &re);
        if (l && r) {
            GV_IdBitmap *both = gv_id_bitmap_and(l, r);
            gv_id_bitmap_free(l);
            gv_id_bitmap_free(r);
            if (!both) return NULL;
            *exact = *exact && le && re;
            return both;
        }
        *exact = 0;
        return l ? l : r;
    }
    case GV_FILTER_NODE_OR: {
        int le = 1, re = 1;
        GV_IdBitmap *l = filter_node_bitmap(node->left, mi, &le);
        GV_IdBitmap *r = l ? filter_node_bitmap(node->right, mi, &re) : NULL;
        if (!l || !r) {
            gv_id_bitmap_free(l);
            gv_id_bitmap_free(r);
            return NULL;
        }
        if (gv_id_bitmap_or_into(l, r) != 0) {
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

GV_IdBitmap *filter_build_bitmap(const GV_Filter *filter, const struct GV_MetadataIndex *index,
                                 int *exact) {
    int ex = 1;
    GV_IdBitmap *b = (filter && filter->root && index) ? filter_node_bitmap(filter->root, index, &ex)
                                                       : NULL;
    if (exact) *exact = b ? ex : 0;
    return b;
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

void filter_destroy(GV_Filter *filter) {
    if (!filter) return;
    gv_arena_fini(&filter->arena);
    gv_free(filter);
}
