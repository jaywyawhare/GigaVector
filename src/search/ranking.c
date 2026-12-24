/**
 * @file ranking.c
 * @brief Ranking expression parser, evaluator, decay functions and rank_search().
 */

#include "search/ranking.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/arena.h"
#include "core/scope.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "core/utils.h"
#include "core/numfmt.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <float.h>

/** Default oversample multiplier when caller passes oversample == 0. */
#define GV_RANK_DEFAULT_OVERSAMPLE_FACTOR 4

/** Maximum identifier / signal name length in parsed expressions. */
#define GV_RANK_MAX_IDENT 128

#define GV_RANK_ARENA_BYTES (64u * 1024u)

struct GV_RankExpr {
    GV_RankNode *root;
    GV_Arena arena;
};

/** Sentinel op value used for leaf nodes that hold a signal reference. */
#define GV_RANK_OP_SIGNAL  ((GV_RankOp)100)

/** Sentinel op value used for leaf nodes that hold a numeric constant. */
#define GV_RANK_OP_CONST   ((GV_RankOp)101)

/** Sentinel for binary subtraction. */
#define GV_RANK_OP_SUB     ((GV_RankOp)102)

/** Sentinel for binary division. */
#define GV_RANK_OP_DIV     ((GV_RankOp)103)

#define GV_RANK_OP_SCORE   ((GV_RankOp)104)

static GV_RankNode *node_alloc(GV_Arena *arena) {
    return (GV_RankNode *)gv_arena_calloc(arena, 1, sizeof(GV_RankNode));
}

static GV_RankNode *node_const(GV_Arena *arena, double value) {
    GV_RankNode *n = node_alloc(arena);
    if (!n) return NULL;
    n->op = GV_RANK_OP_CONST;
    n->operand.constant = value;
    return n;
}

static GV_RankNode *node_signal(GV_Arena *arena, const char *name) {
    GV_RankNode *n = node_alloc(arena);
    if (!n) return NULL;
    if (strcmp(name, "_score") == 0) {
        n->op = GV_RANK_OP_SCORE;
        return n;
    }
    n->op = GV_RANK_OP_SIGNAL;
    n->operand.signal_name = gv_arena_strdup(arena, name);
    if (!n->operand.signal_name) {
        return NULL;
    }
    return n;
}

/** @brief Operation @p op on up to three children; the ones it does not take are NULL. */
static GV_RankNode *node_op(GV_Arena *arena, GV_RankOp op, GV_RankNode *left, GV_RankNode *right, GV_RankNode *third) {
    GV_RankNode *n = node_alloc(arena);
    if (!n) return NULL;
    n->op = op;
    n->operand.children.left = left;
    n->operand.children.right = right;
    n->operand.children.third = third;
    return n;
}

typedef enum {
    TOK_NUM,        /**< Numeric literal. */
    TOK_IDENT,      /**< Identifier / signal name. */
    TOK_PLUS,       /**< '+' */
    TOK_MINUS,      /**< '-' */
    TOK_STAR,       /**< '*' */
    TOK_SLASH,      /**< '/' */
    TOK_LPAREN,     /**< '(' */
    TOK_RPAREN,     /**< ')' */
    TOK_COMMA,      /**< ',' */
    TOK_EOF,        /**< End of input. */
    TOK_ERROR       /**< Lexer error. */
} GV_RankTokenType;

typedef struct {
    GV_RankTokenType type;
    double    num_val;
    char      ident[GV_RANK_MAX_IDENT];
} Token;

typedef struct {
    const char *src;
    size_t      pos;
    Token       cur;
    int         has_error;
    int         depth;
    GV_Arena   *arena;
} Parser;

#define GV_RANK_MAX_DEPTH 64

static void skip_ws(Parser *p) {
    while (p->src[p->pos] && isspace((unsigned char)p->src[p->pos])) {
        p->pos++;
    }
}

static void next_token(Parser *p) {
    skip_ws(p);

    char c = p->src[p->pos];
    if (c == '\0') {
        p->cur.type = TOK_EOF;
        return;
    }

    switch (c) {
        case '+': p->cur.type = TOK_PLUS;   p->pos++; return;
        case '-': p->cur.type = TOK_MINUS;  p->pos++; return;
        case '*': p->cur.type = TOK_STAR;   p->pos++; return;
        case '/': p->cur.type = TOK_SLASH;  p->pos++; return;
        case '(': p->cur.type = TOK_LPAREN; p->pos++; return;
        case ')': p->cur.type = TOK_RPAREN; p->pos++; return;
        case ',': p->cur.type = TOK_COMMA;  p->pos++; return;
        default: break;
    }

    if (isdigit((unsigned char)c) || c == '.') {
        char *end = NULL;
        double val = gv_strtod_c(p->src + p->pos, &end);
        if (end == p->src + p->pos) {
            p->cur.type = TOK_ERROR;
            p->has_error = 1;
            return;
        }
        p->cur.type = TOK_NUM;
        p->cur.num_val = val;
        p->pos = (size_t)(end - p->src);
        return;
    }

    if (isalpha((unsigned char)c) || c == '_') {
        size_t start = p->pos;
        while (isalnum((unsigned char)p->src[p->pos]) || p->src[p->pos] == '_') {
            p->pos++;
        }
        size_t len = p->pos - start;
        if (len >= GV_RANK_MAX_IDENT) len = GV_RANK_MAX_IDENT - 1;
        memcpy(p->cur.ident, p->src + start, len);
        p->cur.ident[len] = '\0';
        p->cur.type = TOK_IDENT;
        return;
    }

    p->cur.type = TOK_ERROR;
    p->has_error = 1;
}

static GV_RankNode *parse_expr(Parser *p);

/** Functions a ranking expression may call, and how many arguments each takes. */
static const struct {
    const char *name;
    GV_RankOp op;
    int nargs;
} RANK_FUNCS[] = {
    {"decay_exp", GV_RANK_DECAY_EXP, 3}, {"decay_gauss", GV_RANK_DECAY_GAUSS, 3}, {"decay_linear", GV_RANK_DECAY_LINEAR, 3},
    {"log", GV_RANK_LOG, 1}, {"pow", GV_RANK_POW, 2}, {"clamp", GV_RANK_CLAMP, 3},
    {"max", GV_RANK_MAX, 2}, {"min", GV_RANK_MIN, 2}, {"linear", GV_RANK_LINEAR, 3},
};

/** @brief Parse the arguments of function @p name, whose '(' is the current token. */
static GV_RankNode *parse_func(Parser *p, const char *name) {
    const size_t count = sizeof(RANK_FUNCS) / sizeof(RANK_FUNCS[0]);
    size_t f = 0;
    while (f < count && strcmp(RANK_FUNCS[f].name, name) != 0) f++;
    if (f == count) {
        p->has_error = 1;
        return NULL;
    }
    GV_RankNode *arg[3] = {NULL, NULL, NULL};
    for (int i = 0; i < RANK_FUNCS[f].nargs; i++) {
        next_token(p);
        arg[i] = parse_expr(p);
        if (!arg[i] || p->has_error) return NULL;
        if (p->cur.type != (i + 1 < RANK_FUNCS[f].nargs ? TOK_COMMA : TOK_RPAREN)) {
            p->has_error = 1;
            return NULL;
        }
    }
    next_token(p);
    return node_op(p->arena, RANK_FUNCS[f].op, arg[0], arg[1], arg[2]);
}

static GV_RankNode *parse_factor(Parser *p);

/** @brief factor := NUMBER | IDENT | func '(' args ')' | '(' expr ')' | '-' factor */
static GV_RankNode *parse_factor_inner(Parser *p) {
    if (p->cur.type == TOK_MINUS) {
        next_token(p);
        GV_RankNode *child = parse_factor(p);
        if (!child) return NULL;
        return node_op(p->arena, GV_RANK_NEG, child, NULL, NULL);
    }

    if (p->cur.type == TOK_LPAREN) {
        next_token(p);
        GV_RankNode *inner = parse_expr(p);
        if (!inner || p->has_error) return NULL;
        if (p->cur.type != TOK_RPAREN) {
            p->has_error = 1;
            return NULL;
        }
        next_token(p);
        return inner;
    }

    if (p->cur.type == TOK_NUM) {
        GV_RankNode *n = node_const(p->arena, p->cur.num_val);
        next_token(p);
        return n;
    }

    if (p->cur.type == TOK_IDENT) {
        char name[GV_RANK_MAX_IDENT];
        memcpy(name, p->cur.ident, GV_RANK_MAX_IDENT);
        next_token(p);

        if (p->cur.type == TOK_LPAREN) {
            return parse_func(p, name);
        }

        return node_signal(p->arena, name);
    }

    p->has_error = 1;
    return NULL;
}

/** @brief parse_factor_inner bounded to GV_RANK_MAX_DEPTH levels of nesting. */
static GV_RankNode *parse_factor(Parser *p) {
    if (p->has_error) return NULL;
    if (++p->depth > GV_RANK_MAX_DEPTH) {
        p->has_error = 1;
        return NULL;
    }
    GV_RankNode *n = parse_factor_inner(p);
    p->depth--;
    return n;
}

/** @brief term := factor (('*' | '/') factor)* */
static GV_RankNode *parse_term(Parser *p) {
    GV_RankNode *left = parse_factor(p);
    if (!left || p->has_error) return left;

    while (p->cur.type == TOK_STAR || p->cur.type == TOK_SLASH) {
        GV_RankTokenType op_tok = p->cur.type;
        next_token(p);

        GV_RankNode *right = parse_factor(p);
        if (!right || p->has_error) return NULL;

        left = node_op(p->arena, op_tok == TOK_STAR ? GV_RANK_MUL : GV_RANK_OP_DIV, left, right, NULL);
        if (!left) return NULL;
    }

    return left;
}

/** @brief expr := term (('+' | '-') term)* */
static GV_RankNode *parse_expr(Parser *p) {
    GV_RankNode *left = parse_term(p);
    if (!left || p->has_error) return left;

    while (p->cur.type == TOK_PLUS || p->cur.type == TOK_MINUS) {
        GV_RankTokenType op_tok = p->cur.type;
        next_token(p);

        GV_RankNode *right = parse_term(p);
        if (!right || p->has_error) return NULL;

        left = node_op(p->arena, op_tok == TOK_PLUS ? GV_RANK_ADD : GV_RANK_OP_SUB, left, right, NULL);
        if (!left) return NULL;
    }

    return left;
}

/** @brief Expression without a root yet; NULL on OOM. */
static GV_RankExpr *rank_expr_new(void) {
    GV_RankExpr *expr = gv_calloc(1, sizeof(GV_RankExpr));
    if (expr && gv_arena_init(&expr->arena, GV_RANK_ARENA_BYTES) != 0) {
        gv_free(expr);
        return NULL;
    }
    return expr;
}

GV_RankExpr *rank_expr_parse(const char *expression) {
    if (!expression) return NULL;
    GV_RankExpr *expr = rank_expr_new();
    if (!expr) return NULL;

    Parser parser;
    memset(&parser, 0, sizeof(parser));
    parser.src = expression;
    parser.arena = &expr->arena;
    next_token(&parser);
    expr->root = parse_expr(&parser);
    if (parser.has_error || !expr->root || parser.cur.type != TOK_EOF) {
        rank_expr_destroy(expr);
        return NULL;
    }
    return expr;
}

GV_RankExpr *rank_expr_create_weighted(size_t n, const char **signal_names,
                                          const double *weights) {
    if (n == 0 || !signal_names || !weights) return NULL;
    GV_RankExpr *expr = rank_expr_new();
    if (!expr) return NULL;

    for (size_t i = 0; i < n; i++) {
        GV_RankNode *w = signal_names[i] ? node_const(&expr->arena, weights[i]) : NULL;
        GV_RankNode *s = w ? node_signal(&expr->arena, signal_names[i]) : NULL;
        GV_RankNode *term = s ? node_op(&expr->arena, GV_RANK_MUL, w, s, NULL) : NULL;
        if (term && i > 0) term = node_op(&expr->arena, GV_RANK_ADD, expr->root, term, NULL);
        if (!term) {
            rank_expr_destroy(expr);
            return NULL;
        }
        expr->root = term;
    }
    return expr;
}

void rank_expr_destroy(GV_RankExpr *expr) {
    if (!expr) return;
    gv_arena_fini(&expr->arena);
    gv_free(expr);
}

/** Value of the named signal in @p signals, or 0.0 if absent. */
static double lookup_signal(const char *name, const GV_RankSignal *signals, size_t signal_count) {
    if (signals) {
        for (size_t i = 0; i < signal_count; i++) {
            if (signals[i].name && strcmp(signals[i].name, name) == 0) {
                return signals[i].value;
            }
        }
    }
    return 0.0;
}

static double eval_node(const GV_RankNode *n, float vector_score,
                        const GV_RankSignal *signals, size_t signal_count) {
    if (!n) return 0.0;
    switch ((int)n->op) {
    case GV_RANK_OP_CONST:
        return n->operand.constant;
    case GV_RANK_OP_SCORE:
        return (double)vector_score;
    case GV_RANK_OP_SIGNAL:
        return lookup_signal(n->operand.signal_name, signals, signal_count);
    default:
        break;
    }

    double a = eval_node(n->operand.children.left, vector_score, signals, signal_count);
    double b = n->operand.children.right
        ? eval_node(n->operand.children.right, vector_score, signals, signal_count) : 0.0;
    double c = n->operand.children.third
        ? eval_node(n->operand.children.third, vector_score, signals, signal_count) : 0.0;
    switch ((int)n->op) {
    case GV_RANK_ADD:          return a + b;
    case GV_RANK_OP_SUB:       return a - b;
    case GV_RANK_MUL:          return a * b;
    case GV_RANK_OP_DIV:       return a / b;
    case GV_RANK_MAX:          return a > b ? a : b;
    case GV_RANK_MIN:          return a < b ? a : b;
    case GV_RANK_POW:          return pow(a, b);
    case GV_RANK_LOG:          return a > 0.0 ? log(a) : 0.0;
    case GV_RANK_NEG:          return -a;
    case GV_RANK_CLAMP:        return a < b ? b : a > c ? c : a;
    case GV_RANK_LINEAR:       return b * a + c;
    default:                   break;
    }
    if (c <= 0.0) return 0.0;
    double z = (a - b) / c;
    if (n->op == GV_RANK_DECAY_EXP) return exp(-fabs(z));
    if (n->op == GV_RANK_DECAY_GAUSS) return exp(-0.5 * z * z);
    return fabs(z) >= 1.0 ? 0.0 : 1.0 - fabs(z);
}

/** @brief Append the signals below @p n that are not in names[0..count); returns the new count. */
static size_t collect_signals(const GV_RankNode *n, const char **names, size_t max, size_t count) {
    if (!n || (int)n->op == GV_RANK_OP_CONST || (int)n->op == GV_RANK_OP_SCORE) return count;
    if ((int)n->op == GV_RANK_OP_SIGNAL) {
        for (size_t i = 0; i < count && i < max; i++) {
            if (strcmp(names[i], n->operand.signal_name) == 0) return count;
        }
        if (count < max) names[count] = n->operand.signal_name;
        return count + 1;
    }
    count = collect_signals(n->operand.children.left, names, max, count);
    count = collect_signals(n->operand.children.right, names, max, count);
    return collect_signals(n->operand.children.third, names, max, count);
}

size_t rank_expr_signals(const GV_RankExpr *expr, const char **names, size_t max) {
    if (!expr || (max > 0 && !names)) return 0;
    return collect_signals(expr->root, names, max, 0);
}

double rank_expr_eval(const GV_RankExpr *expr, float vector_score,
                         const GV_RankSignal *signals, size_t signal_count) {
    if (!expr || !expr->root) return 0.0;
    return eval_node(expr->root, vector_score, signals, signal_count);
}

/** Internal candidate used during re-ranking. */
typedef struct {
    size_t index;
    float  vector_score;
    double final_score;
} RankCandidate;

/** Order candidates by final score descending, then by search rank. */
static int compare_ranked_desc(const void *a, const void *b) {
    const RankCandidate *ca = (const RankCandidate *)a;
    const RankCandidate *cb = (const RankCandidate *)b;
    if (cb->final_score > ca->final_score) return 1;
    if (cb->final_score < ca->final_score) return -1;
    return (ca->index > cb->index) - (ca->index < cb->index);
}

int rank_search(const void *db, const float *query, size_t dimension,
                   size_t k, size_t oversample, int distance_type,
                   const GV_RankExpr *expr,
                   const GV_RankSignal *per_vector_signals,
                   size_t signal_stride, GV_RankedResult *results) {
    if (!db || !query || k == 0 || !results || !expr) return -1;

    const GV_Database *database = (const GV_Database *)db;
    (void)dimension;

    size_t fetch_k = oversample > 0 ? oversample : k * GV_RANK_DEFAULT_OVERSAMPLE_FACTOR;
    if (fetch_k < k) fetch_k = k;

    GV_SearchResult *search_results =
        (GV_SearchResult *)gv_calloc(fetch_k, sizeof(GV_SearchResult));
    if (!search_results) return -1;

    int found = db_search_scored(database, query, fetch_k, search_results,
                                 (GV_DistanceType)distance_type);
    if (found <= 0) {
        gv_free(search_results);
        return found < 0 ? -1 : 0;
    }

    size_t arena_mark = gv_tls_arena_mark();
    int candidates_on_heap = 0;
    RankCandidate *candidates = (RankCandidate *)gv_tls_alloc_or_heap(
        (size_t)found * sizeof(RankCandidate), sizeof(RankCandidate), &candidates_on_heap);
    if (!candidates) {
        gv_free(search_results);
        return -1;
    }

    size_t row_count = db_count(database);
    for (int i = 0; i < found; i++) {
        float similarity = gv_distance_to_similarity(search_results[i].distance,
                                                     (GV_DistanceType)distance_type);

        size_t id = search_results[i].id;
        candidates[i].index = id;
        candidates[i].vector_score = similarity;

        const GV_RankSignal *signals = NULL;
        size_t sig_count = 0;
        if (per_vector_signals && signal_stride > 0 && id < row_count) {
            signals = per_vector_signals + id * signal_stride;
            sig_count = signal_stride;
        }

        candidates[i].final_score = rank_expr_eval(expr, similarity,
                                                       signals, sig_count);
    }

    gv_free(search_results);

    size_t result_count = gv_topk_select(candidates, (size_t)found, sizeof(RankCandidate), k,
                                         compare_ranked_desc);
    for (size_t i = 0; i < result_count; i++) {
        results[i].index        = candidates[i].index;
        results[i].final_score  = (float)candidates[i].final_score;
        results[i].vector_score = candidates[i].vector_score;
    }

    gv_tls_free_or_heap(candidates, candidates_on_heap);
    gv_tls_arena_rewind(arena_mark);

    return (int)result_count;
}
