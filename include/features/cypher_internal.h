/**
  * @file cypher_internal.h
  * @brief Internal Cypher engine types, macros and cross-file prototypes.
  *
  * Shared between cypher_frontend.c (lexer + parser), cypher_match.c (pattern
  * matching), cypher_project.c (WITH and RETURN) and cypher.c (values, clauses).
  * Not a public API; do not include outside the Cypher engine.
  */
#ifndef GV_FEATURES_CYPHER_INTERNAL_H
#define GV_FEATURES_CYPHER_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "core/arena.h"
#include "features/cypher.h"
#include "features/query_rows.h"

#define CY_MAXPROP  16
#define CY_MAXNODE  8
#define CY_MAXRET   32
#define CY_MAXSET   16
#define CY_MAXORD   8
#define CY_ERR      256
#define CY_MAX_RECURSION_DEPTH 256
#define CY_MAX_RETRIES 64
#define CY_MAX_TOKENS  4096
#define CY_CHAIN_PARTS 16 /**< more than the bits in CY_MAX_TOKENS */

typedef enum {
    T_EOF, T_LP, T_RP, T_LB, T_RB, T_LC, T_RC, T_COLON, T_COMMA, T_DOT,
    T_EQ, T_NE, T_LT, T_GT, T_LE, T_GE, T_ARROW_R, T_ARROW_L, T_DASH,
    T_PIPE, T_STAR, T_PLUS, T_SLASH, T_PERCENT, T_PARAM, T_IDENT, T_STRING, T_NUMBER
} Tk;

typedef struct { Tk t; char *s; } Tok;
typedef struct { Tok *v; size_t n, cap, pos; size_t depth, retries; char err[CY_ERR]; } Lex;

#define CY_MAXLABEL 4
struct Opd;
/** Inline { key: value } constraints. With an expression pe the value pv is computed per input row; NULL is null. */
typedef struct {
    char *pk[CY_MAXPROP]; char *pv[CY_MAXPROP]; struct Opd *pe[CY_MAXPROP]; size_t np;
} Props;
typedef struct {
    char *var; char *label;
    char *labels[CY_MAXLABEL]; size_t nlabels;
    Props props;
} Node;
typedef struct { char *var; char *type; int dir; int varlen; int minh, maxh;
                 char *types[8]; size_t ntypes;
                 Props props; } Rel;
#define CY_VARLEN_MAX 1000000000
typedef struct { Node node[CY_MAXNODE]; Rel rel[CY_MAXNODE]; size_t nn; } Pattern;

typedef enum { OPD_VAR, OPD_PROP, OPD_LIT, OPD_TYPE, OPD_FUNC, OPD_BIN, OPD_NEG, OPD_CASE, OPD_PARAM,
               OPD_LIST, OPD_INDEX, OPD_LISTCOMP, OPD_PATCOMP, OPD_MAP,
               OPD_PRED } OpdK;
struct Expr;
typedef struct Opd {
    OpdK k;
    char *var, *prop, *lit;
    char *fname; struct Opd **args; size_t nargs;
    char binop; struct Opd *l, *r;
    struct Expr **cw; struct Opd **ct; size_t ncase; struct Opd *celse;
    char *lcvar; struct Opd *lclist; struct Expr *lcwhere; struct Opd *lcproj;
    Pattern *pcpat; struct Expr *pcwhere; struct Opd *pcproj;
    char **mk; size_t nmk;
    int littype;
} Opd;
#define CY_LTAG '\x02'
#define CY_LSEP '\x1f'
#define CY_MTAG '\x05'
#define CY_MKV  '\x06'
#define CY_MPAIR '\x07'

typedef enum { EX_OR, EX_AND, EX_XOR, EX_NOT, EX_CMP, EX_EXISTS } ExK;
typedef enum { C_EQ, C_NE, C_LT, C_GT, C_LE, C_GE, C_CONTAINS, C_STARTS, C_ENDS,
               C_IN, C_ISNULL, C_ISNOTNULL, C_TRUTHY } Cmp;
typedef struct Expr { ExK k; struct Expr *l, *r; Cmp op; Opd a, b;
                      Pattern *pat; } Expr;

typedef enum { AG_NONE, AG_COUNT, AG_COUNTSTAR, AG_COLLECT, AG_SUM, AG_AVG, AG_MIN, AG_MAX, AG_STDEV, AG_STDEVP, AG_PCTCONT, AG_PCTDISC } Agg;
typedef struct { Agg agg; int distinct; Opd opd; char *alias; double aggarg; } Ret;
typedef struct { Ret by; int desc; } Ord;
typedef struct { char *var; char *prop; Opd *valexpr; } SetItem;


/** A variable of a row: a node (id), a relationship (id, type in pred) or a value (pred; NULL is null). */
typedef struct {
    const char *var;    /**< interned for the query */
    const char *pred;
    uint64_t id;
    uint8_t is_rel, is_val;
    uint8_t tmp;        /**< pred is a scratch buffer: copy it to keep the row */
} Bind;
typedef struct { Bind *b; size_t n, cap; } Row;
typedef struct { Row *r; size_t n, cap; } RowSet; /**< rows live in the query arena */

/** State of one running query. */
typedef struct {
    GV_CypherEngine *eng;
    GV_KnowledgeGraph *kg;
    GV_Arena mem;                              /**< rows and strings kept between clauses */
    const char **names; size_t nnames, cnames; /**< interned variable names */
    int writes, oom;
    uint64_t fails;                            /**< gv_alloc_failures() when the query began */
    int dry;                                   /**< parse and check only: no clause sees a row */
    char *err;                                 /**< CY_ERR bytes */
} CyQuery;

typedef enum { CT_NULL, CT_INT, CT_FLOAT, CT_BOOL, CT_STR } CyType;
/** A scalar; a string is borrowed from the graph, the query or the row unless own is set. */
typedef struct { CyType t; long long i; double f; const char *s; char *own; } CyVal;
/** A number; i holds it too when exact is set, which it is for every whole number in range. */
typedef struct { double d; long long i; int exact; } CyNum;

/** WITH or RETURN: items, then DISTINCT, ORDER BY, SKIP, LIMIT and (WITH only) WHERE. */
typedef struct {
    Ret item[CY_MAXRET + CY_MAXORD]; size_t ni;
    size_t nhide;                              /**< items after ni computed only for ORDER BY */
    int distinct, star, with;
    Ord ord[CY_MAXORD]; size_t no;
    int has_skip, has_limit; Opd skip, limit;
    Expr *where;
} CyProj;

/** Texts it owns; a failure to store one leaves the query out of memory. */
typedef struct { char **v; size_t n, cap; } CyTexts;

/** Receives one matched row, valid during the call; returns nonzero to stop matching. */
typedef int (*CyRowFn)(void *ctx, const Row *row);

/** One MATCH clause. With @c count set, matches are only counted. */
typedef struct {
    Pattern *pats; char *const *pvars; size_t npat;
    const Expr *where;
    int optional;
    CyRowFn fn; void *ctx;
    size_t *count;
} CyMatch;

void cy_lex_free(Lex *lx);
int cy_tokenize(Lex *lx, const char *q);
Tok *cy_pk(Lex *lx);
Tok *cy_adv(Lex *lx);
int cy_kw(const Tok *t, const char *k);
/** Move past the current token when it is a @p t; whether it was. */
int cy_skip(Lex *lx, Tk t);
/** Move past the current token when it is the keyword @p k; whether it was. */
int cy_skip_kw(Lex *lx, const char *k);
int cy_eat(Lex *lx, Tk t, const char *w);
int cy_eat_word(Lex *lx, const char *word);
/** The name at the current token, or NULL with the error "expected @p what". */
const char *cy_eat_name(Lex *lx, const char *what);
/** Set the parse error to @p what; gives -1. */
int cy_lex_fail(Lex *lx, const char *what);
/** The @p n bytes at @p s as a string, or NULL. */
char *cy_dupn(const char *s, size_t n);
void cy_opd_clear(Opd *o);
void cy_setitem_free(SetItem *s);
int cy_parse_pattern(Lex *lx, Pattern *p);
void cy_pattern_clear(Pattern *p);
Opd *cy_parse_add(Lex *lx);
int cy_parse_operand(Lex *lx, Opd *o);
Expr *cy_parse_or(Lex *lx);
/** Parse an optional WHERE into @p out, left alone when there is none; 0 or -1. */
int cy_parse_where(Lex *lx, Expr **out);
int cy_parse_value(Lex *lx, Opd *o);
int cy_agg_has_pct(Agg a);
/** Whether @p fn is any, all, none or single. */
int cy_is_list_pred(const char *fn);
void cy_expr_free(Expr *e);
const char *cy_param_lookup(const char *name);
CyQuery *cy_query(void);
int cy_failed(void);
int cy_fail(const char *what);
/** Make room for one more element past @p n in the array at @p arr, as gv_array_reserve; 0, or -1 with the query out of memory. */
static inline int cy_reserve(void *arr, size_t size, size_t n, size_t *cap) {
    if (gv_array_reserve(arr, size, n, cap) == 0) return 0;
    cy_query()->oom = 1;
    return -1;
}
/** Append @p text, which @p t then owns; 0, or -1 when it is NULL or there is no room, with @p text freed. */
int cy_texts_add(CyTexts *t, char *text);
void cy_texts_free(CyTexts *t);
const char *cy_intern(const char *var);
Bind *cy_row_find(const Row *row, const char *var);
int cy_row_push(Row *row, Bind b);
int cy_row_bind_val(Row *row, const char *var, const char *val);
Row cy_row_copy(const Row *s);
void cy_row_free(Row *row);
int cy_rs_push(RowSet *rs, const Row *row);
void cy_rs_free(RowSet *rs);
CyVal cy_eval_val(const Opd *o, const Row *row);
void cy_val_free(CyVal *v);
int cy_val_num(const CyVal *v, double *d);
int cy_num_of(const char *s, CyNum *n);
int cy_num_cmp(const CyNum *a, const CyNum *b);
int cy_val_exact(const CyVal *v, CyNum *n);
int cy_val_cmp(const CyVal *a, const CyVal *b);
char *cy_val_render(const CyVal *v);
int cy_is_num(const char *s, double *d);
char *cy_fmt_num(double v);
const char *cy_ref(const Opd *o, const Row *row, int *found);
char *cy_val_of(const Opd *o, const Row *row);
char *cy_finalize(char *v);
/** Whether @p s is the text of a list. */
int cy_is_list(const char *s);
/** Elements of the list text @p s; none when it is no list or memory runs out. */
CyTexts cy_list_split(const char *s);
char *cy_list_encode(char *const *elems, size_t n);
char *cy_path_encode(char *const *nodes, size_t nn, char *const *rels, size_t nr);
int cy_eval_expr(const Expr *e, const Row *row);
void cy_props_resolve(Props *p, const Row *row);
int cy_match(const CyMatch *req, const Row *rows, size_t n);
/** Match callback that sets the int behind @p ctx and stops at the first match. */
int cy_match_found(void *ctx, const Row *row);
/** Whether every variable of @p o is in @p row; -1 when it has scopes of its own. */
int cy_opd_bound(const Opd *o, const Row *row);
typedef struct CyProjRun CyProjRun;
int cy_parse_projection(Lex *lx, CyProj *p, int with);
void cy_proj_clear(CyProj *p);
int cy_proj_expand_star(CyProj *p, const char *const *scope, size_t n, char *err);
const char *cy_proj_name(const CyProj *p, size_t i);
int cy_proj_counts_matches(const CyProj *p, const CyMatch *req);
CyProjRun *cy_proj_begin(CyProj *p);
int cy_proj_push(void *run, const Row *row);
void cy_proj_count(CyProjRun *run, size_t n);
/** The value whose @p k smallest rows are wanted, or NULL when that is not the question. */
const Opd *cy_proj_smallest(const CyProjRun *run, size_t *k);
int cy_proj_end(CyProjRun *run, RowSet *rows, GV_CypherResult *res);
void cy_proj_free(CyProjRun *run);
/** With an index for the distance @p by: rows of @p in with the ordered node bound to the nearest matches of @p m. 1, or 0 to match all. */
int cy_nearest(const Opd *by, size_t k, const CyMatch *m, const RowSet *in, RowSet *out);
/** Hits of index args[0] for the count args[1] and vector args[2], bound to the yielded node, score and distance names (NULL to leave out). */
int cy_nearest_call(const Opd args[3], const char *const yield[3], const RowSet *in, RowSet *out);

#endif /* GV_FEATURES_CYPHER_INTERNAL_H */
