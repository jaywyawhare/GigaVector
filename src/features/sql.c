#include <ctype.h>
#include "core/memory.h"
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "features/sql.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "search/distance.h"
#include "schema/metadata.h"
#include "storage/soa_storage.h"
#include "core/utils.h"
#include "features/sql_internal.h"
#include "features/query_rows.h"
#include "core/id_bitmap.h"
#include "core/numfmt.h"
#include "multimodal/metadata_index.h"
#include "search/filter.h"

/** @brief Advance past one UTF-8 encoded character starting at @p p. */
static const char *sql_utf8_next(const char *p)
{
    p++;
    while ((*p & 0xC0) == 0x80) p++;
    return p;
}

/** @brief SQL LIKE match of @p s against @p pat: '%' any run, '_' one character, no allocation. */
static int sql_like_match(const char *s, const char *pat)
{
    const char *star_p = NULL, *star_s = NULL;
    while (*s) {
        if (*pat == '%') {
            while (*pat == '%') pat++;
            if (!*pat) return 1;
            star_p = pat;
            star_s = s;
        } else if (*pat == '_' || (*pat && *pat == *s)) {
            s = *pat == '_' ? sql_utf8_next(s) : s + 1;
            pat++;
        } else if (star_p) {
            pat = star_p;
            star_s = sql_utf8_next(star_s);
            s = star_s;
        } else {
            return 0;
        }
    }
    while (*pat == '%') pat++;
    return *pat == 0;
}

/** @brief Result of "@p a op @p b" for one of the six comparison operators; 0 for any other. */
static int sql_cmp_holds(GV_SQLCmpOp op, double a, double b)
{
    switch (op) {
    case GV_SQL_CMP_EQ: return a == b;
    case GV_SQL_CMP_NE: return a != b;
    case GV_SQL_CMP_LT: return a <  b;
    case GV_SQL_CMP_LE: return a <= b;
    case GV_SQL_CMP_GT: return a >  b;
    case GV_SQL_CMP_GE: return a >= b;
    default: return 0;
    }
}

static int sql_eval_where(const GV_SQLWhere *w, const GV_Vector *vec)
{
    if (!w) return 1;

    switch (w->type) {
    case GV_SQL_WHERE_AND: {
        int l = sql_eval_where(w->left, vec);
        if (l <= 0) return l;
        return sql_eval_where(w->right, vec);
    }
    case GV_SQL_WHERE_OR: {
        int l = sql_eval_where(w->left, vec);
        if (l < 0) return l;
        if (l == 1) return 1;
        return sql_eval_where(w->right, vec);
    }
    case GV_SQL_WHERE_NOT: {
        int v = sql_eval_where(w->child, vec);
        if (v < 0) return v;
        return v ? 0 : 1;
    }
    case GV_SQL_WHERE_CMP: {
        const char *meta_val = vector_get_metadata(vec, w->field);

        if (w->op == GV_SQL_CMP_IS_NULL)     return meta_val ? 0 : 1;
        if (w->op == GV_SQL_CMP_IS_NOT_NULL) return meta_val ? 1 : 0;

        if (!meta_val) return 0;

        if (w->op == GV_SQL_CMP_IN) {
            for (size_t i = 0; i < w->list_count; i++) {
                if (w->list_is_numeric[i]) {
                    char *endptr = NULL;
                    double v = gv_strtod_c(meta_val, &endptr);
                    if (endptr != meta_val && v == w->list_nums[i]) return 1;
                } else if (strcmp(meta_val, w->list_values[i]) == 0) {
                    return 1;
                }
            }
            return 0;
        }

        if (w->op == GV_SQL_CMP_BETWEEN) {
            if (w->is_numeric && w->is_numeric2) {
                char *endptr = NULL;
                double v = gv_strtod_c(meta_val, &endptr);
                if (endptr == meta_val) return 0;
                return (v >= w->num_value && v <= w->num_value2) ? 1 : 0;
            }
            return (strcmp(meta_val, w->value) >= 0 &&
                    strcmp(meta_val, w->value2) <= 0) ? 1 : 0;
        }

        if (w->op == GV_SQL_CMP_LIKE)
            return w->value ? sql_like_match(meta_val, w->value) : 0;

        if (w->is_numeric) {
            char *endptr = NULL;
            double v = gv_strtod_c(meta_val, &endptr);
            return endptr != meta_val && sql_cmp_holds(w->op, v, w->num_value);
        }
        return sql_cmp_holds(w->op, strcmp(meta_val, w->value), 0);
    }
    }
    return 0;
}

typedef struct {
    char  *s;
    size_t len;
    size_t cap;
    int    oom;
} SqlStr;

static void sql_str_put(SqlStr *b, const char *p, size_t n)
{
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 64;
        while (nc < b->len + n + 1) nc *= 2;
        char *t = (char *)gv_realloc(b->s, nc);
        if (!t) { b->oom = 1; return; }
        b->s = t;
        b->cap = nc;
    }
    memcpy(b->s + b->len, p, n);
    b->len += n;
    b->s[b->len] = '\0';
}

static void sql_str_cat(SqlStr *b, const char *p) { sql_str_put(b, p, strlen(p)); }

/** @brief True when @p field lexes as a single non-keyword identifier in the filter_parse() grammar. */
static int sql_filter_ident_ok(const char *field)
{
    static const char *const kws[] = { "AND", "OR", "NOT", "CONTAINS", "PREFIX", "IN",
                                       "BETWEEN", "GEORADIUS", "GEOBBOX", "IS", "NULL" };
    if (!field || !(isalpha((unsigned char)field[0]) || field[0] == '_')) return 0;
    for (const char *p = field + 1; *p; p++)
        if (!(isalnum((unsigned char)*p) || *p == '_' || *p == '.')) return 0;
    for (size_t i = 0; i < sizeof(kws) / sizeof(kws[0]); i++)
        if (sql_kw_match(field, strlen(field), kws[i])) return 0;
    return 1;
}

/** @brief Append @p v as a filter NUMBER token; 0 when it has no exact spelling. */
static int sql_filter_put_num(SqlStr *b, double v)
{
    char nb[64];
    int n = gv_snprintf_c(nb, sizeof(nb), "%.17g", v);
    int i = 0, digits = 0;
    if (n <= 0 || (size_t)n >= sizeof(nb)) return 0;
    if (nb[0] == '-') i++;
    while (i < n && isdigit((unsigned char)nb[i])) { i++; digits++; }
    if (i < n && nb[i] == '.') {
        i++;
        while (i < n && isdigit((unsigned char)nb[i])) { i++; digits++; }
    }
    if (!digits) return 0;
    if (i < n && (nb[i] == 'e' || nb[i] == 'E')) {
        i++;
        if (i < n && (nb[i] == '+' || nb[i] == '-')) i++;
        if (i >= n || !isdigit((unsigned char)nb[i])) return 0;
        while (i < n && isdigit((unsigned char)nb[i])) i++;
    }
    if (i != n) return 0;
    if (gv_strtod_c(nb, NULL) != v) return 0;
    sql_str_put(b, nb, (size_t)n);
    return 1;
}

static void sql_filter_put_quoted(SqlStr *b, const char *s, size_t n)
{
    sql_str_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '"' || s[i] == '\\') sql_str_put(b, "\\", 1);
        sql_str_put(b, &s[i], 1);
    }
    sql_str_put(b, "\"", 1);
}

/** @brief Render one comparison with filter_parse() semantics identical to sql_eval_where(); 0 when not expressible. */
static int sql_filter_cmp(const GV_SQLWhere *w, SqlStr *b)
{
    static const char *const ops[] = { "==", "!=", "<", "<=", ">", ">=" };
    if (!sql_filter_ident_ok(w->field)) return 0;
    switch (w->op) {
    case GV_SQL_CMP_EQ: case GV_SQL_CMP_NE: case GV_SQL_CMP_LT:
    case GV_SQL_CMP_LE: case GV_SQL_CMP_GT: case GV_SQL_CMP_GE:
        sql_str_cat(b, w->field);
        sql_str_cat(b, " ");
        sql_str_cat(b, ops[w->op - GV_SQL_CMP_EQ]);
        sql_str_cat(b, " ");
        if (w->is_numeric) return sql_filter_put_num(b, w->num_value);
        if (!w->value || (w->op != GV_SQL_CMP_EQ && w->op != GV_SQL_CMP_NE)) return 0;
        sql_filter_put_quoted(b, w->value, strlen(w->value));
        return 1;
    case GV_SQL_CMP_IN:
        if (w->list_count == 0) return 0;
        sql_str_cat(b, "(");
        for (size_t i = 0; i < w->list_count; i++) {
            if (i) sql_str_cat(b, " OR ");
            sql_str_cat(b, w->field);
            sql_str_cat(b, " == ");
            if (w->list_is_numeric[i]) {
                if (!sql_filter_put_num(b, w->list_nums[i])) return 0;
            } else {
                if (!w->list_values[i]) return 0;
                sql_filter_put_quoted(b, w->list_values[i], strlen(w->list_values[i]));
            }
        }
        sql_str_cat(b, ")");
        return 1;
    case GV_SQL_CMP_BETWEEN:
        if (!w->is_numeric || !w->is_numeric2) return 0;
        sql_str_cat(b, "(");
        sql_str_cat(b, w->field);
        sql_str_cat(b, " >= ");
        if (!sql_filter_put_num(b, w->num_value)) return 0;
        sql_str_cat(b, " AND ");
        sql_str_cat(b, w->field);
        sql_str_cat(b, " <= ");
        if (!sql_filter_put_num(b, w->num_value2)) return 0;
        sql_str_cat(b, ")");
        return 1;
    case GV_SQL_CMP_LIKE: {
        if (!w->value) return 0;
        size_t vlen = strlen(w->value);
        int pre = vlen > 0 && w->value[0] == '%';
        int suf = vlen > 1 && w->value[vlen - 1] == '%';
        for (size_t i = (size_t)pre; i + (size_t)suf < vlen; i++)
            if (w->value[i] == '%' || w->value[i] == '_') return 0;
        sql_str_cat(b, w->field);
        if (pre && suf) {
            sql_str_cat(b, " CONTAINS ");
            sql_filter_put_quoted(b, w->value + 1, vlen - 2);
        } else if (suf) {
            sql_str_cat(b, " PREFIX ");
            sql_filter_put_quoted(b, w->value, vlen - 1);
        } else if (!pre && vlen > 0) {
            sql_str_cat(b, " == ");
            sql_filter_put_quoted(b, w->value, vlen);
        } else {
            return 0;
        }
        return 1;
    }
    default:
        return 0;
    }
}

/**
 * @brief Translate @p w into a filter_parse() expression matching a superset of its rows.
 * @param exact set when the expression matches exactly the rows sql_eval_where() accepts
 * @return heap string, or NULL when nothing is expressible or on OOM
 */
static char *sql_where_to_filter(const GV_SQLWhere *w, int *exact)
{
    *exact = 0;
    if (!w) return NULL;
    SqlStr b = { NULL, 0, 0, 0 };
    if (w->type == GV_SQL_WHERE_CMP) {
        if (!sql_filter_cmp(w, &b) || b.oom) { gv_free(b.s); return NULL; }
        *exact = 1;
        return b.s;
    }
    int le = 0, re = 0;
    char *l = sql_where_to_filter(w->type == GV_SQL_WHERE_NOT ? w->child : w->left, &le);
    char *r = w->type == GV_SQL_WHERE_NOT ? NULL : sql_where_to_filter(w->right, &re);
    if (w->type == GV_SQL_WHERE_AND && (!l || !r)) {
        char *one = l ? l : r;
        gv_free(l == one ? r : l);
        return one;
    }
    if (!l || (w->type == GV_SQL_WHERE_OR && !r) || (w->type == GV_SQL_WHERE_NOT && !le)) {
        gv_free(l); gv_free(r);
        return NULL;
    }
    if (w->type == GV_SQL_WHERE_NOT) {
        sql_str_cat(&b, "NOT (");
        sql_str_cat(&b, l);
        sql_str_cat(&b, ")");
        *exact = 1;
    } else {
        sql_str_cat(&b, "(");
        sql_str_cat(&b, l);
        sql_str_cat(&b, w->type == GV_SQL_WHERE_AND ? ") AND (" : ") OR (");
        sql_str_cat(&b, r);
        sql_str_cat(&b, ")");
        *exact = le && re;
    }
    gv_free(l); gv_free(r);
    if (b.oom) { gv_free(b.s); *exact = 0; return NULL; }
    return b.s;
}

typedef struct {
    size_t *ids;
    size_t  n;
    size_t  cap;
} SqlIdSet;

static int sql_idset_push(SqlIdSet *s, size_t id)
{
    if (s->n == s->cap) {
        size_t nc = s->cap ? s->cap * 2 : 64;
        size_t *t = (size_t *)gv_realloc(s->ids, nc * sizeof(size_t));
        if (!t) return -1;
        s->ids = t;
        s->cap = nc;
    }
    s->ids[s->n++] = id;
    return 0;
}

/** @brief Rows that hold @p value under @p field, for the caller to free. */
static GV_IdBitmap *sql_value_rows(const GV_Database *db, const char *field, const char *value)
{
    const GV_IdBitmap *rows = metadata_index_query_bitmap(db->metadata_index, field, value);
    return rows ? gv_id_bitmap_clone(rows) : gv_id_bitmap_create();
}

/** @brief Filter for @p w, or NULL when it has none; *@p exact as for sql_where_to_filter(). */
static GV_Filter *sql_where_filter(const GV_Database *db, const GV_SQLWhere *w, int *exact)
{
    *exact = 0;
    char *expr = w && db->metadata_index ? sql_where_to_filter(w, exact) : NULL;
    GV_Filter *filter = expr ? filter_parse(expr) : NULL;
    gv_free(expr);
    return filter;
}

/** @brief Superset of the rows that match @p w whose fields cannot be named in a filter; NULL when only a scan finds them. */
static GV_IdBitmap *sql_named_rows(const GV_Database *db, const GV_SQLWhere *w)
{
    if (!w || !db->metadata_index || w->type == GV_SQL_WHERE_NOT) return NULL;
    if (w->type == GV_SQL_WHERE_CMP) {
        if (!w->field) return NULL;
        if (w->op == GV_SQL_CMP_EQ && !w->is_numeric && w->value) return sql_value_rows(db, w->field, w->value);
        if (w->op != GV_SQL_CMP_IN || w->list_count == 0) return NULL;
        for (size_t i = 0; i < w->list_count; i++)
            if (w->list_is_numeric[i] || !w->list_values[i]) return NULL;
        GV_IdBitmap *any = sql_value_rows(db, w->field, w->list_values[0]);
        for (size_t i = 1; any && i < w->list_count; i++) {
            const GV_IdBitmap *rows = metadata_index_query_bitmap(db->metadata_index, w->field, w->list_values[i]);
            if (!rows || gv_id_bitmap_or_into(any, rows) == 0) continue;
            gv_id_bitmap_free(any);
            any = NULL;
        }
        return any;
    }
    GV_IdBitmap *l = sql_named_rows(db, w->left), *r = sql_named_rows(db, w->right), *both = NULL;
    if (w->type == GV_SQL_WHERE_AND && (!l || !r)) return l ? l : r;
    if (l && r) both = w->type == GV_SQL_WHERE_AND ? gv_id_bitmap_and(l, r) : gv_id_bitmap_or(l, r);
    gv_id_bitmap_free(l);
    gv_id_bitmap_free(r);
    return both;
}

/** @brief Superset of the rows that match @p w from the metadata index, all of them matches when *@p exact; NULL when only a scan finds them. Caller holds db->rwlock. */
static GV_IdBitmap *sql_index_rows(const GV_Database *db, const GV_SQLWhere *w, const GV_Filter *filter, int *exact)
{
    int whole = 0;
    GV_IdBitmap *rows = filter ? gv_filter_build_bitmap_rows(filter, db->metadata_index, db->soa_storage, &whole) : NULL;
    *exact = *exact && whole;
    return rows ? rows : sql_named_rows(db, w);
}

/** @brief 1 when row @p i is live and matches @p w, 0 when not, -1 on OOM (caller holds db->rwlock). */
static int sql_row_matches_locked(GV_Database *db, const GV_SQLWhere *w, size_t i)
{
    GV_SoAStorage *soa = db->soa_storage;
    if (!soa || i >= soa->count || soa_storage_is_deleted(soa, i)) return 0;
    GV_Vector view;
    if (soa_storage_get_vector_view(soa, i, &view) != 0) return gv_pf_damaged(db->snapshot) ? -1 : 0;
    return sql_eval_where(w, &view);
}

/**
 * @brief Collect up to @p stop_after live rows matching @p w in index order (caller holds db->rwlock).
 * @return 0, or -1 on OOM
 */
static int sql_collect_matches(GV_Database *db, const GV_SQLWhere *w, size_t stop_after,
                               SqlIdSet *out)
{
    const GV_SoAStorage *soa = db->soa_storage;
    int exact, rc = 0;
    GV_Filter *filter = sql_where_filter(db, w, &exact);
    GV_IdBitmap *rows = NULL;
    size_t scan = !w ? soa->count : 0;
    memset(out, 0, sizeof(*out));
    if (filter && stop_after < soa->count) scan = gv_filter_index_values(filter, db->metadata_index) / GV_FILTER_VALUES_PER_ROW;
    for (size_t i = 0; i < soa->count && out->n < stop_after && rc == 0; i++) {
        if (i >= scan && w && !rows) {
            rows = sql_index_rows(db, w, filter, &exact);
            if (!rows) scan = soa->count;
        }
        if (rows) {
            uint64_t id = gv_id_bitmap_next(rows, i);
            if (id >= soa->count) break;
            i = (size_t)id;
        }
        int m = rows && exact ? soa_storage_is_deleted(soa, i) == 0 : sql_row_matches_locked(db, w, i);
        if (m < 0 || (m == 1 && sql_idset_push(out, i) != 0)) rc = -1;
    }
    gv_id_bitmap_free(rows);
    filter_destroy(filter);
    if (rc != 0) { gv_free(out->ids); memset(out, 0, sizeof(*out)); }
    return rc;
}

/** @brief Live members of @p rows; *@p first is the lowest. */
static size_t sql_live_rows(const GV_SoAStorage *soa, const GV_IdBitmap *rows, size_t *first)
{
    uint64_t id = gv_id_bitmap_next(rows, 0);
    while (id < soa->count && soa_storage_is_deleted(soa, (size_t)id) != 0)
        id = gv_id_bitmap_next(rows, id + 1);
    *first = (size_t)id;
    return (size_t)gv_id_bitmap_cardinality(rows);
}

/** @brief Exactly the rows, deleted ones included, that match @p w, or NULL when the index cannot tell. Caller holds db->rwlock. */
static GV_IdBitmap *sql_exact_rows(const GV_Database *db, const GV_SQLWhere *w)
{
    int exact;
    GV_Filter *filter = sql_where_filter(db, w, &exact);
    GV_IdBitmap *rows = filter ? sql_index_rows(db, w, filter, &exact) : NULL;
    filter_destroy(filter);
    if (exact) return rows;
    gv_id_bitmap_free(rows);
    return NULL;
}

/** @brief Number of live rows matching @p w (caller holds db->rwlock); 0, or -1 on OOM. */
static int sql_count_matches(GV_Database *db, const GV_SQLWhere *w, size_t *count)
{
    const GV_SoAStorage *soa = db->soa_storage;
    if (!w) {
        *count = soa->count - soa->deleted_count;
        return 0;
    }
    GV_IdBitmap *rows = sql_exact_rows(db, w);
    if (rows) {
        size_t first;
        *count = sql_live_rows(soa, rows, &first);
        gv_id_bitmap_free(rows);
        return 0;
    }
    SqlIdSet ids;
    if (sql_collect_matches(db, w, SIZE_MAX, &ids) != 0) return -1;
    *count = ids.n;
    gv_free(ids.ids);
    return 0;
}

/** @brief Append @p text as a JSON string. */
static void sql_str_put_json(SqlStr *b, const char *text)
{
    sql_str_put(b, "\"", 1);
    while (text && *text) {
        size_t plain = 0;
        while ((unsigned char)text[plain] >= 0x20 && text[plain] != '"' && text[plain] != '\\') plain++;
        sql_str_put(b, text, plain);
        text += plain;
        if (!*text) break;
        char esc[8], one[2] = { *text++, '\0' };
        size_t len = gv_json_escape(esc, sizeof(esc), one);
        sql_str_put(b, esc, len);
    }
    sql_str_put(b, "\"", 1);
}

/** @brief Heap JSON object of the metadata list @p meta, or NULL on OOM. */
static char *sql_metadata_to_json(const GV_Metadata *meta)
{
    SqlStr b = { NULL, 0, 0, 0 };
    sql_str_cat(&b, "{");
    for (const GV_Metadata *m = meta; m; m = m->next) {
        if (m != meta) sql_str_cat(&b, ",");
        sql_str_put_json(&b, m->key);
        sql_str_cat(&b, ":");
        sql_str_put_json(&b, m->value);
    }
    sql_str_cat(&b, "}");
    if (b.oom) { gv_free(b.s); return NULL; }
    return b.s;
}

struct GV_SQLEngine {
    GV_Database *db;
    pthread_mutex_t mutex;
    uint64_t serial;
    char last_error[GV_SQL_ERROR_SIZE];
};

typedef struct {
    GV_Database *db;
    char last_error[GV_SQL_ERROR_SIZE];
} SqlCtx;

typedef struct {
    uint64_t serial;
    char msg[GV_SQL_ERROR_SIZE];
} SqlTlsError;

static uint64_t sql_next_serial;

static _Thread_local SqlTlsError sql_tls_err;

/** @brief Record a formatted error in the per-call context. */
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
static void sql_set_error(SqlCtx *eng, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(eng->last_error, GV_SQL_ERROR_SIZE, fmt, ap);
    va_end(ap);
}

/** @brief Publish a finished call's error to the engine (under its mutex) and to the calling thread. */
static void sql_publish_error(GV_SQLEngine *eng, const SqlCtx *ctx)
{
    sql_tls_err.serial = eng->serial;
    memcpy(sql_tls_err.msg, ctx->last_error, GV_SQL_ERROR_SIZE);
    pthread_mutex_lock(&eng->mutex);
    memcpy(eng->last_error, ctx->last_error, GV_SQL_ERROR_SIZE);
    pthread_mutex_unlock(&eng->mutex);
}

typedef struct {
    size_t index;
    float distance;
    int has_distance;
} GV_SQLRow;

static const GV_SQLAnn *sql_order_distance_ann(const GV_SQLStmt *stmt)
{
    if (stmt->has_order_ann) return &stmt->order_ann;
    if (stmt->order_field &&
        sql_kw_match(stmt->order_field, strlen(stmt->order_field),
                     "vector_distance") &&
        stmt->has_ann)
        return &stmt->ann;
    return NULL;
}

/** @brief Exact distance of row @p index to the query of @p ann, or @p fallback when the row cannot be read. */
static float sql_ann_distance(const GV_Database *db, const GV_SQLAnn *ann, size_t index, float fallback)
{
    GV_Vector view;
    if (!db->soa_storage || soa_storage_get_vector_view(db->soa_storage, index, &view) != 0) return fallback;
    GV_Vector query = { .data = ann->query_vector, .dimension = ann->query_dim };
    return distance(&view, &query, ann->metric);
}

static float sql_row_vector_distance(GV_Database *db, const GV_SQLStmt *stmt,
                                     const GV_SQLRow *row)
{
    const GV_SQLAnn *ann = sql_order_distance_ann(stmt);
    float known = row->has_distance ? row->distance : 0.0f;
    if (!ann || !ann->query_vector || ann->query_dim == 0 || ann->query_dim != db->dimension) return known;
    return sql_ann_distance(db, ann, row->index, known);
}

/** @brief Heap copy of field @p field of row @p index ("index", "metadata" JSON or a metadata key), or NULL when absent. */
static char *sql_field_dup(GV_Database *db, size_t index, const char *field)
{
    GV_SoAStorage *soa = db->soa_storage;
    if (!soa || !field) return NULL;
    if (sql_kw_match(field, strlen(field), "index")) {
        char b[32];
        snprintf(b, sizeof(b), "%zu", index);
        return gv_dup_cstr(b);
    }
    GV_Vector view;
    if (soa_storage_get_vector_view(soa, index, &view) != 0) return NULL;
    if (sql_kw_match(field, strlen(field), "metadata")) return sql_metadata_to_json(view.metadata);
    const char *val = vector_get_metadata(&view, field);
    return val ? gv_dup_cstr(val) : NULL;
}

/** @brief Whether @p field names a metadata key rather than a value made from the row. */
static int sql_field_is_key(const char *field)
{
    return !sql_kw_match(field, strlen(field), "index") && !sql_kw_match(field, strlen(field), "metadata");
}

/** @brief sql_field_dup() without a copy when @p field is a metadata key; what had to be made is in *@p own, for the caller to free. */
static const char *sql_field_view(GV_Database *db, size_t index, const char *field, char **own)
{
    *own = NULL;
    if (field && sql_field_is_key(field)) return metadata_find(soa_storage_get_metadata(db->soa_storage, index), field);
    return *own = sql_field_dup(db, index, field);
}

typedef struct {
    int     desc;
    double *num;
    const char **str;
    unsigned char *isnum;
} SqlSortKeys;

/** @brief Compare two rows by their precomputed ORDER BY keys (numeric when both parse, else lexical). */
static int sql_key_cmp(void *ctx, size_t a, size_t b)
{
    const SqlSortKeys *k = (const SqlSortKeys *)ctx;
    int c;
    if (k->str && !(k->isnum[a] && k->isnum[b])) {
        c = strcmp(k->str[a] ? k->str[a] : "", k->str[b] ? k->str[b] : "");
        c = (c > 0) - (c < 0);
    } else {
        c = (k->num[a] > k->num[b]) - (k->num[a] < k->num[b]);
    }
    return k->desc ? -c : c;
}

/** @brief Stable ORDER BY permutation of @p n rows; only perm[0..k) is meaningful when k < n. Returns -1 on OOM. */
static int sql_sort_perm(GV_Database *db, const GV_SQLStmt *stmt, const GV_SQLRow *rows,
                         size_t n, size_t k, size_t *perm)
{
    for (size_t i = 0; i < n; i++) perm[i] = i;
    if (!stmt->order_field || n < 2) return 0;
    const char *f = stmt->order_field;
    int by_dist = sql_order_distance_ann(stmt) || sql_kw_match(f, strlen(f), "distance");
    int by_index = !by_dist && sql_kw_match(f, strlen(f), "index");
    SqlSortKeys sk = { stmt->order_desc, NULL, NULL, NULL };
    sk.num = (double *)gv_calloc(n, sizeof(double));
    if (!by_dist && !by_index) {
        sk.str = (const char **)gv_calloc(n, sizeof(char *));
        sk.isnum = (unsigned char *)gv_calloc(n, 1);
    }
    int rc = -1, made = 0;
    if (sk.num && (by_dist || by_index || (sk.str && sk.isnum))) {
        for (size_t i = 0; i < n; i++) {
            if (by_dist) { sk.num[i] = sql_row_vector_distance(db, stmt, &rows[i]); continue; }
            if (by_index) { sk.num[i] = (double)rows[i].index; continue; }
            char *own;
            sk.str[i] = sql_field_view(db, rows[i].index, f, &own);
            made |= own != NULL;
            const char *v = sk.str[i] ? sk.str[i] : "";
            char *e = NULL;
            sk.num[i] = gv_strtod_c(v, &e);
            sk.isnum[i] = e > v;
        }
        rc = gv_idx_topk(perm, n, k, sql_key_cmp, &sk);
    }
    for (size_t i = 0; made && i < n; i++) gv_free((char *)(uintptr_t)sk.str[i]);
    gv_free(sk.num); gv_free(sk.str); gv_free(sk.isnum);
    return rc;
}

/** @brief Stable ORDER BY over @p rows; with a LIMIT only the first offset+limit rows are kept, via a k-heap. */
static void sql_sort_rows(GV_Database *db, const GV_SQLStmt *stmt,
                          GV_SQLRow *rows, size_t *count)
{
    size_t n = *count;
    if (!stmt->order_field || n < 2) return;
    size_t k = n;
    size_t off = stmt->has_offset ? stmt->offset : 0;
    if (!stmt->distinct && stmt->has_limit && off < n && stmt->limit < n - off) k = off + stmt->limit;
    size_t *perm = (size_t *)gv_alloc(n * sizeof(size_t));
    GV_SQLRow *tmp = (GV_SQLRow *)gv_alloc((k ? k : 1) * sizeof(GV_SQLRow));
    if (perm && tmp && sql_sort_perm(db, stmt, rows, n, k, perm) == 0) {
        for (size_t i = 0; i < k; i++) tmp[i] = rows[perm[i]];
        memcpy(rows, tmp, k * sizeof(GV_SQLRow));
        *count = k;
    }
    gv_free(perm);
    gv_free(tmp);
}

/** @brief Apply OFFSET/LIMIT to candidate rows; deferred to the built result when DISTINCT is set. */
static void sql_apply_row_limit(GV_SQLRow *rows, size_t *count,
                                const GV_SQLStmt *stmt)
{
    if (stmt->distinct) return;
    if (stmt->has_offset && stmt->offset > 0) {
        if (stmt->offset >= *count) { *count = 0; return; }
        size_t remaining = *count - stmt->offset;
        memmove(rows, rows + stmt->offset, remaining * sizeof(GV_SQLRow));
        *count = remaining;
    }
    if (stmt->has_limit && *count > stmt->limit) {
        *count = stmt->limit;
    }
}

static char *sql_dup_cell_value(GV_Database *db, const GV_SQLStmt *stmt,
                                const GV_SQLRow *row, const char *col)
{
    char buf[64];
    if (sql_kw_match(col, strlen(col), "distance")) {
        float dist = row->has_distance ? row->distance
                                       : sql_row_vector_distance(db, stmt, row);
        gv_snprintf_c(buf, sizeof(buf), "%g", (double)dist);
        return gv_dup_cstr(buf);
    }
    if (sql_kw_match(col, strlen(col), "metadata")) {
        GV_SoAStorage *soa = db->soa_storage;
        if (!soa) return gv_dup_cstr("{}");
        GV_Metadata *meta = soa_storage_get_metadata(soa, row->index);
        return sql_metadata_to_json(meta);
    }
    char *v = sql_field_dup(db, row->index, col);
    return v ? v : gv_dup_cstr("");
}

static size_t sql_default_column_count(const GV_SQLStmt *stmt, int has_distances)
{
    if (stmt->select_column_count > 0) return stmt->select_column_count;
    return has_distances ? 3 : 2;
}

static char *sql_default_column_name(const GV_SQLStmt *stmt, size_t idx,
                                     int has_distances)
{
    if (stmt->select_column_count > 0)
        return gv_dup_cstr(stmt->select_columns[idx]);
    static const char *const names[] = { "index", "distance", "metadata" };
    return gv_dup_cstr(names[idx > 0 && !has_distances ? 2 : idx]);
}

/** @brief Equality of two result rows' projected cells. */
static int sql_result_rows_eq(void *ctx, size_t a, size_t b)
{
    const GV_SQLResult *r = (const GV_SQLResult *)ctx;
    size_t cc = r->column_count;
    return gv_cells_eq(&r->column_values[a * cc], &r->column_values[b * cc], cc);
}

/** @brief SELECT DISTINCT: drop rows whose projected tuple duplicates an earlier kept row (stable). */
static void sql_apply_distinct(GV_SQLResult *r)
{
    if (r->row_count < 2 || r->column_count == 0) return;
    size_t cc = r->column_count, w = 0;
    GV_InternSet set;
    memset(&set, 0, sizeof(set));
    for (size_t i = 0; i < r->row_count; i++) {
        if (w != i) {
            for (size_t c = 0; c < cc; c++) r->column_values[w*cc+c] = r->column_values[i*cc+c];
            if (r->metadata_jsons) r->metadata_jsons[w] = r->metadata_jsons[i];
            if (r->indices) r->indices[w] = r->indices[i];
            if (r->distances) r->distances[w] = r->distances[i];
        }
        size_t d = gv_intern(&set, gv_hash_cells(&r->column_values[w*cc], cc), w, sql_result_rows_eq, r);
        if (d != w && d != SIZE_MAX) {
            for (size_t c = 0; c < cc; c++) gv_free(r->column_values[w*cc+c]);
            if (r->metadata_jsons) gv_free(r->metadata_jsons[w]);
            continue;
        }
        w++;
    }
    gv_intern_free(&set);
    r->row_count = w;
}

/** @brief Drop result rows outside [offset, offset+limit), freeing their cells and shifting the rest down. */
static void sql_result_apply_limit(GV_SQLResult *r, const GV_SQLStmt *stmt)
{
    size_t n = r->row_count, cc = r->column_count;
    size_t start = stmt->has_offset ? (stmt->offset > n ? n : stmt->offset) : 0;
    size_t keep = n - start;
    if (stmt->has_limit && keep > stmt->limit) keep = stmt->limit;
    if (start == 0 && keep == n) return;
    for (size_t i = 0; i < n; i++) {
        if (i >= start && i < start + keep) continue;
        for (size_t c = 0; c < cc; c++) gv_free(r->column_values[i * cc + c]);
        if (r->metadata_jsons) gv_free(r->metadata_jsons[i]);
    }
    if (start > 0 && keep > 0) {
        memmove(r->column_values, r->column_values + start * cc, keep * cc * sizeof(char *));
        if (r->metadata_jsons) memmove(r->metadata_jsons, r->metadata_jsons + start, keep * sizeof(char *));
        if (r->indices) memmove(r->indices, r->indices + start, keep * sizeof(size_t));
        if (r->distances) memmove(r->distances, r->distances + start, keep * sizeof(float));
    }
    r->row_count = keep;
}

static int sql_build_select_result(SqlCtx *eng, const GV_SQLStmt *stmt,
                                   GV_SQLRow *rows, size_t row_count,
                                   int has_distances, GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    size_t col_count = sql_default_column_count(stmt, has_distances);

    memset(result, 0, sizeof(*result));
    result->row_count = row_count;
    result->column_count = col_count;
    result->column_names = (char **)gv_calloc(col_count, sizeof(char *));
    result->indices = (size_t *)gv_calloc(row_count ? row_count : 1, sizeof(size_t));
    result->metadata_jsons =
        (char **)gv_calloc(row_count ? row_count : 1, sizeof(char *));
    result->column_values =
        (char **)gv_calloc((row_count ? row_count : 1) * col_count, sizeof(char *));
    if (has_distances)
        result->distances = (float *)gv_calloc(row_count ? row_count : 1, sizeof(float));

    if (!result->column_names || !result->indices || !result->metadata_jsons ||
        !result->column_values ||
        (has_distances && !result->distances))
        goto oom;

    for (size_t c = 0; c < col_count; c++) {
        result->column_names[c] = sql_default_column_name(stmt, c, has_distances);
        if (!result->column_names[c]) goto oom;
    }

    for (size_t i = 0; i < row_count; i++) {
        result->indices[i] = rows[i].index;
        if (has_distances)
            result->distances[i] = rows[i].has_distance
                                       ? rows[i].distance
                                       : sql_row_vector_distance(db, stmt, &rows[i]);

        for (size_t c = 0; c < col_count; c++) {
            const char *col = result->column_names[c];
            result->column_values[i * col_count + c] =
                sql_dup_cell_value(db, stmt, &rows[i], col);
            if (!result->column_values[i * col_count + c]) goto oom;
        }
    }
    if (stmt->distinct) {
        sql_apply_distinct(result);
        sql_result_apply_limit(result, stmt);
    }
    for (size_t i = 0; i < result->row_count; i++) {
        const GV_SoAStorage *soa = db->soa_storage;
        result->metadata_jsons[i] = sql_metadata_to_json(soa ? soa_storage_get_metadata(soa, result->indices[i]) : NULL);
        if (!result->metadata_jsons[i]) goto oom;
    }
    return 0;

oom:
    sql_free_result(result);
    sql_set_error(eng, "Out of memory building result set");
    return -1;
}

static int sql_dist_row_cmp(const void *a, const void *b)
{
    const GV_SQLRow *x = (const GV_SQLRow *)a, *y = (const GV_SQLRow *)b;
    if (x->distance < y->distance) return -1;
    if (x->distance > y->distance) return 1;
    return (x->index > y->index) - (x->index < y->index);
}

/** @brief ANN SELECT: top-k by distance among rows matching WHERE, widening the search until k rows survive. */
static int sql_exec_ann(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    const GV_SQLAnn *ann = &stmt->ann;

    if (ann->query_dim != db->dimension) {
        sql_set_error(eng, "ANN query dimension %zu does not match database dimension %zu",
                      ann->query_dim, db->dimension);
        return -1;
    }
    if (stmt->where && !db->soa_storage) {
        sql_set_error(eng, "ANN with WHERE requires dense vector storage");
        return -1;
    }
    size_t k = ann->k;
    if (k == 0) return sql_build_select_result(eng, stmt, NULL, 0, 1, result);

    int exact = 0;
    char *fexpr = stmt->where ? sql_where_to_filter(stmt->where, &exact) : NULL;
    size_t want = k;
    for (;;) {
        pthread_rwlock_rdlock(&db->rwlock);
        uint64_t gen0 = db->generation;
        size_t slots = db->count;
        if (db->soa_storage && db->soa_storage->count > slots) slots = db->soa_storage->count;
        pthread_rwlock_unlock(&db->rwlock);
        if (want > slots) want = slots ? slots : 1;

        GV_SearchResult *sr = (GV_SearchResult *)gv_calloc(want, sizeof(GV_SearchResult));
        GV_SQLRow *rows = (GV_SQLRow *)gv_calloc(want, sizeof(GV_SQLRow));
        if (!sr || !rows) {
            gv_free(sr); gv_free(rows); gv_free(fexpr);
            sql_set_error(eng, "Out of memory");
            return -1;
        }
        int found;
        if (fexpr) {
            found = db_search_with_filter_expr(db, ann->query_vector, want, sr, ann->metric, fexpr);
            if (found > 0) gv_search_results_free(sr, (size_t)found);
            if (found < 0) {
                gv_free(fexpr);
                fexpr = NULL;
                exact = 0;
                gv_free(sr); gv_free(rows);
                continue;
            }
        } else {
            found = db_search_scored(db, ann->query_vector, want, sr, ann->metric);
        }
        if (found < 0) {
            gv_free(sr); gv_free(rows); gv_free(fexpr);
            sql_set_error(eng, "ANN search failed");
            return -1;
        }

        pthread_rwlock_rdlock(&db->rwlock);
        GV_SoAStorage *soa = db->soa_storage;
        int moved = db->generation != gen0;
        size_t row_count = 0;
        int oom = 0;
        for (int i = 0; i < found && row_count < want; i++) {
            size_t idx = sr[i].id;
            if (soa) {
                int m = sql_row_matches_locked(db, stmt->where, idx);
                if (m < 0) { oom = 1; break; }
                if (m == 0) continue;
            }
            rows[row_count].index = idx;
            rows[row_count].distance = sr[i].distance;
            rows[row_count].has_distance = 1;
            if (moved && soa)
                rows[row_count].distance = sql_ann_distance(db, ann, idx, sr[i].distance);
            row_count++;
        }
        gv_free(sr);
        size_t total = db->count;
        if (soa && soa->count > total) total = soa->count;
        int exhausted = (size_t)found < want || want >= total;
        if (!oom && row_count < k && !exhausted && !(fexpr && exact && !moved)) {
            pthread_rwlock_unlock(&db->rwlock);
            gv_free(rows);
            want = want > total / 2 ? total : want * 2;
            continue;
        }
        if (oom) {
            pthread_rwlock_unlock(&db->rwlock);
            gv_free(rows); gv_free(fexpr);
            sql_set_error(eng, "Out of memory");
            return -1;
        }
        if (moved) qsort(rows, row_count, sizeof(GV_SQLRow), sql_dist_row_cmp);
        if (row_count > k) row_count = k;

        sql_sort_rows(db, stmt, rows, &row_count);
        sql_apply_row_limit(rows, &row_count, stmt);
        int rc = sql_build_select_result(eng, stmt, rows, row_count, 1, result);
        pthread_rwlock_unlock(&db->rwlock);
        gv_free(rows);
        gv_free(fexpr);
        return rc;
    }
}

/** Running state of one aggregate over the rows seen so far. */
typedef struct {
    double acc, best;
    size_t numn;
    int    have;
} SqlAgg;

typedef struct {
    char   *key;
    size_t  rep;
    size_t  count;
    SqlAgg *aggs;
    SqlAgg  having;
} SqlGroup;

static void sql_group_free(SqlGroup *groups, size_t gn)
{
    for (size_t i = 0; i < gn; i++) {
        gv_free(groups[i].key);
        gv_free(groups[i].aggs);
    }
    gv_free(groups);
}

typedef struct {
    const GV_SoAStorage *soa;
    const GV_IdBitmap *where;  /**< NULL for every row. */
    SqlGroup *groups;
    size_t n, cap, rows, empty;
    int oom;
} SqlValueGroups;

/** @brief Add the group of the rows @p ids that hold @p value. */
static int sql_value_group(const char *value, const GV_IdBitmap *ids, void *ctx)
{
    SqlValueGroups *v = (SqlValueGroups *)ctx;
    GV_IdBitmap *own = v->where ? gv_id_bitmap_and(ids, v->where) : NULL;
    size_t first = 0, count = 0;
    v->oom = v->where && !own;
    if (!v->oom) count = sql_live_rows(v->soa, own ? own : ids, &first);
    gv_id_bitmap_free(own);
    if (count == 0) return v->oom;
    if (gv_array_reserve(&v->groups, sizeof(*v->groups), v->n, &v->cap) != 0) {
        v->oom = 1;
        return 1;
    }
    if (*value == '\0') v->empty = v->n;
    v->rows += count;
    v->groups[v->n++] = (SqlGroup){ .rep = first, .count = count };
    return 0;
}

static int sql_value_union(const char *value, const GV_IdBitmap *ids, void *ctx)
{
    (void)value;
    return gv_id_bits_or((GV_IdBits *)ctx, ids);
}

/** @brief Count the @p missing matches without @p field in the group of the empty value. */
static int sql_group_missing(const GV_Database *db, const char *field, size_t missing, SqlValueGroups *v)
{
    GV_IdBits bits = {0};
    int rc = 0;
    (void)metadata_index_foreach_key(db->metadata_index, field, sql_value_union, &bits);
    GV_IdBitmap *have = gv_id_bits_finish(&bits, 1);
    if (!have) return -1;
    size_t row = 0;
    while (row < v->soa->count && (gv_id_bitmap_contains(have, row) || soa_storage_is_deleted(v->soa, row) != 0 ||
                                   (v->where && !gv_id_bitmap_contains(v->where, row)))) row++;
    gv_id_bitmap_free(have);
    if (v->empty == SIZE_MAX) {
        rc = gv_array_reserve(&v->groups, sizeof(*v->groups), v->n, &v->cap);
        if (rc == 0) v->groups[v->empty = v->n++] = (SqlGroup){ .rep = row };
    }
    if (rc != 0) return -1;
    SqlGroup *g = &v->groups[v->empty];
    g->count += missing;
    if (row < g->rep) g->rep = row;
    return 0;
}

/** @brief Order groups by the first row of each. */
static int sql_group_rep_cmp(const void *a, const void *b)
{
    size_t x = ((const SqlGroup *)a)->rep, y = ((const SqlGroup *)b)->rep;
    return (x > y) - (x < y);
}

/**
 * @brief Group the matches by the metadata key @p field from the index alone, counting them only.
 * @return 1 when done, 0 when the rows have to be read, -1 on OOM
 */
static int sql_index_groups(GV_Database *db, const GV_SQLWhere *w, const char *field, SqlGroup **out, size_t *count)
{
    SqlValueGroups v = { .soa = db->soa_storage, .empty = SIZE_MAX };
    if (!db->metadata_index || !sql_field_is_key(field)) return 0;
    size_t total, values = metadata_index_key_values(db->metadata_index, field);
    if (values > v.soa->count / GV_FILTER_VALUES_PER_ROW) return 0;
    GV_IdBitmap *rows = NULL;
    if (w) {
        size_t first;
        rows = sql_exact_rows(db, w);
        if (!rows || gv_id_bitmap_cardinality(rows) / GV_FILTER_VALUES_PER_ROW < values) {
            gv_id_bitmap_free(rows);
            return 0;
        }
        total = sql_live_rows(v.soa, rows, &first);
    } else {
        total = v.soa->count - v.soa->deleted_count;
    }
    v.where = rows;
    (void)metadata_index_foreach_key(db->metadata_index, field, sql_value_group, &v);
    if (!v.oom && total > v.rows) v.oom = sql_group_missing(db, field, total - v.rows, &v) != 0;
    gv_id_bitmap_free(rows);
    if (v.oom) {
        gv_free(v.groups);
        return -1;
    }
    if (v.n > 1) qsort(v.groups, v.n, sizeof(*v.groups), sql_group_rep_cmp);
    *out = v.groups;
    *count = v.n;
    return 1;
}

/** @brief Ids that hold metadata key @p field, for the caller to free. */
static GV_IdBitmap *sql_key_ids(const GV_Database *db, const char *field)
{
    GV_IdBits bits = {0};
    if (!db->metadata_index || metadata_index_foreach_key(db->metadata_index, field, sql_value_union, &bits) != 0) {
        gv_id_bits_finish(&bits, 0);
        return NULL;
    }
    return gv_id_bits_finish(&bits, 1);
}

/** @brief Collect up to @p stop live match rows that lack @p field. @return 0, or -1 on OOM. */
static int sql_collect_missing(GV_Database *db, const GV_IdBitmap *rows, const char *field, size_t stop, SqlIdSet *out)
{
    const GV_SoAStorage *soa = db->soa_storage;
    GV_IdBitmap *have = sql_key_ids(db, field);
    uint64_t id = rows ? gv_id_bitmap_next(rows, 0) : 0;
    memset(out, 0, sizeof(*out));
    if (!have) return -1;
    for (; id < soa->count && out->n < stop; id = rows ? gv_id_bitmap_next(rows, id + 1) : id + 1) {
        if (soa_storage_is_deleted(soa, (size_t)id) != 0 || gv_id_bitmap_contains(have, id)) continue;
        if (rows && !gv_id_bitmap_contains(rows, id)) continue;
        if (sql_idset_push(out, (size_t)id) != 0) {
            gv_id_bitmap_free(have);
            gv_free(out->ids);
            memset(out, 0, sizeof(*out));
            return -1;
        }
    }
    gv_id_bitmap_free(have);
    return 0;
}

/** @brief Push live members of @p ids into @p out; 0, or -1 on OOM. */
static int sql_idset_live(const GV_SoAStorage *soa, const GV_IdBitmap *ids, SqlIdSet *out)
{
    for (uint64_t id = ids ? gv_id_bitmap_next(ids, 0) : UINT64_MAX; id < soa->count; id = gv_id_bitmap_next(ids, id + 1))
        if (soa_storage_is_deleted(soa, (size_t)id) == 0 && sql_idset_push(out, (size_t)id) != 0) return -1;
    return 0;
}

/** @brief Stop foreach when @p value is not a number. */
static int sql_key_text_visit(const GV_MetadataIndexValue *value, const GV_IdBitmap *ids, void *ctx)
{
    (void)ids;
    if (!value->has_num) { *(int *)ctx = 1; return 1; }
    return 0;
}

/** @brief 0 when every indexed value of @p field is a number, 1 when some value is not, -1 on error. */
static int sql_key_has_text(const GV_Database *db, const char *field)
{
    int text = 0;
    if (!db->metadata_index) return -1;
    if (metadata_index_foreach_key_parsed(db->metadata_index, field, sql_key_text_visit, &text) != 0) return -1;
    return text;
}

/**
 * @brief Collect rows that include the first @p k matches in the order of the numbers under metadata key @p field.
 * @param every Whether a row without @p field would count as a match.
 * @return 1 when done, 0 when the rows have to be read, -1 on OOM
 */
static int sql_index_top(GV_Database *db, const GV_SQLWhere *w, const char *field, int desc, int every, size_t k,
                         SqlIdSet *out)
{
    const GV_SoAStorage *soa = db->soa_storage;
    size_t budget = soa->count / GV_FILTER_VALUES_PER_ROW, keyed = 0, need = k;
    if (!db->metadata_index || !sql_field_is_key(field) || sql_kw_match(field, strlen(field), "distance") || k == 0 ||
        k > budget) return 0;
    if (every) {
        int text = sql_key_has_text(db, field);
        if (text != 0) return text < 0 ? -1 : 0;
    }
    GV_IdBitmap *rows = NULL;
    SqlIdSet missing = {0};
    if (w) {
        rows = sql_exact_rows(db, w);
        if (!rows || gv_id_bitmap_cardinality(rows) < k) {
            gv_id_bitmap_free(rows);
            return 0;
        }
        size_t few = (size_t)gv_id_bitmap_cardinality(rows);
        if (few < budget) budget = few;
    }
    if (every && sql_collect_missing(db, rows, field, k, &missing) != 0) {
        gv_id_bitmap_free(rows);
        return -1;
    }
    if (every && missing.n >= k) {
        gv_id_bitmap_free(rows);
        *out = missing;
        return 1;
    }
    if (every) need = k - missing.n;
    GV_IdBits bits = {0};
    int found = metadata_index_extreme(db->metadata_index, field, desc, need, rows, budget, &bits, &keyed);
    (void)keyed;
    gv_id_bitmap_free(rows);
    GV_IdBitmap *top = gv_id_bits_finish(&bits, found > 0);
    if (found > 0 && !top) found = -1;
    if (found > 0 && every)
        for (size_t i = 0; i < missing.n && found > 0; i++)
            if (sql_idset_push(out, missing.ids[i]) != 0) found = -1;
    if (found > 0 && sql_idset_live(soa, top, out) != 0) found = -1;
    gv_id_bitmap_free(top);
    gv_free(missing.ids);
    if (found <= 0) {
        gv_free(out->ids);
        memset(out, 0, sizeof(*out));
    }
    return found;
}

typedef struct {
    GV_Database *db;
    const GV_IdBitmap *match;
    const GV_IdBitmap *keyed;
    const char *field;
    int desc;
    SqlIdSet *out;
    int oom;
} SqlDistinctOrder;

/** @brief Keep the row of @p ids that ORDER BY would emit first for this distinct value. */
static int sql_distinct_order_value(const char *value, const GV_IdBitmap *ids, void *ctx)
{
    SqlDistinctOrder *d = (SqlDistinctOrder *)ctx;
    const GV_SoAStorage *soa = d->db->soa_storage;
    GV_IdBitmap *own = d->match ? gv_id_bitmap_and(ids, d->match) : gv_id_bitmap_clone(ids);
    size_t first = 0, live, rep = SIZE_MAX;
    (void)value;
    if (!own) { d->oom = 1; return 1; }
    live = sql_live_rows(soa, own, &first);
    if (live == 0) { gv_id_bitmap_free(own); return 0; }
    if (!d->desc) {
        for (uint64_t id = gv_id_bitmap_next(own, 0); id < soa->count; id = gv_id_bitmap_next(own, id + 1))
            if (soa_storage_is_deleted(soa, (size_t)id) == 0 && !gv_id_bitmap_contains(d->keyed, id)) {
                rep = (size_t)id;
                break;
            }
    }
    if (rep == SIZE_MAX) {
        GV_IdBits bits = {0};
        size_t keyed = 0;
        int found = metadata_index_extreme(d->db->metadata_index, d->field, d->desc, 1, own, soa->count, &bits, &keyed);
        GV_IdBitmap *top = gv_id_bits_finish(&bits, found > 0);
        if (found < 0 || (found > 0 && !top)) d->oom = 1;
        else if (found > 0) {
            for (uint64_t id = gv_id_bitmap_next(top, 0); id < soa->count; id = gv_id_bitmap_next(top, id + 1))
                if (soa_storage_is_deleted(soa, (size_t)id) == 0) { rep = (size_t)id; break; }
        } else {
            rep = first;
        }
        gv_id_bitmap_free(top);
    }
    gv_id_bitmap_free(own);
    if (d->oom) return 1;
    if (rep != SIZE_MAX && sql_idset_push(d->out, rep) != 0) { d->oom = 1; return 1; }
    return 0;
}

/**
 * @brief DISTINCT of one metadata key ordered by another, one representative row per value.
 * @return 1 when done, 0 when the rows have to be read, -1 on OOM
 */
static int sql_index_distinct_order(GV_Database *db, const GV_SQLStmt *stmt, const char *only, SqlIdSet *out)
{
    SqlGroup *groups = NULL;
    size_t n = 0;
    int grouped = sql_index_groups(db, stmt->where, only, &groups, &n);
    SqlDistinctOrder d;
    SqlIdSet missing = {0};
    GV_IdBitmap *keyed = NULL, *match = NULL, *miss = NULL;
    int text;
    gv_free(groups);
    if (grouped <= 0) return grouped;
    if (!sql_field_is_key(stmt->order_field) || sql_kw_match(stmt->order_field, strlen(stmt->order_field), "distance"))
        return 0;
    text = sql_key_has_text(db, stmt->order_field);
    if (text != 0) return text < 0 ? -1 : 0;
    match = stmt->where ? sql_exact_rows(db, stmt->where) : NULL;
    if (stmt->where && !match) return 0;
    keyed = sql_key_ids(db, stmt->order_field);
    if (!keyed) { gv_id_bitmap_free(match); return -1; }
    d = (SqlDistinctOrder){ db, match, keyed, stmt->order_field, stmt->order_desc, out, 0 };
    if (metadata_index_foreach_key(db->metadata_index, only, sql_distinct_order_value, &d) != 0 || d.oom ||
        sql_collect_missing(db, match, only, SIZE_MAX, &missing) != 0) {
        gv_free(missing.ids);
        gv_id_bitmap_free(match);
        gv_id_bitmap_free(keyed);
        return -1;
    }
    if (missing.n) {
        GV_IdBits bits = {0};
        int rc = 0;
        for (size_t i = 0; i < missing.n && rc == 0; i++) rc = gv_id_bits_add(&bits, missing.ids[i]);
        miss = gv_id_bits_finish(&bits, rc == 0);
        if (!miss || sql_distinct_order_value("", miss, &d) != 0) d.oom = 1;
    }
    gv_free(missing.ids);
    gv_id_bitmap_free(miss);
    gv_id_bitmap_free(match);
    gv_id_bitmap_free(keyed);
    if (d.oom) return -1;
    if (out->n > 1) qsort(out->ids, out->n, sizeof(*out->ids), gv_size_cmp);
    return out->n ? 1 : 0;
}

static int sql_exec_where_scan(SqlCtx *eng, const GV_SQLStmt *stmt,
                               GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    if (!db->soa_storage) { sql_set_error(eng, "Database has no storage"); return -1; }

    size_t need = SIZE_MAX;
    if (!stmt->distinct && stmt->has_limit) {
        size_t off = stmt->has_offset ? stmt->offset : 0;
        need = off > SIZE_MAX - stmt->limit ? SIZE_MAX : off + stmt->limit;
    }
    SqlIdSet m = {0};
    const char *only = stmt->distinct && stmt->select_column_count == 1 ? stmt->select_columns[0] : NULL;
    int found = 0;
    if (only && !sql_kw_match(only, strlen(only), "distance") &&
        (!stmt->order_field || strcmp(stmt->order_field, only) == 0)) {
        SqlGroup *groups = NULL;
        size_t n = 0;
        found = sql_index_groups(db, stmt->where, only, &groups, &n);
        for (size_t i = 0; i < n && found > 0; i++) if (sql_idset_push(&m, groups[i].rep) != 0) found = -1;
        gv_free(groups);
    }
    if (stmt->order_field && !stmt->distinct && !sql_order_distance_ann(stmt))
        found = sql_index_top(db, stmt->where, stmt->order_field, stmt->order_desc, !stmt->order_desc, need, &m);
    if (found == 0 && only && stmt->order_field && strcmp(stmt->order_field, only) != 0 &&
        !sql_order_distance_ann(stmt))
        found = sql_index_distinct_order(db, stmt, only, &m);
    if (found < 0 || (found == 0 && sql_collect_matches(db, stmt->where, stmt->order_field ? SIZE_MAX : need, &m) != 0)) {
        gv_free(m.ids);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    GV_SQLRow *rows = (GV_SQLRow *)gv_calloc(m.n ? m.n : 1, sizeof(GV_SQLRow));
    if (!rows) { gv_free(m.ids); sql_set_error(eng, "Out of memory"); return -1; }
    size_t row_count = m.n;
    for (size_t i = 0; i < row_count; i++) rows[i].index = m.ids[i];
    gv_free(m.ids);

    sql_sort_rows(db, stmt, rows, &row_count);
    sql_apply_row_limit(rows, &row_count, stmt);

    int rc = sql_build_select_result(eng, stmt, rows, row_count, 0, result);
    gv_free(rows);
    return rc;
}

static const char *sql_agg_label(GV_SQLAggKind a)
{
    switch (a) {
    case GV_SQL_AGG_COUNT: return "count";
    case GV_SQL_AGG_SUM:   return "sum";
    case GV_SQL_AGG_MIN:   return "min";
    case GV_SQL_AGG_MAX:   return "max";
    case GV_SQL_AGG_AVG:   return "avg";
    default:               return "value";
    }
}

/** @brief Fold field @p column of row @p index into @p s when it holds a number and @p a reads one. */
static void sql_agg_fold(GV_Database *db, size_t index, GV_SQLAggKind a, const char *column, SqlAgg *s)
{
    if (a == GV_SQL_AGG_NONE || a == GV_SQL_AGG_COUNT) return;
    char *own;
    const char *text = sql_field_view(db, index, column, &own);
    if (!text) return;
    char *end = NULL;
    double v = gv_strtod_c(text, &end);
    if (end != text) {
        s->numn++;
        s->acc += v;
        if (!s->have || (a == GV_SQL_AGG_MIN && v < s->best) || (a == GV_SQL_AGG_MAX && v > s->best)) {
            s->best = v;
            s->have = 1;
        }
    }
    gv_free(own);
}

/** @brief Value of aggregate @p a over @p count rows; *@p has_value is 0 when no row held a number. */
static double sql_agg_finalize(GV_SQLAggKind a, size_t count, const SqlAgg *s, int *has_value)
{
    *has_value = 1;
    switch (a) {
    case GV_SQL_AGG_COUNT: return (double)count;
    case GV_SQL_AGG_SUM:   return s->acc;
    case GV_SQL_AGG_AVG:   if (s->numn) return s->acc / (double)s->numn; *has_value = 0; return 0;
    case GV_SQL_AGG_MIN:
    case GV_SQL_AGG_MAX:   if (s->have) return s->best; *has_value = 0; return 0;
    default:               return 0;
    }
}

/** @brief Heap text of an aggregate's result cell, or NULL on OOM. */
static char *sql_agg_cell(GV_SQLAggKind a, size_t count, const SqlAgg *s)
{
    int has_value;
    double v = sql_agg_finalize(a, count, s, &has_value);
    char buf[64];
    if (!has_value) return gv_dup_cstr("NULL");
    if (a == GV_SQL_AGG_COUNT) snprintf(buf, sizeof(buf), "%zu", count);
    else gv_snprintf_c(buf, sizeof(buf), "%g", v);
    return gv_dup_cstr(buf);
}

static int sql_having_pass(const GV_SQLStmt *stmt, const SqlGroup *g)
{
    if (!stmt->has_having) return 1;
    int hv;
    double v = sql_agg_finalize(stmt->having_agg, g->count, &g->having, &hv);
    if (!hv) return 0;
    double t = stmt->having_value;
    switch (stmt->having_op) {
    case GV_SQL_TOK_EQ: return v == t;
    case GV_SQL_TOK_NE: return v != t;
    case GV_SQL_TOK_LT: return v <  t;
    case GV_SQL_TOK_LE: return v <= t;
    case GV_SQL_TOK_GT: return v >  t;
    case GV_SQL_TOK_GE: return v >= t;
    default: return 1;
    }
}

/** @brief Empty result of @p rows by @p cols cells with row indices; -1 with the error set on OOM. */
static int sql_result_init(SqlCtx *eng, size_t rows, size_t cols, GV_SQLResult *result)
{
    memset(result, 0, sizeof(*result));
    result->row_count = rows;
    result->column_count = cols;
    result->column_names = (char **)gv_calloc(cols ? cols : 1, sizeof(char *));
    result->column_values = (char **)gv_calloc((rows ? rows : 1) * (cols ? cols : 1), sizeof(char *));
    result->indices = (size_t *)gv_calloc(rows ? rows : 1, sizeof(size_t));
    if (result->column_names && result->column_values && result->indices) return 0;
    sql_free_result(result);
    sql_set_error(eng, "Out of memory");
    return -1;
}

/** @brief Fold the least or greatest number under the column of @p item over every match into @p agg from the index; 1 when done, else 0. */
static int sql_index_extreme(GV_Database *db, const GV_SQLWhere *w, const GV_SQLProjItem *item, SqlAgg *agg)
{
    int desc = item->agg == GV_SQL_AGG_MAX;
    SqlIdSet top = {0};
    if ((!desc && item->agg != GV_SQL_AGG_MIN) || !item->column || w) return 0;
    int found = sql_index_top(db, NULL, item->column, desc, 0, 1, &top);
    for (size_t i = 0; i < top.n && found > 0; i++) sql_agg_fold(db, top.ids[i], item->agg, item->column, agg);
    gv_free(top.ids);
    return found > 0 && agg->have;
}

typedef struct {
    const GV_SoAStorage *soa;
    SqlAgg *agg;
} SqlNumFold;

/** @brief Add one numeric index value once per live row. */
static int sql_num_fold_visit(const GV_MetadataIndexValue *value, const GV_IdBitmap *ids, void *ctx)
{
    SqlNumFold *f = (SqlNumFold *)ctx;
    size_t first = 0, live;
    if (!value->has_num) return 0;
    live = sql_live_rows(f->soa, ids, &first);
    for (size_t i = 0; i < live; i++) {
        f->agg->numn++;
        f->agg->acc += value->num;
    }
    return 0;
}

/** @brief Fold SUM or AVG of @p item from the numeric index; 1 when done, else 0. */
static int sql_index_sum(GV_Database *db, const GV_SQLWhere *w, const GV_SQLProjItem *item, SqlAgg *agg)
{
    SqlNumFold f = { db->soa_storage, agg };
    if ((item->agg != GV_SQL_AGG_SUM && item->agg != GV_SQL_AGG_AVG) || !item->column || w ||
        !db->metadata_index || !sql_field_is_key(item->column)) return 0;
    return metadata_index_foreach_key_parsed(db->metadata_index, item->column, sql_num_fold_visit, &f) == 0;
}

/** @brief One row of aggregates over every match. */
static int sql_exec_aggregate(SqlCtx *eng, const GV_SQLStmt *stmt, const GV_SQLProjItem *proj, size_t pc,
                              GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    if (!db->soa_storage) { sql_set_error(eng, "Database has no storage"); return -1; }

    SqlIdSet ms = {0};
    SqlAgg *aggs = (SqlAgg *)gv_calloc(pc, sizeof(SqlAgg));
    int counted = 1;
    for (size_t p = 0; aggs && p < pc; p++)
        counted &= proj[p].agg == GV_SQL_AGG_COUNT || sql_index_extreme(db, stmt->where, &proj[p], &aggs[p]) ||
                   sql_index_sum(db, stmt->where, &proj[p], &aggs[p]);
    if (aggs && !counted) memset(aggs, 0, pc * sizeof(*aggs));
    if (!aggs || (counted ? sql_count_matches(db, stmt->where, &ms.n)
                          : sql_collect_matches(db, stmt->where, SIZE_MAX, &ms)) != 0) {
        gv_free(aggs);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    for (size_t j = 0; ms.ids && j < ms.n; j++)
        for (size_t p = 0; p < pc; p++) sql_agg_fold(db, ms.ids[j], proj[p].agg, proj[p].column, &aggs[p]);
    gv_free(ms.ids);

    if (sql_result_init(eng, 1, pc, result) != 0) {
        gv_free(aggs);
        return -1;
    }
    result->indices[0] = ms.n;
    int oom = 0;
    for (size_t p = 0; p < pc && !oom; p++) {
        result->column_names[p] = gv_dup_cstr(proj[p].alias ? proj[p].alias : sql_agg_label(proj[p].agg));
        result->column_values[p] = sql_agg_cell(proj[p].agg, ms.n, &aggs[p]);
        oom = !result->column_names[p] || !result->column_values[p];
    }
    gv_free(aggs);
    if (!oom) return 0;
    sql_free_result(result);
    sql_set_error(eng, "Out of memory");
    return -1;
}

/** @brief GROUP BY key of row @p index: the grouped field values joined by 0x1f, absent fields as empty. */
static char *sql_group_key(GV_Database *db, const GV_SQLStmt *stmt, size_t index)
{
    SqlStr key = { NULL, 0, 0, 0 };
    for (size_t gcx = 0; gcx < stmt->group_by_count; gcx++) {
        char *own;
        const char *v = sql_field_view(db, index, stmt->group_by[gcx], &own);
        if (v) sql_str_cat(&key, v);
        sql_str_put(&key, "\x1f", 1);
        gv_free(own);
    }
    if (key.oom) { gv_free(key.s); return NULL; }
    return key.s;
}

/** @brief Equality of two groups' keys. */
static int sql_group_key_eq(void *ctx, size_t a, size_t b)
{
    const SqlGroup *groups = (const SqlGroup *)ctx;
    return strcmp(groups[a].key, groups[b].key) == 0;
}

/** @brief Group the matching rows and fold their aggregates; 0, or -1 on OOM. The caller frees *@p out either way. */
static int sql_build_groups(GV_Database *db, const GV_SQLStmt *stmt, SqlGroup **out, size_t *count)
{
    size_t pc = stmt->proj_count, gcap = 0, gn = 0;
    SqlGroup *groups = NULL;
    GV_InternSet gset = {0};
    SqlIdSet ms;
    int counted = stmt->group_by_count == 1 && (!stmt->has_having || stmt->having_agg == GV_SQL_AGG_COUNT);
    for (size_t p = 0; p < pc; p++) counted &= stmt->proj[p].agg == GV_SQL_AGG_NONE || stmt->proj[p].agg == GV_SQL_AGG_COUNT;
    int rc = counted ? sql_index_groups(db, stmt->where, stmt->group_by[0], out, count) : 0;
    if (rc != 0) return rc < 0 ? -1 : 0;
    if (sql_collect_matches(db, stmt->where, SIZE_MAX, &ms) != 0) return -1;
    for (size_t j = 0; j < ms.n && rc == 0; j++) {
        size_t i = ms.ids[j];
        if (gn >= gcap) {
            size_t nc = gcap ? gcap * 2 : 16;
            SqlGroup *tmp = (SqlGroup *)gv_realloc(groups, nc * sizeof(SqlGroup));
            if (!tmp) { rc = -1; break; }
            groups = tmp;
            gcap = nc;
        }
        SqlGroup *g = &groups[gn];
        memset(g, 0, sizeof(*g));
        g->key = sql_group_key(db, stmt, i);
        size_t gi = g->key ? gv_intern(&gset, gv_hash_str_fold(GV_HASH_SEED, g->key), gn, sql_group_key_eq, groups)
                           : SIZE_MAX;
        if (gi != gn) {
            gv_free(g->key);
            if (gi == SIZE_MAX) { rc = -1; break; }
            g = &groups[gi];
        } else {
            g->rep = i;
            gn++;
            g->aggs = (SqlAgg *)gv_calloc(pc ? pc : 1, sizeof(SqlAgg));
            if (!g->aggs) { rc = -1; break; }
        }
        g->count++;
        for (size_t p = 0; p < pc; p++) sql_agg_fold(db, i, stmt->proj[p].agg, stmt->proj[p].column, &g->aggs[p]);
        if (stmt->has_having) sql_agg_fold(db, i, stmt->having_agg, stmt->having_column, &g->having);
    }
    gv_free(ms.ids);
    gv_intern_free(&gset);
    *out = groups;
    *count = gn;
    return rc;
}

static int sql_exec_group_by(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    if (!db->soa_storage) { sql_set_error(eng, "Database has no storage"); return -1; }

    size_t pc = stmt->proj_count, gn = 0, on = 0;
    SqlGroup *groups = NULL;
    int rc = sql_build_groups(db, stmt, &groups, &gn);
    size_t *ord = (size_t *)gv_calloc(gn ? gn : 1, sizeof(size_t));
    size_t *perm = (size_t *)gv_calloc(gn ? gn : 1, sizeof(size_t));
    GV_SQLRow *reps = (GV_SQLRow *)gv_calloc(gn ? gn : 1, sizeof(GV_SQLRow));
    memset(result, 0, sizeof(*result));
    if (rc != 0 || !ord || !perm || !reps) goto oom;
    for (size_t j = 0; j < gn; j++) if (sql_having_pass(stmt, &groups[j])) ord[on++] = j;

    if (stmt->order_field && on > 1) {
        for (size_t j = 0; j < on; j++) reps[j].index = groups[ord[j]].rep;
        if (sql_sort_perm(db, stmt, reps, on, on, perm) == 0) {
            for (size_t j = 0; j < on; j++) perm[j] = ord[perm[j]];
            memcpy(ord, perm, on * sizeof(size_t));
        }
    }
    size_t start = 0;
    if (stmt->has_offset && stmt->offset > 0) start = stmt->offset > on ? on : stmt->offset;
    size_t emit = on - start;
    if (stmt->has_limit && emit > stmt->limit) emit = stmt->limit;

    if (sql_result_init(eng, emit, pc, result) != 0) goto oom;
    for (size_t p = 0; p < pc; p++) {
        const char *nm = stmt->proj[p].alias ? stmt->proj[p].alias :
                         stmt->proj[p].agg != GV_SQL_AGG_NONE ? sql_agg_label(stmt->proj[p].agg) :
                         stmt->proj[p].column;
        result->column_names[p] = gv_dup_cstr(nm ? nm : "");
        if (!result->column_names[p]) goto oom;
    }
    for (size_t r = 0; r < emit; r++) {
        const SqlGroup *g = &groups[ord[start + r]];
        result->indices[r] = g->rep;
        for (size_t p = 0; p < pc; p++) {
            char *cell;
            if (stmt->proj[p].agg == GV_SQL_AGG_NONE) {
                cell = sql_field_dup(db, g->rep, stmt->proj[p].column);
                if (!cell) cell = gv_dup_cstr("");
            } else {
                cell = sql_agg_cell(stmt->proj[p].agg, g->count, g->aggs ? &g->aggs[p] : NULL);
            }
            result->column_values[r * pc + p] = cell;
            if (!cell) goto oom;
        }
    }
    goto done;

oom:
    rc = -1;
    sql_free_result(result);
    sql_set_error(eng, "Out of memory");
done:
    gv_free(ord);
    gv_free(perm);
    gv_free(reps);
    sql_group_free(groups, gn);
    return rc;
}

/** @brief Borrow the statement's SET fields and values as two arrays the caller frees; -1 on OOM. */
static int sql_set_arrays(const GV_SQLStmt *stmt, const char ***keys, const char ***vals)
{
    size_t n = stmt->set_count ? stmt->set_count : 1;
    *keys = (const char **)gv_alloc(n * sizeof(char *));
    *vals = (const char **)gv_alloc(n * sizeof(char *));
    if (!*keys || !*vals) {
        gv_free(*keys);
        gv_free(*vals);
        return -1;
    }
    for (size_t i = 0; i < stmt->set_count; i++) {
        (*keys)[i] = stmt->set_clauses[i].field;
        (*vals)[i] = stmt->set_clauses[i].value;
    }
    return 0;
}

static int sql_update_row(GV_Database *db, size_t index, const GV_SQLStmt *stmt)
{
    const char **keys, **vals;
    if (sql_set_arrays(stmt, &keys, &vals) != 0) return -1;
    int rc = db_update_vector_metadata_locked(db, index, keys, vals, stmt->set_count);
    gv_free(keys);
    gv_free(vals);
    return rc;
}

/**
 * @brief Delete or update under one write lock every row matching the statement's WHERE.
 * @param done number of rows mutated
 * @return 0, or -1 if a matched row fails
 */
static int sql_mutate_matches(SqlCtx *eng, const GV_SQLStmt *stmt, size_t *done)
{
    GV_Database *db = eng->db;
    int is_delete = stmt->type == GV_SQL_STMT_DELETE;
    *done = 0;

    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    if (!db->soa_storage) {
        pthread_rwlock_unlock(&db->rwlock);
        (void)db_wal_batch_end();
        sql_set_error(eng, "Database has no storage");
        return -1;
    }
    SqlIdSet m;
    if (sql_collect_matches(db, stmt->where, SIZE_MAX, &m) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        (void)db_wal_batch_end();
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    uint64_t *seqs = NULL;
    if (is_delete && m.n > 0) {
        seqs = (uint64_t *)gv_calloc(m.n, sizeof(uint64_t));
        if (!seqs) {
            pthread_rwlock_unlock(&db->rwlock);
            (void)db_wal_batch_end();
            gv_free(m.ids);
            sql_set_error(eng, "Out of memory");
            return -1;
        }
    }
    int failed = 0;
    size_t fail_row = 0;
    for (size_t j = 0; j < m.n; j++) {
        if ((is_delete ? db_delete_vector_by_index_locked(db, m.ids[j]) : sql_update_row(db, m.ids[j], stmt)) != 0) {
            failed = 1;
            fail_row = m.ids[j];
            break;
        }
        if (seqs) seqs[*done] = db_cdc_reserve_locked(db);
        m.ids[(*done)++] = m.ids[j];
    }
    pthread_rwlock_unlock(&db->rwlock);
    int sync_rc = db_wal_batch_end();

    if (seqs) {
        for (size_t j = 0; j < *done; j++) {
            if (sync_rc != 0)
                db_cdc_cancel(db, seqs[j]);
            else
                db_emit_change_seq(db, seqs[j], GV_CDC_DELETE, GV_EVENT_DELETE, m.ids[j], NULL, 0);
        }
        gv_free(seqs);
    }
    gv_free(m.ids);
    if (failed) {
        sql_set_error(eng, "%s failed at row %zu after %zu row(s) were applied",
                      is_delete ? "DELETE" : "UPDATE", fail_row, *done);
        return -1;
    }
    if (sync_rc != 0) {
        sql_set_error(eng, "WAL fsync failed after %zu row(s) were applied", *done);
        return -1;
    }
    return 0;
}

/** @brief Single-row, single-column count result named @p name. */
static int sql_count_result(SqlCtx *eng, const char *name, size_t n, GV_SQLResult *result)
{
    memset(result, 0, sizeof(*result));
    result->row_count = 1;
    result->column_count = 1;
    result->column_names = (char **)gv_calloc(1, sizeof(char *));
    if (result->column_names) result->column_names[0] = gv_dup_cstr(name);
    result->indices = (size_t *)gv_calloc(1, sizeof(size_t));
    if (!result->indices || !result->column_names || !result->column_names[0]) {
        sql_free_result(result);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    result->indices[0] = n;
    return 0;
}

static int sql_exec_insert(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    if (!stmt->insert_vector || stmt->insert_dim == 0) {
        sql_set_error(eng, "INSERT requires a vector value");
        return -1;
    }
    size_t dbdim = database_dimension(db);
    if (dbdim != 0 && stmt->insert_dim != dbdim) {
        sql_set_error(eng, "INSERT vector dimension %zu does not match database dimension %zu",
                      stmt->insert_dim, dbdim);
        return -1;
    }

    if (sql_count_result(eng, "inserted", 1, result) != 0) return -1;

    int rc;
    if (stmt->set_count > 0) {
        const char **keys, **vals;
        if (sql_set_arrays(stmt, &keys, &vals) != 0) {
            sql_free_result(result);
            sql_set_error(eng, "Out of memory");
            return -1;
        }
        rc = db_add_vector_with_rich_metadata(db, stmt->insert_vector, stmt->insert_dim,
                                              keys, vals, stmt->set_count);
        gv_free(keys);
        gv_free(vals);
    } else {
        rc = db_add_vector(db, stmt->insert_vector, stmt->insert_dim);
    }
    if (rc < 0) {
        sql_free_result(result);
        sql_set_error(eng, "INSERT failed");
        return -1;
    }
    return 0;
}

GV_SQLEngine *sql_create(void *db)
{
    if (!db) return NULL;

    GV_SQLEngine *eng = (GV_SQLEngine *)gv_calloc(1, sizeof(GV_SQLEngine));
    if (!eng) return NULL;

    eng->db = (GV_Database *)db;
    eng->serial = __atomic_add_fetch(&sql_next_serial, 1, __ATOMIC_RELAXED);
    if (pthread_mutex_init(&eng->mutex, NULL) != 0) {
        gv_free(eng);
        return NULL;
    }
    eng->last_error[0] = '\0';
    return eng;
}

void sql_destroy(GV_SQLEngine *eng)
{
    if (!eng) return;
    if (sql_tls_err.serial == eng->serial) sql_tls_err.serial = 0;
    pthread_mutex_destroy(&eng->mutex);
    gv_free(eng);
}

/** @brief Parse @p query into a statement the caller frees; NULL with the error set in @p eng. */
static GV_SQLStmt *sql_prepare(SqlCtx *eng, const char *query)
{
    GV_SQLTokenBuf tbuf;
    memset(&tbuf, 0, sizeof(tbuf));
    GV_SQLStmt *stmt = NULL;
    if (sql_tokenize(&tbuf, query) != 0) {
        sql_set_error(eng, "%s", tbuf.error);
    } else if (!(stmt = sql_parse(&tbuf))) {
        sql_set_error(eng, "Parse error: %s", tbuf.error[0] ? tbuf.error : "invalid SQL syntax");
    } else if (sql_consume_trailing_semicolons(&tbuf) != 0) {
        sql_set_error(eng, "Parse error: unexpected tokens after statement");
        sql_stmt_free(stmt);
        stmt = NULL;
    }
    sql_tokenbuf_free(&tbuf);
    return stmt;
}

int sql_execute(GV_SQLEngine *engine, const char *query, GV_SQLResult *result)
{
    if (!engine || !query || !result) return -1;

    SqlCtx ctx;
    ctx.db = engine->db;
    ctx.last_error[0] = '\0';
    SqlCtx *eng = &ctx;

    GV_SQLStmt *stmt = sql_prepare(eng, query);
    if (!stmt) {
        sql_publish_error(engine, eng);
        return -1;
    }

    int rc = -1;
    switch (stmt->type) {
    case GV_SQL_STMT_SELECT: {
        int sel_has_agg = 0, sel_has_plain = 0;
        for (size_t i = 0; i < stmt->proj_count; i++) {
            if (stmt->proj[i].agg != GV_SQL_AGG_NONE) sel_has_agg = 1;
            else sel_has_plain = 1;
        }
        if (stmt->group_by_count == 0 && sel_has_agg && sel_has_plain && stmt->proj_count > 1) {
            sql_set_error(eng, "aggregate and non-aggregate columns cannot be mixed without GROUP BY");
            rc = -1;
        } else if (stmt->has_order_ann && stmt->order_ann.query_dim != eng->db->dimension) {
            sql_set_error(eng, "vector_distance query dimension does not match the table");
            rc = -1;
        } else if (stmt->has_ann && (stmt->group_by_count > 0 || sel_has_agg ||
                                     stmt->agg_kind != GV_SQL_AGG_NONE)) {
            sql_set_error(eng, "ANN cannot be combined with aggregates or GROUP BY");
            rc = -1;
        } else if (stmt->has_ann) {
            rc = sql_exec_ann(eng, stmt, result);
        } else {
            pthread_rwlock_rdlock(&eng->db->rwlock);
            if (stmt->group_by_count == 0 && sel_has_agg && stmt->proj_count > 1)
                rc = sql_exec_aggregate(eng, stmt, stmt->proj, stmt->proj_count, result);
            else if (stmt->group_by_count > 0)
                rc = sql_exec_group_by(eng, stmt, result);
            else if (stmt->agg_kind != GV_SQL_AGG_NONE)
                rc = sql_exec_aggregate(eng, stmt, &(GV_SQLProjItem){ .agg = stmt->agg_kind, .column = stmt->agg_column },
                                        1, result);
            else
                rc = sql_exec_where_scan(eng, stmt, result);
            pthread_rwlock_unlock(&eng->db->rwlock);
        }
        break;
    }
    case GV_SQL_STMT_DELETE:
    case GV_SQL_STMT_UPDATE: {
        size_t done;
        rc = sql_mutate_matches(eng, stmt, &done);
        if (rc == 0)
            rc = sql_count_result(eng, stmt->type == GV_SQL_STMT_DELETE ? "deleted_count" : "updated_count", done, result);
        break;
    }
    case GV_SQL_STMT_INSERT:
        rc = sql_exec_insert(eng, stmt, result);
        break;
    }

    sql_stmt_free(stmt);
    sql_publish_error(engine, eng);
    return rc;
}

void sql_free_result(GV_SQLResult *result)
{
    if (!result) return;

    gv_free(result->indices);
    gv_free(result->distances);

    if (result->metadata_jsons) {
        for (size_t i = 0; i < result->row_count; i++)
            gv_free(result->metadata_jsons[i]);
        gv_free(result->metadata_jsons);
    }

    if (result->column_values) {
        size_t cells = result->row_count * result->column_count;
        for (size_t i = 0; i < cells; i++)
            gv_free(result->column_values[i]);
        gv_free(result->column_values);
    }

    if (result->column_names) {
        for (size_t i = 0; i < result->column_count; i++)
            gv_free(result->column_names[i]);
        gv_free(result->column_names);
    }

    memset(result, 0, sizeof(*result));
}

const char *sql_last_error(const GV_SQLEngine *eng)
{
    if (!eng) return "";
    if (sql_tls_err.serial == eng->serial) return sql_tls_err.msg;
    GV_SQLEngine *m = (GV_SQLEngine *)eng;
    pthread_mutex_lock(&m->mutex);
    memcpy(sql_tls_err.msg, m->last_error, GV_SQL_ERROR_SIZE);
    pthread_mutex_unlock(&m->mutex);
    sql_tls_err.serial = eng->serial;
    return sql_tls_err.msg;
}

/** @brief Append formatted text to @p plan at *off, clamping *off inside the buffer on truncation. */
#if defined(__GNUC__)
__attribute__((format(printf, 4, 5)))
#endif
static void sql_plan_append(char *plan, size_t plan_size, size_t *off, const char *fmt, ...)
{
    if (*off + 1 >= plan_size) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(plan + *off, plan_size - *off, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    *off += (size_t)n;
    if (*off >= plan_size) *off = plan_size - 1;
}

int sql_explain(GV_SQLEngine *engine, const char *query, char *plan, size_t plan_size)
{
    if (!engine || !query || !plan || plan_size == 0) return -1;

    SqlCtx ctx;
    ctx.db = engine->db;
    ctx.last_error[0] = '\0';
    SqlCtx *eng = &ctx;
    plan[0] = '\0';

    GV_SQLStmt *stmt = sql_prepare(eng, query);
    if (!stmt) {
        sql_publish_error(engine, eng);
        return -1;
    }

    GV_Database *db = eng->db;
    pthread_rwlock_rdlock(&db->rwlock);
    size_t total_vectors = db->count;
    GV_IndexType index_type = db->index_type;
    int ann_filter_exact = 0;
    char *ann_filter = (stmt->type == GV_SQL_STMT_SELECT && stmt->has_ann && stmt->where)
                           ? sql_where_to_filter(stmt->where, &ann_filter_exact) : NULL;
    int where_exact = 0;
    GV_Filter *where_filter = sql_where_filter(db, stmt->where, &where_exact);
    GV_IdBitmap *probe = stmt->where && db->soa_storage ? sql_index_rows(db, stmt->where, where_filter, &where_exact) : NULL;
    int where_indexed = probe != NULL;
    size_t indexed_rows = probe ? (size_t)gv_id_bitmap_cardinality(probe) : 0;
    gv_id_bitmap_free(probe);
    filter_destroy(where_filter);
    pthread_rwlock_unlock(&db->rwlock);
    const char *scan_strategy = where_indexed == 1 ? "METADATA_INDEX" : "FULL_SCAN";
    size_t scan_rows = where_indexed == 1 ? indexed_rows : total_vectors;

    const char *index_name;
    switch (index_type) {
    case GV_INDEX_TYPE_KDTREE:  index_name = "KDTREE";  break;
    case GV_INDEX_TYPE_HNSW:    index_name = "HNSW";    break;
    case GV_INDEX_TYPE_IVFPQ:   index_name = "IVFPQ";   break;
    case GV_INDEX_TYPE_SPARSE:  index_name = "SPARSE";   break;
    case GV_INDEX_TYPE_FLAT:    index_name = "FLAT";     break;
    case GV_INDEX_TYPE_IVFFLAT: index_name = "IVFFLAT"; break;
    case GV_INDEX_TYPE_IVFSQ8:  index_name = "IVFSQ8";  break;
    case GV_INDEX_TYPE_IVFTURBOQUANT: index_name = "IVFTURBOQUANT"; break;
    case GV_INDEX_TYPE_IVFDISK: index_name = "IVFDISK"; break;
    case GV_INDEX_TYPE_PQ:      index_name = "PQ";       break;
    case GV_INDEX_TYPE_LSH:     index_name = "LSH";      break;
    default:                    index_name = "UNKNOWN";  break;
    }

    size_t off = 0;

    switch (stmt->type) {
    case GV_SQL_STMT_SELECT:
        if (stmt->agg_kind != GV_SQL_AGG_NONE) {
            const char *aggname =
                stmt->agg_kind == GV_SQL_AGG_SUM ? "SUM" :
                stmt->agg_kind == GV_SQL_AGG_MIN ? "MIN" :
                stmt->agg_kind == GV_SQL_AGG_MAX ? "MAX" :
                stmt->agg_kind == GV_SQL_AGG_AVG ? "AVG" : "COUNT";
            sql_plan_append(plan, plan_size, &off,
                "EXPLAIN: SELECT %s(%s)\n"
                "  Strategy: %s\n"
                "  Index: %s\n"
                "  Estimated rows: %zu\n"
                "  Filter: %s\n",
                aggname, stmt->agg_column ? stmt->agg_column : "*",
                scan_strategy, index_name, scan_rows,
                stmt->where ? "WHERE predicate (post-filter)" : "NONE");
        } else if (stmt->has_ann) {
            sql_plan_append(plan, plan_size, &off,
                "EXPLAIN: SELECT with ANN\n"
                "  Strategy: INDEX_ANN_SEARCH\n"
                "  Index: %s\n"
                "  Metric: %s\n"
                "  k: %zu\n"
                "  Query dimension: %zu\n"
                "  Total vectors: %zu\n"
                "  Filter: %s\n",
                index_name,
                stmt->ann.metric == GV_DISTANCE_COSINE ? "COSINE" :
                stmt->ann.metric == GV_DISTANCE_EUCLIDEAN ? "EUCLIDEAN" : "DOT_PRODUCT",
                stmt->ann.k,
                stmt->ann.query_dim,
                total_vectors,
                !stmt->where ? "NONE" :
                ann_filter ? (ann_filter_exact ? "WHERE pushed into filtered ANN search"
                                               : "WHERE partially pushed into filtered ANN search (re-checked)")
                           : "WHERE re-checked on widening ANN results");
            if (ann_filter) {
                sql_plan_append(plan, plan_size, &off,
                    "  Filter expression: %s\n", ann_filter);
            }
        } else {
            sql_plan_append(plan, plan_size, &off,
                "EXPLAIN: SELECT with WHERE\n"
                "  Strategy: %s\n"
                "  Index: %s (not used for metadata-only query)\n"
                "  Estimated rows: %zu\n"
                "  Filter: WHERE predicate\n",
                scan_strategy, index_name, scan_rows);
        }
        if (stmt->has_limit) {
            sql_plan_append(plan, plan_size, &off,
                "  Limit: %zu\n", stmt->limit);
        }
        if (stmt->order_field) {
            sql_plan_append(plan, plan_size, &off,
                "  Order by: %s %s\n", stmt->order_field,
                stmt->order_desc ? "DESC" : "ASC");
        }
        break;

    case GV_SQL_STMT_DELETE:
        sql_plan_append(plan, plan_size, &off,
            "EXPLAIN: DELETE\n"
            "  Strategy: %s + DELETE\n"
            "  Index: %s\n"
            "  Estimated rows scanned: %zu\n"
            "  Filter: WHERE predicate\n",
            scan_strategy, index_name, scan_rows);
        break;

    case GV_SQL_STMT_UPDATE:
        sql_plan_append(plan, plan_size, &off,
            "EXPLAIN: UPDATE\n"
            "  Strategy: %s + METADATA_UPDATE\n"
            "  Index: %s\n"
            "  Estimated rows scanned: %zu\n"
            "  Filter: WHERE predicate\n"
            "  SET clauses: %zu\n",
            scan_strategy, index_name, scan_rows, stmt->set_count);
        break;

    case GV_SQL_STMT_INSERT:
        sql_plan_append(plan, plan_size, &off,
            "EXPLAIN: INSERT\n"
            "  Strategy: SINGLE_ROW_INSERT\n"
            "  Index: %s\n"
            "  Vector dimension: %zu\n"
            "  Metadata columns: %zu\n",
            index_name, stmt->insert_dim, stmt->set_count);
        break;
    }

    gv_free(ann_filter);
    sql_stmt_free(stmt);
    sql_publish_error(engine, eng);
    return 0;
}
