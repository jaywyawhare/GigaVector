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

static int sql_eval_where(const GV_SQLWhere *w, const GV_Vector *vec)
{
    if (!w) return 1; /* no WHERE => match all */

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

        /* Presence predicates define their own behaviour when the field is absent. */
        if (w->op == GV_SQL_CMP_IS_NULL)     return meta_val ? 0 : 1;
        if (w->op == GV_SQL_CMP_IS_NOT_NULL) return meta_val ? 1 : 0;

        if (!meta_val) return 0; /* every other predicate fails on an absent field */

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
            if (endptr == meta_val) return 0;
            switch (w->op) {
            case GV_SQL_CMP_EQ: return v == w->num_value;
            case GV_SQL_CMP_NE: return v != w->num_value;
            case GV_SQL_CMP_LT: return v <  w->num_value;
            case GV_SQL_CMP_LE: return v <= w->num_value;
            case GV_SQL_CMP_GT: return v >  w->num_value;
            case GV_SQL_CMP_GE: return v >= w->num_value;
            default: return 0;
            }
        } else {
            int cmp = strcmp(meta_val, w->value);
            switch (w->op) {
            case GV_SQL_CMP_EQ: return cmp == 0;
            case GV_SQL_CMP_NE: return cmp != 0;
            case GV_SQL_CMP_LT: return cmp <  0;
            case GV_SQL_CMP_LE: return cmp <= 0;
            case GV_SQL_CMP_GT: return cmp >  0;
            case GV_SQL_CMP_GE: return cmp >= 0;
            default: return 0;
            }
        }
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

/** @brief Append @p v as a filter NUMBER token; 0 when it has no exact plain-decimal spelling. */
static int sql_filter_put_num(SqlStr *b, double v)
{
    char nb[64];
    int n = gv_snprintf_c(nb, sizeof(nb), "%.17g", v);
    if (n <= 0 || (size_t)n >= sizeof(nb)) return 0;
    for (int i = 0; i < n; i++)
        if (!(isdigit((unsigned char)nb[i]) || nb[i] == '.' || (i == 0 && nb[i] == '-')))
            return 0;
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

static int sql_idset_posting_cb(uint64_t id, void *ctx)
{
    return sql_idset_push((SqlIdSet *)ctx, (size_t)id) == 0 ? 0 : -1;
}

static int sql_size_cmp(const void *a, const void *b)
{
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

static void sql_idset_normalize(SqlIdSet *s)
{
    if (s->n < 2) return;
    qsort(s->ids, s->n, sizeof(size_t), sql_size_cmp);
    size_t w = 1;
    for (size_t i = 1; i < s->n; i++)
        if (s->ids[i] != s->ids[w - 1]) s->ids[w++] = s->ids[i];
    s->n = w;
}

/** @brief Add the metadata-index posting for key=value to @p s; -1 on OOM. */
static int sql_idset_add_posting(const GV_Database *db, const char *key, const char *value,
                                 SqlIdSet *s)
{
    const GV_IdBitmap *p = metadata_index_query_bitmap(db->metadata_index, key, value);
    if (!p) return 0;
    return gv_id_bitmap_iterate(p, sql_idset_posting_cb, s) == 0 ? 0 : -1;
}

/**
 * @brief Candidate rows for @p w from the metadata index (caller holds db->rwlock).
 * @return 1 with @p out a sorted superset of the matches, 0 if a full scan is needed, -1 on OOM
 */
static int sql_index_candidates(const GV_Database *db, const GV_SQLWhere *w, SqlIdSet *out)
{
    memset(out, 0, sizeof(*out));
    if (!w || !db->metadata_index) return 0;
    if (w->type == GV_SQL_WHERE_CMP) {
        if (!w->field) return 0;
        if (w->op == GV_SQL_CMP_EQ && !w->is_numeric && w->value) {
            if (sql_idset_add_posting(db, w->field, w->value, out) != 0) goto oom;
        } else if (w->op == GV_SQL_CMP_IN && w->list_count > 0) {
            for (size_t i = 0; i < w->list_count; i++)
                if (w->list_is_numeric[i] || !w->list_values[i]) return 0;
            for (size_t i = 0; i < w->list_count; i++)
                if (sql_idset_add_posting(db, w->field, w->list_values[i], out) != 0) goto oom;
        } else {
            return 0;
        }
        sql_idset_normalize(out);
        return 1;
    }
    if (w->type != GV_SQL_WHERE_AND && w->type != GV_SQL_WHERE_OR) return 0;
    SqlIdSet l, r;
    int lr = sql_index_candidates(db, w->left, &l);
    if (lr < 0) return -1;
    if (w->type == GV_SQL_WHERE_OR && lr == 0) return 0;
    int rr = sql_index_candidates(db, w->right, &r);
    if (rr < 0) { gv_free(l.ids); return -1; }
    if (w->type == GV_SQL_WHERE_OR) {
        if (rr == 0) { gv_free(l.ids); return 0; }
        for (size_t i = 0; i < r.n; i++)
            if (sql_idset_push(&l, r.ids[i]) != 0) { gv_free(l.ids); gv_free(r.ids); return -1; }
        gv_free(r.ids);
        sql_idset_normalize(&l);
        *out = l;
        return 1;
    }
    if (lr == 0 || rr == 0) {
        if (lr) *out = l;
        if (rr) *out = r;
        return lr || rr;
    }
    size_t a = 0, c = 0, wn = 0;
    while (a < l.n && c < r.n) {
        if (l.ids[a] < r.ids[c]) a++;
        else if (l.ids[a] > r.ids[c]) c++;
        else { l.ids[wn++] = l.ids[a]; a++; c++; }
    }
    l.n = wn;
    gv_free(r.ids);
    *out = l;
    return 1;
oom:
    gv_free(out->ids);
    memset(out, 0, sizeof(*out));
    return -1;
}

/** @brief 1 when row @p i is live and matches @p w, 0 when not, -1 on OOM (caller holds db->rwlock). */
static int sql_row_matches_locked(GV_Database *db, const GV_SQLWhere *w, size_t i)
{
    GV_SoAStorage *soa = db->soa_storage;
    if (!soa || i >= soa->count || soa_storage_is_deleted(soa, i)) return 0;
    GV_Vector view;
    if (soa_storage_get_vector_view(soa, i, &view) != 0) return 0;
    return sql_eval_where(w, &view);
}

/**
 * @brief Collect up to @p stop_after live rows matching @p w in index order (caller holds db->rwlock).
 * @return 0, or -1 on OOM
 */
static int sql_collect_matches(GV_Database *db, const GV_SQLWhere *w, size_t stop_after,
                               SqlIdSet *out)
{
    GV_SoAStorage *soa = db->soa_storage;
    SqlIdSet cand;
    int indexed = sql_index_candidates(db, w, &cand);
    memset(out, 0, sizeof(*out));
    if (indexed < 0) return -1;
    size_t n = indexed ? cand.n : soa->count;
    int rc = 0;
    for (size_t j = 0; j < n && out->n < stop_after; j++) {
        size_t i = indexed ? cand.ids[j] : j;
        int m = sql_row_matches_locked(db, w, i);
        if (m < 0 || (m == 1 && sql_idset_push(out, i) != 0)) { rc = -1; break; }
    }
    gv_free(cand.ids);
    if (rc != 0) { gv_free(out->ids); memset(out, 0, sizeof(*out)); }
    return rc;
}

/* Metadata-to-JSON serialiser (lightweight, no dependency on json.h) */

/* Ensure *buf has room for `extra` more bytes; grows via realloc.
 * Returns 1 on success, 0 on OOM (buf is freed on failure by caller). */
static int sql_json_reserve(char **buf, size_t *cap, size_t len, size_t extra)
{
    size_t needed = len + extra;
    if (needed <= *cap) return 1;
    size_t nc = *cap ? *cap : 256;
    while (nc < needed) nc *= 2;
    char *t = (char *)gv_realloc(*buf, nc);
    if (!t) return 0;
    *buf = t;
    *cap = nc;
    return 1;
}

/* Append `s` to the JSON buffer, escaping ", \, and control chars per RFC 8259.
 * Returns 1 on success, 0 on OOM. */
static int sql_json_append_escaped(char **buf, size_t *cap, size_t *len, const char *s)
{
    if (!s) return 1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        /* Worst case one input byte expands to 6 output bytes (\u00XX). */
        if (!sql_json_reserve(buf, cap, *len, 6)) return 0;
        switch (c) {
        case '"':  (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = '"';  break;
        case '\\': (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = '\\'; break;
        case '\b': (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'b';  break;
        case '\f': (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'f';  break;
        case '\n': (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'n';  break;
        case '\r': (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'r';  break;
        case '\t': (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 't';  break;
        default:
            if (c < 0x20) {
                static const char hex[] = "0123456789abcdef";
                (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'u';
                (*buf)[(*len)++] = '0';  (*buf)[(*len)++] = '0';
                (*buf)[(*len)++] = hex[(c >> 4) & 0xF];
                (*buf)[(*len)++] = hex[c & 0xF];
            } else {
                (*buf)[(*len)++] = (char)c;
            }
            break;
        }
    }
    return 1;
}

static char *sql_metadata_to_json(const GV_Metadata *meta)
{
    if (!meta) {
        char *s = (char *)gv_alloc(3);
        if (s) { s[0] = '{'; s[1] = '}'; s[2] = '\0'; }
        return s;
    }

    /* Build JSON string incrementally */
    size_t cap = 256;
    size_t len = 0;
    char *buf = (char *)gv_alloc(cap);
    if (!buf) return NULL;
    buf[len++] = '{';

    int first = 1;
    for (const GV_Metadata *m = meta; m; m = m->next) {
        if (!first) {
            if (!sql_json_reserve(&buf, &cap, len, 1)) { gv_free(buf); return NULL; }
            buf[len++] = ',';
        }
        first = 0;

        /* "key":"value" - key and value escaped for valid JSON. */
        if (!sql_json_reserve(&buf, &cap, len, 1)) { gv_free(buf); return NULL; }
        buf[len++] = '"';
        if (!sql_json_append_escaped(&buf, &cap, &len, m->key)) { gv_free(buf); return NULL; }
        if (!sql_json_reserve(&buf, &cap, len, 3)) { gv_free(buf); return NULL; }
        buf[len++] = '"';
        buf[len++] = ':';
        buf[len++] = '"';
        if (!sql_json_append_escaped(&buf, &cap, &len, m->value)) { gv_free(buf); return NULL; }
        if (!sql_json_reserve(&buf, &cap, len, 1)) { gv_free(buf); return NULL; }
        buf[len++] = '"';
    }

    if (!sql_json_reserve(&buf, &cap, len, 2)) { gv_free(buf); return NULL; }
    buf[len++] = '}';
    buf[len] = '\0';
    return buf;
}

/* Engine internals */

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

static float sql_row_vector_distance(GV_Database *db, const GV_SQLStmt *stmt,
                                     const GV_SQLRow *row)
{
    const GV_SQLAnn *ann = sql_order_distance_ann(stmt);
    if (!ann || !ann->query_vector || ann->query_dim == 0 || ann->query_dim != db->dimension) {
        return row->has_distance ? row->distance : 0.0f;
    }

    GV_SoAStorage *soa = db->soa_storage;
    if (!soa) return row->has_distance ? row->distance : 0.0f;

    GV_Vector view;
    if (soa_storage_get_vector_view(soa, row->index, &view) != 0)
        return row->has_distance ? row->distance : 0.0f;

    GV_Vector query;
    query.data = (float *)ann->query_vector;
    query.dimension = ann->query_dim;
    query.metadata = NULL;
    return distance(&view, &query, ann->metric);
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

/** @brief Copy field @p field of row @p index into @p out; -1 when absent. */
static int sql_get_metadata_value(GV_Database *db, size_t index,
                                  const char *field, char *out, size_t out_size)
{
    if (!out || out_size == 0) return -1;
    out[0] = '\0';
    char *v = sql_field_dup(db, index, field);
    if (!v) return -1;
    snprintf(out, out_size, "%s", v);
    gv_free(v);
    return 0;
}

typedef struct {
    int     desc;
    double *num;
    char  **str;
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
        sk.str = (char **)gv_calloc(n, sizeof(char *));
        sk.isnum = (unsigned char *)gv_calloc(n, 1);
    }
    int rc = -1;
    if (sk.num && (by_dist || by_index || (sk.str && sk.isnum))) {
        for (size_t i = 0; i < n; i++) {
            if (by_dist) { sk.num[i] = sql_row_vector_distance(db, stmt, &rows[i]); continue; }
            if (by_index) { sk.num[i] = (double)rows[i].index; continue; }
            sk.str[i] = sql_field_dup(db, rows[i].index, f);
            const char *v = sk.str[i] ? sk.str[i] : "";
            char *e = NULL;
            sk.num[i] = gv_strtod_c(v, &e);
            sk.isnum[i] = e > v;
        }
        rc = gv_idx_topk(perm, n, k, sql_key_cmp, &sk);
    }
    for (size_t i = 0; sk.str && i < n; i++) gv_free(sk.str[i]);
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
    /* OFFSET: drop the first `offset` rows (GV_SQLRow is POD, so shifting is safe). */
    if (stmt->has_offset && stmt->offset > 0) {
        if (stmt->offset >= *count) { *count = 0; return; }
        size_t remaining = *count - stmt->offset;
        memmove(rows, rows + stmt->offset, remaining * sizeof(GV_SQLRow));
        *count = remaining;
    }
    /* LIMIT: cap the row count. */
    if (stmt->has_limit && *count > stmt->limit) {
        *count = stmt->limit;
    }
}

static char *sql_dup_cell_value(GV_Database *db, const GV_SQLStmt *stmt,
                                const GV_SQLRow *row, const char *col,
                                int has_distances)
{
    char buf[64];
    if (sql_kw_match(col, strlen(col), "distance")) {
        float dist = row->has_distance ? row->distance
                                       : sql_row_vector_distance(db, stmt, row);
        (void)has_distances;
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
    if (has_distances) {
        if (idx == 0) return gv_dup_cstr("index");
        if (idx == 1) return gv_dup_cstr("distance");
        return gv_dup_cstr("metadata");
    }
    if (idx == 0) return gv_dup_cstr("index");
    return gv_dup_cstr("metadata");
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
        (has_distances && !result->distances)) {
        sql_free_result(result);
        sql_set_error(eng, "Out of memory building result set");
        return -1;
    }

    for (size_t c = 0; c < col_count; c++) {
        result->column_names[c] = sql_default_column_name(stmt, c, has_distances);
        if (!result->column_names[c]) {
            sql_free_result(result);
            sql_set_error(eng, "Out of memory building result set");
            return -1;
        }
    }

    for (size_t i = 0; i < row_count; i++) {
        result->indices[i] = rows[i].index;
        if (has_distances)
            result->distances[i] = rows[i].has_distance
                                       ? rows[i].distance
                                       : sql_row_vector_distance(db, stmt, &rows[i]);

        GV_SoAStorage *soa = db->soa_storage;
        GV_Metadata *meta = soa ? soa_storage_get_metadata(soa, rows[i].index) : NULL;
        result->metadata_jsons[i] = sql_metadata_to_json(meta);
        if (!result->metadata_jsons[i]) {
            sql_free_result(result);
            sql_set_error(eng, "Out of memory building result set");
            return -1;
        }

        for (size_t c = 0; c < col_count; c++) {
            const char *col = result->column_names[c];
            result->column_values[i * col_count + c] =
                sql_dup_cell_value(db, stmt, &rows[i], col, has_distances);
            if (!result->column_values[i * col_count + c]) {
                sql_free_result(result);
                sql_set_error(eng, "Out of memory building result set");
                return -1;
            }
        }
    }
    if (stmt->distinct) {
        sql_apply_distinct(result);
        sql_result_apply_limit(result, stmt);
    }
    return 0;
}

/* Executor: SELECT with ANN */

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
            if (moved && soa) {
                GV_Vector view, q;
                if (soa_storage_get_vector_view(soa, idx, &view) == 0) {
                    q.data = (float *)ann->query_vector;
                    q.dimension = ann->query_dim;
                    q.metadata = NULL;
                    rows[row_count].distance = distance(&view, &q, ann->metric);
                }
            }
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

/* Executor: SELECT with WHERE (metadata scan, no ANN) */

static int sql_exec_where_scan(SqlCtx *eng, const GV_SQLStmt *stmt,
                               GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    if (!db->soa_storage) { sql_set_error(eng, "Database has no storage"); return -1; }

    size_t stop_after = SIZE_MAX;
    if (!stmt->order_field && !stmt->distinct && stmt->has_limit) {
        size_t off = stmt->has_offset ? stmt->offset : 0;
        stop_after = off > SIZE_MAX - stmt->limit ? SIZE_MAX : off + stmt->limit;
    }
    SqlIdSet m;
    if (sql_collect_matches(db, stmt->where, stop_after, &m) != 0) {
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

/* Executor: SELECT COUNT(*) */

/* Executor: aggregate projection - COUNT(*) / SUM / MIN / MAX / AVG(column).
 * Produces a single-row, single-column result.  COUNT keeps its historical
 * contract (result->indices[0] holds the count); every aggregate also exposes
 * a formatted value in result->column_values[0]. */
static int sql_exec_aggregate(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    GV_SoAStorage *soa = db->soa_storage;
    if (!soa) { sql_set_error(eng, "Database has no storage"); return -1; }

    SqlIdSet ms;
    if (sql_collect_matches(db, stmt->where, SIZE_MAX, &ms) != 0) {
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    size_t matched = 0;     /* rows passing WHERE */
    size_t numeric_n = 0;   /* rows with a numeric agg_column value */
    double acc = 0.0;       /* SUM / AVG accumulator */
    double best = 0.0;      /* MIN / MAX running value */
    int have_best = 0;
    int numeric_agg = (stmt->agg_kind != GV_SQL_AGG_COUNT && stmt->agg_kind != GV_SQL_AGG_NONE);

    for (size_t j = 0; j < ms.n; j++) {
        size_t i = ms.ids[j];
        matched++;

        if (numeric_agg && stmt->agg_column) {
            char vbuf[4096];
            if (sql_get_metadata_value(db, i, stmt->agg_column, vbuf, sizeof(vbuf)) != 0) continue;
            char *endp = NULL;
            double v = gv_strtod_c(vbuf, &endp);
            if (endp == vbuf) continue; /* non-numeric value: skipped like SQL NULLs */
            numeric_n++;
            acc += v;
            if (!have_best || (stmt->agg_kind == GV_SQL_AGG_MIN && v < best) ||
                              (stmt->agg_kind == GV_SQL_AGG_MAX && v > best)) {
                best = v;
                have_best = 1;
            }
        }
    }

    gv_free(ms.ids);

    const char *col_name = "count";
    double dval = 0.0;
    int has_value = 1;
    switch (stmt->agg_kind) {
    case GV_SQL_AGG_SUM: col_name = "sum"; dval = acc; break;
    case GV_SQL_AGG_AVG: col_name = "avg"; if (numeric_n) dval = acc / (double)numeric_n; else has_value = 0; break;
    case GV_SQL_AGG_MIN: col_name = "min"; if (have_best) dval = best; else has_value = 0; break;
    case GV_SQL_AGG_MAX: col_name = "max"; if (have_best) dval = best; else has_value = 0; break;
    case GV_SQL_AGG_COUNT:
    default: col_name = "count"; dval = (double)matched; break;
    }

    memset(result, 0, sizeof(*result));
    result->row_count = 1;
    result->column_count = 1;
    result->column_names = (char **)gv_calloc(1, sizeof(char *));
    result->column_values = (char **)gv_calloc(1, sizeof(char *));
    result->indices = (size_t *)gv_calloc(1, sizeof(size_t));
    if (!result->column_names || !result->column_values || !result->indices) {
        sql_free_result(result);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    result->column_names[0] = gv_dup_cstr(col_name);
    char valbuf[64];
    if (!has_value) {
        result->column_values[0] = gv_dup_cstr("NULL");
    } else if (stmt->agg_kind == GV_SQL_AGG_COUNT || stmt->agg_kind == GV_SQL_AGG_NONE) {
        snprintf(valbuf, sizeof(valbuf), "%zu", matched);
        result->column_values[0] = gv_dup_cstr(valbuf);
    } else {
        gv_snprintf_c(valbuf, sizeof(valbuf), "%g", dval);
        result->column_values[0] = gv_dup_cstr(valbuf);
    }
    result->indices[0] = matched; /* COUNT value; row count for other aggregates */
    if (!result->column_names[0] || !result->column_values[0]) {
        sql_free_result(result);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    return 0;
}

/* Executor: SELECT ... GROUP BY [HAVING].  Scans rows (respecting WHERE),
 * buckets by the concatenated group-key, accumulates each projected aggregate
 * per bucket, then emits one row per surviving group. Plain projected columns
 * take their group's representative-row value. */
typedef struct {
    char *key;           /* concatenated group-key */
    size_t rep;          /* representative (first) row index */
    size_t count;        /* rows in group (COUNT(*)) */
    double *acc;         /* per-proj SUM/AVG accumulator */
    double *best;        /* per-proj MIN/MAX */
    size_t *numn;        /* per-proj numeric-sample count */
    int    *have;        /* per-proj MIN/MAX-seen flag */
    /* HAVING accumulators (independent of projection) */
    double h_acc, h_best; size_t h_numn; int h_have;
} SqlGroup;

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

/* Fold one numeric sample into an aggregate accumulator group. */
static void sql_agg_fold(GV_SQLAggKind a, double v, double *acc, double *best,
                         size_t *numn, int *have)
{
    (*numn)++;
    *acc += v;
    if (!*have || (a == GV_SQL_AGG_MIN && v < *best) || (a == GV_SQL_AGG_MAX && v > *best)) {
        *best = v; *have = 1;
    }
}

/* Final scalar value of an aggregate over a group; has_value=0 => SQL NULL. */
static double sql_agg_finalize(GV_SQLAggKind a, size_t count, double acc, double best,
                               size_t numn, int have, int *has_value)
{
    *has_value = 1;
    switch (a) {
    case GV_SQL_AGG_COUNT: return (double)count;
    case GV_SQL_AGG_SUM:   return acc;
    case GV_SQL_AGG_AVG:   if (numn) return acc / (double)numn; *has_value = 0; return 0;
    case GV_SQL_AGG_MIN:
    case GV_SQL_AGG_MAX:   if (have) return best; *has_value = 0; return 0;
    default:               return 0;
    }
}

static int sql_having_pass(const GV_SQLStmt *stmt, const SqlGroup *g)
{
    if (!stmt->has_having) return 1;
    int hv = 1;
    double v = sql_agg_finalize(stmt->having_agg, g->count, g->h_acc, g->h_best,
                                g->h_numn, g->h_have, &hv);
    if (!hv) return 0;   /* NULL never satisfies a comparison */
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

/* Executor: SELECT agg1(...), agg2(...), ... with no GROUP BY. Produces a
 * single row holding one column per projected aggregate, computed over all
 * rows passing WHERE. Mixed aggregate/plain projections are rejected by the
 * dispatcher before reaching here, so every projection has agg != NONE. */
static int sql_exec_multi_aggregate(SqlCtx *eng, const GV_SQLStmt *stmt,
                                    GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    GV_SoAStorage *soa = db->soa_storage;
    if (!soa) { sql_set_error(eng, "Database has no storage"); return -1; }

    size_t pc = stmt->proj_count;
    double *acc  = (double *)gv_calloc(pc, sizeof(double));
    double *best = (double *)gv_calloc(pc, sizeof(double));
    size_t *numn = (size_t *)gv_calloc(pc, sizeof(size_t));
    int    *have = (int *)gv_calloc(pc, sizeof(int));
    if (!acc || !best || !numn || !have) {
        gv_free(acc); gv_free(best); gv_free(numn); gv_free(have);
        sql_set_error(eng, "Out of memory");
        return -1;
    }

    SqlIdSet ms;
    if (sql_collect_matches(db, stmt->where, SIZE_MAX, &ms) != 0) {
        gv_free(acc); gv_free(best); gv_free(numn); gv_free(have);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    size_t matched = 0;
    for (size_t j = 0; j < ms.n; j++) {
        size_t i = ms.ids[j];
        matched++;

        for (size_t p = 0; p < pc; p++) {
            GV_SQLAggKind a = stmt->proj[p].agg;
            if (a == GV_SQL_AGG_COUNT || !stmt->proj[p].column) continue;
            char vbuf[4096];
            if (sql_get_metadata_value(db, i, stmt->proj[p].column, vbuf, sizeof(vbuf)) != 0)
                continue;
            char *endp = NULL;
            double v = gv_strtod_c(vbuf, &endp);
            if (endp == vbuf) continue; /* non-numeric: treated as SQL NULL */
            sql_agg_fold(a, v, &acc[p], &best[p], &numn[p], &have[p]);
        }
    }
    gv_free(ms.ids);

    memset(result, 0, sizeof(*result));
    result->row_count = 1;
    result->column_count = pc;
    result->column_names  = (char **)gv_calloc(pc, sizeof(char *));
    result->column_values = (char **)gv_calloc(pc, sizeof(char *));
    result->indices       = (size_t *)gv_calloc(1, sizeof(size_t));
    if (!result->column_names || !result->column_values || !result->indices) {
        gv_free(acc); gv_free(best); gv_free(numn); gv_free(have);
        sql_free_result(result);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    result->indices[0] = matched;

    int oom = 0;
    for (size_t p = 0; p < pc && !oom; p++) {
        GV_SQLAggKind a = stmt->proj[p].agg;
        const char *name = stmt->proj[p].alias ? stmt->proj[p].alias : sql_agg_label(a);
        result->column_names[p] = gv_dup_cstr(name);

        int hv = 1;
        double dv = sql_agg_finalize(a, matched, acc[p], best[p], numn[p], have[p], &hv);
        char valbuf[64];
        if (!hv) {
            result->column_values[p] = gv_dup_cstr("NULL");
        } else if (a == GV_SQL_AGG_COUNT) {
            snprintf(valbuf, sizeof(valbuf), "%zu", matched);
            result->column_values[p] = gv_dup_cstr(valbuf);
        } else {
            gv_snprintf_c(valbuf, sizeof(valbuf), "%g", dv);
            result->column_values[p] = gv_dup_cstr(valbuf);
        }
        if (!result->column_names[p] || !result->column_values[p]) oom = 1;
    }

    gv_free(acc); gv_free(best); gv_free(numn); gv_free(have);
    if (oom) {
        sql_free_result(result);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    return 0;
}

static void sql_group_free(SqlGroup *groups, size_t gn)
{
    for (size_t i = 0; i < gn; i++) {
        gv_free(groups[i].key);
        gv_free(groups[i].acc); gv_free(groups[i].best);
        gv_free(groups[i].numn); gv_free(groups[i].have);
    }
    gv_free(groups);
}

/** @brief GROUP BY key of row @p index: the grouped field values joined by 0x1f, absent fields as empty. */
static char *sql_group_key(GV_Database *db, const GV_SQLStmt *stmt, size_t index)
{
    size_t len = 0, cap = 64;
    char *key = (char *)gv_alloc(cap);
    if (!key) return NULL;
    key[0] = '\0';
    for (size_t gcx = 0; gcx < stmt->group_by_count; gcx++) {
        char *v = sql_field_dup(db, index, stmt->group_by[gcx]);
        size_t vl = v ? strlen(v) : 0;
        if (len + vl + 2 > cap) {
            size_t nc = cap * 2 > len + vl + 2 ? cap * 2 : len + vl + 2;
            char *nk = (char *)gv_realloc(key, nc);
            if (!nk) { gv_free(v); gv_free(key); return NULL; }
            key = nk;
            cap = nc;
        }
        if (vl) memcpy(key + len, v, vl);
        len += vl;
        key[len++] = '\x1f';
        key[len] = '\0';
        gv_free(v);
    }
    return key;
}

/** @brief Equality of two groups' keys. */
static int sql_group_key_eq(void *ctx, size_t a, size_t b)
{
    const SqlGroup *groups = (const SqlGroup *)ctx;
    return strcmp(groups[a].key, groups[b].key) == 0;
}

static int sql_exec_group_by(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    GV_Database *db = eng->db;
    GV_SoAStorage *soa = db->soa_storage;
    if (!soa) { sql_set_error(eng, "Database has no storage"); return -1; }

    size_t pc = stmt->proj_count;
    size_t gcap = 16, gn = 0;
    SqlGroup *groups = (SqlGroup *)gv_calloc(gcap, sizeof(SqlGroup));
    if (!groups) { sql_set_error(eng, "Out of memory"); return -1; }
    GV_InternSet gset;
    memset(&gset, 0, sizeof(gset));

    SqlIdSet ms;
    if (sql_collect_matches(db, stmt->where, SIZE_MAX, &ms) != 0) {
        gv_free(groups);
        sql_set_error(eng, "Out of memory");
        return -1;
    }
    for (size_t j = 0; j < ms.n; j++) {
        size_t i = ms.ids[j];

        if (gn >= gcap) {
            SqlGroup *tmp = (SqlGroup *)gv_realloc(groups, gcap * 2 * sizeof(SqlGroup));
            if (!tmp) { gv_free(ms.ids); gv_intern_free(&gset); sql_group_free(groups, gn); sql_set_error(eng, "Out of memory"); return -1; }
            groups = tmp;
            gcap *= 2;
        }
        SqlGroup *g = &groups[gn];
        memset(g, 0, sizeof(*g));
        g->key = sql_group_key(db, stmt, i);
        size_t gi = g->key ? gv_intern(&gset, gv_hash_str_fold(14695981039346656037ULL, g->key), gn, sql_group_key_eq, groups)
                           : SIZE_MAX;
        if (gi == SIZE_MAX) { gv_free(g->key); gv_free(ms.ids); gv_intern_free(&gset); sql_group_free(groups, gn); sql_set_error(eng, "Out of memory"); return -1; }
        if (gi != gn) {
            gv_free(g->key);
            g = &groups[gi];
        } else {
            g->acc  = (double *)gv_calloc(pc ? pc : 1, sizeof(double));
            g->best = (double *)gv_calloc(pc ? pc : 1, sizeof(double));
            g->numn = (size_t *)gv_calloc(pc ? pc : 1, sizeof(size_t));
            g->have = (int *)gv_calloc(pc ? pc : 1, sizeof(int));
            if (!g->acc || !g->best || !g->numn || !g->have) {
                gv_free(g->key); gv_free(g->acc); gv_free(g->best); gv_free(g->numn); gv_free(g->have);
                gv_free(ms.ids); gv_intern_free(&gset); sql_group_free(groups, gn); sql_set_error(eng, "Out of memory"); return -1;
            }
            g->rep = i;
            gn++;
        }
        g->count++;

        /* Fold this row into each projected aggregate. */
        for (size_t p = 0; p < pc; p++) {
            if (stmt->proj[p].agg == GV_SQL_AGG_NONE || stmt->proj[p].agg == GV_SQL_AGG_COUNT) continue;
            char vb[512];
            if (sql_get_metadata_value(db, i, stmt->proj[p].column, vb, sizeof(vb)) != 0) continue;
            char *ep = NULL; double v = gv_strtod_c(vb, &ep);
            if (ep == vb) continue;
            sql_agg_fold(stmt->proj[p].agg, v, &g->acc[p], &g->best[p], &g->numn[p], &g->have[p]);
        }
        /* Fold into the HAVING aggregate (if it needs a column). */
        if (stmt->has_having && stmt->having_agg != GV_SQL_AGG_COUNT && stmt->having_column) {
            char vb[512];
            if (sql_get_metadata_value(db, i, stmt->having_column, vb, sizeof(vb)) == 0) {
                char *ep = NULL; double v = gv_strtod_c(vb, &ep);
                if (ep != vb) sql_agg_fold(stmt->having_agg, v, &g->h_acc, &g->h_best, &g->h_numn, &g->h_have);
            }
        }
    }

    gv_free(ms.ids);
    gv_intern_free(&gset);
    size_t *ord = (size_t *)gv_calloc(gn ? gn : 1, sizeof(size_t));
    size_t *perm = (size_t *)gv_calloc(gn ? gn : 1, sizeof(size_t));
    GV_SQLRow *reps = (GV_SQLRow *)gv_calloc(gn ? gn : 1, sizeof(GV_SQLRow));
    if (!ord || !perm || !reps) {
        gv_free(ord); gv_free(perm); gv_free(reps);
        sql_group_free(groups, gn); sql_set_error(eng, "Out of memory"); return -1;
    }
    size_t on = 0;
    for (size_t j = 0; j < gn; j++) if (sql_having_pass(stmt, &groups[j])) ord[on++] = j;

    if (stmt->order_field && on > 1) {
        for (size_t j = 0; j < on; j++) reps[j].index = groups[ord[j]].rep;
        if (sql_sort_perm(db, stmt, reps, on, on, perm) == 0) {
            for (size_t j = 0; j < on; j++) perm[j] = ord[perm[j]];
            memcpy(ord, perm, on * sizeof(size_t));
        }
    }
    gv_free(perm);
    gv_free(reps);
    /* OFFSET/LIMIT on groups */
    size_t start = 0;
    if (stmt->has_offset && stmt->offset > 0) start = stmt->offset > on ? on : stmt->offset;
    size_t emit = on - start;
    if (stmt->has_limit && emit > stmt->limit) emit = stmt->limit;

    /* Build the result set. */
    memset(result, 0, sizeof(*result));
    result->row_count = emit;
    result->column_count = pc;
    result->column_names = (char **)gv_calloc(pc ? pc : 1, sizeof(char *));
    result->column_values = (char **)gv_calloc((emit ? emit : 1) * (pc ? pc : 1), sizeof(char *));
    result->indices = (size_t *)gv_calloc(emit ? emit : 1, sizeof(size_t));
    if (!result->column_names || !result->column_values || !result->indices) {
        gv_free(ord); sql_group_free(groups, gn); sql_free_result(result);
        sql_set_error(eng, "Out of memory"); return -1;
    }
    for (size_t p = 0; p < pc; p++) {
        const char *nm = stmt->proj[p].alias ? stmt->proj[p].alias :
                         stmt->proj[p].agg != GV_SQL_AGG_NONE ? sql_agg_label(stmt->proj[p].agg) :
                         stmt->proj[p].column;
        result->column_names[p] = gv_dup_cstr(nm ? nm : "");
        if (!result->column_names[p]) { gv_free(ord); sql_group_free(groups, gn); sql_free_result(result); sql_set_error(eng, "Out of memory"); return -1; }
    }
    for (size_t r = 0; r < emit; r++) {
        SqlGroup *g = &groups[ord[start + r]];
        result->indices[r] = g->rep;
        for (size_t p = 0; p < pc; p++) {
            char *cell;
            if (stmt->proj[p].agg == GV_SQL_AGG_NONE) {
                cell = sql_field_dup(db, g->rep, stmt->proj[p].column);
                if (!cell) cell = gv_dup_cstr("");
            } else {
                int hv = 1;
                double dv = sql_agg_finalize(stmt->proj[p].agg, g->count, g->acc[p], g->best[p],
                                             g->numn[p], g->have[p], &hv);
                char vb[64];
                if (!hv) snprintf(vb, sizeof(vb), "NULL");
                else if (stmt->proj[p].agg == GV_SQL_AGG_COUNT) snprintf(vb, sizeof(vb), "%zu", g->count);
                else gv_snprintf_c(vb, sizeof(vb), "%g", dv);
                cell = gv_dup_cstr(vb);
            }
            result->column_values[r * pc + p] = cell;
            if (!cell) { gv_free(ord); sql_group_free(groups, gn); sql_free_result(result); sql_set_error(eng, "Out of memory"); return -1; }
        }
    }

    gv_free(ord);
    sql_group_free(groups, gn);
    return 0;
}

typedef int (*SqlMutateFn)(GV_Database *db, size_t index, const GV_SQLStmt *stmt);

static int sql_mutate_delete(GV_Database *db, size_t index, const GV_SQLStmt *stmt)
{
    (void)stmt;
    return db_delete_vector_by_index_locked(db, index);
}

static int sql_mutate_update(GV_Database *db, size_t index, const GV_SQLStmt *stmt)
{
    size_t n = stmt->set_count ? stmt->set_count : 1;
    const char **keys = (const char **)gv_alloc(n * sizeof(char *));
    const char **vals = (const char **)gv_alloc(n * sizeof(char *));
    int rc = -1;
    if (keys && vals) {
        for (size_t j = 0; j < stmt->set_count; j++) {
            keys[j] = stmt->set_clauses[j].field;
            vals[j] = stmt->set_clauses[j].value;
        }
        rc = db_update_vector_metadata_locked(db, index, keys, vals, stmt->set_count);
    }
    gv_free(keys);
    gv_free(vals);
    return rc;
}

/**
 * @brief Apply @p fn under one write lock to every row matching the statement's WHERE.
 * @param done number of rows mutated
 * @return 0, or -1 if a matched row fails
 */
static int sql_mutate_matches(SqlCtx *eng, const GV_SQLStmt *stmt, SqlMutateFn fn,
                              size_t *done)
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
        if (fn(db, m.ids[j], stmt) != 0) {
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

static int sql_exec_delete(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    size_t deleted = 0;
    if (sql_mutate_matches(eng, stmt, sql_mutate_delete, &deleted) != 0) return -1;
    return sql_count_result(eng, "deleted_count", deleted, result);
}

static int sql_exec_update(SqlCtx *eng, const GV_SQLStmt *stmt, GV_SQLResult *result)
{
    size_t updated = 0;
    if (sql_mutate_matches(eng, stmt, sql_mutate_update, &updated) != 0) return -1;
    return sql_count_result(eng, "updated_count", updated, result);
}

/* Executor: INSERT */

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

    memset(result, 0, sizeof(*result));
    result->column_names = (char **)gv_calloc(1, sizeof(char *));
    result->indices = (size_t *)gv_calloc(1, sizeof(size_t));
    if (result->column_names) {
        result->column_count = 1;
        result->column_names[0] = gv_dup_cstr("inserted");
    }
    if (!result->column_names || !result->column_names[0] || !result->indices) {
        sql_free_result(result);
        sql_set_error(eng, "Out of memory");
        return -1;
    }

    int rc;
    if (stmt->set_count > 0) {
        const char **keys = (const char **)gv_alloc(stmt->set_count * sizeof(char *));
        const char **vals = (const char **)gv_alloc(stmt->set_count * sizeof(char *));
        if (!keys || !vals) {
            gv_free(keys); gv_free(vals);
            sql_free_result(result);
            sql_set_error(eng, "Out of memory");
            return -1;
        }
        for (size_t i = 0; i < stmt->set_count; i++) {
            keys[i] = stmt->set_clauses[i].field;
            vals[i] = stmt->set_clauses[i].value;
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
    result->row_count = 1;
    result->indices[0] = 1;
    return 0;
}

/* Public API */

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

int sql_execute(GV_SQLEngine *engine, const char *query, GV_SQLResult *result)
{
    if (!engine || !query || !result) return -1;

    SqlCtx ctx;
    ctx.db = engine->db;
    ctx.last_error[0] = '\0';
    SqlCtx *eng = &ctx;

    /* Tokenize */
    GV_SQLTokenBuf tbuf;
    memset(&tbuf, 0, sizeof(tbuf));
    if (sql_tokenize(&tbuf, query) != 0) {
        sql_set_error(eng, "%s", tbuf.error);
        sql_tokenbuf_free(&tbuf);
        sql_publish_error(engine, eng);
        return -1;
    }

    /* Parse */
    GV_SQLStmt *stmt = sql_parse(&tbuf);
    if (!stmt) {
        if (tbuf.error[0])
            sql_set_error(eng, "Parse error: %s", tbuf.error);
        else
            sql_set_error(eng, "Parse error: invalid SQL syntax");
        sql_tokenbuf_free(&tbuf);
        sql_publish_error(engine, eng);
        return -1;
    }

    /* Check for trailing tokens */
    if (sql_consume_trailing_semicolons(&tbuf) != 0) {
        sql_set_error(eng, "Parse error: unexpected tokens after statement");
        sql_stmt_free(stmt);
        sql_tokenbuf_free(&tbuf);
        sql_publish_error(engine, eng);
        return -1;
    }

    /* Execute */
    int rc = -1;
    switch (stmt->type) {
    case GV_SQL_STMT_SELECT: {
        /* A projection mixing aggregate and plain columns is only meaningful with
         * GROUP BY. Without it, the parser populated neither select_columns nor
         * agg_kind, so the where-scan path below would silently return raw rows.
         * Reject it instead of producing a wrong result. */
        int sel_has_agg = 0, sel_has_plain = 0;
        for (size_t i = 0; i < stmt->proj_count; i++) {
            if (stmt->proj[i].agg != GV_SQL_AGG_NONE) sel_has_agg = 1;
            else sel_has_plain = 1;
        }
        /* Without GROUP BY a multi-column projection sets neither select_columns
         * nor agg_kind. Mixing aggregate and plain columns is ill-defined and
         * rejected; multiple aggregates over the whole table are computed by the
         * dedicated multi-aggregate executor (one row, one column per aggregate). */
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
                rc = sql_exec_multi_aggregate(eng, stmt, result);
            else if (stmt->group_by_count > 0)
                rc = sql_exec_group_by(eng, stmt, result);
            else if (stmt->agg_kind != GV_SQL_AGG_NONE)
                rc = sql_exec_aggregate(eng, stmt, result);
            else
                rc = sql_exec_where_scan(eng, stmt, result);
            pthread_rwlock_unlock(&eng->db->rwlock);
        }
        break;
    }
    case GV_SQL_STMT_DELETE:
        rc = sql_exec_delete(eng, stmt, result);
        break;
    case GV_SQL_STMT_UPDATE:
        rc = sql_exec_update(eng, stmt, result);
        break;
    case GV_SQL_STMT_INSERT:
        rc = sql_exec_insert(eng, stmt, result);
        break;
    }

    sql_stmt_free(stmt);
    sql_tokenbuf_free(&tbuf);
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

    /* Tokenize */
    GV_SQLTokenBuf tbuf;
    memset(&tbuf, 0, sizeof(tbuf));
    if (sql_tokenize(&tbuf, query) != 0) {
        sql_set_error(eng, "%s", tbuf.error);
        sql_tokenbuf_free(&tbuf);
        sql_publish_error(engine, eng);
        return -1;
    }

    /* Parse */
    GV_SQLStmt *stmt = sql_parse(&tbuf);
    if (!stmt) {
        if (tbuf.error[0])
            sql_set_error(eng, "Parse error: %s", tbuf.error);
        else
            sql_set_error(eng, "Parse error: invalid SQL syntax");
        sql_tokenbuf_free(&tbuf);
        sql_publish_error(engine, eng);
        return -1;
    }

    if (sql_consume_trailing_semicolons(&tbuf) != 0) {
        sql_set_error(eng, "Parse error: unexpected tokens after statement");
        sql_stmt_free(stmt);
        sql_tokenbuf_free(&tbuf);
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
    SqlIdSet probe;
    int where_indexed = stmt->where && db->soa_storage
                            ? sql_index_candidates(db, stmt->where, &probe) : 0;
    size_t indexed_rows = where_indexed == 1 ? probe.n : 0;
    if (where_indexed == 1) gv_free(probe.ids);
    pthread_rwlock_unlock(&db->rwlock);
    const char *scan_strategy = where_indexed == 1 ? "METADATA_INDEX" : "FULL_SCAN";
    size_t scan_rows = where_indexed == 1 ? indexed_rows : total_vectors;

    /* Determine index type name */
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
    sql_tokenbuf_free(&tbuf);
    sql_publish_error(engine, eng);
    return 0;
}
