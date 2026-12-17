/**
 * @file document_extract.c
 * @brief Plain-text extraction for Markdown, HTML and PDF (uncompressed and,
 *        with zlib, FlateDecode content streams), plus a plain-text passthrough.
 */
#include "storage/document_extract.h"
#include "core/memory.h"

#include <string.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <errno.h>

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    int    oom;
} TextBuf;

static void tb_init(TextBuf *t) { t->buf = NULL; t->len = 0; t->cap = 0; t->oom = 0; }

static int tb_reserve(TextBuf *t, size_t extra) {
    if (t->oom) return -1;
    if (t->len + extra + 1 <= t->cap) return 0;
    size_t ncap = t->cap ? t->cap * 2 : 256;
    while (ncap < t->len + extra + 1) ncap *= 2;
    char *nb = (char *)gv_realloc(t->buf, ncap);
    if (!nb) { t->oom = 1; return -1; }
    t->buf = nb;
    t->cap = ncap;
    return 0;
}

static void tb_putc(TextBuf *t, char c) {
    if (tb_reserve(t, 1) != 0) return;
    t->buf[t->len++] = c;
}

static void tb_put(TextBuf *t, const char *s, size_t n) {
    if (tb_reserve(t, n) != 0) return;
    memcpy(t->buf + t->len, s, n);
    t->len += n;
}

/* Append a space unless the buffer already ends with whitespace (collapses
   runs of inter-token whitespace that formatting would otherwise introduce). */
static void tb_sep(TextBuf *t) {
    if (t->len == 0) return;
    char last = t->buf[t->len - 1];
    if (last == ' ' || last == '\n' || last == '\t') return;
    tb_putc(t, ' ');
}

static char *tb_finish(TextBuf *t) {
    if (t->oom) { gv_free(t->buf); return NULL; }
    if (tb_reserve(t, 0) != 0) { gv_free(t->buf); return NULL; }
    if (!t->buf) { /* empty document -> empty string */
        t->buf = (char *)gv_alloc(1);
        if (!t->buf) return NULL;
    }
    t->buf[t->len] = '\0';
    return t->buf;
}


static int ci_ends_with(const char *s, const char *suffix) {
    size_t ls = strlen(s), lx = strlen(suffix);
    if (lx > ls) return 0;
    const char *tail = s + (ls - lx);
    for (size_t i = 0; i < lx; i++) {
        if (tolower((unsigned char)tail[i]) != tolower((unsigned char)suffix[i])) return 0;
    }
    return 1;
}

GV_DocFormat gv_doc_format_from_extension(const char *path) {
    if (!path) return GV_DOC_FORMAT_TEXT;
    if (ci_ends_with(path, ".md") || ci_ends_with(path, ".markdown")) return GV_DOC_FORMAT_MARKDOWN;
    if (ci_ends_with(path, ".html") || ci_ends_with(path, ".htm")) return GV_DOC_FORMAT_HTML;
    if (ci_ends_with(path, ".pdf")) return GV_DOC_FORMAT_PDF;
    return GV_DOC_FORMAT_TEXT;
}

static GV_DocFormat sniff_format(const char *data, size_t len) {
    if (len >= 5 && memcmp(data, "%PDF-", 5) == 0) return GV_DOC_FORMAT_PDF;
    /* A leading '<' that opens an html/doctype tag -> HTML. */
    for (size_t i = 0; i < len && i < 256; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '<') {
            if ((len - i) >= 2) {
                char n = (char)tolower((unsigned char)data[i + 1]);
                if (n == '!' || n == 'h' || n == 'b' || n == 'p' || n == 'd') return GV_DOC_FORMAT_HTML;
            }
        }
        break;
    }
    return GV_DOC_FORMAT_TEXT;
}


static char *extract_text(const char *data, size_t len) {
    char *out = (char *)gv_alloc(len + 1);
    if (!out) return NULL;
    memcpy(out, data, len);
    out[len] = '\0';
    return out;
}


/* Decode a single entity starting at s[*i] == '&'. Writes decoded bytes to t,
   advances *i past the entity (including ';'). Falls back to emitting '&'. */
static void decode_entity(TextBuf *t, const char *s, size_t len, size_t *i) {
    size_t start = *i + 1;
    size_t j = start;
    while (j < len && s[j] != ';' && (j - start) < 10 &&
           (isalnum((unsigned char)s[j]) || s[j] == '#')) j++;
    if (j >= len || s[j] != ';') { tb_putc(t, '&'); (*i)++; return; }

    size_t nlen = j - start;
    char name[12];
    memcpy(name, s + start, nlen);
    name[nlen] = '\0';

    if (name[0] == '#') {
        long code = (name[1] == 'x' || name[1] == 'X')
            ? strtol(name + 2, NULL, 16)
            : strtol(name + 1, NULL, 10);
        if (code <= 0 || code > 0x10FFFF) { tb_putc(t, '&'); (*i)++; return; }
        if (code < 0x80) {
            tb_putc(t, (char)code);
        } else if (code < 0x800) {
            tb_putc(t, (char)(0xC0 | (code >> 6)));
            tb_putc(t, (char)(0x80 | (code & 0x3F)));
        } else if (code < 0x10000) {
            tb_putc(t, (char)(0xE0 | (code >> 12)));
            tb_putc(t, (char)(0x80 | ((code >> 6) & 0x3F)));
            tb_putc(t, (char)(0x80 | (code & 0x3F)));
        } else {
            tb_putc(t, (char)(0xF0 | (code >> 18)));
            tb_putc(t, (char)(0x80 | ((code >> 12) & 0x3F)));
            tb_putc(t, (char)(0x80 | ((code >> 6) & 0x3F)));
            tb_putc(t, (char)(0x80 | (code & 0x3F)));
        }
    } else if (strcmp(name, "amp") == 0)  tb_putc(t, '&');
    else if (strcmp(name, "lt") == 0)     tb_putc(t, '<');
    else if (strcmp(name, "gt") == 0)     tb_putc(t, '>');
    else if (strcmp(name, "quot") == 0)   tb_putc(t, '"');
    else if (strcmp(name, "apos") == 0)   tb_putc(t, '\'');
    else if (strcmp(name, "nbsp") == 0)   tb_putc(t, ' ');
    else { tb_put(t, "&", 1); tb_put(t, name, nlen); tb_putc(t, ';'); }

    *i = j + 1;
}

/* Case-insensitive match of s[i..] against a lowercase literal. */
static int ci_match(const char *s, size_t len, size_t i, const char *lit) {
    size_t n = strlen(lit);
    if (i + n > len) return 0;
    for (size_t k = 0; k < n; k++)
        if (tolower((unsigned char)s[i + k]) != lit[k]) return 0;
    return 1;
}

static char *extract_html(const char *s, size_t len) {
    TextBuf t; tb_init(&t);
    size_t i = 0;
    while (i < len) {
        if (s[i] == '<') {
            if (ci_match(s, len, i, "<!--")) {
                i += 4;
                while (i < len && !(i + 2 < len && s[i] == '-' && s[i+1] == '-' && s[i+2] == '>')) i++;
                i = (i + 3 <= len) ? i + 3 : len;
                continue;
            }
            /* script/style: skip through the matching close tag. */
            const char *skip_close = NULL;
            if (ci_match(s, len, i, "<script")) skip_close = "</script";
            else if (ci_match(s, len, i, "<style")) skip_close = "</style";
            if (skip_close) {
                i++;
                while (i < len && !ci_match(s, len, i, skip_close)) i++;
                while (i < len && s[i] != '>') i++;
                if (i < len) i++;
                tb_sep(&t);
                continue;
            }
            /* Block-level tags act as separators (word boundaries / newlines). */
            int is_break = ci_match(s, len, i, "<p") || ci_match(s, len, i, "</p") ||
                           ci_match(s, len, i, "<br") || ci_match(s, len, i, "<div") ||
                           ci_match(s, len, i, "</div") || ci_match(s, len, i, "<li") ||
                           ci_match(s, len, i, "<tr") || ci_match(s, len, i, "<h");
            while (i < len && s[i] != '>') i++;
            if (i < len) i++;
            if (is_break) tb_sep(&t); else tb_sep(&t);
            continue;
        }
        if (s[i] == '&') { decode_entity(&t, s, len, &i); continue; }
        if (s[i] == '\r') { i++; continue; }
        if (s[i] == '\n' || s[i] == '\t') { tb_sep(&t); i++; continue; }
        if (s[i] == ' ') { tb_sep(&t); i++; continue; }
        tb_putc(&t, s[i]);
        i++;
    }
    return tb_finish(&t);
}


static char *extract_markdown(const char *s, size_t len) {
    TextBuf t; tb_init(&t);
    int in_fence = 0;
    size_t i = 0;
    while (i < len) {
        size_t ls = i;
        size_t le = ls;
        while (le < len && s[le] != '\n') le++;
        size_t line_len = le - ls;

        /* fenced code block toggles on ``` or ~~~ */
        size_t p = ls;
        while (p < le && (s[p] == ' ' || s[p] == '\t')) p++;
        if (line_len - (p - ls) >= 3 &&
            ((s[p] == '`' && s[p+1] == '`' && s[p+2] == '`') ||
             (s[p] == '~' && s[p+1] == '~' && s[p+2] == '~'))) {
            in_fence = !in_fence;
            i = (le < len) ? le + 1 : le;
            continue;
        }
        if (in_fence) {
            tb_put(&t, s + ls, line_len);
            tb_putc(&t, '\n');
            i = (le < len) ? le + 1 : le;
            continue;
        }

        /* strip leading blockquote '>' , list markers and ATX heading '#' */
        while (p < le && (s[p] == '>' || s[p] == ' ' || s[p] == '\t')) p++;
        while (p < le && s[p] == '#') p++;
        if (p < le && (s[p] == ' ')) p++;
        if (p + 1 < le && (s[p] == '-' || s[p] == '*' || s[p] == '+') && s[p+1] == ' ') p += 2;
        else {
            /* ordered list "1. " */
            size_t q = p;
            while (q < le && isdigit((unsigned char)s[q])) q++;
            if (q > p && q + 1 < le && s[q] == '.' && s[q+1] == ' ') p = q + 2;
        }

        /* inline pass: drop emphasis/backticks, unwrap links/images */
        size_t k = p;
        while (k < le) {
            char c = s[k];
            if (c == '\\' && k + 1 < le) { tb_putc(&t, s[k+1]); k += 2; continue; }
            if (c == '*' || c == '_' || c == '`') { k++; continue; }
            if (c == '!' && k + 1 < le && s[k+1] == '[') { k++; continue; } /* image -> keep alt */
            if (c == '[') {
                /* [text](url) or [text][ref] -> text */
                size_t tstart = k + 1;
                size_t tend = tstart;
                while (tend < le && s[tend] != ']') tend++;
                if (tend < le) {
                    tb_put(&t, s + tstart, tend - tstart);
                    k = tend + 1;
                    if (k < le && s[k] == '(') { while (k < le && s[k] != ')') k++; if (k < le) k++; }
                    else if (k < le && s[k] == '[') { while (k < le && s[k] != ']') k++; if (k < le) k++; }
                    continue;
                }
            }
            tb_putc(&t, c);
            k++;
        }
        tb_putc(&t, '\n');
        i = (le < len) ? le + 1 : le;
    }
    return tb_finish(&t);
}


/* Emit a PDF literal string (already inside the parentheses) with escape
   handling into t. Returns index just past the closing ')'. */
static size_t pdf_emit_literal(TextBuf *t, const char *s, size_t len, size_t i) {
    int depth = 1;
    while (i < len && depth > 0) {
        char c = s[i];
        if (c == '\\' && i + 1 < len) {
            char e = s[i + 1];
            switch (e) {
                case 'n': tb_putc(t, '\n'); break;
                case 'r': tb_putc(t, ' '); break;
                case 't': tb_putc(t, '\t'); break;
                case 'b': case 'f': tb_putc(t, ' '); break;
                case '(': tb_putc(t, '('); break;
                case ')': tb_putc(t, ')'); break;
                case '\\': tb_putc(t, '\\'); break;
                default:
                    if (e >= '0' && e <= '7') {
                        int oct = 0, n = 0;
                        size_t j = i + 1;
                        while (j < len && n < 3 && s[j] >= '0' && s[j] <= '7') { oct = oct * 8 + (s[j]-'0'); j++; n++; }
                        tb_putc(t, (char)oct);
                        i = j;
                        continue;
                    }
                    tb_putc(t, e);
            }
            i += 2;
            continue;
        }
        if (c == '(') { depth++; tb_putc(t, c); i++; continue; }
        if (c == ')') { depth--; if (depth > 0) tb_putc(t, c); i++; continue; }
        tb_putc(t, c);
        i++;
    }
    return i;
}

#define PDF_MAX_INFLATED (64u * 1024u * 1024u)

/** @brief Emit text from the Tj/TJ operators in s[i..send) when the segment contains any. */
static void pdf_extract_ops(TextBuf *t, const char *s, size_t i, size_t send) {
    int has_text_op = 0;
    for (size_t p = i; p + 1 < send; p++) {
        if (s[p] == 'T' && (s[p+1] == 'j' || s[p+1] == 'J')) { has_text_op = 1; break; }
    }
    if (!has_text_op) return;
    size_t p = i;
    while (p < send) {
        if (s[p] == '(') {
            p = pdf_emit_literal(t, s, send, p + 1);
            continue;
        }
        if (s[p] == ']' || (s[p] == 'T' && p + 1 < send && (s[p+1] == 'j' || s[p+1] == 'J'))) {
            tb_sep(t);
        }
        p++;
    }
    tb_putc(t, '\n');
}

/** @brief Position of the first case-insensitive @p lit in s[a..b), or b when absent. */
static size_t pdf_find(const char *s, size_t a, size_t b, const char *lit) {
    for (size_t p = a; p < b; p++) {
        if (ci_match(s, b, p, lit)) return p;
    }
    return b;
}

/** @brief 1 when the PDF name at s[p] (just past '/') equals @p name exactly (case-insensitive). */
static int pdf_name_is(const char *s, size_t end, size_t p, const char *name) {
    size_t n = strlen(name);
    if (!ci_match(s, end, p, name)) return 0;
    return p + n >= end || !isalnum((unsigned char)s[p + n]);
}

enum { PDF_FILTER_NONE = 0, PDF_FILTER_FLATE = 1, PDF_FILTER_OTHER = 2 };

/** @brief Classify the /Filter entry of the stream dictionary s[a..b). */
static int pdf_filter_kind(const char *s, size_t a, size_t b) {
    size_t f = pdf_find(s, a, b, "/filter");
    if (f >= b) return PDF_FILTER_NONE;
    size_t p = f + 7;
    while (p < b && isspace((unsigned char)s[p])) p++;
    int array = p < b && s[p] == '[';
    if (array) p++;
    int names = 0, flate = 0;
    while (p < b) {
        while (p < b && isspace((unsigned char)s[p])) p++;
        if (p >= b || s[p] != '/') break;
        p++;
        names++;
        if (pdf_name_is(s, b, p, "flatedecode") || pdf_name_is(s, b, p, "fl")) flate++;
        while (p < b && isalnum((unsigned char)s[p])) p++;
        if (!array) break;
    }
    if (names == 1 && flate == 1) return PDF_FILTER_FLATE;
    return names == 0 ? PDF_FILTER_NONE : PDF_FILTER_OTHER;
}

/** @brief 1 when the stream dictionary s[a..b) marks a binary non-text stream (image, font, xref, object stream). */
static int pdf_dict_non_text(const char *s, size_t a, size_t b) {
    static const char *const keys[] = {"/image", "/length1", "/length2", "/length3",
                                       "/xref", "/objstm", "/metadata", "/type1c",
                                       "/cidfonttype0c", "/opentype", "/alternate"};
    for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
        if (pdf_find(s, a, b, keys[k]) < b) return 1;
    }
    return 0;
}

#ifdef GV_HAVE_ZLIB
#include <zlib.h>

/** @brief Inflate a zlib (FlateDecode) body into a new buffer; 0 on success, -1 on error or size cap. */
static int pdf_inflate(const char *in, size_t in_len, char **out, size_t *out_len) {
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (inflateInit(&zs) != Z_OK) return -1;
    size_t cap = in_len > PDF_MAX_INFLATED / 4 ? PDF_MAX_INFLATED : in_len * 4 + 1024, len = 0;
    if (cap > PDF_MAX_INFLATED) cap = PDF_MAX_INFLATED;
    char *buf = (char *)gv_alloc(cap);
    if (!buf) { inflateEnd(&zs); return -1; }
    const unsigned char *src = (const unsigned char *)in;
    size_t remaining = in_len;
    int rc = Z_OK;
    while (rc != Z_STREAM_END) {
        if (len == cap) {
            if (cap >= PDF_MAX_INFLATED) { rc = Z_MEM_ERROR; break; }
            size_t ncap = cap * 2 > PDF_MAX_INFLATED ? PDF_MAX_INFLATED : cap * 2;
            char *nb = (char *)gv_realloc(buf, ncap);
            if (!nb) { rc = Z_MEM_ERROR; break; }
            buf = nb;
            cap = ncap;
        }
        if (zs.avail_in == 0 && remaining > 0) {
            uInt chunk = remaining > 0x40000000u ? 0x40000000u : (uInt)remaining;
            zs.next_in = (Bytef *)src;
            zs.avail_in = chunk;
            src += chunk;
            remaining -= chunk;
        }
        size_t room = cap - len;
        uInt out_room = room > 0x40000000u ? 0x40000000u : (uInt)room;
        zs.next_out = (Bytef *)(buf + len);
        zs.avail_out = out_room;
        rc = inflate(&zs, Z_NO_FLUSH);
        len += (size_t)(out_room - zs.avail_out);
        if (rc == Z_STREAM_END) break;
        if (rc == Z_BUF_ERROR && zs.avail_in == 0 && remaining == 0) break;
        if (rc != Z_OK && rc != Z_BUF_ERROR) break;
    }
    inflateEnd(&zs);
    int ok = rc == Z_STREAM_END || (rc == Z_BUF_ERROR && len > 0);
    if (!ok) { gv_free(buf); return -1; }
    *out = buf;
    *out_len = len;
    return 0;
}
#endif

static char *extract_pdf(const char *s, size_t len) {
    TextBuf t; tb_init(&t);
    int failed = 0;
    size_t i = 0;
    while (i < len && !failed) {
        if (!ci_match(s, len, i, "stream") || (i >= 3 && ci_match(s, len, i - 3, "endstream"))) { i++; continue; }
        size_t dict_start = (i > 4096) ? i - 4096 : 0;
        for (size_t p = i; p > dict_start + 2; p--) {
            if (ci_match(s, i, p - 3, "obj")) { dict_start = p; break; }
        }
        int kind = pdf_filter_kind(s, dict_start, i);
        int non_text = pdf_dict_non_text(s, dict_start, i);
        i += 6;
        if (i < len && s[i] == '\r') i++;
        if (i < len && s[i] == '\n') i++;
        size_t send = i;
        while (send < len && !ci_match(s, len, send, "endstream")) send++;
        size_t next = (send < len) ? send + 9 : len;

        if (kind == PDF_FILTER_NONE) {
            pdf_extract_ops(&t, s, i, send);
        } else if (!non_text) {
#ifdef GV_HAVE_ZLIB
            char *plain = NULL;
            size_t plain_len = 0;
            if (kind == PDF_FILTER_FLATE && pdf_inflate(s + i, send - i, &plain, &plain_len) == 0) {
                pdf_extract_ops(&t, plain, 0, plain_len);
                gv_free(plain);
            } else {
                failed = 1;
            }
#else
            failed = 1;
#endif
        }
        i = next;
    }
    if (failed) {
        gv_free(t.buf);
#ifdef ENOTSUP
        errno = ENOTSUP;
#else
        errno = EINVAL;
#endif
        return NULL;
    }
    return tb_finish(&t);
}

char *gv_document_extract_text(GV_DocFormat fmt, const void *data, size_t len) {
    if (!data) return NULL;
    const char *s = (const char *)data;

    if (fmt == GV_DOC_FORMAT_AUTO) fmt = sniff_format(s, len);

    switch (fmt) {
        case GV_DOC_FORMAT_MARKDOWN: return extract_markdown(s, len);
        case GV_DOC_FORMAT_HTML:     return extract_html(s, len);
        case GV_DOC_FORMAT_PDF:      return extract_pdf(s, len);
        case GV_DOC_FORMAT_TEXT:
        default:                     return extract_text(s, len);
    }
}
