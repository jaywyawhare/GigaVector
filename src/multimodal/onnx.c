/**
 * @file onnx.c
 * @brief ONNX model serving with a BERT WordPiece tokenizer.
 *
 * When GV_HAVE_ONNX is defined the ONNX Runtime C API is used to load
 * models, run inference, and drive the cross-encoder / bi-encoder pipelines.
 * Without GV_HAVE_ONNX the model functions return errors; the WordPiece
 * tokenizer is always available.
 */

#include "multimodal/onnx.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <ctype.h>

#ifdef GV_HAVE_ONNX
#include <onnxruntime_c_api.h>
#endif

#define GV_ONNX_MAX_SEQ_LEN        512
#define GV_ONNX_VOCAB_BUCKETS      32768
#define GV_ONNX_MAX_WORD_CHARS     100
#define GV_ONNX_MAX_WORD_BYTES     400
#define GV_ONNX_DEFAULT_PAD_ID     0
#define GV_ONNX_DEFAULT_UNK_ID     100
#define GV_ONNX_DEFAULT_CLS_ID     101
#define GV_ONNX_DEFAULT_SEP_ID     102

typedef struct GV_VocabEntry {
    char                  *token;
    size_t                 len;
    int64_t                id;
    struct GV_VocabEntry  *next;
} GV_VocabEntry;

struct GV_ONNXWordPiece {
    GV_VocabEntry **buckets;
    size_t          bucket_count;
    size_t          size;
    int64_t         pad_id;
    int64_t         unk_id;
    int64_t         cls_id;
    int64_t         sep_id;
};

/** @brief djb2 hash over @p len bytes. */
static size_t vocab_hash(const char *s, size_t len, size_t bucket_count) {
    size_t h = 5381;
    for (size_t i = 0; i < len; i++) h = ((h << 5) + h) + (unsigned char)s[i];
    return h % bucket_count;
}

/** @brief Look up a token of @p len bytes; -1 when absent. */
static int64_t vocab_lookup_n(const GV_ONNXWordPiece *wp, const char *s, size_t len) {
    size_t idx = vocab_hash(s, len, wp->bucket_count);
    for (const GV_VocabEntry *e = wp->buckets[idx]; e; e = e->next) {
        if (e->len == len && memcmp(e->token, s, len) == 0) return e->id;
    }
    return -1;
}

/** @brief Insert a token unless already present (first occurrence wins). */
static int vocab_insert(GV_ONNXWordPiece *wp, const char *s, size_t len, int64_t id) {
    if (vocab_lookup_n(wp, s, len) >= 0) return 0;
    GV_VocabEntry *e = gv_alloc(sizeof(*e));
    if (!e) return -1;
    e->token = gv_alloc(len + 1);
    if (!e->token) { gv_free(e); return -1; }
    memcpy(e->token, s, len);
    e->token[len] = '\0';
    e->len = len;
    e->id = id;
    size_t idx = vocab_hash(s, len, wp->bucket_count);
    e->next = wp->buckets[idx];
    wp->buckets[idx] = e;
    wp->size++;
    return 0;
}

void onnx_wordpiece_destroy(GV_ONNXWordPiece *wp) {
    if (!wp) return;
    if (wp->buckets) {
        for (size_t i = 0; i < wp->bucket_count; i++) {
            GV_VocabEntry *e = wp->buckets[i];
            while (e) {
                GV_VocabEntry *next = e->next;
                gv_free(e->token);
                gv_free(e);
                e = next;
            }
        }
    }
    gv_free(wp->buckets);
    gv_free(wp);
}

/** @brief Resolve a special token id, falling back to @p fallback. */
static int64_t special_id(const GV_ONNXWordPiece *wp, const char *tok, int64_t fallback) {
    int64_t id = vocab_lookup_n(wp, tok, strlen(tok));
    return id >= 0 ? id : fallback;
}

GV_ONNXWordPiece *onnx_wordpiece_load(const char *vocab_path) {
    if (!vocab_path) return NULL;
    FILE *f = fopen(vocab_path, "r");
    if (!f) return NULL;

    GV_ONNXWordPiece *wp = gv_calloc(1, sizeof(*wp));
    if (!wp) { fclose(f); return NULL; }
    wp->bucket_count = GV_ONNX_VOCAB_BUCKETS;
    wp->buckets = gv_calloc(wp->bucket_count, sizeof(GV_VocabEntry *));
    if (!wp->buckets) { fclose(f); gv_free(wp); return NULL; }

    char line[1024];
    int64_t id = 0;
    int ok = 1;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        int complete = len > 0 && line[len - 1] == '\n';
        if (!complete && !feof(f)) {
            int c;
            while ((c = fgetc(f)) != EOF && c != '\n') {}
            id++;
            continue;
        }
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) len--;
        if (len > 0 && vocab_insert(wp, line, len, id) != 0) { ok = 0; break; }
        id++;
    }
    if (ferror(f)) ok = 0;
    fclose(f);

    if (!ok || wp->size == 0) {
        onnx_wordpiece_destroy(wp);
        return NULL;
    }
    wp->pad_id = special_id(wp, "[PAD]", GV_ONNX_DEFAULT_PAD_ID);
    wp->unk_id = special_id(wp, "[UNK]", GV_ONNX_DEFAULT_UNK_ID);
    wp->cls_id = special_id(wp, "[CLS]", GV_ONNX_DEFAULT_CLS_ID);
    wp->sep_id = special_id(wp, "[SEP]", GV_ONNX_DEFAULT_SEP_ID);
    return wp;
}

int64_t onnx_wordpiece_token_id(const GV_ONNXWordPiece *wp, const char *token) {
    if (!wp || !token) return -1;
    return vocab_lookup_n(wp, token, strlen(token));
}

int64_t onnx_wordpiece_special_id(const GV_ONNXWordPiece *wp, GV_ONNXSpecialToken which) {
    if (!wp) return -1;
    switch (which) {
        case GV_ONNX_TOKEN_PAD: return wp->pad_id;
        case GV_ONNX_TOKEN_UNK: return wp->unk_id;
        case GV_ONNX_TOKEN_CLS: return wp->cls_id;
        case GV_ONNX_TOKEN_SEP: return wp->sep_id;
    }
    return -1;
}

typedef struct {
    const GV_ONNXWordPiece *wp;
    int64_t *out;
    size_t   max;
    size_t   count;
} GV_WPSink;

/** @brief Number of UTF-8 characters in a byte range. */
static size_t utf8_chars(const char *s, size_t len) {
    size_t c = 0;
    for (size_t i = 0; i < len; i++) {
        if (((unsigned char)s[i] & 0xC0) != 0x80) c++;
    }
    return c;
}

/** @brief Greedy longest-match WordPiece split of one basic token. */
static void wordpiece_word(GV_WPSink *sink, const char *word, size_t wlen, int overflow) {
    if (sink->count >= sink->max || wlen == 0) return;
    if (overflow || utf8_chars(word, wlen) > GV_ONNX_MAX_WORD_CHARS) {
        sink->out[sink->count++] = sink->wp->unk_id;
        return;
    }

    int64_t pieces[GV_ONNX_MAX_WORD_BYTES];
    size_t npieces = 0;
    char key[GV_ONNX_MAX_WORD_BYTES + 3];
    size_t start = 0;
    while (start < wlen) {
        int64_t found = -1;
        size_t end = wlen;
        while (end > start) {
            if (end == wlen || ((unsigned char)word[end] & 0xC0) != 0x80) {
                size_t klen = 0;
                if (start > 0) { key[0] = '#'; key[1] = '#'; klen = 2; }
                memcpy(key + klen, word + start, end - start);
                klen += end - start;
                found = vocab_lookup_n(sink->wp, key, klen);
                if (found >= 0) break;
            }
            end--;
        }
        if (found < 0) {
            sink->out[sink->count++] = sink->wp->unk_id;
            return;
        }
        pieces[npieces++] = found;
        start = end;
    }
    for (size_t i = 0; i < npieces && sink->count < sink->max; i++) {
        sink->out[sink->count++] = pieces[i];
    }
}

/** @brief Decode one UTF-8 sequence; returns its byte length or 0 if invalid. */
static size_t utf8_decode(const unsigned char *s, uint32_t *cp) {
    if (s[0] < 0x80) { *cp = s[0]; return 1; }
    size_t len;
    uint32_t c;
    if ((s[0] & 0xE0) == 0xC0) { len = 2; c = s[0] & 0x1F; }
    else if ((s[0] & 0xF0) == 0xE0) { len = 3; c = s[0] & 0x0F; }
    else if ((s[0] & 0xF8) == 0xF0) { len = 4; c = s[0] & 0x07; }
    else return 0;
    for (size_t i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) return 0;
        c = (c << 6) | (s[i] & 0x3F);
    }
    *cp = c;
    return len;
}

/** @brief True for code points BERT splits into their own token (CJK and punctuation). */
static int is_isolated_cp(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F) ||
           (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) ||
           (cp >= 0xFF00 && cp <= 0xFF0F) || (cp >= 0x00A1 && cp <= 0x00BF);
}

/** @brief BERT basic tokenization (lowercase, whitespace and punctuation split) feeding WordPiece. */
static void basic_tokenize(GV_WPSink *sink, const char *text) {
    char word[GV_ONNX_MAX_WORD_BYTES] = {0};
    size_t wlen = 0;
    int overflow = 0;
    const unsigned char *p = (const unsigned char *)text;

    while (*p && sink->count < sink->max) {
        uint32_t cp;
        size_t clen = utf8_decode(p, &cp);
        if (clen == 0) { p++; continue; }
        if (cp < 0x80 && isspace((int)cp)) {
            wordpiece_word(sink, word, wlen, overflow);
            wlen = 0; overflow = 0;
        } else if (cp < 0x20 || cp == 0x7F) {
        } else if ((cp < 0x80 && ispunct((int)cp)) || is_isolated_cp(cp)) {
            wordpiece_word(sink, word, wlen, overflow);
            wlen = 0; overflow = 0;
            char single[4];
            for (size_t i = 0; i < clen; i++) single[i] = (char)(cp < 0x80 ? tolower((int)cp) : p[i]);
            wordpiece_word(sink, single, clen, 0);
        } else if (wlen + clen > sizeof(word)) {
            overflow = 1;
        } else {
            for (size_t i = 0; i < clen; i++) {
                word[wlen++] = (char)(cp < 0x80 ? tolower((int)p[i]) : p[i]);
            }
        }
        p += clen;
    }
    wordpiece_word(sink, word, wlen, overflow);
}

size_t onnx_wordpiece_encode(const GV_ONNXWordPiece *wp, const char *text,
                             int64_t *out_ids, size_t max_ids) {
    if (!wp || !text || !out_ids || max_ids == 0) return 0;
    GV_WPSink sink = { wp, out_ids, max_ids, 0 };
    basic_tokenize(&sink, text);
    return sink.count;
}

size_t onnx_wordpiece_encode_pair(const GV_ONNXWordPiece *wp, const char *text_a,
                                  const char *text_b, int64_t *ids,
                                  int64_t *type_ids, size_t max_len) {
    size_t specials = text_b ? 3 : 2;
    if (!wp || !text_a || !ids || max_len < specials) return 0;
    size_t budget = max_len - specials;

    int64_t *a = gv_alloc((budget + 1) * sizeof(int64_t));
    int64_t *b = text_b ? gv_alloc((budget + 1) * sizeof(int64_t)) : NULL;
    if (!a || (text_b && !b)) { gv_free(a); gv_free(b); return 0; }

    size_t la = onnx_wordpiece_encode(wp, text_a, a, budget + 1);
    size_t lb = text_b ? onnx_wordpiece_encode(wp, text_b, b, budget + 1) : 0;
    while (la + lb > budget) {
        if (la > lb) la--; else lb--;
    }

    size_t pos = 0;
    ids[pos++] = wp->cls_id;
    memcpy(ids + pos, a, la * sizeof(int64_t));
    pos += la;
    ids[pos++] = wp->sep_id;
    size_t first_len = pos;
    if (text_b) {
        memcpy(ids + pos, b, lb * sizeof(int64_t));
        pos += lb;
        ids[pos++] = wp->sep_id;
    }
    if (type_ids) {
        for (size_t i = 0; i < pos; i++) type_ids[i] = i < first_len ? 0 : 1;
    }
    gv_free(a);
    gv_free(b);
    return pos;
}

GV_ONNXTensor onnx_tensor_create(const size_t *shape, size_t ndim) {
    GV_ONNXTensor t;
    memset(&t, 0, sizeof(t));

    if (!shape || ndim == 0) return t;

    t.ndim = ndim;
    t.shape = gv_alloc(ndim * sizeof(size_t));
    if (!t.shape) return t;
    memcpy(t.shape, shape, ndim * sizeof(size_t));

    t.total_elements = 1;
    for (size_t i = 0; i < ndim; i++) {
        t.total_elements *= shape[i];
    }

    t.data = gv_calloc(t.total_elements, sizeof(float));
    if (!t.data) {
        gv_free(t.shape);
        memset(&t, 0, sizeof(t));
    }

    return t;
}

void onnx_tensor_destroy(GV_ONNXTensor *tensor) {
    if (!tensor) return;
    gv_free(tensor->data);
    gv_free(tensor->shape);
    tensor->data = NULL;
    tensor->shape = NULL;
    tensor->ndim = 0;
    tensor->total_elements = 0;
}

#ifdef GV_HAVE_ONNX

typedef enum {
    GV_ONNX_IN_IDS = 0,
    GV_ONNX_IN_MASK,
    GV_ONNX_IN_TYPE
} GV_ONNXInputRole;

struct GV_ONNXModel {
    const OrtApi       *api;
    OrtEnv             *env;
    OrtSession         *session;
    OrtSessionOptions  *session_opts;
    OrtMemoryInfo      *memory_info;

    size_t              input_count;
    char              **input_names;
    int                *input_roles;
    ONNXTensorElementDataType *input_types;
    size_t              output_count;
    char              **output_names;

    GV_ONNXConfig       config;
    GV_ONNXWordPiece   *vocab;
    pthread_mutex_t     mutex;
    char                last_error[512];
};

/** @brief Record an error message on the model. */
static void set_error(GV_ONNXModel *m, const char *msg) {
    if (!m) return;
    strncpy(m->last_error, msg, sizeof(m->last_error) - 1);
    m->last_error[sizeof(m->last_error) - 1] = '\0';
}

/** @brief Consume an OrtStatus; returns -1 and records the message on failure. */
static int check_status(GV_ONNXModel *m, OrtStatus *status) {
    if (status == NULL) return 0;
    set_error(m, m->api->GetErrorMessage(status));
    m->api->ReleaseStatus(status);
    return -1;
}

int onnx_available(void) {
    return 1;
}

/** @brief Map an input name (or position) to the BERT input it carries. */
static int classify_input(const char *name, size_t index) {
    if (name) {
        if (strstr(name, "mask")) return GV_ONNX_IN_MASK;
        if (strstr(name, "type") || strstr(name, "segment")) return GV_ONNX_IN_TYPE;
        if (strstr(name, "ids") || strstr(name, "input")) return GV_ONNX_IN_IDS;
    }
    if (index == 1) return GV_ONNX_IN_MASK;
    if (index == 2) return GV_ONNX_IN_TYPE;
    return GV_ONNX_IN_IDS;
}

/** @brief Load vocab.txt from the model's directory. */
static GV_ONNXWordPiece *load_model_vocab(const char *model_path) {
    const char *slash = strrchr(model_path, '/');
#ifdef _WIN32
    const char *bslash = strrchr(model_path, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
    size_t dir_len = slash ? (size_t)(slash - model_path) + 1 : 0;
    const char *name = "vocab.txt";
    char *path = gv_alloc(dir_len + strlen(name) + 1);
    if (!path) return NULL;
    memcpy(path, model_path, dir_len);
    strcpy(path + dir_len, name);
    GV_ONNXWordPiece *wp = onnx_wordpiece_load(path);
    gv_free(path);
    return wp;
}

/** @brief Read session input/output names and input element types. */
static int load_io_info(GV_ONNXModel *m) {
    OrtAllocator *allocator = NULL;
    if (check_status(m, m->api->GetAllocatorWithDefaultOptions(&allocator))) return -1;

    if (check_status(m, m->api->SessionGetInputCount(m->session, &m->input_count))) return -1;
    if (m->input_count == 0) { set_error(m, "Model declares no inputs"); return -1; }
    m->input_names = gv_calloc(m->input_count, sizeof(char *));
    m->input_roles = gv_calloc(m->input_count, sizeof(int));
    m->input_types = gv_calloc(m->input_count, sizeof(ONNXTensorElementDataType));
    if (!m->input_names || !m->input_roles || !m->input_types) return -1;

    for (size_t i = 0; i < m->input_count; i++) {
        char *name = NULL;
        if (check_status(m, m->api->SessionGetInputName(m->session, i, allocator, &name))) return -1;
        m->input_names[i] = gv_dup_cstr(name);
        (void)check_status(m, m->api->AllocatorFree(allocator, name));
        if (!m->input_names[i]) return -1;
        m->input_roles[i] = classify_input(m->input_names[i], i);

        OrtTypeInfo *ti = NULL;
        if (check_status(m, m->api->SessionGetInputTypeInfo(m->session, i, &ti))) return -1;
        const OrtTensorTypeAndShapeInfo *tsi = NULL;
        ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        int rc = check_status(m, m->api->CastTypeInfoToTensorInfo(ti, &tsi));
        if (rc == 0 && tsi) rc = check_status(m, m->api->GetTensorElementType(tsi, &et));
        m->api->ReleaseTypeInfo(ti);
        if (rc != 0) return -1;
        if (et != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 &&
            et != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
            et != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            set_error(m, "Unsupported model input element type");
            return -1;
        }
        m->input_types[i] = et;
    }

    if (check_status(m, m->api->SessionGetOutputCount(m->session, &m->output_count))) return -1;
    if (m->output_count == 0) { set_error(m, "Model declares no outputs"); return -1; }
    m->output_names = gv_calloc(m->output_count, sizeof(char *));
    if (!m->output_names) return -1;
    for (size_t i = 0; i < m->output_count; i++) {
        char *name = NULL;
        if (check_status(m, m->api->SessionGetOutputName(m->session, i, allocator, &name))) return -1;
        m->output_names[i] = gv_dup_cstr(name);
        (void)check_status(m, m->api->AllocatorFree(allocator, name));
        if (!m->output_names[i]) return -1;
    }
    return 0;
}

GV_ONNXModel *onnx_load(const GV_ONNXConfig *config) {
    if (!config || !config->model_path) {
        fprintf(stderr, "onnx_load: NULL config or model_path\n");
        return NULL;
    }

    GV_ONNXModel *m = gv_calloc(1, sizeof(GV_ONNXModel));
    if (!m) return NULL;

    m->config = *config;
    pthread_mutex_init(&m->mutex, NULL);

    m->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!m->api) {
        set_error(m, "Failed to obtain ORT API");
        goto fail;
    }

    if (check_status(m, m->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "onnx", &m->env))) goto fail;
    if (check_status(m, m->api->CreateSessionOptions(&m->session_opts))) goto fail;

    int threads = config->num_threads > 0 ? config->num_threads : 4;
    if (check_status(m, m->api->SetIntraOpNumThreads(m->session_opts, threads))) goto fail;
    if (check_status(m, m->api->SetInterOpNumThreads(m->session_opts, 1))) goto fail;

    GraphOptimizationLevel opt;
    switch (config->optimization_level) {
        case 0:  opt = ORT_DISABLE_ALL;     break;
        case 1:  opt = ORT_ENABLE_BASIC;    break;
        case 3:  opt = ORT_ENABLE_ALL;      break;
        default: opt = ORT_ENABLE_EXTENDED; break;
    }
    if (check_status(m, m->api->SetSessionGraphOptimizationLevel(m->session_opts, opt))) goto fail;

    if (config->use_gpu) {
        OrtCUDAProviderOptions cuda_opts;
        memset(&cuda_opts, 0, sizeof(cuda_opts));
        cuda_opts.device_id = 0;
        OrtStatus *st = m->api->SessionOptionsAppendExecutionProvider_CUDA(m->session_opts, &cuda_opts);
        if (st) {
            fprintf(stderr, "onnx_load: CUDA provider unavailable, using CPU: %s\n",
                    m->api->GetErrorMessage(st));
            m->api->ReleaseStatus(st);
        }
    }

    if (check_status(m, m->api->CreateSession(m->env, config->model_path,
                                              m->session_opts, &m->session))) goto fail;
    if (check_status(m, m->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                                    &m->memory_info))) goto fail;
    if (load_io_info(m) != 0) goto fail;

    m->vocab = load_model_vocab(config->model_path);
    return m;

fail:
    if (m->last_error[0]) fprintf(stderr, "onnx_load: %s\n", m->last_error);
    onnx_destroy(m);
    return NULL;
}

void onnx_destroy(GV_ONNXModel *model) {
    if (!model) return;

    pthread_mutex_destroy(&model->mutex);

    if (model->api) {
        if (model->memory_info)  model->api->ReleaseMemoryInfo(model->memory_info);
        if (model->session)      model->api->ReleaseSession(model->session);
        if (model->session_opts) model->api->ReleaseSessionOptions(model->session_opts);
        if (model->env)          model->api->ReleaseEnv(model->env);
    }

    if (model->input_names) {
        for (size_t i = 0; i < model->input_count; i++) gv_free(model->input_names[i]);
        gv_free(model->input_names);
    }
    gv_free(model->input_roles);
    gv_free(model->input_types);
    if (model->output_names) {
        for (size_t i = 0; i < model->output_count; i++) gv_free(model->output_names[i]);
        gv_free(model->output_names);
    }

    onnx_wordpiece_destroy(model->vocab);
    gv_free(model);
}

/** @brief Size in bytes of one element of a supported input type. */
static size_t elem_size(ONNXTensorElementDataType et) {
    return et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? sizeof(int64_t) : 4;
}

/** @brief Allocate a buffer of type @p et holding @p n values from int64 or float source. */
static void *convert_buffer(ONNXTensorElementDataType et, const int64_t *isrc,
                            const float *fsrc, size_t n) {
    void *buf = gv_alloc(n ? n * elem_size(et) : 1);
    if (!buf) return NULL;
    for (size_t i = 0; i < n; i++) {
        double v = isrc ? (double)isrc[i] : (double)fsrc[i];
        if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) ((int64_t *)buf)[i] = (int64_t)v;
        else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) ((int32_t *)buf)[i] = (int32_t)v;
        else ((float *)buf)[i] = (float)v;
    }
    return buf;
}

/** @brief Read the shape of a float output tensor; fails on non-float or > 4 dims. */
static int output_shape(GV_ONNXModel *m, const OrtValue *v, int64_t *dims,
                        size_t *ndim, size_t *count) {
    OrtTensorTypeAndShapeInfo *info = NULL;
    if (check_status(m, m->api->GetTensorTypeAndShape(v, &info))) return -1;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    int rc = check_status(m, m->api->GetTensorElementType(info, &et));
    if (rc == 0) rc = check_status(m, m->api->GetDimensionsCount(info, ndim));
    if (rc == 0 && *ndim > 4) { set_error(m, "Output tensor rank too large"); rc = -1; }
    if (rc == 0) rc = check_status(m, m->api->GetDimensions(info, dims, *ndim));
    if (rc == 0) rc = check_status(m, m->api->GetTensorShapeElementCount(info, count));
    m->api->ReleaseTensorTypeAndShapeInfo(info);
    if (rc == 0 && et != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        set_error(m, "Output tensor is not float32");
        rc = -1;
    }
    return rc;
}

/** @brief Run the session on token tensors [batch, seq]; returns output 0 in @p out. */
static int run_tokens(GV_ONNXModel *m, const int64_t *ids, const int64_t *mask,
                      const int64_t *types, size_t batch, size_t seq, OrtValue **out) {
    size_t n = batch * seq;
    int64_t shape[2] = { (int64_t)batch, (int64_t)seq };
    OrtValue **vals = gv_calloc(m->input_count, sizeof(OrtValue *));
    void **bufs = gv_calloc(m->input_count, sizeof(void *));
    int rc = -1;
    *out = NULL;
    if (!vals || !bufs) goto done;

    for (size_t i = 0; i < m->input_count; i++) {
        const int64_t *src = m->input_roles[i] == GV_ONNX_IN_MASK ? mask
                           : m->input_roles[i] == GV_ONNX_IN_TYPE ? types : ids;
        bufs[i] = convert_buffer(m->input_types[i], src, NULL, n);
        if (!bufs[i]) goto done;
        if (check_status(m, m->api->CreateTensorWithDataAsOrtValue(
                m->memory_info, bufs[i], n * elem_size(m->input_types[i]),
                shape, 2, m->input_types[i], &vals[i]))) goto done;
    }

    const char *out_name = m->output_names[0];
    if (check_status(m, m->api->Run(m->session, NULL,
                                    (const char *const *)m->input_names,
                                    (const OrtValue *const *)vals, m->input_count,
                                    &out_name, 1, out))) goto done;
    rc = 0;

done:
    if (vals) {
        for (size_t i = 0; i < m->input_count; i++) {
            if (vals[i]) m->api->ReleaseValue(vals[i]);
        }
    }
    if (bufs) {
        for (size_t i = 0; i < m->input_count; i++) gv_free(bufs[i]);
    }
    gv_free(vals);
    gv_free(bufs);
    return rc;
}

int onnx_infer(GV_ONNXModel *model, const GV_ONNXTensor *inputs,
               size_t input_count, GV_ONNXTensor *outputs,
               size_t output_count) {
    if (!model || !inputs || !outputs) return -1;
    if (input_count == 0 || output_count == 0) return -1;
    if (input_count != model->input_count || output_count > model->output_count) {
        set_error(model, "Input/output count mismatch");
        return -1;
    }

    int rc = -1;
    pthread_mutex_lock(&model->mutex);

    OrtValue **ort_inputs = gv_calloc(input_count, sizeof(OrtValue *));
    void **bufs = gv_calloc(input_count, sizeof(void *));
    OrtValue **ort_outputs = gv_calloc(output_count, sizeof(OrtValue *));
    int64_t *shape64 = NULL;
    if (!ort_inputs || !bufs || !ort_outputs) goto cleanup;

    for (size_t i = 0; i < input_count; i++) {
        if (!inputs[i].data || !inputs[i].shape || inputs[i].ndim == 0) {
            set_error(model, "Invalid input tensor");
            goto cleanup;
        }
        shape64 = gv_alloc(inputs[i].ndim * sizeof(int64_t));
        if (!shape64) goto cleanup;
        for (size_t d = 0; d < inputs[i].ndim; d++) shape64[d] = (int64_t)inputs[i].shape[d];
        ONNXTensorElementDataType et = model->input_types[i];
        bufs[i] = convert_buffer(et, NULL, inputs[i].data, inputs[i].total_elements);
        if (!bufs[i]) goto cleanup;
        OrtStatus *s = model->api->CreateTensorWithDataAsOrtValue(
            model->memory_info, bufs[i], inputs[i].total_elements * elem_size(et),
            shape64, inputs[i].ndim, et, &ort_inputs[i]);
        gv_free(shape64);
        shape64 = NULL;
        if (check_status(model, s)) goto cleanup;
    }

    if (check_status(model, model->api->Run(
            model->session, NULL,
            (const char *const *)model->input_names,
            (const OrtValue *const *)ort_inputs, input_count,
            (const char *const *)model->output_names, output_count, ort_outputs))) goto cleanup;

    rc = 0;
    for (size_t i = 0; i < output_count && rc == 0; i++) {
        int64_t dims[4];
        size_t ndim = 0, count = 0;
        float *out_data = NULL;
        if (!ort_outputs[i] || output_shape(model, ort_outputs[i], dims, &ndim, &count) != 0) {
            rc = -1;
            break;
        }
        if (count != outputs[i].total_elements || !outputs[i].data) {
            set_error(model, "Output tensor size does not match the provided buffer");
            rc = -1;
            break;
        }
        if (check_status(model, model->api->GetTensorMutableData(ort_outputs[i], (void **)&out_data)) ||
            !out_data) {
            rc = -1;
            break;
        }
        memcpy(outputs[i].data, out_data, count * sizeof(float));
    }

cleanup:
    gv_free(shape64);
    if (ort_outputs) {
        for (size_t i = 0; i < output_count; i++) {
            if (ort_outputs[i]) model->api->ReleaseValue(ort_outputs[i]);
        }
    }
    if (ort_inputs) {
        for (size_t i = 0; i < input_count; i++) {
            if (ort_inputs[i]) model->api->ReleaseValue(ort_inputs[i]);
        }
    }
    if (bufs) {
        for (size_t i = 0; i < input_count; i++) gv_free(bufs[i]);
    }
    gv_free(ort_outputs);
    gv_free(ort_inputs);
    gv_free(bufs);
    pthread_mutex_unlock(&model->mutex);
    return rc;
}

typedef struct {
    int64_t *ids;
    int64_t *mask;
    int64_t *types;
    size_t  *lens;
    size_t   seq;
} GV_ONNXBatch;

/** @brief Tokenize up to @p count inputs (pairs when @p b is set) into a padded batch. */
static int build_batch(GV_ONNXModel *m, GV_ONNXBatch *bt, const char *a_single,
                       const char **a, const char **b, size_t count) {
    memset(bt, 0, sizeof(*bt));
    int64_t *tmp_ids = gv_alloc(count * GV_ONNX_MAX_SEQ_LEN * sizeof(int64_t));
    int64_t *tmp_types = gv_alloc(count * GV_ONNX_MAX_SEQ_LEN * sizeof(int64_t));
    bt->lens = gv_alloc(count * sizeof(size_t));
    if (!tmp_ids || !tmp_types || !bt->lens) goto fail;

    for (size_t i = 0; i < count; i++) {
        const char *first = a_single ? a_single : a[i];
        const char *second = b ? b[i] : NULL;
        if (!first || (b && !second)) { set_error(m, "NULL text in batch"); goto fail; }
        bt->lens[i] = onnx_wordpiece_encode_pair(m->vocab, first, second,
                                                 tmp_ids + i * GV_ONNX_MAX_SEQ_LEN,
                                                 tmp_types + i * GV_ONNX_MAX_SEQ_LEN,
                                                 GV_ONNX_MAX_SEQ_LEN);
        if (bt->lens[i] == 0) { set_error(m, "Tokenization failed"); goto fail; }
        if (bt->lens[i] > bt->seq) bt->seq = bt->lens[i];
    }

    size_t n = count * bt->seq;
    bt->ids = gv_alloc(n * sizeof(int64_t));
    bt->mask = gv_alloc(n * sizeof(int64_t));
    bt->types = gv_alloc(n * sizeof(int64_t));
    if (!bt->ids || !bt->mask || !bt->types) goto fail;
    for (size_t i = 0; i < count; i++) {
        for (size_t t = 0; t < bt->seq; t++) {
            size_t o = i * bt->seq + t;
            int real = t < bt->lens[i];
            bt->ids[o] = real ? tmp_ids[i * GV_ONNX_MAX_SEQ_LEN + t] : m->vocab->pad_id;
            bt->types[o] = real ? tmp_types[i * GV_ONNX_MAX_SEQ_LEN + t] : 0;
            bt->mask[o] = real;
        }
    }
    gv_free(tmp_ids);
    gv_free(tmp_types);
    return 0;

fail:
    gv_free(tmp_ids);
    gv_free(tmp_types);
    gv_free(bt->lens);
    gv_free(bt->ids);
    gv_free(bt->mask);
    gv_free(bt->types);
    memset(bt, 0, sizeof(*bt));
    return -1;
}

/** @brief Release a batch built by build_batch. */
static void free_batch(GV_ONNXBatch *bt) {
    gv_free(bt->lens);
    gv_free(bt->ids);
    gv_free(bt->mask);
    gv_free(bt->types);
}

int onnx_rerank(GV_ONNXModel *model, const char *query_text,
                const char **doc_texts, size_t doc_count, float *scores) {
    if (!model || !query_text || !doc_texts || !scores) return -1;
    if (doc_count == 0) return -1;
    if (!model->vocab) {
        set_error(model, "No vocab.txt next to the model - cannot tokenize");
        return -1;
    }

    size_t batch = model->config.max_batch_size > 0 ? model->config.max_batch_size : 32;
    int rc = 0;
    pthread_mutex_lock(&model->mutex);
    for (size_t base = 0; base < doc_count && rc == 0; base += batch) {
        size_t chunk = doc_count - base < batch ? doc_count - base : batch;
        GV_ONNXBatch bt;
        if (build_batch(model, &bt, query_text, NULL, doc_texts + base, chunk) != 0) {
            rc = -1;
            break;
        }
        OrtValue *out = NULL;
        rc = run_tokens(model, bt.ids, bt.mask, bt.types, chunk, bt.seq, &out);
        free_batch(&bt);
        if (rc != 0) break;

        int64_t dims[4];
        size_t ndim = 0, count = 0;
        float *data = NULL;
        rc = output_shape(model, out, dims, &ndim, &count);
        if (rc == 0 && (ndim < 1 || ndim > 2 || dims[0] != (int64_t)chunk ||
                        (ndim == 2 && dims[1] < 1))) {
            set_error(model, "Unexpected cross-encoder output shape");
            rc = -1;
        }
        if (rc == 0) rc = check_status(model, model->api->GetTensorMutableData(out, (void **)&data));
        if (rc == 0 && !data) rc = -1;
        if (rc == 0) {
            size_t cols = ndim == 2 ? (size_t)dims[1] : 1;
            for (size_t d = 0; d < chunk; d++) scores[base + d] = data[d * cols + cols - 1];
        }
        model->api->ReleaseValue(out);
    }
    pthread_mutex_unlock(&model->mutex);
    return rc;
}

int onnx_embed(GV_ONNXModel *model, const char **texts,
               size_t text_count, float *embeddings, size_t dimension) {
    if (!model || !texts || !embeddings) return -1;
    if (text_count == 0 || dimension == 0) return -1;
    if (!model->vocab) {
        set_error(model, "No vocab.txt next to the model - cannot tokenize");
        return -1;
    }

    size_t batch = model->config.max_batch_size > 0 ? model->config.max_batch_size : 32;
    int rc = 0;
    pthread_mutex_lock(&model->mutex);
    for (size_t base = 0; base < text_count && rc == 0; base += batch) {
        size_t chunk = text_count - base < batch ? text_count - base : batch;
        GV_ONNXBatch bt;
        if (build_batch(model, &bt, NULL, texts + base, NULL, chunk) != 0) {
            rc = -1;
            break;
        }
        OrtValue *out = NULL;
        rc = run_tokens(model, bt.ids, bt.mask, bt.types, chunk, bt.seq, &out);
        if (rc != 0) { free_batch(&bt); break; }

        int64_t dims[4];
        size_t ndim = 0, count = 0;
        float *data = NULL;
        rc = output_shape(model, out, dims, &ndim, &count);
        if (rc == 0) {
            int ok2 = ndim == 2 && dims[0] == (int64_t)chunk && dims[1] == (int64_t)dimension;
            int ok3 = ndim == 3 && dims[0] == (int64_t)chunk && dims[1] == (int64_t)bt.seq &&
                      dims[2] == (int64_t)dimension;
            if (!ok2 && !ok3) {
                set_error(model, "Encoder output shape does not match the requested dimension");
                rc = -1;
            }
        }
        if (rc == 0) rc = check_status(model, model->api->GetTensorMutableData(out, (void **)&data));
        if (rc == 0 && !data) rc = -1;
        if (rc == 0) {
            for (size_t i = 0; i < chunk; i++) {
                float *dst = embeddings + (base + i) * dimension;
                if (ndim == 2) {
                    memcpy(dst, data + i * dimension, dimension * sizeof(float));
                    continue;
                }
                memset(dst, 0, dimension * sizeof(float));
                size_t len = bt.lens[i];
                for (size_t t = 0; t < len; t++) {
                    const float *row = data + (i * bt.seq + t) * dimension;
                    for (size_t d = 0; d < dimension; d++) dst[d] += row[d];
                }
                for (size_t d = 0; d < dimension; d++) dst[d] /= (float)len;
            }
        }
        model->api->ReleaseValue(out);
        free_batch(&bt);
    }
    pthread_mutex_unlock(&model->mutex);
    return rc;
}

int onnx_get_input_info(const GV_ONNXModel *model, size_t *input_count,
                        char ***input_names) {
    if (!model || !input_count || !input_names) return -1;

    *input_count = model->input_count;
    *input_names = gv_calloc(model->input_count, sizeof(char *));
    if (!*input_names) return -1;

    for (size_t i = 0; i < model->input_count; i++) {
        (*input_names)[i] = model->input_names[i] ? gv_dup_cstr(model->input_names[i]) : NULL;
    }
    return 0;
}

int onnx_get_output_info(const GV_ONNXModel *model, size_t *output_count,
                         char ***output_names) {
    if (!model || !output_count || !output_names) return -1;

    *output_count = model->output_count;
    *output_names = gv_calloc(model->output_count, sizeof(char *));
    if (!*output_names) return -1;

    for (size_t i = 0; i < model->output_count; i++) {
        (*output_names)[i] = model->output_names[i] ? gv_dup_cstr(model->output_names[i]) : NULL;
    }
    return 0;
}

#else /* !GV_HAVE_ONNX */

int onnx_available(void) {
    return 0;
}

GV_ONNXModel *onnx_load(const GV_ONNXConfig *config) {
    (void)config;
    fprintf(stderr,
            "onnx_load: ONNX Runtime not available "
            "(compile with -DGV_HAVE_ONNX)\n");
    return NULL;
}

void onnx_destroy(GV_ONNXModel *model) {
    (void)model;
}

int onnx_infer(GV_ONNXModel *model, const GV_ONNXTensor *inputs,
               size_t input_count, GV_ONNXTensor *outputs,
               size_t output_count) {
    (void)model; (void)inputs; (void)input_count;
    (void)outputs; (void)output_count;
    return -1;
}

int onnx_rerank(GV_ONNXModel *model, const char *query_text,
                const char **doc_texts, size_t doc_count, float *scores) {
    (void)model; (void)query_text; (void)doc_texts;
    (void)doc_count; (void)scores;
    return -1;
}

int onnx_embed(GV_ONNXModel *model, const char **texts,
               size_t text_count, float *embeddings, size_t dimension) {
    (void)model; (void)texts; (void)text_count;
    (void)embeddings; (void)dimension;
    return -1;
}

int onnx_get_input_info(const GV_ONNXModel *model, size_t *input_count,
                        char ***input_names) {
    (void)model; (void)input_count; (void)input_names;
    return -1;
}

int onnx_get_output_info(const GV_ONNXModel *model, size_t *output_count,
                         char ***output_names) {
    (void)model; (void)output_count; (void)output_names;
    return -1;
}

#endif /* GV_HAVE_ONNX */
