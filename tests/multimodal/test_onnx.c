#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "multimodal/onnx.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_onnx_available(void) {
    int avail = onnx_available();
    ASSERT(avail == 0 || avail == 1, "onnx_available should return 0 or 1");
    return 0;
}

static int test_load_nonexistent(void) {
    char model_path[512];
    ASSERT(gv_test_make_temp_path(model_path, sizeof(model_path), "gv_test_onnx_missing", ".onnx") == 0,
           "model temp path");

    GV_ONNXConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model_path = model_path;
    cfg.num_threads = 1;
    cfg.use_gpu = 0;
    cfg.max_batch_size = 1;
    cfg.optimization_level = 0;

    GV_ONNXModel *model = onnx_load(&cfg);
    ASSERT(model == NULL, "onnx_load with nonexistent file should return NULL");
    return 0;
}

static int test_load_null_path(void) {
    GV_ONNXConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model_path = NULL;
    cfg.num_threads = 1;
    cfg.use_gpu = 0;
    cfg.max_batch_size = 1;
    cfg.optimization_level = 0;

    GV_ONNXModel *model = onnx_load(&cfg);
    ASSERT(model == NULL, "onnx_load with NULL path should return NULL");
    return 0;
}

static int test_destroy_null(void) {
    onnx_destroy(NULL);
    return 0;
}

static int test_tensor_create_1d(void) {
    size_t shape[] = {10};
    GV_ONNXTensor t = onnx_tensor_create(shape, 1);
    ASSERT(t.data != NULL, "tensor data should be allocated");
    ASSERT(t.shape != NULL, "tensor shape should be allocated");
    ASSERT(t.ndim == 1, "tensor ndim should be 1");
    ASSERT(t.total_elements == 10, "tensor total_elements should be 10");
    ASSERT(t.shape[0] == 10, "tensor shape[0] should be 10");

    for (size_t i = 0; i < t.total_elements; i++) {
        ASSERT(t.data[i] == 0.0f, "tensor data should be zero-initialized");
    }

    onnx_tensor_destroy(&t);
    ASSERT(t.data == NULL, "tensor data should be NULL after destroy");
    ASSERT(t.shape == NULL, "tensor shape should be NULL after destroy");
    return 0;
}

static int test_tensor_create_2d(void) {
    size_t shape[] = {3, 4};
    GV_ONNXTensor t = onnx_tensor_create(shape, 2);
    ASSERT(t.data != NULL, "2D tensor data should be allocated");
    ASSERT(t.shape != NULL, "2D tensor shape should be allocated");
    ASSERT(t.ndim == 2, "tensor ndim should be 2");
    ASSERT(t.total_elements == 12, "tensor total_elements should be 3*4=12");
    ASSERT(t.shape[0] == 3, "shape[0] should be 3");
    ASSERT(t.shape[1] == 4, "shape[1] should be 4");

    onnx_tensor_destroy(&t);
    return 0;
}

static int test_tensor_create_3d(void) {
    size_t shape[] = {2, 3, 5};
    GV_ONNXTensor t = onnx_tensor_create(shape, 3);
    ASSERT(t.data != NULL, "3D tensor data should be allocated");
    ASSERT(t.ndim == 3, "tensor ndim should be 3");
    ASSERT(t.total_elements == 30, "tensor total_elements should be 2*3*5=30");
    ASSERT(t.shape[0] == 2, "shape[0]");
    ASSERT(t.shape[1] == 3, "shape[1]");
    ASSERT(t.shape[2] == 5, "shape[2]");

    onnx_tensor_destroy(&t);
    return 0;
}

static int test_tensor_create_single_element(void) {
    size_t shape[] = {1};
    GV_ONNXTensor t = onnx_tensor_create(shape, 1);
    ASSERT(t.data != NULL, "single element tensor data should be allocated");
    ASSERT(t.total_elements == 1, "total_elements should be 1");

    t.data[0] = 42.0f;
    ASSERT(t.data[0] == 42.0f, "should be able to write to tensor data");

    onnx_tensor_destroy(&t);
    return 0;
}

static int test_tensor_destroy_null_data(void) {
    GV_ONNXTensor t;
    memset(&t, 0, sizeof(t));
    t.data = NULL;
    t.shape = NULL;
    t.ndim = 0;
    t.total_elements = 0;
    onnx_tensor_destroy(&t);
    return 0;
}

static int test_tensor_write_read(void) {
    size_t shape[] = {2, 3};
    GV_ONNXTensor t = onnx_tensor_create(shape, 2);
    ASSERT(t.data != NULL, "tensor data");

    for (size_t i = 0; i < t.total_elements; i++) {
        t.data[i] = (float)i * 1.5f;
    }

    for (size_t i = 0; i < t.total_elements; i++) {
        float expected = (float)i * 1.5f;
        ASSERT(t.data[i] == expected, "tensor data should match written values");
    }

    onnx_tensor_destroy(&t);
    return 0;
}

static int test_infer_null_model(void) {
    size_t shape[] = {1, 4};
    GV_ONNXTensor input = onnx_tensor_create(shape, 2);
    GV_ONNXTensor output = onnx_tensor_create(shape, 2);

    int rc = onnx_infer(NULL, &input, 1, &output, 1);
    ASSERT(rc != 0, "onnx_infer with NULL model should fail");

    onnx_tensor_destroy(&input);
    onnx_tensor_destroy(&output);
    return 0;
}

static int test_rerank_null_model(void) {
    const char *docs[] = {"hello", "world"};
    float scores[2] = {0};
    int rc = onnx_rerank(NULL, "query", docs, 2, scores);
    ASSERT(rc != 0, "onnx_rerank with NULL model should fail");
    return 0;
}

static int test_embed_null_model(void) {
    const char *texts[] = {"hello"};
    float embeddings[4] = {0};
    int rc = onnx_embed(NULL, texts, 1, embeddings, 4);
    ASSERT(rc != 0, "onnx_embed with NULL model should fail");
    return 0;
}

static int test_get_input_info_null(void) {
    size_t count = 0;
    char **names = NULL;
    int rc = onnx_get_input_info(NULL, &count, &names);
    ASSERT(rc != 0, "onnx_get_input_info with NULL model should fail");
    return 0;
}

static int write_vocab(char *path, size_t size, const char *contents) {
    if (gv_test_make_temp_path(path, size, "gv_test_onnx_vocab", ".txt") != 0) return -1;
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fputs(contents, f);
    fclose(f);
    return 0;
}

static int test_wordpiece_encode(void) {
    char path[512];
    ASSERT(write_vocab(path, sizeof(path),
           "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\nun\n##aff\n##able\n,\n!\nplay\n##ing\n") == 0,
           "write vocab");
    GV_ONNXWordPiece *wp = onnx_wordpiece_load(path);
    remove(path);
    ASSERT(wp != NULL, "vocab load");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_CLS) == 2, "cls id from vocab");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_SEP) == 3, "sep id from vocab");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_UNK) == 1, "unk id from vocab");
    ASSERT(onnx_wordpiece_token_id(wp, "##able") == 8, "token id lookup");
    ASSERT(onnx_wordpiece_token_id(wp, "missing") == -1, "absent token");

    int64_t ids[32];
    size_t n = onnx_wordpiece_encode(wp, "Hello, UNaffable  world!", ids, 32);
    int64_t expect[] = {4, 9, 6, 7, 8, 5, 10};
    ASSERT(n == 7, "basic + wordpiece token count");
    for (size_t i = 0; i < n; i++) ASSERT(ids[i] == expect[i], "wordpiece ids");

    n = onnx_wordpiece_encode(wp, "playing xyz unafx", ids, 32);
    ASSERT(n == 4 && ids[0] == 11 && ids[1] == 12 && ids[2] == 1 && ids[3] == 1,
           "continuation pieces and whole-word [UNK]");

    n = onnx_wordpiece_encode(wp, "hello world hello", ids, 2);
    ASSERT(n == 2, "encode respects max_ids");

    int64_t types[16];
    n = onnx_wordpiece_encode_pair(wp, "hello", "world", ids, types, 16);
    int64_t pair_ids[] = {2, 4, 3, 5, 3};
    int64_t pair_types[] = {0, 0, 0, 1, 1};
    ASSERT(n == 5, "pair length");
    for (size_t i = 0; i < n; i++) {
        ASSERT(ids[i] == pair_ids[i], "pair ids");
        ASSERT(types[i] == pair_types[i], "pair token types");
    }

    n = onnx_wordpiece_encode_pair(wp, "hello world hello world", "world", ids, types, 6);
    int64_t trunc_ids[] = {2, 4, 5, 3, 5, 3};
    ASSERT(n == 6, "longest-first truncation length");
    for (size_t i = 0; i < n; i++) ASSERT(ids[i] == trunc_ids[i], "truncated pair ids");

    n = onnx_wordpiece_encode_pair(wp, "hello", NULL, ids, NULL, 16);
    ASSERT(n == 3 && ids[0] == 2 && ids[1] == 4 && ids[2] == 3, "single sequence");

    onnx_wordpiece_destroy(wp);
    return 0;
}

static int test_wordpiece_fallback_specials(void) {
    char path[512];
    ASSERT(write_vocab(path, sizeof(path), "a\r\n\nb\n") == 0, "write vocab");
    GV_ONNXWordPiece *wp = onnx_wordpiece_load(path);
    remove(path);
    ASSERT(wp != NULL, "vocab load");
    ASSERT(onnx_wordpiece_token_id(wp, "a") == 0, "CRLF stripped");
    ASSERT(onnx_wordpiece_token_id(wp, "b") == 2, "blank line keeps its id");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_PAD) == 0, "pad fallback");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_UNK) == 100, "unk fallback");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_CLS) == 101, "cls fallback");
    ASSERT(onnx_wordpiece_special_id(wp, GV_ONNX_TOKEN_SEP) == 102, "sep fallback");
    onnx_wordpiece_destroy(wp);
    ASSERT(onnx_wordpiece_load("/nonexistent/gv_vocab.txt") == NULL, "missing vocab");
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing onnx_available...",        test_onnx_available},
        {"Testing load_nonexistent...",      test_load_nonexistent},
        {"Testing load_null_path...",        test_load_null_path},
        {"Testing destroy_null...",          test_destroy_null},
        {"Testing tensor_create_1d...",      test_tensor_create_1d},
        {"Testing tensor_create_2d...",      test_tensor_create_2d},
        {"Testing tensor_create_3d...",      test_tensor_create_3d},
        {"Testing tensor_single_element...", test_tensor_create_single_element},
        {"Testing tensor_destroy_null...",   test_tensor_destroy_null_data},
        {"Testing tensor_write_read...",     test_tensor_write_read},
        {"Testing infer_null_model...",      test_infer_null_model},
        {"Testing rerank_null_model...",     test_rerank_null_model},
        {"Testing embed_null_model...",      test_embed_null_model},
        {"Testing get_input_info_null...",   test_get_input_info_null},
        {"Testing wordpiece_encode...",      test_wordpiece_encode},
        {"Testing wordpiece_fallbacks...",   test_wordpiece_fallback_specials},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
