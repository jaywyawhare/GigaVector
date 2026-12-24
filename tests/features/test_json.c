/**
 * @file test_json.c
 * @brief Tests for the JSON parser/serializer module.
 */

#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <locale.h>
#include "features/json.h"

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name) do { \
    tests_run++; \
} while(0)

#define PASS() do { \
    tests_passed++; \
} while(0)

#define FAIL(msg) do { \
    (void)(msg); \
} while(0)

void test_parse_null(void) {
    TEST("parse null");

    GV_JsonError err;
    GV_JsonValue *val = gv_json_parse("null", &err);
    if (val == NULL || err != GV_JSON_OK || !gv_json_is_null(val)) {
        FAIL("Failed to parse null");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);
    PASS();
}

void test_parse_bool(void) {
    TEST("parse booleans");

    GV_JsonError err;
    GV_JsonValue *val_true = gv_json_parse("true", &err);
    if (val_true == NULL || !gv_json_is_bool(val_true)) {
        FAIL("Failed to parse true");
        gv_json_free(val_true);
        return;
    }
    bool b;
    if (gv_json_get_bool(val_true, &b) != GV_JSON_OK || b != true) {
        FAIL("Wrong bool value for true");
        gv_json_free(val_true);
        return;
    }
    gv_json_free(val_true);

    GV_JsonValue *val_false = gv_json_parse("false", &err);
    if (val_false == NULL || !gv_json_is_bool(val_false)) {
        FAIL("Failed to parse false");
        gv_json_free(val_false);
        return;
    }
    if (gv_json_get_bool(val_false, &b) != GV_JSON_OK || b != false) {
        FAIL("Wrong bool value for false");
        gv_json_free(val_false);
        return;
    }
    gv_json_free(val_false);
    PASS();
}

void test_parse_numbers(void) {
    TEST("parse numbers");

    GV_JsonError err;
    double d;

    GV_JsonValue *val = gv_json_parse("42", &err);
    if (val == NULL || !gv_json_is_number(val)) {
        FAIL("Failed to parse 42");
        gv_json_free(val);
        return;
    }
    gv_json_get_number(val, &d);
    if (d != 42.0) {
        FAIL("Wrong value for 42");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("-123", &err);
    gv_json_get_number(val, &d);
    if (d != -123.0) {
        FAIL("Wrong value for -123");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("3.14159", &err);
    gv_json_get_number(val, &d);
    if (fabs(d - 3.14159) > 0.00001) {
        FAIL("Wrong value for 3.14159");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("1.5e10", &err);
    gv_json_get_number(val, &d);
    if (fabs(d - 1.5e10) > 1.0) {
        FAIL("Wrong value for 1.5e10");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    PASS();
}

void test_parse_strings(void) {
    TEST("parse strings");

    GV_JsonError err;

    GV_JsonValue *val = gv_json_parse("\"hello\"", &err);
    if (val == NULL || !gv_json_is_string(val)) {
        FAIL("Failed to parse simple string");
        gv_json_free(val);
        return;
    }
    const char *s = gv_json_get_string(val);
    if (strcmp(s, "hello") != 0) {
        FAIL("Wrong value for simple string");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("\"hello\\nworld\\t\\\"quoted\\\"\"", &err);
    if (val == NULL) {
        FAIL("Failed to parse escaped string");
        return;
    }
    s = gv_json_get_string(val);
    if (strcmp(s, "hello\nworld\t\"quoted\"") != 0) {
        FAIL("Wrong value for escaped string");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("\"hello\\u0041\"", &err);
    if (val == NULL) {
        FAIL("Failed to parse unicode escape");
        return;
    }
    s = gv_json_get_string(val);
    if (strcmp(s, "helloA") != 0) {
        FAIL("Wrong value for unicode escape");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    PASS();
}

void test_parse_arrays(void) {
    TEST("parse arrays");

    GV_JsonError err;

    GV_JsonValue *val = gv_json_parse("[]", &err);
    if (val == NULL || !gv_json_is_array(val) || gv_json_array_length(val) != 0) {
        FAIL("Failed to parse empty array");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("[1, 2, 3]", &err);
    if (val == NULL || !gv_json_is_array(val) || gv_json_array_length(val) != 3) {
        FAIL("Failed to parse [1,2,3]");
        gv_json_free(val);
        return;
    }

    double d;
    gv_json_get_number(gv_json_array_get(val, 0), &d);
    if (d != 1.0) {
        FAIL("Wrong first element");
        gv_json_free(val);
        return;
    }
    gv_json_get_number(gv_json_array_get(val, 2), &d);
    if (d != 3.0) {
        FAIL("Wrong third element");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("[1, \"hello\", true, null]", &err);
    if (val == NULL || gv_json_array_length(val) != 4) {
        FAIL("Failed to parse mixed array");
        gv_json_free(val);
        return;
    }
    if (!gv_json_is_number(gv_json_array_get(val, 0)) ||
        !gv_json_is_string(gv_json_array_get(val, 1)) ||
        !gv_json_is_bool(gv_json_array_get(val, 2)) ||
        !gv_json_is_null(gv_json_array_get(val, 3))) {
        FAIL("Wrong types in mixed array");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    PASS();
}

void test_parse_objects(void) {
    TEST("parse objects");

    GV_JsonError err;

    GV_JsonValue *val = gv_json_parse("{}", &err);
    if (val == NULL || !gv_json_is_object(val) || gv_json_object_length(val) != 0) {
        FAIL("Failed to parse empty object");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    val = gv_json_parse("{\"name\": \"John\", \"age\": 30}", &err);
    if (val == NULL || !gv_json_is_object(val) || gv_json_object_length(val) != 2) {
        FAIL("Failed to parse simple object");
        gv_json_free(val);
        return;
    }

    const char *name = gv_json_get_string(gv_json_object_get(val, "name"));
    if (name == NULL || strcmp(name, "John") != 0) {
        FAIL("Wrong name value");
        gv_json_free(val);
        return;
    }

    double age;
    gv_json_get_number(gv_json_object_get(val, "age"), &age);
    if (age != 30.0) {
        FAIL("Wrong age value");
        gv_json_free(val);
        return;
    }
    gv_json_free(val);

    PASS();
}

void test_parse_nested(void) {
    TEST("parse nested structures");

    GV_JsonError err;
    const char *json = "{"
        "\"choices\": ["
            "{"
                "\"message\": {"
                    "\"content\": \"Hello, world!\""
                "}"
            "}"
        "]"
    "}";

    GV_JsonValue *val = gv_json_parse(json, &err);
    if (val == NULL) {
        FAIL("Failed to parse nested JSON");
        return;
    }

    const char *content = gv_json_get_string_path(val, "choices.0.message.content");
    if (content == NULL || strcmp(content, "Hello, world!") != 0) {
        FAIL("Wrong path access result");
        gv_json_free(val);
        return;
    }

    gv_json_free(val);
    PASS();
}

void test_parse_openai_response(void) {
    TEST("parse OpenAI-style response");

    GV_JsonError err;
    const char *json = "{"
        "\"id\": \"chatcmpl-123\","
        "\"choices\": ["
            "{"
                "\"index\": 0,"
                "\"message\": {"
                    "\"role\": \"assistant\","
                    "\"content\": \"This is a test response with \\\"quotes\\\" and\\nnewlines.\""
                "},"
                "\"finish_reason\": \"stop\""
            "}"
        "],"
        "\"usage\": {"
            "\"prompt_tokens\": 10,"
            "\"completion_tokens\": 20,"
            "\"total_tokens\": 30"
        "}"
    "}";

    GV_JsonValue *val = gv_json_parse(json, &err);
    if (val == NULL) {
        FAIL("Failed to parse OpenAI response");
        return;
    }

    const char *content = gv_json_get_string_path(val, "choices.0.message.content");
    if (content == NULL) {
        FAIL("Failed to get content");
        gv_json_free(val);
        return;
    }

    if (strstr(content, "\"quotes\"") == NULL || strstr(content, "\n") == NULL) {
        FAIL("Escaped characters not properly unescaped");
        gv_json_free(val);
        return;
    }

    GV_JsonValue *usage = gv_json_object_get(val, "usage");
    if (usage == NULL || !gv_json_is_object(usage)) {
        FAIL("Failed to get usage object");
        gv_json_free(val);
        return;
    }

    double total;
    GV_JsonValue *total_tokens = gv_json_object_get(usage, "total_tokens");
    gv_json_get_number(total_tokens, &total);
    if (total != 30.0) {
        FAIL("Wrong total_tokens value");
        gv_json_free(val);
        return;
    }

    gv_json_free(val);
    PASS();
}

void test_parse_facts_response(void) {
    TEST("parse facts JSON response");

    GV_JsonError err;
    const char *json = "{\"facts\": [\"Name is John\", \"Is a Software engineer\", \"Lives in San Francisco\"]}";

    GV_JsonValue *val = gv_json_parse(json, &err);
    if (val == NULL) {
        FAIL("Failed to parse facts JSON");
        return;
    }

    GV_JsonValue *facts = gv_json_object_get(val, "facts");
    if (facts == NULL || !gv_json_is_array(facts)) {
        FAIL("Failed to get facts array");
        gv_json_free(val);
        return;
    }

    size_t len = gv_json_array_length(facts);
    if (len != 3) {
        FAIL("Wrong number of facts");
        gv_json_free(val);
        return;
    }

    const char *fact1 = gv_json_get_string(gv_json_array_get(facts, 0));
    if (fact1 == NULL || strcmp(fact1, "Name is John") != 0) {
        FAIL("Wrong first fact");
        gv_json_free(val);
        return;
    }

    gv_json_free(val);
    PASS();
}

void test_stringify(void) {
    TEST("stringify JSON");

    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "name", gv_json_string("John"));
    gv_json_object_set(obj, "age", gv_json_number(30));
    gv_json_object_set(obj, "active", gv_json_bool(true));

    GV_JsonValue *arr = gv_json_array();
    gv_json_array_push(arr, gv_json_number(1));
    gv_json_array_push(arr, gv_json_number(2));
    gv_json_array_push(arr, gv_json_number(3));
    gv_json_object_set(obj, "numbers", arr);

    char *str = gv_json_stringify(obj, false);
    if (str == NULL) {
        FAIL("Failed to stringify");
        gv_json_free(obj);
        return;
    }

    GV_JsonError err;
    GV_JsonValue *parsed = gv_json_parse(str, &err);
    if (parsed == NULL) {
        FAIL("Failed to parse stringified JSON");
        gv_free(str);
        gv_json_free(obj);
        return;
    }

    const char *name = gv_json_get_string(gv_json_object_get(parsed, "name"));
    if (name == NULL || strcmp(name, "John") != 0) {
        FAIL("Name not preserved");
        gv_free(str);
        gv_json_free(obj);
        gv_json_free(parsed);
        return;
    }

    gv_free(str);
    gv_json_free(obj);
    gv_json_free(parsed);
    PASS();
}

void test_copy(void) {
    TEST("deep copy JSON");

    GV_JsonError err;
    const char *json = "{\"nested\": {\"array\": [1, 2, 3]}}";
    GV_JsonValue *original = gv_json_parse(json, &err);
    if (original == NULL) {
        FAIL("Failed to parse");
        return;
    }

    GV_JsonValue *copy = gv_json_copy(original);
    if (copy == NULL) {
        FAIL("Failed to copy");
        gv_json_free(original);
        return;
    }

    gv_json_free(original);

    GV_JsonValue *arr = gv_json_get_path(copy, "nested.array");
    if (arr == NULL || gv_json_array_length(arr) != 3) {
        FAIL("Copy not independent");
        gv_json_free(copy);
        return;
    }

    gv_json_free(copy);
    PASS();
}

void test_error_handling(void) {
    TEST("error handling");

    GV_JsonError err;

    GV_JsonValue *val = gv_json_parse("{invalid}", &err);
    if (val != NULL || err == GV_JSON_OK) {
        FAIL("Should fail on invalid JSON");
        gv_json_free(val);
        return;
    }

    val = gv_json_parse("\"unclosed", &err);
    if (val != NULL || err == GV_JSON_OK) {
        FAIL("Should fail on unclosed string");
        gv_json_free(val);
        return;
    }

    val = gv_json_parse("123 extra", &err);
    if (val != NULL || err == GV_JSON_OK) {
        FAIL("Should fail on trailing content");
        gv_json_free(val);
        return;
    }

    PASS();
}

/** Numbers must parse and print with '.' even under a comma-decimal LC_NUMERIC. */
void test_locale_independent_numbers(void) {
    TEST("locale independent numbers");

    static const char *locales[] = {"de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "fr_FR.utf8", "de_DE", NULL};
    const char *prev = setlocale(LC_NUMERIC, NULL);
    char saved[64];
    snprintf(saved, sizeof(saved), "%s", prev ? prev : "C");
    int switched = 0;
    for (size_t i = 0; locales[i] && !switched; i++)
        switched = setlocale(LC_NUMERIC, locales[i]) != NULL;
    if (!switched) { PASS(); return; }

    int ok = 1;
    GV_JsonError err;
    GV_JsonValue *val = gv_json_parse("{\"x\":1.5}", &err);
    double d = 0;
    if (!val || gv_json_get_number(gv_json_object_get(val, "x"), &d) != GV_JSON_OK || d != 1.5) ok = 0;
    char *out = val ? gv_json_stringify(val, false) : NULL;
    if (!out || !strstr(out, "1.5") || strchr(out, ',')) ok = 0;
    gv_free(out);
    gv_json_free(val);
    setlocale(LC_NUMERIC, saved);
    if (!ok) { FAIL("number parse/print depends on LC_NUMERIC"); return; }
    PASS();
}

/** Every number must parse to the double strtod() gives, bit for bit. */
void test_number_values(void) {
    TEST("number values match strtod");
    static const char *formats[] = {"%.0f", "%.1f", "%.5f", "%.14f", "%.15f", "%.6g", "%.15g", "%.16g", "%.17g",
                                    "%.19g", "%.20f", "%.17e"};
    static const char *fixed[] = {"-0", "0.0", "-0.0", "0.000000000000001", "999999999999999", "9999999999999999",
                                  "99999999999999.9", "9007199254740993", "0.1", "1e-7", "1e18446744073709551616", "1e-18446744073709551616", "1e0000000000000000000000002", "-1.5E+3", "123456789012345.5"};
    int bad = 0, n = (int)(sizeof(fixed) / sizeof(fixed[0]));
    srand(7);
    for (int i = 0; i < 200000 + n; i++) {
        char text[400];
        double v = ((double)rand() / RAND_MAX - 0.5) * pow(10, rand() % 16);
        if (i < n) snprintf(text, sizeof(text), "%s", fixed[i]);
        else snprintf(text, sizeof(text), formats[i % 12], v);
        double want = strtod(text, NULL), got = 0;
        GV_JsonValue *val = gv_json_parse(text, NULL);
        gv_json_get_number(val, &got);
        bad += !val || memcmp(&want, &got, sizeof(want)) != 0;
        gv_json_free(val);
    }
    if (bad) { FAIL("a number parsed to another double"); return; }
    PASS();
}

/** Arrays of numbers answer, copy, grow and fail like any other array. */
void test_number_arrays(void) {
    TEST("number arrays");
    static const struct { const char *text; const char *want; GV_JsonError err; } cases[] = {
        {"[1, -2.5 ,3e2\t,\n0]", "[1,-2.5,300,0]", GV_JSON_OK}, {"[7]", "[7]", GV_JSON_OK},
        {"[1,[2,3],4]", "[1,[2,3],4]", GV_JSON_OK}, {"[1,\"a,b]\",2]", "[1,\"a,b]\",2]", GV_JSON_OK},
        {"[1,null,true,false]", "[1,null,true,false]", GV_JSON_OK}, {"{\"a\":[1,2],\"b\":[3]}", "{\"a\":[1,2],\"b\":[3]}", GV_JSON_OK},
        {"[1,]", NULL, GV_JSON_ERROR_UNEXPECTED_TOKEN}, {"[1 2]", NULL, GV_JSON_ERROR_UNEXPECTED_TOKEN},
        {"[1,2", NULL, GV_JSON_ERROR_UNEXPECTED_TOKEN}, {"[1,-]", NULL, GV_JSON_ERROR_INVALID_NUMBER},
        {"[1,2.]", NULL, GV_JSON_ERROR_INVALID_NUMBER}, {"[1,01]", NULL, GV_JSON_ERROR_UNEXPECTED_TOKEN},
        {"[1,2e]", NULL, GV_JSON_ERROR_INVALID_NUMBER}, {"[1,2}]", NULL, GV_JSON_ERROR_UNEXPECTED_TOKEN},
        {"[1,x]", NULL, GV_JSON_ERROR_UNEXPECTED_TOKEN},
        {"[-0,0,-7,999999999999999999,-1000000000000000000]",
         "[-0,0,-7,999999999999999999,-1000000000000000000]", GV_JSON_OK},
        {"[9223372036854775807,-9223372036854775808]", "[9223372036854775807,-9223372036854775808]", GV_JSON_OK}};
    int bad = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        GV_JsonError err = GV_JSON_OK;
        GV_JsonValue *val = gv_json_parse(cases[i].text, &err), *copy = gv_json_copy(val);
        char *text = val ? gv_json_stringify(copy, false) : NULL;
        bad += err != cases[i].err || !val != !cases[i].want || (val && (!text || strcmp(text, cases[i].want) != 0));
        gv_free(text);
        gv_json_free(copy);
        gv_json_free(val);
    }
    GV_JsonValue *arr = gv_json_parse("[1,2.5]", NULL);
    for (int i = 0; i < 20; i++) bad += gv_json_array_push(arr, gv_json_number(i)) != GV_JSON_OK;
    double v = 0;
    bad += gv_json_array_length(arr) != 22 || gv_json_get_number(gv_json_array_get(arr, 1), &v) != GV_JSON_OK || v != 2.5;
    bad += gv_json_get_number(gv_json_array_get(arr, 21), &v) != GV_JSON_OK || v != 19;
    gv_json_free(arr);
    if (bad) { FAIL("an array of numbers differs"); return; }
    PASS();
}

/** Text of every length with a special character at every place survives a round trip, in the expected spelling. */
void test_string_runs(void) {
    TEST("string runs");
    static const struct { char raw; const char *json; } special[] = {
        {'"', "\\\""}, {'\\', "\\\\"}, {'\n', "\\n"}, {'\x01', "\\u0001"}, {'\x1f', "\\u001f"}, {' ', " "},
        {'\x7f', "\x7f"}, {'\xc3', "\xc3"}, {'!', "!"}, {'#', "#"}, {'[', "["}, {']', "]"}};
    int bad = 0;
    for (size_t n = 1; n <= 700; n += n < 40 ? 1 : 97) {
        for (size_t at = 0; at < n; at += n < 40 ? 1 : 13) {
            for (size_t s = 0; s < sizeof(special) / sizeof(special[0]); s++) {
                char raw[701], want[720];
                memset(raw, 'a' + (int)(n % 26), n);
                raw[at] = special[s].raw;
                raw[n] = '\0';
                snprintf(want, sizeof(want), "\"%.*s%s%s\"", (int)at, raw, special[s].json, raw + at + 1);
                GV_JsonValue *val = gv_json_string(raw);
                char *text = gv_json_stringify(val, false);
                GV_JsonValue *back = gv_json_parse(want, NULL);
                bad += !text || strcmp(text, want) != 0 || !back || strcmp(gv_json_get_string(back), raw) != 0;
                gv_json_free(back);
                gv_free(text);
                gv_json_free(val);
            }
        }
    }
    GV_JsonError err = GV_JSON_OK;
    bad += gv_json_parse("\"abcdefgh\tijk\"", &err) != NULL || err != GV_JSON_ERROR_INVALID_STRING;
    bad += gv_json_parse("\"abcdefghijk", &err) != NULL || err != GV_JSON_ERROR_UNEXPECTED_END;
    if (bad) { FAIL("a string changed"); return; }
    PASS();
}

/** Client text must be UTF-8; stored text and provider replies are taken as they are. */
void test_strict_strings(void) {
    TEST("strict strings");
    static const struct { const char *text; int valid; } cases[] = {
        {"\"\\ud83d\\ude00 \xc3\xa9\"", 1}, {"{\"\xe2\x82\xac\":1}", 1}, {"\"\"", 1},
        {"\"\\ud800\"", 0}, {"[\"\\udfff\"]", 0}, {"\"\xff\"", 0}, {"{\"\xc0\xaf\":1}", 0}, {"\"\xe2\x82\"", 0}};
    int bad = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        GV_JsonError err = GV_JSON_OK;
        GV_JsonValue *strict = gv_json_parse_strict(cases[i].text, &err), *lax = gv_json_parse(cases[i].text, NULL);
        bad += !lax || (strict != NULL) != cases[i].valid || err != (cases[i].valid ? GV_JSON_OK : GV_JSON_ERROR_INVALID_STRING);
        gv_json_free(strict);
        gv_json_free(lax);
    }
    if (bad) { FAIL("strict strings"); return; }
    PASS();
}

int main(void) {
    test_strict_strings();
    test_number_values();
    test_number_arrays();
    test_string_runs();
    test_parse_null();
    test_parse_bool();
    test_parse_numbers();
    test_parse_strings();
    test_parse_arrays();
    test_parse_objects();
    test_parse_nested();
    test_parse_openai_response();
    test_parse_facts_response();
    test_stringify();
    test_copy();
    test_error_handling();
    test_locale_independent_numbers();

    return tests_passed == tests_run ? 0 : 1;
}
