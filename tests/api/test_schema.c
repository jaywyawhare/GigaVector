#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include "api/schema.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_schema_create_destroy(void) {
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation with version=1");
    ASSERT(schema->version == 1, "version is 1");
    ASSERT(schema->field_count == 0, "initial field_count is 0");

    schema_destroy(schema);

    schema_destroy(NULL);
    return 0;
}

static int test_schema_add_field(void) {
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation");

    ASSERT(schema_add_field(schema, "name", GV_SCHEMA_STRING, 1, "") == 0,
           "add required string field 'name'");
    ASSERT(schema_add_field(schema, "age", GV_SCHEMA_INT, 0, "0") == 0,
           "add optional int field 'age' with default '0'");
    ASSERT(schema_add_field(schema, "score", GV_SCHEMA_FLOAT, 0, "0.0") == 0,
           "add optional float field 'score'");
    ASSERT(schema_add_field(schema, "active", GV_SCHEMA_BOOL, 0, "true") == 0,
           "add optional bool field 'active'");

    ASSERT(schema_field_count(schema) == 4, "field count is 4");

    schema_destroy(schema);
    return 0;
}

static int test_schema_get_and_has_field(void) {
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation");

    schema_add_field(schema, "title", GV_SCHEMA_STRING, 1, "");
    schema_add_field(schema, "count", GV_SCHEMA_INT, 0, "10");

    ASSERT(schema_has_field(schema, "title") == 1, "has 'title'");
    ASSERT(schema_has_field(schema, "count") == 1, "has 'count'");
    ASSERT(schema_has_field(schema, "nonexistent") == 0, "does not have 'nonexistent'");

    const GV_SchemaField *field = schema_get_field(schema, "title");
    ASSERT(field != NULL, "get field 'title'");
    ASSERT(strcmp(field->name, "title") == 0, "field name is 'title'");
    ASSERT(field->type == GV_SCHEMA_STRING, "field type is STRING");
    ASSERT(field->required == 1, "field is required");

    field = schema_get_field(schema, "count");
    ASSERT(field != NULL, "get field 'count'");
    ASSERT(field->type == GV_SCHEMA_INT, "count field type is INT");
    ASSERT(strcmp(field->default_value, "10") == 0, "count default is '10'");

    schema_destroy(schema);
    return 0;
}

static int test_schema_remove_field(void) {
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation");

    schema_add_field(schema, "a", GV_SCHEMA_STRING, 0, "");
    schema_add_field(schema, "b", GV_SCHEMA_INT, 0, "0");
    schema_add_field(schema, "c", GV_SCHEMA_FLOAT, 0, "0.0");
    ASSERT(schema_field_count(schema) == 3, "field count is 3");

    ASSERT(schema_remove_field(schema, "b") == 0, "remove field 'b'");
    ASSERT(schema_field_count(schema) == 2, "field count is 2 after removal");
    ASSERT(schema_has_field(schema, "b") == 0, "'b' is absent after removal");
    ASSERT(schema_has_field(schema, "a") == 1, "'a' still present");
    ASSERT(schema_has_field(schema, "c") == 1, "'c' still present");

    ASSERT(schema_remove_field(schema, "nonexistent") == -1,
           "removing nonexistent returns -1");

    schema_destroy(schema);
    return 0;
}

static int test_schema_many_fields(void) {
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation");
    char name[16];
    for (int i = 0; i < 100; i++) {
        snprintf(name, sizeof(name), "f%d", i);
        ASSERT(schema_add_field(schema, name, GV_SCHEMA_INT, 0, "") == 0, "add field");
        ASSERT(schema_add_field(schema, name, GV_SCHEMA_INT, 0, "") == -1, "a name is taken once");
    }
    for (int i = 0; i < 100; i += 3) {
        snprintf(name, sizeof(name), "f%d", i);
        ASSERT(schema_remove_field(schema, name) == 0, "remove field");
    }
    GV_Schema *copy = schema_copy(schema);
    ASSERT(copy != NULL, "copy");
    schema_destroy(schema);
    for (int i = 0; i < 100; i++) {
        snprintf(name, sizeof(name), "f%d", i);
        const GV_SchemaField *f = schema_get_field(copy, name);
        ASSERT(i % 3 == 0 ? f == NULL : f != NULL && strcmp(f->name, name) == 0, "lookup finds the field of that name");
    }
    schema_destroy(copy);
    return 0;
}

static int test_schema_validate(void) {
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation");

    schema_add_field(schema, "name", GV_SCHEMA_STRING, 1, "");
    schema_add_field(schema, "age", GV_SCHEMA_INT, 0, "25");

    const char *keys1[] = {"name", "age"};
    const char *vals1[] = {"Alice", "30"};
    ASSERT(schema_validate(schema, keys1, vals1, 2) == 0,
           "validation passes with all fields");

    const char *keys2[] = {"name"};
    const char *vals2[] = {"Bob"};
    ASSERT(schema_validate(schema, keys2, vals2, 1) == 0,
           "validation passes with only required fields");

    const char *keys3[] = {"age"};
    const char *vals3[] = {"42"};
    int result = schema_validate(schema, keys3, vals3, 1);
    ASSERT(result != 0, "validation fails when required field missing");

    schema_destroy(schema);
    return 0;
}

static int test_schema_copy(void) {
    GV_Schema *schema = schema_create(2);
    ASSERT(schema != NULL, "schema creation");

    schema_add_field(schema, "x", GV_SCHEMA_FLOAT, 1, "");
    schema_add_field(schema, "y", GV_SCHEMA_FLOAT, 1, "");

    GV_Schema *copy = schema_copy(schema);
    ASSERT(copy != NULL, "schema copy");
    ASSERT(copy->version == 2, "copy version matches");
    ASSERT(schema_field_count(copy) == 2, "copy field count matches");
    ASSERT(schema_has_field(copy, "x") == 1, "copy has field 'x'");
    ASSERT(schema_has_field(copy, "y") == 1, "copy has field 'y'");

    schema_add_field(schema, "z", GV_SCHEMA_FLOAT, 0, "0");
    ASSERT(schema_field_count(schema) == 3, "original now has 3 fields");
    ASSERT(schema_field_count(copy) == 2, "copy still has 2 fields");

    schema_destroy(schema);
    schema_destroy(copy);
    return 0;
}

static int test_schema_diff(void) {
    GV_Schema *old_s = schema_create(1);
    GV_Schema *new_s = schema_create(2);
    ASSERT(old_s != NULL && new_s != NULL, "schema creation");

    schema_add_field(old_s, "a", GV_SCHEMA_STRING, 1, "");
    schema_add_field(old_s, "b", GV_SCHEMA_INT, 0, "0");

    schema_add_field(new_s, "a", GV_SCHEMA_STRING, 1, "");
    schema_add_field(new_s, "c", GV_SCHEMA_FLOAT, 0, "0.0");

    GV_SchemaDiff diffs[10];
    int ndiff = schema_diff(old_s, new_s, diffs, 10);
    ASSERT(ndiff >= 0, "schema diff did not fail");

    int found_b_removed = 0, found_c_added = 0;
    for (int i = 0; i < ndiff; i++) {
        if (strcmp(diffs[i].name, "b") == 0 && diffs[i].removed) found_b_removed = 1;
        if (strcmp(diffs[i].name, "c") == 0 && diffs[i].added) found_c_added = 1;
    }
    ASSERT(found_b_removed, "diff detected 'b' was removed");
    ASSERT(found_c_added, "diff detected 'c' was added");

    schema_destroy(old_s);
    schema_destroy(new_s);
    return 0;
}

static int test_schema_save_load_and_json(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_schema_save_load", ".bin") == 0,
           "make temp path");
    GV_Schema *schema = schema_create(1);
    ASSERT(schema != NULL, "schema creation");

    schema_add_field(schema, "name", GV_SCHEMA_STRING, 1, "");
    schema_add_field(schema, "rating", GV_SCHEMA_FLOAT, 0, "0.0");

    FILE *fout = fopen(path, "wb");
    ASSERT(fout != NULL, "open file for writing");
    ASSERT(schema_save(schema, fout) == 0, "save schema");
    fclose(fout);

    FILE *fin = fopen(path, "rb");
    ASSERT(fin != NULL, "open file for reading");
    GV_Schema *loaded = schema_load(fin);
    fclose(fin);
    ASSERT(loaded != NULL, "load schema");
    ASSERT(loaded->version == 1, "loaded version is 1");
    ASSERT(schema_field_count(loaded) == 2, "loaded field count is 2");
    ASSERT(schema_has_field(loaded, "name") == 1, "loaded has 'name'");
    ASSERT(schema_has_field(loaded, "rating") == 1, "loaded has 'rating'");

    char *json = schema_to_json(schema);
    ASSERT(json != NULL, "schema to JSON not NULL");
    ASSERT(strlen(json) > 0, "JSON string is non-empty");
    ASSERT(strstr(json, "name") != NULL, "JSON contains 'name'");
    ASSERT(strstr(json, "rating") != NULL, "JSON contains 'rating'");
    gv_free(json);

    schema_destroy(schema);
    schema_destroy(loaded);
    remove(path);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing schema create/destroy...", test_schema_create_destroy},
        {"Testing schema add field...", test_schema_add_field},
        {"Testing schema get and has field...", test_schema_get_and_has_field},
        {"Testing schema remove field...", test_schema_remove_field},
        {"Testing schema many fields...", test_schema_many_fields},
        {"Testing schema validate...", test_schema_validate},
        {"Testing schema copy...", test_schema_copy},
        {"Testing schema diff...", test_schema_diff},
        {"Testing schema save/load and JSON...", test_schema_save_load_and_json},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
