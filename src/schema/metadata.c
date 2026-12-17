#include <stdlib.h>
#include "core/memory.h"
#include <string.h>

#include "schema/metadata.h"
#include "core/utils.h"

int vector_set_metadata(GV_Vector *vector, const char *key, const char *value) {
    if (vector == NULL || key == NULL || value == NULL) {
        return -1;
    }

    GV_Metadata *current = vector->metadata;
    while (current != NULL) {
        if (strcmp(current->key, key) == 0) {
            char *new_value = gv_dup_cstr(value);
            if (new_value == NULL) {
                return -1;
            }
            gv_free(current->value);
            current->value = new_value;
            return 0;
        }
        current = current->next;
    }

    GV_Metadata *new_meta = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
    if (new_meta == NULL) {
        return -1;
    }

    new_meta->key = gv_dup_cstr(key);
    if (new_meta->key == NULL) {
        gv_free(new_meta);
        return -1;
    }

    new_meta->value = gv_dup_cstr(value);
    if (new_meta->value == NULL) {
        gv_free(new_meta->key);
        gv_free(new_meta);
        return -1;
    }

    new_meta->next = vector->metadata;
    vector->metadata = new_meta;
    return 0;
}

/** @brief Value for @p key in the metadata list @p meta, or NULL when absent. */
const char *metadata_find(const GV_Metadata *meta, const char *key) {
    if (key == NULL) {
        return NULL;
    }
    for (const GV_Metadata *m = meta; m != NULL; m = m->next) {
        if (m->key != NULL && m->key[0] == key[0] && strcmp(m->key, key) == 0) {
            return m->value;
        }
    }
    return NULL;
}

/** @brief Value for @p key on @p vector, or NULL when absent. */
const char *vector_get_metadata(const GV_Vector *vector, const char *key) {
    if (vector == NULL) {
        return NULL;
    }
    return metadata_find(vector->metadata, key);
}

int vector_remove_metadata(GV_Vector *vector, const char *key) {
    if (vector == NULL || key == NULL) {
        return -1;
    }

    GV_Metadata *current = vector->metadata;
    GV_Metadata *prev = NULL;

    while (current != NULL) {
        if (strcmp(current->key, key) == 0) {
            if (prev == NULL) {
                vector->metadata = current->next;
            } else {
                prev->next = current->next;
            }
            gv_free(current->key);
            gv_free(current->value);
            gv_free(current);
            return 0;
        }
        prev = current;
        current = current->next;
    }
    return 0;
}

void vector_clear_metadata(GV_Vector *vector) {
    if (vector == NULL) {
        return;
    }

    GV_Metadata *current = vector->metadata;
    while (current != NULL) {
        GV_Metadata *next = current->next;
        gv_free(current->key);
        gv_free(current->value);
        gv_free(current);
        current = next;
    }
    vector->metadata = NULL;
}

void metadata_free(GV_Metadata *meta) {
    GV_Metadata *current = meta;
    while (current != NULL) {
        GV_Metadata *next = current->next;
        gv_free(current->key);
        gv_free(current->value);
        gv_free(current);
        current = next;
    }
}

int read_metadata_into_vector(FILE *in, GV_Vector *vector) {
    uint32_t count = 0;
    if (read_u32(in, &count) != 0) return -1;
    for (uint32_t i = 0; i < count; i++) {
        char *key = read_string(in);
        char *value = key ? read_string(in) : NULL;
        if (!value) {
            gv_free(key);
            return -1;
        }
        GV_Metadata *m = vector->metadata;
        while (m && strcmp(m->key, key) != 0) m = m->next;
        if (m) {
            gv_free(key);
            gv_free(m->value);
            m->value = value;
            continue;
        }
        m = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
        if (!m) {
            gv_free(key);
            gv_free(value);
            return -1;
        }
        m->key = key;
        m->value = value;
        m->next = vector->metadata;
        vector->metadata = m;
    }
    return 0;
}

void vector_apply_metadata(GV_Vector *dst, const GV_Metadata *src) {
    if (!dst) return;
    for (const GV_Metadata *m = src; m; m = m->next) {
        if (m->key && m->value) vector_set_metadata(dst, m->key, m->value);
    }
}

void vector_copy_metadata(GV_Vector *dst, const GV_Vector *src) {
    if (src) vector_apply_metadata(dst, src->metadata);
}
