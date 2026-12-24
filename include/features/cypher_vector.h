#ifndef GIGAVECTOR_GV_CYPHER_VECTOR_H
#define GIGAVECTOR_GV_CYPHER_VECTOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_VECDIST_L2,
    GV_VECDIST_COSINE,
    GV_VECDIST_DOT,
    GV_VECDIST_HAMMING
} GV_CypherVecDistType;

char *cypher_eval_vector_distance(const char *stored_str, const char *query_str,
                                  const char *metric);

int cypher_vector_distance(const float *stored, size_t stored_dim,
                           const float *query, size_t query_dim,
                           GV_CypherVecDistType type, float *out);

GV_CypherVecDistType cypher_parse_vecdist_type(const char *s);

size_t cypher_parse_vector(const char *s, float **out);

#ifdef __cplusplus
}
#endif
#endif
