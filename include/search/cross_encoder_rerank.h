#ifndef GIGAVECTOR_GV_CROSS_ENCODER_RERANK_H
#define GIGAVECTOR_GV_CROSS_ENCODER_RERANK_H

#include <stddef.h>
#include <stdint.h>
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_CrossEncoder GV_CrossEncoder;

GV_CrossEncoder *cross_encoder_create(const char *model_path, size_t max_seq_len);

void cross_encoder_destroy(GV_CrossEncoder *ce);

typedef const char *(*GV_CrossEncoderTextGetter)(size_t result_index, void *user_data);

int cross_encoder_rerank(GV_CrossEncoder *ce, const char *query,
                         GV_SearchResult *results, size_t count,
                         GV_CrossEncoderTextGetter text_getter, void *user_data);

int cross_encoder_rerank_batch(GV_CrossEncoder *ce, const char *query,
                               const char **document_texts, size_t doc_count,
                               float *out_scores);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_CROSS_ENCODER_RERANK_H */
