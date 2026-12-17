#include <stdlib.h>
#include "core/memory.h"
#include "core/utils.h"
#include <string.h>
#include <stdint.h>

#include "specialized/binary_quant.h"

size_t binary_bytes_needed(size_t dimension) {
    return (dimension + 7) / 8;
}

GV_BinaryVector *binary_quantize(const float *data, size_t dimension) {
    if (data == NULL || dimension == 0) {
        return NULL;
    }

    GV_BinaryVector *bv = (GV_BinaryVector *)gv_alloc(sizeof(GV_BinaryVector));
    if (bv == NULL) {
        return NULL;
    }

    bv->dimension = dimension;
    bv->bytes_per_vector = binary_bytes_needed(dimension);
    bv->bits = (uint8_t *)gv_calloc(bv->bytes_per_vector, sizeof(uint8_t));
    if (bv->bits == NULL) {
        gv_free(bv);
        return NULL;
    }

    for (size_t i = 0; i < dimension; ++i) {
        if (data[i] >= 0.0f) {
            size_t byte_idx = i / 8;
            size_t bit_idx = i % 8;
            bv->bits[byte_idx] |= (1U << (7 - bit_idx));
        }
    }

    return bv;
}

GV_BinaryVector *binary_vector_wrap(uint8_t *bits, size_t dimension) {
    if (bits == NULL || dimension == 0) {
        return NULL;
    }

    GV_BinaryVector *bv = (GV_BinaryVector *)gv_alloc(sizeof(GV_BinaryVector));
    if (bv == NULL) {
        return NULL;
    }

    bv->dimension = dimension;
    bv->bytes_per_vector = binary_bytes_needed(dimension);
    bv->bits = bits;
    return bv;
}

void binary_vector_destroy(GV_BinaryVector *bv) {
    if (bv == NULL) {
        return;
    }
    if (bv->bits != NULL) {
        gv_free(bv->bits);
    }
    gv_free(bv);
}

size_t binary_hamming_distance(const GV_BinaryVector *a, const GV_BinaryVector *b) {
    if (a == NULL || b == NULL || a->bits == NULL || b->bits == NULL) {
        return SIZE_MAX;
    }
    if (a->dimension != b->dimension) {
        return SIZE_MAX;
    }

    return binary_hamming_distance_fast(a, b);
}

size_t binary_hamming_distance_fast(const GV_BinaryVector *a, const GV_BinaryVector *b) {
    if (a == NULL || b == NULL || a->bits == NULL || b->bits == NULL) {
        return SIZE_MAX;
    }
    if (a->dimension != b->dimension) {
        return SIZE_MAX;
    }

    return binary_hamming_bytes(a->bits, b->bits, a->bytes_per_vector, a->dimension);
}


size_t binary_hamming_bytes(const uint8_t *a, const uint8_t *b, size_t bytes, size_t dimension) {
    size_t distance = 0;
    size_t full = bytes / 8;
    for (size_t i = 0; i < full * 8; i += 8) {
        uint64_t av, bv;
        memcpy(&av, a + i, sizeof(av));
        memcpy(&bv, b + i, sizeof(bv));
        distance += gv_popcount64(av ^ bv);
    }
    for (size_t i = full * 8; i < bytes; ++i) {
        distance += gv_popcount64((uint64_t)(uint8_t)(a[i] ^ b[i]));
    }
    size_t tail = dimension % 8;
    if (tail > 0 && bytes > 0) {
        uint8_t x = (uint8_t)(a[bytes - 1] ^ b[bytes - 1]);
        uint8_t mask = (uint8_t)(0xFF << (8 - tail));
        distance = distance - gv_popcount64((uint64_t)x) + gv_popcount64((uint64_t)(uint8_t)(x & mask));
    }
    return distance;
}
