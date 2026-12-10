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

    size_t distance = 0;
    size_t bytes = a->bytes_per_vector;
    size_t full_uint64s = bytes / 8;

    for (size_t i = 0; i < full_uint64s * 8; i += 8) {
        uint64_t av, bv;
        memcpy(&av, a->bits + i, sizeof(av));
        memcpy(&bv, b->bits + i, sizeof(bv));
        distance += gv_popcount64(av ^ bv);
    }

    for (size_t i = full_uint64s * 8; i < bytes; ++i) {
        uint8_t x = a->bits[i] ^ b->bits[i];
        distance += gv_popcount64((uint64_t)x);
    }

    size_t bits_used = a->dimension;
    size_t bits_in_last_byte = bits_used % 8;
    if (bits_in_last_byte > 0 && bytes > 0) {
        uint8_t mask = (uint8_t)(0xFF << (8 - bits_in_last_byte));
        uint8_t last_byte_a = a->bits[bytes - 1] & mask;
        uint8_t last_byte_b = b->bits[bytes - 1] & mask;
        uint8_t last_xor = last_byte_a ^ last_byte_b;
        
        size_t last_distance = gv_popcount64((uint64_t)last_xor);
        size_t full_last_distance = gv_popcount64((uint64_t)(a->bits[bytes - 1] ^ b->bits[bytes - 1]));
        distance = distance - full_last_distance + last_distance;
    }

    return distance;
}

