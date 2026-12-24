#ifndef GIGAVECTOR_GV_COMPRESSION_H
#define GIGAVECTOR_GV_COMPRESSION_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_COMPRESS_NONE = 0,
    GV_COMPRESS_LZ4 = 1,
    GV_COMPRESS_ZSTD = 2,
    GV_COMPRESS_SNAPPY = 3
} GV_CompressionType;

typedef struct {
    GV_CompressionType type;
    int level;
    size_t min_size;
} GV_CompressionConfig;

typedef struct {
    uint64_t total_compressed;
    uint64_t total_decompressed;
    uint64_t bytes_in;
    uint64_t bytes_out;
    double avg_ratio;
} GV_CompressionStats;

typedef struct GV_Compressor GV_Compressor;

/**
 * @brief Initialize a configuration structure with default values.
 *
 * @param config Configuration to apply/output.
 */
void compression_config_init(GV_CompressionConfig *config);
GV_Compressor *compression_create(const GV_CompressionConfig *config);
/**
 * @brief Destroy an instance and free associated resources.
 *
 */
void compression_destroy(GV_Compressor *comp);

size_t gv_compress(GV_Compressor *comp, const void *input, size_t input_len,
                    void *output, size_t output_capacity);

size_t gv_decompress(GV_Compressor *comp, const void *input, size_t input_len,
                      void *output, size_t output_capacity);

/**
 * @brief Perform the operation.
 *

 * @return Count value.
 */
size_t gv_compress_bound(const GV_Compressor *comp, size_t input_len);

/**
 * @brief Retrieve statistics.
 *
 * @param stats Output statistics structure.
 * @return 0 on success, -1 on error.
 */
int compression_get_stats(const GV_Compressor *comp, GV_CompressionStats *stats);

#ifdef __cplusplus
}
#endif
#endif
