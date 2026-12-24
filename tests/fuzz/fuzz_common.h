/**
 * @file fuzz_common.h
 * @brief Shared parts of the libFuzzer harnesses. Define FUZZ_MAX_INPUT before including it.
 */
#ifndef GV_FUZZ_COMMON_H
#define GV_FUZZ_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

/** @brief WAL insert callback that ignores the record. */
static inline int fuzz_wal_insert(void *ctx, const float *data, size_t dimension, const char *const *metadata_keys,
                                  const char *const *metadata_values, size_t metadata_count) {
    (void)ctx, (void)data, (void)dimension, (void)metadata_keys, (void)metadata_values, (void)metadata_count;
    return 0;
}

/** @brief WAL delete callback that ignores the record. */
static inline int fuzz_wal_delete(void *ctx, size_t vector_index) {
    (void)ctx, (void)vector_index;
    return 0;
}

/** @brief WAL update callback that ignores the record. */
static inline int fuzz_wal_update(void *ctx, size_t vector_index, const float *data, size_t dimension,
                                  const char *const *metadata_keys, const char *const *metadata_values,
                                  size_t metadata_count) {
    (void)vector_index;
    return fuzz_wal_insert(ctx, data, dimension, metadata_keys, metadata_values, metadata_count);
}

#ifdef GV_FUZZ_STANDALONE
/** @brief Run the harness once over the file named on the command line, without libFuzzer. */
int main(int argc, char **argv) {
    static uint8_t buf[FUZZ_MAX_INPUT];
    if (argc < 2) {
        fprintf(stderr, "usage: %s <input-file>\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 1;
    size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    return LLVMFuzzerTestOneInput(buf, n);
}
#endif

#endif
