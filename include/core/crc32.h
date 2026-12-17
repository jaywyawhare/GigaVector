#ifndef GIGAVECTOR_CORE_CRC32_H
#define GIGAVECTOR_CORE_CRC32_H

#include <stddef.h>
#include <stdint.h>

/** @brief Same result as gv_crc32_update(), using carry-less multiply on x86 for large buffers. */
uint32_t gv_crc32_update_bulk(uint32_t crc, const void *data, size_t len);

#endif
