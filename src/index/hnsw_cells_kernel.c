#include <string.h>

#include "hnsw_bulk.h"
#include "hnsw_cells.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__clang__)
#define CELL_HAVE_I8MM 1
#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#else
#define CELL_HAVE_I8MM 0
#endif

static void cell_pack_rows(const uint8_t *const *rows, size_t n, size_t dim, size_t stride, uint8_t *out) {
    for (size_t i = 0; i < n; ++i) {
        memcpy(out + i * stride, rows[i], dim);
        memset(out + i * stride + dim, 0, stride - dim);
    }
    if (n & 1) memset(out + n * stride, 0, stride);
}

/** @brief ::GV_CellKernel dots on top of the bulk linker's three-row kernel. */
static void cell_dots_bulk(const uint8_t *q, const uint8_t *r, size_t nr, size_t stride, int32_t *out) {
    const uint8_t *const a[GV_BULK_TILE_A] = {q, q + stride, q + 2 * stride};
    gv_bulk_dots()(a, r, nr, stride, out);
}

static void cell_dots_plain(const uint8_t *q, const uint8_t *r, size_t nr, size_t stride, int32_t *out) {
    const uint8_t *const a[GV_BULK_TILE_A] = {q, q + stride, q + 2 * stride};
    gv_bulk_dots_plain(a, r, nr, stride, out);
}

#if CELL_HAVE_I8MM
#define CELL_TARGET_I8MM __attribute__((target("i8mm")))

/** @brief Interleave pairs of rows eight bytes at a time, the operand layout of UMMLA. */
static void cell_pack_pairs(const uint8_t *const *rows, size_t n, size_t dim, size_t stride, uint8_t *out) {
    const size_t whole = dim & ~(size_t)15;
    for (size_t i = 0; i < n; i += 2, out += 2 * stride) {
        const uint8_t *a = rows[i], *b = i + 1 < n ? rows[i + 1] : NULL;
        for (size_t j = 0; j < whole; j += 16) {
            uint64x2_t x = vreinterpretq_u64_u8(vld1q_u8(a + j));
            uint64x2_t y = b ? vreinterpretq_u64_u8(vld1q_u8(b + j)) : vdupq_n_u64(0);
            vst1q_u8(out + 2 * j, vreinterpretq_u8_u64(vzip1q_u64(x, y)));
            vst1q_u8(out + 2 * j + 16, vreinterpretq_u8_u64(vzip2q_u64(x, y)));
        }
        memset(out + 2 * whole, 0, 2 * (stride - whole));
        for (size_t j = whole; j < dim; ++j) {
            uint8_t *at = out + 2 * (j & ~(size_t)7) + (j & 7);
            at[0] = a[j];
            if (b) at[8] = b[j];
        }
    }
}

/** @brief UMMLA ::GV_CellKernel dots: six queries by eight rows at a time, twelve running 2 x 2 sums. */
CELL_TARGET_I8MM static void cell_dots_i8mm(const uint8_t *q, const uint8_t *r, size_t nr, size_t stride, int32_t *out) {
    for (size_t at = 0; at < nr; at += 8, r += 8 * stride) {
        uint32x4_t s[3][4];
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 4; ++j) s[i][j] = vdupq_n_u32(0);
        for (size_t k = 0; k < 2 * stride; k += 16) {
            const uint8x16_t x[3] = {vld1q_u8(q + k), vld1q_u8(q + 2 * stride + k), vld1q_u8(q + 4 * stride + k)};
            const uint8x16_t y[4] = {vld1q_u8(r + k), vld1q_u8(r + 2 * stride + k), vld1q_u8(r + 4 * stride + k),
                                     vld1q_u8(r + 6 * stride + k)};
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 4; ++j) s[i][j] = vmmlaq_u32(s[i][j], x[i], y[j]);
        }
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                vst1_s32(out + 2 * i * nr + at + 2 * j, vreinterpret_s32_u32(vget_low_u32(s[i][j])));
                vst1_s32(out + (2 * i + 1) * nr + at + 2 * j, vreinterpret_s32_u32(vget_high_u32(s[i][j])));
            }
        }
    }
}

/** @brief 1 when this CPU has the 8-bit matrix multiply instructions. */
static int cell_cpu_i8mm(void) {
#if defined(__APPLE__)
    int on = 0;
    size_t len = sizeof(on);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &on, &len, NULL, 0) == 0 && on == 1;
#elif defined(__linux__) && defined(HWCAP2_I8MM)
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#else
    return 0;
#endif
}
#endif

const GV_CellKernel *gv_cell_kernel_plain(void) {
    static const GV_CellKernel plain = {GV_BULK_TILE_A, cell_pack_rows, cell_dots_plain};
    return &plain;
}

const GV_CellKernel *gv_cell_kernel(void) {
    static const GV_CellKernel bulk = {GV_BULK_TILE_A, cell_pack_rows, cell_dots_bulk};
#if CELL_HAVE_I8MM
    static const GV_CellKernel i8mm = {6, cell_pack_pairs, cell_dots_i8mm};
    static int known;      /* 0 until asked, then 1 for no and 2 for yes */
    int has = __atomic_load_n(&known, __ATOMIC_RELAXED);
    if (has == 0) {
        has = cell_cpu_i8mm() ? 2 : 1;
        __atomic_store_n(&known, has, __ATOMIC_RELAXED);
    }
    if (has == 2) return &i8mm;
#endif
    return &bulk;
}
