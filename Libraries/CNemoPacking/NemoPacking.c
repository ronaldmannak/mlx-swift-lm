// Copyright © 2026 PicoMLX
#include "NemoPacking.h"
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

void nemo_pack_pairs(const uint8_t *dense, uint8_t *compact, size_t rows, size_t width,
                     const uint16_t *columns, size_t count) {
    for (size_t r = 0; r < rows / 2; ++r) {
        const uint8_t *a = dense + r * width;
        const uint8_t *b = a + width / 2;
        for (size_t i = 0; i < count; ++i) {
            const unsigned col = columns[i];
            const unsigned shift = (col & 1) * 4;
            compact[r * count + i] = ((a[col / 2] >> shift) & 15) | ((b[col / 2] >> shift) << 4);
        }
    }
}

void nemo_restore_pairs(const uint8_t *compact, uint8_t *dense, size_t rows, size_t width,
                        const uint16_t *columns, size_t count) {
#if defined(__aarch64__)
    // Reuse each 16-column permutation across all row pairs. Table lookups
    // return zero for the 255 sentinel. The last load can cross the row end.
    if (width > 7168 || width % 32 != 0) return;
    uint8_t ranks[7168];
    uint16_t offsets[7168 / 16];
    memset(ranks, 255, width);
    size_t i = 0;
    for (size_t c = 0; c < width; c += 16) {
        const size_t base = i;
        offsets[c / 16] = (uint16_t)base;
        while (i < count && columns[i] < c + 16) {
            ranks[columns[i]] = (uint8_t)(i - base);
            ++i;
        }
    }
    const uint8x16_t mask = vdupq_n_u8(15);
    for (size_t r = 0; r < rows / 2; ++r) {
        const uint8_t *src = compact + r * count;
        uint8_t *dst = dense + r * width;
        for (size_t c = 0; c < width; c += 32) {
            uint8x16_t a = vqtbl1q_u8(vld1q_u8(src + offsets[c / 16]), vld1q_u8(ranks + c));
            uint8x16_t b = vqtbl1q_u8(vld1q_u8(src + offsets[c / 16 + 1]), vld1q_u8(ranks + c + 16));
            uint8x16_t even = vuzp1q_u8(a, b);
            uint8x16_t odd = vuzp2q_u8(a, b);
            vst1q_u8(dst + c / 2, vorrq_u8(vandq_u8(even, mask), vshlq_n_u8(odd, 4)));
            vst1q_u8(dst + width / 2 + c / 2, vorrq_u8(vshrq_n_u8(even, 4), vbicq_u8(odd, mask)));
        }
    }
#else
    memset(dense, 0, rows * width / 2);
    for (size_t r = 0; r < rows / 2; ++r) {
        uint8_t *a = dense + r * width;
        uint8_t *b = a + width / 2;
        for (size_t i = 0; i < count; ++i) {
            const unsigned col = columns[i];
            const unsigned shift = (col & 1) * 4;
            const uint8_t pair = compact[r * count + i];
            a[col / 2] |= (pair & 15) << shift;
            b[col / 2] |= (pair >> 4) << shift;
        }
    }
#endif
}
