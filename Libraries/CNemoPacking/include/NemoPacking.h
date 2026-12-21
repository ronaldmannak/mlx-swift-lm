// Copyright © 2026 PicoMLX
#pragma once
#include <stdint.h>
#include <stddef.h>

// Internal only. rows must be even, width a multiple of 32 up to 7168.
// columns lists count distinct live indices in ascending order below width.
// Dense size is rows * width / 2. Compact size is rows * count / 2.
// One byte stores a live MXFP4 column from two consecutive output rows.
// The compact buffer has an extra 16 readable bytes after the final row.
void nemo_pack_pairs(const uint8_t *dense, uint8_t *compact, size_t rows, size_t width,
                     const uint16_t *columns, size_t count);
void nemo_restore_pairs(const uint8_t *compact, uint8_t *dense, size_t rows, size_t width,
                        const uint16_t *columns, size_t count);
