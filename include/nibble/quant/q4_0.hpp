#pragma once

// Q4_0 block (18 bytes, 32 weights), exactly as ggml stores it:
//
//   bytes 0..1   scale d, IEEE f16, little-endian
//   bytes 2..17  qs[16]: low nibble of qs[j] is weight j, high nibble is weight j + 16
//
//   weight[i] = d * (q[i] - 8),  q in [0, 15]
//
// The split low/high halves (not adjacent pairs) is the easy-to-get-wrong part:
// a kernel that pairs nibbles as (2j, 2j+1) still produces fluent-looking text.

#include <cstdint>
#include <cstring>

#include "nibble/core/half.hpp"
#include "nibble/core/types.hpp"

namespace nibble {

[[nodiscard]] inline float q4_0_scale(const Byte *block) noexcept {
  std::uint16_t half = 0;
  std::memcpy(&half, block, sizeof(half));
  return half_to_float(half);
}

[[nodiscard]] inline const std::uint8_t *q4_0_quants(const Byte *block) noexcept {
  return reinterpret_cast<const std::uint8_t *>(block) + 2;
}

// Writes the 32 weights of one block to `out`.
void q4_0_dequantize_block(const Byte *block, float *out) noexcept;

// Decodes row `row` of a matrix (any supported element type) into `out` (in_features floats).
void dequantize_row(const LinearView &matrix, Dimension row, FloatSpan out) noexcept;

}  // namespace nibble
