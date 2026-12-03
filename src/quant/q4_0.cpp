#include "nibble/quant/q4_0.hpp"

#include <cassert>

namespace nibble {

void q4_0_dequantize_block(const Byte *block, float *out) noexcept {
  const float d = q4_0_scale(block);
  const std::uint8_t *qs = q4_0_quants(block);
  for (int j = 0; j < 16; ++j) {
    out[j] = d * static_cast<float>((qs[j] & 0x0F) - 8);
    out[j + 16] = d * static_cast<float>((qs[j] >> 4) - 8);
  }
}

void dequantize_row(const LinearView &matrix, Dimension row, FloatSpan out) noexcept {
  assert(row < matrix.out_features && out.size() == matrix.in_features);
  const std::size_t n = matrix.in_features;
  const std::size_t row_bytes = matrix.tensor.bytes / matrix.out_features;
  const Byte *data = matrix.tensor.data + std::size_t{row} * row_bytes;
  switch (matrix.tensor.type) {
    case ElementType::F32:
      std::memcpy(out.data(), data, n * sizeof(float));
      break;
    case ElementType::F16:
      for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t half = 0;
        std::memcpy(&half, data + 2 * i, 2);
        out[i] = half_to_float(half);
      }
      break;
    case ElementType::Q4_0:
      for (std::size_t b = 0; b < n / kQ4_0BlockElements; ++b) {
        q4_0_dequantize_block(data + b * kQ4_0BlockBytes, out.data() + b * kQ4_0BlockElements);
      }
      break;
  }
}

}  // namespace nibble
