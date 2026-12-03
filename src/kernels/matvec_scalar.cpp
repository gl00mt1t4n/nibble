#include <cassert>

#include "nibble/kernels/matvec.hpp"
#include "nibble/quant/q4_0.hpp"

namespace nibble {

namespace {

float dot_f32(const Byte *row, const float *x, std::size_t n) noexcept {
  const auto *w = reinterpret_cast<const float *>(row);
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) sum += w[i] * x[i];
  return sum;
}

float dot_f16(const Byte *row, const float *x, std::size_t n) noexcept {
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    std::uint16_t half = 0;
    std::memcpy(&half, row + 2 * i, 2);
    sum += half_to_float(half) * x[i];
  }
  return sum;
}

// Per block: integer-valued sum of (q - 8) * x, then one multiply by the block scale.
float dot_q4_0(const Byte *row, const float *x, std::size_t n) noexcept {
  float sum = 0.0f;
  for (std::size_t b = 0; b < n / kQ4_0BlockElements; ++b) {
    const Byte *block = row + b * kQ4_0BlockBytes;
    const std::uint8_t *qs = q4_0_quants(block);
    const float *xb = x + b * kQ4_0BlockElements;
    float block_sum = 0.0f;
    for (int j = 0; j < 16; ++j) {
      block_sum += static_cast<float>((qs[j] & 0x0F) - 8) * xb[j];
      block_sum += static_cast<float>((qs[j] >> 4) - 8) * xb[j + 16];
    }
    sum += q4_0_scale(block) * block_sum;
  }
  return sum;
}

}  // namespace

void matvec_scalar(const LinearView &weights, ConstFloatSpan input, FloatSpan output, RowRange rows) noexcept {
  assert(input.size() == weights.in_features && output.size() == weights.out_features);
  assert(rows.begin <= rows.end && rows.end <= weights.out_features);
  const std::size_t n = weights.in_features;
  const std::size_t row_bytes = weights.tensor.bytes / weights.out_features;
  const Byte *base = weights.tensor.data;

  for (std::size_t r = rows.begin; r < rows.end; ++r) {
    const Byte *row = base + r * row_bytes;
    switch (weights.tensor.type) {
      case ElementType::F32: output[r] = dot_f32(row, input.data(), n); break;
      case ElementType::F16: output[r] = dot_f16(row, input.data(), n); break;
      case ElementType::Q4_0: output[r] = dot_q4_0(row, input.data(), n); break;
    }
  }
}

}  // namespace nibble
