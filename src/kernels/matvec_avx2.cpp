// The only translation unit compiled with -mavx2 -mfma -mf16c.

#include <immintrin.h>

#include <cassert>
#include <cstdint>

#include "nibble/kernels/avx2.hpp"

namespace nibble {

namespace {

float horizontal_sum(__m256 v) noexcept {
  const __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
  const __m128 sum1 = _mm_add_ss(sum2, _mm_movehdup_ps(sum2));
  return _mm_cvtss_f32(sum1);
}

float dot_f32(const Byte *row, const float *x, std::size_t n) noexcept {
  const auto *w = reinterpret_cast<const float *>(row);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
  }
  for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
  float sum = horizontal_sum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < n; ++i) sum += w[i] * x[i];
  return sum;
}

float dot_f16(const Byte *row, const float *x, std::size_t n) noexcept {
  __m256 acc = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row + 2 * i)));
    acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
  }
  float sum = horizontal_sum(acc);
  for (; i < n; ++i) {
    std::uint16_t half = 0;
    __builtin_memcpy(&half, row + 2 * i, 2);
    sum += _cvtsh_ss(half) * x[i];
  }
  return sum;
}

// One Q4_0 block -> 4 vectors of 8 weights, in logical order.
// Bytes 0..7 and 8..15 are each widened to eight 32-bit lanes straight from memory; the
// low nibbles of those lanes are weights 0..7 / 8..15 and the high nibbles 16..23 / 24..31.
// Masking and shifting in 32-bit lanes keeps the byte shuffles (port 5) to two per block.
inline __m256 block_dot(const Byte *block, const float *xb) noexcept {
  const auto *qs = reinterpret_cast<const __m128i *>(block + 2);
  const __m256i bytes_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs));
  const __m256i bytes_hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(
      reinterpret_cast<const std::uint8_t *>(qs) + 8)));
  const __m256i mask = _mm256_set1_epi32(0x0F);
  const __m256i eight = _mm256_set1_epi32(8);
  const __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(bytes_lo, mask), eight));
  const __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(bytes_hi, mask), eight));
  const __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bytes_lo, 4), eight));
  const __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bytes_hi, 4), eight));
  __m256 sum = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
  sum = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), sum);
  sum = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), sum);
  return _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), sum);
}

inline float block_scale(const Byte *block) noexcept {
  std::uint16_t half = 0;
  __builtin_memcpy(&half, block, 2);
  return _cvtsh_ss(half);
}

// Two blocks per iteration into two accumulators, so consecutive blocks overlap.
float dot_q4_0(const Byte *row, const float *x, std::size_t n) noexcept {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  const std::size_t blocks = n / 32;
  std::size_t b = 0;
  for (; b + 2 <= blocks; b += 2) {
    const Byte *block = row + b * 18;
    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(block_scale(block)), block_dot(block, x + b * 32), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(block_scale(block + 18)), block_dot(block + 18, x + b * 32 + 32), acc1);
  }
  if (b < blocks) acc0 = _mm256_fmadd_ps(_mm256_set1_ps(block_scale(row + b * 18)), block_dot(row + b * 18, x + b * 32), acc0);
  return horizontal_sum(_mm256_add_ps(acc0, acc1));
}

}  // namespace

void matvec_avx2(const LinearView &weights, ConstFloatSpan input, FloatSpan output, RowRange rows) noexcept {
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
