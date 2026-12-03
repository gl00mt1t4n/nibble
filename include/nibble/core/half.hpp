#pragma once

// IEEE-754 binary16 <-> binary32. Scalar reference; AVX2 code uses F16C instead.

#include <bit>
#include <cstdint>

namespace nibble {

[[nodiscard]] inline float half_to_float(std::uint16_t half) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
  const std::uint32_t exponent = (half >> 10) & 0x1Fu;
  std::uint32_t mantissa = half & 0x3FFu;
  std::uint32_t bits = 0;
  if (exponent == 0x1F) {
    bits = sign | 0x7F800000u | (mantissa << 13);  // inf / nan
  } else if (exponent != 0) {
    bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);  // normal: rebias 15 -> 127
  } else if (mantissa != 0) {
    std::uint32_t shifted_exponent = 113;  // subnormal: renormalize
    while ((mantissa & 0x400u) == 0) {
      mantissa <<= 1;
      --shifted_exponent;
    }
    bits = sign | (shifted_exponent << 23) | ((mantissa & 0x3FFu) << 13);
  } else {
    bits = sign;  // +-0
  }
  return std::bit_cast<float>(bits);
}

// Round-to-nearest-even; used by test fixtures that pack Q4_0 blocks.
[[nodiscard]] std::uint16_t float_to_half(float value) noexcept;

}  // namespace nibble
