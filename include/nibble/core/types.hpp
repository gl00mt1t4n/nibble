#pragma once

// The one vocabulary of integer and view types shared by every nibble module.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "nibble/core/element_type.hpp"

namespace nibble {

using Byte = std::byte;
using ByteCount = std::uint64_t;
using ByteOffset = std::uint64_t;
using TokenId = std::uint32_t;
using LayerIndex = std::uint32_t;
using HeadIndex = std::uint32_t;
using Position = std::uint32_t;
using Dimension = std::uint32_t;
using ThreadCount = std::uint32_t;

using ConstBytes = std::span<const Byte>;
using FloatSpan = std::span<float>;
using ConstFloatSpan = std::span<const float>;

inline constexpr std::uint32_t kMaxTensorRank = 4;

// GGUF order: dimensions[0] is the contiguous (fastest-varying) axis.
struct TensorShape {
  std::array<std::uint64_t, kMaxTensorRank> dimensions{1, 1, 1, 1};
  std::uint32_t rank = 0;

  // Dimensions beyond `rank` are 1. Overflow is rejected when shapes are parsed.
  [[nodiscard]] std::uint64_t element_count() const noexcept {
    std::uint64_t count = 1;
    for (std::uint32_t i = 0; i < rank; ++i) count *= dimensions[i];
    return count;
  }
  [[nodiscard]] std::uint64_t dimension(std::uint32_t index) const noexcept {
    return index < kMaxTensorRank ? dimensions[index] : 1;
  }
};

// Non-owning view of tensor bytes inside a mapped model file.
struct TensorView {
  const Byte *data = nullptr;
  ByteCount bytes = 0;
  TensorShape shape;
  ElementType type = ElementType::F32;
};

// A tensor validated as a matrix: `out_features` rows of `in_features` contiguous elements.
struct LinearView {
  TensorView tensor;
  Dimension in_features = 0;
  Dimension out_features = 0;
};

}  // namespace nibble
