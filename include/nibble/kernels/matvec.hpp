#pragma once

// Matrix-vector product, the operation that dominates inference time.
// output[r] = dot(row r of weights, input) for r in [rows.begin, rows.end).
// Kernels write only their row range, so threads can split one product without sharing.

#include <cstddef>

#include "nibble/core/types.hpp"

namespace nibble {

struct RowRange {
  std::size_t begin = 0;
  std::size_t end = 0;
};

// input.size() == in_features, output.size() == out_features. Accumulates in f32.
using MatVecFunction = void (*)(const LinearView &weights, ConstFloatSpan input, FloatSpan output, RowRange rows);

// Reference implementation: plain loops in storage order. Every faster kernel is
// tested against this one.
void matvec_scalar(const LinearView &weights, ConstFloatSpan input, FloatSpan output, RowRange rows) noexcept;

}  // namespace nibble
