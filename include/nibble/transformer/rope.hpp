#pragma once

#include <vector>

#include "nibble/core/types.hpp"

namespace nibble {

// Rotary position embedding: pair i of a head is rotated by position * theta^(-2i/d).
//
// Pairs are adjacent elements (2i, 2i+1). Hugging Face Llama rotates (i, i + d/2) instead;
// the GGUF converter permutes the Q/K weight rows so both conventions compute the same
// attention scores. Reading HF code and GGUF weights together is a classic silent bug.
class RopeTable {
 public:
  RopeTable(Dimension positions, Dimension rotary_dimensions, float theta);

  [[nodiscard]] Dimension positions() const noexcept { return positions_; }
  [[nodiscard]] Dimension rotary_dimensions() const noexcept { return rotary_dimensions_; }
  [[nodiscard]] const float *cosines(Position position) const noexcept;
  [[nodiscard]] const float *sines(Position position) const noexcept;

 private:
  Dimension positions_;
  Dimension rotary_dimensions_;
  std::vector<float> cos_;  // [position][rotary_dimensions / 2]
  std::vector<float> sin_;
};

// Rotates every head in `heads` (head_count * head_dimension floats) in place.
// The caller guarantees position < table.positions().
void apply_rope(FloatSpan heads, Dimension head_dimension, Position position, const RopeTable &table) noexcept;

}  // namespace nibble
