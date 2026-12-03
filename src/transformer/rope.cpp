#include "nibble/transformer/rope.hpp"

#include <cassert>
#include <cmath>

namespace nibble {

RopeTable::RopeTable(Dimension positions, Dimension rotary_dimensions, float theta)
    : positions_(positions), rotary_dimensions_(rotary_dimensions) {
  const std::size_t pairs = rotary_dimensions / 2;
  cos_.resize(std::size_t{positions} * pairs);
  sin_.resize(cos_.size());
  // Same arithmetic as the PyTorch reference: f32 inverse frequencies, f32 angle.
  std::vector<float> inverse_frequency(pairs);
  for (std::size_t i = 0; i < pairs; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(rotary_dimensions);
    inverse_frequency[i] = 1.0f / std::pow(theta, exponent);
  }
  for (std::size_t p = 0; p < positions; ++p) {
    for (std::size_t i = 0; i < pairs; ++i) {
      const float angle = static_cast<float>(p) * inverse_frequency[i];
      cos_[p * pairs + i] = std::cos(angle);
      sin_[p * pairs + i] = std::sin(angle);
    }
  }
}

const float *RopeTable::cosines(Position position) const noexcept {
  return cos_.data() + std::size_t{position} * (rotary_dimensions_ / 2);
}

const float *RopeTable::sines(Position position) const noexcept {
  return sin_.data() + std::size_t{position} * (rotary_dimensions_ / 2);
}

void apply_rope(FloatSpan heads, Dimension head_dimension, Position position, const RopeTable &table) noexcept {
  assert(position < table.positions() && heads.size() % head_dimension == 0);
  const float *cos = table.cosines(position);
  const float *sin = table.sines(position);
  const std::size_t pairs = table.rotary_dimensions() / 2;
  for (std::size_t head = 0; head < heads.size(); head += head_dimension) {
    float *x = heads.data() + head;
    for (std::size_t i = 0; i < pairs; ++i) {
      const float a = x[2 * i];
      const float b = x[2 * i + 1];
      x[2 * i] = a * cos[i] - b * sin[i];
      x[2 * i + 1] = a * sin[i] + b * cos[i];
    }
  }
}

}  // namespace nibble
