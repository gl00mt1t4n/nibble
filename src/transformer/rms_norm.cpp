#include "nibble/transformer/rms_norm.hpp"

#include <cassert>
#include <cmath>

namespace nibble {

void rms_normalize(ConstFloatSpan input, ConstFloatSpan weight, float epsilon, FloatSpan output) noexcept {
  assert(input.size() == weight.size() && input.size() == output.size() && !input.empty());
  double sum_squares = 0.0;
  for (const float x : input) sum_squares += static_cast<double>(x) * x;
  const auto mean = static_cast<float>(sum_squares / static_cast<double>(input.size()));
  const float inverse_rms = 1.0f / std::sqrt(mean + epsilon);
  for (std::size_t i = 0; i < input.size(); ++i) output[i] = weight[i] * (input[i] * inverse_rms);
}

}  // namespace nibble
