#include "nibble/transformer/softmax.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace nibble {

void softmax_inplace(FloatSpan values) noexcept {
  assert(!values.empty());
  const float maximum = *std::max_element(values.begin(), values.end());
  float sum = 0.0f;
  for (float &v : values) {
    v = std::exp(v - maximum);
    sum += v;
  }
  const float inverse = 1.0f / sum;
  for (float &v : values) v *= inverse;
}

}  // namespace nibble
