#include "nibble/transformer/swiglu.hpp"

#include <cassert>
#include <cmath>

namespace nibble {

void silu_mul(ConstFloatSpan gate, ConstFloatSpan up, FloatSpan output) noexcept {
  assert(gate.size() == up.size() && gate.size() == output.size());
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const float g = gate[i];
    output[i] = g / (1.0f + std::exp(-g)) * up[i];
  }
}

}  // namespace nibble
