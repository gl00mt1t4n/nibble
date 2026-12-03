#pragma once

#include "nibble/core/types.hpp"

namespace nibble {

// output[i] = silu(gate[i]) * up[i], silu(x) = x / (1 + e^-x). output may alias gate.
void silu_mul(ConstFloatSpan gate, ConstFloatSpan up, FloatSpan output) noexcept;

}  // namespace nibble
