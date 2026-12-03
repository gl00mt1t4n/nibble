#pragma once

#include "nibble/core/types.hpp"

namespace nibble {

// Numerically stable: subtracts the maximum before exponentiating. `values` must be non-empty.
void softmax_inplace(FloatSpan values) noexcept;

}  // namespace nibble
