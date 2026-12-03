#pragma once

#include "nibble/core/types.hpp"

namespace nibble {

// output[i] = input[i] / sqrt(mean(input^2) + epsilon) * weight[i]. output may alias input.
void rms_normalize(ConstFloatSpan input, ConstFloatSpan weight, float epsilon, FloatSpan output) noexcept;

}  // namespace nibble
