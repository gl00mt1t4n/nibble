#pragma once

#include "nibble/core/types.hpp"

namespace nibble {

// Causal attention for one query head over `length` cached positions:
//   scores[t] = dot(query, keys[t]) / sqrt(head_dimension), t < length
//   output    = sum_t softmax(scores)[t] * values[t]
// `keys`/`values` are [length][head_dimension]; `scores` is scratch of >= length floats.
void attend_head(const float *query, const float *keys, const float *values, Position length,
                 Dimension head_dimension, float *scores, float *output) noexcept;

}  // namespace nibble
