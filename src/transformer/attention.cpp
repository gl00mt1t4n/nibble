#include "nibble/transformer/attention.hpp"

#include <cmath>

#include "nibble/transformer/softmax.hpp"

namespace nibble {

void attend_head(const float *query, const float *keys, const float *values, Position length,
                 Dimension head_dimension, float *scores, float *output) noexcept {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dimension));
  for (Position t = 0; t < length; ++t) {
    const float *key = keys + std::size_t{t} * head_dimension;
    float dot = 0.0f;
    for (Dimension i = 0; i < head_dimension; ++i) dot += query[i] * key[i];
    scores[t] = dot * scale;
  }
  softmax_inplace(FloatSpan(scores, length));

  for (Dimension i = 0; i < head_dimension; ++i) output[i] = 0.0f;
  for (Position t = 0; t < length; ++t) {
    const float *value = values + std::size_t{t} * head_dimension;
    const float weight = scores[t];
    for (Dimension i = 0; i < head_dimension; ++i) output[i] += weight * value[i];
  }
}

}  // namespace nibble
