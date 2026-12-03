#pragma once

#include <vector>

#include "nibble/core/status.hpp"
#include "nibble/core/types.hpp"

namespace nibble {

// Keys and values of every past position, so each new token attends to history without
// recomputing it. Layout [layer][kv_head][position][head_dimension]: one head's history is
// contiguous, which is exactly what the attention inner loop walks.
class KVCache {
 public:
  KVCache(Dimension layers, Dimension kv_heads, Dimension capacity, Dimension head_dimension);

  // `keys`/`values` hold all kv heads for one position: kv_heads * head_dimension floats.
  Status write(LayerIndex layer, Position position, ConstFloatSpan keys, ConstFloatSpan values) noexcept;

  // History of one head: capacity() rows of head_dimension floats (rows past the current
  // position are stale and must not be read).
  [[nodiscard]] const float *keys(LayerIndex layer, HeadIndex kv_head) const noexcept;
  [[nodiscard]] const float *values(LayerIndex layer, HeadIndex kv_head) const noexcept;

  [[nodiscard]] Dimension capacity() const noexcept { return capacity_; }

 private:
  [[nodiscard]] std::size_t head_offset(LayerIndex layer, HeadIndex kv_head) const noexcept;

  Dimension layers_;
  Dimension kv_heads_;
  Dimension capacity_;
  Dimension head_dimension_;
  std::vector<float> keys_;
  std::vector<float> values_;
};

}  // namespace nibble
