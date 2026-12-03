#include "nibble/runtime/kv_cache.hpp"

#include <algorithm>
#include <string>

namespace nibble {

KVCache::KVCache(Dimension layers, Dimension kv_heads, Dimension capacity, Dimension head_dimension)
    : layers_(layers),
      kv_heads_(kv_heads),
      capacity_(capacity),
      head_dimension_(head_dimension),
      keys_(std::size_t{layers} * kv_heads * capacity * head_dimension),
      values_(keys_.size()) {}

std::size_t KVCache::head_offset(LayerIndex layer, HeadIndex kv_head) const noexcept {
  return (std::size_t{layer} * kv_heads_ + kv_head) * capacity_ * head_dimension_;
}

Status KVCache::write(LayerIndex layer, Position position, ConstFloatSpan keys, ConstFloatSpan values) noexcept {
  const std::size_t width = std::size_t{kv_heads_} * head_dimension_;
  if (layer >= layers_ || keys.size() != width || values.size() != width) {
    return {StatusCode::invalid_argument, "KV write does not match the cache shape"};
  }
  if (position >= capacity_) {
    return {StatusCode::capacity_exceeded, "position " + std::to_string(position) + " exceeds the KV cache capacity " +
                                               std::to_string(capacity_)};
  }
  for (HeadIndex head = 0; head < kv_heads_; ++head) {
    const std::size_t destination = head_offset(layer, head) + std::size_t{position} * head_dimension_;
    const std::size_t source = std::size_t{head} * head_dimension_;
    std::copy_n(keys.data() + source, head_dimension_, keys_.data() + destination);
    std::copy_n(values.data() + source, head_dimension_, values_.data() + destination);
  }
  return {};
}

const float *KVCache::keys(LayerIndex layer, HeadIndex kv_head) const noexcept {
  return keys_.data() + head_offset(layer, kv_head);
}

const float *KVCache::values(LayerIndex layer, HeadIndex kv_head) const noexcept {
  return values_.data() + head_offset(layer, kv_head);
}

}  // namespace nibble
