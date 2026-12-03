#pragma once

#include "nibble/core/types.hpp"

namespace nibble {

// Hyperparameters of a Llama-architecture model, read from GGUF metadata.
struct LlamaConfig {
  Dimension vocab_size = 0;
  Dimension context_length = 0;
  Dimension embedding_length = 0;
  Dimension feed_forward_length = 0;
  Dimension block_count = 0;
  Dimension attention_heads = 0;
  Dimension key_value_heads = 0;
  Dimension head_dimension = 0;
  Dimension rope_dimension = 0;
  float rope_theta = 10000.0f;
  float rms_norm_epsilon = 1e-5f;
  TokenId bos_token = 0;
  TokenId eos_token = 0;
  bool tie_word_embeddings = false;

  [[nodiscard]] Dimension query_heads_per_kv_head() const noexcept { return attention_heads / key_value_heads; }
  [[nodiscard]] Dimension key_value_width() const noexcept { return key_value_heads * head_dimension; }
};

}  // namespace nibble
