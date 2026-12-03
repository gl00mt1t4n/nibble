#pragma once

#include <vector>

#include "nibble/core/types.hpp"

namespace nibble {

// Views into the mapped model file, validated against LlamaConfig at load time.
struct LayerWeights {
  ConstFloatSpan attn_norm;
  LinearView attn_q;       // embedding -> heads * head_dim
  LinearView attn_k;       // embedding -> kv_heads * head_dim
  LinearView attn_v;       // embedding -> kv_heads * head_dim
  LinearView attn_output;  // heads * head_dim -> embedding
  ConstFloatSpan ffn_norm;
  LinearView ffn_gate;  // embedding -> feed_forward
  LinearView ffn_down;  // feed_forward -> embedding
  LinearView ffn_up;    // embedding -> feed_forward
};

struct ModelWeights {
  LinearView token_embedding;  // one row per token; rows are gathered, never multiplied
  ConstFloatSpan output_norm;
  LinearView output;  // embedding -> vocab
  std::vector<LayerWeights> layers;
};

}  // namespace nibble
