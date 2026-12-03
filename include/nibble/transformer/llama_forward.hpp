#pragma once

#include <vector>

#include "nibble/core/status.hpp"
#include "nibble/kernels/matvec.hpp"
#include "nibble/model/model.hpp"
#include "nibble/runtime/kv_cache.hpp"
#include "nibble/runtime/thread_pool.hpp"
#include "nibble/transformer/rope.hpp"

namespace nibble {

// Scratch activations for one token, sized once per session so the token loop never allocates.
struct ForwardBuffers {
  explicit ForwardBuffers(const LlamaConfig &config, Dimension context_length);

  std::vector<float> hidden;     // residual stream, embedding_length
  std::vector<float> normed;     // embedding_length
  std::vector<float> query;      // heads * head_dim
  std::vector<float> key;        // kv_heads * head_dim
  std::vector<float> value;      // kv_heads * head_dim
  std::vector<float> attention;  // heads * head_dim
  std::vector<float> projected;  // embedding_length
  std::vector<float> gate;       // feed_forward_length
  std::vector<float> up;         // feed_forward_length
  std::vector<float> scores;     // heads * context_length
};

struct ForwardContext {
  const Model &model;
  ForwardBuffers &buffers;
  KVCache &cache;
  const RopeTable &rope;
  ThreadPool &pool;
  MatVecFunction matvec;
};

// Runs one token at `position` through the whole network, appends its keys/values to the
// cache, and writes vocab_size logits. Positions must be fed in order 0, 1, 2, ...
Status run_llama_token(const ForwardContext &context, TokenId token, Position position, FloatSpan logits) noexcept;

}  // namespace nibble
