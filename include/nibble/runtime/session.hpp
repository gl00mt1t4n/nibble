#pragma once

#include <memory>

#include "nibble/kernels/dispatch.hpp"
#include "nibble/model/model.hpp"
#include "nibble/runtime/kv_cache.hpp"
#include "nibble/runtime/thread_pool.hpp"
#include "nibble/transformer/llama_forward.hpp"
#include "nibble/transformer/rope.hpp"

namespace nibble {

struct SessionOptions {
  ThreadCount threads = 0;          // 0: hardware threads minus 2
  KernelKind kernel = KernelKind::auto_select;
  Dimension context_length = 0;     // 0: the model's trained context length
};

// Mutable state of one sequence: KV cache, scratch, rotary table, workers, position.
// Borrows the model, which must outlive the session.
class Session {
 public:
  [[nodiscard]] static Result<Session> create(const Model &model, SessionOptions options = {});

  // Feeds `token` at position(), writes its next-token logits (vocab_size floats), advances.
  Status evaluate(TokenId token, FloatSpan logits) noexcept;
  // Starts a new sequence; cached entries are overwritten as positions are reused.
  void reset() noexcept { position_ = 0; }

  [[nodiscard]] Position position() const noexcept { return position_; }
  [[nodiscard]] Dimension context_length() const noexcept { return cache_.capacity(); }
  [[nodiscard]] KernelKind kernel() const noexcept { return kernel_.kind; }
  [[nodiscard]] ThreadCount threads() const noexcept { return pool_->size(); }
  [[nodiscard]] const Model &model() const noexcept { return *model_; }

 private:
  Session(const Model &model, SelectedKernel kernel, ThreadCount threads, Dimension context_length);

  const Model *model_;
  SelectedKernel kernel_;
  std::unique_ptr<ThreadPool> pool_;  // pinned in memory: workers hold `this`
  KVCache cache_;
  RopeTable rope_;
  ForwardBuffers buffers_;
  Position position_ = 0;
};

}  // namespace nibble
