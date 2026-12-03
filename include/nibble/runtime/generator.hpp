#pragma once

#include <functional>
#include <span>

#include "nibble/runtime/sampler.hpp"
#include "nibble/runtime/session.hpp"

namespace nibble {

struct GenerationConfig {
  std::uint32_t max_new_tokens = 128;
  SamplingConfig sampling;
  bool stop_at_eos = true;
};

// Receives each generated token; return false to stop early.
using TokenSink = std::function<bool(TokenId)>;

struct GenerationStats {
  std::uint32_t prompt_tokens = 0;
  std::uint32_t generated_tokens = 0;
  std::uint32_t decode_evaluations = 0;  // forward passes after the prompt
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
};

// Feeds the prompt token by token; `logits` ends holding the prediction after the last one.
Status prefill(Session &session, std::span<const TokenId> prompt, FloatSpan logits) noexcept;

// prefill, then sample/evaluate up to max_new_tokens. The whole run must fit in the
// session's remaining context; this is checked before any work is done.
[[nodiscard]] Result<GenerationStats> generate(Session &session, std::span<const TokenId> prompt,
                                               const GenerationConfig &config, const TokenSink &sink);

}  // namespace nibble
