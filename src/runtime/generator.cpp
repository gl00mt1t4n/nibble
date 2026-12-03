#include "nibble/runtime/generator.hpp"

#include <vector>

#include "nibble/core/timing.hpp"

namespace nibble {

Status prefill(Session &session, std::span<const TokenId> prompt, FloatSpan logits) noexcept {
  if (prompt.empty()) return {StatusCode::invalid_argument, "prompt has no tokens"};
  for (const TokenId token : prompt) NIBBLE_RETURN_IF_ERROR(session.evaluate(token, logits));
  return {};
}

Result<GenerationStats> generate(Session &session, std::span<const TokenId> prompt, const GenerationConfig &config,
                                 const TokenSink &sink) {
  if (prompt.empty()) return Status{StatusCode::invalid_argument, "prompt has no tokens"};
  if (config.max_new_tokens == 0) return Status{StatusCode::invalid_argument, "max_new_tokens must be positive"};

  const LlamaConfig &model = session.model().config();
  // The last sampled token is never fed back, so the run needs prompt + max_new - 1 positions.
  const std::uint64_t needed = std::uint64_t{session.position()} + prompt.size() + config.max_new_tokens - 1;
  if (needed > session.context_length()) {
    return Status{StatusCode::capacity_exceeded, "prompt (" + std::to_string(prompt.size()) + " tokens) plus " +
                                                     std::to_string(config.max_new_tokens) +
                                                     " new tokens exceeds the context length " +
                                                     std::to_string(session.context_length())};
  }
  NIBBLE_ASSIGN_OR_RETURN(Sampler sampler, Sampler::create(config.sampling, model.vocab_size));

  std::vector<float> logits(model.vocab_size);
  GenerationStats stats;
  stats.prompt_tokens = static_cast<std::uint32_t>(prompt.size());

  Stopwatch clock;
  NIBBLE_RETURN_IF_ERROR(prefill(session, prompt, logits));
  stats.prefill_seconds = clock.elapsed_seconds();

  clock.restart();
  for (std::uint32_t i = 0; i < config.max_new_tokens; ++i) {
    const TokenId token = sampler.sample(logits);
    if (config.stop_at_eos && token == model.eos_token) break;
    ++stats.generated_tokens;
    if (!sink(token)) break;
    if (i + 1 == config.max_new_tokens) break;
    NIBBLE_RETURN_IF_ERROR(session.evaluate(token, logits));
    ++stats.decode_evaluations;
  }
  stats.decode_seconds = clock.elapsed_seconds();
  return stats;
}

}  // namespace nibble
