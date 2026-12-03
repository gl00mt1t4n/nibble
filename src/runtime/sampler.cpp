#include "nibble/runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace nibble {

TokenId argmax(ConstFloatSpan logits) noexcept {
  return static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

Result<Sampler> Sampler::create(const SamplingConfig &config, Dimension vocab_size) {
  if (!config.greedy) {
    if (!(config.temperature > 0.0f) || !std::isfinite(config.temperature)) {
      return Status{StatusCode::invalid_argument, "temperature must be a positive number"};
    }
    if (!(config.top_p > 0.0f && config.top_p <= 1.0f)) {
      return Status{StatusCode::invalid_argument, "top-p must be in (0, 1]"};
    }
  }
  return Sampler(config, vocab_size);
}

Sampler::Sampler(const SamplingConfig &config, Dimension vocab_size) : config_(config), rng_(config.seed) {
  if (!config.greedy) candidates_.reserve(vocab_size);
}

TokenId Sampler::sample(ConstFloatSpan logits) {
  if (config_.greedy) return argmax(logits);

  // Softmax at temperature T, then keep the smallest set of top tokens whose mass >= top_p.
  const float maximum = *std::max_element(logits.begin(), logits.end());
  candidates_.clear();
  double total = 0.0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float weight = std::exp((logits[i] - maximum) / config_.temperature);
    candidates_.emplace_back(weight, static_cast<TokenId>(i));
    total += weight;
  }
  std::sort(candidates_.begin(), candidates_.end(), std::greater<>());

  const double cutoff = config_.top_p * total;
  double kept = 0.0;
  std::size_t count = 0;
  while (count < candidates_.size() && kept < cutoff) kept += candidates_[count++].first;

  double draw = std::uniform_real_distribution<double>(0.0, kept)(rng_);
  for (std::size_t i = 0; i < count; ++i) {
    draw -= candidates_[i].first;
    if (draw <= 0.0) return candidates_[i].second;
  }
  return candidates_[count - 1].second;
}

}  // namespace nibble
