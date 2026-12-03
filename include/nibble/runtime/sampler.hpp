#pragma once

#include <random>
#include <utility>
#include <vector>

#include "nibble/core/result.hpp"
#include "nibble/core/types.hpp"

namespace nibble {

struct SamplingConfig {
  bool greedy = true;        // argmax; deterministic and consumes no randomness
  float temperature = 0.8f;  // > 0, used when !greedy
  float top_p = 0.95f;       // (0, 1], nucleus mass, used when !greedy
  std::uint64_t seed = 0;
};

// Highest logit; ties resolve to the lowest token id.
[[nodiscard]] TokenId argmax(ConstFloatSpan logits) noexcept;

class Sampler {
 public:
  [[nodiscard]] static Result<Sampler> create(const SamplingConfig &config, Dimension vocab_size);
  [[nodiscard]] TokenId sample(ConstFloatSpan logits);

 private:
  Sampler(const SamplingConfig &config, Dimension vocab_size);

  SamplingConfig config_;
  std::mt19937_64 rng_;
  std::vector<std::pair<float, TokenId>> candidates_;  // reused every call
};

}  // namespace nibble
