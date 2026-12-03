#pragma once

#include <string>
#include <vector>

#include "nibble/core/result.hpp"
#include "nibble/core/types.hpp"
#include "nibble/format/gguf.hpp"

namespace nibble {

// SentencePiece token kinds as stored in tokenizer.ggml.token_type.
enum class TokenType : std::uint8_t {
  undefined = 0,
  normal = 1,
  unknown = 2,
  control = 3,
  user_defined = 4,
  unused = 5,
  byte = 6,
};

struct Vocabulary {
  std::vector<std::string> pieces;  // token text; spaces appear as U+2581
  std::vector<float> scores;        // merge priority: higher merges first
  std::vector<TokenType> types;
  TokenId bos_token = 1;
  TokenId eos_token = 2;
  bool add_bos = true;   // tokenizer.ggml.add_bos_token, default true for Llama
  bool add_eos = false;  // tokenizer.ggml.add_eos_token, default false

  // Reads the embedded tokenizer of a GGUF whose tokenizer.ggml.model is "llama".
  [[nodiscard]] static Result<Vocabulary> from_gguf(const GgufDocument &doc);

  [[nodiscard]] Dimension size() const noexcept { return static_cast<Dimension>(pieces.size()); }
};

}  // namespace nibble
