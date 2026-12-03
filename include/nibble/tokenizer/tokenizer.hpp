#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "nibble/tokenizer/vocabulary.hpp"

namespace nibble {

struct EncodeOptions {
  std::optional<bool> add_bos;  // nullopt: use the vocabulary's default
  std::optional<bool> add_eos;
};

struct DecodeOptions {
  bool strip_leading_space = true;  // undo the space SentencePiece prepends to the text
  bool render_special = false;      // print <s>, </s>, ... instead of dropping them
};

// Llama SentencePiece (BPE-scored) tokenizer driven entirely by the GGUF vocabulary.
// Encoding prepends a space, maps spaces to U+2581, then repeatedly merges the adjacent
// pair whose merged piece has the highest score; leftovers fall back to <0xXX> byte tokens.
// Special tokens in the input text are treated as plain text.
class Tokenizer {
 public:
  [[nodiscard]] static Result<Tokenizer> create(Vocabulary vocabulary);

  [[nodiscard]] Result<std::vector<TokenId>> encode(std::string_view text, EncodeOptions options = {}) const;
  [[nodiscard]] Result<std::string> decode(std::span<const TokenId> tokens, DecodeOptions options = {}) const;
  // Raw bytes one token contributes to the output (control tokens: empty).
  [[nodiscard]] Result<std::string> piece(TokenId token) const;

  [[nodiscard]] const Vocabulary &vocabulary() const noexcept { return vocabulary_; }

 private:
  explicit Tokenizer(Vocabulary vocabulary) : vocabulary_(std::move(vocabulary)) {}

  [[nodiscard]] std::optional<TokenId> find(std::string_view piece) const;

  struct PieceHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view text) const noexcept { return std::hash<std::string_view>{}(text); }
  };

  Vocabulary vocabulary_;
  std::unordered_map<std::string, TokenId, PieceHash, std::equal_to<>> index_;
  std::array<std::optional<TokenId>, 256> byte_tokens_{};
};

}  // namespace nibble
