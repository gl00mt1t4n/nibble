#include "nibble/tokenizer/vocabulary.hpp"

#include "nibble/format/gguf_reader.hpp"

namespace nibble {

Result<Vocabulary> Vocabulary::from_gguf(const GgufDocument &doc) {
  NIBBLE_ASSIGN_OR_RETURN(const std::string model, find_string(doc, "tokenizer.ggml.model"));
  if (model != "llama") {
    return Status{StatusCode::unsupported, "tokenizer '" + model + "'; nibble implements the 'llama' SentencePiece tokenizer"};
  }

  Vocabulary vocab;
  NIBBLE_ASSIGN_OR_RETURN(vocab.pieces, find_string_array(doc, "tokenizer.ggml.tokens"));
  NIBBLE_ASSIGN_OR_RETURN(vocab.scores, find_f32_array(doc, "tokenizer.ggml.scores"));
  NIBBLE_ASSIGN_OR_RETURN(const std::vector<std::int64_t> raw_types, find_i64_array(doc, "tokenizer.ggml.token_type"));

  if (vocab.pieces.empty() || vocab.pieces.size() > UINT32_MAX) {
    return Status{StatusCode::corrupt_format, "tokenizer.ggml.tokens has an invalid size"};
  }
  if (vocab.scores.size() != vocab.pieces.size() || raw_types.size() != vocab.pieces.size()) {
    return Status{StatusCode::corrupt_format, "tokenizer tokens, scores, and token_type differ in length"};
  }
  vocab.types.reserve(raw_types.size());
  for (const std::int64_t raw : raw_types) {
    if (raw < 0 || raw > static_cast<std::int64_t>(TokenType::byte)) {
      return Status{StatusCode::corrupt_format, "token type " + std::to_string(raw) + " is not a SentencePiece type"};
    }
    vocab.types.push_back(static_cast<TokenType>(raw));
  }

  if (has_key(doc, "tokenizer.ggml.add_bos_token")) {
    NIBBLE_ASSIGN_OR_RETURN(vocab.add_bos, find_bool(doc, "tokenizer.ggml.add_bos_token"));
  }
  if (has_key(doc, "tokenizer.ggml.add_eos_token")) {
    NIBBLE_ASSIGN_OR_RETURN(vocab.add_eos, find_bool(doc, "tokenizer.ggml.add_eos_token"));
  }
  return vocab;
}

}  // namespace nibble
