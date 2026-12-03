#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "nibble/format/gguf.hpp"
#include "nibble/io/mapped_file.hpp"
#include "nibble/model/config.hpp"
#include "nibble/model/weights.hpp"
#include "nibble/tokenizer/tokenizer.hpp"

namespace nibble {

// A loaded, validated model: owns the file mapping that every weight view points into.
// Immutable after load; sessions borrow it by const reference.
class Model {
 public:
  [[nodiscard]] static Result<Model> load(const std::filesystem::path &path);

  [[nodiscard]] const LlamaConfig &config() const noexcept { return config_; }
  [[nodiscard]] const ModelWeights &weights() const noexcept { return weights_; }
  [[nodiscard]] const GgufDocument &document() const noexcept { return document_; }
  [[nodiscard]] const Tokenizer &tokenizer() const noexcept { return *tokenizer_; }

  // Bytes of weights streamed for one decoded token: every matrix, plus one embedding row.
  [[nodiscard]] ByteCount weight_bytes_per_token() const noexcept;
  [[nodiscard]] ByteCount tensor_bytes() const noexcept;

 private:
  explicit Model(MappedFile file) : file_(std::move(file)) {}

  MappedFile file_;  // must outlive every view below; never reassigned after load
  GgufDocument document_;
  LlamaConfig config_;
  ModelWeights weights_;
  std::unique_ptr<Tokenizer> tokenizer_;
  // F16 norm vectors converted once at load (a few KB); F32 norms are used in place.
  std::vector<std::vector<float>> converted_norms_;

  friend class ModelBinder;
};

}  // namespace nibble
