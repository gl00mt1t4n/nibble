#pragma once

#include <string_view>

#include "nibble/core/result.hpp"
#include "nibble/format/gguf.hpp"

namespace nibble {

class GgufReader {
 public:
  // Parses and validates header, metadata, and tensor table of a little-endian GGUF v3 file.
  // Rejects tensor types nibble cannot execute (unsupported) and any out-of-bounds or
  // misaligned tensor data (corrupt_format).
  [[nodiscard]] static Result<GgufDocument> parse(ConstBytes file_bytes);
};

// Typed metadata lookups. Missing keys and wrong types produce distinct diagnostics.
[[nodiscard]] Result<std::string> find_string(const GgufDocument &doc, std::string_view key);
[[nodiscard]] Result<std::uint64_t> find_u64(const GgufDocument &doc, std::string_view key);  // any non-negative int
[[nodiscard]] Result<float> find_f32(const GgufDocument &doc, std::string_view key);           // f32 or f64
[[nodiscard]] Result<bool> find_bool(const GgufDocument &doc, std::string_view key);
[[nodiscard]] Result<std::vector<std::string>> find_string_array(const GgufDocument &doc, std::string_view key);
[[nodiscard]] Result<std::vector<float>> find_f32_array(const GgufDocument &doc, std::string_view key);
[[nodiscard]] Result<std::vector<std::int64_t>> find_i64_array(const GgufDocument &doc, std::string_view key);
[[nodiscard]] bool has_key(const GgufDocument &doc, std::string_view key);

[[nodiscard]] Result<const GgufTensorInfo *> find_tensor(const GgufDocument &doc, std::string_view name);

}  // namespace nibble
