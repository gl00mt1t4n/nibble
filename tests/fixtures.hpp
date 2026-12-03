#pragma once

// Test-only builders: an in-memory GGUF writer, a Q4_0 packer that follows ggml's
// reference quantizer, and a tiny deterministic Llama model.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "nibble/core/half.hpp"
#include "nibble/core/types.hpp"

namespace nibble::test {

class GgufBuilder {
 public:
  void add_u32(const std::string &key, std::uint32_t value) { key_header(key, 4); put(value); ++kv_count_; }
  void add_f32(const std::string &key, float value) { key_header(key, 6); put(value); ++kv_count_; }
  void add_bool(const std::string &key, bool value) { key_header(key, 7); put(std::uint8_t{value}); ++kv_count_; }
  void add_string(const std::string &key, const std::string &value) { key_header(key, 8); put_string(kv_, value); ++kv_count_; }
  void add_string_array(const std::string &key, const std::vector<std::string> &values) {
    array_header(key, 8, values.size());
    for (const auto &v : values) put_string(kv_, v);
  }
  void add_f32_array(const std::string &key, const std::vector<float> &values) {
    array_header(key, 6, values.size());
    for (const float v : values) put(v);
  }
  void add_i32_array(const std::string &key, const std::vector<std::int32_t> &values) {
    array_header(key, 5, values.size());
    for (const auto v : values) put(v);
  }
  // `ggml_type`: 0 F32, 1 F16, 2 Q4_0, others to test rejection. `data` is stored aligned.
  void add_tensor(const std::string &name, std::vector<std::uint64_t> dims, std::uint32_t ggml_type,
                  const std::vector<std::uint8_t> &data, std::uint64_t offset_override = UINT64_MAX) {
    put_string(infos_, name);
    append(infos_, static_cast<std::uint32_t>(dims.size()));
    for (const auto d : dims) append(infos_, d);
    append(infos_, ggml_type);
    while (data_.size() % 32 != 0) data_.push_back(0);
    append(infos_, offset_override == UINT64_MAX ? static_cast<std::uint64_t>(data_.size()) : offset_override);
    data_.insert(data_.end(), data.begin(), data.end());
    ++tensor_count_;
  }

  [[nodiscard]] std::vector<std::byte> build() const {
    std::vector<std::uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append(out, std::uint32_t{3});
    append(out, tensor_count_);
    append(out, kv_count_);
    out.insert(out.end(), kv_.begin(), kv_.end());
    out.insert(out.end(), infos_.begin(), infos_.end());
    while (out.size() % 32 != 0) out.push_back(0);
    out.insert(out.end(), data_.begin(), data_.end());
    std::vector<std::byte> bytes(out.size());
    std::memcpy(bytes.data(), out.data(), out.size());
    return bytes;
  }

  // Writes the file under the system temp directory and returns its path.
  [[nodiscard]] std::filesystem::path write(const std::string &file_name) const;

 private:
  template <typename T>
  static void append(std::vector<std::uint8_t> &out, T value) {
    const auto *raw = reinterpret_cast<const std::uint8_t *>(&value);
    out.insert(out.end(), raw, raw + sizeof(T));
  }
  template <typename T>
  void put(T value) { append(kv_, value); }
  static void put_string(std::vector<std::uint8_t> &out, const std::string &s) {
    append(out, static_cast<std::uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
  }
  void key_header(const std::string &key, std::uint32_t type) { put_string(kv_, key); put(type); }
  void array_header(const std::string &key, std::uint32_t element, std::size_t count) {
    key_header(key, 9);
    put(element);
    put(static_cast<std::uint64_t>(count));
    ++kv_count_;
  }

  std::vector<std::uint8_t> kv_, infos_, data_;
  std::uint64_t kv_count_ = 0, tensor_count_ = 0;
};

// ggml's quantize_row_q4_0_ref: d = (signed value of largest magnitude) / -8.
std::vector<std::uint8_t> quantize_q4_0(const std::vector<float> &values);
std::vector<std::uint8_t> as_bytes(const std::vector<float> &values);

// Deterministic pseudo-random floats in [-scale, scale).
std::vector<float> random_floats(std::size_t count, std::uint32_t seed, float scale);

struct TinyModelSpec {
  std::uint32_t ggml_type = 0;  // weight type for matrices: 0 F32 or 2 Q4_0
  std::uint32_t context = 16;
};

// A 2-layer Llama (embedding 64, 4 heads / 2 kv heads of 16, ffn 96) with a 262-token
// vocabulary: <unk> <s> </s>, 256 byte tokens, then "▁", "a", "b".
std::filesystem::path write_tiny_model(const std::string &file_name, const TinyModelSpec &spec);

}  // namespace nibble::test
