#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <unistd.h>

namespace nibble::test {

std::filesystem::path GgufBuilder::write(const std::string &file_name) const {
  const auto path = std::filesystem::temp_directory_path() /
                    ("nibble-test-" + std::to_string(::getpid()) + "-" + file_name);
  const auto bytes = build();
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return path;
}

std::vector<std::uint8_t> quantize_q4_0(const std::vector<float> &values) {
  std::vector<std::uint8_t> out;
  for (std::size_t base = 0; base < values.size(); base += 32) {
    float amax = 0.0f, max = 0.0f;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v = values[base + j];
      if (amax < std::fabs(v)) {
        amax = std::fabs(v);
        max = v;
      }
    }
    const float d = max / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const std::uint16_t half = float_to_half(d);
    out.push_back(static_cast<std::uint8_t>(half & 0xFF));
    out.push_back(static_cast<std::uint8_t>(half >> 8));
    for (std::size_t j = 0; j < 16; ++j) {
      const auto q0 = static_cast<std::uint8_t>(std::min(15, static_cast<int>(static_cast<std::int8_t>(values[base + j] * id + 8.5f))));
      const auto q1 = static_cast<std::uint8_t>(std::min(15, static_cast<int>(static_cast<std::int8_t>(values[base + j + 16] * id + 8.5f))));
      out.push_back(static_cast<std::uint8_t>(q0 | (q1 << 4)));
    }
  }
  return out;
}

std::vector<std::uint8_t> as_bytes(const std::vector<float> &values) {
  std::vector<std::uint8_t> out(values.size() * sizeof(float));
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::vector<float> random_floats(std::size_t count, std::uint32_t seed, float scale) {
  std::vector<float> out(count);
  std::uint32_t state = seed * 2654435761u + 1;
  for (float &v : out) {
    state = state * 1664525u + 1013904223u;  // LCG: stable across platforms and libraries
    v = (static_cast<float>(state >> 8) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
  }
  return out;
}

std::filesystem::path write_tiny_model(const std::string &file_name, const TinyModelSpec &spec) {
  constexpr std::uint32_t embd = 64, heads = 4, kv_heads = 2, head_dim = 16, ffn = 96, layers = 2;
  std::vector<std::string> pieces = {"<unk>", "<s>", "</s>"};
  std::vector<std::int32_t> types = {3, 3, 3};
  for (int b = 0; b < 256; ++b) {
    char text[8];
    std::snprintf(text, sizeof(text), "<0x%02X>", b);
    pieces.emplace_back(text);
    types.push_back(6);
  }
  for (const char *piece : {"\xE2\x96\x81", "a", "b"}) {
    pieces.emplace_back(piece);
    types.push_back(1);
  }
  const auto vocab = static_cast<std::uint32_t>(pieces.size());

  GgufBuilder gguf;
  gguf.add_string("general.architecture", "llama");
  gguf.add_u32("llama.context_length", spec.context);
  gguf.add_u32("llama.embedding_length", embd);
  gguf.add_u32("llama.block_count", layers);
  gguf.add_u32("llama.feed_forward_length", ffn);
  gguf.add_u32("llama.rope.dimension_count", head_dim);
  gguf.add_u32("llama.attention.head_count", heads);
  gguf.add_u32("llama.attention.head_count_kv", kv_heads);
  gguf.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
  gguf.add_f32("llama.rope.freq_base", 10000.0f);
  gguf.add_string("tokenizer.ggml.model", "llama");
  gguf.add_string_array("tokenizer.ggml.tokens", pieces);
  gguf.add_f32_array("tokenizer.ggml.scores", std::vector<float>(vocab, 0.0f));
  gguf.add_i32_array("tokenizer.ggml.token_type", types);
  gguf.add_u32("tokenizer.ggml.bos_token_id", 1);
  gguf.add_u32("tokenizer.ggml.eos_token_id", 2);

  std::uint32_t seed = 1;
  const auto matrix = [&](const std::string &name, std::uint32_t in, std::uint32_t out) {
    const auto values = random_floats(std::size_t{in} * out, seed++, 0.5f);
    gguf.add_tensor(name, {in, out}, spec.ggml_type, spec.ggml_type == 2 ? quantize_q4_0(values) : as_bytes(values));
  };
  const auto norm = [&](const std::string &name) {
    auto values = random_floats(embd, seed++, 0.2f);
    for (float &v : values) v += 1.0f;
    gguf.add_tensor(name, {embd}, 0, as_bytes(values));
  };

  matrix("token_embd.weight", embd, vocab);
  norm("output_norm.weight");
  matrix("output.weight", embd, vocab);
  for (std::uint32_t l = 0; l < layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    norm(p + "attn_norm.weight");
    matrix(p + "attn_q.weight", embd, heads * head_dim);
    matrix(p + "attn_k.weight", embd, kv_heads * head_dim);
    matrix(p + "attn_v.weight", embd, kv_heads * head_dim);
    matrix(p + "attn_output.weight", heads * head_dim, embd);
    norm(p + "ffn_norm.weight");
    matrix(p + "ffn_gate.weight", embd, ffn);
    matrix(p + "ffn_up.weight", embd, ffn);
    matrix(p + "ffn_down.weight", ffn, embd);
  }
  return gguf.write(file_name);
}

}  // namespace nibble::test
