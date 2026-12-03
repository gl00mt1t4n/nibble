#include "check.hpp"
#include "fixtures.hpp"
#include "nibble/format/gguf_reader.hpp"

using namespace nibble;
using namespace nibble::test;

namespace {

GgufBuilder small_file() {
  GgufBuilder gguf;
  gguf.add_string("general.architecture", "llama");
  gguf.add_u32("llama.block_count", 22);
  gguf.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
  gguf.add_bool("tokenizer.ggml.add_bos_token", true);
  gguf.add_string_array("tokenizer.ggml.tokens", {"<unk>", "a"});
  gguf.add_i32_array("tokenizer.ggml.token_type", {3, 1});
  gguf.add_tensor("norm", {64}, 0, as_bytes(std::vector<float>(64, 1.0f)));
  gguf.add_tensor("q", {64, 2}, 2, quantize_q4_0(random_floats(128, 1, 1.0f)));
  return gguf;
}

}  // namespace

NIBBLE_TEST(gguf_parses_metadata_and_tensors) {
  const auto bytes = small_file().build();
  const Result<GgufDocument> parsed = GgufReader::parse(bytes);
  REQUIRE_OK(parsed);
  const GgufDocument &doc = parsed.value();
  CHECK(doc.version == 3 && doc.alignment == 32);
  CHECK(find_string(doc, "general.architecture").value() == "llama");
  CHECK(find_u64(doc, "llama.block_count").value() == 22);
  CHECK(find_f32(doc, "llama.attention.layer_norm_rms_epsilon").value() == 1e-5f);
  CHECK(find_bool(doc, "tokenizer.ggml.add_bos_token").value());
  CHECK(find_string_array(doc, "tokenizer.ggml.tokens").value().size() == 2);
  CHECK(find_i64_array(doc, "tokenizer.ggml.token_type").value()[0] == 3);

  const Result<const GgufTensorInfo *> q = find_tensor(doc, "q");
  REQUIRE_OK(q);
  CHECK(q.value()->type == ElementType::Q4_0);
  CHECK(q.value()->data_bytes == 4 * 18);  // 128 weights = 4 blocks
  CHECK(q.value()->data_offset % 32 == 0);
  CHECK(q.value()->data_offset + q.value()->data_bytes <= bytes.size());
}

NIBBLE_TEST(gguf_lookup_distinguishes_missing_and_wrong_type) {
  const auto bytes = small_file().build();
  const GgufDocument doc = GgufReader::parse(bytes).value();
  const auto missing = find_u64(doc, "llama.context_length");
  const auto wrong = find_u64(doc, "general.architecture");
  CHECK(!missing.has_value() && missing.error().message().find("missing") != std::string::npos);
  CHECK(!wrong.has_value() && wrong.error().message().find("is not") != std::string::npos);
  CHECK_CODE(find_tensor(doc, "nope"), StatusCode::corrupt_format);
}

NIBBLE_TEST(gguf_rejects_truncation_everywhere) {
  const auto bytes = small_file().build();
  // Cutting the file anywhere inside the header/metadata/tensor table must fail cleanly.
  const GgufDocument doc = GgufReader::parse(bytes).value();
  bool all_rejected = true;
  for (std::size_t cut = 0; cut < doc.tensor_data_offset; cut += 3) {
    all_rejected = all_rejected && !GgufReader::parse(ConstBytes(bytes).first(cut)).has_value();
  }
  CHECK(all_rejected);
  // ...and inside tensor data the last tensor no longer fits.
  CHECK_CODE(GgufReader::parse(ConstBytes(bytes).first(bytes.size() - 1)), StatusCode::corrupt_format);
}

NIBBLE_TEST(gguf_rejects_bad_tensor_tables) {
  {
    GgufBuilder gguf;
    gguf.add_tensor("same", {32}, 0, as_bytes(std::vector<float>(32)));
    gguf.add_tensor("same", {32}, 0, as_bytes(std::vector<float>(32)));
    CHECK_CODE(GgufReader::parse(gguf.build()), StatusCode::corrupt_format);
  }
  {
    GgufBuilder gguf;
    gguf.add_tensor("misaligned", {32}, 0, as_bytes(std::vector<float>(32)), 4);
    CHECK_CODE(GgufReader::parse(gguf.build()), StatusCode::corrupt_format);
  }
  {
    GgufBuilder gguf;
    gguf.add_tensor("past_end", {32}, 0, as_bytes(std::vector<float>(32)), 1 << 20);
    CHECK_CODE(GgufReader::parse(gguf.build()), StatusCode::corrupt_format);
  }
  {
    GgufBuilder gguf;
    gguf.add_tensor("q6k", {256}, 14, std::vector<std::uint8_t>(210));
    const auto result = GgufReader::parse(gguf.build());
    CHECK_CODE(result, StatusCode::unsupported);
    CHECK(!result.has_value() && result.error().message().find("Q6_K") != std::string::npos);
  }
  {
    GgufBuilder gguf;
    gguf.add_tensor("ragged_q4", {48}, 2, std::vector<std::uint8_t>(36));  // 48 % 32 != 0
    CHECK_CODE(GgufReader::parse(gguf.build()), StatusCode::corrupt_format);
  }
}

NIBBLE_TEST(gguf_rejects_wrong_magic_and_version) {
  auto bytes = small_file().build();
  auto wrong_magic = bytes;
  wrong_magic[0] = std::byte{'X'};
  CHECK_CODE(GgufReader::parse(wrong_magic), StatusCode::corrupt_format);
  auto version_two = bytes;
  version_two[4] = std::byte{2};
  CHECK_CODE(GgufReader::parse(version_two), StatusCode::unsupported);
}
