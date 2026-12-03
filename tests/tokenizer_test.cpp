#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "check.hpp"
#include "fixtures.hpp"
#include "nibble/model/model.hpp"
#include "nibble/tokenizer/tokenizer.hpp"

using namespace nibble;
using namespace nibble::test;

namespace {

constexpr TokenId kSpace = 259, kA = 260, kB = 261, kSpaceA = 262, kAB = 263, kSpaceAB = 264;
TokenId byte_token(unsigned byte) { return 3 + byte; }

Tokenizer toy_tokenizer() {
  Vocabulary v;
  v.pieces = {"<unk>", "<s>", "</s>"};
  v.types = {TokenType::control, TokenType::control, TokenType::control};
  for (int b = 0; b < 256; ++b) {
    char text[8];
    std::snprintf(text, sizeof(text), "<0x%02X>", b);
    v.pieces.emplace_back(text);
    v.types.push_back(TokenType::byte);
  }
  for (const char *piece : {"\xE2\x96\x81", "a", "b", "\xE2\x96\x81" "a", "ab", "\xE2\x96\x81" "ab"}) {
    v.pieces.emplace_back(piece);
    v.types.push_back(TokenType::normal);
  }
  v.scores.assign(v.pieces.size(), 0.0f);
  v.scores[kSpaceA] = -1.0f;
  v.scores[kAB] = -2.0f;
  v.scores[kSpaceAB] = -3.0f;
  return Tokenizer::create(std::move(v)).value();
}

std::string unescape(const std::string &text) {
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\\' || i + 1 == text.size()) {
      out += text[i];
      continue;
    }
    const char next = text[++i];
    out += next == 'n' ? '\n' : next == 't' ? '\t' : next;
  }
  return out;
}

}  // namespace

NIBBLE_TEST(tokenizer_merges_by_score_not_length) {
  const Tokenizer t = toy_tokenizer();
  // "▁a" (-1) merges before "ab" (-2); then "▁a"+"b" forms "▁ab".
  CHECK(t.encode("ab").value() == std::vector<TokenId>({1, kSpaceAB}));
  // No merge exists for "▁b" or "ba": characters stay single.
  CHECK(t.encode("ba").value() == std::vector<TokenId>({1, kSpace, kB, kA}));
  // Equal scores merge leftmost first; both "▁a" pairs merge.
  CHECK(t.encode("a a").value() == std::vector<TokenId>({1, kSpaceA, kSpaceA}));
  CHECK(t.encode("  a").value() == std::vector<TokenId>({1, kSpace, kSpace, kSpaceA}));
}

NIBBLE_TEST(tokenizer_byte_fallback_round_trips) {
  const Tokenizer t = toy_tokenizer();
  const auto tokens = t.encode("\xC3\xA9").value();  // 'é' is not a piece
  CHECK(tokens == std::vector<TokenId>({1, kSpace, byte_token(0xC3), byte_token(0xA9)}));
  CHECK(t.decode(tokens).value() == "\xC3\xA9");
  CHECK(t.decode(t.encode("a\nb").value()).value() == "a\nb");
}

NIBBLE_TEST(tokenizer_special_token_policy) {
  const Tokenizer t = toy_tokenizer();
  CHECK(t.encode("").value() == std::vector<TokenId>({1}));
  CHECK(t.encode("a", {.add_bos = false, .add_eos = true}).value() == std::vector<TokenId>({kSpaceA, 2}));
  // "<s>" in the text is plain text, never the control token.
  const auto literal = t.encode("<s>", {.add_bos = false, .add_eos = false}).value();
  CHECK(std::find(literal.begin(), literal.end(), TokenId{1}) == literal.end());
  const std::vector<TokenId> with_bos = {1, kSpaceA};
  CHECK(t.decode(with_bos).value() == "a");
  CHECK(t.decode(with_bos, {.strip_leading_space = false}).value() == " a");
  CHECK(t.decode(with_bos, {.strip_leading_space = false, .render_special = true}).value() == "<s> a");
}

NIBBLE_TEST(tokenizer_rejects_bad_input) {
  const Tokenizer t = toy_tokenizer();
  CHECK_CODE(t.encode("\xFF"), StatusCode::invalid_argument);
  CHECK_CODE(t.decode(std::vector<TokenId>{99999}), StatusCode::invalid_argument);
  CHECK_CODE(t.piece(t.vocabulary().size()), StatusCode::invalid_argument);
}

// Token ids recorded from llama.cpp's tokenizer on the real TinyLlama GGUF
// (tools/reference/llama_cpp_dump --tokenize-fixture).
NIBBLE_TEST(tokenizer_matches_llama_cpp_on_tinyllama) {
  const char *model_path = std::getenv("NIBBLE_TEST_MODEL");
  const char *data = std::getenv("NIBBLE_TEST_DATA");
  if (model_path == nullptr || data == nullptr || !std::filesystem::exists(model_path)) {
    throw Skipped{"NIBBLE_TEST_MODEL not available"};
  }
  std::ifstream fixture(std::string(data) + "/tokenizer_fixture.tsv");
  if (!fixture) throw Skipped{"tests/data/tokenizer_fixture.tsv missing"};
  const auto model = Model::load(model_path);
  REQUIRE_OK(model);

  std::string line;
  int cases = 0;
  while (std::getline(fixture, line)) {
    const std::size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const std::string text = unescape(line.substr(0, tab));
    std::vector<TokenId> expected;
    std::istringstream ids(line.substr(tab + 1));
    for (TokenId id = 0; ids >> id;) expected.push_back(id);
    const auto actual = model.value().tokenizer().encode(text);
    REQUIRE_OK(actual);
    if (actual.value() != expected) record_failure(__FILE__, __LINE__, "token mismatch for: " + line.substr(0, tab));
    ++cases;
  }
  CHECK(cases > 0);
}
