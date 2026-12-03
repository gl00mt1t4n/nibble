#include <queue>

#include "nibble/core/utf8.hpp"
#include "nibble/tokenizer/tokenizer.hpp"

namespace nibble {

namespace {

constexpr std::string_view kSpaceMarker = "\xE2\x96\x81";  // U+2581 LOWER ONE EIGHTH BLOCK
constexpr std::string_view kUnknownGlyph = "\xE2\x96\x85";  // what llama.cpp prints for <unk>

// A run of text in the working string; merged symbols absorb their right neighbour.
struct Symbol {
  std::size_t begin = 0;
  std::size_t length = 0;  // 0 once merged away
  int previous = -1;
  int next = -1;
};

struct Candidate {
  int left = 0;
  int right = 0;
  float score = 0.0f;
  std::size_t length = 0;  // merged byte length, used to detect stale entries
};

// Highest score first; ties merge the leftmost pair (SentencePiece and llama.cpp agree).
struct CandidateOrder {
  bool operator()(const Candidate &a, const Candidate &b) const noexcept {
    return a.score < b.score || (a.score == b.score && a.left > b.left);
  }
};

// "<0x1F>" -> 0x1F
std::optional<unsigned> parse_byte_piece(std::string_view piece) {
  if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>') return std::nullopt;
  unsigned value = 0;
  for (const char c : piece.substr(3, 2)) {
    value <<= 4;
    if (c >= '0' && c <= '9') value |= static_cast<unsigned>(c - '0');
    else if (c >= 'A' && c <= 'F') value |= static_cast<unsigned>(c - 'A' + 10);
    else if (c >= 'a' && c <= 'f') value |= static_cast<unsigned>(c - 'a' + 10);
    else return std::nullopt;
  }
  return value;
}

std::string replace_all(std::string_view text, std::string_view from, std::string_view to) {
  std::string out;
  out.reserve(text.size());
  std::size_t start = 0;
  for (std::size_t hit = text.find(from); hit != std::string_view::npos; hit = text.find(from, start)) {
    out.append(text.substr(start, hit - start));
    out.append(to);
    start = hit + from.size();
  }
  out.append(text.substr(start));
  return out;
}

}  // namespace

Result<Tokenizer> Tokenizer::create(Vocabulary vocabulary) {
  const std::size_t size = vocabulary.pieces.size();
  if (size == 0 || vocabulary.scores.size() != size || vocabulary.types.size() != size) {
    return Status{StatusCode::invalid_argument, "vocabulary arrays are empty or differ in length"};
  }
  if (vocabulary.bos_token >= size || vocabulary.eos_token >= size) {
    return Status{StatusCode::invalid_argument, "BOS/EOS token id outside the vocabulary"};
  }

  Tokenizer tokenizer(std::move(vocabulary));
  const Vocabulary &v = tokenizer.vocabulary_;
  tokenizer.index_.reserve(size);
  for (std::size_t id = 0; id < size; ++id) {
    const auto token = static_cast<TokenId>(id);
    tokenizer.index_.try_emplace(v.pieces[id], token);  // first occurrence wins
    if (v.types[id] == TokenType::byte) {
      const auto byte = parse_byte_piece(v.pieces[id]);
      if (!byte) return Status{StatusCode::corrupt_format, "byte token '" + v.pieces[id] + "' is not <0xXX>"};
      tokenizer.byte_tokens_[*byte] = token;
    }
  }
  return tokenizer;
}

std::optional<TokenId> Tokenizer::find(std::string_view piece) const {
  const auto it = index_.find(piece);
  if (it == index_.end()) return std::nullopt;
  return it->second;
}

Result<std::vector<TokenId>> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
  if (!is_valid_utf8(text)) return Status{StatusCode::invalid_argument, "input text is not valid UTF-8"};

  std::vector<TokenId> output;
  if (options.add_bos.value_or(vocabulary_.add_bos)) output.push_back(vocabulary_.bos_token);

  if (!text.empty()) {
    // SentencePiece "dummy prefix": the text is treated as if it started after a space.
    const std::string work = replace_all(std::string(" ").append(text), " ", kSpaceMarker);

    std::vector<Symbol> symbols;
    for (std::size_t offset = 0; offset < work.size();) {
      const std::size_t length = utf8_sequence_length(static_cast<unsigned char>(work[offset]));
      const int index = static_cast<int>(symbols.size());
      symbols.push_back({offset, length, index - 1, offset + length < work.size() ? index + 1 : -1});
      offset += length;
    }

    std::priority_queue<Candidate, std::vector<Candidate>, CandidateOrder> queue;
    const auto propose = [&](int left, int right) {
      if (left < 0 || right < 0) return;
      const std::size_t length = symbols[static_cast<std::size_t>(left)].length +
                                 symbols[static_cast<std::size_t>(right)].length;
      const auto token = find(std::string_view(work).substr(symbols[static_cast<std::size_t>(left)].begin, length));
      if (token) queue.push({left, right, vocabulary_.scores[*token], length});
    };
    for (int i = 1; i < static_cast<int>(symbols.size()); ++i) propose(i - 1, i);

    while (!queue.empty()) {
      const Candidate best = queue.top();
      queue.pop();
      Symbol &left = symbols[static_cast<std::size_t>(best.left)];
      Symbol &right = symbols[static_cast<std::size_t>(best.right)];
      // Skip pairs invalidated by an earlier merge.
      if (left.length == 0 || right.length == 0 || left.length + right.length != best.length) continue;

      left.length += right.length;
      right.length = 0;
      left.next = right.next;
      if (right.next >= 0) symbols[static_cast<std::size_t>(right.next)].previous = best.left;
      propose(left.previous, best.left);
      propose(best.left, left.next);
    }

    // Every merged symbol is a vocabulary piece by construction; unmerged characters
    // missing from the vocabulary fall back to their UTF-8 bytes.
    for (int i = 0; i != -1; i = symbols[static_cast<std::size_t>(i)].next) {
      const Symbol &symbol = symbols[static_cast<std::size_t>(i)];
      const std::string_view piece = std::string_view(work).substr(symbol.begin, symbol.length);
      if (const auto token = find(piece)) {
        output.push_back(*token);
        continue;
      }
      for (const char c : piece) {
        const auto byte_token = byte_tokens_[static_cast<unsigned char>(c)];
        if (!byte_token) {
          return Status{StatusCode::unsupported, "vocabulary has no byte-fallback token for a character in the input"};
        }
        output.push_back(*byte_token);
      }
    }
  }

  if (options.add_eos.value_or(vocabulary_.add_eos)) output.push_back(vocabulary_.eos_token);
  return output;
}

Result<std::string> Tokenizer::piece(TokenId token) const {
  if (token >= vocabulary_.pieces.size()) {
    return Status{StatusCode::invalid_argument, "token id " + std::to_string(token) + " is outside the vocabulary"};
  }
  const std::string &text = vocabulary_.pieces[token];
  switch (vocabulary_.types[token]) {
    case TokenType::normal:
    case TokenType::undefined:
    case TokenType::unused:
      return replace_all(text, kSpaceMarker, " ");
    case TokenType::byte:
      return std::string(1, static_cast<char>(*parse_byte_piece(text)));
    case TokenType::unknown:
      return std::string(kUnknownGlyph);
    case TokenType::user_defined:
      return text;
    case TokenType::control:
      return std::string();
  }
  return std::string();
}

Result<std::string> Tokenizer::decode(std::span<const TokenId> tokens, DecodeOptions options) const {
  std::string text;
  bool first = true;
  for (const TokenId token : tokens) {
    if (token >= vocabulary_.pieces.size()) {
      return Status{StatusCode::invalid_argument, "token id " + std::to_string(token) + " is outside the vocabulary"};
    }
    const TokenType type = vocabulary_.types[token];
    if (type == TokenType::control && !options.render_special) continue;
    std::string bytes;
    if (type == TokenType::control) {
      bytes = vocabulary_.pieces[token];
    } else {
      NIBBLE_ASSIGN_OR_RETURN(bytes, piece(token));
    }
    if (first && options.strip_leading_space && !bytes.empty() && bytes.front() == ' ') bytes.erase(0, 1);
    first = false;
    text += bytes;
  }
  return text;
}

}  // namespace nibble
