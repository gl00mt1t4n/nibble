// Validation-only: runs the system llama.cpp on the same GGUF and token ids as nibble.
//
//   llama_cpp_dump MODEL --tokens-from nibble.nlog --output llama.nlog [--prompt-file F] [--threads N]
//                  [--flash-attn auto|on|off]
//       Teacher-forced logits for exactly the token sequence stored in nibble.nlog, written
//       as NLOG v1. With --prompt-file, also checks that llama.cpp tokenizes the prompt to
//       the same ids nibble recorded.
//   llama_cpp_dump MODEL --tokenize-fixture IN.txt OUT.tsv
//       One escaped string per input line -> "escaped<TAB>ids" (BOS added).

#include <llama.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Nlog {
  std::uint32_t vocab = 0, prompt_length = 0;
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
};

bool read_nlog(const std::string &path, Nlog &out) {
  std::ifstream file(path, std::ios::binary);
  char magic[4];
  std::uint32_t header[4];
  if (!file.read(magic, 4) || std::memcmp(magic, "NLOG", 4) != 0) return false;
  if (!file.read(reinterpret_cast<char *>(header), sizeof(header)) || header[0] != 1) return false;
  out.vocab = header[1];
  out.prompt_length = header[3];
  out.tokens.resize(header[2]);
  return static_cast<bool>(file.read(reinterpret_cast<char *>(out.tokens.data()), header[2] * 4));
}

bool write_nlog(const std::string &path, const Nlog &n) {
  std::ofstream file(path, std::ios::binary);
  const std::uint32_t header[4] = {1, n.vocab, static_cast<std::uint32_t>(n.tokens.size()), n.prompt_length};
  file.write("NLOG", 4);
  file.write(reinterpret_cast<const char *>(header), sizeof(header));
  file.write(reinterpret_cast<const char *>(n.tokens.data()), static_cast<std::streamsize>(n.tokens.size() * 4));
  file.write(reinterpret_cast<const char *>(n.logits.data()), static_cast<std::streamsize>(n.logits.size() * 4));
  return static_cast<bool>(file);
}

std::string unescape(const std::string &text) {
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size()) {
      const char c = text[++i];
      out += c == 'n' ? '\n' : c == 't' ? '\t' : c;
    } else {
      out += text[i];
    }
  }
  return out;
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text) {
  std::vector<llama_token> tokens(text.size() + 8);
  const int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                               static_cast<int32_t>(tokens.size()), /*add_special=*/true, /*parse_special=*/false);
  tokens.resize(n < 0 ? 0 : static_cast<std::size_t>(n));
  return tokens;
}

std::string option(int argc, char **argv, const char *name, const char *fallback = "") {
  for (int i = 2; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return fallback;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: see header comment of tools/reference/llama_cpp_dump.cpp\n");
    return 2;
  }
  llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
  llama_backend_init();
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  llama_model *model = llama_model_load_from_file(argv[1], model_params);
  if (model == nullptr) {
    std::fprintf(stderr, "llama.cpp could not load %s\n", argv[1]);
    return 1;
  }
  const llama_vocab *vocab = llama_model_get_vocab(model);

  if (const std::string fixture = option(argc, argv, "--tokenize-fixture"); !fixture.empty()) {
    std::ifstream in(fixture);
    std::ofstream out(argv[argc - 1]);
    for (std::string line; std::getline(in, line);) {
      if (line.empty()) continue;
      out << line << '\t';
      const auto tokens = tokenize(vocab, unescape(line));
      for (std::size_t i = 0; i < tokens.size(); ++i) out << (i ? " " : "") << tokens[i];
      out << '\n';
    }
    llama_model_free(model);
    return 0;
  }

  Nlog nlog;
  if (!read_nlog(option(argc, argv, "--tokens-from"), nlog)) {
    std::fprintf(stderr, "cannot read --tokens-from NLOG file\n");
    return 1;
  }
  if (const std::string prompt_file = option(argc, argv, "--prompt-file"); !prompt_file.empty()) {
    std::ifstream file(prompt_file, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    const auto ids = tokenize(vocab, text.str());
    const std::vector<llama_token> recorded(nlog.tokens.begin(), nlog.tokens.begin() + nlog.prompt_length);
    std::fprintf(stderr, "tokenizer: llama.cpp %zu ids, nibble %u ids -> %s\n", ids.size(), nlog.prompt_length,
                 ids == recorded ? "identical" : "DIFFERENT");
    if (ids != recorded) return 1;
  }

  const auto n = static_cast<std::int32_t>(nlog.tokens.size());
  const int threads = std::stoi(option(argc, argv, "--threads", "8"));
  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = 2048;
  ctx_params.n_batch = ctx_params.n_ubatch = static_cast<uint32_t>(n);
  ctx_params.n_threads = ctx_params.n_threads_batch = threads;
  const std::string flash = option(argc, argv, "--flash-attn", "auto");
  ctx_params.flash_attn_type = flash == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                               : flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                : LLAMA_FLASH_ATTN_TYPE_AUTO;
  llama_context *ctx = llama_init_from_model(model, ctx_params);

  llama_batch batch = llama_batch_init(n, 0, 1);
  for (std::int32_t i = 0; i < n; ++i) {
    batch.token[i] = nlog.tokens[static_cast<std::size_t>(i)];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = 1;
  }
  batch.n_tokens = n;
  if (llama_decode(ctx, batch) != 0) {
    std::fprintf(stderr, "llama_decode failed\n");
    return 1;
  }
  const auto vocab_size = static_cast<std::uint32_t>(llama_vocab_n_tokens(vocab));
  if (vocab_size != nlog.vocab) {
    std::fprintf(stderr, "vocabulary size differs: %u vs %u\n", vocab_size, nlog.vocab);
    return 1;
  }
  for (std::int32_t i = 0; i < n; ++i) {
    const float *row = llama_get_logits_ith(ctx, i);
    nlog.logits.insert(nlog.logits.end(), row, row + vocab_size);
  }
  const bool ok = write_nlog(option(argc, argv, "--output"), nlog);
  std::fprintf(stderr, "wrote %d positions from llama.cpp\n", n);
  llama_batch_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  return ok ? 0 : 1;
}
