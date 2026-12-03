#include "nibble/app/cli.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "nibble/core/timing.hpp"
#include "nibble/kernels/dispatch.hpp"
#include "nibble/model/model.hpp"
#include "nibble/runtime/generator.hpp"
#include "nibble/runtime/session.hpp"

namespace nibble {

namespace {

constexpr const char *kUsage = R"(usage: nibble-cli COMMAND MODEL.gguf [options]

commands:
  inspect      [--kernel auto|scalar|avx2]
  tokenize     --text TEXT [--no-bos] [--eos]
  generate     --prompt TEXT | --prompt-file FILE  [--max-tokens N] [--threads N]
               [--kernel K] [--greedy | --temperature F --top-p F --seed N]
  dump-logits  --prompt TEXT | --prompt-file FILE  --output FILE [--tokens N]
               [--threads N] [--kernel K]
  benchmark    --prompt TEXT | --prompt-file FILE  [--decode-tokens N] [--repeat N]
               [--threads N] [--kernel K]
)";

const std::set<std::string> kFlags = {"--no-bos", "--eos", "--greedy"};

struct Arguments {
  std::string command;
  std::string model;
  std::map<std::string, std::string> options;
  std::set<std::string> flags;

  [[nodiscard]] bool has(const std::string &name) const { return options.contains(name) || flags.contains(name); }
};

Result<Arguments> parse_arguments(int argc, char **argv) {
  if (argc < 3) return Status{StatusCode::invalid_argument, "expected a command and a model path"};
  Arguments args{argv[1], argv[2], {}, {}};
  for (int i = 3; i < argc; ++i) {
    const std::string name = argv[i];
    if (kFlags.contains(name)) {
      args.flags.insert(name);
    } else if (name.starts_with("--") && i + 1 < argc) {
      args.options[name] = argv[++i];
    } else {
      return Status{StatusCode::invalid_argument, "unexpected argument '" + name + "'"};
    }
  }
  return args;
}

template <typename T>
Result<T> number_option(const Arguments &args, const std::string &name, T fallback) {
  const auto it = args.options.find(name);
  if (it == args.options.end()) return fallback;
  T value{};
  const std::string &text = it->second;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    return Status{StatusCode::invalid_argument, name + " expects a number, got '" + text + "'"};
  }
  return value;
}

Result<std::string> prompt_text(const Arguments &args) {
  if (const auto it = args.options.find("--prompt"); it != args.options.end()) return it->second;
  const auto it = args.options.find("--prompt-file");
  if (it == args.options.end()) return Status{StatusCode::invalid_argument, "--prompt or --prompt-file is required"};
  std::ifstream file(it->second, std::ios::binary);
  if (!file) return Status{StatusCode::io_error, "cannot read prompt file '" + it->second + "'"};
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

Result<SessionOptions> session_options(const Arguments &args) {
  SessionOptions options;
  NIBBLE_ASSIGN_OR_RETURN(options.threads, number_option<ThreadCount>(args, "--threads", 0));
  if (const auto it = args.options.find("--kernel"); it != args.options.end()) {
    NIBBLE_ASSIGN_OR_RETURN(options.kernel, parse_kernel_kind(it->second));
  }
  return options;
}

void print_pieces(const Tokenizer &tokenizer, TokenId token) {
  const Result<std::string> piece = tokenizer.piece(token);
  if (piece.has_value()) std::fwrite(piece.value().data(), 1, piece.value().size(), stdout);
}

Status inspect(const Arguments &args, const Model &model) {
  const LlamaConfig &c = model.config();
  const CpuFeatures cpu = detect_cpu_features();
  KernelKind requested = KernelKind::auto_select;
  if (const auto it = args.options.find("--kernel"); it != args.options.end()) {
    NIBBLE_ASSIGN_OR_RETURN(requested, parse_kernel_kind(it->second));
  }
  NIBBLE_ASSIGN_OR_RETURN(const SelectedKernel kernel, select_kernel(requested));

  std::size_t by_type[3] = {0, 0, 0};
  for (const GgufTensorInfo &tensor : model.document().tensors) ++by_type[static_cast<int>(tensor.type)];

  std::printf("gguf version         %u (alignment %u)\n", model.document().version, model.document().alignment);
  std::printf("architecture         llama\n");
  std::printf("vocab / context      %u / %u\n", c.vocab_size, c.context_length);
  std::printf("embedding / ffn      %u / %u\n", c.embedding_length, c.feed_forward_length);
  std::printf("layers               %u\n", c.block_count);
  std::printf("heads / kv heads     %u / %u (head dim %u, rope dim %u, theta %.0f)\n", c.attention_heads,
              c.key_value_heads, c.head_dimension, c.rope_dimension, static_cast<double>(c.rope_theta));
  std::printf("rms epsilon          %g\n", static_cast<double>(c.rms_norm_epsilon));
  std::printf("tied embeddings      %s\n", c.tie_word_embeddings ? "yes" : "no");
  std::printf("tensors              %zu (F32 %zu, F16 %zu, Q4_0 %zu)\n", model.document().tensors.size(), by_type[0],
              by_type[1], by_type[2]);
  std::printf("tensor bytes         %.1f MiB\n", static_cast<double>(model.tensor_bytes()) / (1 << 20));
  std::printf("bytes read per token %.1f MiB\n", static_cast<double>(model.weight_bytes_per_token()) / (1 << 20));
  std::printf("tokenizer            llama (bos %u, eos %u, add_bos %s)\n", c.bos_token, c.eos_token,
              model.tokenizer().vocabulary().add_bos ? "yes" : "no");
  std::printf("cpu                  avx2 %d, fma %d, f16c %d, avx-vnni %d\n", cpu.avx2, cpu.fma, cpu.f16c,
              cpu.avx_vnni);
  std::printf("kernel               %s\n", std::string(kernel_name(kernel.kind)).c_str());
  return {};
}

Status tokenize(const Arguments &args, const Model &model) {
  const auto it = args.options.find("--text");
  if (it == args.options.end()) return {StatusCode::invalid_argument, "--text is required"};
  EncodeOptions options;
  if (args.has("--no-bos")) options.add_bos = false;
  if (args.has("--eos")) options.add_eos = true;
  NIBBLE_ASSIGN_OR_RETURN(const std::vector<TokenId> tokens, model.tokenizer().encode(it->second, options));
  for (std::size_t i = 0; i < tokens.size(); ++i) std::printf(i == 0 ? "%u" : " %u", tokens[i]);
  std::printf("\n");
  NIBBLE_ASSIGN_OR_RETURN(const std::string text, model.tokenizer().decode(tokens));
  std::printf("%s\n", text.c_str());
  return {};
}

Status generate_command(const Arguments &args, const Model &model) {
  NIBBLE_ASSIGN_OR_RETURN(const std::string prompt, prompt_text(args));
  NIBBLE_ASSIGN_OR_RETURN(const SessionOptions options, session_options(args));
  GenerationConfig config;
  NIBBLE_ASSIGN_OR_RETURN(config.max_new_tokens, number_option<std::uint32_t>(args, "--max-tokens", 128));
  config.sampling.greedy = args.has("--greedy") || !(args.has("--temperature") || args.has("--top-p"));
  NIBBLE_ASSIGN_OR_RETURN(config.sampling.temperature, number_option<float>(args, "--temperature", 0.8f));
  NIBBLE_ASSIGN_OR_RETURN(config.sampling.top_p, number_option<float>(args, "--top-p", 0.95f));
  NIBBLE_ASSIGN_OR_RETURN(config.sampling.seed, number_option<std::uint64_t>(args, "--seed", 0));

  NIBBLE_ASSIGN_OR_RETURN(const std::vector<TokenId> tokens, model.tokenizer().encode(prompt));
  NIBBLE_ASSIGN_OR_RETURN(Session session, Session::create(model, options));

  std::fwrite(prompt.data(), 1, prompt.size(), stdout);
  std::fflush(stdout);
  NIBBLE_ASSIGN_OR_RETURN(const GenerationStats stats,
                          generate(session, tokens, config, [&](TokenId token) {
                            print_pieces(model.tokenizer(), token);
                            std::fflush(stdout);
                            return true;
                          }));
  std::printf("\n");
  std::fflush(stdout);
  std::fprintf(stderr, "[%u prompt tokens: %.2f tok/s | %u generated: %.2f tok/s | kernel %s, %u threads]\n",
               stats.prompt_tokens, stats.prompt_tokens / stats.prefill_seconds, stats.generated_tokens,
               stats.decode_seconds > 0 ? stats.decode_evaluations / stats.decode_seconds : 0.0,
               std::string(kernel_name(session.kernel())).c_str(), session.threads());
  return {};
}

// NLOG v1, little-endian: "NLOG" u32 version u32 vocab u32 count u32 prompt_len
//                         u32 tokens[count] f32 logits[count][vocab]
// logits[i] is the model's prediction after reading tokens[0..i].
Status dump_logits(const Arguments &args, const Model &model) {
  const auto output = args.options.find("--output");
  if (output == args.options.end()) return {StatusCode::invalid_argument, "--output is required"};
  NIBBLE_ASSIGN_OR_RETURN(const std::string prompt, prompt_text(args));
  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t extra, number_option<std::uint32_t>(args, "--tokens", 4));
  NIBBLE_ASSIGN_OR_RETURN(const SessionOptions options, session_options(args));

  const Dimension vocab = model.config().vocab_size;
  NIBBLE_ASSIGN_OR_RETURN(std::vector<TokenId> tokens, model.tokenizer().encode(prompt));
  const auto prompt_length = static_cast<std::uint32_t>(tokens.size());
  NIBBLE_ASSIGN_OR_RETURN(Session session, Session::create(model, options));

  std::vector<float> logits;
  logits.reserve(std::size_t{prompt_length + extra} * vocab);
  for (std::size_t i = 0; i < tokens.size(); ++i) {  // greedy continuation grows `tokens`
    logits.resize(logits.size() + vocab);
    NIBBLE_RETURN_IF_ERROR(session.evaluate(tokens[i], FloatSpan(logits).last(vocab)));
    if (i + 1 == tokens.size() && tokens.size() < std::size_t{prompt_length} + extra) {
      tokens.push_back(argmax(ConstFloatSpan(logits).last(vocab)));
    }
  }

  std::FILE *file = std::fopen(output->second.c_str(), "wb");
  if (file == nullptr) return {StatusCode::io_error, "cannot write '" + output->second + "'"};
  const std::uint32_t header[] = {1, vocab, static_cast<std::uint32_t>(tokens.size()), prompt_length};
  bool ok = std::fwrite("NLOG", 1, 4, file) == 4;
  ok = ok && std::fwrite(header, sizeof(header), 1, file) == 1;
  ok = ok && std::fwrite(tokens.data(), sizeof(TokenId), tokens.size(), file) == tokens.size();
  ok = ok && std::fwrite(logits.data(), sizeof(float), logits.size(), file) == logits.size();
  ok = (std::fclose(file) == 0) && ok;
  if (!ok) return {StatusCode::io_error, "short write to '" + output->second + "'"};
  std::fprintf(stderr, "wrote %zu positions (%u prompt) x %u logits, kernel %s, %u threads\n", tokens.size(),
               prompt_length, vocab, std::string(kernel_name(session.kernel())).c_str(), session.threads());
  return {};
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

// Prefill and decode are timed separately: they stress the machine differently, and
// llama.cpp batches prefill while nibble feeds prompt tokens one at a time.
Status benchmark(const Arguments &args, const Model &model) {
  NIBBLE_ASSIGN_OR_RETURN(const std::string prompt, prompt_text(args));
  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t decode_tokens, number_option<std::uint32_t>(args, "--decode-tokens", 64));
  NIBBLE_ASSIGN_OR_RETURN(const std::uint32_t repeat, number_option<std::uint32_t>(args, "--repeat", 3));
  NIBBLE_ASSIGN_OR_RETURN(const SessionOptions options, session_options(args));
  if (decode_tokens == 0 || repeat == 0) return {StatusCode::invalid_argument, "--decode-tokens and --repeat must be positive"};

  NIBBLE_ASSIGN_OR_RETURN(const std::vector<TokenId> tokens, model.tokenizer().encode(prompt));
  NIBBLE_ASSIGN_OR_RETURN(Session session, Session::create(model, options));
  if (tokens.size() + decode_tokens > session.context_length()) {
    return {StatusCode::capacity_exceeded, "prompt plus decode tokens exceed the context length"};
  }

  std::vector<float> logits(model.config().vocab_size);
  std::vector<double> prefill_rates, decode_rates;
  for (std::uint32_t run = 0; run <= repeat; ++run) {  // run 0 warms page cache and threads
    session.reset();
    Stopwatch clock;
    NIBBLE_RETURN_IF_ERROR(prefill(session, tokens, logits));
    const double prefill_seconds = clock.elapsed_seconds();
    clock.restart();
    for (std::uint32_t i = 0; i < decode_tokens; ++i) NIBBLE_RETURN_IF_ERROR(session.evaluate(argmax(logits), logits));
    const double decode_seconds = clock.elapsed_seconds();
    if (run == 0) continue;
    prefill_rates.push_back(static_cast<double>(tokens.size()) / prefill_seconds);
    decode_rates.push_back(decode_tokens / decode_seconds);
  }

  const double prefill_rate = median(prefill_rates);
  const double decode_rate = median(decode_rates);
  const double bytes = static_cast<double>(model.weight_bytes_per_token());
  const std::string kernel(kernel_name(session.kernel()));
  std::fprintf(stderr, "prefill  %4zu tokens  %8.2f tok/s\n", tokens.size(), prefill_rate);
  std::fprintf(stderr, "decode   %4u tokens  %8.2f tok/s  (%.1f GB/s effective weight traffic)\n", decode_tokens,
               decode_rate, decode_rate * bytes / 1e9);
  std::printf(
      "{\"engine\":\"nibble\",\"kernel\":\"%s\",\"threads\":%u,\"prompt_tokens\":%zu,\"decode_tokens\":%u,"
      "\"repeat\":%u,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,\"weight_bytes_per_token\":%.0f,"
      "\"effective_decode_gb_s\":%.3f}\n",
      kernel.c_str(), session.threads(), tokens.size(), decode_tokens, repeat, prefill_rate, decode_rate, bytes,
      decode_rate * bytes / 1e9);
  return {};
}

}  // namespace

int run_cli(int argc, char **argv) {
  const Result<Arguments> parsed = parse_arguments(argc, argv);
  if (!parsed.has_value()) {
    std::fprintf(stderr, "%s\n%s", parsed.error().to_string().c_str(), kUsage);
    return 2;
  }
  const Arguments &args = parsed.value();
  using Command = Status (*)(const Arguments &, const Model &);
  const std::map<std::string, Command> commands = {{"inspect", &inspect},
                                                   {"tokenize", &tokenize},
                                                   {"generate", &generate_command},
                                                   {"dump-logits", &dump_logits},
                                                   {"benchmark", &benchmark}};
  const auto command = commands.find(args.command);
  if (command == commands.end()) {
    std::fprintf(stderr, "unknown command '%s'\n%s", args.command.c_str(), kUsage);
    return 2;
  }

  Result<Model> model = Model::load(args.model);
  if (!model.has_value()) {
    std::fprintf(stderr, "error: %s\n", model.error().to_string().c_str());
    return 1;
  }
  const Status status = command->second(args, model.value());
  if (!status.is_ok()) {
    std::fprintf(stderr, "error: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}

}  // namespace nibble
