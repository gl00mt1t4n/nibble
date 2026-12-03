#include <cmath>

#include "check.hpp"
#include "fixtures.hpp"
#include "nibble/runtime/generator.hpp"

using namespace nibble;
using namespace nibble::test;

namespace {

struct TinyModel {
  explicit TinyModel(std::uint32_t ggml_type) {
    const auto path = write_tiny_model("runtime-" + std::to_string(ggml_type) + ".gguf", {.ggml_type = ggml_type});
    auto loaded = Model::load(path);
    std::filesystem::remove(path);
    REQUIRE_OK(loaded);
    model = std::make_unique<Model>(std::move(loaded).value());
  }
  Session session(SessionOptions options = {.threads = 2, .kernel = KernelKind::scalar}) const {
    auto created = Session::create(*model, options);
    REQUIRE_OK(created);
    return std::move(created).value();
  }
  std::unique_ptr<Model> model;
};

std::vector<TokenId> greedy_run(Session &session, const std::vector<TokenId> &prompt, std::uint32_t count) {
  GenerationConfig config;
  config.max_new_tokens = count;
  config.stop_at_eos = false;
  std::vector<TokenId> out;
  const auto stats = generate(session, prompt, config, [&](TokenId t) {
    out.push_back(t);
    return true;
  });
  REQUIRE_OK(stats);
  CHECK(stats.value().generated_tokens == count);
  return out;
}

}  // namespace

NIBBLE_TEST(greedy_generation_is_deterministic_and_reset_restarts) {
  const TinyModel tiny(2);
  Session session = tiny.session();
  const std::vector<TokenId> prompt = {1, 260, 261};
  const auto first = greedy_run(session, prompt, 6);
  CHECK(session.position() == prompt.size() + 5);  // the last sampled token is not fed back
  session.reset();
  CHECK(greedy_run(session, prompt, 6) == first);
  Session fresh = tiny.session({.threads = 1, .kernel = KernelKind::scalar});
  CHECK(greedy_run(fresh, prompt, 6) == first);
}

NIBBLE_TEST(thread_count_does_not_change_logits) {
  const TinyModel tiny(2);
  Session one = tiny.session({.threads = 1, .kernel = KernelKind::scalar});
  Session many = tiny.session({.threads = 5, .kernel = KernelKind::scalar});
  std::vector<float> a(tiny.model->config().vocab_size), b(a.size());
  for (const TokenId token : {1u, 260u, 261u, 259u}) {
    REQUIRE_OK(one.evaluate(token, a));
    REQUIRE_OK(many.evaluate(token, b));
    CHECK(a == b);  // each row is computed by exactly one thread: bitwise equal
  }
}

NIBBLE_TEST(avx2_session_agrees_with_scalar) {
  if (!select_kernel(KernelKind::avx2).has_value()) throw Skipped{"AVX2 kernels unavailable"};
  const TinyModel tiny(2);
  Session scalar = tiny.session({.threads = 2, .kernel = KernelKind::scalar});
  Session avx2 = tiny.session({.threads = 2, .kernel = KernelKind::avx2});
  std::vector<float> a(tiny.model->config().vocab_size), b(a.size());
  for (const TokenId token : {1u, 260u, 261u, 259u, 100u}) {
    REQUIRE_OK(scalar.evaluate(token, a));
    REQUIRE_OK(avx2.evaluate(token, b));
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    CHECK_NEAR(worst, 0.0, 2e-4);
    CHECK(argmax(a) == argmax(b));
  }
}

NIBBLE_TEST(generation_rejects_invalid_requests) {
  const TinyModel tiny(0);
  Session session = tiny.session();
  const auto sink = [](TokenId) { return true; };
  GenerationConfig config;
  config.max_new_tokens = 0;
  CHECK_CODE(generate(session, std::vector<TokenId>{1}, config, sink), StatusCode::invalid_argument);
  config.max_new_tokens = 4;
  CHECK_CODE(generate(session, std::vector<TokenId>{}, config, sink), StatusCode::invalid_argument);
  config.sampling = {.greedy = false, .temperature = 0.0f, .top_p = 0.9f, .seed = 1};
  CHECK_CODE(generate(session, std::vector<TokenId>{1}, config, sink), StatusCode::invalid_argument);
  config.sampling = {.greedy = false, .temperature = 1.0f, .top_p = 1.5f, .seed = 1};
  CHECK_CODE(generate(session, std::vector<TokenId>{1}, config, sink), StatusCode::invalid_argument);
  CHECK(session.position() == 0);  // rejected before any work

  // Context is 16: 10 prompt tokens + 8 new needs 17 positions.
  config.sampling = {};
  config.max_new_tokens = 8;
  CHECK_CODE(generate(session, std::vector<TokenId>(10, 260), config, sink), StatusCode::capacity_exceeded);
  config.max_new_tokens = 7;
  CHECK(generate(session, std::vector<TokenId>(10, 260), config, sink).has_value());

  std::vector<float> logits(tiny.model->config().vocab_size);
  CHECK_CODE(session.evaluate(999999, logits), StatusCode::invalid_argument);
  CHECK_CODE(Session::create(*tiny.model, {.context_length = 17}), StatusCode::capacity_exceeded);
}

NIBBLE_TEST(context_overflow_is_an_error_not_a_wraparound) {
  const TinyModel tiny(0);
  Session session = tiny.session();
  std::vector<float> logits(tiny.model->config().vocab_size);
  for (int i = 0; i < 16; ++i) REQUIRE_OK(session.evaluate(260, logits));
  CHECK_CODE(session.evaluate(260, logits), StatusCode::capacity_exceeded);
  CHECK(session.position() == 16);
}

NIBBLE_TEST(sampling_respects_seed_and_nucleus) {
  std::vector<float> logits = {0.0f, 10.0f, 9.0f, -5.0f};
  auto a = Sampler::create({.greedy = false, .temperature = 1.0f, .top_p = 0.99f, .seed = 42}, 4).value();
  auto b = Sampler::create({.greedy = false, .temperature = 1.0f, .top_p = 0.99f, .seed = 42}, 4).value();
  bool same = true, only_top_two = true;
  for (int i = 0; i < 200; ++i) {
    const TokenId x = a.sample(logits), y = b.sample(logits);
    same = same && x == y;
    only_top_two = only_top_two && (x == 1 || x == 2);  // tokens 0 and 3 are outside 99% mass
  }
  CHECK(same);
  CHECK(only_top_two);
  CHECK(argmax(std::vector<float>{1.0f, 3.0f, 3.0f}) == 1);  // ties -> lowest id
}
