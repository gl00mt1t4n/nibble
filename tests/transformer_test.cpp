#include <cmath>

#include "check.hpp"
#include "fixtures.hpp"
#include "nibble/quant/q4_0.hpp"
#include "nibble/runtime/session.hpp"
#include "nibble/transformer/rms_norm.hpp"
#include "nibble/transformer/rope.hpp"
#include "nibble/transformer/softmax.hpp"
#include "nibble/transformer/swiglu.hpp"

using namespace nibble;
using namespace nibble::test;

NIBBLE_TEST(rms_norm_known_values) {
  const std::vector<float> x = {3.0f, 4.0f}, w = {1.0f, 2.0f};
  std::vector<float> y(2);
  rms_normalize(x, w, 0.0f, y);
  const double rms = std::sqrt(12.5);
  CHECK_NEAR(y[0], 3.0 / rms, 1e-6);
  CHECK_NEAR(y[1], 8.0 / rms, 1e-6);
}

NIBBLE_TEST(rope_rotates_adjacent_pairs) {
  const RopeTable table(4, 4, 10000.0f);
  std::vector<float> head = {1.0f, 0.0f, 1.0f, 0.0f};
  apply_rope(head, 4, 0, table);
  CHECK(head == std::vector<float>({1.0f, 0.0f, 1.0f, 0.0f}));  // position 0 is identity
  apply_rope(head, 4, 3, table);
  CHECK_NEAR(head[0], std::cos(3.0), 1e-6);  // pair 0: angle = position
  CHECK_NEAR(head[1], std::sin(3.0), 1e-6);
  CHECK_NEAR(head[2], std::cos(3.0 / 100.0), 1e-6);  // pair 1: angle = position / 10000^(2/4)
  CHECK_NEAR(head[3], std::sin(3.0 / 100.0), 1e-6);
}

NIBBLE_TEST(softmax_is_stable_and_normalized) {
  std::vector<float> v = {1000.0f, 1000.0f, -1000.0f};
  softmax_inplace(v);
  CHECK_NEAR(v[0], 0.5, 1e-7);
  CHECK_NEAR(v[1], 0.5, 1e-7);
  CHECK(v[2] == 0.0f);
}

NIBBLE_TEST(silu_mul_values) {
  const std::vector<float> gate = {0.0f, 1.0f, -20.0f}, up = {5.0f, 2.0f, 3.0f};
  std::vector<float> out(3);
  silu_mul(gate, up, out);
  CHECK(out[0] == 0.0f);
  CHECK_NEAR(out[1], 2.0 / (1.0 + std::exp(-1.0)), 1e-6);
  CHECK_NEAR(out[2], 0.0, 1e-6);
}

namespace {

// Straight-line Llama forward over the whole prefix, recomputing every key and value:
// no KV cache, no thread pool, no kernels, no shared scratch. Returns logits after the last token.
std::vector<float> reference_logits(const Model &model, const std::vector<TokenId> &tokens) {
  const LlamaConfig &c = model.config();
  const ModelWeights &w = model.weights();
  const std::size_t n = tokens.size(), d = c.head_dimension;
  using Matrix = std::vector<std::vector<double>>;

  const auto dense = [](const LinearView &m) {
    Matrix rows(m.out_features, std::vector<double>(m.in_features));
    std::vector<float> row(m.in_features);
    for (Dimension r = 0; r < m.out_features; ++r) {
      dequantize_row(m, r, row);
      for (Dimension i = 0; i < m.in_features; ++i) rows[r][i] = row[i];
    }
    return rows;
  };
  const auto apply = [](const Matrix &m, const std::vector<double> &x) {
    std::vector<double> y(m.size(), 0.0);
    for (std::size_t r = 0; r < m.size(); ++r)
      for (std::size_t i = 0; i < x.size(); ++i) y[r] += m[r][i] * x[i];
    return y;
  };
  const auto norm = [&](const std::vector<double> &x, ConstFloatSpan weight) {
    double ss = 0.0;
    for (const double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + c.rms_norm_epsilon);
    std::vector<double> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * weight[i];
    return y;
  };
  const auto rope = [&](std::vector<double> &v, std::size_t pos) {
    for (std::size_t h = 0; h < v.size(); h += d)
      for (std::size_t i = 0; i < c.rope_dimension / 2; ++i) {
        const double angle = static_cast<double>(pos) * std::pow(c.rope_theta, -2.0 * double(i) / c.rope_dimension);
        const double a = v[h + 2 * i], b = v[h + 2 * i + 1];
        v[h + 2 * i] = a * std::cos(angle) - b * std::sin(angle);
        v[h + 2 * i + 1] = a * std::sin(angle) + b * std::cos(angle);
      }
  };

  const Matrix embedding = dense(w.token_embedding);
  std::vector<std::vector<double>> x(n);
  for (std::size_t t = 0; t < n; ++t) x[t] = embedding[tokens[t]];

  for (const LayerWeights &layer : w.layers) {
    const Matrix wq = dense(layer.attn_q), wk = dense(layer.attn_k), wv = dense(layer.attn_v);
    const Matrix wo = dense(layer.attn_output), wg = dense(layer.ffn_gate), wu = dense(layer.ffn_up),
                 wd = dense(layer.ffn_down);
    std::vector<std::vector<double>> q(n), k(n), v(n);
    for (std::size_t t = 0; t < n; ++t) {
      const auto h = norm(x[t], layer.attn_norm);
      q[t] = apply(wq, h), k[t] = apply(wk, h), v[t] = apply(wv, h);
      rope(q[t], t), rope(k[t], t);
    }
    for (std::size_t t = 0; t < n; ++t) {
      std::vector<double> attended(q[t].size(), 0.0);
      for (std::size_t head = 0; head < c.attention_heads; ++head) {
        const std::size_t kv = head * c.key_value_heads / c.attention_heads;  // GQA
        std::vector<double> p(t + 1);
        double max = -1e300, sum = 0.0;
        for (std::size_t s = 0; s <= t; ++s) {
          double dot = 0.0;
          for (std::size_t i = 0; i < d; ++i) dot += q[t][head * d + i] * k[s][kv * d + i];
          p[s] = dot / std::sqrt(double(d));
          max = std::max(max, p[s]);
        }
        for (double &value : p) sum += (value = std::exp(value - max));
        for (std::size_t s = 0; s <= t; ++s)
          for (std::size_t i = 0; i < d; ++i) attended[head * d + i] += p[s] / sum * v[s][kv * d + i];
      }
      const auto o = apply(wo, attended);
      for (std::size_t i = 0; i < o.size(); ++i) x[t][i] += o[i];
      const auto h = norm(x[t], layer.ffn_norm);
      auto g = apply(wg, h);
      const auto u = apply(wu, h);
      for (std::size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
      const auto down = apply(wd, g);
      for (std::size_t i = 0; i < down.size(); ++i) x[t][i] += down[i];
    }
  }
  const auto logits = apply(dense(w.output), norm(x[n - 1], w.output_norm));
  return std::vector<float>(logits.begin(), logits.end());
}

}  // namespace

NIBBLE_TEST(incremental_forward_matches_full_recompute) {
  const auto path = write_tiny_model("forward.gguf", {.ggml_type = 0, .context = 16});
  const auto model = Model::load(path);
  std::filesystem::remove(path);
  REQUIRE_OK(model);
  auto session_result = Session::create(model.value(), {.threads = 3, .kernel = KernelKind::scalar});
  REQUIRE_OK(session_result);
  Session session = std::move(session_result).value();

  const std::vector<TokenId> tokens = {1, 259, 260, 261, 72, 105, 260, 2};
  std::vector<float> logits(model.value().config().vocab_size);
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    REQUIRE_OK(session.evaluate(tokens[t], logits));
    const std::vector<TokenId> prefix(tokens.begin(), tokens.begin() + static_cast<long>(t) + 1);
    const auto expected = reference_logits(model.value(), prefix);
    double worst = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) worst = std::max(worst, double(std::fabs(logits[i] - expected[i])));
    CHECK_NEAR(worst, 0.0, 2e-4);
  }
  CHECK(session.position() == tokens.size());
}
