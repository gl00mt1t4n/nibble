#include "nibble/transformer/llama_forward.hpp"

#include "nibble/quant/q4_0.hpp"
#include "nibble/transformer/attention.hpp"
#include "nibble/transformer/linear.hpp"
#include "nibble/transformer/rms_norm.hpp"
#include "nibble/transformer/swiglu.hpp"

namespace nibble {

ForwardBuffers::ForwardBuffers(const LlamaConfig &c, Dimension context_length)
    : hidden(c.embedding_length),
      normed(c.embedding_length),
      query(std::size_t{c.attention_heads} * c.head_dimension),
      key(c.key_value_width()),
      value(c.key_value_width()),
      attention(query.size()),
      projected(c.embedding_length),
      gate(c.feed_forward_length),
      up(c.feed_forward_length),
      scores(std::size_t{c.attention_heads} * context_length) {}

namespace {

struct AttentionJob {
  const ForwardContext *context;
  LayerIndex layer;
  Position length;
};

// One range of query heads. Grouped-query attention: query heads h share kv head h / group.
void attend_heads(std::size_t begin, std::size_t end, void *opaque) {
  const auto &job = *static_cast<const AttentionJob *>(opaque);
  const LlamaConfig &c = job.context->model.config();
  ForwardBuffers &b = job.context->buffers;
  const Dimension group = c.query_heads_per_kv_head();
  for (std::size_t head = begin; head < end; ++head) {
    const auto kv_head = static_cast<HeadIndex>(head / group);
    attend_head(b.query.data() + head * c.head_dimension, job.context->cache.keys(job.layer, kv_head),
                job.context->cache.values(job.layer, kv_head), job.length, c.head_dimension,
                b.scores.data() + head * job.context->cache.capacity(), b.attention.data() + head * c.head_dimension);
  }
}

void add_into(FloatSpan accumulator, ConstFloatSpan addend) noexcept {
  for (std::size_t i = 0; i < accumulator.size(); ++i) accumulator[i] += addend[i];
}

}  // namespace

Status run_llama_token(const ForwardContext &context, TokenId token, Position position, FloatSpan logits) noexcept {
  const LlamaConfig &c = context.model.config();
  const ModelWeights &w = context.model.weights();
  ForwardBuffers &b = context.buffers;
  if (token >= c.vocab_size) {
    return {StatusCode::invalid_argument, "token id " + std::to_string(token) + " is outside the vocabulary"};
  }
  if (position >= context.cache.capacity() || position >= context.rope.positions()) {
    return {StatusCode::capacity_exceeded, "position " + std::to_string(position) + " exceeds the context length"};
  }
  if (logits.size() != c.vocab_size) return {StatusCode::invalid_argument, "logits buffer must hold vocab_size floats"};

  const auto run = [&](const LinearView &weights, ConstFloatSpan input, FloatSpan output) {
    linear(context.pool, context.matvec, weights, input, output);
  };

  dequantize_row(w.token_embedding, token, b.hidden);

  for (LayerIndex layer = 0; layer < c.block_count; ++layer) {
    const LayerWeights &lw = w.layers[layer];

    // Attention block: x += W_o * attention(rope(W_q n), rope(W_k n), W_v n), n = norm(x)
    rms_normalize(b.hidden, lw.attn_norm, c.rms_norm_epsilon, b.normed);
    run(lw.attn_q, b.normed, b.query);
    run(lw.attn_k, b.normed, b.key);
    run(lw.attn_v, b.normed, b.value);
    apply_rope(b.query, c.head_dimension, position, context.rope);
    apply_rope(b.key, c.head_dimension, position, context.rope);
    NIBBLE_RETURN_IF_ERROR(context.cache.write(layer, position, b.key, b.value));

    AttentionJob job{&context, layer, position + 1};
    context.pool.parallel_for(c.attention_heads, &attend_heads, &job);
    run(lw.attn_output, b.attention, b.projected);
    add_into(b.hidden, b.projected);

    // Feed-forward block: x += W_down (silu(W_gate n) * W_up n), n = norm(x)
    rms_normalize(b.hidden, lw.ffn_norm, c.rms_norm_epsilon, b.normed);
    run(lw.ffn_gate, b.normed, b.gate);
    run(lw.ffn_up, b.normed, b.up);
    silu_mul(b.gate, b.up, b.gate);
    run(lw.ffn_down, b.gate, b.projected);
    add_into(b.hidden, b.projected);
  }

  rms_normalize(b.hidden, w.output_norm, c.rms_norm_epsilon, b.normed);
  run(w.output, b.normed, logits);
  return {};
}

}  // namespace nibble
