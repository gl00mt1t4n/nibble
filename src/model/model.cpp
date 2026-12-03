#include "nibble/model/model.hpp"

#include <cstring>
#include <limits>

#include "nibble/core/half.hpp"
#include "nibble/format/gguf_reader.hpp"

namespace nibble {

namespace {

Status unsupported(std::string message) { return {StatusCode::unsupported, std::move(message)}; }
Status corrupt(std::string message) { return {StatusCode::corrupt_format, std::move(message)}; }

Result<Dimension> read_dimension(const GgufDocument &doc, std::string_view key) {
  NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t value, find_u64(doc, key));
  if (value == 0 || value > std::numeric_limits<Dimension>::max()) {
    return corrupt("metadata '" + std::string(key) + "' = " + std::to_string(value) + " is not a valid dimension");
  }
  return static_cast<Dimension>(value);
}

Result<TokenId> read_token_id(const GgufDocument &doc, std::string_view key, Dimension vocab_size) {
  NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t value, find_u64(doc, key));
  if (value >= vocab_size) return corrupt("metadata '" + std::string(key) + "' is outside the vocabulary");
  return static_cast<TokenId>(value);
}

Result<LlamaConfig> read_config(const GgufDocument &doc, Dimension vocab_size) {
  NIBBLE_ASSIGN_OR_RETURN(const std::string architecture, find_string(doc, "general.architecture"));
  if (architecture != "llama") return unsupported("architecture '" + architecture + "'; nibble runs 'llama'");

  if (has_key(doc, "llama.rope.scaling.type")) {
    NIBBLE_ASSIGN_OR_RETURN(const std::string scaling, find_string(doc, "llama.rope.scaling.type"));
    if (scaling != "none") return unsupported("RoPE scaling '" + scaling + "'");
  }

  LlamaConfig config;
  config.vocab_size = vocab_size;
  NIBBLE_ASSIGN_OR_RETURN(config.context_length, read_dimension(doc, "llama.context_length"));
  NIBBLE_ASSIGN_OR_RETURN(config.embedding_length, read_dimension(doc, "llama.embedding_length"));
  NIBBLE_ASSIGN_OR_RETURN(config.block_count, read_dimension(doc, "llama.block_count"));
  NIBBLE_ASSIGN_OR_RETURN(config.feed_forward_length, read_dimension(doc, "llama.feed_forward_length"));
  NIBBLE_ASSIGN_OR_RETURN(config.rope_dimension, read_dimension(doc, "llama.rope.dimension_count"));
  NIBBLE_ASSIGN_OR_RETURN(config.attention_heads, read_dimension(doc, "llama.attention.head_count"));
  NIBBLE_ASSIGN_OR_RETURN(config.rms_norm_epsilon, find_f32(doc, "llama.attention.layer_norm_rms_epsilon"));

  config.key_value_heads = config.attention_heads;
  if (has_key(doc, "llama.attention.head_count_kv")) {
    NIBBLE_ASSIGN_OR_RETURN(config.key_value_heads, read_dimension(doc, "llama.attention.head_count_kv"));
  }
  if (has_key(doc, "llama.rope.freq_base")) {
    NIBBLE_ASSIGN_OR_RETURN(config.rope_theta, find_f32(doc, "llama.rope.freq_base"));
  }
  if (has_key(doc, "llama.vocab_size")) {
    NIBBLE_ASSIGN_OR_RETURN(const Dimension declared, read_dimension(doc, "llama.vocab_size"));
    if (declared != vocab_size) return corrupt("llama.vocab_size disagrees with tokenizer.ggml.tokens");
  }

  if (config.embedding_length % config.attention_heads != 0) {
    return corrupt("embedding length is not divisible by the head count");
  }
  config.head_dimension = config.embedding_length / config.attention_heads;
  for (const char *key : {"llama.attention.key_length", "llama.attention.value_length"}) {
    if (!has_key(doc, key)) continue;
    NIBBLE_ASSIGN_OR_RETURN(const Dimension length, read_dimension(doc, key));
    if (length != config.head_dimension) return unsupported(std::string(key) + " differs from embedding/heads");
  }
  if (config.attention_heads % config.key_value_heads != 0) {
    return corrupt("query heads are not a multiple of key/value heads");
  }
  if (config.rope_dimension % 2 != 0 || config.rope_dimension > config.head_dimension) {
    return corrupt("RoPE dimension must be even and at most the head dimension");
  }
  if (!(config.rms_norm_epsilon > 0.0f)) return corrupt("RMSNorm epsilon must be positive");
  if (!(config.rope_theta > 0.0f)) return corrupt("RoPE base must be positive");

  NIBBLE_ASSIGN_OR_RETURN(config.bos_token, read_token_id(doc, "tokenizer.ggml.bos_token_id", vocab_size));
  NIBBLE_ASSIGN_OR_RETURN(config.eos_token, read_token_id(doc, "tokenizer.ggml.eos_token_id", vocab_size));
  return config;
}

}  // namespace

// Turns validated GGUF tensor records into typed views; only Model::load uses it.
class ModelBinder {
 public:
  explicit ModelBinder(Model &model) : model_(model) {}

  Result<LinearView> linear(const std::string &name, Dimension in_features, Dimension out_features) {
    NIBBLE_ASSIGN_OR_RETURN(const GgufTensorInfo *info, find_tensor(model_.document_, name));
    if (info->shape.rank != 2 || info->shape.dimensions[0] != in_features ||
        info->shape.dimensions[1] != out_features) {
      return corrupt("tensor '" + name + "' has shape " + shape_text(info->shape) + ", expected [" +
                     std::to_string(in_features) + ", " + std::to_string(out_features) + "]");
    }
    return LinearView{view(*info), in_features, out_features};
  }

  Result<ConstFloatSpan> norm(const std::string &name, Dimension length) {
    NIBBLE_ASSIGN_OR_RETURN(const GgufTensorInfo *info, find_tensor(model_.document_, name));
    if (info->shape.rank != 1 || info->shape.dimensions[0] != length) {
      return corrupt("tensor '" + name + "' has shape " + shape_text(info->shape) + ", expected [" +
                     std::to_string(length) + "]");
    }
    const TensorView tensor = view(*info);
    switch (tensor.type) {
      case ElementType::F32:
        return ConstFloatSpan(reinterpret_cast<const float *>(tensor.data), length);
      case ElementType::F16: {
        std::vector<float> &converted = model_.converted_norms_.emplace_back(length);
        for (Dimension i = 0; i < length; ++i) {
          std::uint16_t half = 0;
          std::memcpy(&half, tensor.data + std::size_t{i} * 2, 2);
          converted[i] = half_to_float(half);
        }
        return ConstFloatSpan(converted);
      }
      case ElementType::Q4_0:
        break;
    }
    return unsupported("norm tensor '" + name + "' is quantized");
  }

 private:
  TensorView view(const GgufTensorInfo &info) const {
    return TensorView{model_.file_.bytes().data() + info.data_offset, info.data_bytes, info.shape, info.type};
  }

  static std::string shape_text(const TensorShape &shape) {
    std::string text = "[";
    for (std::uint32_t i = 0; i < shape.rank; ++i) {
      if (i > 0) text += ", ";
      text += std::to_string(shape.dimensions[i]);
    }
    return text + "]";
  }

  Model &model_;
};

Result<Model> Model::load(const std::filesystem::path &path) {
  NIBBLE_ASSIGN_OR_RETURN(MappedFile file, MappedFile::open(path));
  Model model(std::move(file));
  NIBBLE_ASSIGN_OR_RETURN(model.document_, GgufReader::parse(model.file_.bytes()));

  NIBBLE_ASSIGN_OR_RETURN(Vocabulary vocabulary, Vocabulary::from_gguf(model.document_));
  NIBBLE_ASSIGN_OR_RETURN(model.config_, read_config(model.document_, vocabulary.size()));
  vocabulary.bos_token = model.config_.bos_token;
  vocabulary.eos_token = model.config_.eos_token;
  NIBBLE_ASSIGN_OR_RETURN(Tokenizer tokenizer, Tokenizer::create(std::move(vocabulary)));
  model.tokenizer_ = std::make_unique<Tokenizer>(std::move(tokenizer));

  const LlamaConfig &c = model.config_;
  const Dimension query_width = c.attention_heads * c.head_dimension;
  ModelBinder bind(model);
  ModelWeights &w = model.weights_;

  NIBBLE_ASSIGN_OR_RETURN(w.token_embedding, bind.linear("token_embd.weight", c.embedding_length, c.vocab_size));
  NIBBLE_ASSIGN_OR_RETURN(w.output_norm, bind.norm("output_norm.weight", c.embedding_length));
  if (find_tensor(model.document_, "output.weight").has_value()) {
    NIBBLE_ASSIGN_OR_RETURN(w.output, bind.linear("output.weight", c.embedding_length, c.vocab_size));
  } else {
    model.config_.tie_word_embeddings = true;  // output projection reuses the embedding matrix
    w.output = w.token_embedding;
  }

  w.layers.resize(c.block_count);
  for (Dimension i = 0; i < c.block_count; ++i) {
    const std::string prefix = "blk." + std::to_string(i) + ".";
    LayerWeights &layer = w.layers[i];
    NIBBLE_ASSIGN_OR_RETURN(layer.attn_norm, bind.norm(prefix + "attn_norm.weight", c.embedding_length));
    NIBBLE_ASSIGN_OR_RETURN(layer.attn_q, bind.linear(prefix + "attn_q.weight", c.embedding_length, query_width));
    NIBBLE_ASSIGN_OR_RETURN(layer.attn_k, bind.linear(prefix + "attn_k.weight", c.embedding_length, c.key_value_width()));
    NIBBLE_ASSIGN_OR_RETURN(layer.attn_v, bind.linear(prefix + "attn_v.weight", c.embedding_length, c.key_value_width()));
    NIBBLE_ASSIGN_OR_RETURN(layer.attn_output, bind.linear(prefix + "attn_output.weight", query_width, c.embedding_length));
    NIBBLE_ASSIGN_OR_RETURN(layer.ffn_norm, bind.norm(prefix + "ffn_norm.weight", c.embedding_length));
    NIBBLE_ASSIGN_OR_RETURN(layer.ffn_gate, bind.linear(prefix + "ffn_gate.weight", c.embedding_length, c.feed_forward_length));
    NIBBLE_ASSIGN_OR_RETURN(layer.ffn_up, bind.linear(prefix + "ffn_up.weight", c.embedding_length, c.feed_forward_length));
    NIBBLE_ASSIGN_OR_RETURN(layer.ffn_down, bind.linear(prefix + "ffn_down.weight", c.feed_forward_length, c.embedding_length));
  }
  return model;
}

ByteCount Model::weight_bytes_per_token() const noexcept {
  const auto row_bytes = [](const LinearView &view) { return view.tensor.bytes / view.out_features; };
  ByteCount total = row_bytes(weights_.token_embedding) + weights_.output.tensor.bytes;
  total += weights_.output_norm.size_bytes();
  for (const LayerWeights &layer : weights_.layers) {
    for (const LinearView *view : {&layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_output, &layer.ffn_gate,
                                   &layer.ffn_up, &layer.ffn_down}) {
      total += view->tensor.bytes;
    }
    total += layer.attn_norm.size_bytes() + layer.ffn_norm.size_bytes();
  }
  return total;
}

ByteCount Model::tensor_bytes() const noexcept {
  ByteCount total = 0;
  for (const GgufTensorInfo &info : document_.tensors) total += info.data_bytes;
  return total;
}

}  // namespace nibble
