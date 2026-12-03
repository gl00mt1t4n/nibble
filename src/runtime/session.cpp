#include "nibble/runtime/session.hpp"

#include <thread>

namespace nibble {

Session::Session(const Model &model, SelectedKernel kernel, ThreadCount threads, Dimension context_length)
    : model_(&model),
      kernel_(kernel),
      pool_(std::make_unique<ThreadPool>(threads)),
      cache_(model.config().block_count, model.config().key_value_heads, context_length,
             model.config().head_dimension),
      rope_(context_length, model.config().rope_dimension, model.config().rope_theta),
      buffers_(model.config(), context_length) {}

Result<Session> Session::create(const Model &model, SessionOptions options) {
  const LlamaConfig &config = model.config();
  const Dimension context = options.context_length == 0 ? config.context_length : options.context_length;
  if (context > config.context_length) {
    return Status{StatusCode::capacity_exceeded, "context length " + std::to_string(context) +
                                                     " exceeds the model's trained context " +
                                                     std::to_string(config.context_length)};
  }
  ThreadCount threads = options.threads;
  if (threads == 0) {
    // ponytail: leaves 2 CPUs free. Spinning workers on a fully occupied machine get preempted
    // and stall every matvec (measured on a 16-CPU Core Ultra 9 285H: 14 threads 64 tok/s,
    // 16 threads 12 tok/s). Topology-aware placement would do better on hybrid CPUs.
    const unsigned cpus = std::thread::hardware_concurrency();
    threads = cpus > 2 ? cpus - 2 : 1;
  }
  NIBBLE_ASSIGN_OR_RETURN(const SelectedKernel kernel, select_kernel(options.kernel));
  return Session(model, kernel, threads, context);
}

Status Session::evaluate(TokenId token, FloatSpan logits) noexcept {
  const ForwardContext context{*model_, buffers_, cache_, rope_, *pool_, kernel_.matvec};
  NIBBLE_RETURN_IF_ERROR(run_llama_token(context, token, position_, logits));
  ++position_;
  return {};
}

}  // namespace nibble
