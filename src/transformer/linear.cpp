#include "nibble/transformer/linear.hpp"

namespace nibble {

namespace {

struct LinearJob {
  MatVecFunction matvec;
  const LinearView *weights;
  ConstFloatSpan input;
  FloatSpan output;
};

void run_rows(std::size_t begin, std::size_t end, void *context) {
  const auto &job = *static_cast<const LinearJob *>(context);
  job.matvec(*job.weights, job.input, job.output, RowRange{begin, end});
}

}  // namespace

void linear(ThreadPool &pool, MatVecFunction matvec, const LinearView &weights, ConstFloatSpan input,
            FloatSpan output) noexcept {
  LinearJob job{matvec, &weights, input, output};
  pool.parallel_for(weights.out_features, &run_rows, &job);
}

}  // namespace nibble
