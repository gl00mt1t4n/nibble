#pragma once

#include "nibble/kernels/matvec.hpp"
#include "nibble/runtime/thread_pool.hpp"

namespace nibble {

// output = weights * input, with output rows split across the pool.
void linear(ThreadPool &pool, MatVecFunction matvec, const LinearView &weights, ConstFloatSpan input,
            FloatSpan output) noexcept;

}  // namespace nibble
