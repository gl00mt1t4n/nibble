#pragma once

#include "nibble/kernels/matvec.hpp"

namespace nibble {

#if defined(NIBBLE_HAVE_AVX2)
// AVX2 + FMA + F16C. Call only after dispatch confirmed the CPU supports all three.
void matvec_avx2(const LinearView &weights, ConstFloatSpan input, FloatSpan output, RowRange rows) noexcept;
#endif

}  // namespace nibble
