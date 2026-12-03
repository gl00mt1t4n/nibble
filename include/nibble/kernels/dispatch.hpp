#pragma once

#include <string_view>

#include "nibble/core/result.hpp"
#include "nibble/kernels/matvec.hpp"

namespace nibble {

enum class KernelKind { auto_select, scalar, avx2 };

struct CpuFeatures {
  bool avx2 = false;
  bool fma = false;
  bool f16c = false;
  bool avx_vnni = false;  // reported only; no kernel uses it yet
};

[[nodiscard]] CpuFeatures detect_cpu_features() noexcept;
[[nodiscard]] bool avx2_kernels_compiled() noexcept;
[[nodiscard]] std::string_view kernel_name(KernelKind kind) noexcept;
[[nodiscard]] Result<KernelKind> parse_kernel_kind(std::string_view text);

struct SelectedKernel {
  KernelKind kind = KernelKind::scalar;  // never auto_select
  MatVecFunction matvec = nullptr;
};

// auto_select picks AVX2 when it is both compiled in and supported by this CPU.
// Asking for avx2 explicitly when it is not available is an error, never a silent fallback.
[[nodiscard]] Result<SelectedKernel> select_kernel(KernelKind requested);

}  // namespace nibble
