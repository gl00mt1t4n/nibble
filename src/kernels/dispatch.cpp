#include "nibble/kernels/dispatch.hpp"

#include "nibble/kernels/avx2.hpp"

namespace nibble {

CpuFeatures detect_cpu_features() noexcept {
  CpuFeatures features;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  features.avx2 = __builtin_cpu_supports("avx2");
  features.fma = __builtin_cpu_supports("fma");
  features.f16c = __builtin_cpu_supports("f16c");
  features.avx_vnni = __builtin_cpu_supports("avxvnni");
#endif
  return features;
}

bool avx2_kernels_compiled() noexcept {
#if defined(NIBBLE_HAVE_AVX2)
  return true;
#else
  return false;
#endif
}

std::string_view kernel_name(KernelKind kind) noexcept {
  switch (kind) {
    case KernelKind::auto_select: return "auto";
    case KernelKind::scalar: return "scalar";
    case KernelKind::avx2: return "avx2";
  }
  return "?";
}

Result<KernelKind> parse_kernel_kind(std::string_view text) {
  if (text == "auto") return KernelKind::auto_select;
  if (text == "scalar") return KernelKind::scalar;
  if (text == "avx2") return KernelKind::avx2;
  return Status{StatusCode::invalid_argument, "unknown kernel '" + std::string(text) + "' (auto, scalar, avx2)"};
}

Result<SelectedKernel> select_kernel(KernelKind requested) {
  const CpuFeatures cpu = detect_cpu_features();
  const bool avx2_usable = avx2_kernels_compiled() && cpu.avx2 && cpu.fma && cpu.f16c;

  if (requested == KernelKind::scalar || (requested == KernelKind::auto_select && !avx2_usable)) {
    return SelectedKernel{KernelKind::scalar, &matvec_scalar};
  }
  if (!avx2_usable) {
    return Status{StatusCode::unsupported, avx2_kernels_compiled() ? "this CPU lacks AVX2/FMA/F16C"
                                                                   : "nibble was built without AVX2 kernels"};
  }
#if defined(NIBBLE_HAVE_AVX2)
  return SelectedKernel{KernelKind::avx2, &matvec_avx2};
#else
  return Status{StatusCode::internal, "unreachable"};
#endif
}

}  // namespace nibble
