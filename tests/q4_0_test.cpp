#include <cmath>
#include <cstring>

#include "check.hpp"
#include "fixtures.hpp"
#include "nibble/kernels/avx2.hpp"
#include "nibble/kernels/dispatch.hpp"
#include "nibble/quant/q4_0.hpp"

using namespace nibble;
using namespace nibble::test;

namespace {

// Scale 0.5; low nibble of byte j = j, high nibble = 15 - j.
std::vector<std::byte> known_block() {
  std::vector<std::byte> block(18);
  const std::uint16_t half = float_to_half(0.5f);
  std::memcpy(block.data(), &half, 2);
  for (int j = 0; j < 16; ++j) block[2 + std::size_t(j)] = std::byte(static_cast<std::uint8_t>(j | ((15 - j) << 4)));
  return block;
}

LinearView view_of(const std::vector<std::uint8_t> &bytes, ElementType type, Dimension in, Dimension out) {
  TensorView tensor{reinterpret_cast<const Byte *>(bytes.data()), bytes.size(), {}, type};
  return LinearView{tensor, in, out};
}

}  // namespace

NIBBLE_TEST(q4_0_layout_low_nibbles_first_half) {
  const auto block = known_block();
  float out[32];
  q4_0_dequantize_block(block.data(), out);
  for (int j = 0; j < 16; ++j) {
    CHECK(out[j] == 0.5f * static_cast<float>(j - 8));
    CHECK(out[j + 16] == 0.5f * static_cast<float>(15 - j - 8));
  }
}

NIBBLE_TEST(q4_0_scalar_matvec_matches_hand_computation) {
  const auto block = known_block();
  std::vector<std::uint8_t> bytes(18);
  std::memcpy(bytes.data(), block.data(), 18);
  // x = position index; expected = sum_j w_j * j computed independently of the kernel.
  std::vector<float> x(32);
  double expected = 0.0;
  for (int j = 0; j < 32; ++j) {
    x[std::size_t(j)] = static_cast<float>(j);
    const int q = j < 16 ? j : 15 - (j - 16);
    expected += 0.5 * (q - 8) * j;
  }
  float y = 0.0f;
  matvec_scalar(view_of(bytes, ElementType::Q4_0, 32, 1), x, FloatSpan(&y, 1), {0, 1});
  CHECK_NEAR(y, expected, 1e-4);
}

NIBBLE_TEST(q4_0_packer_reproduces_ggml_rounding) {
  // Largest-magnitude value maps to q=0 exactly (d = max / -8), so it dequantizes exactly.
  std::vector<float> values = random_floats(32, 7, 1.0f);
  values[5] = -3.0f;
  const auto packed = quantize_q4_0(values);
  float out[32];
  q4_0_dequantize_block(reinterpret_cast<const Byte *>(packed.data()), out);
  CHECK(out[5] == -3.0f);
  for (std::size_t j = 0; j < 32; ++j) CHECK(std::fabs(out[j] - values[j]) <= 3.0f / 8.0f * 0.5f + 1e-3f);
}

NIBBLE_TEST(avx2_matches_scalar_for_every_type) {
#if defined(NIBBLE_HAVE_AVX2)
  const CpuFeatures cpu = detect_cpu_features();
  if (!(cpu.avx2 && cpu.fma && cpu.f16c)) throw Skipped{"CPU lacks AVX2/FMA/F16C"};
  constexpr Dimension in = 2048 + 32, out = 37;  // odd row count, non-power-of-two width
  const auto weights = random_floats(std::size_t{in} * out, 3, 1.0f);
  const auto x = random_floats(in, 4, 2.0f);

  std::vector<std::uint8_t> f16(weights.size() * 2);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const std::uint16_t h = float_to_half(weights[i]);
    std::memcpy(f16.data() + 2 * i, &h, 2);
  }
  const std::vector<std::pair<ElementType, std::vector<std::uint8_t>>> cases = {
      {ElementType::F32, as_bytes(weights)}, {ElementType::F16, f16}, {ElementType::Q4_0, quantize_q4_0(weights)}};
  for (const auto &[type, bytes] : cases) {
    const LinearView view = view_of(bytes, type, in, out);
    std::vector<float> scalar(out), avx2(out);
    matvec_scalar(view, x, scalar, {0, out});
    matvec_avx2(view, x, avx2, {0, out});
    for (Dimension r = 0; r < out; ++r) CHECK_NEAR(avx2[r], scalar[r], 1e-4 * (1.0 + std::fabs(scalar[r])));
  }
  // A partial row range writes only those rows.
  std::vector<float> partial(out, -7.0f);
  matvec_avx2(view_of(cases[2].second, ElementType::Q4_0, in, out), x, partial, {3, 5});
  CHECK(partial[2] == -7.0f && partial[5] == -7.0f && partial[3] != -7.0f);
#else
  throw Skipped{"built without AVX2 kernels"};
#endif
}

NIBBLE_TEST(kernel_dispatch_never_silently_falls_back) {
  const auto scalar = select_kernel(KernelKind::scalar);
  REQUIRE_OK(scalar);
  CHECK(scalar.value().kind == KernelKind::scalar);
  const CpuFeatures cpu = detect_cpu_features();
  const bool usable = avx2_kernels_compiled() && cpu.avx2 && cpu.fma && cpu.f16c;
  const auto avx2 = select_kernel(KernelKind::avx2);
  CHECK(avx2.has_value() == usable);
  const auto automatic = select_kernel(KernelKind::auto_select);
  REQUIRE_OK(automatic);
  CHECK(automatic.value().kind == (usable ? KernelKind::avx2 : KernelKind::scalar));
  CHECK_CODE(parse_kernel_kind("neon"), StatusCode::invalid_argument);
}
