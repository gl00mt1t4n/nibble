#include <cmath>
#include <limits>

#include "check.hpp"
#include "nibble/core/checked_math.hpp"
#include "nibble/core/half.hpp"
#include "nibble/core/utf8.hpp"

using namespace nibble;

NIBBLE_TEST(checked_math_detects_overflow) {
  CHECK(checked_add(UINT64_MAX - 1, 1) == UINT64_MAX);
  CHECK(!checked_add(UINT64_MAX, 1).has_value());
  CHECK(checked_mul(1ull << 32, 1ull << 31) == (1ull << 63));
  CHECK(!checked_mul(1ull << 32, 1ull << 32).has_value());
  CHECK(align_up(33, 32) == 64);
  CHECK(align_up(64, 32) == 64);
  CHECK(!align_up(UINT64_MAX - 3, 32).has_value());
  CHECK(!align_up(5, 0).has_value());
}

NIBBLE_TEST(half_conversion_edges) {
  CHECK(half_to_float(0x3C00) == 1.0f);
  CHECK(half_to_float(0xC000) == -2.0f);
  CHECK(half_to_float(0x7BFF) == 65504.0f);                    // largest normal
  CHECK(half_to_float(0x0001) == std::ldexp(1.0f, -24));       // smallest subnormal
  CHECK(half_to_float(0x0400) == std::ldexp(1.0f, -14));       // smallest normal
  CHECK(std::isinf(half_to_float(0x7C00)));
  CHECK(std::isnan(half_to_float(0x7E00)));
  CHECK(std::signbit(half_to_float(0x8000)));
  // Round trip every finite half through f32 and back.
  bool all_round_trip = true;
  for (std::uint32_t bits = 0; bits < 0x10000; ++bits) {
    const auto half = static_cast<std::uint16_t>(bits);
    if ((half & 0x7C00) == 0x7C00) continue;
    all_round_trip = all_round_trip && float_to_half(half_to_float(half)) == half;
  }
  CHECK(all_round_trip);
  CHECK(float_to_half(1.0f + std::ldexp(1.0f, -11)) == 0x3C00);  // tie rounds to even
  CHECK(float_to_half(100000.0f) == 0x7C00);                     // overflow to inf
}

NIBBLE_TEST(utf8_validation_and_lengths) {
  CHECK(is_valid_utf8("plain ascii"));
  CHECK(is_valid_utf8("caf\xC3\xA9 \xE2\x96\x81 \xF0\x9F\x98\x80"));
  CHECK(!is_valid_utf8("\xC3"));              // truncated
  CHECK(!is_valid_utf8("\xC0\xAF"));          // overlong '/'
  CHECK(!is_valid_utf8("\xED\xA0\x80"));      // surrogate
  CHECK(!is_valid_utf8("\xF4\x90\x80\x80"));  // above U+10FFFF
  CHECK(!is_valid_utf8("\x80"));              // stray continuation
  CHECK(utf8_sequence_length(0xE2) == 3);
  CHECK(utf8_sequence_length(0xBF) == 0);
  std::string out;
  append_utf8(out, U'\u2581');
  append_utf8(out, U'\U0001F600');
  CHECK(out == "\xE2\x96\x81\xF0\x9F\x98\x80");
}

namespace {
Result<int> parse_positive(int value) {
  if (value <= 0) return Status{StatusCode::invalid_argument, "not positive"};
  return value;
}
Result<int> doubled(int value) {
  NIBBLE_ASSIGN_OR_RETURN(const int checked, parse_positive(value));
  return checked * 2;
}
}  // namespace

NIBBLE_TEST(result_propagates_errors) {
  const Result<int> good = doubled(21);
  CHECK(good.has_value() && good.value() == 42);
  const Result<int> bad = doubled(-1);
  CHECK(!bad.has_value());
  CHECK(bad.error().code() == StatusCode::invalid_argument);
  CHECK(bad.error().to_string() == "invalid_argument: not positive");
}
