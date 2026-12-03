#pragma once

// Overflow-checked size arithmetic for untrusted file offsets and counts.

#include <cstdint>
#include <optional>

namespace nibble {

[[nodiscard]] std::optional<std::uint64_t> checked_add(std::uint64_t a, std::uint64_t b) noexcept;
[[nodiscard]] std::optional<std::uint64_t> checked_mul(std::uint64_t a, std::uint64_t b) noexcept;
// Smallest multiple of `alignment` >= value; alignment must be nonzero.
[[nodiscard]] std::optional<std::uint64_t> align_up(std::uint64_t value, std::uint64_t alignment) noexcept;

}  // namespace nibble
