#pragma once

// Storage formats nibble executes, and their byte layout arithmetic.

#include <cstdint>
#include <optional>
#include <string_view>

namespace nibble {

enum class ElementType : std::uint8_t { F32, F16, Q4_0 };

// Q4_0: 32 weights share one f16 scale; 16 bytes of packed nibbles follow it.
inline constexpr std::uint32_t kQ4_0BlockElements = 32;
inline constexpr std::uint32_t kQ4_0BlockBytes = 18;

[[nodiscard]] std::string_view element_type_name(ElementType type) noexcept;

// Elements per storage block (1 for plain floats).
[[nodiscard]] std::uint32_t element_type_block_elements(ElementType type) noexcept;

// Bytes needed for `count` elements; nullopt if `count` is not block-aligned or overflows.
[[nodiscard]] std::optional<std::uint64_t> element_type_bytes(ElementType type, std::uint64_t count) noexcept;

}  // namespace nibble
