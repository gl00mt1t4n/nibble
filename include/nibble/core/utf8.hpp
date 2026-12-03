#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace nibble {

// Length of the UTF-8 sequence starting with `lead`, or 0 if `lead` cannot start one.
[[nodiscard]] std::size_t utf8_sequence_length(unsigned char lead) noexcept;

// Strict validation: no overlongs, surrogates, or code points above U+10FFFF.
[[nodiscard]] bool is_valid_utf8(std::string_view text) noexcept;

void append_utf8(std::string &out, char32_t code_point);

}  // namespace nibble
