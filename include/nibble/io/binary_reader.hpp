#pragma once

// Bounds-checked little-endian cursor over untrusted bytes.

#include <bit>
#include <cstring>
#include <string>
#include <type_traits>

#include "nibble/core/result.hpp"
#include "nibble/core/types.hpp"

namespace nibble {

static_assert(std::endian::native == std::endian::little, "nibble reads little-endian files natively");

class BinaryReader {
 public:
  explicit BinaryReader(ConstBytes bytes) noexcept : bytes_(bytes) {}

  template <typename T>
    requires std::is_arithmetic_v<T>
  [[nodiscard]] Result<T> read() {
    NIBBLE_ASSIGN_OR_RETURN(ConstBytes raw, read_bytes(sizeof(T)));
    T value;
    std::memcpy(&value, raw.data(), sizeof(T));
    return value;
  }

  // GGUF string: u64 byte length followed by that many (non-terminated) bytes.
  [[nodiscard]] Result<std::string> read_string();
  [[nodiscard]] Result<ConstBytes> read_bytes(std::uint64_t count);

  [[nodiscard]] ByteOffset offset() const noexcept { return offset_; }
  [[nodiscard]] ByteCount remaining() const noexcept { return bytes_.size() - offset_; }

 private:
  ConstBytes bytes_;
  ByteOffset offset_ = 0;
};

}  // namespace nibble
