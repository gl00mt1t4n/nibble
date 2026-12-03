#include "nibble/core/element_type.hpp"

#include "nibble/core/checked_math.hpp"

namespace nibble {

std::string_view element_type_name(ElementType type) noexcept {
  switch (type) {
    case ElementType::F32: return "F32";
    case ElementType::F16: return "F16";
    case ElementType::Q4_0: return "Q4_0";
  }
  return "?";
}

std::uint32_t element_type_block_elements(ElementType type) noexcept {
  return type == ElementType::Q4_0 ? kQ4_0BlockElements : 1;
}

std::optional<std::uint64_t> element_type_bytes(ElementType type, std::uint64_t count) noexcept {
  switch (type) {
    case ElementType::F32: return checked_mul(count, 4);
    case ElementType::F16: return checked_mul(count, 2);
    case ElementType::Q4_0:
      if (count % kQ4_0BlockElements != 0) return std::nullopt;
      return checked_mul(count / kQ4_0BlockElements, kQ4_0BlockBytes);
  }
  return std::nullopt;
}

}  // namespace nibble
