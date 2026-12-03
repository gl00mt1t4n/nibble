#include "nibble/io/binary_reader.hpp"

namespace nibble {

Result<ConstBytes> BinaryReader::read_bytes(std::uint64_t count) {
  if (count > remaining()) {
    return Status{StatusCode::corrupt_format, "truncated: need " + std::to_string(count) + " bytes at offset " +
                                                  std::to_string(offset_) + ", " + std::to_string(remaining()) +
                                                  " remain"};
  }
  ConstBytes out = bytes_.subspan(offset_, count);
  offset_ += count;
  return out;
}

Result<std::string> BinaryReader::read_string() {
  NIBBLE_ASSIGN_OR_RETURN(const std::uint64_t length, read<std::uint64_t>());
  NIBBLE_ASSIGN_OR_RETURN(ConstBytes raw, read_bytes(length));
  return std::string(reinterpret_cast<const char *>(raw.data()), raw.size());
}

}  // namespace nibble
