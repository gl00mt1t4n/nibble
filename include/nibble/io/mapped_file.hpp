#pragma once

#include <filesystem>

#include "nibble/core/result.hpp"
#include "nibble/core/types.hpp"

namespace nibble {

// Read-only memory mapping of a whole file. Move-only; unmaps on destruction.
// Moving does not move the mapped pages, so views into bytes() stay valid while some
// MappedFile owns the mapping.
class MappedFile {
 public:
  [[nodiscard]] static Result<MappedFile> open(const std::filesystem::path &path);

  MappedFile(MappedFile &&other) noexcept;
  MappedFile &operator=(MappedFile &&other) noexcept;
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;
  ~MappedFile();

  [[nodiscard]] ConstBytes bytes() const noexcept { return {data_, size_}; }

 private:
  MappedFile(const Byte *data, std::size_t size) : data_(data), size_(size) {}
  void release() noexcept;

  const Byte *data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace nibble
