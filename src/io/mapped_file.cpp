#include "nibble/io/mapped_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <utility>

namespace nibble {

namespace {

Status io_error(const std::filesystem::path &path, const char *what) {
  return {StatusCode::io_error, std::string(what) + " '" + path.string() + "': " + std::strerror(errno)};
}

}  // namespace

Result<MappedFile> MappedFile::open(const std::filesystem::path &path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return io_error(path, "cannot open");

  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    Status status = io_error(path, "cannot stat");
    ::close(fd);
    return status;
  }
  if (info.st_size <= 0) {
    ::close(fd);
    return Status{StatusCode::io_error, "file is empty: '" + path.string() + "'"};
  }

  const auto size = static_cast<std::size_t>(info.st_size);
  void *mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  Status mmap_status = mapping == MAP_FAILED ? io_error(path, "cannot mmap") : Status{};
  ::close(fd);  // the mapping keeps the file alive
  if (!mmap_status.is_ok()) return mmap_status;

  return MappedFile(static_cast<const Byte *>(mapping), size);
}

MappedFile::MappedFile(MappedFile &&other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

MappedFile &MappedFile::operator=(MappedFile &&other) noexcept {
  if (this != &other) {
    release();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

MappedFile::~MappedFile() { release(); }

void MappedFile::release() noexcept {
  if (data_ != nullptr) ::munmap(const_cast<Byte *>(data_), size_);
  data_ = nullptr;
  size_ = 0;
}

}  // namespace nibble
