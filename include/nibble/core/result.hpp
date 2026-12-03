#pragma once

#include <cassert>
#include <utility>
#include <variant>

#include "nibble/core/status.hpp"

namespace nibble {

// Either a value or a non-ok Status.
template <typename T>
class [[nodiscard]] Result {
 public:
  Result(T value) : storage_(std::in_place_index<0>, std::move(value)) {}  // NOLINT(implicit)
  Result(Status status) : storage_(std::in_place_index<1>, std::move(status)) {  // NOLINT(implicit)
    assert(!std::get<1>(storage_).is_ok() && "Result built from an ok Status");
  }

  [[nodiscard]] bool has_value() const noexcept { return storage_.index() == 0; }

  [[nodiscard]] T &value() & { return std::get<0>(storage_); }
  [[nodiscard]] const T &value() const & { return std::get<0>(storage_); }
  [[nodiscard]] T &&value() && { return std::get<0>(std::move(storage_)); }

  [[nodiscard]] const Status &error() const & { return std::get<1>(storage_); }
  [[nodiscard]] Status &&error() && { return std::get<1>(std::move(storage_)); }

 private:
  std::variant<T, Status> storage_;
};

}  // namespace nibble
