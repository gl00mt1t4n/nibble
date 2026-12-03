#pragma once

// Error reporting for expected failures (bad files, bad arguments, capacity).
// Programming errors use assert; nothing in nibble throws for malformed input.

#include <string>
#include <string_view>
#include <utility>

namespace nibble {

enum class StatusCode {
  ok,
  invalid_argument,
  io_error,
  corrupt_format,
  unsupported,
  capacity_exceeded,
  out_of_memory,
  internal,
};

[[nodiscard]] std::string_view status_code_name(StatusCode code) noexcept;

class [[nodiscard]] Status {
 public:
  Status() = default;
  Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}

  [[nodiscard]] bool is_ok() const noexcept { return code_ == StatusCode::ok; }
  [[nodiscard]] StatusCode code() const noexcept { return code_; }
  [[nodiscard]] const std::string &message() const noexcept { return message_; }
  // "corrupt_format: tensor 'x' ends past the file"
  [[nodiscard]] std::string to_string() const;

 private:
  StatusCode code_ = StatusCode::ok;
  std::string message_;
};

}  // namespace nibble

#define NIBBLE_CONCAT_INNER(a, b) a##b
#define NIBBLE_CONCAT(a, b) NIBBLE_CONCAT_INNER(a, b)

// Return early from a function returning Status or Result<T>.
#define NIBBLE_RETURN_IF_ERROR(expr)                       \
  do {                                                     \
    ::nibble::Status nibble_status_ = (expr);              \
    if (!nibble_status_.is_ok()) return nibble_status_;    \
  } while (0)

// `lhs` receives the value of a Result<T>; errors return early.
#define NIBBLE_ASSIGN_OR_RETURN(lhs, expr) \
  NIBBLE_ASSIGN_OR_RETURN_IMPL(NIBBLE_CONCAT(nibble_result_, __LINE__), lhs, expr)
#define NIBBLE_ASSIGN_OR_RETURN_IMPL(tmp, lhs, expr) \
  auto tmp = (expr);                                 \
  if (!tmp.has_value()) return std::move(tmp).error(); \
  lhs = std::move(tmp).value()
