#pragma once

// Minimal self-registering test harness; one executable, no framework dependency.

#include <cmath>
#include <cstdio>
#include <string>

#include "nibble/core/result.hpp"

namespace nibble::test {

using TestFunction = void (*)();
struct Registrar {
  Registrar(const char *name, TestFunction function);
};

struct RequireFailed {};  // aborts the current test after a failed REQUIRE
struct Skipped {
  std::string reason;
};

void record_failure(const char *file, int line, const std::string &message);

inline void check(bool condition, const char *expression, const char *file, int line) {
  if (!condition) record_failure(file, line, std::string("CHECK(") + expression + ")");
}

inline void check_near(double actual, double expected, double tolerance, const char *expression, const char *file,
                       int line) {
  if (!(std::fabs(actual - expected) <= tolerance)) {
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer), "CHECK_NEAR(%s): %.9g vs %.9g (tolerance %.3g)", expression, actual, expected,
                  tolerance);
    record_failure(file, line, buffer);
  }
}

inline std::string describe(const Status &status) { return status.to_string(); }
template <typename T>
std::string describe(const Result<T> &result) {
  return result.has_value() ? "ok" : result.error().to_string();
}
inline bool succeeded(const Status &status) { return status.is_ok(); }
template <typename T>
bool succeeded(const Result<T> &result) {
  return result.has_value();
}
inline StatusCode code_of(const Status &status) { return status.code(); }
template <typename T>
StatusCode code_of(const Result<T> &result) {
  return result.has_value() ? StatusCode::ok : result.error().code();
}

}  // namespace nibble::test

#define NIBBLE_TEST(name)                                                         \
  static void name();                                                             \
  static const ::nibble::test::Registrar name##_registrar(#name, &name);          \
  static void name()

#define CHECK(condition) ::nibble::test::check(static_cast<bool>(condition), #condition, __FILE__, __LINE__)
#define CHECK_NEAR(actual, expected, tolerance) \
  ::nibble::test::check_near((actual), (expected), (tolerance), #actual, __FILE__, __LINE__)

// Stops the test if `expr` (Status or Result) failed.
#define REQUIRE_OK(expr)                                                                          \
  do {                                                                                            \
    const auto &nibble_required_ = (expr);                                                        \
    if (!::nibble::test::succeeded(nibble_required_)) {                                           \
      ::nibble::test::record_failure(__FILE__, __LINE__,                                          \
                                     "REQUIRE_OK(" #expr "): " + ::nibble::test::describe(nibble_required_)); \
      throw ::nibble::test::RequireFailed{};                                                      \
    }                                                                                             \
  } while (0)

#define CHECK_CODE(expr, expected_code) CHECK(::nibble::test::code_of(expr) == (expected_code))
