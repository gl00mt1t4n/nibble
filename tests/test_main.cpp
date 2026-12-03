#include <cstring>
#include <vector>

#include "check.hpp"

namespace nibble::test {

namespace {

struct TestCase {
  const char *name;
  TestFunction function;
};

std::vector<TestCase> &registry() {
  static std::vector<TestCase> tests;
  return tests;
}

int failures_in_current_test = 0;

}  // namespace

Registrar::Registrar(const char *name, TestFunction function) { registry().push_back({name, function}); }

void record_failure(const char *file, int line, const std::string &message) {
  ++failures_in_current_test;
  std::fprintf(stderr, "    %s:%d: %s\n", file, line, message.c_str());
}

}  // namespace nibble::test

// Usage: nibble-tests [substring]  -- runs tests whose name contains the substring.
int main(int argc, char **argv) {
  using namespace nibble::test;
  int failed = 0, passed = 0, skipped = 0;
  for (const TestCase &test : registry()) {
    if (argc > 1 && std::strstr(test.name, argv[1]) == nullptr) continue;
    failures_in_current_test = 0;
    try {
      test.function();
    } catch (const RequireFailed &) {
    } catch (const Skipped &skip) {
      std::printf("SKIP  %s (%s)\n", test.name, skip.reason.c_str());
      ++skipped;
      continue;
    }
    if (failures_in_current_test == 0) {
      std::printf("ok    %s\n", test.name);
      ++passed;
    } else {
      std::printf("FAIL  %s\n", test.name);
      ++failed;
    }
  }
  std::printf("\n%d passed, %d failed, %d skipped\n", passed, failed, skipped);
  return failed == 0 ? 0 : 1;
}
