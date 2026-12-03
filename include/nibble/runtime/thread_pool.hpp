#pragma once

#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

#include "nibble/core/types.hpp"

namespace nibble {

// Fixed set of workers for fork-join loops. One token runs 177 parallel loops (155 matvecs,
// 22 attention loops), so a dispatch must be cheap: jobs are a function pointer + context (no
// allocation), and waiting threads spin, then yield, then sleep on a futex.
//
// Work is handed out in contiguous chunks claimed from an atomic counter rather than one
// static slice per thread: on hybrid CPUs (P-cores + E-cores) a static split makes every
// matvec wait for the slowest core.
class ThreadPool {
 public:
  using RangeFunction = void (*)(std::size_t begin, std::size_t end, void *context);

  // `threads` counts the calling thread, so ThreadPool(1) starts no workers.
  explicit ThreadPool(ThreadCount threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;

  [[nodiscard]] ThreadCount size() const noexcept { return static_cast<ThreadCount>(workers_.size() + 1); }

  // Calls fn(begin, end, context) over disjoint ranges covering [0, count); returns when all
  // ranges are done. `fn` must not throw. Not reentrant.
  void parallel_for(std::size_t count, RangeFunction fn, void *context) noexcept;

 private:
  void worker_loop() noexcept;
  void run_chunks() noexcept;

  std::vector<std::thread> workers_;

  RangeFunction function_ = nullptr;
  void *context_ = nullptr;
  std::size_t count_ = 0;
  std::size_t chunk_ = 1;
  alignas(64) std::atomic<std::size_t> next_{0};
  alignas(64) std::atomic<std::uint32_t> generation_{0};
  alignas(64) std::atomic<std::uint32_t> pending_{0};
  std::atomic<bool> stop_{false};
};

}  // namespace nibble
