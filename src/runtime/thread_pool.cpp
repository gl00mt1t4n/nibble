#include "nibble/runtime/thread_pool.hpp"

#include <algorithm>

namespace nibble {

namespace {

// Waiting escalates: pause-spin (cheapest wake-up), then yield the CPU (so a preempted
// worker sharing this core can finish its chunk), then sleep on a futex.
constexpr int kSpinIterations = 1 << 10;
constexpr int kYieldIterations = 1 << 10;
// Chunks per thread: enough slack for fast cores to absorb slow cores' share.
constexpr std::size_t kChunksPerThread = 4;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

template <typename T>
void wait_while_equal(const std::atomic<T> &value, T old) noexcept {
  for (int spin = 0; spin < kSpinIterations; ++spin) {
    if (value.load(std::memory_order_acquire) != old) return;
    cpu_relax();
  }
  for (int spin = 0; spin < kYieldIterations; ++spin) {
    if (value.load(std::memory_order_acquire) != old) return;
    std::this_thread::yield();
  }
  while (value.load(std::memory_order_acquire) == old) value.wait(old, std::memory_order_acquire);
}

}  // namespace

ThreadPool::ThreadPool(ThreadCount threads) {
  const ThreadCount extra = threads > 1 ? threads - 1 : 0;
  workers_.reserve(extra);
  for (ThreadCount i = 0; i < extra; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_relaxed);
  generation_.fetch_add(1, std::memory_order_release);
  generation_.notify_all();
  for (std::thread &worker : workers_) worker.join();
}

void ThreadPool::parallel_for(std::size_t count, RangeFunction fn, void *context) noexcept {
  if (count == 0) return;
  if (workers_.empty()) {
    fn(0, count, context);
    return;
  }
  function_ = fn;
  context_ = context;
  count_ = count;
  chunk_ = std::max<std::size_t>(1, count / (size() * kChunksPerThread));
  next_.store(0, std::memory_order_relaxed);
  pending_.store(static_cast<std::uint32_t>(workers_.size()), std::memory_order_relaxed);
  generation_.fetch_add(1, std::memory_order_release);  // publishes the job fields above
  generation_.notify_all();

  run_chunks();

  for (std::uint32_t left = pending_.load(std::memory_order_acquire); left != 0;
       left = pending_.load(std::memory_order_acquire)) {
    wait_while_equal(pending_, left);
  }
}

void ThreadPool::run_chunks() noexcept {
  for (;;) {
    const std::size_t begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
    if (begin >= count_) return;
    function_(begin, std::min(begin + chunk_, count_), context_);
  }
}

void ThreadPool::worker_loop() noexcept {
  std::uint32_t seen = 0;
  for (;;) {
    wait_while_equal(generation_, seen);
    seen = generation_.load(std::memory_order_acquire);
    if (stop_.load(std::memory_order_relaxed)) return;
    run_chunks();
    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) pending_.notify_one();
  }
}

}  // namespace nibble
