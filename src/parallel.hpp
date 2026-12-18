#pragma once

#include <algorithm>
#include <thread>
#include <vector>

namespace bgremove {

inline int resolve_threads(int threads) {
  if (threads > 0) return threads;
  return std::max(1u, std::thread::hardware_concurrency());
}

// Splits [begin, end) into one contiguous chunk per thread and calls
// fn(lo, hi) on each. Contiguous chunks keep each thread's rows together in
// memory, which matters more here than balancing the load perfectly.
template <class Fn>
void parallel_for(int begin, int end, int threads, Fn&& fn) {
  const int n = end - begin;
  if (n <= 0) return;
  const int workers = std::min(resolve_threads(threads), n);
  if (workers == 1) {
    fn(begin, end);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(workers - 1);
  const int chunk = (n + workers - 1) / workers;
  for (int lo = begin + chunk; lo < end; lo += chunk) {
    pool.emplace_back([&fn, lo, hi = std::min(end, lo + chunk)] { fn(lo, hi); });
  }
  fn(begin, std::min(end, begin + chunk));
  for (auto& t : pool) t.join();
}

}  // namespace bgremove
