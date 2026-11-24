#pragma once

#include <atomic>
#include <string>
#include <thread>

namespace bgremove {

// NVML and libnvinfer are opened with dlopen rather than linked, so a GPU
// build still starts on a machine without them.

// "NVIDIA GeForce RTX 4070 sm89" for GPU 0, or empty if NVML can't say.
std::string gpu_description();

// Loads libnvinfer and libnvinfer_plugin and returns the TensorRT version, as
// "10.14.1", or empty if either is missing. ONNX Runtime opens the plugin
// library itself, but from libonnxruntime.so, whose RUNPATH hides ours, so it
// only finds it if it's already loaded.
std::string load_tensorrt();

// Polls NVML for this process's memory on GPU 0 every few milliseconds and
// keeps the largest value. Reads 0 where NVML isn't available.
class VramMonitor {
 public:
  VramMonitor();
  ~VramMonitor();
  VramMonitor(const VramMonitor&) = delete;
  VramMonitor& operator=(const VramMonitor&) = delete;

  double peak_mb() const { return double(peak_.load()) / (1024.0 * 1024.0); }

 private:
  std::atomic<unsigned long long> peak_{0};
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace bgremove
