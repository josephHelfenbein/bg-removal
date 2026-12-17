#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "bgremove/pipeline.hpp"

namespace bgremove {

const char* device_name(Device device);  // "auto", "cpu", "cuda", "tensorrt"

// bgremove's cache folder, where the TensorRT engines go:
// ~/Library/Caches/bgremove on macOS, $XDG_CACHE_HOME/bgremove (or
// ~/.cache/bgremove) on Linux.
std::string cache_dir();

struct ModelFile {
  std::string path;
  std::string sha256;  // empty when the file wasn't hashed (--model PATH)
};

// Turns --model into a file. "general" is the model the build exported, and
// must still have the hash it had then. Anything else is a path, used
// unchecked. Throws Error(Model).
ModelFile resolve_model(const std::string& spec);

struct SessionConfig {
  Device device = Device::Cpu;
  int threads = 0;  // CPU provider threads; 0 means all cores
  // Gets one line naming the provider that was picked and where the graph's
  // nodes went. Null means say nothing.
  void (*log)(const std::string&) = nullptr;
};

// One ONNX Runtime session. Device::Auto tries TensorRT, CUDA and then the
// CPU, and keeps the first that loads. On TensorRT, nodes it can't
// take fall back to CUDA, then the CPU. Every provider runs FP32. Input and
// output names come from the model.
class Session {
 public:
  Session(const std::string& model, const SessionConfig& config);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  Device device() const;  // the provider that was picked

  // Runs the 1x3x1024x1024 input and returns the raw logits, 1024 * 1024 floats.
  // If `cancel` is set, from any thread, before or during the run, throws
  // Cancelled; ONNX Runtime stops at its next node.
  std::vector<float> run(std::vector<float>& input, const std::atomic<bool>* cancel = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bgremove
