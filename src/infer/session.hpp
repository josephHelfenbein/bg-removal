#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "bgremove/pipeline.hpp"

namespace bgremove {

const char* device_name(Device device);  // "auto", "cpu", "cuda"

struct SessionConfig {
  Device device = Device::Cpu;
  int threads = 0;  // CPU threads; 0 means all cores
  // Told which device was picked and how many of the model's operations ended
  // up on each, which is how you spot a slow CPU fallback. May be null.
  void (*log)(const std::string&) = nullptr;
};

// The model loaded in ONNX Runtime. `model` is "general" (the model this
// build exported) or a path to an .onnx file. Device::Auto tries CUDA, if the
// build has it, then falls back to the CPU, so a CUDA build still works on a
// machine without an NVIDIA GPU. Throws Error(Model).
class Session {
 public:
  Session(const std::string& model, const SessionConfig& config);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  Device device() const;  // where it ended up

  // Returns the model's raw output (logits, before the sigmoid) for a
  // 1x3x1024x1024 input. `cancel` can be set from another thread to stop a
  // run partway through, which throws Cancelled.
  std::vector<float> run(std::vector<float>& input, const std::atomic<bool>* cancel = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bgremove
