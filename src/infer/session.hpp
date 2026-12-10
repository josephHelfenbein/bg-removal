#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "bgremove/pipeline.hpp"

namespace bgremove {

const char* device_name(Device device);  // "auto", "cpu", "cuda", "tensorrt", "dml"

// Where the cached models live: ~/Library/Caches/bgremove/models on macOS,
// $XDG_CACHE_HOME/bgremove/models (or ~/.cache/...) on Linux,
// %LOCALAPPDATA%\bgremove\models on Windows. The TensorRT engines go there too.
std::string model_cache_dir();

struct ModelFile {
  std::string path;
  std::string sha256;  // empty when the file wasn't hashed (--model PATH)
};

namespace embedded {
struct Model;
}

// The model "general" or "lite" from tools/MODEL.lock, or null.
const embedded::Model* named_model(const std::string& name);

// Turns --model into a file. "general" and "lite" are the cached models and
// must match their hash in tools/MODEL.lock. Anything else is a path, used
// unchecked. fp16_copy picks the FP16 copy: the cached one, or for a path the
// same name with _fp16 before the extension. Throws Error(Model).
ModelFile resolve_model(const std::string& spec, bool fp16_copy = false);

struct SessionConfig {
  Device device = Device::Cpu;
  Precision precision = Precision::Fp32;
  int threads = 0;  // CPU provider threads; 0 means all cores
  // Gets one line naming the provider that was picked and where the graph's
  // nodes went. Null means say nothing.
  void (*log)(const std::string&) = nullptr;
};

// One ONNX Runtime session. Device::Auto tries TensorRT, CUDA, DirectML and
// then the CPU, and keeps the first that loads. On TensorRT, nodes it can't
// take fall back to CUDA, then the CPU. FP16 means TensorRT's FP16 flag, or
// the FP16 copy of the model on CUDA; the CPU only runs FP32. Input and output
// names come from the model.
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
