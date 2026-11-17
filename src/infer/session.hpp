#pragma once

#include <memory>
#include <string>
#include <vector>

namespace bgremove {

// Where the cached models live: ~/Library/Caches/bgremove/models on macOS,
// $XDG_CACHE_HOME/bgremove/models (or ~/.cache/...) on Linux,
// %LOCALAPPDATA%\bgremove\models on Windows.
std::string model_cache_dir();

// Turns --model into a file path. "general" means the cached model, which
// must match the SHA-256 from tools/MODEL.lock; anything else is taken as a
// path and used without checking. Throws Error(Model).
std::string resolve_model(const std::string& spec);

// One ONNX Runtime session on the CPU execution provider. Input and output
// names come from the model.
class Session {
 public:
  Session(const std::string& model_path, int threads);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Runs the 1x3x1024x1024 input and returns the raw logits, 1024 * 1024 floats.
  std::vector<float> run(std::vector<float>& input);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bgremove
