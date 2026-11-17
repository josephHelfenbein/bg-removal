#include "infer/session.hpp"

#include <onnxruntime_cxx_api.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#include "bgremove/error.hpp"
#include "embedded.hpp"
#include "infer/preprocess.hpp"
#include "io/sha256.hpp"

namespace bgremove {
namespace fs = std::filesystem;

namespace {

[[noreturn]] void model_error(const std::string& message) { throw Error(ErrorKind::Model, message); }

std::string env(const char* name) {
  const char* v = std::getenv(name);
  return v ? v : "";
}

}  // namespace

std::string model_cache_dir() {
#if defined(_WIN32)
  return (fs::path(env("LOCALAPPDATA")) / "bgremove" / "models").string();
#elif defined(__APPLE__)
  return (fs::path(env("HOME")) / "Library" / "Caches" / "bgremove" / "models").string();
#else
  const std::string xdg = env("XDG_CACHE_HOME");
  const fs::path base = xdg.empty() ? fs::path(env("HOME")) / ".cache" : fs::path(xdg);
  return (base / "bgremove" / "models").string();
#endif
}

std::string resolve_model(const std::string& spec) {
  if (spec == "lite") model_error("the lite model isn't available yet; use --model PATH");
  if (spec != "general") {
    if (!fs::is_regular_file(spec)) model_error("no model file at " + spec);
    return spec;
  }
  const std::string path = (fs::path(model_cache_dir()) / embedded::kModelFile).string();
  if (!fs::is_regular_file(path)) {
    model_error("no model at " + path +
                ". Put the file from tools/export_onnx.py there, or pass --model PATH.");
  }
  std::string digest;
  try {
    digest = sha256_file(path);
  } catch (const std::exception& e) {
    model_error(e.what());
  }
  if (digest != embedded::kModelSha256) {
    model_error(path + " has SHA-256 " + digest + ", expected " + embedded::kModelSha256 +
                " (tools/MODEL.lock). Refusing to use it.");
  }
  return path;
}

struct Session::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "bgremove"};
  Ort::Session session{nullptr};
  std::string input_name, output_name;
};

Session::Session(const std::string& model_path, int threads) : impl_(std::make_unique<Impl>()) {
  try {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.use_deterministic_compute", "1");
    impl_->session = Ort::Session(impl_->env, model_path.c_str(), options);

    Ort::AllocatorWithDefaultOptions alloc;
    if (impl_->session.GetInputCount() != 1 || impl_->session.GetOutputCount() < 1) {
      model_error(model_path + ": expected one input and at least one output");
    }
    impl_->input_name = impl_->session.GetInputNameAllocated(0, alloc).get();
    impl_->output_name = impl_->session.GetOutputNameAllocated(0, alloc).get();
    const auto in_shape = impl_->session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape != std::vector<int64_t>{1, 3, kModelSize, kModelSize}) {
      model_error(model_path + ": expected a 1x3x1024x1024 input");
    }
  } catch (const Ort::Exception& e) {
    model_error(std::string("ONNX Runtime couldn't load ") + model_path + ": " + e.what());
  }
}

Session::~Session() = default;

std::vector<float> Session::run(std::vector<float>& input) {
  const std::vector<int64_t> shape{1, 3, kModelSize, kModelSize};
  try {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape.data(), shape.size());
    const char* in_names[] = {impl_->input_name.c_str()};
    const char* out_names[] = {impl_->output_name.c_str()};
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementCount() != size_t(kModelSize) * kModelSize) {
      model_error("model output has " + std::to_string(info.GetElementCount()) + " values, expected 1024x1024");
    }
    const float* p = outputs[0].GetTensorData<float>();
    return std::vector<float>(p, p + info.GetElementCount());
  } catch (const Ort::Exception& e) {
    model_error(std::string("inference failed: ") + e.what());
  }
}

}  // namespace bgremove
