#include "infer/session.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <thread>

#include "bgremove/error.hpp"
#include "embedded.hpp"
#include "infer/gpu.hpp"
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

// ORT's provider names, shortened for the log line.
std::string short_ep_name(const std::string& ep) {
  static const std::map<std::string, std::string> names = {{"TensorrtExecutionProvider", "TensorRT"},
                                                           {"CUDAExecutionProvider", "CUDA"},
                                                           {"CPUExecutionProvider", "CPU"}};
  const auto it = names.find(ep);
  return it == names.end() ? ep : it->second;
}

// "TensorRT 2 subgraphs (1712 nodes), CPU 3 nodes", in the order ORT reports them.
std::string placement(const Ort::Session& session) {
  struct Count {
    size_t subgraphs = 0, nodes = 0;
  };
  std::vector<std::pair<std::string, Count>> counts;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    const std::string ep = short_ep_name(subgraph.GetEpName());
    auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& c) { return c.first == ep; });
    if (it == counts.end()) it = counts.insert(counts.end(), {ep, Count()});
    it->second.subgraphs += 1;
    it->second.nodes += subgraph.GetNodes().size();
  }
  std::string out;
  for (const auto& [ep, c] : counts) {
    if (!out.empty()) out += ", ";
    // Kernel-based providers report one "subgraph" per node, so only the
    // compiling ones (TensorRT) get a subgraph count.
    if (ep == "TensorRT") {
      out += ep + " " + std::to_string(c.subgraphs) + (c.subgraphs == 1 ? " subgraph (" : " subgraphs (") +
             std::to_string(c.nodes) + " nodes)";
    } else {
      out += ep + " " + std::to_string(c.nodes) + " nodes";
    }
  }
  return out;
}

// File names in the engine cache change with everything that makes an old
// engine wrong: the model, the TensorRT version and the GPU.
std::string engine_cache_prefix(const std::string& model_sha256, const std::string& trt, const std::string& gpu) {
  std::string name = "birefnet_" + model_sha256.substr(0, 16) + "_trt" + trt + "_" + gpu;
  for (char& ch : name) {
    if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '.' && ch != '-') ch = '_';
  }
  return name;
}

}  // namespace

const char* device_name(Device device) {
  switch (device) {
    case Device::Auto: return "auto";
    case Device::Cpu: return "cpu";
    case Device::Cuda: return "cuda";
    case Device::TensorRT: return "tensorrt";
  }
  return "?";
}

std::string cache_dir() {
#if defined(__APPLE__)
  return (fs::path(env("HOME")) / "Library" / "Caches" / "bgremove").string();
#else
  const std::string xdg = env("XDG_CACHE_HOME");
  const fs::path base = xdg.empty() ? fs::path(env("HOME")) / ".cache" : fs::path(xdg);
  return (base / "bgremove").string();
#endif
}

ModelFile resolve_model(const std::string& spec) {
  if (spec != "general") {
    if (!fs::is_regular_file(spec)) model_error("no model file at " + spec);
    return {spec, ""};
  }
  const std::string want = embedded::kModelSha256;
  const std::string path = embedded::kBuildModel;
  if (!fs::is_regular_file(path)) {
    model_error("no model at " + path + "; configuring the build exports it. Or pass --model PATH.");
  }
  std::string digest;
  try {
    digest = sha256_file(path);
  } catch (const std::exception& e) {
    model_error(e.what());
  }
  if (digest != want) {
    model_error(path + " has SHA-256 " + digest + ", expected " + want +
                ", the hash it had when the build exported it. Refusing to use it; delete it and configure the "
                "build again to export it again.");
  }
  return {path, digest};
}

struct Session::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "bgremove"};
  Ort::Session session{nullptr};
  Device device = Device::Cpu;
  std::string input_name, output_name;

  // Builds a session on one provider. Throws Error(Model) if the provider
  // isn't there or can't take the model.
  void open(const ModelFile& file, Device dev, int threads);
};

void Session::Impl::open(const ModelFile& file, Device dev, int threads) {
#if !defined(BGREMOVE_HAVE_CUDA)
  if (dev == Device::Cuda) model_error("this build doesn't have the CUDA provider");
#endif
#if !defined(BGREMOVE_HAVE_TENSORRT)
  if (dev == Device::TensorRT) model_error("this build doesn't have the TensorRT provider");
#endif

  try {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.use_deterministic_compute", "1");
    options.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
    // With the memory pattern on, each run's planned block lands on top of
    // what the last one left in the arena, so a session that runs image after
    // image, as the app's does, grew from 4.3 to 8.4 GB on CUDA and from 5.4 to
    // 7.8 GB on the CPU, for no gain in speed.
    options.DisableMemPattern();

    if (dev == Device::TensorRT) {
      const std::string trt = load_tensorrt();
      if (trt.empty()) model_error("TensorRT 10 (libnvinfer.so.10, libnvinfer_plugin.so.10) couldn't be loaded");
      const std::string gpu = gpu_description();
      if (gpu.empty()) model_error("NVML couldn't describe GPU 0");
      const std::string sha = file.sha256.empty() ? sha256_file(file.path) : file.sha256;
      const fs::path cache = fs::path(cache_dir()) / "tensorrt";
      fs::create_directories(cache);
      Ort::TensorRTProviderOptions trt_options;
      trt_options.Update({{"device_id", "0"},
                          {"trt_engine_cache_enable", "1"},
                          {"trt_engine_cache_path", cache.string()},
                          {"trt_engine_cache_prefix", engine_cache_prefix(sha, trt, gpu)},
                          {"trt_timing_cache_enable", "1"},
                          {"trt_timing_cache_path", cache.string()}});
      options.AppendExecutionProvider_TensorRT_V2(*trt_options);
    }
    if (dev == Device::TensorRT || dev == Device::Cuda) {
      // TensorRT's leftovers go to CUDA. No TF32, and cuDNN's default
      // convolution algorithm instead of a search: the same kernels every run,
      // and just as fast. Update() resets any key it isn't given.
      Ort::CUDAProviderOptions cuda_options;
      cuda_options.Update({{"device_id", "0"}, {"use_tf32", "0"}, {"cudnn_conv_algo_search", "DEFAULT"}});
      options.AppendExecutionProvider_CUDA_V2(*cuda_options);
    }
    session = Ort::Session(env, file.path.c_str(), options);
  } catch (const Ort::Exception& e) {
    model_error("ONNX Runtime couldn't load " + file.path + ": " + e.what());
  } catch (const std::exception& e) {  // hashing or the cache directory
    model_error(e.what());
  }
  device = dev;
}

Session::Session(const std::string& model, const SessionConfig& config) : impl_(std::make_unique<Impl>()) {
  // Without this TensorRT may build TF32 kernels for FP32 layers, and the
  // engine cache name wouldn't show it. The CUDA provider has its own switch.
  setenv("NVIDIA_TF32_OVERRIDE", "0", 1);

  // A missing or wrong model file is the same on every provider, so it
  // fails here.
  const ModelFile file = resolve_model(model);
  std::string skipped;
  if (config.device != Device::Auto) {
    try {
      impl_->open(file, config.device, config.threads);
    } catch (const Error& e) {
      throw Error(ErrorKind::Model, std::string(device_name(config.device)) + ": " + e.what());
    }
  } else {
    std::vector<Device> order;
#if defined(BGREMOVE_HAVE_TENSORRT)
    order.push_back(Device::TensorRT);
#endif
#if defined(BGREMOVE_HAVE_CUDA)
    order.push_back(Device::Cuda);
#endif
    for (Device dev : order) {
      try {
        impl_->open(file, dev, config.threads);
        break;
      } catch (const Error& e) {
        skipped += std::string(skipped.empty() ? "" : "; ") + device_name(dev) + ": " + e.what();
      }
    }
    if (!impl_->session) impl_->open(file, Device::Cpu, config.threads);
  }

  try {
    Ort::Session& s = impl_->session;
    if (config.log) {
      std::string line = std::string("device ") + device_name(impl_->device) +
                         (config.device == Device::Auto ? " (auto)" : "") + ": " + placement(s);
      if (!skipped.empty()) line += ". Skipped " + skipped;
      config.log(line);
    }
    Ort::AllocatorWithDefaultOptions alloc;
    if (s.GetInputCount() != 1 || s.GetOutputCount() < 1) {
      model_error(file.path + ": expected one input and at least one output");
    }
    impl_->input_name = s.GetInputNameAllocated(0, alloc).get();
    impl_->output_name = s.GetOutputNameAllocated(0, alloc).get();
    const auto in_shape = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape != std::vector<int64_t>{1, 3, kModelSize, kModelSize}) {
      model_error(file.path + ": expected a 1x3x1024x1024 input");
    }
    const auto in_type = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
    const auto out_type = s.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
    if (in_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      model_error(file.path + ": expected float32 input and output");
    }
  } catch (const Ort::Exception& e) {
    model_error(std::string("ONNX Runtime couldn't inspect ") + file.path + ": " + e.what());
  }
}

Session::~Session() = default;

Device Session::device() const { return impl_->device; }

namespace {

// While it's alive, watches `cancel` from a thread of its own and sets ONNX
// Runtime's terminate flag when it goes up; Run then fails at its next node.
class CancelWatch {
 public:
  CancelWatch(const std::atomic<bool>* cancel, Ort::RunOptions& options) {
    if (!cancel) return;
    thread_ = std::thread([this, cancel, &options] {
      while (!done_.load()) {
        if (cancel->load()) {
          options.SetTerminate();
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    });
  }
  ~CancelWatch() {
    done_.store(true);
    if (thread_.joinable()) thread_.join();
  }
  CancelWatch(const CancelWatch&) = delete;
  CancelWatch& operator=(const CancelWatch&) = delete;

 private:
  std::atomic<bool> done_{false};
  std::thread thread_;
};

}  // namespace

std::vector<float> Session::run(std::vector<float>& input, const std::atomic<bool>* cancel) {
  if (cancel && cancel->load()) throw Cancelled();
  const std::vector<int64_t> shape{1, 3, kModelSize, kModelSize};
  try {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape.data(), shape.size());
    const char* in_names[] = {impl_->input_name.c_str()};
    const char* out_names[] = {impl_->output_name.c_str()};
    Ort::RunOptions options;
    std::vector<Ort::Value> outputs;
    {
      const CancelWatch watch(cancel, options);
      outputs = impl_->session.Run(options, in_names, &in, 1, out_names, 1);
    }
    if (cancel && cancel->load()) throw Cancelled();
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementCount() != size_t(kModelSize) * kModelSize) {
      model_error("model output has " + std::to_string(info.GetElementCount()) + " values, expected 1024x1024");
    }
    const float* p = outputs[0].GetTensorData<float>();
    return std::vector<float>(p, p + info.GetElementCount());
  } catch (const Ort::Exception& e) {
    if (cancel && cancel->load()) throw Cancelled();
    model_error(std::string("inference failed: ") + e.what());
  }
}

}  // namespace bgremove
