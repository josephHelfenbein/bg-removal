#include "infer/gpu.hpp"

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>

namespace bgremove {
namespace {

// The few NVML declarations we use, as in nvml.h.
using nvmlDevice_t = struct nvmlDevice_st*;
constexpr int kNvmlSuccess = 0;

struct Nvml {
  int (*init)() = nullptr;
  int (*device_by_index)(unsigned, nvmlDevice_t*) = nullptr;
  int (*name)(nvmlDevice_t, char*, unsigned) = nullptr;
  int (*compute_capability)(nvmlDevice_t, int*, int*) = nullptr;
  nvmlDevice_t device = nullptr;

  // Loaded once and never unloaded; the driver library stays for the life of
  // the process anyway.
  static const Nvml* get() {
    static const Nvml nvml = load();
    return nvml.device ? &nvml : nullptr;
  }

 private:
  static Nvml load() {
    Nvml n;
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return n;
    n.init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
    n.device_by_index = reinterpret_cast<int (*)(unsigned, nvmlDevice_t*)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    n.name = reinterpret_cast<int (*)(nvmlDevice_t, char*, unsigned)>(dlsym(lib, "nvmlDeviceGetName"));
    n.compute_capability =
        reinterpret_cast<int (*)(nvmlDevice_t, int*, int*)>(dlsym(lib, "nvmlDeviceGetCudaComputeCapability"));
    if (!n.init || !n.device_by_index || !n.name || !n.compute_capability) return n;
    if (n.init() != kNvmlSuccess || n.device_by_index(0, &n.device) != kNvmlSuccess) n.device = nullptr;
    return n;
  }
};

}  // namespace

std::string gpu_description() {
  const Nvml* nvml = Nvml::get();
  if (!nvml) return "";
  char name[96] = {};
  int major = 0, minor = 0;
  if (nvml->name(nvml->device, name, sizeof name) != kNvmlSuccess) return "";
  if (nvml->compute_capability(nvml->device, &major, &minor) != kNvmlSuccess) return "";
  return std::string(name) + " sm" + std::to_string(major) + std::to_string(minor);
}

std::string load_tensorrt() {
  void* lib = dlopen("libnvinfer.so.10", RTLD_NOW | RTLD_GLOBAL);
  if (!lib || !dlopen("libnvinfer_plugin.so.10", RTLD_NOW | RTLD_GLOBAL)) return "";
  const auto get = reinterpret_cast<int32_t (*)()>(dlsym(lib, "getInferLibVersion"));
  const int32_t v = get ? get() : 0;
  if (v <= 0) return "";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%d.%d.%d", v / 10000, v / 100 % 100, v % 100);
  return buf;
}

}  // namespace bgremove
