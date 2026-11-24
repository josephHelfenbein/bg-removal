#include "infer/gpu.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace bgremove {
namespace {

// The few NVML declarations we use, as in nvml.h.
using nvmlDevice_t = struct nvmlDevice_st*;
struct nvmlProcessInfo_t {
  unsigned int pid;
  unsigned long long usedGpuMemory;
  unsigned int gpuInstanceId;
  unsigned int computeInstanceId;
};
constexpr int kNvmlSuccess = 0;
constexpr int kNvmlInsufficientSize = 7;

struct Nvml {
  int (*init)() = nullptr;
  int (*device_by_index)(unsigned, nvmlDevice_t*) = nullptr;
  int (*name)(nvmlDevice_t, char*, unsigned) = nullptr;
  int (*compute_capability)(nvmlDevice_t, int*, int*) = nullptr;
  int (*processes)(nvmlDevice_t, unsigned*, nvmlProcessInfo_t*) = nullptr;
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
    n.processes = reinterpret_cast<int (*)(nvmlDevice_t, unsigned*, nvmlProcessInfo_t*)>(
        dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
    if (!n.init || !n.device_by_index || !n.name || !n.compute_capability || !n.processes) return n;
    if (n.init() != kNvmlSuccess || n.device_by_index(0, &n.device) != kNvmlSuccess) n.device = nullptr;
    return n;
  }
};

// This process's memory on the GPU, in bytes.
unsigned long long process_vram(const Nvml& nvml, std::vector<nvmlProcessInfo_t>& infos) {
  unsigned count = unsigned(infos.size());
  int rc = nvml.processes(nvml.device, &count, infos.data());
  if (rc == kNvmlInsufficientSize) {
    infos.resize(count + 8);
    count = unsigned(infos.size());
    rc = nvml.processes(nvml.device, &count, infos.data());
  }
  if (rc != kNvmlSuccess) return 0;
  const unsigned pid = unsigned(getpid());
  for (unsigned i = 0; i < count; ++i) {
    if (infos[i].pid == pid) return infos[i].usedGpuMemory;
  }
  return 0;
}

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

VramMonitor::VramMonitor() {
  const Nvml* nvml = Nvml::get();
  if (!nvml) return;
  thread_ = std::thread([this, nvml] {
    std::vector<nvmlProcessInfo_t> infos(16);
    while (!stop_.load()) {
      const unsigned long long used = process_vram(*nvml, infos);
      if (used > peak_.load()) peak_.store(used);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
}

VramMonitor::~VramMonitor() {
  stop_.store(true);
  if (thread_.joinable()) thread_.join();
}

}  // namespace bgremove
