#pragma once

#include <string>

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

}  // namespace bgremove
