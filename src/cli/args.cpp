#include "cli/args.hpp"

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

#include "bgremove/error.hpp"

namespace bgremove::cli {
namespace fs = std::filesystem;

const char* const kUsage =
    "usage: bgremove INPUT [-o OUTPUT] [options]\n"
    "\n"
    "Removes the background from INPUT (JPEG, PNG, WebP or TIFF) and writes an image\n"
    "with alpha.\n"
    "\n"
    "  -o, --output FILE       output path (default: INPUT's name + _nobg, next to it)\n"
    "      --format png|webp|tiff\n"
    "                          output format (default: from OUTPUT's extension, else png)\n"
    "      --depth 8|16        output bit depth (default: the input's; WebP is 8-bit only)\n"
    "      --mask-only         write just the alpha, as a grayscale image\n"
    "      --refine full|colors|none\n"
    "                          full: guided-filter alpha and estimated edge colors;\n"
    "                          colors: plain upsampled alpha, estimated edge colors;\n"
    "                          none: plain upsampled alpha and source colors\n"
    "                          (default: full)\n"
    "      --no-refine         the same as --refine none\n"
    "      --model general|PATH\n"
    "                          the model the build exported, or an .onnx file\n"
    "                          (default: general)\n"
    "      --device auto|cpu|cuda|tensorrt\n"
    "                          where the model runs; auto tries TensorRT, CUDA, then\n"
    "                          the CPU (default: auto)\n"
    "      --params FILE       refinement settings to use instead of the built-in ones\n"
    "      --png-level N       zlib level 0-9 for PNG and TIFF, lossless preset for WebP\n"
    "                          (default: 2)\n"
    "      --threads N         threads for inference and refinement (default: all cores)\n"
    "      --max-megapixels N  refuse images larger than this (default: 64)\n"
    "      --overwrite         replace OUTPUT if it exists (default: leave it and skip)\n"
    "  -h, --help\n"
    "      --version\n";

namespace {

[[noreturn]] void bad_args(const std::string& message) { throw Error(ErrorKind::BadArgs, message); }

double number(const std::string& flag, const std::string& value) {
  char* end = nullptr;
  const double v = std::strtod(value.c_str(), &end);
  if (value.empty() || *end != '\0') bad_args(flag + " needs a number, got '" + value + "'");
  return v;
}

int whole_number(const std::string& flag, const std::string& value, int lo, int hi) {
  const double v = number(flag, value);
  if (v != int(v) || v < lo || v > hi) {
    bad_args(flag + " needs a whole number from " + std::to_string(lo) + " to " + std::to_string(hi));
  }
  return int(v);
}

std::optional<OutputFormat> format_named(const std::string& name) {
  if (name == "png") return OutputFormat::Png;
  if (name == "webp") return OutputFormat::Webp;
  if (name == "tiff" || name == "tif") return OutputFormat::Tiff;
  return std::nullopt;
}

std::optional<Device> device_named(const std::string& name) {
  if (name == "auto") return Device::Auto;
  if (name == "cpu") return Device::Cpu;
  if (name == "cuda") return Device::Cuda;
  if (name == "tensorrt") return Device::TensorRT;
  return std::nullopt;
}

std::optional<Refine> refine_named(const std::string& name) {
  if (name == "full") return Refine::Full;
  if (name == "colors") return Refine::Colors;
  if (name == "none") return Refine::None;
  return std::nullopt;
}

}  // namespace

Args parse_args(int argc, char** argv) {
  Args args;
  Options& o = args.options;
  std::optional<OutputFormat> format;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    std::string value;
    bool inline_value = false;
    if (arg.rfind("--", 0) == 0) {
      if (const size_t eq = arg.find('='); eq != std::string::npos) {
        value = arg.substr(eq + 1);
        arg = arg.substr(0, eq);
        inline_value = true;
      }
    }
    auto take_value = [&]() -> std::string {
      if (inline_value) return value;
      if (i + 1 >= argc) bad_args(arg + " needs a value");
      return argv[++i];
    };
    auto flag = [&](bool& target) {
      if (inline_value) bad_args(arg + " doesn't take a value");
      target = true;
    };

    if (arg == "-h" || arg == "--help") {
      args.action = Action::Help;
      return args;
    } else if (arg == "--version") {
      args.action = Action::Version;
      return args;
    } else if (arg == "-o" || arg == "--output") {
      o.output = take_value();
    } else if (arg == "--format") {
      const std::string name = take_value();
      format = format_named(name);
      if (!format) bad_args("--format needs png, webp or tiff, got '" + name + "'");
    } else if (arg == "--depth") {
      const std::string d = take_value();
      if (d != "8" && d != "16") bad_args("--depth needs 8 or 16, got '" + d + "'");
      o.depth = std::stoi(d);
    } else if (arg == "--model") {
      o.model = take_value();
    } else if (arg == "--device") {
      const std::string name = take_value();
      const std::optional<Device> device = device_named(name);
      if (!device) bad_args("--device needs auto, cpu, cuda or tensorrt, got '" + name + "'");
      o.device = *device;
    } else if (arg == "--params") {
      args.params_file = take_value();
    } else if (arg == "--png-level") {
      args.png_level = whole_number(arg, take_value(), 0, 9);
    } else if (arg == "--threads") {
      o.threads = whole_number(arg, take_value(), 1, 1024);
    } else if (arg == "--max-megapixels") {
      o.max_megapixels = number(arg, take_value());
      if (!(o.max_megapixels > 0)) bad_args("--max-megapixels needs a positive number");
    } else if (arg == "--mask-only") {
      flag(o.mask_only);
    } else if (arg == "--refine") {
      const std::string name = take_value();
      const std::optional<Refine> refine = refine_named(name);
      if (!refine) bad_args("--refine needs full, colors or none, got '" + name + "'");
      o.refine = *refine;
    } else if (arg == "--no-refine") {
      if (inline_value) bad_args(arg + " doesn't take a value");
      o.refine = Refine::None;
    } else if (arg == "--overwrite") {
      flag(o.overwrite);
    } else if (arg.size() > 1 && arg[0] == '-') {
      bad_args("unknown option " + arg);
    } else if (!o.input.empty()) {
      bad_args("only one input is supported, got '" + o.input + "' and '" + arg + "'");
    } else {
      o.input = arg;
    }
  }

  if (o.input.empty()) bad_args("no input given");
  const fs::path in(o.input);
  if (!fs::is_regular_file(in)) {
    bad_args("no such file: " + o.input);
  } else if (!o.output.empty()) {
    // The format comes from --format, else OUTPUT's extension, else PNG.
    std::string ext = fs::path(o.output).extension().string();
    if (!ext.empty()) ext.erase(0, 1);
    const std::optional<OutputFormat> from_name = format_named(ext);
    if (!from_name) bad_args("can't tell the format from '" + o.output + "'; use .png, .webp or .tif");
    if (format && *format != *from_name) bad_args("--format doesn't match OUTPUT's extension");
    format = from_name;
  }
  o.format = format.value_or(OutputFormat::Png);
  if (o.format == OutputFormat::Webp && o.depth == 16) bad_args("WebP is 8-bit only, so --depth 16 can't be used");
  if (o.output.empty()) o.output = default_output_path(o.input, o.format);
  std::error_code ec;
  if (fs::equivalent(in, o.output, ec)) bad_args("OUTPUT would overwrite INPUT");
  return args;
}

}  // namespace bgremove::cli
