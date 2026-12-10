#include "cli/args.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

#include "bgremove/error.hpp"

namespace bgremove::cli {
namespace fs = std::filesystem;

const char* const kUsage =
    "usage: bgremove INPUT [-o OUTPUT] [options]\n"
    "       bgremove INPUT_DIR -o OUTPUT_DIR [--recursive] [options]\n"
    "       bgremove download-model [general|lite] [--precision fp16]\n"
    "\n"
    "Removes the background from INPUT (JPEG, PNG, WebP or TIFF) and writes an image\n"
    "with alpha. Given a folder, it does every image in it with one model session and\n"
    "writes NAME_nobg.EXT for each into OUTPUT_DIR, carrying on past files that fail.\n"
    "download-model fetches a model into the cache, or with --precision fp16 the FP16\n"
    "copy CUDA uses, and checks its hash. It's the only thing that uses the network.\n"
    "\n"
    "  -o, --output FILE|DIR   output path (default: INPUT's name + _nobg, next to it)\n"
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
    "      --model NAME|PATH   general or lite (the cached models), or an .onnx file\n"
    "                          (default: general)\n"
    "      --device auto|cpu|cuda|tensorrt|dml\n"
    "                          where the model runs; auto tries TensorRT, CUDA, DirectML,\n"
    "                          then the CPU (default: auto)\n"
    "      --precision fp32|fp16\n"
    "                          model precision on the GPU (default: fp32)\n"
    "      --params FILE       refinement settings to use instead of the built-in ones\n"
    "      --png-level N       zlib level 0-9 for PNG and TIFF, lossless preset for WebP\n"
    "                          (default: 2)\n"
    "      --threads N         threads for inference and refinement (default: all cores)\n"
    "      --max-megapixels N  refuse images larger than this (default: 64)\n"
    "      --recursive         with a folder, take its subfolders too, mirrored in OUTPUT_DIR\n"
    "      --overwrite         replace OUTPUT if it exists (default: leave it and skip)\n"
    "      --timings           print stage times and peak memory as JSON on stderr\n"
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
  if (name == "dml") return Device::DirectML;
  return std::nullopt;
}

std::optional<Refine> refine_named(const std::string& name) {
  if (name == "full") return Refine::Full;
  if (name == "colors") return Refine::Colors;
  if (name == "none") return Refine::None;
  return std::nullopt;
}

Precision parse_precision(const std::string& p) {
  if (p != "fp32" && p != "fp16") bad_args("--precision needs fp32 or fp16, got '" + p + "'");
  return p == "fp16" ? Precision::Fp16 : Precision::Fp32;
}

// download-model [general|lite] [--precision fp16]
Args parse_download(int argc, char** argv) {
  Args args;
  args.action = Action::DownloadModel;
  args.download = "general";
  bool named = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      args.action = Action::Help;
      return args;
    } else if (arg == "--precision") {
      if (i + 1 >= argc) bad_args("--precision needs a value");
      args.options.precision = parse_precision(argv[++i]);
    } else if (arg.rfind("--precision=", 0) == 0) {
      args.options.precision = parse_precision(arg.substr(arg.find('=') + 1));
    } else if (!named && (arg == "general" || arg == "lite")) {
      args.download = arg;
      named = true;
    } else {
      bad_args("download-model takes general or lite and --precision, got '" + arg + "'");
    }
  }
  return args;
}

}  // namespace

Args parse_args(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "download-model") return parse_download(argc, argv);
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
      if (!device) bad_args("--device needs auto, cpu, cuda, tensorrt or dml, got '" + name + "'");
      o.device = *device;
    } else if (arg == "--precision") {
      o.precision = parse_precision(take_value());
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
    } else if (arg == "--recursive") {
      flag(args.recursive);
    } else if (arg == "--timings") {
      flag(args.timings);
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
  if (fs::is_directory(in)) {
    // Batch mode. The outputs can't go inside the input folder, where the
    // next run would take them for inputs.
    args.batch = true;
    if (o.output.empty()) bad_args("a folder as INPUT needs -o OUTPUT_DIR");
    if (fs::exists(o.output) && !fs::is_directory(o.output)) bad_args(o.output + " isn't a folder");
    const fs::path a = fs::weakly_canonical(in), b = fs::weakly_canonical(o.output);
    if (std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first == a.end()) {
      bad_args("OUTPUT_DIR can't be INPUT_DIR or inside it");
    }
  } else if (!fs::is_regular_file(in)) {
    bad_args("no such file: " + o.input);
  } else if (args.recursive) {
    bad_args("--recursive needs a folder as INPUT");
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
  if (o.device == Device::Cpu && o.precision == Precision::Fp16) bad_args("--precision fp16 needs a GPU device");
  if (!args.batch) {
    if (o.output.empty()) o.output = default_output_path(o.input, o.format);
    std::error_code ec;
    if (fs::equivalent(in, o.output, ec)) bad_args("OUTPUT would overwrite INPUT");
  }
  return args;
}

}  // namespace bgremove::cli
