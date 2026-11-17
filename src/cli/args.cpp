#include "cli/args.hpp"

#include <cstdlib>
#include <filesystem>
#include <string>

#include "bgremove/error.hpp"

namespace bgremove::cli {
namespace fs = std::filesystem;

const char* const kUsage =
    "usage: bgremove INPUT [-o OUTPUT] [options]\n"
    "\n"
    "Removes the background from INPUT (JPEG, PNG, WebP or TIFF) and writes a PNG\n"
    "with alpha.\n"
    "\n"
    "  -o, --output FILE       output path (default: INPUT's name + _nobg.png, next to it)\n"
    "      --model NAME|PATH   \"general\" (the cached model) or an .onnx file\n"
    "      --no-refine         plain upsampled alpha and source colors\n"
    "      --threads N         threads for inference and compositing (default: all cores)\n"
    "      --max-megapixels N  refuse images larger than this (default: 64)\n"
    "      --overwrite         replace OUTPUT if it exists (default: leave it and skip)\n"
    "      --timings           print stage times and peak memory as JSON on stderr\n"
    "  -h, --help\n"
    "      --version\n";

namespace {

[[noreturn]] void bad_args(const std::string& message) { throw Error(ErrorKind::BadArgs, message); }

double positive_number(const std::string& flag, const std::string& value) {
  char* end = nullptr;
  const double v = std::strtod(value.c_str(), &end);
  if (value.empty() || *end != '\0' || !(v > 0)) bad_args(flag + " needs a positive number, got '" + value + "'");
  return v;
}

}  // namespace

Args parse_args(int argc, char** argv) {
  Args args;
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
    auto no_value = [&] {
      if (inline_value) bad_args(arg + " doesn't take a value");
    };

    if (arg == "-h" || arg == "--help") {
      args.action = Action::Help;
      return args;
    } else if (arg == "--version") {
      args.action = Action::Version;
      return args;
    } else if (arg == "-o" || arg == "--output") {
      args.options.output = take_value();
    } else if (arg == "--model") {
      args.options.model = take_value();
    } else if (arg == "--threads") {
      const double n = positive_number(arg, take_value());
      if (n != int(n)) bad_args("--threads needs a whole number");
      args.options.threads = int(n);
    } else if (arg == "--max-megapixels") {
      args.options.max_megapixels = positive_number(arg, take_value());
    } else if (arg == "--no-refine") {
      no_value();
      args.options.no_refine = true;
    } else if (arg == "--overwrite") {
      no_value();
      args.options.overwrite = true;
    } else if (arg == "--timings") {
      no_value();
      args.timings = true;
    } else if (arg.size() > 1 && arg[0] == '-') {
      bad_args("unknown option " + arg);
    } else if (!args.options.input.empty()) {
      bad_args("only one input is supported, got '" + args.options.input + "' and '" + arg + "'");
    } else {
      args.options.input = arg;
    }
  }

  if (args.options.input.empty()) bad_args("no input given");
  const fs::path in(args.options.input);
  if (fs::is_directory(in)) bad_args("batch mode (a directory as INPUT) isn't implemented yet");
  if (!fs::is_regular_file(in)) bad_args("no such file: " + args.options.input);
  if (args.options.output.empty()) args.options.output = default_output_path(args.options.input);
  if (fs::path(args.options.output).extension() != ".png") {
    bad_args("only PNG output is supported for now, so OUTPUT has to end in .png");
  }
  std::error_code ec;
  if (fs::equivalent(in, args.options.output, ec)) bad_args("OUTPUT would overwrite INPUT");
  return args;
}

}  // namespace bgremove::cli
