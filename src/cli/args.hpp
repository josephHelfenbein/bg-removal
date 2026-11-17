#pragma once

#include <string>

#include "bgremove/pipeline.hpp"

namespace bgremove::cli {

enum class Action { Run, Help, Version };

struct Args {
  Action action = Action::Run;
  Options options;
  std::string params_file;  // empty means the built-in settings
  int png_level = -1;       // -1 means whatever the params say
  bool timings = false;
};

// Fills in the output format and path when they weren't given. Throws
// Error(BadArgs) with a message for the user.
Args parse_args(int argc, char** argv);

extern const char* const kUsage;

}  // namespace bgremove::cli
