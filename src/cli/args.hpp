#pragma once

#include "bgremove/pipeline.hpp"

namespace bgremove::cli {

enum class Action { Run, Help, Version };

struct Args {
  Action action = Action::Run;
  Options options;
  bool timings = false;
};

// Fills in the default output path. Throws Error(BadArgs) with a message for the user.
Args parse_args(int argc, char** argv);

extern const char* const kUsage;

}  // namespace bgremove::cli
