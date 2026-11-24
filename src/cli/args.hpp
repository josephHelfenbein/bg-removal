#pragma once

#include <string>

#include "bgremove/pipeline.hpp"

namespace bgremove::cli {

enum class Action { Run, Help, Version, DownloadModel };

struct Args {
  Action action = Action::Run;
  Options options;
  bool batch = false;  // INPUT is a folder and OUTPUT the folder to write to
  bool recursive = false;  // batch mode takes subfolders too
  std::string download;  // the model download-model fetches
  std::string params_file;  // empty means the built-in settings
  int png_level = -1;       // -1 means whatever the params say
  bool timings = false;
};

// Fills in the output format and path when they weren't given. Throws
// Error(BadArgs) with a message for the user.
Args parse_args(int argc, char** argv);

extern const char* const kUsage;

}  // namespace bgremove::cli
