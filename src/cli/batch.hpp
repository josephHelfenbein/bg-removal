#pragma once

#include <string>
#include <vector>

#include "bgremove/params.hpp"
#include "cli/args.hpp"

namespace bgremove::cli {

// The .jpg, .jpeg, .png, .webp, .tif and .tiff files in options.input (and its
// subfolders, if recursive), sorted, each with its output at
// options.output/<subfolder>/<stem>_nobg.<ext>. Throws Error(BadArgs) if two
// inputs would write the same output, like a.jpg and a.png.
std::vector<BatchItem> list_batch(const Options& options, bool recursive);

// Batch mode: every image through one model session, carrying on after
// failures, with a line per file and a summary on stderr. Returns 1 if any
// file failed, else 0 (written or skipped).
int run_batch(const Args& args, const Params& params);

}  // namespace bgremove::cli
