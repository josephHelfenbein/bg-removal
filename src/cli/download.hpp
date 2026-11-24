#pragma once

#include <string>

#include "bgremove/pipeline.hpp"

namespace bgremove::cli {

// bgremove download-model: fetches the named model (or its FP16 copy) from the
// build's URL into the model cache directory and checks its SHA-256 against
// tools/MODEL.lock. A file with the wrong hash is deleted, never kept. An
// interrupted download is resumed from its .partial file next time, or
// restarted if the server can't resume. This is the only network access
// bgremove has. Returns the exit code; throws Error.
int download_model(const std::string& name, Precision precision);

}  // namespace bgremove::cli
