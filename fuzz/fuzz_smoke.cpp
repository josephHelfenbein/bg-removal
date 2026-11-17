// Does nothing yet. It's here so -DBGREMOVE_FUZZ=ON has something to build
// until the decoder fuzz targets exist.
#include <cstddef>
#include <cstdint>

#include "bgremove/version.hpp"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t*, size_t) {
  (void)bgremove::version();
  return 0;
}
