// One libFuzzer target per decoder; CMake builds this file once per format
// with FUZZ_FORMAT_<name> defined.
#include <cstddef>
#include <cstdint>

#include "bgremove/error.hpp"
#include "io/decode.hpp"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  bgremove::DecodeOptions options;
  options.max_megapixels = 4;  // keeps memory use reasonable under ASan
  int orientation = 1;
  try {
#if defined(FUZZ_FORMAT_jpeg)
    bgremove::decode_jpeg(data, size, options, &orientation);
#elif defined(FUZZ_FORMAT_png)
    bgremove::decode_png(data, size, options, &orientation);
#elif defined(FUZZ_FORMAT_webp)
    bgremove::decode_webp(data, size, options, &orientation);
#elif defined(FUZZ_FORMAT_tiff)
    bgremove::decode_tiff(data, size, options, &orientation);
#else
#error "define FUZZ_FORMAT_jpeg, _png, _webp or _tiff"
#endif
  } catch (const bgremove::Error&) {
  }
  return 0;
}
