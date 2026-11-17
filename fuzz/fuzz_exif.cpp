// The EXIF parser and the JPEG marker scanner, which read untrusted offsets.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "io/metadata.hpp"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  std::vector<uint8_t> block(data, data + size);
  bgremove::strip_exif_prefix(block);
  (void)bgremove::exif_orientation(block);
  (void)bgremove::exif_with_orientation(block, 1);
  (void)bgremove::scan_jpeg_metadata(data, size);
  return 0;
}
