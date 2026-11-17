#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bgremove {

// A decoded image: row-major, interleaved samples with alpha last. 16-bit
// samples are host-endian uint16_t. EXIF orientation has already been applied
// to the pixels; `exif` is kept as found in the file, minus any "Exif\0\0"
// prefix, so the encoder can copy it with the orientation reset.
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;  // color channels: 1 (gray) or 3 (RGB)
  bool has_alpha = false;
  int bits = 8;      // 8 or 16
  std::vector<uint8_t> pixels;
  std::vector<uint8_t> icc;
  std::vector<uint8_t> exif;

  int samples() const { return channels + (has_alpha ? 1 : 0); }
  int bytes_per_sample() const { return bits / 8; }
  int maxval() const { return bits == 16 ? 65535 : 255; }
  size_t row_bytes() const { return size_t(width) * samples() * bytes_per_sample(); }

  void allocate() { pixels.assign(row_bytes() * size_t(height), 0); }

  template <class T>
  const T* row(int y) const {
    return reinterpret_cast<const T*>(pixels.data() + row_bytes() * size_t(y));
  }
  template <class T>
  T* row(int y) {
    return reinterpret_cast<T*>(pixels.data() + row_bytes() * size_t(y));
  }
};

}  // namespace bgremove
