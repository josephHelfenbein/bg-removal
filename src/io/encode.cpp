#include "io/encode.hpp"

#include <spng.h>

#include <cerrno>
#include <cstring>

#include "bgremove/error.hpp"

namespace bgremove {

PngWriter::PngWriter(const std::string& path, int width, int height, int samples, int bits,
                     const std::vector<uint8_t>& icc, const std::vector<uint8_t>& exif, int zlib_level,
                     void (*warn)(const std::string&))
    : path_(path),
      partial_(path + ".partial"),
      row_bytes_(size_t(width) * samples * (bits / 8)),
      rows_left_(height) {
  try {
    open(width, height, samples, bits, icc, exif, zlib_level, warn);
  } catch (...) {
    cleanup();
    throw;
  }
}

void PngWriter::open(int width, int height, int samples, int bits, const std::vector<uint8_t>& icc,
                     const std::vector<uint8_t>& exif, int zlib_level, void (*warn)(const std::string&)) {
  file_ = std::fopen(partial_.c_str(), "wb");
  if (!file_) fail("can't create " + partial_ + ": " + std::strerror(errno));
  ctx_ = spng_ctx_new(SPNG_CTX_ENCODER);
  if (!ctx_) fail("can't start the PNG encoder");
  spng_set_png_file(ctx_, file_);

  spng_ihdr ihdr{};
  ihdr.width = uint32_t(width);
  ihdr.height = uint32_t(height);
  ihdr.bit_depth = uint8_t(bits);
  switch (samples) {
    case 1: ihdr.color_type = SPNG_COLOR_TYPE_GRAYSCALE; break;
    case 2: ihdr.color_type = SPNG_COLOR_TYPE_GRAYSCALE_ALPHA; break;
    case 3: ihdr.color_type = SPNG_COLOR_TYPE_TRUECOLOR; break;
    default: ihdr.color_type = SPNG_COLOR_TYPE_TRUECOLOR_ALPHA; break;
  }
  if (int e = spng_set_ihdr(ctx_, &ihdr)) fail("bad PNG header", e);
  if (int e = spng_set_option(ctx_, SPNG_IMG_COMPRESSION_LEVEL, zlib_level)) fail("bad zlib level", e);

  if (!icc.empty()) {
    spng_iccp iccp{};
    std::strcpy(iccp.profile_name, "ICC Profile");
    iccp.profile_len = icc.size();
    iccp.profile = const_cast<char*>(reinterpret_cast<const char*>(icc.data()));
    if (spng_set_iccp(ctx_, &iccp) != 0 && warn) warn("couldn't embed the ICC profile in the PNG");
  }
  if (!exif.empty()) {
    spng_exif ex{};
    ex.length = exif.size();
    ex.data = const_cast<char*>(reinterpret_cast<const char*>(exif.data()));
    // libspng rejects blocks that don't start with a TIFF header.
    if (spng_set_exif(ctx_, &ex) != 0 && warn) warn("couldn't copy the EXIF data, it looks malformed");
  }
  if (int e = spng_encode_image(ctx_, nullptr, 0, SPNG_FMT_PNG, SPNG_ENCODE_PROGRESSIVE | SPNG_ENCODE_FINALIZE)) {
    fail("can't start writing " + path_, e);
  }
}

PngWriter::~PngWriter() { cleanup(); }

void PngWriter::cleanup() {
  if (ctx_) spng_ctx_free(ctx_);
  if (file_) std::fclose(file_);
  ctx_ = nullptr;
  file_ = nullptr;
  if (!done_) std::remove(partial_.c_str());
}

void PngWriter::write_row(const void* row) {
  if (rows_left_ <= 0) fail("too many rows for " + path_);
  const int e = spng_encode_row(ctx_, row, row_bytes_);
  --rows_left_;
  if (e != 0 && !(e == SPNG_EOI && rows_left_ == 0)) fail("can't write " + path_, e);
}

void PngWriter::finish() {
  if (rows_left_ != 0) fail("not all rows were written to " + path_);
  spng_ctx_free(ctx_);
  ctx_ = nullptr;
  const bool flushed = std::fflush(file_) == 0 && !std::ferror(file_);
  const bool closed = std::fclose(file_) == 0;
  file_ = nullptr;
  if (!flushed || !closed) fail("can't write " + path_ + ": " + std::strerror(errno));
  if (std::rename(partial_.c_str(), path_.c_str()) != 0) {
    fail("can't move " + partial_ + " to " + path_ + ": " + std::strerror(errno));
  }
  done_ = true;
}

void PngWriter::fail(const std::string& what, int spng_error) {
  throw Error(ErrorKind::Output, spng_error ? what + " (" + spng_strerror(spng_error) + ")" : what);
}

}  // namespace bgremove
