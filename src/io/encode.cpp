#include "io/encode.hpp"

#include <spng.h>
#include <tiffio.h>
#include <webp/encode.h>
#include <webp/mux.h>

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "bgremove/error.hpp"

namespace bgremove {
namespace {

[[noreturn]] void output_error(const std::string& message) { throw Error(ErrorKind::Output, message); }

std::string os_error() { return std::strerror(errno); }

// The `path`.partial file every writer works on, renamed into place by commit().
class PartialFile {
 public:
  explicit PartialFile(const std::string& path) : path_(path), partial_(path + ".partial") {}
  ~PartialFile() {
    if (!committed_) std::remove(partial_.c_str());
  }
  const std::string& path() const { return path_; }
  const std::string& partial() const { return partial_; }
  void commit() {
    if (std::rename(partial_.c_str(), path_.c_str()) != 0) {
      output_error("can't move " + partial_ + " to " + path_ + ": " + os_error());
    }
    committed_ = true;
  }

 private:
  std::string path_, partial_;
  bool committed_ = false;
};

class PngWriter : public ImageWriter {
 public:
  PngWriter(const OutputSpec& spec, void (*warn)(const std::string&))
      : file_(spec.path), row_bytes_(size_t(spec.width) * spec.samples * (spec.bits / 8)), rows_left_(spec.height) {
    fp_ = std::fopen(file_.partial().c_str(), "wb");
    if (!fp_) output_error("can't create " + file_.partial() + ": " + os_error());
    ctx_ = spng_ctx_new(SPNG_CTX_ENCODER);
    if (!ctx_) fail("can't start the PNG encoder");
    spng_set_png_file(ctx_, fp_);

    spng_ihdr ihdr{};
    ihdr.width = uint32_t(spec.width);
    ihdr.height = uint32_t(spec.height);
    ihdr.bit_depth = uint8_t(spec.bits);
    const uint8_t types[] = {SPNG_COLOR_TYPE_GRAYSCALE, SPNG_COLOR_TYPE_GRAYSCALE_ALPHA, SPNG_COLOR_TYPE_TRUECOLOR,
                             SPNG_COLOR_TYPE_TRUECOLOR_ALPHA};
    ihdr.color_type = types[spec.samples - 1];
    if (int e = spng_set_ihdr(ctx_, &ihdr)) fail("bad PNG header", e);
    if (int e = spng_set_option(ctx_, SPNG_IMG_COMPRESSION_LEVEL, spec.level)) fail("bad zlib level", e);
    if (!spec.icc.empty()) {
      spng_iccp iccp{};
      std::strcpy(iccp.profile_name, "ICC Profile");
      iccp.profile_len = spec.icc.size();
      iccp.profile = const_cast<char*>(reinterpret_cast<const char*>(spec.icc.data()));
      if (spng_set_iccp(ctx_, &iccp) != 0 && warn) warn("couldn't embed the ICC profile in the PNG");
    }
    if (!spec.exif.empty()) {
      spng_exif ex{};
      ex.length = spec.exif.size();
      ex.data = const_cast<char*>(reinterpret_cast<const char*>(spec.exif.data()));
      // libspng rejects blocks that don't start with a TIFF header.
      if (spng_set_exif(ctx_, &ex) != 0 && warn) warn("couldn't copy the EXIF data, it looks malformed");
    }
    if (int e = spng_encode_image(ctx_, nullptr, 0, SPNG_FMT_PNG, SPNG_ENCODE_PROGRESSIVE | SPNG_ENCODE_FINALIZE)) {
      fail("can't start writing " + file_.path(), e);
    }
  }

  ~PngWriter() override { close(); }

  void write_row(const void* row) override {
    if (rows_left_ <= 0) fail("too many rows for " + file_.path());
    const int e = spng_encode_row(ctx_, row, row_bytes_);
    --rows_left_;
    if (e != 0 && !(e == SPNG_EOI && rows_left_ == 0)) fail("can't write " + file_.path(), e);
  }

  void finish() override {
    if (rows_left_ != 0) fail("not all rows were written to " + file_.path());
    spng_ctx_free(ctx_);
    ctx_ = nullptr;
    const bool ok = std::fflush(fp_) == 0 && !std::ferror(fp_);
    const bool closed = std::fclose(fp_) == 0;
    fp_ = nullptr;
    if (!ok || !closed) fail("can't write " + file_.path() + ": " + os_error());
    file_.commit();
  }

 private:
  void close() {
    if (ctx_) spng_ctx_free(ctx_);
    if (fp_) std::fclose(fp_);
    ctx_ = nullptr;
    fp_ = nullptr;
  }
  [[noreturn]] void fail(const std::string& what, int spng_error = 0) {
    close();
    output_error(spng_error ? what + " (" + spng_strerror(spng_error) + ")" : what);
  }

  PartialFile file_;
  size_t row_bytes_;
  int rows_left_;
  FILE* fp_ = nullptr;
  spng_ctx* ctx_ = nullptr;
};

int tiff_error(TIFF*, void* user, const char* module, const char* fmt, va_list ap) {
  char buf[512];
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  auto* message = static_cast<std::string*>(user);
  if (message->empty()) *message = std::string(module ? module : "libtiff") + ": " + buf;
  return 1;
}

int tiff_ignore(TIFF*, void*, const char*, const char*, va_list) { return 1; }

class TiffWriter : public ImageWriter {
 public:
  TiffWriter(const OutputSpec& spec, void (*warn)(const std::string&)) : file_(spec.path), height_(spec.height) {
    TIFFOpenOptions* opts = TIFFOpenOptionsAlloc();
    TIFFOpenOptionsSetErrorHandlerExtR(opts, tiff_error, &error_);
    TIFFOpenOptionsSetWarningHandlerExtR(opts, tiff_ignore, nullptr);
    // Classic TIFF stops at 4 GB; switch to BigTIFF before getting close.
    const double raw = double(spec.width) * spec.height * spec.samples * (spec.bits / 8);
    tif_ = TIFFOpenExt(file_.partial().c_str(), raw > 3.5e9 ? "w8" : "w", opts);
    TIFFOpenOptionsFree(opts);
    if (!tif_) output_error("can't create " + file_.partial() + ": " + error_);

    const bool color = spec.samples >= 3, alpha = spec.samples == 2 || spec.samples == 4;
    TIFFSetField(tif_, TIFFTAG_IMAGEWIDTH, uint32_t(spec.width));
    TIFFSetField(tif_, TIFFTAG_IMAGELENGTH, uint32_t(spec.height));
    TIFFSetField(tif_, TIFFTAG_SAMPLESPERPIXEL, uint16_t(spec.samples));
    TIFFSetField(tif_, TIFFTAG_BITSPERSAMPLE, uint16_t(spec.bits));
    TIFFSetField(tif_, TIFFTAG_PHOTOMETRIC, color ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif_, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif_, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif_, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif_, TIFFTAG_ZIPQUALITY, spec.level);
    TIFFSetField(tif_, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    TIFFSetField(tif_, TIFFTAG_ROWSPERSTRIP, TIFFDefaultStripSize(tif_, 0));
    if (alpha) {
      const uint16_t extra = EXTRASAMPLE_UNASSALPHA;
      TIFFSetField(tif_, TIFFTAG_EXTRASAMPLES, uint16_t(1), &extra);
    }
    if (!spec.icc.empty()) TIFFSetField(tif_, TIFFTAG_ICCPROFILE, uint32_t(spec.icc.size()), spec.icc.data());
    if (!spec.exif.empty() && warn) warn("EXIF isn't copied into TIFF output");
  }

  ~TiffWriter() override {
    if (tif_) TIFFClose(tif_);
  }

  void write_row(const void* row) override {
    if (row_ >= height_) output_error("too many rows for " + file_.path());
    if (TIFFWriteScanline(tif_, const_cast<void*>(row), uint32_t(row_++), 0) < 0) {
      output_error("can't write " + file_.path() + ": " + error_);
    }
  }

  void finish() override {
    if (row_ != height_) output_error("not all rows were written to " + file_.path());
    const bool flushed = TIFFFlush(tif_) == 1;
    TIFFClose(tif_);
    tif_ = nullptr;
    if (!flushed || !error_.empty()) output_error("can't write " + file_.path() + ": " + error_);
    file_.commit();
  }

 private:
  PartialFile file_;
  int height_;
  int row_ = 0;
  std::string error_;
  TIFF* tif_ = nullptr;
};

class WebpWriter : public ImageWriter {
 public:
  explicit WebpWriter(const OutputSpec& spec) : spec_(spec), file_(spec.path) {
    if (spec.width > WEBP_MAX_DIMENSION || spec.height > WEBP_MAX_DIMENSION) {
      output_error("WebP can't hold images over " + std::to_string(WEBP_MAX_DIMENSION) +
                   " pixels on a side; use PNG or TIFF");
    }
    if (spec.bits != 8) output_error("WebP output is 8-bit only");
    alpha_ = spec.samples == 2 || spec.samples == 4;
    out_samples_ = alpha_ ? 4 : 3;
    pixels_.resize(size_t(spec.width) * spec.height * out_samples_);
    // Fail on an unwritable path now rather than after encoding.
    FILE* fp = std::fopen(file_.partial().c_str(), "wb");
    if (!fp) output_error("can't create " + file_.partial() + ": " + os_error());
    std::fclose(fp);
  }

  void write_row(const void* row) override {
    if (row_ >= spec_.height) output_error("too many rows for " + file_.path());
    const auto* in = static_cast<const uint8_t*>(row);
    uint8_t* out = &pixels_[size_t(row_++) * spec_.width * out_samples_];
    const bool gray = spec_.samples <= 2;
    for (int x = 0; x < spec_.width; ++x, in += spec_.samples, out += out_samples_) {
      for (int c = 0; c < 3; ++c) out[c] = in[gray ? 0 : c];
      if (alpha_) out[3] = in[spec_.samples - 1];
    }
  }

  void finish() override {
    if (row_ != spec_.height) output_error("not all rows were written to " + file_.path());
    WebPConfig config;
    WebPPicture picture;
    if (!WebPConfigInit(&config) || !WebPConfigLosslessPreset(&config, spec_.level) || !WebPPictureInit(&picture)) {
      output_error("can't set up the WebP encoder");
    }
    config.exact = 1;  // keep the RGB of transparent pixels (0) as written
    picture.use_argb = 1;
    picture.width = spec_.width;
    picture.height = spec_.height;
    const int stride = spec_.width * out_samples_;
    const bool imported = alpha_ ? WebPPictureImportRGBA(&picture, pixels_.data(), stride)
                                 : WebPPictureImportRGB(&picture, pixels_.data(), stride);
    std::vector<uint8_t>().swap(pixels_);  // the picture has its own copy now
    WebPMemoryWriter memory;
    WebPMemoryWriterInit(&memory);
    picture.writer = WebPMemoryWrite;
    picture.custom_ptr = &memory;
    const bool encoded = imported && WebPEncode(&config, &picture);
    const int error = picture.error_code;
    WebPPictureFree(&picture);
    if (!encoded) {
      WebPMemoryWriterClear(&memory);
      output_error("WebP encoding failed (error " + std::to_string(error) + ")");
    }

    WebPData image{memory.mem, memory.size}, assembled{nullptr, 0};
    WebPMux* mux = WebPMuxNew();
    bool ok = mux && WebPMuxSetImage(mux, &image, 0) == WEBP_MUX_OK;
    if (ok && !spec_.icc.empty()) {
      WebPData icc{spec_.icc.data(), spec_.icc.size()};
      ok = WebPMuxSetChunk(mux, "ICCP", &icc, 0) == WEBP_MUX_OK;
    }
    if (ok && !spec_.exif.empty()) {
      WebPData exif{spec_.exif.data(), spec_.exif.size()};
      ok = WebPMuxSetChunk(mux, "EXIF", &exif, 0) == WEBP_MUX_OK;
    }
    ok = ok && WebPMuxAssemble(mux, &assembled) == WEBP_MUX_OK;
    WebPMuxDelete(mux);
    WebPMemoryWriterClear(&memory);
    if (!ok) {
      WebPDataClear(&assembled);
      output_error("can't assemble the WebP file");
    }

    FILE* fp = std::fopen(file_.partial().c_str(), "wb");
    const bool written = fp && std::fwrite(assembled.bytes, 1, assembled.size, fp) == assembled.size;
    const bool closed = fp && std::fclose(fp) == 0;
    WebPDataClear(&assembled);
    if (!written || !closed) output_error("can't write " + file_.path() + ": " + os_error());
    file_.commit();
  }

 private:
  OutputSpec spec_;
  PartialFile file_;
  bool alpha_ = false;
  int out_samples_ = 4;
  int row_ = 0;
  std::vector<uint8_t> pixels_;
};

}  // namespace

std::unique_ptr<ImageWriter> open_writer(const OutputSpec& spec, void (*warn)(const std::string&)) {
  switch (spec.format) {
    case OutputFormat::Png: return std::make_unique<PngWriter>(spec, warn);
    case OutputFormat::Tiff: return std::make_unique<TiffWriter>(spec, warn);
    case OutputFormat::Webp: return std::make_unique<WebpWriter>(spec);
  }
  return nullptr;
}

}  // namespace bgremove
