#include "io/encode.hpp"

#include <zlib-ng.h>
#include <tiffio.h>
#include <webp/encode.h>
#include <webp/mux.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "bgremove/error.hpp"
#include "parallel.hpp"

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

void put32(std::vector<uint8_t>& out, uint32_t v) {
  for (int shift = 24; shift >= 0; shift -= 8) out.push_back(uint8_t(v >> shift));
}

// The five PNG filters on one row of bytes; prev is the row above (zeros for
// the first row) and bpp the bytes per pixel.
void filter_row(int type, const uint8_t* row, const uint8_t* prev, size_t n, int bpp, uint8_t* out) {
  for (size_t i = 0; i < n; ++i) {
    const int a = i >= size_t(bpp) ? row[i - bpp] : 0, b = prev[i], c = i >= size_t(bpp) ? prev[i - bpp] : 0;
    int pred = 0;
    switch (type) {
      case 1: pred = a; break;
      case 2: pred = b; break;
      case 3: pred = (a + b) / 2; break;
      case 4: {
        const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        break;
      }
      default: break;
    }
    out[i] = uint8_t(row[i] - pred);
  }
}

// libpng's heuristic: the filter whose output, read as signed bytes, has the
// smallest sum of absolute values. Writes the filter byte and the row.
void best_filter(const uint8_t* row, const uint8_t* prev, size_t n, int bpp, uint8_t* out, uint8_t* scratch) {
  uint64_t best_sum = UINT64_MAX;
  for (int type = 0; type < 5; ++type) {
    filter_row(type, row, prev, n, bpp, scratch);
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += uint64_t(std::abs(int(int8_t(scratch[i]))));
    if (sum < best_sum) {
      best_sum = sum;
      out[0] = uint8_t(type);
      std::memcpy(out + 1, scratch, n);
    }
  }
}

// PNG written here rather than with libspng's encoder, so that the image data
// can be compressed on several threads. Rows are filtered with libpng's
// heuristic and deflated in blocks of kBlockRows rows with zlib-ng. Each
// block is a raw deflate stream primed with the 32 KB before it as its
// dictionary and ended with a sync flush; with one zlib header, a final empty
// block and the combined Adler-32 they make an ordinary zlib stream. The block
// size doesn't depend on the thread count, so the bytes don't either.
class PngWriter : public ImageWriter {
 public:
  static constexpr int kBlockRows = 16;
  static constexpr int kBatchBlocks = 16;  // blocks compressed together, one IDAT each batch

  PngWriter(const OutputSpec& spec, void (*warn)(const std::string&))
      : file_(spec.path),
        row_bytes_(size_t(spec.width) * spec.samples * (spec.bits / 8)),
        bpp_(spec.samples * (spec.bits / 8)),
        swap_(spec.bits == 16),
        level_(spec.level),
        threads_(spec.threads),
        rows_left_(spec.height),
        raw_(size_t(kBlockRows) * kBatchBlocks * row_bytes_),
        prev_(row_bytes_, 0) {
    fp_ = std::fopen(file_.partial().c_str(), "wb");
    if (!fp_) output_error("can't create " + file_.partial() + ": " + os_error());
    static const uint8_t signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    write(signature, 8);

    std::vector<uint8_t> ihdr;
    put32(ihdr, uint32_t(spec.width));
    put32(ihdr, uint32_t(spec.height));
    const uint8_t types[] = {0, 4, 2, 6};  // gray, gray+alpha, RGB, RGBA
    ihdr.insert(ihdr.end(), {uint8_t(spec.bits), types[spec.samples - 1], 0, 0, 0});
    chunk("IHDR", ihdr);
    if (!spec.icc.empty()) {
      // "ICC Profile", as Pillow names it, then compression method 0.
      std::vector<uint8_t> iccp = {'I', 'C', 'C', ' ', 'P', 'r', 'o', 'f', 'i', 'l', 'e', 0, 0};
      size_t n = zng_compressBound(spec.icc.size());
      iccp.resize(iccp.size() + n);
      if (zng_compress2(&iccp[13], &n, spec.icc.data(), spec.icc.size(), 9) != Z_OK) fail("can't compress the ICC profile");
      iccp.resize(13 + n);
      chunk("iCCP", iccp);
    }
    if (!spec.exif.empty()) {
      // eXIf has to start with a TIFF header; libspng refuses to read it otherwise.
      const bool tiff = spec.exif.size() >= 8 && (std::memcmp(spec.exif.data(), "II*\0", 4) == 0 ||
                                                  std::memcmp(spec.exif.data(), "MM\0*", 4) == 0);
      if (tiff) chunk("eXIf", spec.exif);
      else if (warn) warn("couldn't copy the EXIF data, it looks malformed");
    }

    // The zlib header: deflate with a 32 KB window, FLEVEL from the level.
    const int flevel = level_ <= 1 ? 0 : level_ <= 5 ? 1 : level_ == 6 ? 2 : 3;
    const int flg = flevel << 6;
    idat_ = {0x78, uint8_t(flg + 31 - (0x78 * 256 + flg) % 31)};
  }

  ~PngWriter() override {
    if (fp_) std::fclose(fp_);
  }

  void write_row(const void* row) override {
    if (rows_left_ <= 0) fail("too many rows for " + file_.path());
    uint8_t* dst = &raw_[size_t(batch_rows_++) * row_bytes_];
    if (swap_) {
      // PNG stores 16-bit samples big-endian.
      const auto* in = static_cast<const uint16_t*>(row);
      for (size_t i = 0; i < row_bytes_ / 2; ++i) {
        dst[2 * i] = uint8_t(in[i] >> 8);
        dst[2 * i + 1] = uint8_t(in[i]);
      }
    } else {
      std::memcpy(dst, row, row_bytes_);
    }
    --rows_left_;
    if (batch_rows_ == kBlockRows * kBatchBlocks || rows_left_ == 0) flush_batch();
  }

  void finish() override {
    if (rows_left_ != 0) fail("not all rows were written to " + file_.path());
    // A final empty fixed-Huffman block, then the Adler-32 of everything.
    idat_.insert(idat_.end(), {0x03, 0x00});
    put32(idat_, adler_);
    chunk("IDAT", idat_);
    chunk("IEND", {});
    const bool ok = std::fflush(fp_) == 0 && !std::ferror(fp_);
    const bool closed = std::fclose(fp_) == 0;
    fp_ = nullptr;
    if (!ok || !closed) fail("can't write " + file_.path() + ": " + os_error());
    file_.commit();
  }

 private:
  struct Block {
    std::vector<uint8_t> filtered, compressed;
  };

  void flush_batch() {
    const int blocks = (batch_rows_ + kBlockRows - 1) / kBlockRows;
    const size_t line = row_bytes_ + 1;
    blocks_.resize(kBatchBlocks);
    // Filtering first, since each block's dictionary is the end of the
    // previous block's filtered bytes.
    parallel_for(0, blocks, threads_, [&](int lo, int hi) {
      std::vector<uint8_t> scratch(row_bytes_);
      for (int b = lo; b < hi; ++b) {
        const int r0 = b * kBlockRows, r1 = std::min(batch_rows_, r0 + kBlockRows);
        Block& block = blocks_[b];
        block.filtered.resize(size_t(r1 - r0) * line);
        for (int r = r0; r < r1; ++r) {
          const uint8_t* row = &raw_[size_t(r) * row_bytes_];
          const uint8_t* prev = r == 0 ? prev_.data() : row - row_bytes_;
          uint8_t* out = &block.filtered[size_t(r - r0) * line];
          if (level_ == 0) {
            out[0] = 0;
            std::memcpy(out + 1, row, row_bytes_);
          } else {
            best_filter(row, prev, row_bytes_, bpp_, out, scratch.data());
          }
        }
      }
    });
    std::memcpy(prev_.data(), &raw_[size_t(batch_rows_ - 1) * row_bytes_], row_bytes_);

    std::atomic<bool> failed{false};
    parallel_for(0, blocks, threads_, [&](int lo, int hi) {
      for (int b = lo; b < hi; ++b) {
        const std::vector<uint8_t>& dict = b == 0 ? tail_ : blocks_[b - 1].filtered;
        if (!deflate_block(blocks_[b], dict)) failed = true;
      }
    });
    if (failed) fail("deflate failed for " + file_.path());

    for (int b = 0; b < blocks; ++b) {
      const Block& block = blocks_[b];
      adler_ = uint32_t(zng_adler32_combine(adler_, zng_adler32(1, block.filtered.data(), block.filtered.size()),
                                            block.filtered.size()));
      idat_.insert(idat_.end(), block.compressed.begin(), block.compressed.end());
    }
    const std::vector<uint8_t>& last = blocks_[blocks - 1].filtered;
    tail_.assign(last.end() - std::min<size_t>(last.size(), 32768), last.end());
    chunk("IDAT", idat_);
    idat_.clear();
    batch_rows_ = 0;
  }

  bool deflate_block(Block& block, const std::vector<uint8_t>& dict) const {
    zng_stream z{};
    if (zng_deflateInit2(&z, level_, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) return false;
    const size_t d = std::min<size_t>(dict.size(), 32768);
    bool ok = d == 0 || zng_deflateSetDictionary(&z, dict.data() + dict.size() - d, uint32_t(d)) == Z_OK;
    block.compressed.resize(zng_deflateBound(&z, block.filtered.size()) + 16);
    z.next_in = block.filtered.data();
    z.avail_in = uint32_t(block.filtered.size());
    z.next_out = block.compressed.data();
    z.avail_out = uint32_t(block.compressed.size());
    // Output space left over means the flush finished.
    ok = ok && zng_deflate(&z, Z_SYNC_FLUSH) == Z_OK && z.avail_in == 0 && z.avail_out > 0;
    block.compressed.resize(block.compressed.size() - z.avail_out);
    zng_deflateEnd(&z);
    return ok;
  }

  void write(const void* data, size_t n) {
    if (n && std::fwrite(data, 1, n, fp_) != n) fail("can't write " + file_.path() + ": " + os_error());
  }

  void chunk(const char* type, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> head;
    put32(head, uint32_t(data.size()));
    head.insert(head.end(), type, type + 4);
    // crc32() with a null buffer returns the initial value, so skip it for IEND.
    uint32_t crc = uint32_t(zng_crc32(0, head.data() + 4, 4));
    if (!data.empty()) crc = uint32_t(zng_crc32(crc, data.data(), data.size()));
    write(head.data(), head.size());
    write(data.data(), data.size());
    std::vector<uint8_t> tail;
    put32(tail, crc);
    write(tail.data(), 4);
  }

  [[noreturn]] void fail(const std::string& what) {
    if (fp_) std::fclose(fp_);
    fp_ = nullptr;
    output_error(what);
  }

  PartialFile file_;
  size_t row_bytes_;
  int bpp_;
  bool swap_;
  int level_;
  int threads_;
  int rows_left_;
  int batch_rows_ = 0;
  std::vector<uint8_t> raw_, prev_, tail_, idat_;
  std::vector<Block> blocks_;
  uint32_t adler_ = 1;
  FILE* fp_ = nullptr;
};

int tiff_error(TIFF*, void* user, const char* module, const char* fmt, va_list ap) {
  char buf[512];
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  auto* message = static_cast<std::string*>(user);
  if (message->empty()) *message = std::string(module ? module : "libtiff") + ": " + buf;
  return 1;
}

int tiff_ignore(TIFF*, void*, const char*, const char*, va_list) { return 1; }

// Strips are compressed here rather than by libtiff, so that a batch of them
// can be done on several threads: horizontal predictor, then a zlib stream per
// strip with zlib-ng, handed to libtiff as raw strip data.
class TiffWriter : public ImageWriter {
 public:
  static constexpr int kStripRows = 64;
  static constexpr int kBatchStrips = 16;

  TiffWriter(const OutputSpec& spec, void (*warn)(const std::string&))
      : file_(spec.path),
        height_(spec.height),
        row_bytes_(size_t(spec.width) * spec.samples * (spec.bits / 8)),
        samples_(spec.samples),
        bits_(spec.bits),
        level_(spec.level),
        threads_(spec.threads),
        raw_(size_t(kStripRows) * kBatchStrips * row_bytes_),
        compressed_(kBatchStrips) {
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
    TIFFSetField(tif_, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    TIFFSetField(tif_, TIFFTAG_ROWSPERSTRIP, uint32_t(kStripRows));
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
    std::memcpy(&raw_[size_t(batch_rows_++) * row_bytes_], row, row_bytes_);
    ++row_;
    if (batch_rows_ == kStripRows * kBatchStrips || row_ == height_) flush_batch();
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
  // Each sample minus the same sample one pixel to the left, in place.
  template <class T>
  void predict(uint8_t* row) const {
    T* p = reinterpret_cast<T*>(row);
    const size_t n = row_bytes_ / sizeof(T);
    for (size_t i = n; i-- > size_t(samples_);) p[i] = T(p[i] - p[i - samples_]);
  }

  void flush_batch() {
    const int strips = (batch_rows_ + kStripRows - 1) / kStripRows;
    std::atomic<bool> failed{false};
    parallel_for(0, strips, threads_, [&](int lo, int hi) {
      for (int k = lo; k < hi; ++k) {
        const int r0 = k * kStripRows, r1 = std::min(batch_rows_, r0 + kStripRows);
        uint8_t* data = &raw_[size_t(r0) * row_bytes_];
        for (int r = r0; r < r1; ++r) {
          if (bits_ == 16) predict<uint16_t>(&raw_[size_t(r) * row_bytes_]);
          else predict<uint8_t>(&raw_[size_t(r) * row_bytes_]);
        }
        const size_t n = size_t(r1 - r0) * row_bytes_;
        size_t out = zng_compressBound(n);
        compressed_[k].resize(out);
        if (zng_compress2(compressed_[k].data(), &out, data, n, level_) != Z_OK) failed = true;
        compressed_[k].resize(out);
      }
    });
    if (failed) output_error("deflate failed for " + file_.path());
    for (int k = 0; k < strips; ++k) {
      if (TIFFWriteRawStrip(tif_, uint32_t(strip_++), compressed_[k].data(), tmsize_t(compressed_[k].size())) < 0) {
        output_error("can't write " + file_.path() + ": " + error_);
      }
    }
    batch_rows_ = 0;
  }

  PartialFile file_;
  int height_;
  size_t row_bytes_;
  int samples_, bits_, level_, threads_;
  int row_ = 0, batch_rows_ = 0, strip_ = 0;
  std::vector<uint8_t> raw_;
  std::vector<std::vector<uint8_t>> compressed_;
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
