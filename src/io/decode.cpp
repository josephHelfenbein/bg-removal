#include "io/decode.hpp"

#include <spng.h>
#include <tiffio.h>
#include <turbojpeg.h>
#include <webp/decode.h>
#include <webp/mux.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

#include "bgremove/error.hpp"
#include "io/metadata.hpp"

namespace bgremove {
namespace {

[[noreturn]] void bad_input(const std::string& message) { throw Error(ErrorKind::BadInput, message); }

void warn(const DecodeOptions& options, const std::string& message) {
  if (options.warn) options.warn(message);
}

void check_size(uint64_t w, uint64_t h, const DecodeOptions& options) {
  if (w == 0 || h == 0) bad_input("image has zero width or height");
  // Image uses int dimensions; nothing real gets near this.
  if (w > (1u << 24) || h > (1u << 24)) bad_input("image dimensions are out of range");
  const double mp = double(w) * double(h) / 1e6;
  if (mp > options.max_megapixels) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "image is %llux%llu (%.1f MP), over the %g MP limit (--max-megapixels)",
                  static_cast<unsigned long long>(w), static_cast<unsigned long long>(h), mp,
                  options.max_megapixels);
    bad_input(buf);
  }
}

Image new_image(uint32_t w, uint32_t h, int channels, bool alpha, int bits) {
  Image img;
  img.width = int(w);
  img.height = int(h);
  img.channels = channels;
  img.has_alpha = alpha;
  img.bits = bits;
  img.allocate();
  return img;
}

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }

struct TurboJpeg {
  tjhandle h = tj3Init(TJINIT_DECOMPRESS);
  ~TurboJpeg() { tj3Destroy(h); }
  std::string error() const { return tj3GetErrorStr(h); }
};

struct Spng {
  spng_ctx* ctx = spng_ctx_new(0);
  ~Spng() { spng_ctx_free(ctx); }
};

// libspng skips APNG chunks and would quietly decode the first frame.
bool png_is_animated(const uint8_t* d, size_t n) {
  for (size_t pos = 8; pos + 8 <= n;) {
    const uint8_t* type = d + pos + 4;
    if (std::memcmp(type, "acTL", 4) == 0) return true;
    if (std::memcmp(type, "IDAT", 4) == 0) return false;
    pos += 12 + size_t(be32(d + pos));
  }
  return false;
}

struct TiffMemory {
  const uint8_t* data = nullptr;
  toff_t size = 0;
  toff_t pos = 0;
  std::string error;
};

tmsize_t tiff_read(thandle_t h, void* buf, tmsize_t n) {
  auto* m = static_cast<TiffMemory*>(h);
  if (n < 0 || m->pos >= m->size) return 0;
  const toff_t count = std::min<toff_t>(toff_t(n), m->size - m->pos);
  std::memcpy(buf, m->data + m->pos, size_t(count));
  m->pos += count;
  return tmsize_t(count);
}

tmsize_t tiff_write(thandle_t, void*, tmsize_t) { return 0; }

toff_t tiff_seek(thandle_t h, toff_t off, int whence) {
  auto* m = static_cast<TiffMemory*>(h);
  if (whence == SEEK_CUR) off += m->pos;
  else if (whence == SEEK_END) off += m->size;
  m->pos = off;
  return off;
}

int tiff_close(thandle_t) { return 0; }
toff_t tiff_size(thandle_t h) { return static_cast<TiffMemory*>(h)->size; }

int tiff_map(thandle_t h, void** base, toff_t* size) {
  auto* m = static_cast<TiffMemory*>(h);
  *base = const_cast<uint8_t*>(m->data);
  *size = m->size;
  return 1;
}

void tiff_unmap(thandle_t, void*, toff_t) {}

int tiff_error(TIFF*, void* user, const char* module, const char* fmt, va_list ap) {
  char buf[512];
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  auto* m = static_cast<TiffMemory*>(user);
  if (m->error.empty()) m->error = std::string(module ? module : "libtiff") + ": " + buf;
  return 1;
}

int tiff_ignore(TIFF*, void*, const char*, const char*, va_list) { return 1; }

struct TiffFile {
  TIFF* tif = nullptr;
  ~TiffFile() {
    if (tif) TIFFClose(tif);
  }
};

// Copies samples from one TIFF row (or tile row) into the interleaved image.
// `first` is the first output sample to fill, `count` how many, `stride` the
// number of samples per pixel in the source.
template <class T>
void copy_samples(const T* src, int stride, Image& img, int y, int x0, int width, int first, int count) {
  const int samples = img.samples();
  T* out = img.row<T>(y) + size_t(x0) * samples + first;
  for (int x = 0; x < width; ++x, src += stride, out += samples) {
    for (int k = 0; k < count; ++k) out[k] = src[k];
  }
}

template <class T>
void finish_tiff_pixels(Image& img, bool min_is_white, bool associated_alpha) {
  const int samples = img.samples();
  const uint32_t maxval = uint32_t(img.maxval());
  for (int y = 0; y < img.height; ++y) {
    T* p = img.row<T>(y);
    for (int x = 0; x < img.width; ++x, p += samples) {
      if (min_is_white) {
        for (int c = 0; c < img.channels; ++c) p[c] = T(maxval - p[c]);
      }
      if (associated_alpha) {
        // Same as Pillow's RGBa -> RGBA: truncating division, left alone at 0 and max.
        const uint32_t a = p[img.channels];
        if (a != 0 && a != maxval) {
          for (int c = 0; c < img.channels; ++c) p[c] = T(std::min(maxval, maxval * p[c] / a));
        }
      }
    }
  }
}

}  // namespace

InputFormat sniff_format(const uint8_t* d, size_t n) {
  auto starts = [&](size_t at, const char* magic, size_t len) {
    return n >= at + len && std::memcmp(d + at, magic, len) == 0;
  };
  if (starts(0, "\xFF\xD8\xFF", 3)) return InputFormat::Jpeg;
  if (starts(0, "\x89PNG\r\n\x1A\n", 8)) return InputFormat::Png;
  if (starts(0, "RIFF", 4) && starts(8, "WEBP", 4)) return InputFormat::Webp;
  if (starts(0, "II*\0", 4) || starts(0, "MM\0*", 4) || starts(0, "II+\0", 4) || starts(0, "MM\0+", 4)) {
    return InputFormat::Tiff;
  }
  if (starts(4, "ftyp", 4)) {
    if (starts(8, "avif", 4) || starts(8, "avis", 4)) bad_input("AVIF images are not supported");
    bad_input("HEIC/HEIF images are not supported");
  }
  if (starts(0, "GIF8", 4)) bad_input("GIF images are not supported");
  if (starts(0, "BM", 2)) bad_input("BMP images are not supported");
  if (starts(0, "\xFF\x0A", 2) || starts(4, "JXL ", 4)) bad_input("JPEG XL images are not supported");
  bad_input("not a JPEG, PNG, WebP or TIFF file");
}

namespace {

// One per format. These don't apply the orientation; decode_memory does.
Image decode_jpeg(const uint8_t* d, size_t n, const DecodeOptions& options, int* orientation) {
  TurboJpeg tj;
  if (!tj.h) bad_input("could not start the JPEG decoder");
  if (tj3DecompressHeader(tj.h, d, n) != 0) bad_input("corrupt JPEG: " + tj.error());
  const int w = tj3Get(tj.h, TJPARAM_JPEGWIDTH), h = tj3Get(tj.h, TJPARAM_JPEGHEIGHT);
  const int colorspace = tj3Get(tj.h, TJPARAM_COLORSPACE);
  if (colorspace == TJCS_CMYK || colorspace == TJCS_YCCK) bad_input("CMYK JPEGs are not supported");
  if (tj3Get(tj.h, TJPARAM_PRECISION) != 8) bad_input("only 8-bit JPEGs are supported");
  check_size(uint64_t(w), uint64_t(h), options);

  // Treat warnings (truncated data and the like) as errors rather than
  // writing out a half-gray image.
  tj3Set(tj.h, TJPARAM_STOPONWARNING, 1);
  tj3Set(tj.h, TJPARAM_SCANLIMIT, 500);
  const bool gray = colorspace == TJCS_GRAY;
  Image img = new_image(uint32_t(w), uint32_t(h), gray ? 1 : 3, false, 8);
  if (tj3Decompress8(tj.h, d, n, img.pixels.data(), 0, gray ? TJPF_GRAY : TJPF_RGB) != 0) {
    bad_input("corrupt JPEG: " + tj.error());
  }

  JpegMetadata meta = scan_jpeg_metadata(d, n);
  if (meta.icc_damaged) warn(options, "ignoring an incomplete ICC profile");
  img.icc = std::move(meta.icc);
  img.exif = std::move(meta.exif);
  *orientation = exif_orientation(img.exif);
  return img;
}

Image decode_png(const uint8_t* d, size_t n, const DecodeOptions& options, int* orientation) {
  if (png_is_animated(d, n)) bad_input("animated PNGs are not supported");
  Spng png;
  if (!png.ctx) bad_input("could not start the PNG decoder");
  spng_set_chunk_limits(png.ctx, 64u << 20, 64u << 20);
  spng_set_png_buffer(png.ctx, d, n);
  spng_ihdr ihdr{};
  if (int e = spng_get_ihdr(png.ctx, &ihdr)) bad_input(std::string("corrupt PNG: ") + spng_strerror(e));
  check_size(ihdr.width, ihdr.height, options);

  spng_trns trns{};
  const bool has_trns = spng_get_trns(png.ctx, &trns) == 0;
  const bool deep = ihdr.bit_depth == 16;
  // SPNG_FMT_PNG keeps the file's own layout (16-bit comes out host-endian);
  // the other formats are only for expanding palettes, low bit depths and tRNS.
  int fmt = SPNG_FMT_PNG;
  int channels = 3;
  bool alpha = false;
  switch (ihdr.color_type) {
    case SPNG_COLOR_TYPE_GRAYSCALE:
      channels = 1;
      alpha = has_trns;
      if (has_trns) fmt = deep ? SPNG_FMT_GA16 : SPNG_FMT_GA8;
      else if (ihdr.bit_depth < 8) fmt = SPNG_FMT_G8;
      break;
    case SPNG_COLOR_TYPE_TRUECOLOR:
      alpha = has_trns;
      if (has_trns) fmt = deep ? SPNG_FMT_RGBA16 : SPNG_FMT_RGBA8;
      break;
    case SPNG_COLOR_TYPE_INDEXED:
      alpha = has_trns;
      fmt = has_trns ? SPNG_FMT_RGBA8 : SPNG_FMT_RGB8;
      break;
    case SPNG_COLOR_TYPE_GRAYSCALE_ALPHA:
      channels = 1;
      alpha = true;
      break;
    case SPNG_COLOR_TYPE_TRUECOLOR_ALPHA:
      alpha = true;
      break;
    default:
      bad_input("corrupt PNG: bad color type");
  }
  const int flags = has_trns ? SPNG_DECODE_TRNS : 0;
  Image img = new_image(ihdr.width, ihdr.height, channels, alpha, deep ? 16 : 8);
  size_t len = 0;
  if (int e = spng_decoded_image_size(png.ctx, fmt, &len)) bad_input(std::string("corrupt PNG: ") + spng_strerror(e));
  if (len != img.pixels.size()) bad_input("PNG decoder returned an unexpected image size");
  if (int e = spng_decode_image(png.ctx, img.pixels.data(), len, fmt, flags)) {
    bad_input(std::string("corrupt PNG: ") + spng_strerror(e));
  }

  spng_iccp iccp{};
  if (spng_get_iccp(png.ctx, &iccp) == 0) img.icc.assign(iccp.profile, iccp.profile + iccp.profile_len);
  spng_exif exif{};
  if (spng_get_exif(png.ctx, &exif) == 0) img.exif.assign(exif.data, exif.data + exif.length);
  strip_exif_prefix(img.exif);
  *orientation = exif_orientation(img.exif);
  return img;
}

Image decode_webp(const uint8_t* d, size_t n, const DecodeOptions& options, int* orientation) {
  WebPBitstreamFeatures features;
  if (WebPGetFeatures(d, n, &features) != VP8_STATUS_OK) bad_input("corrupt WebP");
  if (features.has_animation) bad_input("animated WebPs are not supported");
  check_size(uint64_t(features.width), uint64_t(features.height), options);

  const bool alpha = features.has_alpha != 0;
  Image img = new_image(uint32_t(features.width), uint32_t(features.height), 3, alpha, 8);
  const int stride = int(img.row_bytes());
  const uint8_t* ok = alpha ? WebPDecodeRGBAInto(d, n, img.pixels.data(), img.pixels.size(), stride)
                            : WebPDecodeRGBInto(d, n, img.pixels.data(), img.pixels.size(), stride);
  if (!ok) bad_input("corrupt WebP");

  WebPData data = {d, n};
  if (WebPMux* mux = WebPMuxCreate(&data, 0)) {
    WebPData chunk;
    if (WebPMuxGetChunk(mux, "ICCP", &chunk) == WEBP_MUX_OK) img.icc.assign(chunk.bytes, chunk.bytes + chunk.size);
    if (WebPMuxGetChunk(mux, "EXIF", &chunk) == WEBP_MUX_OK) img.exif.assign(chunk.bytes, chunk.bytes + chunk.size);
    WebPMuxDelete(mux);
  }
  strip_exif_prefix(img.exif);
  *orientation = exif_orientation(img.exif);
  return img;
}

Image decode_tiff(const uint8_t* d, size_t n, const DecodeOptions& options, int* orientation) {
  TiffMemory mem;
  mem.data = d;
  mem.size = toff_t(n);
  TIFFOpenOptions* opts = TIFFOpenOptionsAlloc();
  TIFFOpenOptionsSetErrorHandlerExtR(opts, tiff_error, &mem);
  TIFFOpenOptionsSetWarningHandlerExtR(opts, tiff_ignore, nullptr);
  TIFFOpenOptionsSetMaxSingleMemAlloc(opts, tmsize_t(1) << 30);
  TiffFile file;
  file.tif = TIFFClientOpenExt("input", "r", &mem, tiff_read, tiff_write, tiff_seek, tiff_close, tiff_size,
                               tiff_map, tiff_unmap, opts);
  TIFFOpenOptionsFree(opts);
  TIFF* tif = file.tif;
  if (!tif) bad_input("corrupt TIFF: " + mem.error);

  uint32_t w = 0, h = 0;
  uint16_t spp = 1, bps = 1, planar = PLANARCONFIG_CONTIG, sample_format = SAMPLEFORMAT_UINT;
  uint16_t photometric = 0, compression = COMPRESSION_NONE, orient = ORIENTATION_TOPLEFT;
  TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
  TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
  TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
  TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps);
  TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar);
  TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_format);
  TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
  TIFFGetFieldDefaulted(tif, TIFFTAG_ORIENTATION, &orient);
  if (!TIFFGetField(tif, TIFFTAG_PHOTOMETRIC, &photometric)) {
    photometric = spp >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK;
  }
  if (photometric == PHOTOMETRIC_YCBCR && compression == COMPRESSION_JPEG) {
    TIFFSetField(tif, TIFFTAG_JPEGCOLORMODE, JPEGCOLORMODE_RGB);
    photometric = PHOTOMETRIC_RGB;
  }
  if (photometric == PHOTOMETRIC_SEPARATED) bad_input("CMYK TIFFs are not supported");
  if (photometric != PHOTOMETRIC_MINISBLACK && photometric != PHOTOMETRIC_MINISWHITE &&
      photometric != PHOTOMETRIC_RGB) {
    bad_input("TIFF photometric interpretation " + std::to_string(photometric) + " is not supported");
  }
  if (bps != 8 && bps != 16) bad_input("only 8- and 16-bit TIFFs are supported");
  if (sample_format != SAMPLEFORMAT_UINT) bad_input("only unsigned integer TIFF samples are supported");
  const int color = photometric == PHOTOMETRIC_RGB ? 3 : 1;
  if (spp < color) bad_input("corrupt TIFF: too few samples per pixel");

  uint16_t n_extra = 0;
  uint16_t* extra = nullptr;
  TIFFGetField(tif, TIFFTAG_EXTRASAMPLES, &n_extra, &extra);
  bool alpha = false, associated = false;
  if (spp > color && n_extra > 0 && extra) {
    alpha = extra[0] == EXTRASAMPLE_UNASSALPHA || extra[0] == EXTRASAMPLE_ASSOCALPHA;
    associated = extra[0] == EXTRASAMPLE_ASSOCALPHA;
  }
  check_size(w, h, options);
  if (TIFFNumberOfDirectories(tif) > 1) warn(options, "multi-page TIFF, using the first page");

  Image img = new_image(w, h, color, alpha, bps);
  const int wanted = img.samples();
  const bool deep = bps == 16;
  auto copy = [&](const uint8_t* src, int stride, int y, int x0, int width, int first, int count) {
    if (deep) copy_samples(reinterpret_cast<const uint16_t*>(src), stride, img, y, x0, width, first, count);
    else copy_samples(src, stride, img, y, x0, width, first, count);
  };
  const int planes = planar == PLANARCONFIG_SEPARATE ? wanted : 1;
  const int stride = planar == PLANARCONFIG_SEPARATE ? 1 : spp;
  const int per_plane = planar == PLANARCONFIG_SEPARATE ? 1 : wanted;
  // The tile or scanline buffer is sized from header fields the megapixel
  // limit doesn't cover (samples per pixel, tile size), so a 1 KB file could
  // otherwise ask for gigabytes. A real one is at most a few times the image.
  const uint64_t max_buffer = std::max<uint64_t>(2 * uint64_t(img.pixels.size()), uint64_t(64) << 20);
  auto check_buffer = [&](uint64_t bytes) {
    if (bytes == 0 || bytes > max_buffer) bad_input("corrupt TIFF: tile or scanline is too large for the image");
  };

  if (TIFFIsTiled(tif)) {
    uint32_t tw = 0, th = 0;
    TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
    TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
    if (tw == 0 || th == 0) bad_input("corrupt TIFF: bad tile size");
    check_buffer(TIFFTileSize64(tif));
    std::vector<uint8_t> tile(size_t(TIFFTileSize64(tif)));
    const size_t tile_row = size_t(tw) * size_t(stride) * (bps / 8);
    if (tile.size() < tile_row * th) bad_input("corrupt TIFF: bad tile size");
    for (int s = 0; s < planes; ++s) {
      for (uint32_t ty = 0; ty < h; ty += th) {
        for (uint32_t tx = 0; tx < w; tx += tw) {
          if (TIFFReadTile(tif, tile.data(), tx, ty, 0, uint16_t(s)) < 0) bad_input("corrupt TIFF: " + mem.error);
          const int cols = int(std::min(tw, w - tx));
          for (uint32_t r = 0; r < th && ty + r < h; ++r) {
            copy(tile.data() + r * tile_row, stride, int(ty + r), int(tx), cols, s, per_plane);
          }
        }
      }
    }
  } else {
    check_buffer(TIFFScanlineSize64(tif));
    std::vector<uint8_t> line(size_t(TIFFScanlineSize64(tif)));
    if (line.size() < size_t(w) * size_t(stride) * (bps / 8)) bad_input("corrupt TIFF: bad scanline size");
    for (int s = 0; s < planes; ++s) {
      for (uint32_t y = 0; y < h; ++y) {
        if (TIFFReadScanline(tif, line.data(), y, uint16_t(s)) < 0) bad_input("corrupt TIFF: " + mem.error);
        copy(line.data(), stride, int(y), 0, int(w), s, per_plane);
      }
    }
  }
  const bool min_is_white = photometric == PHOTOMETRIC_MINISWHITE;
  if (min_is_white || associated) {
    if (deep) finish_tiff_pixels<uint16_t>(img, min_is_white, associated);
    else finish_tiff_pixels<uint8_t>(img, min_is_white, associated);
  }

  uint32_t icc_len = 0;
  void* icc = nullptr;
  if (TIFFGetField(tif, TIFFTAG_ICCPROFILE, &icc_len, &icc) && icc) {
    img.icc.assign(static_cast<uint8_t*>(icc), static_cast<uint8_t*>(icc) + icc_len);
  }
  // TIFF keeps its EXIF in a sub-IFD; we only take the orientation tag.
  *orientation = orient >= 1 && orient <= 8 ? orient : 1;
  return img;
}

}  // namespace

Image decode_memory(const uint8_t* data, size_t size, const DecodeOptions& options) {
  int orientation = 1;
  Image img;
  switch (sniff_format(data, size)) {
    case InputFormat::Jpeg: img = decode_jpeg(data, size, options, &orientation); break;
    case InputFormat::Png: img = decode_png(data, size, options, &orientation); break;
    case InputFormat::Webp: img = decode_webp(data, size, options, &orientation); break;
    case InputFormat::Tiff: img = decode_tiff(data, size, options, &orientation); break;
  }
  return apply_orientation(std::move(img), orientation);
}

Image decode_file(const std::string& path, const DecodeOptions& options) {
  std::ifstream in(path, std::ios::binary);
  if (!in) bad_input("can't open " + path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (in.bad()) bad_input("can't read " + path);
  return decode_memory(bytes.data(), bytes.size(), options);
}

}  // namespace bgremove
