#include "infer/preprocess.hpp"

#include <algorithm>
#include <cmath>

#include "io/color.hpp"
#include "parallel.hpp"

namespace bgremove {
namespace {

// The constants and the coefficient math below follow Pillow's
// src/libImaging/Resample.c so the result matches it bit for bit.
constexpr int kPrecisionBits = 32 - 8 - 2;

struct Axis {
  int ksize = 0;
  std::vector<int> start, count;
  std::vector<int32_t> k;  // count.size() * ksize fixed-point weights
};

double bilinear_filter(double x) {
  x = std::fabs(x);
  return x < 1.0 ? 1.0 - x : 0.0;
}

Axis make_axis(int in_size, int out_size) {
  constexpr double kBilinearSupport = 1.0;
  const double scale = double(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = kBilinearSupport * filterscale;
  Axis a;
  a.ksize = int(std::ceil(support)) * 2 + 1;
  a.start.resize(out_size);
  a.count.resize(out_size);
  a.k.assign(size_t(out_size) * a.ksize, 0);
  std::vector<double> w(a.ksize);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = int(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = int(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      w[x] = bilinear_filter((x + xmin - center + 0.5) * ss);
      ww += w[x];
    }
    int32_t* k = &a.k[size_t(xx) * a.ksize];
    for (int x = 0; x < xmax; ++x) {
      const double v = ww != 0.0 ? w[x] / ww : w[x];
      k[x] = v < 0 ? int32_t(-0.5 + v * (1 << kPrecisionBits)) : int32_t(0.5 + v * (1 << kPrecisionBits));
    }
    a.start[xx] = xmin;
    a.count[xx] = xmax;
  }
  return a;
}

inline uint8_t clip8(int32_t v) {
  if (v >= (1 << kPrecisionBits << 8)) return 255;
  if (v <= 0) return 0;
  return uint8_t(v >> kPrecisionBits);
}

// One source row's color channels as 8-bit values.
void source_row_8bit(const Image& src, int y, uint8_t* out) {
  const int c = src.channels, s = src.samples();
  if (src.bits == 8) {
    const uint8_t* p = src.row<uint8_t>(y);
    for (int x = 0; x < src.width; ++x, p += s) std::copy(p, p + c, out + size_t(x) * c);
  } else {
    const uint16_t* p = src.row<uint16_t>(y);
    for (int x = 0; x < src.width; ++x, p += s) {
      for (int i = 0; i < c; ++i) out[size_t(x) * c + i] = uint8_t((uint32_t(p[i]) * 2 + 257) / 514);
    }
  }
}

template <int C>
void horizontal_row(const uint8_t* in, const Axis& ax, int out_w, uint8_t* out) {
  for (int xx = 0; xx < out_w; ++xx) {
    const int32_t* k = &ax.k[size_t(xx) * ax.ksize];
    const uint8_t* p = in + size_t(ax.start[xx]) * C;
    int32_t ss[C];
    for (int c = 0; c < C; ++c) ss[c] = 1 << (kPrecisionBits - 1);
    for (int x = 0; x < ax.count[xx]; ++x, p += C) {
      for (int c = 0; c < C; ++c) ss[c] += p[c] * k[x];
    }
    for (int c = 0; c < C; ++c) out[size_t(xx) * C + c] = clip8(ss[c]);
  }
}

// Rows are fetched through row(y, buffer), which returns a pointer to the
// 8-bit values of input row y (either its own storage or `buffer`).
template <class RowFn>
std::vector<uint8_t> horizontal_pass(const Axis& ax, int in_w, int out_w, int channels, int first, int last,
                                     int threads, RowFn row) {
  const size_t out_row = size_t(out_w) * channels;
  std::vector<uint8_t> out(size_t(last - first) * out_row);
  parallel_for(first, last, threads, [&](int lo, int hi) {
    std::vector<uint8_t> buf(size_t(in_w) * channels);
    for (int y = lo; y < hi; ++y) {
      const uint8_t* in = row(y, buf.data());
      uint8_t* dst = &out[size_t(y - first) * out_row];
      if (channels == 1) horizontal_row<1>(in, ax, out_w, dst);
      else horizontal_row<3>(in, ax, out_w, dst);
    }
  });
  return out;
}

template <class RowFn>
std::vector<uint8_t> vertical_pass(const Axis& ay, int out_h, size_t row_len, int threads, RowFn row) {
  std::vector<uint8_t> out(size_t(out_h) * row_len);
  parallel_for(0, out_h, threads, [&](int lo, int hi) {
    std::vector<int32_t> ss(row_len);
    std::vector<uint8_t> buf(row_len);
    for (int yy = lo; yy < hi; ++yy) {
      const int32_t* k = &ay.k[size_t(yy) * ay.ksize];
      std::fill(ss.begin(), ss.end(), 1 << (kPrecisionBits - 1));
      for (int y = 0; y < ay.count[yy]; ++y) {
        const uint8_t* in = row(ay.start[yy] + y, buf.data());
        for (size_t i = 0; i < row_len; ++i) ss[i] += in[i] * k[y];
      }
      uint8_t* dst = &out[size_t(yy) * row_len];
      for (size_t i = 0; i < row_len; ++i) dst[i] = clip8(ss[i]);
    }
  });
  return out;
}

}  // namespace

std::vector<uint8_t> resize_like_pil(const Image& src, int out_w, int out_h, int threads) {
  const int c = src.channels;
  const auto source_row = [&](int y, uint8_t* buf) -> const uint8_t* {
    source_row_8bit(src, y, buf);
    return buf;
  };
  const bool need_h = out_w != src.width, need_v = out_h != src.height;
  if (!need_h && !need_v) {
    std::vector<uint8_t> out(size_t(src.width) * src.height * c);
    for (int y = 0; y < src.height; ++y) source_row_8bit(src, y, &out[size_t(y) * src.width * c]);
    return out;
  }
  const Axis ax = make_axis(src.width, out_w);
  const Axis ay = make_axis(src.height, out_h);

  // Pillow does the vertical pass first when the height shrinks by more
  // than twice as much as the width, so the horizontal pass has less to do.
  const bool horizontal_first = !(src.height - out_h > 0 && src.height - out_h > (src.width - out_w) * 2);
  if (horizontal_first) {
    if (!need_h) return vertical_pass(ay, out_h, size_t(src.width) * c, threads, source_row);
    // Only the source rows the vertical pass will read.
    const int first = ay.start[0];
    const int last = ay.start[out_h - 1] + ay.count[out_h - 1];
    const std::vector<uint8_t> tmp = horizontal_pass(ax, src.width, out_w, c, first, last, threads, source_row);
    if (!need_v) return tmp;
    const size_t row_len = size_t(out_w) * c;
    return vertical_pass(ay, out_h, row_len, threads, [&](int y, uint8_t*) { return &tmp[size_t(y - first) * row_len]; });
  }
  const size_t row_len = size_t(src.width) * c;
  const std::vector<uint8_t> tmp = vertical_pass(ay, out_h, row_len, threads, source_row);
  if (!need_h) return tmp;
  return horizontal_pass(ax, src.width, out_w, c, 0, out_h, threads,
                         [&](int y, uint8_t*) { return &tmp[size_t(y) * row_len]; });
}

std::vector<uint8_t> model_image(const Image& src, int threads, void (*warn)(const std::string&)) {
  const std::vector<uint8_t> small = resize_like_pil(src, kModelSize, kModelSize, threads);
  return to_srgb(small.data(), size_t(kModelSize) * kModelSize, src.channels, src.icc, warn);
}

std::vector<float> model_tensor(const std::vector<uint8_t>& rgb) {
  // Same float32 operations as torchvision's ToTensor and Normalize.
  static const float mean[3] = {0.485f, 0.456f, 0.406f};
  static const float stdev[3] = {0.229f, 0.224f, 0.225f};
  const size_t plane = size_t(kModelSize) * kModelSize;
  std::vector<float> out(3 * plane);
  for (int c = 0; c < 3; ++c) {
    float* dst = &out[c * plane];
    for (size_t i = 0; i < plane; ++i) dst[i] = (float(rgb[3 * i + c]) / 255.0f - mean[c]) / stdev[c];
  }
  return out;
}

}  // namespace bgremove
