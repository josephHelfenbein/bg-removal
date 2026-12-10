#include "gui/preview.hpp"

#include <QByteArray>
#include <QColorSpace>
#include <QPainter>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "parallel.hpp"

namespace bgremove::gui {
namespace {

// The 8-bit value of sample i of a row, from 8 or 16 bits.
uint8_t sample8(const Image& img, const uint8_t* row, int i) {
  if (img.bits == 8) return row[i];
  const uint16_t v = reinterpret_cast<const uint16_t*>(row)[i];
  return uint8_t((uint32_t(v) * 255 + 32767) / 65535);
}

// Rows [y0, y1) of the image, as the preview shows them.
QImage preview_rows(const Image& image, int y0, int y1) {
  QImage straight(image.width, y1 - y0, QImage::Format_RGBA8888);
  const int samples = image.samples();
  const bool gray = image.channels == 1;
  for (int y = y0; y < y1; ++y) {
    const uint8_t* in = image.pixels.data() + image.row_bytes() * size_t(y);
    uint8_t* out = straight.scanLine(y - y0);
    for (int x = 0; x < image.width; ++x, out += 4) {
      const int p = x * samples;
      for (int c = 0; c < 3; ++c) out[c] = sample8(image, in, p + (gray ? 0 : c));
      out[3] = image.has_alpha ? sample8(image, in, p + image.channels) : 255;
    }
  }
  if (!gray && !image.icc.empty()) {
    const QColorSpace space = QColorSpace::fromIccProfile(
        QByteArray(reinterpret_cast<const char*>(image.icc.data()), qsizetype(image.icc.size())));
    if (space.isValid() && space != QColorSpace(QColorSpace::SRgb)) {
      straight.setColorSpace(space);
      straight.convertToColorSpace(QColorSpace::SRgb);
    }
  }
  // Premultiplied, so scaling and drawing don't bleed transparent pixels'
  // (black) color into the edges.
  return straight.convertToFormat(QImage::Format_ARGB32_Premultiplied);
}

// The small preview's size for an image of `size`, as QImage::scaled makes it.
QSize small_size(QSize size) {
  if (size.width() <= kPreviewSide && size.height() <= kPreviewSide) return size;
  return size.scaled(kPreviewSide, kPreviewSide, Qt::KeepAspectRatio);
}

// How a box filter shrinks n samples to m: output i averages the source
// span [i * n / m, (i + 1) * n / m), each sample weighted by how much of it
// is inside.
struct Taps {
  std::vector<int> first;                   // per output, the first source sample
  std::vector<std::vector<float>> weights;  // per output, from `first` on; they sum to 1
};

Taps taps(int n, int m) {
  Taps t;
  const double step = double(n) / m;
  for (int i = 0; i < m; ++i) {
    const double a = i * step, b = std::min(double(n), (i + 1) * step);
    const int first = int(std::floor(a)), last = std::min(n, int(std::ceil(b)));
    std::vector<float> w;
    for (int r = first; r < last; ++r) w.push_back(float((std::min(b, r + 1.0) - std::max(a, double(r))) / step));
    t.first.push_back(first);
    t.weights.push_back(std::move(w));
  }
  return t;
}

// The full rows that small rows [sy0, sy1) are made from.
std::pair<int, int> source_rows(const Taps& rows, int sy0, int sy1) {
  return {rows.first[sy0], rows.first[sy1 - 1] + int(rows.weights[sy1 - 1].size())};
}

// Rows [sy0, sy1) of the small copy, `small` in size, of a premultiplied
// image of `full` size, from `band`, which holds the full image's rows from
// band_y on (at least those source_rows names). The same rows come out the
// same whichever band they're made from, so a patch matches the whole.
QImage small_rows(const QImage& band, int band_y, QSize full, QSize small, int sy0, int sy1) {
  const Taps rows = taps(full.height(), small.height()), cols = taps(full.width(), small.width());
  QImage out(small.width(), sy1 - sy0, QImage::Format_ARGB32_Premultiplied);
  bgremove::parallel_for(sy0, sy1, 0, [&](int lo, int hi) {
    std::vector<float> sum(size_t(full.width()) * 4);
    for (int sy = lo; sy < hi; ++sy) {
      std::fill(sum.begin(), sum.end(), 0.0f);
      const std::vector<float>& wy = rows.weights[sy];
      for (size_t k = 0; k < wy.size(); ++k) {
        const uchar* in = band.constScanLine(rows.first[sy] + int(k) - band_y);
        for (size_t i = 0; i < sum.size(); ++i) sum[i] += wy[k] * in[i];
      }
      uchar* line = out.scanLine(sy - sy0);
      for (int sx = 0; sx < small.width(); ++sx) {
        const std::vector<float>& wx = cols.weights[sx];
        const float* in = &sum[size_t(cols.first[sx]) * 4];
        for (int c = 0; c < 4; ++c) {
          float v = 0;
          for (size_t k = 0; k < wx.size(); ++k) v += wx[k] * in[k * 4 + c];
          line[sx * 4 + c] = uchar(std::clamp(v + 0.5f, 0.0f, 255.0f));
        }
      }
    }
  });
  return out;
}

// Rows from `y` on of `image` replaced by `rows`.
void put_rows(QImage& image, int y, const QImage& rows) {
  QPainter p(&image);
  p.setCompositionMode(QPainter::CompositionMode_Source);
  p.drawImage(0, y, rows);
}

}  // namespace

Preview preview_of(const Image& image) {
  Preview preview;
  preview.full = preview_rows(image, 0, image.height);
  const QSize full = preview.full.size(), small = small_size(full);
  preview.small = small == full ? preview.full : small_rows(preview.full, 0, full, small, 0, small.height());
  return preview;
}

PreviewPatch preview_patch(const Image& image, int y0, int y1) {
  PreviewPatch patch;
  if (y0 >= y1) return patch;
  const QSize full(image.width, image.height), small = small_size(full);
  if (small == full) {
    patch.full_y = y0;
    patch.full = preview_rows(image, y0, y1);
    return patch;
  }
  // The small rows made from the changed rows, and every full row they're
  // made from.
  const Taps rows = taps(full.height(), small.height());
  int sy0 = 0;
  while (sy0 + 1 < small.height() && source_rows(rows, sy0, sy0 + 1).second <= y0) ++sy0;
  int sy1 = sy0;
  while (sy1 < small.height() && rows.first[sy1] < y1) ++sy1;
  const auto [band0, band1] = source_rows(rows, sy0, sy1);
  patch.full_y = band0;
  patch.full = preview_rows(image, band0, band1);
  patch.small_y = sy0;
  patch.small = small_rows(patch.full, band0, full, small, sy0, sy1);
  return patch;
}

void apply_patch(Preview& preview, const PreviewPatch& patch) {
  if (patch.empty()) return;
  const bool shared = preview.small.cacheKey() == preview.full.cacheKey();
  put_rows(preview.full, patch.full_y, patch.full);
  if (shared) preview.small = preview.full;
  else if (!patch.small.isNull()) put_rows(preview.small, patch.small_y, patch.small);
}

}  // namespace bgremove::gui
