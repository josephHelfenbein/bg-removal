#include "gui/preview.hpp"

#include <QByteArray>
#include <QColorSpace>

#include <cstdint>

namespace bgremove::gui {
namespace {

// The 8-bit value of sample i of a row, from 8 or 16 bits.
uint8_t sample8(const Image& img, const uint8_t* row, int i) {
  if (img.bits == 8) return row[i];
  const uint16_t v = reinterpret_cast<const uint16_t*>(row)[i];
  return uint8_t((uint32_t(v) * 255 + 32767) / 65535);
}

}  // namespace

QImage preview_of(const Image& cutout) {
  QImage full(cutout.width, cutout.height, QImage::Format_RGBA8888);  // straight alpha
  const int samples = cutout.samples();
  const bool gray = cutout.channels == 1;
  for (int y = 0; y < cutout.height; ++y) {
    const uint8_t* in = cutout.pixels.data() + cutout.row_bytes() * size_t(y);
    uint8_t* out = full.scanLine(y);
    for (int x = 0; x < cutout.width; ++x, out += 4) {
      const int p = x * samples;
      for (int c = 0; c < 3; ++c) out[c] = sample8(cutout, in, p + (gray ? 0 : c));
      out[3] = cutout.has_alpha ? sample8(cutout, in, p + cutout.channels) : 255;
    }
  }
  // Scaling works on premultiplied pixels, so transparent ones don't bleed
  // their (black) color into the edges.
  QImage preview = full.width() > kPreviewSide || full.height() > kPreviewSide
                       ? full.scaled(kPreviewSide, kPreviewSide, Qt::KeepAspectRatio, Qt::SmoothTransformation)
                       : full.convertToFormat(QImage::Format_ARGB32_Premultiplied);
  if (!gray && !cutout.icc.empty()) {
    const QColorSpace space = QColorSpace::fromIccProfile(
        QByteArray(reinterpret_cast<const char*>(cutout.icc.data()), qsizetype(cutout.icc.size())));
    if (space.isValid() && space != QColorSpace(QColorSpace::SRgb)) {
      preview.setColorSpace(space);
      preview.convertToColorSpace(QColorSpace::SRgb);
    }
  }
  return preview;
}

}  // namespace bgremove::gui
