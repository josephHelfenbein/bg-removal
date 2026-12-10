#pragma once

#include <QImage>

#include "bgremove/image.hpp"

namespace bgremove::gui {

// The longest side of the small preview. At 2x on a Retina screen it's more
// than any window gets, so a fitted or zoomed-out view never needs the full one.
inline constexpr int kPreviewSide = 4096;

// What the window shows of an image (a cutout, or the original behind it):
// 8-bit, premultiplied, gray shown as RGB, converted to sRGB if it has an RGB
// ICC profile Qt can read. The cutout itself, at full size and depth, is what
// gets saved.
struct Preview {
  QImage full;   // the image's size, for zooming in to its pixels
  QImage small;  // at most kPreviewSide on its long side; `full` itself if that's no bigger
};

Preview preview_of(const Image& image);

// New rows for a preview after rows [y0, y1) of its image changed: rows from
// full_y on of `full`, and from small_y on of `small` (null when the preview
// has no separate small copy).
struct PreviewPatch {
  int full_y = 0;
  QImage full;
  int small_y = 0;
  QImage small;
  bool empty() const { return full.isNull(); }
};

PreviewPatch preview_patch(const Image& image, int y0, int y1);

// Puts `patch` into `preview`.
void apply_patch(Preview& preview, const PreviewPatch& patch);

}  // namespace bgremove::gui
