#pragma once

#include <QImage>

#include "bgremove/image.hpp"

namespace bgremove::gui {

// The long side of the small preview. Drawing a 50 MP image scaled down on
// every repaint is slow, so zoomed-out views use this copy instead. It's
// bigger than any window, even on a Retina screen.
inline constexpr int kPreviewSide = 4096;

// The display copy of an image: 8-bit and premultiplied, as Qt draws fastest.
// It's only for the screen; saving uses the full-quality cutout.
struct Preview {
  QImage full;   // the image's size, for zooming in to its pixels
  QImage small;  // at most kPreviewSide on its long side; `full` itself if that's no bigger
};

Preview preview_of(const Image& image);

// The rows of a preview that changed after an edit, so the window updates
// a strip instead of converting the whole image again. Rows start at full_y
// in `full` and small_y in `small` (null if there's no separate small copy).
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
