#pragma once

#include <QImage>

#include "bgremove/image.hpp"

namespace bgremove::gui {

// The longest side of a preview. The window shows the cutout fitted to it,
// and at 2x on a Retina screen this is more than any window gets.
inline constexpr int kPreviewSide = 4096;

// A copy of a cutout to put on screen: 8-bit RGBA at most kPreviewSide on its
// long side, gray shown as RGB, converted to sRGB if it has an RGB ICC
// profile Qt can read. The cutout itself, at full size and depth, is what
// gets saved.
QImage preview_of(const Image& cutout);

}  // namespace bgremove::gui
