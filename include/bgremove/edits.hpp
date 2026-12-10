#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bgremove {

// Brush strokes painted over a cutout's alpha, as the app's Erase and Restore
// brushes make them. They go on the refined alpha before the source's own
// alpha is multiplied in, so Restore can't bring back what the source itself
// has transparent.

enum class Brush {
  Erase,    // toward alpha 0
  Restore,  // toward alpha 1
};

struct Point {
  double x = 0, y = 0;  // image pixels; pixel (i, j) covers [i, i + 1) x [j, j + 1)
};

struct Stroke {
  Brush brush = Brush::Erase;
  double radius = 10;     // image pixels
  double hardness = 0.5;  // the part of the radius painted at full strength; the rest fades out
  std::vector<Point> points;  // the path; one point is a single dab
};

struct PixelRect {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // [x0, x1) x [y0, y1)
  bool empty() const { return x0 >= x1 || y0 >= y1; }
};

// The edits for one image: what the strokes so far do to each pixel's alpha.
// A stroke paints its whole path at once, so where it crosses itself it
// doesn't build up; each stroke goes over the ones before it. Costs 4 bytes a
// pixel from the first stroke on, nothing before.
class Edits {
 public:
  Edits() = default;
  Edits(int width, int height);  // nothing painted

  int width() const { return width_; }
  int height() const { return height_; }
  bool empty() const { return cover_.empty(); }  // nothing painted

  // Paints `stroke` over the edits so far and returns the pixels it may have
  // changed (empty if it's entirely outside the image). Throws Error(BadArgs)
  // for a radius that isn't positive, a hardness outside [0, 1] or a point
  // that isn't finite.
  PixelRect paint(const Stroke& stroke);

  // Puts the edits on rows [y0, y1) of a full-size alpha, `alpha` pointing at
  // row y0: alpha * (1 - cover) + fill. Leaves it as it is where nothing was
  // painted.
  void apply(float* alpha, int y0, int y1) const;

  // Whether row y does the same to the alpha in both, which are the same size.
  bool same_row(const Edits& other, int y) const;

 private:
  int width_ = 0, height_ = 0;
  // Per pixel, as fractions of 65535: how much of the alpha the strokes
  // replace, and what they replace it with, times that.
  std::vector<uint16_t> cover_, fill_;
};

}  // namespace bgremove
