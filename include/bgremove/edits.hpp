#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bgremove {

// The app's Erase and Restore brush strokes. They're applied to the refined
// alpha before the source image's own alpha is multiplied in, so Restore
// can't make visible what was already transparent in the original file.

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
  double hardness = 0.5;  // fraction of the radius at full strength; the rest fades out
  std::vector<Point> points;  // one point is a single dab
};

struct PixelRect {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // [x0, x1) x [y0, y1)
  bool empty() const { return x0 >= x1 || y0 >= y1; }
};

// All the strokes painted on one image so far. A stroke that crosses itself
// doesn't get stronger where it overlaps, which is how painting tools usually
// behave. Nothing is allocated until the first stroke, then 4 bytes a pixel.
class Edits {
 public:
  Edits() = default;
  Edits(int width, int height);  // nothing painted

  int width() const { return width_; }
  int height() const { return height_; }
  bool empty() const { return cover_.empty(); }  // nothing painted

  // Adds a stroke and returns the area it may have changed (empty if it's
  // outside the image). Throws Error(BadArgs) for a bad radius, hardness or
  // point.
  PixelRect paint(const Stroke& stroke);

  // Applies the edits to rows [y0, y1) of a full-size alpha. `alpha` points
  // at row y0.
  void apply(float* alpha, int y0, int y1) const;

  // Whether row y comes out the same under both. Used to find which rows a
  // new stroke or an undo actually changed.
  bool same_row(const Edits& other, int y) const;

 private:
  int width_ = 0, height_ = 0;
  // Per pixel, scaled to 0..65535: new alpha = alpha * (1 - cover) + fill.
  // 16 bits is plenty for a brush and halves the memory of floats.
  std::vector<uint16_t> cover_, fill_;
};

}  // namespace bgremove
