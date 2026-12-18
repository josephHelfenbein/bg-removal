#include "bgremove/edits.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "bgremove/error.hpp"
#include "parallel.hpp"

namespace bgremove {
namespace {

constexpr float kOne = 65535.0f;

uint16_t to_u16(float v) { return uint16_t(std::lround(std::clamp(v, 0.0f, 1.0f) * kOne)); }

// Clamps before converting to int, so a point far outside the image (the
// mouse dragged off the window) can't overflow.
int pixel(double v, int lo, int hi) { return int(std::clamp(v, double(lo), double(hi))); }

double distance2(Point a, Point b) { return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y); }

// The squared distance from p to the segment a-b.
double distance2(Point p, Point a, Point b) {
  const double dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
  double t = len2 > 0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2 : 0;
  t = std::clamp(t, 0.0, 1.0);
  return distance2(p, {a.x + t * dx, a.y + t * dy});
}

// Drops points closer than a quarter of the radius to the previous one. A
// slow drag reports a point every pixel, and each point costs a segment to
// draw, but points that close don't change the stroke's shape.
std::vector<Point> thinned(const Stroke& stroke) {
  std::vector<Point> path;
  const double spacing2 = stroke.radius * stroke.radius / 16;
  for (size_t i = 0; i < stroke.points.size(); ++i) {
    const Point p = stroke.points[i];
    const bool last = i + 1 == stroke.points.size();
    if (path.empty() || last || distance2(p, path.back()) >= spacing2) path.push_back(p);
  }
  return path;
}

}  // namespace

Edits::Edits(int width, int height) : width_(width), height_(height) {
  if (width < 0 || height < 0) throw Error(ErrorKind::BadArgs, "edits can't have a negative size");
}

PixelRect Edits::paint(const Stroke& stroke) {
  if (!(stroke.radius > 0) || !std::isfinite(stroke.radius)) {
    throw Error(ErrorKind::BadArgs, "a stroke's radius must be positive, got " + std::to_string(stroke.radius));
  }
  if (!(stroke.hardness >= 0 && stroke.hardness <= 1)) {
    throw Error(ErrorKind::BadArgs, "a stroke's hardness must be in [0, 1], got " + std::to_string(stroke.hardness));
  }
  for (const Point& p : stroke.points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) throw Error(ErrorKind::BadArgs, "a stroke's point isn't finite");
  }
  if (stroke.points.empty()) return {};

  const double r = stroke.radius;
  const std::vector<Point> path = thinned(stroke);
  // The pixels whose centers can be within the radius of the path.
  PixelRect rect{width_, height_, 0, 0};
  for (const Point& p : path) {
    rect.x0 = std::min(rect.x0, pixel(std::floor(p.x - r), 0, width_));
    rect.y0 = std::min(rect.y0, pixel(std::floor(p.y - r), 0, height_));
    rect.x1 = std::max(rect.x1, pixel(std::ceil(p.x + r), 0, width_));
    rect.y1 = std::max(rect.y1, pixel(std::ceil(p.y + r), 0, height_));
  }
  if (rect.empty()) return {};
  if (empty()) {
    cover_.assign(size_t(width_) * height_, 0);
    fill_.assign(cover_.size(), 0);
  }

  // Full strength out to hardness * radius, then a smooth falloff to 0. The
  // falloff is at least a pixel wide so even a hard brush has a smooth edge.
  const double fade = std::max(r * (1 - stroke.hardness), 1.0);
  const float target = stroke.brush == Brush::Restore ? 1.0f : 0.0f;
  const int w = rect.x1 - rect.x0;
  const size_t segments = std::max<size_t>(1, path.size() - 1);  // one point is a segment of no length
  parallel_for(rect.y0, rect.y1, 0, [&](int lo, int hi) {
    std::vector<float> coverage(static_cast<size_t>(w));
    for (int y = lo; y < hi; ++y) {
      // Take the max over segments rather than adding them up, so a stroke
      // doesn't get darker where its own segments overlap.
      std::fill(coverage.begin(), coverage.end(), 0.0f);
      const double cy = y + 0.5;
      for (size_t i = 0; i < segments; ++i) {
        const Point a = path[i], b = path[std::min(i + 1, path.size() - 1)];
        if (cy < std::min(a.y, b.y) - r || cy > std::max(a.y, b.y) + r) continue;
        const int x0 = pixel(std::floor(std::min(a.x, b.x) - r), rect.x0, rect.x1);
        const int x1 = pixel(std::ceil(std::max(a.x, b.x) + r), rect.x0, rect.x1);
        for (int x = x0; x < x1; ++x) {
          const double d = std::sqrt(distance2({x + 0.5, cy}, a, b));
          const double t = std::clamp((r - d) / fade, 0.0, 1.0);
          float& c = coverage[size_t(x - rect.x0)];
          c = std::max(c, float(t * t * (3 - 2 * t)));
        }
      }
      // Lay this stroke over the earlier ones: alpha * (1 - c) + target * c.
      const size_t row = size_t(y) * width_;
      for (int x = rect.x0; x < rect.x1; ++x) {
        const float c = coverage[size_t(x - rect.x0)];
        if (c <= 0) continue;
        const float cover = cover_[row + x] / kOne, fill = fill_[row + x] / kOne;
        cover_[row + x] = to_u16(cover + c * (1 - cover));
        fill_[row + x] = std::min(to_u16(fill * (1 - c) + target * c), cover_[row + x]);
      }
    }
  });
  return rect;
}

void Edits::apply(float* alpha, int y0, int y1) const {
  if (empty()) return;
  for (int y = y0; y < y1; ++y) {
    const uint16_t* cover = &cover_[size_t(y) * width_];
    const uint16_t* fill = &fill_[size_t(y) * width_];
    for (int x = 0; x < width_; ++x, ++alpha) {
      if (cover[x]) *alpha = *alpha * (1 - cover[x] / kOne) + fill[x] / kOne;
    }
  }
}

bool Edits::same_row(const Edits& other, int y) const {
  const size_t offset = size_t(y) * width_, bytes = size_t(width_) * sizeof(uint16_t);
  const auto blank = [&](const Edits& e) {
    const uint16_t* cover = &e.cover_[offset];
    return std::all_of(cover, cover + width_, [](uint16_t v) { return v == 0; });
  };
  if (empty() && other.empty()) return true;
  if (empty()) return blank(other);
  if (other.empty()) return blank(*this);
  return std::memcmp(&cover_[offset], &other.cover_[offset], bytes) == 0 &&
         std::memcmp(&fill_[offset], &other.fill_[offset], bytes) == 0;
}

}  // namespace bgremove
