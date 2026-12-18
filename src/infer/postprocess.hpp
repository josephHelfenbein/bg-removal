#pragma once

#include <vector>

namespace bgremove {

void sigmoid_in_place(std::vector<float>& v);

// Scales the model's 1024x1024 alpha up to the image's size with plain
// bilinear interpolation. Works a band of rows at a time so callers never
// need the whole full-size alpha at once.
class AlphaUpsampler {
 public:
  AlphaUpsampler(const float* alpha, int in_w, int in_h, int out_w, int out_h);

  // Fills rows [y0, y1) of the full-size alpha into `out` ((y1 - y0) * out_w floats).
  // `scratch` needs in_w floats.
  void rows(int y0, int y1, float* out, float* scratch) const;

  int in_width() const { return in_w_; }

 private:
  struct Tap {
    int i0, i1;
    float w;
  };
  static std::vector<Tap> taps(int in_size, int out_size);

  const float* alpha_;
  int in_w_, out_w_;
  std::vector<Tap> xs_, ys_;
};

}  // namespace bgremove
