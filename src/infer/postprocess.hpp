#pragma once

#include <vector>

namespace bgremove {

void sigmoid_in_place(std::vector<float>& v);

// Plain bilinear resize of the model's alpha to the full image size, one band
// of rows at a time: pixel centers at +0.5, clamped at the edges, no
// antialiasing. Matches refine_ref.bilinear_resize in the Python reference.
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
