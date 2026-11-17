#include "io/color.hpp"

#include <lcms2.h>

#include <algorithm>
#include <cctype>
#include <memory>

namespace bgremove {
namespace {

struct ProfileCloser {
  void operator()(void* p) const { cmsCloseProfile(p); }
};
using Profile = std::unique_ptr<void, ProfileCloser>;

struct TransformDeleter {
  void operator()(void* t) const { cmsDeleteTransform(t); }
};

Profile open_profile(const std::vector<uint8_t>& icc) {
  if (icc.empty()) return nullptr;
  return Profile(cmsOpenProfileFromMem(icc.data(), cmsUInt32Number(icc.size())));
}

bool describes_srgb(cmsHPROFILE profile) {
  char desc[256] = {};
  cmsGetProfileInfoASCII(profile, cmsInfoDescription, "en", "US", desc, sizeof desc);
  std::string s(desc);
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s.find("srgb") != std::string::npos;
}

std::vector<uint8_t> replicate(const uint8_t* px, size_t count, int channels) {
  if (channels == 3) return std::vector<uint8_t>(px, px + count * 3);
  std::vector<uint8_t> out(count * 3);
  for (size_t i = 0; i < count; ++i) out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = px[i];
  return out;
}

}  // namespace

std::vector<uint8_t> to_srgb(const uint8_t* px, size_t count, int channels, const std::vector<uint8_t>& icc,
                             void (*warn)(const std::string&)) {
  auto say = [&](const std::string& m) {
    if (warn) warn(m);
  };
  Profile in = open_profile(icc);
  if (!icc.empty() && !in) say("can't read the embedded ICC profile, treating the image as sRGB");
  if (!in || describes_srgb(in.get())) return replicate(px, count, channels);

  const bool gray_profile = cmsGetColorSpace(in.get()) == cmsSigGrayData;
  const bool rgb_profile = cmsGetColorSpace(in.get()) == cmsSigRgbData;
  if ((channels == 1 && !gray_profile) || (channels == 3 && !rgb_profile)) {
    say("the ICC profile doesn't match the image's color channels, ignoring it");
    return replicate(px, count, channels);
  }
  Profile srgb(cmsCreate_sRGBProfile());
  std::unique_ptr<void, TransformDeleter> transform(
      cmsCreateTransform(in.get(), channels == 1 ? TYPE_GRAY_8 : TYPE_RGB_8, srgb.get(), TYPE_RGB_8,
                         INTENT_RELATIVE_COLORIMETRIC, 0));
  if (!transform) {
    say("can't build a color transform from the ICC profile, treating the image as sRGB");
    return replicate(px, count, channels);
  }
  std::vector<uint8_t> out(count * 3);
  cmsDoTransform(transform.get(), px, out.data(), cmsUInt32Number(count));
  return out;
}

}  // namespace bgremove
