#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bgremove {

// Turns an 8-bit gray or RGB buffer into sRGB RGB. If the profile is there,
// readable, and its description doesn't mention sRGB, LittleCMS converts the
// pixels (relative colorimetric, no black point compensation). Otherwise gray
// is just copied into three channels. Profiles that can't be used are
// reported through `warn` and ignored.
std::vector<uint8_t> to_srgb(const uint8_t* pixels, size_t count, int channels, const std::vector<uint8_t>& icc,
                             void (*warn)(const std::string&));

}  // namespace bgremove
