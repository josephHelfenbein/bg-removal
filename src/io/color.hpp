#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bgremove {

// Converts an 8-bit gray or RGB buffer to sRGB RGB, which is what the model
// was trained on. A wide-gamut photo (Display P3 from a phone, say) would
// otherwise look slightly different to it. A profile counts as sRGB if its
// description says so, which is crude but easy to match exactly in the Python
// reference. Profiles that can't be used are reported through `warn` and
// ignored.
std::vector<uint8_t> to_srgb(const uint8_t* pixels, size_t count, int channels, const std::vector<uint8_t>& icc,
                             void (*warn)(const std::string&));

}  // namespace bgremove
