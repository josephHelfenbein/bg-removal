#include "bgremove/params.hpp"

#include <cctype>
#include <cstdlib>
#include <set>

#include "bgremove/error.hpp"
#include "embedded.hpp"

namespace bgremove {
namespace {

// Just enough JSON for a flat object of strings, numbers and booleans.
class FlatJson {
 public:
  explicit FlatJson(const std::string& text) : s_(text) {}

  template <class OnValue>
  void parse(OnValue&& on_value) {
    expect('{');
    if (peek() == '}') {
      ++pos_;
    } else {
      for (;;) {
        std::string key = string();
        expect(':');
        on_value(key, *this);
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect('}');
        break;
      }
    }
    if (peek() != '\0') fail("trailing characters");
  }

  std::string string() {
    expect('"');
    std::string out;
    while (pos_ < s_.size() && s_[pos_] != '"') {
      if (s_[pos_] == '\\') fail("escapes are not supported");
      out += s_[pos_++];
    }
    expect('"');
    return out;
  }

  double number() {
    skip_space();
    const char* begin = s_.c_str() + pos_;
    char* end = nullptr;
    double v = std::strtod(begin, &end);
    if (end == begin) fail("expected a number");
    pos_ += size_t(end - begin);
    return v;
  }

  bool boolean() {
    skip_space();
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      return true;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      return false;
    }
    fail("expected true or false");
  }

  [[noreturn]] void fail(const std::string& why) const {
    throw Error(ErrorKind::BadArgs, "params: " + why + " at offset " + std::to_string(pos_));
  }

 private:
  void skip_space() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }
  char peek() {
    skip_space();
    return pos_ < s_.size() ? s_[pos_] : '\0';
  }
  void expect(char c) {
    if (peek() != c) fail(std::string("expected '") + c + "'");
    ++pos_;
  }

  const std::string& s_;
  size_t pos_ = 0;
};

int as_int(FlatJson& j, const std::string& key) {
  double v = j.number();
  if (v != static_cast<int>(v)) j.fail(key + " must be an integer");
  return static_cast<int>(v);
}

void check(bool ok, const std::string& what) {
  if (!ok) throw Error(ErrorKind::BadArgs, "params: " + what);
}

Params parse(const std::string& json, const Params& base, std::set<std::string>& seen) {
  Params p = base;
  FlatJson j(json);
  j.parse([&](const std::string& key, FlatJson& v) {
    if (!seen.insert(key).second) v.fail("duplicate key " + key);
    if (key == "subsample_factor") p.subsample_factor = as_int(v, key);
    else if (key == "subsample_long_side") p.subsample_long_side = as_int(v, key);
    else if (key == "radius_1024") p.radius_1024 = v.number();
    else if (key == "eps") p.eps = v.number();
    else if (key == "fallback") p.fallback = v.boolean();
    else if (key == "fallback_low") p.fallback_low = v.number();
    else if (key == "fallback_high") p.fallback_high = v.number();
    else if (key == "soft_pass") p.soft_pass = v.boolean();
    else if (key == "soft_radius_1024") p.soft_radius_1024 = v.number();
    else if (key == "soft_eps") p.soft_eps = v.number();
    else if (key == "contrast_low") p.contrast_low = v.number();
    else if (key == "contrast_high") p.contrast_high = v.number();
    else if (key == "band_radius") p.band_radius = as_int(v, key);
    else if (key == "softness_radius") p.softness_radius = as_int(v, key);
    else if (key == "softness_low") p.softness_low = v.number();
    else if (key == "softness_high") p.softness_high = v.number();
    else if (key == "tau0") p.tau0 = v.number();
    else if (key == "tau1") p.tau1 = v.number();
    else if (key == "foreground") p.foreground = v.string();
    else if (key == "blur_size_1") p.blur_size_1 = as_int(v, key);
    else if (key == "blur_size_2") p.blur_size_2 = as_int(v, key);
    else if (key == "blur_sizes_scaled") p.blur_sizes_scaled = v.boolean();
    else if (key == "png_level") p.png_level = as_int(v, key);
    else v.fail("unknown key " + key);
  });
  check(p.subsample_factor >= 0, "subsample_factor must be >= 0");
  check(p.subsample_long_side > 0, "subsample_long_side must be > 0");
  check(p.radius_1024 > 0, "radius_1024 must be > 0");
  check(p.eps > 0, "eps must be > 0");
  check(p.fallback_low >= 0 && p.fallback_low < p.fallback_high && p.fallback_high <= 1,
        "fallback_low and fallback_high must satisfy 0 <= low < high <= 1");
  check(p.soft_radius_1024 > 0, "soft_radius_1024 must be > 0");
  check(p.soft_eps > 0, "soft_eps must be > 0");
  check(p.contrast_low >= 0 && p.contrast_low < p.contrast_high,
        "contrast_low and contrast_high must satisfy 0 <= low < high");
  check(p.band_radius >= 1 && p.band_radius <= 64, "band_radius must be 1-64");
  check(p.softness_radius >= 1 && p.softness_radius <= 64, "softness_radius must be 1-64");
  check(p.softness_low >= 0 && p.softness_low < p.softness_high && p.softness_high <= 1,
        "softness_low and softness_high must satisfy 0 <= low < high <= 1");
  check(p.tau0 >= 0 && p.tau0 < 0.5 && p.tau1 >= 0 && p.tau1 < 0.5, "tau0 and tau1 must be in [0, 0.5)");
  check(p.foreground == "blur_fusion" || p.foreground == "multilevel",
        "foreground must be blur_fusion or multilevel");
  check(p.blur_size_1 > 0 && p.blur_size_2 > 0, "blur sizes must be > 0");
  check(p.png_level >= 0 && p.png_level <= 9, "png_level must be 0-9");
  return p;
}

constexpr size_t kParamCount = 23;

}  // namespace

Params parse_params(const std::string& json, const Params& base) {
  std::set<std::string> seen;
  return parse(json, base, seen);
}

const Params& default_params() {
  static const Params params = [] {
    std::set<std::string> seen;
    Params p = parse(embedded::kParamsJson, Params(), seen);
    // The embedded file has to set everything, otherwise the struct's
    // initializers would silently stand in for tuned values.
    if (seen.size() != kParamCount) {
      throw Error(ErrorKind::BadArgs, "params.json must set all " + std::to_string(kParamCount) + " keys");
    }
    return p;
  }();
  return params;
}

}  // namespace bgremove
