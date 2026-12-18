#include <gtest/gtest.h>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"

using bgremove::Error;
using bgremove::parse_params;

TEST(Params, EmbeddedDefaultsMatchTheRepoFile) {
  const auto& p = bgremove::default_params();
  EXPECT_EQ(p.subsample_factor, 0);
  EXPECT_EQ(p.subsample_long_side, 2048);
  EXPECT_DOUBLE_EQ(p.radius_1024, 2);
  EXPECT_DOUBLE_EQ(p.eps, 1e-5);
  EXPECT_TRUE(p.fallback);
  EXPECT_DOUBLE_EQ(p.fallback_low, 0.3);
  EXPECT_DOUBLE_EQ(p.fallback_high, 0.8);
  EXPECT_TRUE(p.soft_pass);
  EXPECT_DOUBLE_EQ(p.soft_radius_1024, 8);
  EXPECT_DOUBLE_EQ(p.soft_eps, 1e-4);
  EXPECT_DOUBLE_EQ(p.contrast_low, 0.003);
  EXPECT_DOUBLE_EQ(p.contrast_high, 0.03);
  EXPECT_EQ(p.band_radius, 3);
  EXPECT_EQ(p.softness_radius, 6);
  EXPECT_DOUBLE_EQ(p.softness_low, 0.3);
  EXPECT_DOUBLE_EQ(p.softness_high, 0.5);
  EXPECT_EQ(p.blur_size_1, 90);
  EXPECT_EQ(p.blur_size_2, 6);
  EXPECT_EQ(p.png_level, 2);
}

TEST(Params, MissingKeysKeepTheBase) {
  bgremove::Params base;
  base.png_level = 7;
  const auto p = parse_params(R"({"eps": 0.01, "soft_pass": false})", base);
  EXPECT_DOUBLE_EQ(p.eps, 0.01);
  EXPECT_FALSE(p.soft_pass);
  EXPECT_EQ(p.png_level, 7);
}

TEST(Params, RejectsBadInput) {
  for (const char* bad : {"", "{", "[]", R"({"eps": })", R"({"eps": 1,})", R"({"nope": 1})",
                          R"({"png_level": 10})", R"({"png_level": 2.5})", R"({"no_such_setting": 0})",
                          R"({"eps": 1} trailing)", R"({"eps": 1, "eps": 2})", R"({"blur_size_1": 0})",
                          R"({"fallback": 1})", R"({"fallback_low": 0.8})", R"({"fallback_high": 1.5})",
                          R"({"fallback_low": -0.1})", R"({"fallback_low": 0.5, "fallback_high": 0.5})",
                          R"({"soft_pass": 0})", R"({"soft_radius_1024": 0})", R"({"soft_eps": 0})",
                          R"({"contrast_low": 0.05})", R"({"band_radius": 0})", R"({"band_radius": 2.5})",
                          R"({"softness_radius": 100})", R"({"softness_low": 0.6})", R"({"softness_high": 1.2})"}) {
    EXPECT_THROW(parse_params(bad), Error) << bad;
  }
}
