#include <gtest/gtest.h>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"

using bgremove::Error;
using bgremove::parse_params;

TEST(Params, EmbeddedDefaultsMatchTheRepoFile) {
  const auto& p = bgremove::default_params();
  EXPECT_EQ(p.subsample_factor, 0);
  EXPECT_EQ(p.subsample_long_side, 2048);
  EXPECT_DOUBLE_EQ(p.radius_1024, 8);
  EXPECT_DOUBLE_EQ(p.eps, 1e-4);
  EXPECT_EQ(p.foreground, "blur_fusion");
  EXPECT_EQ(p.png_level, 2);
}

TEST(Params, MissingKeysKeepTheBase) {
  bgremove::Params base;
  base.png_level = 7;
  const auto p = parse_params(R"({"eps": 0.01, "blur_sizes_scaled": true})", base);
  EXPECT_DOUBLE_EQ(p.eps, 0.01);
  EXPECT_TRUE(p.blur_sizes_scaled);
  EXPECT_EQ(p.png_level, 7);
}

TEST(Params, RejectsBadInput) {
  for (const char* bad : {"", "{", "[]", R"({"eps": })", R"({"eps": 1,})", R"({"nope": 1})",
                          R"({"png_level": 10})", R"({"png_level": 2.5})", R"({"foreground": "x"})",
                          R"({"eps": 1} trailing)", R"({"eps": 1, "eps": 2})", R"({"blur_sizes_scaled": 1})"}) {
    EXPECT_THROW(parse_params(bad), Error) << bad;
  }
}
