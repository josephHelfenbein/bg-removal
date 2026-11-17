#include <gtest/gtest.h>

#include <cstring>

#include "bgremove/version.hpp"

TEST(Version, NonEmpty) {
  ASSERT_NE(bgremove::version(), nullptr);
  EXPECT_GT(std::strlen(bgremove::version()), 0u);
}
