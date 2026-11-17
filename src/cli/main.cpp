#include <cstdio>
#include <cstring>

#include "bgremove/version.hpp"

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
    std::printf("bgremove %s\n", bgremove::version());
    return 0;
  }
  // Only --version for now; the actual pipeline comes in Phase 2.
  std::fprintf(stderr, "usage: bgremove --version\n");
  return 2;
}
