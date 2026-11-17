cmake_minimum_required(VERSION 3.20)
project(bgremove VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BGREMOVE_BUILD_TESTS "Build the unit tests" ON)
option(BGREMOVE_FUZZ "Build the libFuzzer targets (on macOS this needs Homebrew llvm)" OFF)
# For Phase 4 on the GPU machine. Nothing uses them yet.
option(BGREMOVE_ENABLE_CUDA "Enable the ONNX Runtime CUDA execution provider" OFF)
option(BGREMOVE_ENABLE_TENSORRT "Enable the ONNX Runtime TensorRT execution provider" OFF)

set(BGREMOVE_WARNINGS -Wall -Wextra -Wpedantic)

add_library(bgremove_core STATIC src/version.cpp)
target_include_directories(bgremove_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bgremove_core PRIVATE ${BGREMOVE_WARNINGS})
target_compile_definitions(bgremove_core PRIVATE BGREMOVE_VERSION="${PROJECT_VERSION}")

add_executable(bgremove src/cli/main.cpp)
target_link_libraries(bgremove PRIVATE bgremove_core)
target_compile_options(bgremove PRIVATE ${BGREMOVE_WARNINGS})

if(BGREMOVE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(bgremove_tests tests/test_version.cpp)
  target_link_libraries(bgremove_tests PRIVATE bgremove_core GTest::gtest_main)
  target_compile_options(bgremove_tests PRIVATE ${BGREMOVE_WARNINGS})
  include(GoogleTest)
  gtest_discover_tests(bgremove_tests)
endif()

if(BGREMOVE_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "BGREMOVE_FUZZ needs clang with libFuzzer")
  endif()
  set(BGREMOVE_FUZZ_FLAGS -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer)
  add_executable(fuzz_smoke fuzz/fuzz_smoke.cpp)
  target_link_libraries(fuzz_smoke PRIVATE bgremove_core)
  target_compile_options(fuzz_smoke PRIVATE ${BGREMOVE_WARNINGS} ${BGREMOVE_FUZZ_FLAGS})
  target_link_options(fuzz_smoke PRIVATE ${BGREMOVE_FUZZ_FLAGS})
endif()
