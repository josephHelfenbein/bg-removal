cmake_minimum_required(VERSION 3.20)
project(bgremove VERSION 0.1.0 LANGUAGES C CXX)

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

find_package(PkgConfig REQUIRED)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)
pkg_check_modules(SPNG REQUIRED IMPORTED_TARGET spng)
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp libwebpmux)
pkg_check_modules(TIFF REQUIRED IMPORTED_TARGET libtiff-4)
pkg_check_modules(LCMS2 REQUIRED IMPORTED_TARGET lcms2)
pkg_check_modules(ONNXRUNTIME REQUIRED IMPORTED_TARGET libonnxruntime)
find_package(Threads REQUIRED)

# The tuned settings and the model hash are baked in at build time.
# Reconfigure when either file changes.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_SOURCE_DIR}/params/params.json ${CMAKE_SOURCE_DIR}/tools/MODEL.lock)
file(READ ${CMAKE_SOURCE_DIR}/params/params.json BGREMOVE_PARAMS_JSON)
file(STRINGS ${CMAKE_SOURCE_DIR}/tools/MODEL.lock lock_lines REGEX "^onnx_(file|sha256) *=")
foreach(line IN LISTS lock_lines)
  if(line MATCHES "^(onnx_[a-z0-9]+) *= *([^ ]+)")
    set(${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
  endif()
endforeach()
if(NOT onnx_file OR NOT onnx_sha256)
  message(FATAL_ERROR "tools/MODEL.lock has no onnx_file / onnx_sha256; run tools/export_onnx.py")
endif()
set(BGREMOVE_MODEL_FILE ${onnx_file})
set(BGREMOVE_MODEL_SHA256 ${onnx_sha256})
configure_file(src/embedded.hpp.in ${CMAKE_BINARY_DIR}/generated/embedded.hpp @ONLY)

set(BGREMOVE_WARNINGS -Wall -Wextra -Wpedantic)

# Decoding, encoding and metadata. Kept separate so the fuzz targets don't
# need ONNX Runtime.
set(BGREMOVE_IO_SOURCES
  src/io/color.cpp
  src/io/decode.cpp
  src/io/encode.cpp
  src/io/metadata.cpp
  src/io/sha256.cpp
)
set(BGREMOVE_CORE_SOURCES
  ${BGREMOVE_IO_SOURCES}
  src/infer/postprocess.cpp
  src/infer/preprocess.cpp
  src/infer/session.cpp
  src/refine/compose.cpp
  src/refine/fast_guided_filter.cpp
  src/refine/foreground.cpp
  src/refine/render.cpp
  src/params.cpp
  src/pipeline.cpp
  src/version.cpp
)
set(BGREMOVE_IO_LIBS PkgConfig::TURBOJPEG PkgConfig::SPNG PkgConfig::WEBP PkgConfig::TIFF
    PkgConfig::LCMS2 Threads::Threads)

add_library(bgremove_core STATIC ${BGREMOVE_CORE_SOURCES})
target_include_directories(bgremove_core
  PUBLIC ${CMAKE_SOURCE_DIR}/include
  PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
# No FMA contraction, so float results match the NumPy reference bit for bit.
target_compile_options(bgremove_core PRIVATE ${BGREMOVE_WARNINGS} -ffp-contract=off)
target_compile_definitions(bgremove_core PRIVATE BGREMOVE_VERSION="${PROJECT_VERSION}")
target_link_libraries(bgremove_core PUBLIC ${BGREMOVE_IO_LIBS} PkgConfig::ONNXRUNTIME)

add_executable(bgremove src/cli/main.cpp src/cli/args.cpp)
target_include_directories(bgremove PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(bgremove PRIVATE bgremove_core)
target_compile_options(bgremove PRIVATE ${BGREMOVE_WARNINGS})

if(BGREMOVE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)

  set(BGREMOVE_PYTHON ${CMAKE_SOURCE_DIR}/.venv/bin/python CACHE FILEPATH "Python with tools/requirements.txt")
  set(BGREMOVE_TEST_MODEL ${CMAKE_SOURCE_DIR}/work/models/${BGREMOVE_MODEL_FILE}
      CACHE FILEPATH "ONNX model for the inference tests")
  set(golden_dir ${CMAKE_BINARY_DIR}/golden)
  set(have_model FALSE)
  if(EXISTS ${BGREMOVE_TEST_MODEL})
    set(have_model TRUE)
  endif()

  # Most tests compare against data from the Python reference, which the
  # golden_data test writes before anything else runs.
  if(EXISTS ${BGREMOVE_PYTHON})
    set(golden_args ${CMAKE_SOURCE_DIR}/tools/make_golden.py ${golden_dir})
    if(have_model)
      list(APPEND golden_args --a0)
    endif()
    add_test(NAME golden_data COMMAND ${BGREMOVE_PYTHON} ${golden_args})
    set_tests_properties(golden_data PROPERTIES FIXTURES_SETUP golden)
  else()
    message(WARNING "No Python venv at ${BGREMOVE_PYTHON}, so the tests that need golden data will fail")
  endif()

  function(bgremove_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                               ${CMAKE_BINARY_DIR}/generated)
    target_link_libraries(${name} PRIVATE bgremove_core GTest::gtest_main)
    target_compile_options(${name} PRIVATE ${BGREMOVE_WARNINGS})
    target_compile_definitions(${name} PRIVATE
      BGREMOVE_GOLDEN_DIR="${golden_dir}"
      BGREMOVE_TEST_MODEL="${BGREMOVE_TEST_MODEL}"
      BGREMOVE_EXE="$<TARGET_FILE:bgremove>")
    add_dependencies(${name} bgremove)
    gtest_discover_tests(${name} PROPERTIES FIXTURES_REQUIRED golden)
  endfunction()

  bgremove_test(bgremove_tests
    tests/test_cli.cpp
    tests/test_compose.cpp
    tests/test_decode.cpp
    tests/test_encode.cpp
    tests/test_metadata.cpp
    tests/test_params.cpp
    tests/test_preprocess.cpp
    tests/test_refine.cpp
    tests/test_sha256.cpp
    tests/test_version.cpp
  )
  # These need the 929 MB model and take a few minutes on CPU.
  if(have_model)
    bgremove_test(bgremove_model_tests tests/test_model.cpp)
  else()
    message(STATUS "No model at ${BGREMOVE_TEST_MODEL}, so the inference tests aren't built")
  endif()
endif()

if(BGREMOVE_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "BGREMOVE_FUZZ needs clang with libFuzzer")
  endif()
  # UBSan's "function" check breaks C++ exception unwinding when ASan is on
  # and lld links on macOS, so it's left out.
  set(sanitizers -fsanitize=address,undefined -fno-sanitize=function -fno-omit-frame-pointer)
  set(fuzz_link ${sanitizers} -fsanitize=fuzzer)
  if(APPLE)
    # Apple's ld can't link objects from a newer Homebrew LLVM; use lld.
    find_program(BGREMOVE_LLD ld64.lld REQUIRED)
    list(APPEND fuzz_link -fuse-ld=lld)
  endif()
  add_library(bgremove_io_fuzz STATIC ${BGREMOVE_IO_SOURCES})
  target_include_directories(bgremove_io_fuzz PUBLIC ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
  target_compile_options(bgremove_io_fuzz PRIVATE ${BGREMOVE_WARNINGS} ${sanitizers} -fsanitize=fuzzer-no-link)
  target_link_libraries(bgremove_io_fuzz PUBLIC ${BGREMOVE_IO_LIBS})
  foreach(target jpeg png webp tiff exif)
    if(target STREQUAL exif)
      add_executable(fuzz_exif fuzz/fuzz_exif.cpp)
    else()
      add_executable(fuzz_${target} fuzz/fuzz_decode.cpp)
      target_compile_definitions(fuzz_${target} PRIVATE FUZZ_FORMAT_${target})
    endif()
    target_link_libraries(fuzz_${target} PRIVATE bgremove_io_fuzz)
    target_compile_options(fuzz_${target} PRIVATE ${BGREMOVE_WARNINGS} ${sanitizers} -fsanitize=fuzzer)
    target_link_options(fuzz_${target} PRIVATE ${fuzz_link})
  endforeach()
endif()
