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
option(BGREMOVE_GUI "Build BG Remove, the desktop app (needs Qt 6 Widgets)" OFF)
# The GPU providers are compiled in only when asked for. They need an ONNX
# Runtime built with them, such as Microsoft's GPU release.
option(BGREMOVE_ENABLE_CUDA "Enable the ONNX Runtime CUDA execution provider" OFF)
option(BGREMOVE_ENABLE_TENSORRT "Enable the ONNX Runtime TensorRT execution provider" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "An unpacked ONNX Runtime release (include/, lib/); empty means pkg-config")
set(TENSORRT_ROOT "" CACHE PATH "An unpacked TensorRT release, added to the runtime search path")
set(BGREMOVE_MODEL_URL "https://github.com/josephHelfenbein/bg-removal/releases/download/models-v1"
    CACHE STRING "Where download-model fetches the model files from (URL/FILE)")

find_package(PkgConfig REQUIRED)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)
pkg_check_modules(SPNG REQUIRED IMPORTED_TARGET spng)
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp libwebpmux)
pkg_check_modules(TIFF REQUIRED IMPORTED_TARGET libtiff-4)
pkg_check_modules(LCMS2 REQUIRED IMPORTED_TARGET lcms2)
pkg_check_modules(ZLIBNG REQUIRED IMPORTED_TARGET zlib-ng)
# Only the bgremove executable links libcurl, for download-model.
pkg_check_modules(CURL REQUIRED IMPORTED_TARGET libcurl)
find_package(Threads REQUIRED)

if(ONNXRUNTIME_ROOT)
  # The release's own .pc and CMake files point at paths it doesn't ship.
  # Found again on every configure, so pointing ONNXRUNTIME_ROOT at another
  # release takes effect instead of the cached library from the last one.
  unset(ONNXRUNTIME_LIBRARY CACHE)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  add_library(onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION ${ONNXRUNTIME_LIBRARY}
    INTERFACE_INCLUDE_DIRECTORIES ${ONNXRUNTIME_ROOT}/include)
  set(BGREMOVE_ORT onnxruntime)
else()
  pkg_check_modules(ONNXRUNTIME REQUIRED IMPORTED_TARGET libonnxruntime)
  set(BGREMOVE_ORT PkgConfig::ONNXRUNTIME)
endif()

# ONNX Runtime dlopens its TensorRT provider, which has no search path of its
# own for libnvinfer and libnvonnxparser. The executable's DT_RPATH covers
# them (DT_RUNPATH wouldn't). In the build tree that's TENSORRT_ROOT;
# installed, it's ../lib, which holds ONNX Runtime, and TensorRT comes from
# the system's library path.
include(GNUInstallDirs)
if(BGREMOVE_ENABLE_TENSORRT)
  add_link_options(-Wl,--disable-new-dtags)
  if(TENSORRT_ROOT)
    list(APPEND CMAKE_BUILD_RPATH ${TENSORRT_ROOT}/lib)
  endif()
endif()
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
else()
  set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

# The tuned settings and the model hash are baked in at build time.
# Reconfigure when either file changes.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_SOURCE_DIR}/params/params.json ${CMAKE_SOURCE_DIR}/tools/MODEL.lock)
file(READ ${CMAKE_SOURCE_DIR}/params/params.json BGREMOVE_PARAMS_JSON)
file(STRINGS ${CMAKE_SOURCE_DIR}/tools/MODEL.lock lock_lines REGEX "^(lite_)?onnx_(fp16_)?(file|sha256) *=")
foreach(name onnx_file onnx_sha256 onnx_fp16_file onnx_fp16_sha256)
  set(${name} "")
  set(lite_${name} "")
endforeach()
foreach(line IN LISTS lock_lines)
  if(line MATCHES "^([a-z0-9_]+) *= *([^ ]+)")
    set(${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
  endif()
endforeach()
if(NOT onnx_file OR NOT onnx_sha256)
  message(FATAL_ERROR "tools/MODEL.lock has no onnx_file / onnx_sha256; run tools/export_onnx.py")
endif()
set(BGREMOVE_MODEL_FILE ${onnx_file})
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
  src/edits.cpp
  src/infer/gpu.cpp
  src/infer/postprocess.cpp
  src/infer/preprocess.cpp
  src/infer/session.cpp
  src/refine/compose.cpp
  src/refine/fast_guided_filter.cpp
  src/refine/foreground.cpp
  src/refine/render.cpp
  src/params.cpp
  src/pipeline.cpp
  src/remover.cpp
  src/steps.cpp
  src/version.cpp
)
set(BGREMOVE_IO_LIBS PkgConfig::TURBOJPEG PkgConfig::SPNG PkgConfig::WEBP PkgConfig::TIFF
    PkgConfig::LCMS2 PkgConfig::ZLIBNG Threads::Threads)

add_library(bgremove_core STATIC ${BGREMOVE_CORE_SOURCES})
target_include_directories(bgremove_core
  PUBLIC ${CMAKE_SOURCE_DIR}/include
  PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
# No FMA contraction, so float results match the NumPy reference bit for bit.
target_compile_options(bgremove_core PRIVATE ${BGREMOVE_WARNINGS} -ffp-contract=off)
target_compile_definitions(bgremove_core PRIVATE BGREMOVE_VERSION="${PROJECT_VERSION}")
# Public so the tests know which providers to run on.
target_compile_definitions(bgremove_core PUBLIC
  $<$<BOOL:${BGREMOVE_ENABLE_CUDA}>:BGREMOVE_HAVE_CUDA>
  $<$<BOOL:${BGREMOVE_ENABLE_TENSORRT}>:BGREMOVE_HAVE_TENSORRT>)
target_link_libraries(bgremove_core PUBLIC ${BGREMOVE_IO_LIBS} ${BGREMOVE_ORT} ${CMAKE_DL_LIBS})

add_executable(bgremove src/cli/main.cpp src/cli/args.cpp src/cli/batch.cpp src/cli/download.cpp)
target_include_directories(bgremove PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(bgremove PRIVATE bgremove_core PkgConfig::CURL)
target_compile_definitions(bgremove PRIVATE BGREMOVE_VERSION="${PROJECT_VERSION}")

# cmake --install: the binary, and with ONNXRUNTIME_ROOT the ONNX Runtime
# libraries it was built against, providers included (ONNX Runtime loads them
# from its own folder). CUDA, cuDNN and TensorRT stay the system's. On macOS,
# tools/package_macos.sh adds the image libraries afterwards.
install(TARGETS bgremove RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(ONNXRUNTIME_ROOT)
  file(GLOB ort_libs ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so* ${ONNXRUNTIME_ROOT}/lib/libonnxruntime_providers_*.so
       ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.[0-9]*.dylib)  # not the unversioned copy nothing loads
  install(FILES ${ort_libs} DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(FILES ${ONNXRUNTIME_ROOT}/LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR} RENAME onnxruntime-LICENSE.txt)
  install(FILES ${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt DESTINATION ${CMAKE_INSTALL_DOCDIR}
          RENAME onnxruntime-ThirdPartyNotices.txt)
endif()
install(FILES README.md THIRD_PARTY_NOTICES.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
target_compile_options(bgremove PRIVATE ${BGREMOVE_WARNINGS})

# BG Remove, the desktop app. Its code is a library so the tests can drive the
# window without the app bundle.
if(BGREMOVE_GUI)
  find_package(Qt6 6.5 REQUIRED COMPONENTS Widgets)
  add_library(bgremove_gui STATIC
    src/gui/app.cpp
    src/gui/image_view.cpp
    src/gui/main_window.cpp
    src/gui/model_file.cpp
    src/gui/preview.cpp
    src/gui/worker.cpp
  )
  target_include_directories(bgremove_gui PUBLIC ${CMAKE_SOURCE_DIR}/src PRIVATE ${CMAKE_BINARY_DIR}/generated)
  target_link_libraries(bgremove_gui PUBLIC bgremove_core Qt6::Widgets)
  target_compile_options(bgremove_gui PRIVATE ${BGREMOVE_WARNINGS})
  set_target_properties(bgremove_gui PROPERTIES AUTOMOC ON)

  qt_add_executable(bgremove_app MACOSX_BUNDLE src/gui/main.cpp)
  set_target_properties(bgremove_app PROPERTIES
    OUTPUT_NAME "BG Remove"
    MACOSX_BUNDLE_INFO_PLIST ${CMAKE_SOURCE_DIR}/src/gui/Info.plist.in
    MACOSX_BUNDLE_BUNDLE_NAME "BG Remove"
    MACOSX_BUNDLE_GUI_IDENTIFIER com.josephhelfenbein.bgremove
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION}
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION})
  target_link_libraries(bgremove_app PRIVATE bgremove_gui)
  set_target_properties(bgremove_app PROPERTIES AUTOMOC ON)
  target_compile_options(bgremove_app PRIVATE ${BGREMOVE_WARNINGS})

  # On Linux the app is bin/bg-remove, with a .desktop file named like the one
  # main.cpp gives Qt. Qt comes from the system; tools/package_linux.sh --app
  # adds the model to share/bgremove/models, where model_file.cpp looks.
  if(NOT APPLE AND NOT WIN32)
    set_target_properties(bgremove_app PROPERTIES OUTPUT_NAME bg-remove)
    install(TARGETS bgremove_app RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES src/gui/com.josephhelfenbein.bgremove.desktop DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
  endif()
endif()

if(BGREMOVE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)

  set(BGREMOVE_PYTHON ${CMAKE_SOURCE_DIR}/.venv/bin/python CACHE FILEPATH "Python with tools/requirements.txt")
  set(BGREMOVE_TEST_MODEL ${CMAKE_SOURCE_DIR}/work/models/${BGREMOVE_MODEL_FILE}
      CACHE FILEPATH "ONNX model for the inference tests")
  # The FP16 copy for the CUDA FP16 test; -DBGREMOVE_TEST_MODEL_FP16=... to override.
  if(NOT DEFINED BGREMOVE_TEST_MODEL_FP16 AND onnx_fp16_file)
    set(BGREMOVE_TEST_MODEL_FP16 ${CMAKE_SOURCE_DIR}/work/models/${onnx_fp16_file})
  endif()
  # The lite model, which the download tests serve over loopback because it's small.
  if(NOT DEFINED BGREMOVE_TEST_MODEL_LITE AND lite_onnx_file)
    set(BGREMOVE_TEST_MODEL_LITE ${CMAKE_SOURCE_DIR}/work/models/${lite_onnx_file})
  endif()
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
      BGREMOVE_TEST_MODEL_FP16="${BGREMOVE_TEST_MODEL_FP16}"
      BGREMOVE_TEST_MODEL_LITE="${BGREMOVE_TEST_MODEL_LITE}"
      BGREMOVE_EXE="$<TARGET_FILE:bgremove>")
    add_dependencies(${name} bgremove)
    gtest_discover_tests(${name} PROPERTIES FIXTURES_REQUIRED golden)
  endfunction()

  bgremove_test(bgremove_tests
    tests/test_cli.cpp
    tests/test_compose.cpp
    tests/test_decode.cpp
    tests/test_download.cpp
    tests/test_edits.cpp
    tests/test_encode.cpp
    tests/test_metadata.cpp
    tests/test_params.cpp
    tests/test_preprocess.cpp
    tests/test_refine.cpp
    tests/test_remover.cpp
    tests/test_sha256.cpp
    tests/test_version.cpp
  )
  # The app's window, driven without a screen. Needs the model too.
  if(BGREMOVE_GUI)
    find_package(Qt6 REQUIRED COMPONENTS Test)
    add_executable(bgremove_gui_tests tests/test_gui.cpp)
    target_link_libraries(bgremove_gui_tests PRIVATE bgremove_gui Qt6::Test)
    set_target_properties(bgremove_gui_tests PROPERTIES AUTOMOC ON)
    target_compile_options(bgremove_gui_tests PRIVATE ${BGREMOVE_WARNINGS})
    target_compile_definitions(bgremove_gui_tests PRIVATE BGREMOVE_GOLDEN_DIR="${golden_dir}"
                               BGREMOVE_EXE="$<TARGET_FILE:bgremove>" BGREMOVE_APP="$<TARGET_FILE:bgremove_app>")
    add_dependencies(bgremove_gui_tests bgremove bgremove_app)
    if(have_model)
      add_test(NAME gui COMMAND bgremove_gui_tests)
      set_tests_properties(gui PROPERTIES FIXTURES_REQUIRED golden
                           ENVIRONMENT "QT_QPA_PLATFORM=offscreen;BGREMOVE_APP_MODEL=${BGREMOVE_TEST_MODEL}")
    endif()
  endif()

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
