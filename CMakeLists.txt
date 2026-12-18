cmake_minimum_required(VERSION 3.20)
project(bgremove VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BGREMOVE_GUI "Build BG Remove, the desktop app (needs Qt 6 Widgets)" ON)
option(BGREMOVE_BUILD_TESTS "Build the tests (needs GoogleTest and tools/requirements-tests.txt)" OFF)
# CUDA is compiled in only when asked for. It needs an ONNX Runtime built with
# it, such as Microsoft's GPU release.
option(BGREMOVE_ENABLE_CUDA "Enable the ONNX Runtime CUDA execution provider" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "An unpacked ONNX Runtime release (include/, lib/); empty means pkg-config")
set(BGREMOVE_PYTHON ${CMAKE_SOURCE_DIR}/.venv/bin/python CACHE FILEPATH "Python with tools/requirements.txt")
set(BGREMOVE_MODEL "" CACHE FILEPATH
    "An ONNX export of the pinned model to use; empty means export one from Hugging Face")

find_package(PkgConfig REQUIRED)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)
pkg_check_modules(SPNG REQUIRED IMPORTED_TARGET spng)
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp libwebpmux)
pkg_check_modules(TIFF REQUIRED IMPORTED_TARGET libtiff-4)
pkg_check_modules(LCMS2 REQUIRED IMPORTED_TARGET lcms2)
pkg_check_modules(ZLIBNG REQUIRED IMPORTED_TARGET zlib-ng)
find_package(Threads REQUIRED)

if(ONNXRUNTIME_ROOT)
  # Microsoft's release ships .pc and CMake files that point at paths that
  # aren't in the release, so they can't be used. The library is looked up
  # again on every configure so switching ONNXRUNTIME_ROOT takes effect.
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

# The installed app looks for ONNX Runtime in ../lib, next to itself, so it
# doesn't depend on where it was built.
include(GNUInstallDirs)
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
else()
  set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

# The filter settings and the model's hash are compiled in, so the app needs no
# config files. Reconfigure when either file changes.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_SOURCE_DIR}/params/params.json ${CMAKE_SOURCE_DIR}/tools/MODEL.lock)
file(READ ${CMAKE_SOURCE_DIR}/params/params.json BGREMOVE_PARAMS_JSON)
file(STRINGS ${CMAKE_SOURCE_DIR}/tools/MODEL.lock lock_lines REGEX "^onnx_(file|sha256) *=")
set(onnx_file "")
set(onnx_sha256 "")
foreach(line IN LISTS lock_lines)
  if(line MATCHES "^([a-z0-9_]+) *= *([^ ]+)")
    set(${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
  endif()
endforeach()
if(NOT onnx_file OR NOT onnx_sha256)
  message(FATAL_ERROR "tools/MODEL.lock has no onnx_file / onnx_sha256")
endif()

# The model. The first configure of a build tree downloads BiRefNet from
# Hugging Face and converts it to ONNX with tools/export_onnx.py (450 MB to
# download, then about half a minute and 7 GB of RAM). Later configures reuse
# the file. Its hash is compiled in so the app can detect a damaged copy.
if(BGREMOVE_MODEL)
  set(BGREMOVE_MODEL_PATH ${BGREMOVE_MODEL})
else()
  set(BGREMOVE_MODEL_PATH ${CMAKE_BINARY_DIR}/models/${onnx_file})
endif()
if(NOT EXISTS ${BGREMOVE_MODEL_PATH})
  if(BGREMOVE_MODEL)
    message(FATAL_ERROR "BGREMOVE_MODEL is ${BGREMOVE_MODEL}, which doesn't exist")
  endif()
  if(NOT EXISTS ${BGREMOVE_PYTHON})
    message(FATAL_ERROR "Exporting the model needs Python with tools/requirements.txt, and there's none at "
                        "${BGREMOVE_PYTHON}. Make the venv (see the README) or set -DBGREMOVE_PYTHON=..., "
                        "or pass an exported model with -DBGREMOVE_MODEL=...")
  endif()
  message(STATUS "Exporting the model from Hugging Face to ${BGREMOVE_MODEL_PATH}")
  execute_process(COMMAND ${BGREMOVE_PYTHON} ${CMAKE_SOURCE_DIR}/tools/export_onnx.py ${BGREMOVE_MODEL_PATH}
                  RESULT_VARIABLE export_result)
  if(NOT export_result EQUAL 0)
    message(FATAL_ERROR "tools/export_onnx.py failed (${export_result})")
  endif()
endif()
# The packaging scripts read it from the cache.
set(BGREMOVE_MODEL_PATH ${BGREMOVE_MODEL_PATH} CACHE INTERNAL "The model the build uses")
file(SHA256 ${BGREMOVE_MODEL_PATH} BGREMOVE_MODEL_SHA256)
if(NOT BGREMOVE_MODEL_SHA256 STREQUAL onnx_sha256)
  message(WARNING "${BGREMOVE_MODEL_PATH} has SHA-256 ${BGREMOVE_MODEL_SHA256}, not the reference export's "
                  "${onnx_sha256} from tools/MODEL.lock. It's used anyway; the model tests check it against "
                  "PyTorch.")
endif()
configure_file(src/embedded.hpp.in ${CMAKE_BINARY_DIR}/generated/embedded.hpp @ONLY)

set(BGREMOVE_WARNINGS -Wall -Wextra -Wpedantic)

set(BGREMOVE_CORE_SOURCES
  src/io/color.cpp
  src/io/decode.cpp
  src/io/encode.cpp
  src/io/metadata.cpp
  src/io/sha256.cpp
  src/edits.cpp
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

add_library(bgremove_core STATIC ${BGREMOVE_CORE_SOURCES})
target_include_directories(bgremove_core
  PUBLIC ${CMAKE_SOURCE_DIR}/include
  PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
# No fused multiply-add, so float results match the NumPy reference exactly.
target_compile_options(bgremove_core PRIVATE ${BGREMOVE_WARNINGS} -ffp-contract=off)
target_compile_definitions(bgremove_core PRIVATE BGREMOVE_VERSION="${PROJECT_VERSION}")
# Public so the tests know whether to run on CUDA too.
target_compile_definitions(bgremove_core PUBLIC $<$<BOOL:${BGREMOVE_ENABLE_CUDA}>:BGREMOVE_HAVE_CUDA>)
target_link_libraries(bgremove_core PUBLIC PkgConfig::TURBOJPEG PkgConfig::SPNG PkgConfig::WEBP PkgConfig::TIFF
                      PkgConfig::LCMS2 PkgConfig::ZLIBNG Threads::Threads ${BGREMOVE_ORT})

# The command-line tool. The tests use it, and it's handy for trying settings.
# It isn't installed with the app.
add_executable(bgremove src/cli/main.cpp src/cli/args.cpp)
target_include_directories(bgremove PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(bgremove PRIVATE bgremove_core)
target_compile_definitions(bgremove PRIVATE BGREMOVE_VERSION="${PROJECT_VERSION}")
target_compile_options(bgremove PRIVATE ${BGREMOVE_WARNINGS})

# BG Remove, the desktop app. Most of it is a library so the tests can drive
# the window directly.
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

  # Linux install layout: bin/bg-remove, its .desktop file, the model in
  # share/bgremove/models (where model_file.cpp looks), and the ONNX Runtime
  # libraries in lib/, since most distributions don't package the version we
  # need. Qt, CUDA and cuDNN come from the system. On macOS,
  # tools/package_macos.sh builds the .app bundle instead.
  if(NOT APPLE)
    set_target_properties(bgremove_app PROPERTIES OUTPUT_NAME bg-remove)
    install(TARGETS bgremove_app RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES src/gui/com.josephhelfenbein.bgremove.desktop DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
    install(FILES ${BGREMOVE_MODEL_PATH} DESTINATION ${CMAKE_INSTALL_DATADIR}/bgremove/models RENAME ${onnx_file})
    if(ONNXRUNTIME_ROOT)
      # The library and, in the GPU release, the providers the app uses (not TensorRT's).
      file(GLOB ort_libs ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so* ${ONNXRUNTIME_ROOT}/lib/libonnxruntime_providers_shared.so
           ${ONNXRUNTIME_ROOT}/lib/libonnxruntime_providers_cuda.so)
      install(FILES ${ort_libs} DESTINATION ${CMAKE_INSTALL_LIBDIR})
      install(FILES ${ONNXRUNTIME_ROOT}/LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR} RENAME onnxruntime-LICENSE.txt)
      install(FILES ${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt DESTINATION ${CMAKE_INSTALL_DOCDIR}
              RENAME onnxruntime-ThirdPartyNotices.txt)
    endif()
    install(FILES README.md THIRD_PARTY_NOTICES.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
  endif()
endif()

if(BGREMOVE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)

  set(BGREMOVE_TEST_MODEL ${BGREMOVE_MODEL_PATH} CACHE FILEPATH "ONNX model for the inference tests")
  set(golden_dir ${CMAKE_BINARY_DIR}/golden)
  set(have_model FALSE)
  if(EXISTS ${BGREMOVE_TEST_MODEL})
    set(have_model TRUE)
  endif()

  # Most tests compare against results from the Python reference. The
  # golden_data test writes them before anything else runs.
  if(EXISTS ${BGREMOVE_PYTHON})
    set(golden_args ${CMAKE_SOURCE_DIR}/tools/make_golden.py ${golden_dir})
    if(have_model)
      list(APPEND golden_args --a0)
    endif()
    add_test(NAME golden_data COMMAND ${BGREMOVE_PYTHON} ${golden_args})
    set_tests_properties(golden_data PROPERTIES FIXTURES_SETUP golden)
  else()
    message(WARNING "No Python venv at ${BGREMOVE_PYTHON}, so the tests that need golden data will fail. "
                    "They need tools/requirements-tests.txt.")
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

  # These run the model, so they take a few minutes on the CPU.
  if(have_model)
    bgremove_test(bgremove_model_tests tests/test_model.cpp)
  else()
    message(STATUS "No model at ${BGREMOVE_TEST_MODEL}, so the inference tests aren't built")
  endif()
endif()

