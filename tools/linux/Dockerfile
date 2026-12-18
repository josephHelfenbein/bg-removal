# The build environment for tools/package_linux.sh. It's Ubuntu 22.04, so the
# package runs on glibc 2.35 and newer, with everything the app needs that
# 22.04 has too old a version of (Qt, libjpeg-turbo, libtiff, libspng,
# zlib-ng, CMake) built or downloaded into /opt. tools/package_linux_docker.sh
# builds the image and runs the script in it. Every download is checked
# against its SHA-256.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
# Compilers and tools, the libraries 22.04's versions of are new enough
# (libwebp, lcms2, and libtiff's codecs), and what Qt's X11 platform plugin
# loads, so linuxdeploy can find and bundle it.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config nasm curl ca-certificates xz-utils file python3 python3-pip \
      zlib1g-dev libwebp-dev liblcms2-dev liblzma-dev libzstd-dev \
      libgl-dev libegl-dev libopengl-dev libxkbcommon-dev libfontconfig1-dev libfreetype-dev \
      libglib2.0-0 libdbus-1-3 libx11-6 libx11-xcb1 libxext6 libxfixes3 libxi6 libxrender1 \
      libxcb1 libxcb-cursor0 libxcb-glx0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
      libxcb-render-util0 libxcb-shape0 libxcb-shm0 libxcb-sync1 libxcb-util1 libxcb-xfixes0 \
      libxcb-xinerama0 libxcb-xkb1 libxkbcommon0 libxkbcommon-x11-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir cmake==4.5.1 ninja==1.13.2 meson==1.12.1 aqtinstall==3.3.0

# fetch URL FILE SHA256
RUN printf '#!/bin/sh\nset -e\ncurl -fsSL --retry 5 --retry-all-errors -o "$2" "$1"\necho "$3  $2" | sha256sum -c --quiet -\n' \
      > /usr/local/bin/fetch && chmod +x /usr/local/bin/fetch

# The image libraries, shared, into /opt/deps, each with its license.
WORKDIR /tmp/deps
RUN fetch https://github.com/zlib-ng/zlib-ng/archive/refs/tags/2.3.3.tar.gz zlib-ng.tar.gz \
      f9c65aa9c852eb8255b636fd9f07ce1c406f061ec19a2e7d508b318ca0c907d1 \
    && tar xzf zlib-ng.tar.gz \
    && cmake -G Ninja -S zlib-ng-2.3.3 -B zlib-ng-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/deps -DCMAKE_INSTALL_LIBDIR=lib -DZLIB_COMPAT=OFF \
      -DZLIB_ENABLE_TESTS=OFF -DZLIBNG_ENABLE_TESTS=OFF -DWITH_GTEST=OFF \
    && ninja -C zlib-ng-build install \
    && install -Dm644 zlib-ng-2.3.3/LICENSE.md /opt/deps/share/licenses/zlib-ng/LICENSE.md
RUN fetch https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.2.2/libjpeg-turbo-3.2.2.tar.gz \
      libjpeg-turbo.tar.gz 6d47c2b56790451c118a7a5d6a905c7a0f0ca51ba7adeaf5321f576d95ed385a \
    && tar xzf libjpeg-turbo.tar.gz \
    && cmake -G Ninja -S libjpeg-turbo-3.2.2 -B libjpeg-turbo-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/deps -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF \
    && ninja -C libjpeg-turbo-build install \
    && install -Dm644 -t /opt/deps/share/licenses/libjpeg-turbo libjpeg-turbo-3.2.2/LICENSE.md \
      libjpeg-turbo-3.2.2/README.ijg
RUN fetch https://download.osgeo.org/libtiff/tiff-4.7.2.tar.xz tiff.tar.xz \
      4996f0c4f93094719b1ca5c6279b20e588773ba8a247533e486416fb662ddb88 \
    && tar xJf tiff.tar.xz \
    && cmake -G Ninja -S tiff-4.7.2 -B tiff-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/deps -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_PREFIX_PATH=/opt/deps \
      -Djpeg=ON -Dzlib=ON -Dlzma=ON -Dzstd=ON -Dwebp=OFF -Djbig=OFF -Dlerc=OFF -Dlibdeflate=OFF \
      -Dcxx=OFF -Dtiff-tools=OFF -Dtiff-tests=OFF -Dtiff-contrib=OFF -Dtiff-docs=OFF \
    && ninja -C tiff-build install \
    && install -Dm644 tiff-4.7.2/LICENSE.md /opt/deps/share/licenses/libtiff/LICENSE.md
RUN fetch https://github.com/randy408/libspng/archive/refs/tags/v0.7.4.tar.gz libspng.tar.gz \
      47ec02be6c0a6323044600a9221b049f63e1953faf816903e7383d4dc4234487 \
    && tar xzf libspng.tar.gz \
    && meson setup libspng-build libspng-0.7.4 --prefix=/opt/deps --libdir=lib --buildtype=release \
      -Ddefault_library=shared -Dbuild_examples=false \
    && ninja -C libspng-build install \
    && install -Dm644 libspng-0.7.4/LICENSE /opt/deps/share/licenses/libspng/LICENSE
RUN rm -rf /tmp/deps

# Qt, from Qt's own binaries.
RUN aqt install-qt -O /opt/qt linux desktop 6.12.1 linux_gcc_64 && rm -f aqtinstall.log

# ONNX Runtime's GPU release, built for CUDA 13 and cuDNN 9.
RUN fetch https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz \
      /tmp/ort.tgz f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0 \
    && mkdir /opt/onnxruntime && tar xzf /tmp/ort.tgz -C /opt/onnxruntime --strip-components=1 \
    && rm /tmp/ort.tgz

# linuxdeploy and its Qt plugin, which copy Qt, its plugins and every library
# the app needs that a desktop system can't be counted on to have. They're
# AppImages; APPIMAGE_EXTRACT_AND_RUN lets them run without FUSE.
RUN mkdir /opt/linuxdeploy \
    && fetch https://github.com/linuxdeploy/linuxdeploy/releases/download/1-alpha-20251107-1/linuxdeploy-x86_64.AppImage \
      /opt/linuxdeploy/linuxdeploy-x86_64.AppImage c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d \
    && fetch https://github.com/linuxdeploy/linuxdeploy-plugin-qt/releases/download/1-alpha-20250213-1/linuxdeploy-plugin-qt-x86_64.AppImage \
      /opt/linuxdeploy/linuxdeploy-plugin-qt-x86_64.AppImage 15106be885c1c48a021198e7e1e9a48ce9d02a86dd0a1848f00bdbf3c1c92724 \
    && chmod +x /opt/linuxdeploy/*.AppImage

ENV PATH=/opt/linuxdeploy:$PATH \
    APPIMAGE_EXTRACT_AND_RUN=1 \
    QMAKE=/opt/qt/6.12.1/gcc_64/bin/qmake \
    CMAKE_PREFIX_PATH=/opt/deps:/opt/qt/6.12.1/gcc_64 \
    PKG_CONFIG_PATH=/opt/deps/lib/pkgconfig \
    BGREMOVE_DEPS=/opt/deps \
    BGREMOVE_QT=/opt/qt/6.12.1/gcc_64 \
    ONNXRUNTIME_ROOT=/opt/onnxruntime
WORKDIR /
