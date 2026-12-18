#!/bin/sh
# Packages BG Remove as a Linux tarball for x86_64 distributions with glibc
# 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later). The app, Qt,
# the image libraries, ONNX Runtime with its CUDA provider and the model are
# all inside. From the system it needs only what a desktop has (X11 or
# XWayland, OpenGL, fontconfig) and, to run the model on an NVIDIA GPU, the
# driver, CUDA 13 and cuDNN 9; without those it runs on the CPU.
#
#   tools/package_linux_docker.sh [OUT_DIR]
#
# runs this script in the build image from tools/linux/Dockerfile, on Linux or
# on a Mac. Run directly, as tools/package_linux.sh [OUT_DIR], it needs that
# image's environment. OUT_DIR defaults to work/release. BGREMOVE_MODEL names
# the ONNX export to bundle, BGREMOVE_BUILD_DIR the build folder
# (build-linux-app/). Before packing, it runs the finished app once on
# BGREMOVE_CHECK_IMAGE (or a picture from docs/images) and fails if it loaded
# anything from the build environment instead of the tarball.
set -eu

repo=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$repo/work/release}
build=${BGREMOVE_BUILD_DIR:-$repo/build-linux-app}
fail() {
  echo "package_linux.sh: $*" >&2
  exit 1
}
for v in ONNXRUNTIME_ROOT BGREMOVE_DEPS BGREMOVE_QT QMAKE; do
  eval "[ -n \"\${$v:-}\" ]" || fail "$v isn't set; run tools/package_linux_docker.sh instead"
done
command -v linuxdeploy-x86_64.AppImage > /dev/null || fail "no linuxdeploy-x86_64.AppImage on PATH"
ort=$ONNXRUNTIME_ROOT
[ -f "$ort/lib/libonnxruntime_providers_cuda.so" ] || fail "$ort isn't ONNX Runtime's GPU release"

# Configuring exports the model from Hugging Face the first time, unless
# BGREMOVE_MODEL names one.
cmake -G Ninja -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBGREMOVE_BUILD_TESTS=OFF -DBGREMOVE_GUI=ON \
  -DONNXRUNTIME_ROOT="$ort" -DBGREMOVE_ENABLE_CUDA=ON -DBGREMOVE_MODEL="${BGREMOVE_MODEL:-}"
ninja -C "$build" ${JOBS:+-j "$JOBS"} bgremove_app

version=$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$build/CMakeCache.txt")
name=BG-Remove-$version-linux-x86_64
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
root=$stage/$name
cmake --install "$build" --prefix "$root/usr"

# linuxdeploy copies Qt, its plugins and every library the app loads into
# usr/lib, except the ones every desktop has (glibc, OpenGL, X11, fontconfig:
# its excludelist), and points them at each other with RUNPATH. Two things
# are kept out of its way: the CUDA provider, which loads CUDA and cuDNN from
# the system, and the .desktop file, which it would want an icon for.
mkdir "$stage/aside"
mv "$root/usr/lib/libonnxruntime_providers_cuda.so" "$root/usr/share/applications" "$stage/aside/"
echo "bundling the libraries"
if ! LD_LIBRARY_PATH=$BGREMOVE_DEPS/lib:$BGREMOVE_QT/lib EXTRA_PLATFORM_PLUGINS=libqoffscreen.so \
  linuxdeploy-x86_64.AppImage --appdir "$root" --executable "$root/usr/bin/bg-remove" --plugin qt \
  > "$stage/linuxdeploy.log" 2>&1; then
  tail -n 40 "$stage/linuxdeploy.log" >&2
  fail "linuxdeploy failed"
fi
mv "$stage/aside/libonnxruntime_providers_cuda.so" "$root/usr/lib/"
mv "$stage/aside/applications" "$root/usr/share/"
# The app decodes images itself, so Qt's image format plugins are dead weight,
# and apprun-hooks is only used by AppImages.
rm -rf "$root/usr/plugins/imageformats" "$root/apprun-hooks"

# The licenses of everything bundled: Qt's, those of the libraries built for
# the image, and for each library linuxdeploy took from Ubuntu, its package's.
lic=$root/usr/share/doc/bgremove/licenses
mkdir -p "$lic/qtbase"
cp "$repo/tools/licenses/LGPL-3.0.txt" "$repo/tools/licenses/GPL-3.0.txt" "$lic/qtbase/"
cp -R "$BGREMOVE_DEPS/share/licenses/." "$lic/"
for lib in "$root"/usr/lib/*.so*; do
  base=$(basename "$lib")
  case $base in libonnxruntime*) continue ;; esac  # CMake installed its license
  [ -e "$BGREMOVE_QT/lib/$base" ] && continue
  [ -e "$BGREMOVE_DEPS/lib/$base" ] && continue
  pkg=$(dpkg -S "*/$base" 2> /dev/null | head -n 1 | cut -d: -f1)
  [ -n "$pkg" ] && [ -f "/usr/share/doc/$pkg/copyright" ] || fail "no license file for $base"
  mkdir -p "$lic/$pkg"
  cp "/usr/share/doc/$pkg/copyright" "$lic/$pkg/"
done

ln -s usr/bin/bg-remove "$root/bg-remove"
cat > "$root/README.txt" << EOF
BG Remove $version for Linux (x86_64)

Run ./bg-remove in this folder. It needs a 64-bit Linux desktop from 2022 or
later (glibc 2.35 or newer, X11 or Wayland) and about 6 GB of free memory.

To run the model on an NVIDIA GPU it needs the NVIDIA driver (580 or newer),
CUDA 13 and cuDNN 9 for CUDA 13, installed from your distribution or from
NVIDIA. Without them it runs on the CPU, which takes 10 seconds or more a photo.
Started from a terminal, it says which one it's using and why.

To add it to your applications menu, run this in this folder:

  mkdir -p ~/.local/share/applications
  sed "s|Exec=bg-remove|Exec=\$PWD/bg-remove|" usr/share/applications/com.josephhelfenbein.bgremove.desktop \\
    > ~/.local/share/applications/com.josephhelfenbein.bgremove.desktop

The licenses of BG Remove's parts are in usr/share/doc/bgremove.
EOF

# Run it once, as a user without the build environment would: --check opens
# the image, checks and runs the bundled model and saves the cutout.
# LD_DEBUG=libs lists each library as it's initialized.
check_image=${BGREMOVE_CHECK_IMAGE:-$repo/docs/images/app.jpg}
mkdir "$stage/home"
echo "running the app on $check_image"
if ! env -i HOME="$stage/home" PATH=/usr/bin:/bin QT_QPA_PLATFORM=offscreen LD_DEBUG=libs \
  "$root/bg-remove" --check "$check_image" "$stage/check_out.png" 2> "$stage/check.log"; then
  grep -v '^ *[0-9]*:' "$stage/check.log" >&2
  fail "the app's --check run failed"
fi
grep -v '^ *[0-9]*:' "$stage/check.log" || true
# ld.so names them as it found them (bin/../lib/...), so each path, and each
# folder they're compared with, is resolved first.
sed -n 's/^ *[0-9]*:[[:space:]]*calling init: //p' "$stage/check.log" | while IFS= read -r f; do
  readlink -f "$f"
done | sort -u > "$stage/loaded"
real() { (cd "$1" && pwd -P); }
grep -q "^$(real "$root/usr/lib")/libonnxruntime" "$stage/loaded" || fail "the app didn't load the tarball's ONNX Runtime"
leaked=$(grep -e "^$(real "$ort")/" -e "^$(real "$build")/" -e "^$(real "$BGREMOVE_DEPS")/" \
  -e "^$(real "$BGREMOVE_QT")/" "$stage/loaded" || true)
[ -z "$leaked" ] || { echo "$leaked" >&2; fail "the app loaded libraries from the build environment"; }
own=$(grep -c "^$(real "$root")/" "$stage/loaded" || true)
echo "it loaded $own libraries from the tarball and these from the system:"
grep -v "^$(real "$root")/" "$stage/loaded" | sed 's|.*/||' | tr '\n' ' '
echo

mkdir -p "$out"
tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$out/$name.tar.gz"
cat "$out/$name.tar.gz.sha256"
