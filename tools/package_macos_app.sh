#!/bin/sh
# Builds BG Remove, the desktop app, as a disk image: BG Remove.app with Qt,
# ONNX Runtime, the image libraries and the model inside, so it runs on a Mac
# without Homebrew. macdeployqt bundles the libraries; this script then drops
# what the app doesn't use, adds the model and the license files, checks that
# nothing loads from outside the app or the system, signs it, runs it once on
# a test image, and packs it with an Applications link.
#
#   tools/package_macos_app.sh ONNXRUNTIME_ROOT [OUT_DIR]
#
# OUT_DIR defaults to work/release; the build tree is build-app/. The model is
# the one download-model caches, or BGREMOVE_MODEL; its SHA-256 has to match
# tools/MODEL.lock. BGREMOVE_CHECK_IMAGE picks the test image (default: a
# desktop picture). Signed ad hoc; set CODESIGN_IDENTITY to sign with a
# Developer ID instead. Needs Homebrew's qtbase.
set -eu
# shellcheck source=tools/macos_lib.sh
. "$(dirname "$0")/macos_lib.sh"

if [ $# -lt 1 ]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
ort=$1
check_ort_root "$ort" package_macos_app.sh
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${2:-$repo/work/release}
identity=${CODESIGN_IDENTITY:--}
fail() {
  echo "package_macos_app.sh: $*" >&2
  exit 1
}
command -v brew > /dev/null || fail "needs Homebrew"
homebrew=$(brew --prefix)
macdeployqt=$homebrew/opt/qtbase/bin/macdeployqt

# The model, checked before anything is built.
lock_value() { sed -n "s/^$1 *= *//p" "$repo/tools/MODEL.lock"; }
model_file=$(lock_value onnx_file)
model=${BGREMOVE_MODEL:-$HOME/Library/Caches/bgremove/models/$model_file}
[ -f "$model" ] || fail "no model at $model; run bgremove download-model or set BGREMOVE_MODEL"
echo "checking $model"
[ "$(shasum -a 256 "$model" | cut -d' ' -f1)" = "$(lock_value onnx_sha256)" ] ||
  fail "$model doesn't match the SHA-256 in tools/MODEL.lock"
[ -x "$macdeployqt" ] || fail "no macdeployqt; brew install qtbase"

cmake -G Ninja -S "$repo" -B "$repo/build-app" -DCMAKE_BUILD_TYPE=Release -DBGREMOVE_BUILD_TESTS=OFF \
  -DBGREMOVE_GUI=ON -DONNXRUNTIME_ROOT="$ort"
ninja -C "$repo/build-app" bgremove_app
version=$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$repo/build-app/CMakeCache.txt")
name=BG-Remove-$version-macos-$(uname -m)

# The real path: /var is a link to /private/var, and dyld reports real paths.
stage=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$stage"' EXIT
app="$stage/dmg/BG Remove.app"
mkdir -p "$stage/dmg"
ditto "$repo/build-app/BG Remove.app" "$app"
exe="$app/Contents/MacOS/BG Remove"

# Qt and every library from outside the system go into Contents/Frameworks.
"$macdeployqt" "$app" > "$stage/macdeployqt.log" 2>&1 || { cat "$stage/macdeployqt.log" >&2; exit 1; }
if grep -q '^ERROR' "$stage/macdeployqt.log"; then
  grep '^ERROR' "$stage/macdeployqt.log" >&2
  fail "macdeployqt couldn't deploy everything"
fi
# Qt's image readers: the app decodes with bgremove's own decoder.
rm -rf "$app/Contents/PlugIns/imageformats"

# Search paths that point outside the app (the build's ONNX Runtime folder,
# Homebrew's lib) go; only @executable_path and @loader_path ones stay.
macho_files "$app" > "$stage/machos"
while IFS= read -r f; do
  for r in $(macho_rpaths "$f"); do
    case $r in @*) ;; *) relink -delete_rpath "$r" "$f" ;; esac
  done
done < "$stage/machos"

# Every library each file loads must be the system's or in the app.
resolves() {  # resolves DEPENDENCY FILE: is it in the app?
  case $1 in
    /usr/lib/* | /System/*) return 0 ;;
    @executable_path/*) [ -e "$app/Contents/MacOS/${1#@executable_path/}" ] ;;
    @loader_path/*) [ -e "$(dirname "$2")/${1#@loader_path/}" ] ;;
    @rpath/*)
      # @rpath searches the loading file's paths and the executable's.
      for r in $(macho_rpaths "$2") $(macho_rpaths "$exe"); do
        dir=$(echo "$r" | sed "s|^@executable_path|$app/Contents/MacOS|; s|^@loader_path|$(dirname "$2")|")
        if [ -e "$dir/${1#@rpath/}" ]; then return 0; fi
      done
      return 1 ;;
    *) return 1 ;;
  esac
}
while IFS= read -r f; do
  macho_deps "$f" > "$stage/deps"
  while IFS= read -r d; do
    resolves "$d" "$f" || fail "${f#"$app"/} loads $d, which isn't in the app"
  done < "$stage/deps"
done < "$stage/machos"

# The model, and the licenses of everything in the app.
mkdir -p "$app/Contents/Resources/models" "$app/Contents/Resources/licenses/onnxruntime"
cp "$model" "$app/Contents/Resources/models/$model_file"
cp "$repo/THIRD_PARTY_NOTICES.md" "$app/Contents/Resources/"
cp "$ort/LICENSE" "$ort/ThirdPartyNotices.txt" "$app/Contents/Resources/licenses/onnxruntime/"
mkdir -p "$app/Contents/Resources/licenses/qtbase"
cp "$repo/tools/licenses/LGPL-3.0.txt" "$repo/tools/licenses/GPL-3.0.txt" "$app/Contents/Resources/licenses/qtbase/"
# Each Homebrew library's license files, from the formula that has a library
# by that name. Homebrew's opt folder also has aliases (freetype2 for freetype,
# openssl for openssl@4), so each is resolved to its formula's real name.
for lib in "$app/Contents/Frameworks"/*.dylib; do
  base=$(basename "$lib")
  case $base in libonnxruntime*) continue ;; esac
  found=
  for formula_lib in "$homebrew"/opt/*/lib/"$base"; do
    [ -e "$formula_lib" ] || continue
    keg=$(cd "$(dirname "$formula_lib")/.." && pwd -P)  # .../Cellar/FORMULA/VERSION
    dest="$app/Contents/Resources/licenses/$(basename "$(dirname "$keg")")"
    mkdir -p "$dest"
    find "$keg/" -maxdepth 1 -type f \( -iname 'licen[cs]e*' -o -iname 'copying*' -o -iname 'notice*' \
      -o -iname '*gpl*.txt' \) -exec cp {} "$dest/" \;
    if [ -n "$(ls "$dest")" ]; then found=1; fi
  done
  [ -n "$found" ] || fail "no license file for $base"
done

# The oldest macOS every file in the app runs on, which macOS should check
# before launching it (the template's minimum is only a floor).
minos=$(while IFS= read -r f; do macho_minos "$f"; done < "$stage/machos" | sort -t. -k1,1n -k2,2n | tail -n 1)
plutil -replace LSMinimumSystemVersion -string "$minos" "$app/Contents/Info.plist"

# Sign from the inside out: libraries and plugins, frameworks, then the app.
find "$app/Contents/Frameworks" "$app/Contents/PlugIns" -name '*.dylib' -type f > "$stage/dylibs"
while IFS= read -r f; do sign "$identity" "$f"; done < "$stage/dylibs"
for framework in "$app/Contents/Frameworks"/*.framework; do sign "$identity" "$framework"; done
sign "$identity" "$app"
codesign --verify --deep --strict "$app"

# Run it once, as a user without Homebrew or a model cache would: --check
# opens the image, runs the bundled model and saves the cutout.
check_image=${BGREMOVE_CHECK_IMAGE:-}
if [ -z "$check_image" ]; then
  picture=$(find "/System/Library/Desktop Pictures" -maxdepth 1 \( -name '*.heic' -o -name '*.jpg' \) | head -n 1)
  [ -n "$picture" ] || fail "no desktop picture to test with; set BGREMOVE_CHECK_IMAGE"
  check_image="$stage/check.png"
  sips -s format png -Z 1200 "$picture" --out "$check_image" > /dev/null
fi
mkdir "$stage/home"
echo "running the app on $check_image"
if ! env -i HOME="$stage/home" PATH=/usr/bin:/bin DYLD_PRINT_LIBRARIES=1 \
  "$exe" --check "$check_image" "$stage/check_out.png" 2> "$stage/check.log"; then
  grep -v '^dyld' "$stage/check.log" >&2
  fail "the app's --check run failed"
fi
# Each library dyld loaded is a line "dyld[PID]: <UUID> PATH".
sed -n 's/^dyld\[[0-9]*\]: <[^>]*> //p' "$stage/check.log" > "$stage/loaded"
grep -q "^$app/Contents/Frameworks/libonnxruntime" "$stage/loaded" || fail "no record of the app's libraries loading"
loaded_outside=$(grep -v -e "^$app/" -e '^/usr/lib/' -e '^/System/' "$stage/loaded" || true)
[ -z "$loaded_outside" ] || { echo "$loaded_outside" >&2; fail "the app loaded libraries from outside itself"; }
echo "it loaded $(wc -l < "$stage/loaded" | tr -d ' ') libraries, all its own or the system's"

ln -s /Applications "$stage/dmg/Applications"
mkdir -p "$out"
dmg="$out/$name.dmg"
hdiutil create -volname "BG Remove" -srcfolder "$stage/dmg" -fs HFS+ -format ULFO -ov "$dmg" > /dev/null
(cd "$out" && shasum -a 256 "$name.dmg" > "$name.dmg.sha256")
echo "$dmg (needs macOS $minos or newer)"
cat "$dmg.sha256"
