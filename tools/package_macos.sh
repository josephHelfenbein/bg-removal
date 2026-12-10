#!/bin/sh
# Builds the macOS release tarball: bgremove on the CPU provider, plus the ONNX
# Runtime library and the Homebrew image libraries it needs, installed with
# cmake --install into bgremove-VERSION-macos-ARCH/ and packed with tar. The
# Homebrew libraries are copied into lib/ and relinked to load from there, so
# the tarball doesn't need Homebrew; libcurl, zlib and libc++ are the system's.
#
#   tools/package_macos.sh ONNXRUNTIME_ROOT [OUT_DIR]
#
# OUT_DIR defaults to work/release. The build tree is build-release/. Files are
# signed ad hoc; set CODESIGN_IDENTITY to sign with a Developer ID instead.
set -eu

if [ $# -lt 1 ]; then
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
ort=$1
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${2:-$repo/work/release}
identity=${CODESIGN_IDENTITY:--}

cmake -G Ninja -S "$repo" -B "$repo/build-release" -DCMAKE_BUILD_TYPE=Release -DBGREMOVE_BUILD_TESTS=OFF \
  -DONNXRUNTIME_ROOT="$ort"
ninja -C "$repo/build-release"

version=$("$repo/build-release/bgremove" --version | cut -d' ' -f2)
name=bgremove-$version-macos-$(uname -m)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cmake --install "$repo/build-release" --prefix "$stage/$name"
bin=$stage/$name/bin/bgremove
lib=$stage/$name/lib

# The libraries a Mach-O file loads, without its own install name.
deps() {
  otool -L "$1" | tail -n +2 | sed 's/^[[:space:]]*//; s/ (compatibility version.*//' |
    grep -vxF "$(otool -D "$1" | tail -n +2)" || true
}
rpaths() {
  otool -l "$1" | awk '$2 == "LC_RPATH" {r = 1} r && $1 == "path" {print $2; r = 0}'
}
# Where dependency $1 of a file that was at $2 is.
resolve() {
  case $1 in
    @rpath/*)
      for r in $(rpaths "$2"); do
        p=$(echo "$r" | sed "s|^@loader_path|$(dirname "$2")|; s|^@executable_path|$(dirname "$2")|")/${1#@rpath/}
        if [ -e "$p" ]; then echo "$p"; return; fi
      done ;;
    @loader_path/*) echo "$(dirname "$2")/${1#@loader_path/}" ;;
    *) echo "$1" ;;
  esac
}
# install_name_tool warns on every signed file that its signature is now
# invalid; they're all signed again below, so only show output on failure.
relink() {
  install_name_tool "$@" 2>"$stage/err" || { cat "$stage/err" >&2; exit 1; }
}

# Each line of todo is a file in the bundle and where it came from, which is
# what its @loader_path and @rpath entries are relative to. Every library a
# file loads from outside the system is copied into lib/ and added to the list.
printf '%s %s\n' "$bin" "$bin" > "$stage/todo"
for f in "$lib"/*.dylib; do
  [ -L "$f" ] || printf '%s %s\n' "$f" "$f" >> "$stage/todo"
done
n=1
while line=$(sed -n "${n}p" "$stage/todo") && [ -n "$line" ]; do
  f=${line%% *}
  from=${line#* }
  changes=
  for d in $(deps "$f"); do
    case $d in /usr/lib/* | /System/*) continue ;; esac
    base=$(basename "$d")
    if [ ! -e "$lib/$base" ]; then
      src=$(resolve "$d" "$from")
      if [ ! -f "$src" ]; then
        echo "can't find $d, which $f loads" >&2
        exit 1
      fi
      cp -L "$src" "$lib/$base"
      chmod u+w "$lib/$base"
      relink -id "@rpath/$base" "$lib/$base"
      printf '%s %s\n' "$lib/$base" "$src" >> "$stage/todo"
    fi
    new=@loader_path/$base
    [ "$f" = "$bin" ] && new=@rpath/$base
    [ "$d" = "$new" ] || changes="$changes -change $d $new"
  done
  # The binary keeps its one search path, ../lib; the libraries need none.
  for r in $(rpaths "$f"); do
    [ "$f" = "$bin" ] && [ "$r" = "@loader_path/../lib" ] && continue
    changes="$changes -delete_rpath $r"
  done
  # Paths never have spaces here (Homebrew's, ONNX Runtime's, mktemp's), so
  # $changes can be split on them.
  # shellcheck disable=SC2086
  [ -z "$changes" ] || relink $changes "$f"
  n=$((n + 1))
done

# Everything the bundle loads must now be the system's or in lib/.
files=$(cut -d' ' -f1 "$stage/todo")
for f in $files; do
  for d in $(deps "$f"); do
    case $d in
      /usr/lib/* | /System/*) ;;
      @rpath/* | @loader_path/*) [ -e "$lib/${d#*/}" ] || { echo "$f loads $d, which isn't in lib/" >&2; exit 1; } ;;
      *) echo "$f still loads $d" >&2; exit 1 ;;
    esac
  done
done

if [ "$identity" = - ]; then
  # shellcheck disable=SC2086
  codesign --force --sign - $files
else
  # shellcheck disable=SC2086
  codesign --force --sign "$identity" --options runtime --timestamp $files
fi
"$bin" --version > /dev/null

# The newest minimum macOS version among the files is the tarball's.
minos=$(for f in $files; do otool -l "$f" | awk '$1 == "minos" {print $2}'; done | sort -t. -k1,1n -k2,2n | tail -n 1)

mkdir -p "$out"
COPYFILE_DISABLE=1 tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$out/$name.tar.gz (needs macOS $minos or newer)"
cat "$out/$name.tar.gz.sha256"
