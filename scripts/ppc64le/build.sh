#!/bin/bash
# Build NInfer for Tesla V100 (sm_70) on AlmaLinux 8 ppc64le with CUDA 12.4 (the last ppc64le toolkit),
# from this branch (the CUDA 12.4 compatibility changes are committed here, nothing to patch).
#
# Run as root inside the checkout:  scripts/ppc64le/build.sh
#   SKIP_DEPS=1   system packages, libcurl and FFmpeg already built
#   BUILD_DIR     build tree (default: build-v100/ inside the checkout)
# Output: $BUILD_DIR/apps/ninfer-serve and ninfer. Runtime needs LD_LIBRARY_PATH=$DEPS/lib.
set -euo pipefail

SRC=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
BUILD=${BUILD_DIR:-$SRC/build-v100}
DEPS=${DEPS:-/opt/ninfer-deps}             # locally built libcurl and FFmpeg
CURL_VER=${CURL_VER:-8.11.1}               # needs libcurl >= 7.85 (EL8 ships 7.61)
FFMPEG_VER=${FFMPEG_VER:-6.1.2}            # needs FFmpeg >= 6 (libavformat >= 60)
JOBS=${JOBS:-$(nproc)}
mkdir -p "$DEPS/src"

# shellcheck disable=SC1091
source /opt/rh/gcc-toolset-12/enable       # GCC 12 (C++20), also the nvcc host compiler
export PATH=/usr/local/cuda-12.4/bin:$HOME/.local/bin:/usr/local/bin:$PATH
nvcc --version | tail -2

if [[ "${SKIP_DEPS:-0}" != 1 ]]; then
  echo "=== system packages, CMake >= 3.28, Ninja"
  dnf install -y git gcc-toolset-12 libzstd-devel openssl-devel zlib-devel pkgconf-pkg-config \
    make tar xz bzip2 python3.11 python3.11-pip ccache 2>&1 | tail -2 || true
  python3.11 -m pip install -q --upgrade cmake ninja

  echo "=== libcurl $CURL_VER -> $DEPS"
  cd "$DEPS/src"
  [[ -d curl-$CURL_VER ]] || curl -sSL "https://curl.se/download/curl-$CURL_VER.tar.xz" | tar xJ
  cd curl-$CURL_VER
  ./configure --prefix="$DEPS" --with-openssl --without-libpsl --disable-static --disable-manual -q
  make -j"$JOBS" -s && make install -s

  echo "=== FFmpeg $FFMPEG_VER -> $DEPS (libraries only)"
  cd "$DEPS/src"
  [[ -d ffmpeg-$FFMPEG_VER ]] || curl -sSL "https://ffmpeg.org/releases/ffmpeg-$FFMPEG_VER.tar.xz" | tar xJ
  cd ffmpeg-$FFMPEG_VER
  ./configure --prefix="$DEPS" --enable-shared --disable-static --disable-programs --disable-doc \
    --enable-zlib --disable-x86asm
  make -j"$JOBS" && make install
fi

export PKG_CONFIG_PATH="$DEPS/lib/pkgconfig:$DEPS/lib64/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="$DEPS/lib:$DEPS/lib64:${LD_LIBRARY_PATH:-}"
cmake --version | head -1
pkg-config --modversion libcurl libavformat libzstd

echo "=== configure $BUILD ($(git -C "$SRC" rev-parse --short HEAD) $(git -C "$SRC" branch --show-current))"
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)" \
  -DNINFER_ALLOW_CUDA_12_4=ON \
  -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF | tail -5

echo "=== build (log: $BUILD/build.log)"
set +e
ninja -C "$BUILD" -k 0 -j "$JOBS" ninfer ninfer-serve > "$BUILD/build.log" 2>&1
rc=$?
set -e
if (( rc == 0 )); then
  ls -l "$BUILD/apps/ninfer-serve" "$BUILD/apps/ninfer"
  echo "BUILD OK"
else
  echo "ninja exit $rc, failed targets:"
  grep '^FAILED:' "$BUILD/build.log" | cut -c1-160 | head -40
  grep -E 'error( |:)' "$BUILD/build.log" | sort | uniq -c | sort -rn | head -30
  exit "$rc"
fi
