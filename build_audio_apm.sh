#!/usr/bin/env bash
set -euo pipefail
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
prefix="$base/models/audio-dsp"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$prefix"
archive="$tmp/apm.tar.gz"
curl -fsSL https://deb.debian.org/debian/pool/main/w/webrtc-audio-processing/webrtc-audio-processing_1.3.orig.tar.gz -o "$archive"
printf '%s  %s\n' 95552fc17faa0202133707bbb3727e8c2cf64d4266fe31bfdb2298d769c1db75 "$archive" | sha256sum -c -
tar -xf "$archive" -C "$tmp"
meson setup "$tmp/build" "$tmp/webrtc-audio-processing-1.3" --prefix="$prefix" --libdir=lib --buildtype=release
meson compile -C "$tmp/build" -j "${BUILD_JOBS:-6}"
meson install -C "$tmp/build"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
c++ -O3 -std=c++17 -shared -fPIC "$base/audio_apm.cc" -o "$prefix/libvani_apm.so" \
  $(pkg-config --cflags --libs webrtc-audio-processing-1) -Wl,-rpath,'$ORIGIN/lib'

if [[ "${WITH_RNNOISE:-0}" == 1 ]]; then
  archive="$tmp/rnnoise.tar.xz"
  curl -fsSL 'https://deb.debian.org/debian/pool/main/r/rnnoise/rnnoise_0.2+ds.orig.tar.xz' -o "$archive"
  printf '%s  %s\n' db2718ee4a0b294bfbbe198fe94aabfdc8cd0d77cb9cd95d76c7a818ad805f0b "$archive" | sha256sum -c -
  tar -xf "$archive" -C "$tmp"
  (
    cd "$tmp/rnnoise-0.2"
    autoreconf -fi
    ./configure --prefix="$prefix" --disable-static
    make -j "${BUILD_JOBS:-6}"
    make install
  )
fi
