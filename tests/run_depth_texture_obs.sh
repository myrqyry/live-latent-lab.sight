#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d /tmp/sight-depth-texture-XXXXXX)"
trap 'rm -rf "$work"' EXIT
if [[ $# == 1 ]]; then
 probe="$(realpath "$1")"
else
 probe="$work/probe"
 c++ -std=c++17 -O2 -I"$repo/src" -I"$(pkg-config --variable=includedir libobs)/obs" \
  "$repo/tests/depth_texture_obs.cpp" -o "$probe" $(pkg-config --libs libobs)
fi
(cd "$work" && HOME="$work" XDG_CONFIG_HOME="$work" LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a timeout 25 "$probe") >"$work/log" 2>&1 || { tail -60 "$work/log"; exit 1; }
grep '^SIGHT_DEPTH_TEXTURE' "$work/log"
grep -q 'PASS=1' "$work/log"
