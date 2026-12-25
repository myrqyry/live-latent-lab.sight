#!/usr/bin/env bash
set -euo pipefail
test_bin="$1";module="$2";fixture_bin="$3";xvfb="$4";data="$5"
work="$(mktemp -d /tmp/sight-native-model-XXXXXX)"
trap 'rm -rf -- "$work"' EXIT
"$fixture_bin" --make-animated-fixture "$work/test.glb"
"$xvfb" -a -s '-screen 0 1280x1024x24' "$test_bin" "$module" "$work/test.glb" "$data" --model > "$work/obs.log" 2>&1 || { tail -100 "$work/obs.log";exit 1; }
grep -F 'NATIVE_GLTF_SOURCE_READY' "$work/obs.log";grep -F 'NATIVE_GLTF_MOTION_PASS=1' "$work/obs.log"
