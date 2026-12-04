#!/usr/bin/env bash
# Compare the actual opt-in Rust dispatch with the current C++ workspace.
set -euo pipefail
if [[ $# == 0 ]]; then echo "Usage: $0 model.vrm [model.vrm ...]" >&2; exit 2; fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d /tmp/sight-vrm-rust-XXXXXX)"
trap 'rm -rf -- "$work"' EXIT
CARGO_TARGET_DIR="$work/cargo" cargo build --offline --release --manifest-path "$repo/rust/sight-frame-core/Cargo.toml"
"${CXX:-c++}" -std=gnu++20 -O3 -DNDEBUG -DSIGHT_HAVE_RUST_VRM_CORE=1 -DSIGHT_VRM_COMPARE_RUST=1 \
 -I"$repo/src" "$repo/src/vrm/vrm_asset.cpp" "$repo/tests/benchmark_vrm_deform.cpp" \
 "$work/cargo/release/libsight_frame_core.a" -ldl -lpthread -lm -o "$work/probe"
for model in "$@"; do
    printf 'Model: %s\n' "$(basename "$model")"
    "$work/probe" "$model"
done
