#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
"${CXX:-c++}" -std=c++17 "$root/tests/verify-source-namespace.cpp" $(pkg-config --cflags --libs libobs) -o "$work/probe"
QT_QPA_PLATFORM=offscreen xvfb-run -a "$work/probe" "$1" "$2" "lll.sight" "${3:-1}"
