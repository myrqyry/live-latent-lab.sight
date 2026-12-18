#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo "Usage: $0 TFLM_ROOT PIC_ARCHIVE WORK_DIR" >&2; exit 2; }
tflm="$(realpath "$1")"; archive="$(realpath "$2")"; work="$(realpath -m "$3")"
cd "$(dirname "$0")/.."
mkdir -p "$work"
cmake -S . -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSIGHT_ENABLE_MICRO_PRESENCE=ON -DSIGHT_TFLM_ROOT="$tflm" \
    -DSIGHT_TFLM_PIC_ARCHIVE="$archive" -DSIGHT_SETTINGS_PAGE=OFF \
    -DSIGHT_ENABLE_OCR=OFF -DSIGHT_ENABLE_DENSE_FLOW=OFF \
    -DSIGHT_ENABLE_NATIVE_SD_GENERATOR=OFF -DCMAKE_INSTALL_PREFIX="$work/stage"
cmake --build "$work/build" --target live-latent-lab-sight -j3
rel=gen/linux_x86_64_default_gcc
gen="$tflm/$rel"
inc="$(sed -n 's/^SIGHT_OBS_INCLUDE:PATH=//p' "$work/build/CMakeCache.txt")"
lib="$(sed -n 's/^SIGHT_OBS_LIBRARY:FILEPATH=//p' "$work/build/CMakeCache.txt")"
[[ -f "$inc/obs.h" && -f "$lib" ]]
"${CXX:-c++}" -std=c++20 -O2 -I"$inc" -I"$gen/genfiles" \
    tests/micro_presence_obs_test.cpp \
    "$gen/obj/core/$rel/genfiles/tensorflow/lite/micro/examples/person_detection/testdata/"{person,no_person}_image_data.o \
    "$lib" -pthread -o "$work/check"
mkdir -p "$work/config"
XDG_CONFIG_HOME="$work/config" xvfb-run -a timeout 25 "$work/check" "$work/build/live-latent-lab-sight.so" "$PWD/data" > "$work/verification.log" 2>&1 || { cat "$work/verification.log"; exit 1; }
grep -F SIGHT_MICRO_PRESENCE_20261206 "$work/verification.log"
grep -F MICRO_PRESENCE_OBS "$work/verification.log" | grep -F 'pass=1'
