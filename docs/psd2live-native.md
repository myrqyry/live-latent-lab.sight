# Native PSD2Live avatar

Add **lll.sight PSD2Live Avatar (Native)** in OBS Sources with a Linux
Sight build that includes the portable runtime integration. Select a
trusted local `.p2lrt` rig. Face and body channels reuse tracking already
running in Sight. An OBS audio source can drive lip opening and, when
enabled, estimated vowel shapes on rigs that author A/I/U/E/O
parameters. This estimates vowel weights from local audio; it is not
speech recognition.

The source uses a worker for rig loading and evaluation. It draws
transparent output with software rasterization by default. For supported
rigs, **Experimental direct GPU mesh rendering** uses native OBS graphics
and falls back to software for unsupported blend or geometry features.
Authored clips and expressions come from the loaded rig. No other
application or service has to be running.

Select the rig and face tracking channel, look at the camera in your
resting position, then choose **Capture resting head pose**. The source
keeps the offset for that rig and channel. A changed rig file does not
inherit that calibration. **Reset resting head pose** clears the current
offset. A fresh face result is required. Calibration adjusts head angles,
not facial expressions, audio articulation, or authored rig ranges.

## Local build

Build the independent native runtime from
[PSD2Live](https://github.com/tsunehimatoi/psd2live)
at revision `f4aa42b50410b4cbfdc87729c111cf15c03b5a82`, runtime ABI 1.4.
The upstream runtime directory has its own MIT license. Use an absolute
library path that will remain accessible on this machine. The local runtime
is opened dynamically and checked for a compatible ABI and required
symbols. Sight does not install the runtime or redistribute rig assets.

```sh
cargo build --release --manifest-path "$PSD2LIVE/runtime/Cargo.toml"
cmake -S . -B build-p2l \
  -DSIGHT_P2L_INCLUDE="$PSD2LIVE/runtime/include" \
  -DSIGHT_P2L_LIBRARY="$PSD2LIVE/runtime/target/release/libp2l_runtime.so" \
  -DCMAKE_INSTALL_PREFIX="$LOCAL_STAGE"
cmake --build build-p2l --target sight_obs_native_p2lrt_smoke -j3
ctest --test-dir build-p2l -R '^sight_native_p2lrt_blend_obs$' --output-on-failure
```

The blend check requires Xvfb and Python and generates its own local
fixtures. Pass a trusted local `.p2lrt` via `SIGHT_P2L_TEST_MODEL` for the
longer real-rig test (`sight_native_p2lrt_obs_render`). Neither test
modifies the normal OBS installation. Official Cubism is independent
of the portable runtime and is not required for this source.
