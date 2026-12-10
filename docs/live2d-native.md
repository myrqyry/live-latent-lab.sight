# Optional native Live2D development build

Sight retains its native Live2D adapter in source control. The default
validated build does not compile or register it. The adapter uses Cubism
Core through a separately acquired SDK; the proprietary headers, library
and sample avatars must remain outside the repository and release archives.

## Local development

1. Read the current terms and obtain **Cubism SDK for Native 5 R5** directly
   from [Live2D](https://www.live2d.com/en/sdk/download/native/). The qualified
   adapter checks for Core version 6.0.1. Do not substitute the Web SDK.
2. Extract the SDK to a stable directory outside the Sight checkout.
3. Configure an explicit local build; retain any other local effect flags
   required by your installation:

```sh
cmake -S . -B build-local-live2d -DCMAKE_BUILD_TYPE=Release \
  -DSIGHT_CUBISM_SDK_ROOT=/path/to/CubismSdkForNative-5-r.5
cmake --build build-local-live2d --parallel 2
ctest --test-dir build-local-live2d -R 'sight_.*live2d.*' --output-on-failure
```

The optional adapter compiles against the SDK header and dynamically loads
Core from the SDK path supplied at build time. Keep that directory available;
moving it requires reconfiguring/rebuilding. The SDK is not an installation
payload. The local SDK's Haru sample is used by the optional render regression,
never copied to Sight. See the [native SDK documentation](https://docs.live2d.com/en/cubism-sdk-manual/cubism-sdk-for-native/).

Use only your own or appropriately licensed model packages. In OBS the
optional source is **lll.sight Live2D Avatar (Native)**. Select a local
model3.json and the desired face-tracking channel. Not every rig or advanced
Cubism compositing mode is supported. Missing/incompatible packages are
rejected rather than simulated.

## Face, body and audio mixing

Choose a local face channel and optionally a body-motion channel. The
avatar reads fresh immutable tracking observations; body rotation, lean
and authored arm swing require confident MediaPipe world landmarks.
Face tracking maps named blink, gaze, head and mouth parameters as before,
and additionally maps brows, squint/smile, cheek puff, pucker and funnel
where the rig declares those parameters. Missing observations ease toward
the existing authored/neutral pose.

Lip sync defaults to Face only. Select an explicit OBS audio source and
Audio only (mouth) or Face + audio (maximum opening) to drive authored
lip parameters with bounded audio RMS. Non-mouth face and body tracking
remain active. Optional acoustic articulation estimates A/I/U/E/O
weights for corresponding authored vowel parameters. This is a heuristic,
not speech recognition or phoneme alignment. Audio attachment and
analysis run on the loader worker; the capture callback uses bounded
storage and nonblocking locking. Missing, muted or stale audio produces
zero opening. No audio recording or export is introduced.

The optional SDK-local acceptance suite uses Haru for authored face/body
motion and Mao for audio-driven mouth motion, without copying either model.
VRM and the default SDK-free build are unchanged. The private portable
avatar source is not included in this port.

## Publication boundary

- Sight's own integration source may be retained separately from the SDK,
  subject to the pending source-origin and project-license review.
- Standard preview builds leave SIGHT_CUBISM_SDK_ROOT empty. No official
  SDK file, model or Cubism-enabled binary is approved for public release.
- Live2D's [SDK publication terms](https://www.live2d.com/en/sdk/license/)
  distinguish development from release. Expandable avatar applications
  require separate review and agreement, even when offered free of charge.
  Confirm the applicable requirements with Live2D before distributing an
  enabled build. User-supplied SDKs or open-source integration code do not
  automatically establish an exemption.
- Sight's default non-Cubism release preparation can proceed independently;
  the separate [release checklist](release-readiness.md) still applies.

No automatic SDK acquisition, consent on the user's behalf, or claim of
publication approval is made.
