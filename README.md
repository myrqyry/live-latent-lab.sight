# lll.sight

Native OBS Studio tools for computer vision, visual effects and signal-driven
interactions.

**Source:** [live-latent-lab.sight](https://github.com/myrqyry/live-latent-lab.sight)

This public source preview is a curated, separately rooted release-candidate
repository, not the historical development repository. There are currently
**no GitHub releases or redistribution-cleared installers**.

**First run, no model downloads:** [Build and verify](#build-and-verify)
locally on Linux with OBS 32. Once the plugin is loaded, add an OBS Image
source with a clear photo of a face. In the source's **Filters**, add
**lll.sight Privacy V2 — Conceal All Faces (Experimental)**. Look for the
mosaic over the face in Preview. The built-in detector needs no model
picker or separate service. Use this as a preview check, not as proof
that a live stream is fully redacted.

For model-backed filters, see [models and downloads](docs/model-downloads.md).
Optional GPU tracking needs the extra LiteRT runtime and compatible models.
[Release readiness](docs/release-readiness.md) records remaining binary, runtime and model redistribution gates; [release status](RELEASE_STATUS.md) records
the specific verification evidence.

## Linux x86_64 candidate

All entries use the `lll.sight` prefix in OBS.

| Filter or source | Function |
| --- | --- |
| Tracking | Face, body, hands and gestures, holistic, objects, and optional GPU WholeBody (RTMW) |
| Portrait Sketch (ControlNet Prep) | Model-based portrait line art |
| Camera Denoise (Ivme) | Local ONNX restoration, with optional tiled and selected-region processing |
| Preprocessors | Native image transforms, depth, edge maps and MediaPipe face-landmark guides |
| Subject Cutout (U2Net, MODNet, Longpipe) | Foreground separation, optional motion-compensated Longpipe stabilization and shared matte |
| Depth Camera (Depth Anything) | Relative inverse depth, fog, depth of field and shared depth map |
| Spatial Motion (DIS) | Optional optical flow and motion signals |
| Text Obfuscation (OCR) | Optional local OCR, named regions, visual editor and confirmed text routing |
| Privacy V2 — Conceal All Faces (Experimental) | Experimental face concealment |
| Tracking Signal Receiver | Shared tracking snapshots without another model |
| Value Router (Signals + Waves) | Drive OBS properties from signals and waves |
| 3D Model (Native) | Native GLB/glTF animation and VRM tracking source with [model playback, camera and rendering controls](docs/native-3d-model.md), indexed geometry reuse and optional Rust deformation |

Choose a mode and model in **lll.sight Tracking**. Each instance runs
one selected model pipeline; add another instance for simultaneous
tracking. Optional noise-tolerant frame suppression reduces inference on
stationary noisy input. Exact comparison remains the default; small or
color-only changes may wait for the 250 ms refresh. The six former
standalone trackers are no longer registered.

Persistent OBS source type IDs use the permanent `lll.sight.` namespace
without legacy aliases. AI False-Color is a distinct standalone experiment,
not part of the main Sight module. See
[source type IDs and source ownership](docs/source-type-ids.md).

### Use with hypershader

Sight provides reusable tracking, matte, depth, motion, optical flow and
OCR-region signals. hypershader consumes them for creative effects.
For hand ripples, place Tracking in Hands & gestures mode upstream of
hypershader on the same source, disable its overlay, enable shared Sight
snapshots in hypershader, select the hand channel and choose
**Sight: Hand Ripples**. The former standalone Touch Field filter is removed.

The Tracking Signal Receiver checks freshness and reuses its existing
overlay for unchanged publication sequences without copying the landmark
payload on every render. See [signal bus verification](tests/README-signals.md).

Enable **Auto-frame instead of overlay** in the receiver to follow face,
body or WholeBody landmarks from an upstream Tracking filter, or foreground
bounds from Subject Cutout in Original source view, on the same camera.
Disable landmark overlays; configure a unique framing channel for Cutout. Presets, subject composition,
motion smoothing, dead zone and loss hold are configurable. Output
aspect can preserve the source or use portrait (9:16), square (1:1) or
landscape (16:9) dimensions without stretching. Unknown or foreign source identities are
rejected. See [autoframing qualification](docs/autoframing.md).



The expanded Linux build includes the effects listed above. Preprocessors, Spatial Motion
and Text Obfuscation require optional system libraries; WholeBody needs
LiteRT GPU support. Native Live2D remains an [optional local development build](docs/live2d-native.md) using a separately acquired official SDK; it is excluded from the default preview binary, not removed from the source. Unvalidated generative effects remain gated.

Portrait Sketch reuses capture, inference and upload workspaces. Its
render-side capture, submission and result exchange use non-waiting
mutex attempts; busy handoffs skip a capture or retain the previous
valid texture. Generation tags reject obsolete results. GPU readback
and texture upload remain synchronous graphics operations. The current CUDA
path also reuses device tensors for cutout mattes, Depth Anything and supported
edge preprocessors (HED, TEED and PiDiNet). A six-source isolated OBS stress
probe ran 900 render cycles over 30 seconds without a missed scheduled render
deadline on the tested GPU. This is backend/model-specific synthetic evidence,
not universal zero-copy inference or a live streaming benchmark.

Depth Camera retains its last successfully uploaded R8 visualization map.
Capture readback is deferred to a later OBS video frame. Ordinary depth
uses one replaceable pending input while inference runs; exact-content
reuse retains serial admission.
Byte-identical inference results reuse it without another GPU transfer;
freshness, generation checks and the shared CPU depth ABI remain unchanged.
See [depth frame exchange](docs/cuda-texture-interop.md#depth-camera-frame-exchange)
for verification and limits. Depth of field uses relative focus depth,
in-focus range and up to 24 pixels of blur with depth-aware edge rejection.
Zero radius restores dry video. See [depth qualification](tests/README-depth.md).

Subject Cutout supports U²-Net/U²-NetP, MODNet and Longpipe, per-instance
Auto/CPU/required CUDA selection, adaptive optional flow, optional U2Net motion-aligned and local matte
stabilization, and bounded shared matte/motion. See [motion-aware matte
stabilization](docs/matte-stabilization.md). See [cutout models](docs/model-downloads.md#subject-cutout-models),
[precision](docs/cutout-precision.md) and [flow](docs/longpipe-flow.md).
Model/runtime preflight, actual backend status and recent inference health are
available in supported filters. Optional [semantic obfuscation and geometry](docs/semantic-obfuscation.md)
use user-supplied ONNX weights; not a guarantee of redaction.

Model-backed effects require compatible user-supplied models. Optional
Linux source-build packages can provision the runtime on the builder side
for [MediaPipe tracking](docs/mediapipe-1.2.3.md),
[native diffusion](docs/native-diffusion.md#installer-owned-native-cuda-runtime-candidate-linux-x86_64)
and [neural rendering](docs/neural-rendering.md#managed-runtime-package-candidate).
The managed paths and legacy external runtime options are documented
separately. No runtime or model binaries are included in this source preview;
these packages are not redistribution-cleared installers. See
[optional CUDA](docs/onnx-cuda.md), [model setup](docs/model-downloads.md)
and [release readiness](docs/release-readiness.md). Privacy V2 is experimental;
it is not a guarantee of anonymity or complete redaction.

## GPU Detail

Add **lll.sight GPU Detail** for lightweight, model-free luminance
sharpening in the OBS graphics pipeline. It exposes detail strength,
noise suppression and a maximum per-pixel correction. It preserves
source dimensions and bypasses unsupported color spaces or missing
shader assets. See [GPU Detail](docs/gpu-detail.md) for limitations and
qualification.

## Jeveration

In Linux builds linked against the CUDA ONNX Runtime SDK, add
**lll.sight Jeveration** to generate or analyze a still within OBS.
The same source supports text-to-image, image conditioning, and
segmentation, depth, or normal maps with the matching local assets.
**lll.sight Scene Analysis Effects** uses the last matching still map
without running a second model. See the [Jeveration setup and capabilities](docs/jeveration-native.md).

## Camera Denoise (Ivme)

On Linux, add **lll.sight Camera Denoise (Ivme)** from Sight itself. It
uses the same filter ID as the previous standalone plugin, so existing
scenes can retain their filter settings. Do not load both versions in one
OBS session; move the old standalone binary out of OBS's plugin search
path while preserving its model and settings. Select a compatible local
[Ivme ONNX export](docs/model-downloads.md#camera-denoise-ivme).
No separate OBS plugin or service is required. Sight does not download the model.
The CPU path works with Sight's baseline ONNX Runtime. The CUDA control
requires a CUDA-capable ONNX Runtime; it does not silently fall back.

Aim at a flat, evenly lit area, or select it with **Restoration region**.
With denoising active, choose **Estimate noise from next frame**, then
**Check estimate**. This measures approximate noise at the current processing
resolution. Only **Use estimate** replaces the manual **Noise level (sigma)**.

## Native Preprocessors

On Linux, with OpenCV available, add **lll.sight Preprocessors**. The
single filter includes native Canny, binary, lineart, PyraCanny, scribble,
luminance, intensity, palette and tile shuffle modes, plus adjustable
[OpenCV enhancement modes](docs/opencv-enhancements.md), [camera geometry](docs/camera-geometry.md) and local Depth
Anything V2, TEED, PiDiNet and HED ONNX inference. [Synapse Relay](docs/synapse-relay.md) provides an optional paired-phone backend for TEED, PiDiNet and Scribble PiDiNet on the existing worker lane. Select matching model files and the private gateway pairing file. The worker verifies task/model identity and reuses a pinned TLS connection when negotiated; mismatched or unavailable peers pass through the source rather than silently substituting local inference. The remote path is for sampled analysis, not qualified full-rate live masks. The [MediaPipe face-landmark guide](docs/native-preprocessor-interface.md#mediapipe-face-landmark-guide) uses a local Face Landmarker task model to render a monochrome conditioning image.
Model-backed modes require compatible local model files; unavailable modes pass through the source instead of fabricating output. No ComfyUI or Python service is required at runtime. The optional
[WholeBody pose guide](docs/native-preprocessor-interface.md#rtmw-wholebody-pose-guide)
uses local RTMW-m and YOLOX-Nano models in GPU-enabled builds. The optional
[MoGe-2 surface normal map](docs/native-preprocessor-interface.md#moge-2-small-surface-normals)
uses a local, pinned FP16 TFLite export and [can be enabled without RTMW](docs/moge-settings.md). Turn on
**Relight original video** to apply an adjustable SDR directional light
using the current normal map. The mode defaults to displaying the map.

The optional dependency-free Rust normalization/postprocessing core is
enabled with `-DSIGHT_ENABLE_RUST_PREPROCESSOR_CORE=ON` and built with
Cargo offline. The default C++ path remains functional. Disable the
filter with `-DSIGHT_ENABLE_PREPROCESSORS=OFF`. See the
[native interface contract](docs/native-preprocessor-interface.md) for
per-instance counters, ABI and deterministic checks. Windows/macOS
native baseline does not yet include this OpenCV-dependent filter.

## Native performance and diagnostics

Tracking reuses four owned CPU pixel-buffer slots rather than allocating
a fresh frame on every capture. When a visible tracking overlay is
available, inference stages or resamples its existing full-resolution
source image instead of independently rendering upstream again.
Invisible producers keep their smaller direct capture path. Resampling
can differ from rendering resolution-dependent upstream shaders at the
inference resolution. GPU readbacks and pixel copies remain.

Depth visualization and tracking receivers reuse unchanged texture and
snapshot data. The native VRM renderer retains indexed geometry,
unchanged world-space positions, reusable deformation workspaces,
pose-local joint palettes and active morph targets. Optional
`-DSIGHT_ENABLE_RUST_VRM_CORE=ON` enables the hybrid Rust/C++ kernel
with C++ fallback; both Rust build flags default OFF. The bounded
two-lane deformation experiment is benchmark-only, not production
threading or GPU skinning. See [VRM contracts and benchmarks](docs/vrm-interoperability.md).

The read-only `sight_tracking_capture_stats_v1` and
`sight_tracking_shared_capture_stats_v1` source procedures expose capture,
buffer-growth and reuse counters for Aftermarket's optional Plugin
diagnostics dashboard. See [native signal verification](tests/README-signals.md).
Local Linux qualification included real face/body/hand/holistic tracking,
mode switching, Rust/C++ parity and native OBS rendering. The full
changed-tree suite, physical GPU performance and other platforms are
not established by those focused tests.

## Optional DA3 Small depth

[DA3 Small](docs/native-da3-depth.md) is an optional CUDA depth worker
that Sight starts automatically. Depth Anything V2 ONNX remains the
default; the selected DA3 path never falls back to V2.

## Native diffusion

The standard Linux build includes **lll.sight Generator** and **lll.sight
Live Diffusion**. Both run locally and need a compatible checkpoint you
select in OBS. They support
recursive feedback, camera/object-motion preview, temporal stabilization,
and an optional Q8_0 weight mode in Live Diffusion. One-shot appearance and recursive motion presets,
and Live Diffusion performance presets, provide editable starting points
without selecting models, starting generation or enabling frame saving. Real CUDA acceptance
passed on Turing (RTX 2070 SUPER); other devices and sustained
high-resolution performance have not been qualified.

See [native diffusion setup](docs/native-diffusion.md) for source builds,
requirements, and verification. An optional
[GGUF still-image worker](docs/native-gguf-image.md) runs SD1 LCM on CUDA
as a child process started by Sight. Neither checkpoints nor proprietary
GPU model assets are included. The optional [neural-rendering integration](docs/neural-rendering.md)
is also available as source; its external graph and compatible checkpoint
remain user-provisioned, not bundled.

[Micro Person Presence](docs/micro-person-presence.md) provides a native CPU
presence signal in a custom Linux build without a separate service.

[MLVC](docs/mlvc.md) provides local neural video encoding and decoding with a
compatible Linux codec worker and model bundle.

[Diffusion latent sources](docs/native-sd-latents.md) expose a local encoder,
processor, denoiser, and decoder in the same Sight module.

[Native PSD2Live](docs/psd2live-native.md) renders compatible portable avatar
rigs with a locally supplied runtime.

[GAN Edge Dream](docs/edge-dream.md) turns live edges into generated images
using a local crash-isolated CUDA worker that Sight starts automatically.

[MI-GAN Object Removal](docs/migan.md) removes a selected object region with
a local Vulkan worker that Sight starts automatically.

## Plugin preferences

With Qt6 Widgets available, open **Settings → Live Latent Lab → lll.sight**
to choose model and runtime browsing folders and access model download,
setup and licensing resources. Sound and Sight share one Live Latent Lab category
when both are installed, but maintain independent preferences. Apply or OK
saves; Cancel discards unapplied edits. Choose one MediaPipe 1.2.3
runtime for all Tracking filters in this tab. The duplicated runtime
pickers and diagnostics are hidden while the shared path is configured;
each filter resolves it when created or next updated. Reset restores
automatic discovery and existing per-source runtime selections. Selected
models, tracker modes, thresholds and signal channels remain independent.
The runtime selection checks the supported host, ELF header and exact
ABI-family size; actual runtime loading still determines compatibility. Build with
`-DSIGHT_SETTINGS_PAGE=OFF` to omit this optional Qt integration.
See [plugin settings](docs/plugin-settings.md) for setup, precedence,
validation and Reset behavior.
The OBS 32.2 dialog integration uses a private widget layout and is not an
official frontend API; other versions are unqualified.

## Build and verify

At checkpoint `599fa12`, seven of eight native SDK/host legs passed in the [shared qualification run](https://github.com/myrqyry/live-latent-lab.sight/actions/runs/49517610349); macOS Apple Silicon OBS 32.2.0 was cancelled. The separate [Linux source qualification](https://github.com/myrqyry/live-latent-lab.sight/actions/runs/49517609547) passed. The public workflow deliberately does not upload binary artifacts; build from source using the matching SDK. See [current qualification](.github/scripts/SHARED-CI.md#december-15-2026-checkpoint) for later local evidence.

Windows x64 and macOS (Apple Silicon/Intel) native baseline builds use shared engine `b3f5169`, its verified runner artifact and the named CTest gate. The five required native tests cover ONNX, MediaPipe host-boundary policy, VRM assets, the installation guard and OCR output. These builds use the same maintained
CPU/ONNX and VRM sources with matching native SDKs, not Linux runtime binaries.
Optional Linux-only backends and private Qt integration are not enabled in
that baseline. See [shared qualification](.github/scripts/SHARED-CI.md).

Requirements: Linux, OBS 32 development headers and libobs, C++20,
CMake, OpenCV core/imgproc/video (`libopencv-dev` on Ubuntu), nlohmann
JSON development headers (`nlohmann-json3-dev` on Ubuntu),
the matching ONNX Runtime 1.17.1, and xvfb-run for graphics tests.
The [pinned ONNX Runtime dependency](docs/onnx-runtime.md) is required for
vision inference. Its headers, shared library and legal notices are retained;
redistribution review remains open. A separately acquired MediaPipe runtime
is not copied into the package merely because it is supplied for testing.
For explicit local staging only, set `SIGHT_STAGE_LOCAL_MEDIAPIPE=ON` with
the ABI-verified `SIGHT_MEDIAPIPE_LIB` path.

```sh
git submodule update --init --recursive
cmake -S . -B build-public -DCMAKE_BUILD_TYPE=Release
cmake --build build-public --parallel 4
ctest --test-dir build-public --output-on-failure
./tools/verify-release-stage.sh build-public
cmake --install build-public --prefix "$PWD/stage"
```

See the [test guide](tests/README.md) for real-inference model, runtime, and
fixture setup. A model-free test matrix does not qualify all tracking modes.
Do not install into an active OBS process. No separately acquired model files are shipped. The vendored BSD
libfacedetection implementation includes its embedded CNN arrays.

## Optional GPU tracking

RTMW whole-body tracking and the YOLOX GPU detector were verified in a
separate Linux build using the existing matched LiteRT 2.3 native runtime
and SDK. Supply those files explicitly; do not redistribute them until
their terms have been reviewed.

```sh
cmake -S . -B build-public \
  -DSIGHT_ENABLE_RTMW=ON \
  -DSIGHT_LITERT_SDK_DIR=/path/to/litert_cc_sdk \
  -DSIGHT_LITERT_RUNTIME_DIR=/path/to/ai_edge_litert \
  -DSIGHT_LITERT_LICENSE=/path/to/LICENSE
cmake --build build-public --parallel 4
```

Select the corresponding compatible model files in OBS. Real GPU acceptance
requires the RTMW and YOLOX model files plus the MediaPipe tracking fixtures.
See [release status](RELEASE_STATUS.md) for qualification evidence and limitations.

## Release gate

The source preview is public; redistribution of complete binary/runtime/model packages is not yet cleared. Sight’s original code is licensed
under [GPL-3.0-only](LICENSE). See [licensing and third-party boundaries](LICENSING.md).
Runtime provenance, model terms, clean-machine acceptance and package
compatibility must still be reviewed before binary distribution. Windows and macOS
are not certified.
