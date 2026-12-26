# Sight native Preprocessors interface

These interfaces are a **native C/C++ ABI** and per-source libobs
procedure contract, not an HTTP API or a ComfyUI integration. The reviewed,
machine-checkable signature inventory is in
[native-preprocessor-abi.json](native-preprocessor-abi.json). Its checker
compares the inventory with the actual Rust exports, C prototypes and
OBS procedure registration/callback outputs.

## MediaPipe face-landmark guide

On Linux with native Preprocessors enabled, select **MediaPipe Face
Landmarks (local model)** and choose a compatible `face_landmarker.task`.
The filter uses the shared MediaPipe override if set, or the discovered
local plugin runtime. When there is no shared override, the filter also
accepts an explicit runtime path. The model and runtime are not part of
the source distribution.

The worker runs local face tracking and renders detected landmarks and
named contours as a monochrome guide, preserving the source alpha. A
successful detection call with no face yields an empty guide. A missing
or unusable model/runtime leaves the source unchanged. This is not a face
identity system, face concealment or pixel-compatible ControlNet Aux
reimplementation. No remote inference or background service is used.

The real OBS probe `sight_preprocessors_face_real_obs` uses locally
provided MediaPipe 1.2.3, Face Landmarker and the usual portrait fixture.
It checks face pixels, a no-face frame, exact passthrough with a missing
model, and recovery after restoring the model. The model-free unit case
also checks the output contract and input rejection.

## RTMW WholeBody pose guide

On Linux builds with RTMW enabled, choose **RTMW WholeBody Pose (GPU)**
under **Pose and Faces**, then select compatible RTMW-m WholeBody
and YOLOX-Nano TFLite models. Sight uses its existing LiteRT GPU
backend and shared GPU initialization guard. The worker follows the
highest-scoring person and uses the 133-point COCO WholeBody topology
to render a monochrome guide while preserving source alpha. It is not a
multiperson tracker, an OpenPose-format export, or pixel-compatible
with other conditioning preprocessors.

A successful frame with no person returns an empty guide. A missing
model, unavailable GPU runtime, or inference failure passes through
the input. Switching modes releases the RTMW instance on its worker
thread. This option does not download or bundle weights, start a
service, or silently fall back to CPU inference.

The optional `sight_preprocessors_rtmw_real_obs` regression uses
locally provisioned GPU models to check guide pixels, person loss,
missing-model passthrough, recovery, and Off/back switching. The
model-free preprocessor test exercises the renderer's input checks
and confidence gating independently of the runtime.

## MoGe-2 Small Surface Normals

In a [Linux LiteRT GPU build with MoGe enabled](moge-settings.md), choose **MoGe-2
Small Surface Normals (GPU)** under **Depth and Normals**. Select
`moge_fp16.tflite` from the [MoGe-2 LiteRT model publisher](https://huggingface.co/litert-community/MoGe-2-LiteRT)
at revision `6af93bb77c766c9c63aa364e51506a98cc35ccba`. The accepted file
is 70,700,032 bytes with SHA-256
`5fad202c564646d43ee9b5c448e84c42a14dd909b46b78c6ae6f0f1b8534d6b4`.
The optional GPU build uses OpenSSL Crypto to verify that exact model.
Other exports are not interchangeable: the normals and point tensors
have the same dimensions but different meanings.

This mode outputs camera-space normals as RGB `(x, y, -z)`; surfaces
facing the camera appear blue, invalid pixels are black, and source
alpha is preserved. It resizes the input to the model's square frame
and maps the result back to the source. That can affect geometric
accuracy for non-square sources. This is not a tangent-space map,
camera calibration, or metric geometry. Missing or rejected models pass through the source. The
model is never bundled or downloaded, and there is no CPU fallback
or background service to start.

Regression coverage includes the model-free map contract and
`sight_preprocessors_moge_real_obs`, which uses the pinned local model
and checks rendered normals, a changed input, missing-model
passthrough, restoration, and Off/back switching.

### Optional directional relighting

In MoGe-2 mode, enable **Relight original video** instead of displaying
the normal map. Adjust strength, azimuth, elevation, ambient fill, and
directional intensity. Light edits reuse the existing normal texture;
they do not reload the model. The shader changes the gain of the
original premultiplied SDR colors and preserves alpha. It does not
estimate original lighting, recover albedo, cast shadows, or relight HDR.

Zero strength, invalid normals, and unavailable models preserve the
original picture. For revision-certified input, the map must match
the current source binding and revision. For other live inputs, a map
older than 250 ms from capture is not applied. This limits where the
effect can be used on slower hardware; it does not eliminate all lag.

The native relighting regression checks opposite light directions using
the same uploaded map, zero strength, translucent alpha, stale-map
passthrough, and return to the normal map.

## OBS source-specific procedures

All seven procedures live on each individual Sight Preprocessors filter
instance. Call through that instance's obs_source_get_proc_handler(), not
the global OBS procedure handler. They are read-only diagnostics; all except the temporal and camera gauges are cumulative counters.

| Procedure | Output fields (all out int) | Meaning |
| --- | --- | --- |
| sight_preprocessor_stats_v1 | captures, completed, skipped, failed, depth_completed, exact_reuses | Captured/processed/skipped/failed frames, successful Depth Anything V2 processing, certified unchanged-output reuses |
| sight_preprocessor_buffer_stats_v1 | growths, uploads | Cumulative capacity growth of instrumented capture/output pixel vectors and completed texture uploads; not a global allocation counter |
| sight_preprocessor_teed_stats_v1 | teed_completed | Successful TEED processing, local or selected phone backend |
| sight_preprocessor_relay_stats_v1 | relay_completed, status | Successful remote TEED/PiDiNet frames; 0 unchecked, 1 configured, 2 invalid pairing/model, 3 succeeded, 4 unavailable |
| sight_preprocessor_pidinet_stats_v1 | pidinet_completed | Successful local PiDiNet processing (including Scribble) |
| sight_preprocessor_hed_stats_v1 | hed_completed | Successful local five-scale HED model processing (including Scribble HED) |
| sight_preprocessor_temporal_stats_v1 | reused_pixels | Pixel count accepted for history blending in the latest completed temporal result; retained for identical captures, reset on settings change; not a cumulative counter |
| sight_preprocessor_camera_stats_v1 | stereo_valid_pixels, accepted | Latest accepted camera-mode result and number of valid stereo analysis pixels; zero on rejection or non-camera mode |

Consumers must check proc_handler_call() for success and read each
output through calldata_int(). Counters do not guarantee particular
pixels are currently visible, model availability, real-time FPS or latency.
Preserve the versioned source-side procedure names; introduce a new
version when an incompatible parameter or behavior change is necessary.

## Rust/C FFI symbols

The dependency-free Rust static library is linked into the native
Sight module only when SIGHT_ENABLE_RUST_PREPROCESSOR_CORE=ON. With
this option OFF, Sight's C++ implementations are retained.

| Function | Native model preparation or output processing |
| --- | --- |
| sight_normalize_rgb_to_chw_f32_v1 | RGB8 packed to planar CHW float32, with per-channel mean/std normalization |
| sight_rgb8_to_chw_f32_v2 | RGB8 or BGR8 packed to planar CHW float32, with caller-selected input scaling and channel mean/std |
| sight_teed_edges_to_gray_v1 | Four TEED float32 logit maps through mean, sigmoid and Safe Steps into grayscale |
| sight_pidinet_probs_to_gray_v1 | PiDiNet float32 sigmoid-probability map into grayscale, optionally applying Safe Edges |

The C header is src/core/rust_frame_core.h and the implementation is
rust/sight-frame-core/src/lib.rs. The JSON contract stores **ordered
parameter types and names**. Types map between C and Rust (e.g., size_t
to usize, const float* to *const f32). Rust local argument aliases can
differ from public C parameter names; those aliases are explicitly
reviewed in the contract.

The caller owns every passed buffer. Input/output allocations must
remain accessible, non-overlapping and correctly aligned for the
declared element counts. The functions retain no pointers, and return
int32_t 1 on success or 0 on rejected input. They do not load a model,
return an owned buffer, or call OBS/ComfyUI.

## Deterministic verification

For a direct check, run:

    python3 tools/check_native_interface_contract.py

For mutation/regression tests, run:

    python3 -m unittest discover -s tests -p test_native_interface_contract.py

CTest also runs these when a Python 3 interpreter is available. The
checker fails for missing/unreviewed Rust exports, C declarations,
type/order/name drift, missing or altered OBS procedures, mismatched
callback output names, and undocumented public symbols.

**Limit:** A static declaration checker is not a compiler, symbol
inspection, lifetime/aliasing verifier, real-model parity test,
interactive OBS UI test or binary compatibility tool. Continue running
native Rust/C++ builds and real libobs rendering tests when changing
behavior. The original ControlNet Aux preprocessor family remains open.

## Certified unchanged-input reuse

Native Preprocessors optionally consumes the Renderloom source revision
contract (src/common/interop/renderloom_revision_v1.h). Direct opaque SDR
sources and immediately upstream cooperating settled filters can certify
unchanged content. Discovery retains weak source identity; callbacks are
called with graphics ownership and a live source reference. No link-time
dependency or requirement to install Renderloom.

The capture binds a nonzero generation/revision pair to its input and
revalidates it after rendering. The worker, completed output and uploaded
texture preserve the same tag. Settings generation, geometry, binding and
certificate availability must match before reuse. A changed or missing
certificate cannot extend the ordinary output freshness limit. Unknown
inputs retain normal live processing. Motion-compensated Denoise is stateful: it does not use the stateless certified-output shortcut and keeps a 250 ms capture-age limit. Identical captures retain the last temporal result without counting the same noise sample twice. Expired pending results cannot
suppress new captures. The exact_reuses counter counts render decisions,
not inference jobs saved or a measured frame-rate improvement.

Linux tests: sight_preprocessors_exact_obs uses a cooperating asymmetric
pattern with real tick-latched changes; sight_preprocessors_hed_exact_obs
also requires the optional SIGHT_HED_MODEL. Set
SIGHT_RENDERLOOM_REVISION_MODULE to the path of a compatible locally built
Renderloom module to enable sight_preprocessors_renderloom_exact_obs and,
when HED is configured, sight_preprocessors_hed_renderloom_exact_obs.
These tests load actual OBS modules, compare output pixels, and verify
stable counts beyond the ordinary 2.5-second output freshness window.
They also test changed content, unavailable certificates and recovery.

This port qualifies Preprocessors as a consumer, not Sketch as a settled
producer, shared map content-revision propagation, arbitrary filter
chains, HDR, or CUDA-specific capture paths.

### Optional same-context GPU frame handoff

The native-size Preprocessors capture can borrow a cooperating source's
raw opaque SDR RGBA texture through `synapse_gpu_frame_provider_v1`.
The source must be the immediate input and parent of the filter, in the
same OBS graphics context, without an active caller effect. An actual
texture-format and dimension check, source-lifetime pin and publication
record validation precede staging. Only the local stage is mapped after
the callback returns; no borrowed texture pointer is retained.

Certified Renderloom revisions take precedence. A GPU publication sequence
does not establish an exact content revision. Unavailable, malformed,
non-adjacent or unsupported providers use the ordinary capture path.
The existing bounded worker, staging readback, output expiry and
CPU/model processing remain unchanged. This avoids an extra source
render on cooperating direct input; it is not zero-copy inference,
cross-context transport or a measured throughput improvement.

The contract header matches the original project-owned Renderloom
`include/synapse/gpu_frame_v1.h` byte-for-byte (SHA-256
`3c4ab4b4aba6b5641276e3e57a10a8f323478dff796e2c3516870f2e845239b6`).
The Sight port uses the project's own original interface and adapter
source; no Renderloom implementation, external SDK, model or binary
is imported. The canonical interface's semantics and wire layout are
unchanged.

The real libobs luminance test initially recorded zero accepted visits.
After the port, both Mesa llvmpipe and physical NVIDIA RTX 2070 SUPER
OpenGL runs passed with ten accepted visits; ordinary capture output
matched byte-for-byte, with unavailable/malformed fallback, recovery,
intermediate-filter protection, direct-input restoration, exact-revision
precedence and decertification recovery. Actual provider application
interoperability and performance remain unqualified.

    ctest --test-dir build-public -R '^sight_preprocessors_gpu_frame_obs$' --output-on-failure

Portrait Sketch offers an opt-in "Reuse certified unchanged input"
setting for directly attached cooperating SDR sources on the staged
path. A settled output can itself provide the filter revision
contract to HED or Renderloom. Native CUDA texture mode continues
ordinary live processing. The optional sight_sketch_exact_obs,
sight_sketch_hed_exact_obs and sight_sketch_renderloom_hed_exact_obs
cases require local Sketch, HED and Renderloom inputs as applicable.

## Separate stereo metric snapshot

The optional calib3d worker publishes `sight_stereo_metric_read_v1` using
[the caller-owned metric header](../src/core/sight_stereo_metric_v1.h).
This is a distinct data ABI, not a cumulative statistics procedure or
the existing relative-depth contract. See [Camera Geometry](camera-geometry.md#metric-depth-consumer-interface)
for coordinates, validity and freshness requirements. Native OBS camera
qualification exercises the procedure and revocation.
