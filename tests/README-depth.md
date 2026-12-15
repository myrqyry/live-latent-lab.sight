# Depth Camera validation and provenance

- Model: [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small)
- License (model card): Apache-2.0
- Revision: `4472b7362082ad9968fee890ca0f1e5aca36b93d`
- Tested artifact: `onnx/model.onnx` (float32, 99,060,839 bytes)
- SHA256: `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`
- Preprocessing: RGB / 255; ImageNet mean/std; NCHW float32; both dimensions multiples of 14.
- Output: `predicted_depth` float32 [1,H,W], normalized by frame to relative [0,255], nearer values generally brighter.
- Original model qualification: CPU ONNX Runtime 1.17.1. Optional CUDA session and device-I/O paths have separate qualification; see [CUDA runtime](../docs/onnx-cuda.md) and [texture/tensor interop](../docs/cuda-texture-interop.md).

A model with the same shape is *not* automatically compatible. The source's
input/output names are checked; it does not enable every depth model variant.
The backend is intentionally independent of LiteRT and diffusion.

A successful model test verifies nonconstant output and shape, not accuracy.
OBS render smoke separately verifies real shader output under software OpenGL.
Neither test demonstrates stable FPS or true 3-D camera geometry on a live feed.

## Cadence and temporal smoothing

Capture at most once every 1, 2, 4, or 8 **OBS render frames**. The
graphics thread stages the capture and maps it only on a later OBS video
frame. Ordinary depth allows one in-flight inference plus a single
replaceable pending frame; completing inference never overwrites the
newer pending pixels. Exact-content reuse retains serial admission.
The queue stays bounded when inference takes longer than the capture
cadence. Graphics-driver mapping can still block; this is not zero-copy
capture or a render-deadline guarantee.

Temporal smoothing blends the last completed depth image into each **new**
inference result. Intermediate OBS frames reuse the most recent texture.
Smoothing reduces short-term flicker but may cause ghosting on fast motion.

An experimental **Reject stale depth at changed pixels** checkbox (off by
default) compares RGB from two successful inference inputs, and attenuates
the prior depth contribution where appearance changed (12–48 mean
8-bit-channel-difference transition). The worker owns this work, not the OBS
graphics callback; history is reset when the model/input generation changes.
The focused C++ test verifies unchanged, changed, partially changed, disabled,
and mismatched-input cases. This is appearance-based history validation,
**not** optical flow or motion compensation. It neither corrects the latency
between model updates nor establishes improved visual quality on live footage.
Because per-frame depth is min/max normalized, temporal smoothing can soften
but cannot eliminate all scale drift.

The filter has bounded result freshness. The **Discard depth if no
fresh result for** control defaults to 5 seconds (2/5/10/20 seconds, or
Never). A real successful inference updates the monotonic completion time;
while the worker is stalled, the last result is shown only until it expires,
then the original OBS source is passed through. This guard is not based on
capture timestamps, so it does not eliminate the lag of a long-running
inference. The output-age unit test covers exact boundary, absence of a
successful result, indefinite retention and invalid/reversed clock values.

Changing the target OBS source dimensions invalidates the existing
inferred depth texture, queued frame and stale in-flight generation, and
immediately passes through the resized source. It does **not** reload an
already initialized model or reset unrelated controls. The geometry policy
unit test covers initial/unchanged/unknown/resized dimensions, and the
isolated native OBS test verifies a real resize without old-mask pixels.

The temporal policy unit test verifies exact blending, cadence, queue
admission, and safe recycling of occupied/unoccupied input buffers.
The real-model test `sight_depth_deferred_stage_obs` checks the
`sight_depth_stage_stats_v1` procedure, successful submissions, no
same-video-frame maps, and a bounded stage ticket. The buffer-reuse,
resize, exact-content reuse and shared GPU-map tests exercise the same
production module.
The OBS shader tests verify depth-map and fog modes with real ONNX inference.
Two additional real ONNX + OBS/Xvfb regressions exercise failure cases:

- `sight_depth_obs_expired_passthrough`: a real depth map is first rendered;
  OBS rendering then pauses for 2.9 s with a 2 s freshness setting. The
  first subsequent native render has **zero pixel differences** from the
  original source and logs the expiry decision. The test then resumes OBS
  rendering and confirms real depth output reappears after new inference.
- `sight_depth_obs_resize_passthrough`: after real inference, the OBS source
  changes from 128×128 to 176×156. The immediate filtered render is identical
  to an unfiltered resize reference (**zero pixel differences**) and logs
  geometry invalidation. It also confirms depth rendering returns after
  inference at the new source geometry, rather than staying in passthrough.
  The live video never goes black or retains the old depth shape.

Verification against the clean Loam checkout: **26/26 CTest passed** with
pinned Depth Anything V2 ONNX and other existing models; baseline before
changes was 24/24. The installed OBS plugin was **not** replaced because it
was a different-sized build from the verified checkout, so its feature
provenance needs reconciliation before deployment. The isolated test proves
the built `.so` renders correctly, not that the installed binary changed.
The image-source test also exercises a real Image input and 336-pixel detail.

Depth publishes bounded CPU snapshots and optional borrowed GPU maps for compatible consumers. See [shared GPU map v2](../docs/shared-gpu-map-v2.md) for demand, lifetime and identity checks. This is not an arbitrary shared inference graph or a guarantee that all consumers reuse one model.

A separate Depth Anything 3 / C++-ggml feasibility comparison was
performed without changing this working filter. Its research note was
not included in this curated release repository; the tests documented
above concern the shipped Depth Anything V2 path only.

## Depth of field

Mode 3 adds a bounded eight-neighbor depth-aware RGB blur; focus controls
are relative depth, not physical lens distance. Existing mode IDs 0–2
and shared depth behavior are unchanged. Inspired by the single-pass
bokeh approach in [bgfx example 45](https://github.com/bkaradzic/bgfx/tree/master/examples/45-bokeh),
implemented directly in the OBS effect without importing bgfx.

Run the real shader and model-backed tests:
```sh
ctest --test-dir build-public -R 'sight_depth_focus_shader|sight_depth_obs_focus' --output-on-failure
```

The shader test failed before the port, then passed: focused pixel error
0, out-of-focus contrast 42120 to 9804, cross-plane bleed 0, alpha error 0.
Real Depth Anything V2 ONNX CPU inference passed visible blur, zero-radius
byte-exact passthrough and restoration. Xvfb/Mesa graphics; CUDA, live
camera quality and hardware render latency not qualified by this run.
