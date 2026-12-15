# Native OpenCV enhancement and static motion

In **lll.sight Preprocessors**, the Enhancement category offers five
additional model-free modes. These use the existing worker-side OpenCV
processing path and require no model assets or new runtime dependency.

| Mode | Algorithm | Controls |
| --- | --- | --- |
| Local Contrast | CLAHE on Lab luminance, 8×8 tile grid | contrast limit, strength |
| Edge-preserving Denoise | Bilateral color filtering | radius, color tolerance, strength |
| Detail Sharpen | Gaussian unsharp mask | radius, strength |
| Adaptive Threshold | Local Gaussian threshold | radius, threshold offset, invert, strength |
| Gradient Detail Map | Smoothed Sobel gradient magnitude | radius, invert, strength |

All modes retain source dimensions and original alpha. Strength zero
returns the input exactly, including padded input rows. Strength mixes
the transform with the original RGB pixels. These are full-frame
classical operations, not subject-only beauty effects or substitutes for
neural segmentation, denoising, or depth inference. The existing
Preprocessors worker handles capture, processing and stale-output
rejection. No GPU implementation is claimed for these CPU algorithms.

The shared DenseMotion estimator compares the full grayscale pixel
content before running DIS. Identical images take the exact zero-motion
path, including noncontiguous row layouts. The existing cell bounds,
texture threshold and minimum coverage still apply; flat input does
not become a valid motion estimate. Different images continue through
bidirectional optical flow and residual rejection unchanged.

## Separate block-matching flow primitive

The legacy OpticalFlow class uses SAD block matching. Its optional
subpixel configuration (off by default) refines each axis by a
three-sample parabolic fit, bounded to half a pixel. Exact matches,
ambiguous minima, flat costs and invalid neighboring blocks retain
the integer result. KeyframeManager can trigger a keyframe when finite
motion exceeds a positive configured threshold, in addition to scene
change and frame cadence. These helpers are distinct from the public
Spatial Motion DIS estimator and the ONNX Longpipe graph; this does
not add a user-facing DIS subpixel control or change Longpipe weights.
The sight_legacy_optical_flow_unit regression covers the primitive.

## Qualification

Linux OBS 32, OpenCV 4.6.0, existing expanded build. The five modes
passed independent pixel tests for alpha, exact dry bypass, padded
rows, nonfinite settings, all exposed parameter changes, and synthetic
denoising error reduction. Real libobs rendering confirmed each mode
changes pixels, exposes the strength control, and restores baseline
pixels at zero strength. Dense motion passed exact static, translated,
local-motion, flat, invalid and scene-cut cases.

In one local 319×179 analysis benchmark, moving-frame bidirectional
flow averaged 7.67 ms, while the exact-static path averaged 0.063 ms.
This compares the two paths, not a before/after speedup on arbitrary
video. Camera footage and model workload performance are not established
by this benchmark.

The focused 12-case CTest matrix passed: dense motion, camera
stabilizer, real OBS spatial motion, native preprocessors, enhancement
OBS, real OBS buffer reuse, GPU-frame handoff, exact revision reuse,
native interface contract, native SD preview flow and temporal policy,
and neural render motion.

OpenCV 5.x has not been qualified; this change retains 4.x compatibility.
See [Camera Geometry](camera-geometry.md) for lens calibration and rectified stereo previews. Further inference scheduling remains separate future work.


## Motion-compensated Denoise

A sixth Enhancement mode is available when the existing dense-flow backend
is built. Select **Motion-compensated Denoise** in Preprocessors.

- History strength (0–0.95, default 0.75): maximum prior-frame contribution.
- History color tolerance (6–64, default 24): RGB residual rejection limit.
- History variance sigma (0–3, default 0): optional YCoCg variance clipping.
  Zero retains the original algorithm; 1.5 is a starting point for
  rejecting color ghosts. Nonzero values below .5 use .5.
- Current source geometry and alpha remain unchanged. Only prior frames
  are sampled along backward flow; low-confidence, transparent, occluded
  or inconsistent pixels retain the current image. Both the previous raw
  frame and accumulated history are checked against current RGB.
- The worker owns history. Settings, source identity, certificate-generation
  changes, geometry changes and capture gaps over 250 ms reset history.
  Scene cuts and failed flow pass the new frame through. Duplicate inputs
  reuse the existing temporal result instead of accumulating the same noise.
- Captures older than 250 ms are not displayed by this mode. Analysis
  is bounded to a 320-pixel long edge and full-image history to 3840×2160
  pixels; unsupported geometry or zero strength returns exact dry pixels.
- Requires OpenCV core/imgproc/video and the existing DIS flow implementation.
  This is a CPU worker algorithm, not neural or GPU denoising; no new models.

On a deterministic 320×192 translated textured scene with independent
added noise, the accumulated squared error ratio was 0.378 relative to the
noisy input (approximately 62% lower error). This is a synthetic result,
not a camera quality or frame-rate guarantee. Unit tests cover motion,
cuts, settings/source changes, gaps, alpha, duplicate captures and bypass.
The isolated OBS test confirms actual moving-frame history blending,
visible controls and byte-exact dry output. High-resolution throughput,
real camera quality and cross-platform packaging remain unqualified.


### Optional variance clipping

Inspired by the variance-clipping temporal AA example in
[VulkanCppExamples](https://github.com/myemural/VulkanCppExamples/tree/master/Examples/PostProcessingEffects/AntiAliasingTechniques/TemporalAntiAliasingVariance),
implemented independently in the existing CPU worker. After the normal
motion and RGB residual gates, compute the current opaque 3x3 neighborhood
mean and variance in reversible YCoCg coordinates. Clip the warped
history along its ray from the mean into a sigma-scaled variance box
(with a two-channel-unit minimum extent). Nonopaque neighbors substitute
the center. The clipped RGB still obeys the original tolerance and blend
weight. This does not add jitter, temporal supersampling or a Vulkan
runtime. It addresses history color outliers, not all types of ghosting.

The deterministic 320x192 tinted-to-neutral fixture reduced summed
absolute red/blue difference from 737280 to 122880 (83.3% reduction).
The isolated moving OBS fixture reduced summed chroma error from 218040
to 52128 (76.1% reduction), and verified settings reset, actual blending,
visible controls and exact dry bypass. These are synthetic test results,
not a general quality guarantee. The optional clipping adds local CPU
work for accepted history samples; full-resolution throughput remains
unmeasured. Existing presets default to clipping disabled.
