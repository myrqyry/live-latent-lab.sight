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

The shared DenseMotion estimator now compares the full grayscale pixel
content before running DIS. Identical images take the exact zero-motion
path, including noncontiguous row layouts. The existing cell bounds,
texture threshold and minimum coverage still apply; flat input does
not become a valid motion estimate. Different images continue through
bidirectional optical flow and residual rejection unchanged.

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
Camera calibration, stereo depth, motion-compensated color denoising
and further inference scheduling changes are separate future work.
