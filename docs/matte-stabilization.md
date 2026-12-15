# Motion-aware matte stabilization

Subject Cutout's Matte stabilization control blends recent matte history.
The default zero retention disables history. Ordinary nonzero stabilization
keeps the existing stationary color/alpha agreement gates.

For U2Net or U2NetP, enable **Motion-aligned stabilization (U2Net)** with
nonzero Matte stabilization to align small image translations. In builds
with OpenCV DIS support, **Local motion refinement (U2Net)** additionally
uses confidence-qualified backward motion for independently moving regions.
Local refinement requires motion-aligned stabilization. It uses the same
captured RGB pixels and does not run another segmentation model.

The motion-aware path retains only the preceding raw matte and RGB image.
It rejects history across geometry changes, non-increasing timestamps or
capture gaps over 500 ms. Alpha disagreement and RGB checks constrain
corrections to at most six alpha levels per pixel. Invalid local cells use
fresh alpha; if dense estimation is unavailable, the bounded translation
estimator may qualify a global alignment. Identical input skips dense
motion estimation. These controls add worker-side CPU work, not another
graphics capture. The existing Longpipe flow path takes precedence when
its flow model is ready. MODNet retains ordinary stabilization.

## Qualification

- `sight_dense_motion_unit`: exercises independently moving regions,
  confidence-qualified sampling, correction bounds and nonrecursive history.
- `sight_u2net_local_motion_obs`: real U2Net inference and native OBS
  image-source rendering, with moving input and live enable/disable/restore
  checks through the actual worker counters. Requires configured U2Net and
  face-image fixtures, the image-source module, OpenCV and Xvfb.
- Existing matte controls, exact-content reuse and shared GPU-map tests
  verify that the ordinary paths remain functional.

These tests establish functional behavior on the configured Linux build.
They do not establish segmentation accuracy, live-camera quality, end-to-end
speedup or cross-platform binary qualification. No additional model or
runtime is distributed by this change.
