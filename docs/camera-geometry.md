# Camera Geometry

The existing Preprocessors worker exposes two native modes when the
OpenCV package supplies calib3d. Neither uses a model, cloud service,
or Python process inside OBS. The local build uses OpenCV 4.6.0.

## Calibrated Lens Correction

Create a calibration file offline with Python, NumPy and OpenCV:

```sh
python3 tools/calibrate-camera.py ./calibration-photos/*.png \
  --columns 9 --rows 6 --square-m .025 --output camera.sightcam
```

Columns and rows count **inner corners**, not checkerboard squares.
Use at least eight distinct complete board views (prefer 15–25)
with varied positions, tilt and distance. Use the camera's intended
resolution, focus and zoom; do not mix crops or aspect ratios. The
square side is measured in meters. The tool rejects duplicate observations,
mixed resolutions, excessive reprojection error and unsupported intrinsics,
and never overwrites an existing profile. It uses conventional pinhole
Brown–Conrady calibration, not a fisheye-specific model. A small
reprojection error alone is not proof of camera accuracy: inspect
independent images and retake inadequate calibration views.

In OBS add **lll.sight Preprocessors**, choose **Calibrated Lens Correction**,
and select the absolute local .sightcam file. The text profile is bounded
to 4 KiB, with exact format:

    SIGHT_CAMERA_V1 width height fx fy cx cy k1 k2 p1 p2 k3

Focal lengths and principal point are in pixels at the calibration
resolution. Same-aspect-ratio rescaling adjusts the intrinsics; mismatched
aspect ratios are rejected. This does not identify different crops at
the same aspect ratio. Use a new calibration when camera geometry changes.
Correction strength scales the distortion coefficients; zero returns
exact input. Crop zoom (1–2) scales the output focal length. RGB and alpha
are spatially remapped together; uncovered pixels have transparent borders.
This mode deliberately changes pixel geometry and is not a beauty filter.
Maps are cached on the worker. Invalid or missing profiles and unsupported
geometry return current input rather than stale corrected pixels.
Full-resolution processing is bounded to 8,294,400 pixels.

## Rectified Stereo Depth / Validity

Use a **synchronized** left/right camera pair arranged side by side in a
single OBS source. Each half must have identical dimensions. Supply
already rectified images (horizontal epipolar alignment and common
rectified focal length/principal point), or select a stereo calibration
profile to rectify both cameras on the worker.

Create a stereo profile offline from corresponding checkerboard photos:

    python3 tools/calibrate-camera.py left/*.png --right right/*.png --columns 9 --rows 6 --square-m .025 --output rig.sightstereo

Left and right photos must be listed in the exact same pair order and
captured with the board in the same physical pose for each pair. Use
consistent board orientation and at least eight distinct complete paired
views. The tool solves each camera's intrinsics, then fits their relative
rotation and translation using fixed intrinsics. The bounded data-only
profile stores both camera matrices/distortion coefficients and the
right-from-left rotation and translation in meters:

    SIGHT_STEREO_V1 width height [left fx fy cx cy k1 k2 p1 p2 k3] [right ...] [R row-major 9 values] [T 3 values]

Brackets above are descriptive, not literal file syntax. The worker
validates finite intrinsics, proper rotation, horizontal left-to-right
baseline and matching aspect ratio. It caches OpenCV stereo rectification
maps, with zero disparity principal-point alignment and crop-to-valid
view. In metric mode, the profile supplies the actual rectified focal
length and baseline, overriding manual values. Clear the profile path
only when using an already rectified pair. Invalid selected profiles
return dry input and revoke metric publication; no silent manual fallback.

The filter still does **not synchronize two independent cameras**. It
assumes the incoming side-by-side pair was synchronized upstream;
calibration cannot repair unsynchronized capture.

The output retains the side-by-side canvas: left half is an 8-bit
grayscale depth/disparity visualization in left-camera coordinates;
right half is an opaque binary validity mask in those same coordinates.
White mask pixels indicate accepted matches, black indicates invalid.
The optional **Show rectified color pair** control displays the aligned
left/right color images instead, while still calculating depth and
publishing the metric snapshot when enabled. Neither display is a
floating-point texture or a provider of the existing relative-depth ABI.

StereoSGBM matches both directions at a bounded analysis resolution
(up to 640×480 per eye). Left/right consistency, local texture and
photometric agreement, and opacity gates reject poor correspondences.
Disparity range is in analysis pixels (16–128, multiples of 16);
the analysis width must exceed twice the search range plus eight pixels.
Input is bounded to 1920×1080 per eye. Close objects beyond the range,
textureless regions, disocclusion, and ambiguous matches may be invalid.

Default visualization: disparity divided by search range, nearer brighter.
For metric preview without a stereo profile, enter the **rectified** focal length in original
per-eye pixels, physical camera baseline in meters, and near/far
display distances. The worker scales focal length to analysis pixels
and computes distance = focal length × baseline / disparity. Nearer
than the near distance clips to white, farther than the far distance
clips to black. Invalid samples are black and mask-invalid. Invalid
settings return the current input, not fabricated depth.

The versioned sight_preprocessor_camera_stats_v1 procedure exposes
accepted and stereo_valid_pixels for the latest completed result, not a
promise that those pixels are currently displayed. The count is in
analysis pixels. See the native interface contract.

## Metric depth consumer interface

The new caller-owned `src/core/sight_stereo_metric_v1.h` contract declares
`sight_stereo_metric_read_v1` on the Preprocessors filter. Allocate the
snapshot outside the render loop and set its exact ABI version and struct
size. Pass its pointer and max_age_ms (1–250) to the procedure. Consume
the array only when available is true. The snapshot contains row-major
float32 Z in meters, **zero for invalid** pixels, a nonzero sequence,
analysis width/height, and full side-by-side input width/height. Values
are not clipped to the near/far preview sliders. An available snapshot
can still contain zero valid matches.

The nonblocking read checks filter enablement, capture age, settings
generation, capture binding, source identities and dimensions. Stereo
captures remain live even for certified identical images to maintain
the bounded age contract. This publishes the latest completed capture,
not a guarantee of exact synchronization with the displayed RGB frame.
Coordinates are rectified left-camera coordinates; consumers must map
to the left half of the rectified color pair, not the entire source or
the original unrectified image. Do not pass these metric values to
`sight_depth_v1` consumers as normalized relative depth. HyperShader
does not yet consume this new procedure.

## Qualification

C++ OpenCV 4.6 and real isolated Linux libobs tests cover profile parsing,
reference undistortion, exact zero-strength output, invalid calibration
fallback, disparity matching, metric preview, textureless rejection,
controls and invalid metric settings. The synthetic stereo pair with
known 12-pixel disparity, 240-pixel focal length and 0.1 m baseline
represents 2 m; the mean preview was 128.01/255 at a 1–3 m display range.
The OBS fixture independently uses 8-pixel disparity, 160-pixel focal
length and the same 0.1 m baseline. The optional Python tests cover known
projected points, checkerboard detection and the real CLI from generated
checkerboard photos; run with:

    PYTHONDONTWRITEBYTECODE=1 python3 tests/test-camera-calibration.py

The offline tool was tested with Python OpenCV 5.0.0, not a migration
of the OBS native module to OpenCV 5.x. Real camera calibration,
stereo hardware synchronization, full-resolution throughput,
cross-platform runtime packaging and downstream metric-depth consumption
remain unqualified or unfinished.

Stereo qualification extends the synthetic fixture with a four-pixel
right-camera vertical principal-point offset. Rectification and matching
recover a mean 2.02329 m for the 2 m fixture. The real OBS test checks
manual and profile-driven metric snapshots, invalid-pixel zeros,
rectified color display with continued metric publication, ABI and age
bounds, disabled filter, and invalid-profile revocation. The four Python
tests also cover stereo extrinsics recovery and the real paired-photo
calibration CLI on generated checkerboards. No physical rig accuracy
claim is made.

The focused 16-case regression matrix passed 15 cases on its first run;
the existing spatial-motion OBS case failed motion/stabilization assertions
while both new camera cases passed. The spatial-motion case passed on an
immediate isolated rerun. Its intermittent failure has not been root-caused.
