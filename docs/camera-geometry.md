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

Use a **synchronized, rectified** left/right camera pair arranged side by
side in a single OBS source. Each half must have identical dimensions,
with horizontal epipolar alignment and the same rectified focal length
and principal point. This mode does not calibrate, rectify or synchronize
two independent camera inputs automatically.

The output retains the side-by-side canvas: left half is an 8-bit
grayscale depth/disparity visualization in left-camera coordinates;
right half is an opaque binary validity mask in those same coordinates.
White mask pixels indicate accepted matches, black indicates invalid.
This is a preview, not a floating-point metric depth map or a published
Sight depth ABI provider.

StereoSGBM matches both directions at a bounded analysis resolution
(up to 640×480 per eye). Left/right consistency, local texture and
photometric agreement, and opacity gates reject poor correspondences.
Disparity range is in analysis pixels (16–128, multiples of 16);
the analysis width must exceed twice the search range plus eight pixels.
Input is bounded to 1920×1080 per eye. Close objects beyond the range,
textureless regions, disocclusion, and ambiguous matches may be invalid.

Default visualization: disparity divided by search range, nearer brighter.
For metric preview, enter the **rectified** focal length in original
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
stereo rig synchronization/rectification, full-resolution throughput,
cross-platform runtime packaging and public metric-depth publication
remain unqualified or unfinished.

The focused 16-case regression matrix passed 15 cases on its first run;
the existing spatial-motion OBS case failed motion/stabilization assertions
while both new camera cases passed. The spatial-motion case passed on an
immediate isolated rerun. Its intermittent failure has not been root-caused.
