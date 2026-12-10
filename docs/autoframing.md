# Landmark-based camera autoframing

Add **lll.sight Tracking** to an SDR camera, select Face, Body or
WholeBody, and disable its overlay. Add **lll.sight Tracking Signal
Receiver** downstream on that same source. Select the producer's
channel and enable **Auto-frame instead of overlay**. No extra model
runs. Existing overlay behavior is the default.

The receiver preserves native source dimensions and uses relative
margin, zoom limit, pan and zoom smoothing, subject placement, dead
zone, an allowed crop area, and a subject-loss hold. Presets adjust
motion and framing without changing the selected area or subject
position. Refresh camera status to diagnose missing, expired,
foreign-source or dimension-mismatched observations. HDR and unknown
source identities bypass framing. Frame source identity travels with
captured pixels; equal camera sizes or channel names are not proof of
identity. This does not establish calibration after unrelated
geometry-changing upstream filters.

This slice implements landmark framing; object/matte inputs, multi-subject
selection, native portrait/square output and interactive subject preview
remain outside the port.

## Qualification

    cmake --build build-public -j2
    ctest --test-dir build-public -R 'sight_auto_frame_unit|sight_autoframe_real_obs|sight_tracking_signal_bus_unit|sight_signals_obs_face_receiver|sight_tasks_123_obs_static_face|sight_tasks_123_obs_perceptual_face|sight_release_safety' --output-on-failure

Seven configured tests passed on Linux. Real MediaPipe face inference
published 478 landmarks; the actual OBS crop matched a separate CPU
bilinear oracle (mean absolute RGB error 0.287053 versus 55.6097 for
dry comparison). A foreign camera with the same file and dimensions
was rejected and remained byte-exact dry. Subject loss restored the
dry image exactly. Restricted area error was 0.302323. Preset and
advanced-control behavior passed. This is isolated model-backed OBS
rendering, not live webcam or cross-platform performance qualification.

## Provenance

The original Sight camera implementation was inspired by the MIT
[obs-face-autoframe](https://github.com/leporel/obs-face-autoframe)
framing/motion separation; no code or NVIDIA SDK was copied from it.
The port uses Sight's own normalized rectangle and exact critically
damped motion implementation under the repository's GPL-3.0-only
license. No new external model, runtime, SDK or fixture is included.
