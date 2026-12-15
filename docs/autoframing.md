# Landmark and matte camera autoframing

Add **lll.sight Tracking** to an SDR camera, select Face, Body or
WholeBody, and disable its overlay. Add **lll.sight Tracking Signal
Receiver** downstream on that same source. Select the producer's
channel and enable **Auto-frame instead of overlay**. No extra model
runs. Existing overlay behavior is the default.

By default, the receiver preserves native source dimensions. It uses relative
margin, zoom limit, pan and zoom smoothing, subject placement, dead
zone, an allowed crop area, and a subject-loss hold. Presets adjust
motion and framing without changing the selected area or subject
position. Refresh camera status to diagnose missing, expired,
foreign-source or dimension-mismatched observations. HDR and unknown
source identities bypass framing. Frame source identity travels with
captured pixels; equal camera sizes or channel names are not proof of
identity. This does not establish calibration after unrelated
geometry-changing upstream filters.

Choose **Output aspect** in the Auto-frame group: Source (unchanged),
Portrait (9:16), Square (1:1) or Landscape (16:9). Non-native modes
produce the largest integer rectangle of that ratio that fits the source.
The virtual camera maintains that pixel aspect while following the
subject and returns to the selected aspect within its allowed area
on subject loss. Foreign-source, unsupported and render-failure
bypasses fit the source without stretching; disabling Auto-frame
restores the original dimensions. This changes the filter output
dimensions, not the OBS canvas or recording resolution.

## Foreground matte framing

Alternatively add **lll.sight Subject Cutout (U2Net)** to the camera and
select its model. Set Diagnostic view to **Original source**, enter a
unique **Framing channel (Original source view)** and choose a
**Framing foreground threshold** (1–255, default 128). An empty channel
disables publication. Add the receiver downstream, select the Matte
channel and enable Auto-frame. This reuses the existing completed matte;
no additional inference model or captured image is needed. The envelope
ignores sparse masks and trims at most one percent of foreground mass
from each edge. It covers the combined foreground rather than tracking
individual people.

The observation carries capture time, source identity and native
dimensions. Changing the configured channel, threshold, view, model or
geometry invalidates the previous publication. Disabling or destroying
the producer withdraws it. Existing expiry and loss-hold controls govern
fallback. Matte observations are not landmark data and are excluded
from landmark-only consumers. Object-identity selection, multi-subject
locking and interactive subject preview remain outside the public
implementation.

## Qualification

    cmake --build build-public -j2
    ctest --test-dir build-public -R 'sight_auto_frame_unit|sight_autoframe_output_aspects_obs|sight_autoframe_matte_obs|sight_autoframe_real_obs|sight_tracking_signal_bus_unit|sight_signals_obs_face_receiver|sight_tasks_123_obs_static_face|sight_tasks_123_obs_perceptual_face|sight_release_safety' --output-on-failure

The earlier seven-case qualification passed on Linux. Real MediaPipe face inference
published 478 landmarks; the actual OBS crop matched a separate CPU
bilinear oracle (mean absolute RGB error 0.287053 versus 55.6097 for
dry comparison). A foreign camera with the same file and dimensions
was rejected and remained byte-exact dry. Subject loss restored the
dry image exactly. Restricted area error was 0.302323. Preset and
advanced-control behavior passed. This is isolated model-backed OBS
rendering, not live webcam or cross-platform performance qualification.

The output-aspect regression exercises a generated 640×360 image in
libobs, compares all four output modes against a separate pixel oracle
and checks dimension restoration. The real face-tracking test also
checks portrait crop pixels and wrong-camera aspect fitting. These
tests require the configured OBS image-source module; the aspect-only
case needs no model weights.

At source checkpoint c4643e7 (December 15, 2026), the geometry unit,
model-free output-aspect render and real landmark-driven OBS framing
regressions passed in the expanded local configuration. See the
[shared qualification record](../.github/scripts/SHARED-CI.md#december-15-2026-checkpoint).

The matte-driven native regression uses a configured U2Net model and
image-source fixture. It verifies dry analysis, channel discovery,
crop pixels against an independently sorted foreground-envelope oracle,
and dry recovery after disabling the producer. The signal-bus unit
covers matte bounds, ownership, capture-time expiry, foreign-source
rejection and exclusion from landmark readers.

## Provenance

The original Sight camera implementation was inspired by the MIT
[obs-face-autoframe](https://github.com/leporel/obs-face-autoframe)
framing/motion separation; no code or NVIDIA SDK was copied from it.
The port uses Sight's own normalized rectangle and exact critically
damped motion implementation under the repository's GPL-3.0-only
license. No new external model, runtime, SDK or fixture is included.
