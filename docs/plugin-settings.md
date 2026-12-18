# Sight plugin settings

## Model Health

Model Health summarizes the current collection's Sight sources that report
runtime state. Refresh is read-only. Loaded means a session initialized;
recent output, waiting, failure, disabled, and idle are distinct. The
backend column reports the applied adapter, not the desired setting or a
guarantee that every operator ran on that device. The amount of detail varies
by filter. Model file checks in Properties do not prove that inference works.

Latent and MLVC sources also show a short worker and stream snapshot in
Properties. Use the refresh buttons to update it. Selecting latent channels
by name retains the same saved channel mask; properties that don't apply to
the selected effect are hidden.

Open **OBS Settings → Live Latent Lab → lll.sight** in a Qt6 Widgets
settings-enabled build (`SIGHT_SETTINGS_PAGE=ON`). Sight and Sound
contribute independent tabs to one native category. The integration
depends on the private OBS Settings dialog layout, not a public OBS
frontend extension API. Linux OBS 32.2 is the qualified layout.

## Model and runtime folders

The Model library and Runtime library controls specify starting
directories for file choosers, not automatic model selection. Without
a valid custom directory, Sight creates its own writable `models/`
and `runtimes/` directories as needed under the plugin configuration
directory (normally `~/.config/obs-studio/plugin_config/live-latent-lab-sight/`
on native Linux). Existing model files and source selections stay in place.
Model paths are user-owned. See [model downloads](model-downloads.md)
for compatible formats, provenance and publisher links.

## Tracking controls

In the Tracking filter's **Hands** mode, **Allowed gesture labels** and
**Minimum gesture score** control the name published for each detected
gesture. A suppressed name does not alter the raw score, landmarks, or
pinch value. Blank allows all labels.

In the Tracking filter's **WholeBody** mode, choose highest confidence
(the default), closest to frame center, or **Lock subject until lost**.
A lock starts near the center and follows the detected box. A short
loss publishes no pose; after 750 ms the filter can pick a new subject
near the center. This is geometric matching, not identity recognition.
The separate WholeBody preprocessor continues to select by score.

## Shared Tracking runtime

The **MediaPipe 1.2.3 runtime (all trackers)** field is an optional
installation-wide override for the unified **lll.sight Tracking** filter.
A correctly packaged versioned sibling runtime is discovered automatically;
ordinary users do not need to enter an override for a working installation.

For a manual override, verify the trusted local runtime against the
[MediaPipe package and SHA-256 guide](mediapipe-1.2.3.md), then select its
absolute file path and Apply. Sight checks the host, ELF header and
qualified ABI-family file size before saving. These checks are not a
cryptographic signature check or proof of successful inference.

The shared path takes precedence over each Tracking instance's runtime
selection on its next update or creation. It covers Face, Body, Hands,
Holistic, Objects and any enabled Tracking mode that uses MediaPipe.
Runtime fields and their diagnostics are hidden in Tracking properties
while the override is configured, including after a mode change.
Model selection, tracking mode, thresholds, signal channels, overlays
and detector backend remain per instance. Other effects' unrelated
runtime settings are not replaced by this option.

Apply does not restart active workers or rewrite scene data. Reset
clears the shared override; existing explicit instance selections
remain intact and automatic discovery is recomputed for instances
without an explicit runtime path. Reopen the properties dialog to
see the applicable controls. Apply or OK saves; Cancel discards
unapplied edits. The runtime override is stored as
`RuntimeOverrides/mediapipe` in the plugin's `preferences.ini`.
Without the optional Settings integration, per-instance selection and
automatic discovery remain available.

## Verification boundary

The Settings harness exercises the real plugin module, a native-layout
test dialog, valid/invalid path handling, tracking mode visibility and
Reset. Its ELF-sized fixture tests configuration validation only; it is
not loaded as a real inference library. Real model/runtime compatibility
and render performance require the corresponding inference tests.
See [test instructions](../tests/README.md). This page does not provide
a general model downloader or automatic dependency installer.
