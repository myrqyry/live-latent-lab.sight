# Optional neural rendering (experimental, Linux/CUDA)

The **lll.sight Neural Rendering (Experimental)** filter is an opt-in
integration with a trusted local CUDA worker. It is not NVIDIA's official
NGX/DLSS runtime. Sight's source includes the worker and bridge, not the
external graph or learned parameters. It does not obtain or extract any
proprietary weights. Use only a compatible checkpoint that you have the
right to use. Model rights, extraction rights and binary redistribution are
not established by the upstream MIT source notices.

## Build and local setup

Configure the validated build with `-DSIGHT_ENABLE_NEURAL_RENDERING=ON`.
This does not require enabling native diffusion or the old all-effects
build. OpenCV enables motion compensation; the worker runs inference off
the OBS render thread. The default build leaves this filter disabled.

### Managed runtime package candidate

The optional Linux x86_64 runtime pack supplies the private CPython
3.12.13 interpreter, hash-locked Torch 2.14.0+cu130 and its CUDA 13
userspace dependencies, NumPy 2.5.2, pinned graph Python source, and a
fresh fused CUDA kernel build for SM75 (Turing). Its approximate size
is 5.4 GiB. This is a separate opt-in runtime candidate, not a core
plugin requirement or a cleared public artifact. The host supplies
the compatible NVIDIA driver, not a CUDA toolkit or Python venv.

Builder provisioning (not end-user setup):

    bash tools/build-neural-runtime.sh /builder/pinned-graph-source /builder/cuda-12.9 /builder/new-nr-runtime

The builder installs Torch from the official cu130 wheel index and
the remaining locked wheels from PyPI; both require hashes. It exports
only the graph Python package at revision
`09befd1ef418c8d23be8db8d33cb8fa1c2b009db` from
[DLSS5-Pytorch](https://github.com/DylanWaken/DLSS5-Pytorch) and its
OpenDLSS-NR MIT license and notice,
compiles the project-owned fused kernels, and preserves interpreter
and wheel license files. Configure the existing enabled neural build
with `SIGHT_NR_RUNTIME_DIR=/builder/new-nr-runtime`. No checkpoint,
original proprietary runtime, extraction artifacts or driver are
included. The private interpreter uses isolated imports and clears
developer Python and library search paths at launch. The SM75
qualification does not cover other GPU architectures.

With the pack installed, the trusted local `neural-rendering.json`
requires only a compatible local checkpoint, for example:

```json
{
  "checkpoint": "/absolute/path/to/compatible-small31.pt",
  "cuda_graph": true
}
```

No runtime paths are required. OBS starts and owns the worker as before.
If the package or checkpoint is missing, or the configuration contains
an incomplete legacy override, the filter passes through. There is no
cloud or CPU fallback. The user is responsible for rights to the
checkpoint. Retain the legacy route below for explicit development
configurations; no existing configuration is rewritten.

Reproduce isolated staged acceptance with:

    bash tests/verify-staged-neural-runtime.sh build-public build-public/sight_neural_rendering_obs_test /models/small31.pt /large/scratch

Local staged qualification on RTX 2070 SUPER passed real 320x180
proxy and 640x360 native W8A8 CUDA inference, full detail preservation
(96,000/96,000 tested pairs), grading controls, input conditioning,
frame-locked synchronization, motion and cut gating, zero-strength
and missing-backend passthrough. The grading dock also passed
refresh, hidden/paused inactivity, resume and unchanged settings/output.
The legacy external configuration regression passed. All 53 configured
unit/contract tests passed; the entire 191-test suite was not rerun.
The first cold-start fixture needed the production-aligned 35-second
test polling window; production deadlines were unchanged. A short
77-frame worker-only sample reported 25.9 ms median and 28.1 ms p95,
not end-to-end OBS latency or broad real-time qualification.

The graph code's license does not establish rights to the checkpoint
or any original NVIDIA runtime. CUDA wheel redistribution, full license
compatibility, interpreter publisher artifact verification, independent
host acceptance, and hosted CI remain separate gates.

### Legacy development configuration

Provide a trusted local Python/CUDA/PyTorch environment, graph checkout and
compatible Small31 checkpoint. The local JSON configuration is
`neural-rendering.json` in Sight's OBS module configuration directory.
The trusted environment variable `SIGHT_NR_CONFIG` can point to an absolute
configuration path for isolated tests. Do not load configuration, Python
code, or checkpoints from untrusted sources.

Example configuration (replace placeholders with your existing local paths):

```json
{
  "python": "/absolute/path/to/venv/bin/python",
  "graph_repo": "/absolute/path/to/graph-source",
  "checkpoint": "/absolute/path/to/compatible-small31.pt",
  "cuda_graph": false
}
```

The graph Python package `dlssnr` must match
[DylanWaken/DLSS5-Pytorch](https://github.com/DylanWaken/DLSS5-Pytorch/tree/09befd1ef418c8d23be8db8d33cb8fa1c2b009db)
revision `09befd1ef418c8d23be8db8d33cb8fa1c2b009db`. The frontend semantics
reference [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR/tree/9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1)
revision `9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1`. Both pins and matching MIT
notices were checked on 2026-11-26. See the bundled upstream notice in
`data/neural-rendering/UPSTREAM-NOTICE.txt`. In the legacy route graph code and models are
external; the managed package includes only the graph source.

Optional `fused_so` is a trusted absolute path to the locally compiled
`data/neural-rendering/fused.cu` pointwise library; `worker` is a trusted
absolute development override. Normally omit both; the built-in worker is
resolved from the installed module data. Install CUDA/PyTorch dependencies
from their publishers for your actual driver/GPU. No cloud fallback.

## Controls and qualification

Choose live, motion-compensated or frame-locked synchronization; control
resolution, correction precision, strength, temporal history and edge/depth
guidance. The source keeps rendering while its bounded worker processes
one request. Missing/invalid local configuration and expired corrections
pass through rather than synthesizing a result. The filter is experimental;
1080p/4K sustained performance and arbitrary webcam quality are not proven.

### Neural finishing and preservation

All finishing controls operate on the signed neural residual, after inference.
They leave source geometry unchanged and do not restart the worker.

| Control | Effect |
| --- | --- |
| HUD / fine text protection | Attenuate correction on narrow high-contrast strokes at source resolution; not OCR or semantic text recognition. |
| Preserve bright / dark areas | Independently preserve source luminance ranges. |
| Artifact guard | Limit excessive changes in locally flat regions. |
| Preserve original texture | Reduce high-frequency luminance corrections while retaining broad relighting. |
| Relighting separation radius | Adjust sparse edge-aware separation from 0.5–32 correction pixels (default 4). |
| Enhance region | Whole image, feathered ellipse, inverse ellipse, subject or background. |

Color, relighting and surface-detail gains already allow independent
control of chroma, low-frequency and fine luminance changes. Zero
preservation, whole image and the default radius retain existing behavior.
These are spatial heuristics, not guaranteed artifact detection or an
HDR pipeline.

For subject/background, put **Subject Cutout** immediately upstream, use
its **Analysis only** diagnostic view and a compatible stateless model
such as U²-NetP. The filter borrows the existing immutable GPU matte,
requiring compatible source dimensions and capture age at most 250 ms.
No second segmentation model or consumer matte upload is introduced.
If the map is missing, disabled, expired or incompatible, enhancement
is suppressed rather than applied globally. Frame-locked mode also
suppresses matte-dependent enhancement because the live matte cannot
certify alignment to a locked frame. Live/motion-compensated masks can
lag fast movement.

Inspired by the finishing controls of
[4x4-Tools-DLSS-5](https://github.com/Insider4444/4x4-Tools-DLSS-5),
implemented independently on Sight's existing residual compositor.
This port contains only project source and tests, not third-party
runtime files, weights, private configuration or proprietary binaries.

Linux qualification: actual libobs OpenGL residual tests cover
HUD strokes, tones, texture/radius, flat-area correction limits,
ellipse/inverse/feather and missing matte. Separate native Small31 CUDA
tests verify live control changes and HUD preservation without a worker
restart; actual U²-NetP CPU inference and the existing GPU matte lease
verify both selection directions, disabling the producer and recovery. Switching to frame-locked synchronization
produced an unchanged original and returning to live mode restored
the selected enhancement.
On the portrait fixture the mean absolute RGB changes in sampled subject
and background interiors were 8.06 and 7.72; subject selection reduced
background change to zero, and background selection reduced subject
change to zero. A spatial HUD fixture reduced total stroke error from
3178 to zero while preserving the sampled scene error of 3214.
These measurements concern selected fixtures, not arbitrary footage.
Subsequent qualification passed all three render-pressure and adaptive
resolution tests, the 59-test unit/safety selection (one initially
unbuilt test executable was built and passed separately), and the
existing isolated install-contents rehearsal with the optional managed
neural runtime. That staging check reported 20,895 files and
6,805,113,963 bytes, verified MediaPipe and native SD CUDA packs,
and no included checkpoint. This does not grant redistribution rights
or constitute a full repository test run.

As of 2026-12-12, NVIDIA's
[developer forum SDK access response](https://forums.developer.nvidia.com/t/official-dlss-5-neural-rendering-plugin-access-for-unreal-engine-5-8-2/382731)
states that the official DLSS 5 SDK is restricted to developer partners.
A [December 10 developer report](https://forums.developer.nvidia.com/t/rotviz-render-dlss-5-3d-guided-neural-rendering-sdk-access-rtx-dynamic-vibrance-production-authorization-and-a-streamline-application-id/391728)
also identifies missing public Streamline integration components.
Retain the existing local worker and independent finishing path until a
documented, authorized runtime and supported host integration can be
qualified; no modified DLL is required or included by this port.

With the optional trusted local `SIGHT_NR_TEST_CONFIG`, run:

    ctest --test-dir build-public -R 'sight_neural_(upsample_gpu|rendering_(registration|finishing_obs|hud_obs|matte_obs))$' --output-on-failure

The matte test additionally requires local `SIGHT_U2NETP_MODEL` and
`SIGHT_CUTOUT_PORTRAIT` fixtures. These are not included in the repository.

### Render-budget protection

The optional manual maximum inference cadence is unrestricted by default
(5, 10, 15, 20, 30 and 60 Hz are available). **Protect OBS render budget**
is independently opt-in. Sustained average render timing at 90% of the
frame budget or recent missed rendering/encoding frames for three seconds
sets a 10 Hz ceiling, never overriding a stricter manual limit. Ten
seconds of samples at or below 80% with no recent misses restore the
manual ceiling. Unknown timing is not pressure evidence; historical
misses, counter resets and idle counters are not treated as new misses.
Measurements occur in the worker path; long inference gaps may delay
adaptation. This is not a GPU-utilization or encoder-reservation metric.

**Allow lower neural resolution under pressure** is separately opt-in
and requires the governor. Live and motion-compensated modes step down
one supported proxy tier while pressure persists and return to the
selected tier after recovery. Frame-locked mode never downshifts.
Source resolution does not change. The existing worker reloads on tier
changes; a compatible previous correction retains its own dimensions
until normal expiry, then ordinary video passes through if needed.
This is not a seamless resident-worker shape switch.

On 2026-12-10 the public build passed the deterministic policy unit
test, registration, and three isolated OBS tests with the real local
Small31 CUDA worker and injected timing/counter inputs: cadence pressure,
recent missed frames (including historical counter rejection), and
640→320→640 proxy recovery with frame-locked resolution preserved.
The full configured build and nine additional focused regression tests
passed, including real neural rendering, custom draw, combined depth,
release safety and landmark autoframing. This is not a measurement of
actual overloaded OBS performance or qualification of every proxy size.

Reproduce with an explicitly enabled neural build and trusted local
`SIGHT_NR_TEST_CONFIG`:

    ctest --test-dir build-public -R 'sight_render_pressure_unit|sight_neural_rendering_(pressure|counter_pressure|adaptive_resolution|registration)' --output-on-failure -j1

The pressure injection library is test-only and not installed.

### Neural grading preview and dock

With Qt6 Widgets available, the optional neural rendering build enables
the grading UI by default (`SIGHT_ENABLE_NEURAL_PREVIEW=OFF` omits it).
Use **Inspect neural grading…** in filter properties for a frozen
comparison, or **Docks → Sight · Neural Grading** in OBS for live
comparison. Select an attached neural rendering filter and refresh the
source list when necessary. Original, enhanced, adjustable split and
4× RGB difference views are available. Pause freezes the current pair;
hiding the dock cancels requests and stops its timer. The modal inspector
takes precedence over the dock.

The preview uses paired offscreen draws of the existing filtered input
and correction, bounded to a 640-pixel long edge. At most one request
is outstanding, with a 250 ms UI timer for the dock. Staging is read on
a later video frame; expired or superseded requests are discarded.
No additional model worker, source activation, or settings change.
The preview has extra graphics/readback cost while visible; it is not
a calibrated scope or an HDR inspection path.

Local verification (2026-12-10): the preview registration test failed
before implementation, then passed together with the real CUDA Small31
Qt/OBS snapshot and dock tests. Both real tests retained byte-exact
static program pixels and unchanged filter settings. Split endpoints,
difference visualization, refresh, pause, resume and hidden cancellation
passed. Actual frontend menu registration, layout restoration, moving
camera performance and cross-platform behavior remain unqualified.
Reproduce with the trusted local worker configuration:

    ctest --test-dir build-public -R 'sight_neural_(preview_registration|grading_obs|dock_obs)$' --output-on-failure -j1

For real local qualification set `SIGHT_NR_TEST_CONFIG` to a trusted local
configuration and optionally `SIGHT_DEPTH_MODEL` to a compatible local
depth model, then run `ctest --test-dir build-verified -R 'sight_neural_' -V`.
Registration-only tests do not imply model-backed inference. The development
qualification used actual CUDA Small31 on RTX 2070 SUPER; no weight or
runtime distribution is authorized by that test.

## Optional HT71 model

Small31 is the default. For a trusted, local HT71 pack you are allowed to
use, open **OBS Settings → Live Latent Lab → lll.sight → Neural Rendering**,
select **HT71 (experimental)**, and choose the pack folder containing
`manifest.json`. Apply and recreate the filter or restart OBS. The Small31
checkpoint and its precision preference are retained. The config keeps
the existing runtime paths and unrelated fields.

HT71 runs in eager FP32 with Sight's own local worker. W8A8 and CUDA
graph replay are not applied to HT71. Filter properties show the fixed
precision instead of offering a control HT71 ignores. The owned worker
starts automatically; there is no service to start. If the local model
or runtime cannot run, the original video passes through. Neither the
HT71 weights nor proprietary runtimes are provided with Sight source.

For a trusted local `neural-rendering.json`, use `"model":"legacy71"`
and an absolute `"ht_directory"` pointing to the packed model folder.
`"checkpoint"` remains the Small31 path; omitting `model` selects
Small31. HT71 does not accept an external custom worker script.
Set `SIGHT_NR_HT71_TEST_CONFIG` at CMake configure time to opt into the
real local CUDA render test without using an OBS profile.
