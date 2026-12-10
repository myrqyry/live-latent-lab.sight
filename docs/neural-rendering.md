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
`data/neural-rendering/UPSTREAM-NOTICE.txt`. Graph code and models are
external; neither needs to be copied into the plugin data directory.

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
