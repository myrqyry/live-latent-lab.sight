# ViiRM → Sight: one portable VRM contract

## Ownership

- **ViiRM authoring:** canonical procedural geometry, T-pose skeleton,
  VRM 1.0 humanoid mappings, expressions, textures, skinned garments and
  optional spring metadata. Its exported T-pose is intentional, independent
  of preview idle animation.
- **Sight consuming:** render either valid glTF `matrix` or TRS node encoding,
  apply head/body/arms/wrists, optional finger motion only where humanoid
  finger joints exist, and own lost tracking/easing. The producer must not
  fake extra TRS fields to compensate for a consumer bug.
- **Peepo and Otaku** exercise detailed finger rigs; **ViiRM** supplies a
  matrix-authored simplified humanoid. Different proportions and mesh
  coverage are intentional. Never turn one avatar's quirks into universal
  VRM rules.

## Repeatable cross-app verification

    SIGHT_BUILD_DIR=/tmp/sight-vrm-build tests/check_viirm_sight.sh       "$HOME/Downloads/Random_Mii_#610.vrm"

Any user-exported ViiRM VRM 1.0 can be supplied as the positional file.
The script builds configured targets, checks equivalent TRS/matrix
retargeting and runs headless native libobs **default, body, hand**
smokes against the real file. It does not modify the avatar, OBS, scene,
or installed plugin. Private VRMs never become repository fixtures.
Standard `ctest --test-dir /tmp/sight-vrm-build --output-on-failure -j4`
includes synthetic parity even without the private file.

ViiRM's independent producer check is `pnpm exec vitest run
src/vrmInterop.test.ts`, verifying actual exported matrix/TRS offsets,
left/right arm parentage and canonical horizontal T-pose.

## Actual evidence, 2026-11-04

`Random_Mii_#610.vrm` is glTF 2.0/VRM 1.0: 125 nodes, 23 humanoid bones,
37 meshes, 5 skins, 7 textures, 14 expression presets. 96 nodes have
`matrix` transforms and none separate TRS. No animation clip, no
humanoid finger bones. Sight's renderer handled matrices but arm
retargeting read absent TRS translations as zeros. Red/green tests
reproduced zero arm corrections then verified four relaxed rotations,
body signal and hand-driven IK after the shared `local_offset` fix.
Real libobs tested default face, body, relaxed arms, tracking-loss
hold/eased reacquisition and hand-driven arms; full 20/20 CTests passed.
The read-only rig coverage explicitly reports missing finger bones.

## Known gaps

- Rigid ViiRM hands cannot individually curl: extending ViiRM requires
  finger chains **and deformable geometry**, not metadata alone.
- Sight does not automatically use ViiRM browser lighting/postFX or
  reproduce `VRMC_springBone` simulations. Spring metadata in a file
  is not native Sight runtime physics.
- Real webcam framing, inference delivery rate, 3D coordinate calibration
  and subjective motion smoothness remain separate runtime validation.
- Normal desktop OBS must load the new module on its next restart;
  headless libobs proves the plugin code, not the current GUI process.
The native easing smoke verifies continued rendered motion after first
reacquisition; precise easing interpolation belongs to unit tests, not
a geometry- and scheduler-dependent pixel-ratio threshold.

For new compatibility bugs: reproduce in this contract first,
fix in the producer or consumer that owns the behavior, verify all
three real rig families and preserve prior rollback checkpoints.

## Installed local checkpoint

The actual user plugin at
`~/.config/obs-studio/plugins/live-latent-lab-sight/bin/64bit/live-latent-lab-sight.so`
is SHA256 `5f7d98bfdc736a03e0f402fc73778bf2b2732605ae3312b0c7469ae7dc5da906`,
with the preceding plugin and Peepo/Otaku JSON snapshots at
`~/.config/obs-studio/plugin-backups/sight-before-matrix-vrm-interop-20261104-215338/`.
The actual installed binary passed native libobs model-loading and face
checks for ViiRM, Peepo and Otaku; ViiRM real body test passed three
separate runs and hand-mode tests passed. The user's existing OBS
process was **left running on its previously mapped plugin**. Restart
OBS normally before expecting matrix retargeting in the desktop GUI.
No push or Vercel deployment was performed.

## Indexed native geometry and exact position reuse (2026-12-03)

Native VRM now retains a compact vertex stream and static index buffer
per surface. Repeated source vertex IDs share one position and UV record;
distinct IDs, triangle order, material boundaries and UV seams are
preserved. Only referenced vertices enter the GPU stream. The resource
lifetime remains tied to the loaded avatar and OBS graphics context.

Each render still evaluates tracking freshness, easing, deformation,
framing, and materials. It compares the final projected positions in
the existing CPU vertex buffer; a surface with unchanged positions skips
its vertex flush. Changed geometry, zoom, framing and model replacement
continue to upload normally. There is no movement threshold or skipped
animation update. Draw calls and CPU skinning remain; this is not a
whole-frame render cache or GPU skinning.

The read-only per-source procedure `sight_vrm_mesh_stats_v1` exposes
the current compact `vertices` and `indices` counts and cumulative
`uploads` (vertex flush calls) and `reused` (skipped flushes).

Verification: the generated textured VRM fixture uses four distinct
vertices and six triangle indices, rather than six expanded vertex
records. In isolated libobs/software OpenGL, sixteen repeated neutral
renders were byte-identical and required zero additional vertex flushes.
Changing zoom required a flush; restoring zoom returned the exact
neutral frame. The pre/post optimization fixture also had matching
opaque pixel counts (101025) and RGB checksum (38496638).
The existing live signal-to-render morph/easing, loss hold and return
checks passed, along with all seven focused VRM CTests and the rebuilt
Sight module. These are native rendering and work-count tests, not a
physical GPU speed benchmark or proof of transfer success under driver
failure. Complex production avatar fixtures and Live2D (the optional
Cubism SDK is not configured in this build) were not requalified.

### Exact CPU deformation reuse (2026-12-03)

The native renderer now retains one world-space deformed frame and its
effective bone/expression pose for the loaded asset. Exact finite float
representations and map keys determine reuse. Tracking reads, easing,
loss handling and coverage still run on each render. Changed poses
deform normally; framing changes use the retained world-space geometry
and recompute projected vertices. GPU/model resource reset drops the
cached frame. The cache retains one frame between renders, and
replacement may temporarily hold both old and new frames.

The read-only `sight_vrm_deform_stats_v1` procedure reports cumulative
`computed` and `reused` deformation calls separately from GPU uploads.
The native textured fixture verified 16 repeated neutral renders with
zero extra deformations and zero vertex flushes; zoom changes required
no deformation, and restoring zoom restored byte-identical pixels.
Actual expression motion and loss recovery performed 61 deformation
calls and four reuses in the final run (timing-dependent). The rebuilt
module and all seven focused VRM CTests passed. This supersedes the
previous section's unconditional CPU-deformation-per-render behavior.
No physical GPU timings or complex production avatar qualification.

### Pose-local joint matrix palettes (2026-12-03)

Moving avatars now compute each used skin joint's global transform
times inverse-bind matrix once per deformation. The result is shared
across vertices and surfaces of that skin. Separate skins keep separate
palettes even when their joint node IDs match. Products are initialized
lazily at the first positive-weight reference; unused joints do not
trigger matrix multiplication. Palettes expire at the end of the
deformation, so changing poses never reuse old joint transforms.
Morph arithmetic, influence order, weight normalization and the
unweighted vertex fallback remain unchanged.

An instrumented asset regression compares every output position
exactly against the original per-influence multiplication formula
over three changing poses, 12,288 vertices, three surfaces and two
skins with distinct inverse binds. Each deformation processes 21,504
valid influences with four joint matrix products (previously one
product per influence). The existing two-argument deformation entry
point remains available; the optional stats overload counts actual
joint products and processed influences.

The rebuilt Sight module and all seven focused VRM CTests passed,
including real libobs rendering, neutral reuse, zoom, animated
expression morphs and loss recovery. The matrix-product counts are
not a whole-frame speed measurement. The per-deformation palette
allocates bounded storage proportional to the loaded skin joint
counts; persistent workspaces and production-avatar timing remain
future work.

### Persistent CPU deformation workspace (2026-12-03)

Native VRM now owns a reusable deformation workspace containing global
matrices, visit flags, skin palettes, morph weights and world-space
output positions. Changed poses overwrite the existing buffers instead
of allocating a replacement frame. Each evaluation resets visit flags,
palette validity and morph weights. Workspace ownership is per loaded
avatar; GPU/model reset releases the storage. The value-returning
deform overloads remain compatible and use the same implementation.

An allocation-capacity regression exercised an initial deformation and
60 further changing poses (including zero and nonzero expression
weights) over the existing 12,288-vertex, three-surface, two-skin
fixture. All positions matched the reference arithmetic exactly.
Ten vector capacity growths occurred initially and zero afterward;
the first output position buffer retained its address. Changing the
asset topology, root transform and inverse bind while reusing the
workspace also matched a fresh deformation. These counters measure
workspace vector growth, not all process heap allocations.

The rebuilt Sight module and all seven focused VRM tests passed.
The retained scratch storage is proportional to the loaded avatar
geometry, nodes, joints and maximum morph count; no unbounded pose
history is kept. Physical GPU and full production avatar timing
remain unmeasured.

### Sparse morph-target evaluation (2026-12-03)

After expression binds accumulate and clamp, the deformation workspace
builds an ordered list of active target indices once per surface.
Each vertex visits only those targets; inactive targets no longer
require a per-vertex check. Original target order, weight accumulation,
clamping and skip predicate are preserved, with no approximation.
The index list reserves capacity for the surface's target count and
reuses it across poses.

The regression exercises 61 poses on a 4,096-vertex, 64-target fixture,
including overlapping binds, saturation, cancellation and no active
targets. All positions exactly match the original dense formula.
With two active targets, vertex-level target visits fall from 262,144
to 8,192 (96.875% fewer); with none, visits fall to zero. Workspace
capacity does not grow after warmup. The rebuilt Sight module and all
seven focused VRM tests passed, including native OBS rendering,
expression motion and loss recovery. Counts are loop-work measurements,
not whole-frame timings or production-avatar benchmarks.

### Real-avatar CPU benchmark (2026-12-03)

Run `bash tests/run_vrm_deform_benchmark.sh /path/to/model.vrm`
with a local VRM file, GCC-compatible C++20 compiler, Python 3,
nlohmann-json headers and a checkout containing the historical baseline
commit ff80dd980ada258fb2cdc8bf926686598953d9a2. Multiple model arguments
reuse the compiled probe. The script extracts the original deformation
function from that revision and compiles it alongside the current
implementation with identical arithmetic helpers and optimization flags
(-O3 -DNDEBUG). Model loading and timing-independent comparison/counters
are outside the measured intervals. The probe alternates execution order,
warms up eight poses, measures 120 changing poses, and rejects any
nonfinite or bit-different output position. It measures CPU deformation,
not tracking, cache-hit rendering, GPU uploads or overall frame time.
No model assets or personal paths are included.

Three repeated runs on Ryzen 7 7700, Linux Mint, current baseline
graphics-independent deformation code:

| Local asset | Vertices | Surface morph targets | Baseline median range | Optimized median range |
|---|---:|---:|---:|---:|
| Complex VRM 0.x (18 surfaces, 54 bones) | 65,646 | 393 | 2.191-2.211 ms | 2.005-2.014 ms |
| Smaller VRM 1.0 (49 surfaces, 23 bones) | 19,028 | 7 | 73.1-73.7 us | 77.2-77.9 us |

All 720 timed poses matched bit-for-bit (plus warmup poses). The
complex model improved about 9.3-9.8% in deformation throughput;
the smaller model regressed about 4 us per evaluation. No steady
workspace capacity growth on either. Complex model p95 baseline
2.277-3.052 ms, optimized 2.030-2.062 ms. Smaller model p95 baseline
75.5-90.7 us, optimized 78.3-85.0 us. Uncontrolled concurrent desktop
activity means these are local measurements, not universal guarantees.

Separate isolated software-OpenGL native OBS probes rendered both
avatars with valid colored alpha pixels and coverage properties.
The smaller avatar passed the existing expression/easing/loss-return
check. The complex avatar visibly responded to jawOpen (292 changed
channels, initial change 171) and returned exactly to neutral, but did
not satisfy the fixture's absolute requirement for an additional
200 changed channels during easing. The generic smoke therefore
failed for that avatar; full production-rig motion qualification
remains outstanding. Do not interpret its final generic error as
absence of rendered pixels. Existing generated VRM tests remain green.

GPU skinning is still an architectural candidate, not an implemented
feature. It would need bounded joint/morph buffers, backend-compatible
shader support, CPU fallback, exact/defined-tolerance geometry and
pixel validation, and end-to-end timing. No physical GPU speedup
or deployment is claimed.

### Rust surface deformation candidate (2026-12-03)

Sight's existing dependency-free Rust frame core now includes an
allocation-free surface kernel for ordered morph accumulation and
weighted skinning, with a versioned C ABI. The safe slice implementation
keeps the original arithmetic order per vertex, processing morph
targets in contiguous passes. Invalid joint indices and zero-weight
vertices preserve the existing fallback behavior. The C boundary
checks lengths, alignment, address arithmetic and output/input
overlap before forming slices. Actual foreign allocation validity
and lifetime remain the caller's responsibility. No pointers or OBS
resources are retained.

Run `bash tests/run_vrm_rust_benchmark.sh model.vrm [model.vrm ...]`.
The prototype substitutes a Rust surface call into the current C++
hierarchy, palette and morph-weight setup in an isolated compiled
benchmark, including preparation of contiguous joint matrices.
It checks C++/Rust struct layout and compares every position bitwise
for 120 changing poses after eight warmup poses. The current
production renderer is unchanged. This is a candidate qualification,
not a shipping dispatch path.

On the local Ryzen 7 7700, the final paired run measured:

| Asset | C++ median | Rust candidate median | C++ p95 | Rust p95 |
|---|---:|---:|---:|---:|
| Complex VRM 0.x, 65,646 vertices | 0.682652 ms | 0.404227 ms | 0.700965 ms | 0.427109 ms |
| Smaller VRM 1.0, 19,028 vertices | 0.055092 ms | 0.072584 ms | 0.064609 ms | 0.084265 ms |

Both produced bit-identical vertex positions. Two preliminary paired
runs also favored Rust for the complex model but not the smaller one.
Comparisons are within each paired run; earlier historical-benchmark
absolute times cannot be combined with these numbers. Compiler code
generation, workload and machine conditions affect the result.

All nine Rust integration tests passed offline (three new VRM tests,
six existing tensor tests). Formatting passed. Clippy completed with
existing style warnings; it is not a warning-free qualification.
Native module linking with the Rust option and real OBS rendering
through this candidate have not yet been qualified. Next: measure
surface-level crossover, integrate opt-in selective dispatch with
C++ fallback and persistent palette staging, then verify native
module linkage, pixel parity and platform portability. No GPU
skinning or production deployment is claimed.

### Opt-in native Rust dispatch (2026-12-03)

The Rust kernel is now connected to the native renderer in the validated
Linux effects build. Configure with `-DSIGHT_ENABLE_RUST_VRM_CORE=ON`;
the default is OFF. The VRM option is independent of
`SIGHT_ENABLE_RUST_PREPROCESSOR_CORE` and both can share the same offline
Cargo-built static archive. Portable baseline builds retain C++.

The render thread requests Auto dispatch; eligible surfaces have at
least 4,096 vertices and a skin or authored morph targets. Smaller or
ineligible surfaces use C++; a rejected Rust transfer falls through
to C++ for the entire surface. The cutoff is a conservative initial
policy, not a measured universal crossover. A contiguous joint palette
is staged in the caller-owned persistent workspace, and exact target
order and skinning arithmetic are retained. C++ owns model loading,
tracking, easing, resource lifetime, and OBS drawing. No Rust runtime
loader or GPU dependency is added. The read-only source procedure
`sight_vrm_backend_stats_v1` reports cumulative successful Rust and
C++ surface evaluations as `rust` and `cpp`. Pose-cache hits do not
increment these counters.

The Rust benchmark script now builds the actual production deformation
translation unit and compares Auto against Cpp, rather than constructing
a prototype source by substitution. Two paired runs (120 changing
poses each) measured:

| Local asset | C++ median | Hybrid median | Rust surfaces per pose |
|---|---:|---:|---:|
| Complex VRM 0.x, 65,646 vertices | 0.676–0.678 ms | 0.493–0.520 ms | 4 of 18 |
| Smaller VRM 1.0, 19,028 vertices | 0.0545–0.0546 ms | 0.0547–0.0549 ms | 0 of 49 |

All compared positions matched bitwise; zero steady workspace growth.
The complex model achieved 1.30–1.37x CPU deformation throughput.
The smaller model retained C++ with negligible measured overhead.
Do not combine these timings with the earlier historical benchmark.

The rebuilt Rust-enabled native module passed all seven focused VRM
CTests plus the native interface contract (8/8). The skinned 12,288
vertex fixture exercises 61 poses against C++, verifies Rust dispatch
and unchanged workspace capacity, then verifies small-model C++
fallback. Native libobs software OpenGL tests verify C++ and Rust
dispatch, matching neutral pixel hashes (10281710841274207258), zoom,
expression response and loss recovery. The larger native fixture
deliberately adds unreferenced vertices to the original two-triangle
mesh to exercise the dispatch threshold without artificial overdraw;
this is not a large-avatar raster benchmark. The no-Rust historical
benchmark also passed bitwise on a real smaller avatar. Full suite,
Windows/macOS Rust linkage, both Rust build options enabled together,
physical GPU timings, actual webcam tracking and production avatar
render-motion qualification remain outstanding. The earlier complex
avatar smoke threshold failure is not resolved by this change.

Local build-public was configured with the VRM option enabled for
qualification; default source configuration is unchanged. No install
or push was performed.

### Measured dispatch cutoff and combined Rust qualification (2026-12-03)

The opt-in VRM policy now uses a minimum surface size of 2,048
vertices, replacing the provisional 4,096 cutoff above. Eligibility
still requires a skin or authored morphs and at most 128 active
targets; rigid surfaces, smaller surfaces and excessive active
targets retain C++. This is a local evidence-based heuristic, not
a universal crossover for every CPU or avatar.

A temporary benchmark build compared 4,096, 2,048 and 1,024 thresholds
using the same executable (the threshold was read from an environment
variable solely in the experiment). The complex local model's hybrid
median times were 0.500, 0.399 and 0.415 ms, respectively. Eight smaller
local avatars remained on C++ at all three thresholds. All 3,240
timed poses matched bitwise. Timing varied with desktop load and the
experimental per-surface environment lookup; the production path
uses a constant and has no environment lookup.

The final production-source benchmark
`bash tests/run_vrm_rust_benchmark.sh model.vrm [model.vrm ...]`
compared nine local avatars over 120 changing poses each. The complex
65,646-vertex VRM used Rust for 15 of 18 surfaces and achieved
0.405791 ms median against C++ 0.662396 ms (1.63236x throughput).
Its p95 was 0.424565 versus 0.668055 ms. The eight smaller avatars
remained entirely on C++, with paired median throughput ratios
0.9927–1.0091. All 1,080 final timed poses matched bitwise and had
zero steady workspace capacity growth. These are CPU deformation
measurements, not whole-frame or GPU performance claims.

The new regression covers 2,047 versus 2,048 vertices, 129 active
morphs and rigid surfaces, with exact positions and steady workspace
reuse. The native generated fixture now exercises the exact 2,048
threshold. With both SIGHT_ENABLE_RUST_VRM_CORE and
SIGHT_ENABLE_RUST_PREPROCESSOR_CORE enabled in build-public, the
module built and all 17 focused VRM, preprocessor, Rust ABI, native
interface and real depth OBS tests passed before and after the
cutoff change. The missing-model tests verify safe fallback, not
execution of the absent HED/PiDiNet/TEED models. Default build options
remain OFF. Full-suite, cross-platform and production-rig motion
qualification remain outstanding. Neither installation nor publication
was performed.

### Shared Rust joint-palette staging (2026-12-03)

The Rust surface dispatch retains contiguous matrix staging per skin,
rather than rebuilding the staging array for every surface. All staged
palettes are invalidated at the start of each deformation; only skins
used by an eligible Rust surface stage matrices. Morph-only surfaces
pass an empty palette without modifying another skin's storage. The
buffers remain caller-owned and no Rust pointer outlives the call.
This retains capacity proportional to the used skins' joint counts
instead of only the largest single skin's joint count.

The 61-pose regression with three surfaces and two distinct skins
verifies two stages and six matrix copies per pose instead of three
stages and nine copies, with bit-identical positions and zero steady
workspace growth. The production-source nine-avatar benchmark now
reports rust_palette_stages and rust_palette_matrices. Over 120 poses,
the complex 65,646-vertex model processed 1,800 Rust surfaces with
600 palette stages and 75,000 matrix copies. Its median deformation
was 0.419025 ms vs 0.679878 ms in the paired C++ reference (1.62x);
the eight smaller avatars stayed on C++. All 1,080 timed poses were
bit-identical and steady growth was zero. The previous hybrid
benchmark was 0.405791 ms on the same complex asset, so no incremental
latency improvement is established; the benefit is a demonstrated
reduction in staging operations, with a modest retained memory cost.

Both Rust options enabled: rebuilt module and all 17 focused CTests
passed, including the Rust/C++ neutral-pixel hash and real depth
inference. No whole-frame performance, cross-platform or full-suite
qualification is claimed. Nothing installed or pushed.

### Bounded two-lane deformation experiment (2026-12-03)

Run `bash tests/run_vrm_parallel_benchmark.sh model.vrm [model.vrm ...]`
to compare the current serial hybrid deformation with two CPU lanes
using the same production C++/Rust deformation functions. The probe
partitions surfaces deterministically by vertex count with a skinning
cost multiplier. It uses one persistent helper thread plus the
calling thread, independent reusable workspaces and a synchronous
completion barrier. Both lanes finish before checking results or
returning an exception. The helper is joined at teardown and does not
access OBS or GPU resources.

This is a benchmark-only prototype: it copies surface data into
partitions once during setup and duplicates hierarchy/palette
preparation. Setup and output parity checking are outside the
timings. The benchmark validates every output position bitwise in
the original surface order, warms up twelve poses, alternates
measurement order and measures 240 changing poses.

Three paired measurements of the complex 65,646-vertex avatar gave
1.45x, 1.47x and 1.61x median throughput relative to the existing
serial hybrid implementation. In the final nine-avatar sweep the
complex model had 0.688698 ms serial median and 0.426494 ms parallel
median, with p95 0.877034 vs 0.544446 ms. Across all runs, 3,120
timed poses matched bitwise. Smaller avatar throughput varied;
Marcus ranged from 0.81x to 1.81x across the three runs, and Chloe
measured 0.97x in the final sweep. This does not establish a safe
general-purpose dispatch threshold. Desktop contention and CPU
frequency were uncontrolled.

No production threads or dispatch changes are enabled by this
experiment. Before integrating, separate immutable surface job
preparation from execution without copying model assets, bound
worker use across all avatar instances, and qualify contention,
shutdown, exception handling, sanitizers, native rendering and
frame-time tails with concurrent inference. The synchronous barrier
must not allow a worker to access a retired asset. GPU skinning
remains a separate candidate. Neither installation nor publication
was performed.

### Higher-resolution local expression probe (2026-12-10)

For subtle authored morphs, the standalone native OBS smoke accepts
`--high-res` as its optional fourth positional argument (after module,
avatar and data directory). It renders at 1024x1536 instead of the
standard 512x768 while preserving the same aspect ratio, motion gates
and production renderer. The generated CTest fixture and pixel hashes
retain their original resolution. The larger probe is a local
diagnostic, not a substitute for default-resolution regression or a
performance claim.

After the 4K texture fix, the local 40,537-vertex VRM 0.x rendered
colored pixels at both resolutions. The standard probe measured 99
changed channels and correctly failed the existing >200 gate. Three
high-resolution probes each measured 398 changed channels, direct
easing changes 373–396, exact hold and exact neutral return. All nine
focused default VRM/ABI CTests passed again. No tracking inputs,
production motion settings, acceptance thresholds or avatar assets
were changed.

Ordinary animated GLB/glTF models use the same [native 3D Model source](native-3d-model.md), with embedded clip playback instead of VRM tracking.
