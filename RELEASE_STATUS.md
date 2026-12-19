## CUDA and provisioned scene sources — 2026-12-19

The standard Linux target acquired the MLVC sources from the qualified
protocol checkout and the latent sources/worker from the local patched
runtime without separate feature switches. A normal configuration with
neither input does not enable those capabilities; an invalid supplied
MLVC checkout fails with a prerequisite error.

Native OBS with RTX 2070 SUPER, the installed CUDA library set and real
models passed Generator (eight exports), Live Diffusion (model-backed
frames and temporal motion), managed MLVC (roundtrip, freeze/resume,
resize and missing-runtime passthrough), and latent encoder/decoder
processing (shared worker, idle/wake and stale-data recovery). The CUDA
warp backend, CPU reference parity and CUDA graph replay tests passed.
The DGL recovery dialog passed with an isolated journal and refused to
acknowledge an active marker. Actual OBS properties showed the control
only when the trusted local configuration selected a DGL worker.

The candidate registered every Sight source referenced by the five local
saved scene collections. Standalone tracking types and Touch Field are
not part of this package. Existing installed differences outside the
qualified paths, such as the local Subject Cutout and Neural Rendering
implementations, were not overwritten. No new third-party runtime or model was published.

# Candidate status

## Independent managed neural CUDA runtime — 2026-12-10

RED staged inventory lacked launcher. Added private CPython 3.12.13
with 32 hash-locked wheel dependencies (separate official Torch cu130
and PyPI locks), source-only pinned DLSS5-Pytorch graph 09befd1,
original OpenDLSS-NR MIT notice, and freshly compiled SM75 fused kernels.
The 5.4 GiB optional pack contains no learned checkpoint or original
vendor runtime. Installed CUDA loader resolved CUDA Runtime, cuBLAS
and cuDNN from the pack. Model-only trusted config selects packaged
worker; explicit legacy paths remain supported without silent fallback.
First actual OBS run produced CUDA frames but initial polling expired
before cold initialization completed; aligned test with existing
production deadline, preserving all pixel assertions. GREEN staged
W8A8 320x180 and native 640x360, 96,000/96,000 detail pairs retained,
controls, conditioning, locked and motion synchronization, scene-cut
gating, zero-strength/missing-backend passthrough. Managed grading
dock refresh/hidden/pause/resume/settings/output passed; legacy full
neural OBS regression passed. All 53 unit/contract tests plus seven
focused tests passed (overlap). The 191-test full suite was not run.
Qualification is Linux x86_64 SM75 only. Worker stderr may report
broken pipes during generation retirement; no render failure in the
final run. Full installed release audit script not rerun; dedicated
staged inventory and loader tests passed. Interpreter provenance,
CUDA dependency redistribution and graph/checkpoint rights,
independent host, broader GPUs, hosted CI and installer integration
remain outstanding. No runtime binary or model committed.
See docs/neural-rendering.md.


## Native diffusion CUDA runtime package candidate — 2026-12-10

RED: installed-package regression failed because libcudart.so.12 was absent. Added explicit local CUDA 12.9 staging of three SHA-256-pinned userspace libraries and original EULA, no driver or SDK. The installed prebuilt SD engine copy uses $ORIGIN; vendor binaries are unchanged. GREEN: staged loader resolution with LD_LIBRARY_PATH unset, all three userspace libraries from the package, actual SD1.x CUDA three-frame sequence with two recursive frames, three distinct exports and byte-exact final export. Existing prebuilt SD runtime reused; source-built variant, clean second host, hosted CI acquisition, other GPU providers and GPL compatibility review remain outstanding. No model or runtime binaries committed and no distribution authorized. See [native CUDA package candidate](docs/native-diffusion.md#installer-owned-native-cuda-runtime-candidate-linux-x86_64).

## Installer-owned MediaPipe runtime — 2026-12-10

Linux x86_64 package builds now provision the exact official 1.2.3 wheel C library with its publisher LICENSE and NOTICE, checking the wheel and all staged member hashes. Shared CI caller acquisition is wired but hosted CI has not run. RED acquisition test failed before implementation; five CTests passed (9.57 s), including real face and Holistic tracking in an isolated staged installation without a user runtime path. Face returned 478 landmarks; Holistic returned 478 face, 33 body and one hand. Five CI-contract tests passed. No model, SDK, binary or wheel committed; local temporary stage removed. Publisher NOTICE discloses usage metrics and consent responsibility, so no zero-telemetry or public-release claim is made. Windows/macOS, second-host acceptance and other runtime packs remain outstanding. See [installer-owned runtime pack](docs/mediapipe-1.2.3.md#installer-owned-runtime-pack).

## Expressive native Live2D parameter mixing — 2026-12-10

Ported original project-owned face/body/audio mapping, bounded acoustic articulation, worker-owned audio capture and explicit lip-sync precedence. Public immutable tracking reads retained. The intake regression failed to compile before implementation. Five focused CTests passed (7.37 s), including real SDK-local Cubism 6.0.1 Haru body/brow rendering and Mao audio-driven mouth rendering, with loss, mute, removal and independent-instance checks. Nine further VRM/tracking regressions passed (4.93 s); the configured build succeeded. Synthetic acoustic vowel and precedence tests passed; natural speech articulation is not qualified. No proprietary SDK files, sample avatars, portable-avatar implementation or enabled binary added to the repository. The SDK-enabled build is local development only; redistribution remains separately gated. The complete configured suite was not rerun. See [Live2D mixing](docs/live2d-native.md#face-body-and-audio-mixing).

## Composite thin/thick ControlNet guide — 2026-12-10

Ported opt-in edge mixing into the public OpenCV feedback path, retaining existing Canny, tile and model-backed depth guidance. Validated blend endpoints, radius zero, invalid thresholds, nonfinite mix, input alias rejection and workspace reuse. Regression failed to compile before implementation; six focused CTests passed (41.10 s), including actual SD1.x CPU Canny ControlNet in OBS and recursive CUDA generation. CPU was selected explicitly because available GPU VRAM was below the existing 6000 MiB guided cold-admission threshold; no fallback or guard relaxation. This is a single ControlNet, not simultaneous multi-model conditioning. No new model files, dependency or binary imported. CUDA guided execution and the complete 185-test configuration remain unqualified. See [composite guidance](docs/native-diffusion.md#composite-edge-controlnet-conditioning).

## Intermediate denoising previews — 2026-12-10

Ported opt-in SD1.x decoded sampling previews with scoped process-global callback registration, exclusive generation admission, cooperative cancellation and a separate OBS display mailbox. The regression failed to compile before implementation. Nine focused CTests passed (37.19 s), including real CUDA structured inference, six decoded previews, byte-exact final output, competing-request refusal, callback cancellation and recovery, and a three-frame OBS run with 69 intermediate draws and byte-exact final export. Existing LoRA, recursive and live diffusion regressions passed. Preview is visible in program when enabled; no intermediate image enters feedback or export. No new external assets or runtime binary imported. Full 184-test suite, preview performance and other model families remain unqualified. See [decoded previews](docs/native-diffusion.md#decoded-denoising-previews-sd-1x).

## Live two-adapter LoRA mixing — 2026-12-10

Ported opt-in SD1.x Generator mixing with two independent weighted adapters, per-generation validation and retained base context. The typed-stack test failed to compile before implementation. Seven focused CTests passed (27.89 s), including real CUDA adapter mixing, rejection and byte-exact baseline recovery, and a five-frame OBS run with a live weight edit from 0.70 to 0.25 on one context. The legacy default remains unchanged. No checkpoint, adapter, SDK or runtime binary imported. The complete 183-test configuration was not rerun; cross-platform support and other model families remain unqualified. See [live LoRA mixing](docs/native-diffusion.md#live-lora-mixing-sd-1x).

## Managed diffusion VRAM budget — 2026-12-10

Ported the managed GPU memory budget into both native effects, with automatic default, locale-independent GiB conversion, CPU and oversized-value refusal, and model-context invalidation. The adapter regression failed before the port and passed afterward. Seven focused CTests passed (11.37 s), including real CUDA Live Diffusion and recursive Generator at 4096 MiB; both emitted their configured-budget receipt. This is not a total-process memory cap; peak memory and budget-switch runtime behavior were not separately measured. The pinned local runtime was reused; no external assets or binaries imported. See [native diffusion](docs/native-diffusion.md#managed-gpu-memory-budget).

## Structured diffusion inference and cancellation — 2026-12-10

Ported the original typed image views and additive engine result/status,
capability and cooperative progress observer APIs. Migrated public
Generator and Live Diffusion to length-checked RGB inputs and structured
generation results. Existing legacy signatures and public model-backed
depth guide remain intact. Cancelled output is discarded; exceptions
from progress observers do not cross the C callback boundary.

RED: adapter tests failed to compile before implementation. GREEN:
real local SD1.x CUDA inference with the existing pinned API-compatible
library produced byte-identical output for padded BGRA versus packed RGB,
rejected malformed/ambiguous views, reported cancellation and throwing
observer failures, and reproduced the baseline after recovery. The full
configured optional build succeeded and eight focused CTests passed
(11.43 s), including release safety, real live motion/temporal diffusion
and recursive generator export. The complete configured suite was not
rerun. No upstream code, model, binary or private transition code added;
the local pinned source checkout and pre-existing shared library were
reused for qualification, not rebuilt or redistributed. See
[structured engine calls](docs/native-diffusion.md#structured-engine-calls-and-cancellation).

## Same-context GPU frame handoff — 2026-12-10

Ported the project-owned Synapse GPU frame visitor to the public
Preprocessors synchronous staging lane. The borrowed texture never
escapes its callback; only the local stage is mapped. Direct raw SDR
RGBA input, exact dimensions and graphics ownership are required.
Certified Renderloom revisions retain precedence; malformed or missing
providers fall back, and intermediate filters are never bypassed.
The original interface matches the canonical Renderloom header.
No new dependency, external asset, model or binary imported.

RED: real OBS fixture recorded zero accepted visits. GREEN: Mesa
llvmpipe and physical NVIDIA RTX 2070 SUPER OpenGL each recorded ten
accepted visits with byte-exact ordinary luminance output, unavailable
and malformed fallback, recovery, intermediate filter protection,
restored adjacency, certified precedence and decertification recovery.
The configured build succeeded and twelve additional regression CTests
passed (32.77 s), including actual Renderloom and HED exact paths,
missing-model cases and release safety. The complete 166-test suite,
actual application-to-Sight interoperability, throughput and other
platforms were not qualified. See [native interface](docs/native-preprocessor-interface.md#optional-same-context-gpu-frame-handoff).

## Neural grading preview and dock — 2026-12-10

Ported optional Qt snapshot and live dock comparison, using a dedicated
bounded, later-frame preview ticket without changing public inference
admission or worker lifecycle. Registration failed before implementation;
the full configured build and all three focused preview tests then passed
(13.08 s). Nine further regression tests passed (50.26 s), including
release safety and existing neural/custom-draw/combined-depth rendering.
The complete 165-test configuration was not rerun.
Real CUDA Small31 snapshot and dock tests verified unchanged
static program pixels and filter settings, split endpoints, difference
view, repeated refresh and pause/hide/resume cancellation. Original
Sight source only; no new model, external asset or SDK. Qt6 is already
supported by the project. Frontend menu/layout restoration, actual
preview performance and cross-platform behavior are not yet qualified.
See [grading preview](docs/neural-rendering.md#neural-grading-preview-and-dock).

## Neural render pressure and adaptive proxy resolution — 2026-12-10

Ported the optional manual inference ceiling, sustained render-pressure
governor and one-tier adaptive resolution to the public capture path.
Both automatic controls default off. The existing single-job admission,
worker reload and correction expiry are retained; frame-locked mode
does not downshift. Compatible live correction dimensions are preserved
through transitions. No new runtime dependency or external asset imported.

The policy test initially failed to compile against the unported API.
After implementation, all five focused CTests passed, including three
real CUDA Small31 OBS tests with deterministic pressure inputs (92.67 s).
The full configured build succeeded; nine further regression CTests
passed (49.15 s), including real neural rendering, custom draw, combined
depth, shader/unit checks, release safety and autoframing. The complete
162-test configuration was not rerun. No claim of actual overload
throughput, cross-platform verification or resident worker resizing.
See [neural render-budget protection](docs/neural-rendering.md#render-budget-protection).
No install or push.

## Landmark-based intelligent autoframing — 2026-12-10

Ported the source-verified face/body/WholeBody camera framing slice:
bounded critically damped motion, presets, subject positioning, allowed
area, loss hold and status. Frame source identity follows capture through
the public synchronous staging path; immutable bus observations remain
compatible. Existing overlay defaults and sequence reuse are retained.
New unit and real OBS tests failed before the port and passed afterward.
The full configured build succeeded; seven focused CTests passed,
including release safety. Real face inference (478 landmarks) matched
an independent crop oracle with mean RGB error 0.287053 (dry 55.6097);
foreign camera stayed dry, loss restored exact dry, restricted-area
oracle error 0.302323. No new dependency or external asset imported.
See [autoframing](docs/autoframing.md). Object/matte framing, subject
selection preview and native output aspect modes remain unported.
A complete post-autoframe CTest rerun has not yet been performed.

## Immutable tracking snapshots and combined qualification — 2026-12-10

Tracking consumers can retain immutable observations across replacement and
withdrawal. Existing sequence-based reads, expiry, group timestamps and the
C snapshot ABI remain compatible. The shared-read regression passed after
initially failing against the old API. The combined public build and all
148 configured serial CTests passed (263 seconds), including the depth,
tracking, legacy vision and release-safety tests. This is local Linux
qualification, not cross-platform or installed-plugin verification.

Only original source, tests and documentation were ported; no new model,
SDK, runtime binary or third-party dependency was introduced. Existing
redistribution restrictions remain unchanged.

Outstanding port scope: expanded autoframing (object/matte and preview UI).
The landmark-based autoframing slice is qualified above; object/matte
contracts are still absent. Native diffusion has separate optional-runtime
qualification above.

## Depth of field, noise-tolerant tracking and legacy vision fixes

The curated build now includes relative-depth focus blur and opt-in coarse
luma tracking deduplication without changing exact-mode buffer recycling.
Two legacy resampling/optical-flow regressions passed CTest and
ASan/UBSan. The rebuilt public module passed all eight targeted tests,
including release safety, real Depth Anything V2 CPU focus/fog/camera and
MediaPipe face tracking. Noise-tolerant face: 9 publications in 88 renders,
freshness retained; not a comparative throughput benchmark. No new model,
SDK or runtime dependency. Original code only; redistribution clearance
for existing external assets is unchanged. No installation or publication.


Initial Linux candidate: fresh Release configure/build and 90/90 configured
CTest checks passed on OBS 32.2 headers and local model fixtures. Native
Live2D and LiteRT GPU whole-body paths were not configured. Real model and
isolated graphics coverage is not a live webcam or second-machine test.
Staged-install verification passed (18 files); MediaPipe runtime was included
in that local test stage only. Redistribution rights remain unresolved.

Next: confirm code license, audit dependency distribution rights, provide
portable runtime acquisition and clean-machine CI, qualify any additional
features independently. Do not ship private model weights or test fixtures.

## Expanded qualification

The existing implementation was re-qualified without changing C/C++ code:
93/93 tests passed in the non-RTMW configuration with the existing local
model fixtures and optional LiteRT tests configured. Then the RTMW GPU
option was explicitly enabled and rebuilt: all eight focused integration
and GPU checks passed, including actual YOLOX + RTMW, persistent native
inference, receiver/router controls and the real six-mode Unified Tracking
switch test. The separate GPU configuration is not a claim that all 98
tests were rerun in that configuration. Native Live2D remained excluded.
External runtime acquisition and redistribution are still separate gates.

## Consolidated Tracking and Hand Ripples ownership

The expanded public candidate now exposes ten source/filter registrations
(including optional OCR, spatial motion and native VRM). Face, body, hand,
holistic, object and optional RTMW remain modes of LLL.sight Tracking; the
six redundant development-only registration types and compatibility
branches have been removed. The mode-specific model browser remembers its
selected model directory. Receiver/router/channel discovery and older
integration fixtures now use the unified source.

Hand Ripples moved into HyperShaderFX (local commit e0286f6). Sight no
longer registers or ships Touch Field; its shader/consumer tests moved
with the effect. The native-wide hand snapshot producer test remains.
Final serial GPU-profile CTest: 92/92 passed, including real six-mode
switching and native-wide hand receiver. An earlier parallel 98-test pass
had one spatial-motion failure; the isolated retry and final serial suite
passed, but the earlier variability was not diagnosed. Release staging
passed (20 files, 78,686,935 bytes); licensing clearance is unchanged.
The full HyperShaderFX Sight interop script passed with both rebuilt
modules, including the real 640x360 hand model -> snapshot -> ripple
shader path: 90 active frames, 89 evolving, and passthrough before signal
and after expiry. The isolated HyperShaderFX test logs a pre-existing
double-destroy/UI-dispatch warning, also observed with its older binary
and Hand Highlights. Teardown warning is unresolved, not a clean-runtime
claim. Physical webcam and normal interactive OBS UI were not tested.
No installation or publication.

## Shared plugin settings (2026-11-25)

Added a native Settings → Plugins → LLL.sight tab to the validated build
when Qt6 Widgets is available (SIGHT_SETTINGS_PAGE=OFF disables it).
Uses the identical v1 widget convention from Sound e6add08; no dependency
on Sound or Aftermarket. Separate plugin-owned preferences for model
and runtime browsing roots, resource links from existing model guides,
no change to auto-discovery, selected models, or active pipelines.
Existing valid model-folder preference remains ahead of the global
browse root for ONNX and MediaPipe property paths that already implement
that behavior. RED absent bridge; GREEN 31/31 focused unit, release
safety, shared settings and real libobs picker tests. Actual isolated OBS
32.2.0 Fluffy Dark shows both independently loaded Sight and Sound tabs
under a single Plugins category. Full inference suite not rerun. Current
installed Sight includes native Live2D, absent from this public build;
do not replace it with the reduced candidate. No push or local plugin
replacement.

## Live2D development and publication boundary (2026-11-25)

Agreed to retain the existing native Live2D integration source and local
functionality, with official user-acquired SDK outside Git and the default
preview build excluding Cubism. Added docs/live2d-native.md, README and
release-checklist clarification, official SDK acquisition/publication
links in the Sight settings tab. Live2D's official terms require separate
review for expandable avatar applications; an open-source adapter or
external SDK does not establish release permission. Top-level Sight
license and full source-origin review remain open.

Checked reachable Git object paths and exact blob IDs of local Core library,
Core header and Haru sample manifest; none found. This is a targeted check,
not a complete provenance audit. Fresh separate Release build with the
existing official Native SDK 5 R5 and Core 6.0.1, Qt settings, RTMW and
optional system dependencies: 5/5 focused CTests passed (native OBS
Live2D render with local Haru sample, animation, intake, shared settings,
actual libobs picker defaults). Disposable install stage contained no
Cubism-named files or .moc3/.model3.json/.motion3.json assets. Default
build cache and installed Sight binary untouched: installed development
version includes newer OCR functionality absent from this curated checkout.
No private development history imported, no SDK/weights added, no push or
publication. Full combined inference suite not rerun.

## Integrated vision release candidate (2026-11-26)

Ported the maintained cutout, backend diagnostics, shared motion, semantic
regions, local OCR and Value Router changes while preserving the ten-source
curated registration boundary. Full configured 115-case Linux suite:
114 passed initially, including RTMW GPU, real six-mode tracking, OCR
routing/editor and all cutout/flow model tests. The VRM face easing smoke
failed an arbitrary first-frame pixel-count ratio despite actual continued
motion and correct hold/return. The corrected test checks continued change
and retains hold and return checks; real OBS rerun passed. This is combined
qualification of an unchanged module and rebuilt test, not a single green
115-case rerun. Release safety tests and technical install passed.
Default stage: 18 files, no test-only MediaPipe library or untracked data
canary; explicit ABI-verified local MediaPipe staging remains opt-in.

Nine pre-integration reachable commits and 64 pending files were scanned
for common private-key/API-key patterns and developer absolute paths, with
no matches. This is a targeted scan, not exhaustive security or legal
clearance. The two binary blobs are the pinned ONNX Runtime ELF and a
compressed OCR fixture; libfacedetection includes embedded CNN arrays.
Verified EnTT v3.16.0 header against upstream and restored its MIT notice.
The original ONNX Runtime v1.17.1 upstream archive could not be fetched
(HTTP 404); exact origin remains a release gate. Original plugin license was subsequently selected as GPL-3.0-only;
source provenance, clean-machine qualification and experimental feature
promotion remain open. See [audit receipt](docs/qualification/curated-release-audit-20261126.json).
No visibility change or publication.

## Optional native diffusion integration (2026-11-26)

Imported only maintained native generator/live-filter source, related unit
and integration tests, shaders, and benchmark receipt from development.
Updated the independent stable-diffusion.cpp gitlink to the verified
public upstream revision 532d2c1; no private history or model assets copied.
Both options default off; the curated tracking/vision registration remains
unchanged when they are disabled. Native diffusion requires OpenCV.
Configured and rebuilt with the existing locally qualified CUDA 12.9 SM75
engine, CPU ONNX runtime and the curated vision build. All 20 selected
CTest cases passed, including all 14 native diffusion cases, actual CUDA
motion/temporal inference, live Q8/default restoration and recursive export,
plus privacy, VRM, portrait, cutout, OCR and unified tracking checks.
Optional technical stage: 25 files / 146109348 bytes, no MediaPipe test
runtime or separately acquired model weights. Not a clean-machine source
build of SD.cpp or redistribution approval. The older unvalidated legacy
build and native neural-rendering worker are not promoted; neural model
provenance must be resolved separately. See docs/native-diffusion.md.

## Original-code licensing

The project owner selected GPL-3.0-only. The full license and scope notice
are included in source and local staged packages. Existing third-party
licenses are unchanged; this does not clear dependency or model distribution.

## Dependency and source-preview qualification (2026-11-26)

- All 16 retained ONNX Runtime 1.17.1 files match the pinned independent
  archive byte-for-byte; publisher original archive unavailable. Embedded
  libfacedetection weights match upstream after trailing-whitespace
  normalization, with equivalent explicit result cap and stride. Retain
  the original BSD notices and reviewed vendor files. Actual official
  MediaPipe 1.2.3 wheel and ELF match both recorded hashes; verified local
  extraction helper rejects bad inputs and existing outputs. Default
  package excludes this runtime. See dependency-provenance receipt.
- Optional neural rendering now includes only Sight's own integration,
  worker and CUDA source, with the original MIT reference notice. Both
  external graph pins and MIT notices were verified. No external graph,
  checkpoint, proprietary binaries or extraction scripts copied. Actual
  curated combined CUDA/depth/temporal test passed. Of 11 integration
  cases, 10 passed initially; custom-draw frame locking exceeded its
  startup test deadline during concurrent compilation. Corrected deadline
  and isolated rerun passed with old/new scene MAE 3.73/108.31. Stage 38
  files, no model assets or test-only MediaPipe library. External checkpoint
  rights and portability remain unapproved.
- Fresh clone plus explicit source-only pending changes, independent build
  directory and isolated home, no local model flags, 44/44 tests passed
  after moving the pure OCR output test outside the optional Tesseract
  condition. Default model-free package stage 17 files. Host lacks system
  Tesseract headers; real OCR remains separately qualified in the expanded
  build. New Linux pinned-OBS source qualification workflow publishes no
  artifacts; it has not run on hosted infrastructure. No claim of second
  machine, Windows, macOS or high-resolution webcam certification.
- Receipt: docs/qualification/source-readiness-20261126.json. Previous
  statements excluding the neural worker are historical and superseded.

## CUDA staging safeguard

The curated 1.30.0 local split-SDK GPU build passed Longpipe XS matte and
flow CUDA sessions, shared matte ABI and real moving/restored OBS pixels.
It now cannot be staged with the older SDK notices: CMake rejects mixed
header/library roots before any install write. The red/green test and all
five release-safety cases passed; the actual split CUDA install was rejected
and the ordinary optional stage still passes. A matched portable GPU
SDK/runtime distribution remains a separate qualification task.

## Native and matched CUDA qualification follow-up

Hosted Linux qualification at c820a2e passed both OBS 32.2.0 and 33.0.3
(44/44 each), with 17-file package layout, exports and archive verification.
Native baseline port now shares the maintained source list, uses verified
native ONNX SDKs, and blocks Linux-only MediaPipe ABI loading on other hosts.
Local Linux native baseline: four tests, including actual Unicode-path
inference and VRM parsing, passed. Extended Linux model-free gate: 46/46;
Windows/macOS runners must still establish their own qualification. Native
optional OCR, dense flow, Qt settings, tracking SDKs, diffusion, Live2D and
neural worker are not enabled in this initial native baseline.

Publisher NuGet ONNX Runtime GPU Linux 1.30.0 acquired with matching headers,
notices and CUDA provider; 21 output files verified, including loader/linker
names for the same library. Actual staged CUDA-only MatMul passed with CPU
fallback disabled and separately supplied CUDA 13 libraries. Stage content
verification passed (19 files). No NVIDIA binaries or models bundled. The
current host requires explicit CUDA runtime library directories. No claim of
portable GPU binary release or Windows/macOS GPU qualification. Public CI
binary uploads remain disabled.

## Lowercase plugin branding (2026-11-27)

Visible plugin/module, source/filter, settings tab and OCR dialog
branding and current documentation use lll.sight. Existing source
IDs, plugin filename, configuration/model paths, setting keys and
runtime contracts are unchanged. Actual main-branch Linux validated
module registry: nine Sight types and module name passed lowercase
check (standalone tests/verify-display-names.cpp). Optional build
labels updated in source; not all optional binaries rebuilt here.
No installation or push in this pass.

## Clean-history source convergence (2026-11-27)

The maintained source repository is intended to carry the useful
development implementation, not an intentionally reduced edition.
Transfer selected tracked source and tests without importing the
old repository's commit graph, assets, local configuration or SDKs.

- Spatial Motion now recycles CPU staging frames and grayscale buffers.
  Padded-stride ownership/reuse, dense motion, stabilizer and actual
  isolated libobs motion-render tests passed. The render test reported
  392 flow samples, endpoint error 0.0212124, and stabilization MAE
  24.0785 -> 9.91514 on its synthetic fixture.
- Native Preprocessors now registers with OpenCV on Linux, including
  conventional image transforms and Depth Anything V2, TEED, PiDiNet,
  HED and scribble modes. Uses existing public ONNX session implementation.
  Default C++ and opt-in offline Rust paths both passed real model and
  libobs render tests using separately acquired local checkpoints.
  Expected HED/PiDiNet/TEED reference hashes matched in both builds.
  Missing-model tests verify passthrough without fabricated results.
- Default isolated model-free suite 54/54; optional Rust build has an
  additional ABI test. Native interface mutation tests, offline Cargo
  tests, and technical staged install checks passed; no weights staged.
  New required cases enforced by existing Linux CI report validator.
- No Windows/macOS preprocessor build qualification, production camera
  benchmark, redistribution approval, remote CI, installation or push
  in this pass. Legacy individual tracking types and standalone Touch
  Field remain distinct from the consolidated tracking/hypershader
  workflows; compatibility and newer dev-side changes still need review.

### Final development handoff (2026-11-27)

Imported the last completed development change (non-waiting Portrait
Sketch handoffs) as source only. The sketch filter and enhancement
processor match the final development versions byte-for-byte. The
contention regression failed before the change, then passed; actual
320x180 OBS / 256-detail AnimeGAN rendering reached six completed
frames with eight capacity growth requests at warm-up and eight at
completion. Isolated Linux C++ model-free suite: 55/55 passed; the
handoff regression is now required by CI.

Use this clean-history repository's main as the primary development
checkout. The historical checkout is preserved independently, not
merged or rewritten. Do not reintroduce obsolete standalone tracking
filters or Touch Field; keep unified tracking and hypershader.
Retain public portable runtime/path discovery and packaging rather
than overwriting with older Linux-only development code. The older
unverified comprehensive build's latent-engine/style-transfer
implementation still differs; it was not part of the final verified
Portrait Sketch changes. Native platform and optional GPU package
qualification are separate from this verified Linux handoff. No
installation or push in this pass.

## CUDA/OpenGL texture interoperability (2026-11-27)

Independently implemented the useful GPU texture-handoff mechanism
identified in OBS RTX SuperResolution without its Maxine models.
Optional real Portrait Sketch path uses the existing ONNX model, native
CUDA driver API, persistent GL registrations, non-waiting capture fence
polling, worker-owned stream/device buffers and reusable GPU I/O
binding. Image normalization/padding and output repacking use CUDA
kernels. No application-side host pixel readback in GPU mode. Explicit
CUDA request fails closed; standard portable staged path retained.

Actual NVIDIA hardware/staged module passed six GPU uploads with two
registrations, zero readbacks/failures, maximum handoff 453 us; resize
produced nine uploads/four registrations while retaining one model
load. Live staged/GPU switch passed, RGB max error 1/255 and mean
0.0000115741. Separate full-model feasibility probe median 15.17 ms
warm, CPU reference max error 1/255; CPU graph nodes were shape-only
(max 32 byte activations/outputs). Driver mapping may still synchronize.
Normal CPU suite 55/55 and technical GPU package staging passed.
Qualification helper and documentation in tools/verify-cuda-texture.sh
and docs/cuda-texture-interop.md. No Maxine dependency, model change,
installation or push. Other effects/platforms and contention/device
loss remain unqualified.

## Subject Cutout reusable frame exchange (2026-11-27)

Extended the texture-inference optimization work to the existing matte
pipeline without replacing its CPU RGB/matte ABI, history, motion or
Longpipe flow. Persistent pixel workspaces, fused normalization/resize,
non-waiting render handoffs, upload outside publication mutex, generation
checks, optional identical-size ordinary-source draw reuse (off by
default). Actual CPU U2Net buffer regression passed. CUDA U2NetP, MODNet,
Longpipe XS all passed eight-frame reuse and byte-identical shared matte
snapshots against previous build (512x512 portrait, ABI 320x320).
Six/eight/eight counted capacity growth requests stable after warm-up.
Opt-in Longpipe flow run: 36 completions, 35 source draws avoided,
ten stable capacity growth requests, motion/restore/toggle/ABI passed.
Downscaled reuse was rejected after measurable U2NetP matte deviation.
All 56 model-free tests passed; new contention regression required by CI.
No claim of GPU-resident Cutout, full allocation-free operation, or
measured end-to-end speedup. Depth and Preprocessors still pending.
No install or push.

## Depth Camera reusable frame exchange (2026-11-28)

Reusable capture/RGB/depth/history/upload buffers; non-waiting render
handoffs and deferred geometry invalidation; generation-tagged textures,
smoothing outside the control mutex. CPU and actual CUDA Depth Anything
V2 tests passed: eight initial growth requests stable across eight
completions, edge change to 336 stable at sixteen, one model load total,
source resize immediate passthrough then recovery. CUDA shared depth
snapshot range/metadata/known sequence/ABI/disable/expiry/recovery
passed. 57 model-free tests passed. Original normalization and history
algorithm retained. Host staging and CPU depth ABI retained; no new
GPU-resident depth inference or end-to-end performance claim.
No install or push.

## Preprocessors reusable frame exchange (2026-11-28)

Non-waiting input/output exchange, graphics-owned upload vector swapped
from publication slot without extra full-frame copy, generation/age
checks, worker-owned shared OpenCV and gray storage, persistent
transactional TEED/PiDiNet/HED output buffers. Actual CPU and CUDA OBS
tests passed four native modes and four neural modes, safe/scribble
and mode changes. Stable counted pixel capacity per mode after warm-up,
78 CPU/81 CUDA uploads. Repeated output exact except CUDA Depth Anything
(max 1/255; final total absolute error 27 over 245760 bytes); narrowly
bounded CUDA depth tolerance in the reuse test. New stats ABI documented
and checked, 57/57 model-free cases passed, including missing-model
passthrough. Host staging remains, no GPU-native I/O binding or measured
end-to-end speedup. No install or push.

## Depth Anything CUDA device tensor I/O (2026-11-28)

Optional Linux CUDA build with embedded PTX, reusable device tensors,
pinned RGB input, GPU normalization/reduction/quantization, bounded
byte-map download; shared by Depth Camera and Depth Anything
Preprocessors. Final actual model benchmark on RTX 2070 SUPER:
252x140 6.725->5.417 ms, 336x196 9.905->7.787 ms,
518x294 17.525->16.851 ms medians; max difference 1/255.
Boundary payload 3N + N+4 bytes instead of nominal 16N (not physical
PCIe instrumentation). Reuse/resize/reload/CPU conflict tested.
Actual OBS device-mode depth and preprocessor output, history,
resize and snapshot lifecycle passed. Ordinary CPU regression
57/57. CPU capture, temporal and snapshot consumers retained; other
models and cross-platform builds not qualified. No install/push.

## HED CUDA multiscale tensor I/O (2026-11-28)

Optional CUDA-bound five-scale HED outputs and GPU interpolation,
averaging, sigmoid and safe-step quantization. Existing model,
persistent buffers, pinned compact RGB input, worker-owned CUDA
stream and embedded PTX. Actual same-provider benchmark on RTX 2070
SUPER: 192x128 4.200->3.350 ms, 320x192 9.177->8.367 ms,
512x320 16.453->15.051 ms. Soft and safe maps byte-identical at all
three sizes; logical model-boundary payload about 77% smaller.
Reuse, resize, reload, invalid input and CPU/device conflict passed.
Forced-device OBS Preprocessors HED rendering and mode lifecycle
passed; ordinary CPU suite 57/57 and original HED model parity
passed. Host capture, CPU scribble NMS and final upload remain.
TEED, PiDiNet and Cutout tensor I/O are still pending. No install/push.

## TEED and PiDiNet CUDA tensor I/O (2026-11-28)

Shared native CUDA device I/O adapter and kernels for four-map
TEED logit fusion and single-map PiDiNet probability quantization.
Pinned RGB/BGR byte inputs, reusable bound tensors, embedded PTX,
compact edge output. Both actual models matched their previous CUDA
soft/safe maps byte for byte across three resolutions in two runs.
TEED first medians 0.902->0.646, 1.870->1.498, 5.388->3.566 ms;
second run confirmed latency improvements. PiDiNet timings mixed:
first 3.274->3.549, 7.007->7.612, 19.406->19.401 ms;
second 3.809->3.239, 7.525->7.541, 18.788->17.584.
TEED device I/O defaults on in enabled CUDA builds; PiDiNet remains
explicit opt-in. Logical model-boundary payload about 86%/75%
smaller respectively, not physical PCIe instrumentation.
Actual forced-device OBS safe/scribble/mode lifecycle passed,
57/57 CPU model-free tests and original model hashes passed.
No model changes or additional runtime. Host capture and final
upload remain; Cutout tensor I/O, Rust-enabled CUDA parity, other
platforms and extended contention still pending. No install/push.

## Subject Cutout CUDA matte tensor I/O (2026-11-28)

Optional native device adapter for U2Net, MODNet and Longpipe with
GPU resize/normalization and alpha quantization, persistent bound
tensors and pinned compact RGB input. Longpipe retains exact CPU
canvas for flow. Explicit SIGHT_CUTOUT_CUDA_IO=device required;
original host path remains default. Actual RTX 2070 SUPER comparison
of U2NetP, MODNet FP32 and Longpipe XS at three source sizes produced
nine byte-identical mattes. 320x180 medians 16.623->13.469,
12.019->9.183, 2.471->2.255 ms respectively. Three registered hardware
model CTests passed on repeat. Actual OBS portrait snapshots matched
earlier implementation byte-for-byte, all three shared matte ABIs
and reuse passed; Longpipe flow motion/off/on/restored and 36 frames
passed. CPU suite 57/57. Logical payload 4N+4 vs 16M, source/model
geometry dependent. Host capture/history/flow/ABI/final upload
remain; broader model variants and sustained GPU contention not
qualified. No install or push.

## Concurrent CUDA qualification and Sketch overlap (2026-11-28)

Added manual six-source real-display OBS hardware contention test
for Sketch, Depth, U2NetP, HED, TEED and PiDiNet, with host/device
comparisons and optional measured Sketch throughput acceptance.
Found a half-rate Sketch GPU fence scheduling limit; prefetch one
GL texture after unmapping the previous capture, overlapping the
single worker without an extra inference queue. Six-second red
90 -> green 179 Sketch uploads, zero scheduled render deadline
misses. Extended 900 cycles/30 s passed: Sketch 898, depth 225
(default cadence four), Cutout 775, HED 802, TEED 801, PiDiNet 801;
median/p95/max six-source render cycle 10.145/13.101/15.438 ms,
zero deadline misses. Device-wide peak 3099 MiB (not plugin-only).
Original host path was faster for some model update rates under
contention; no universal GPU mode performance claim or default
policy change. Sketch resident/resize/switch hardware tests passed;
57/57 model-free suite. Synthetic independent sources, no live
capture/encode/stream or extended soak qualification. Shared CUDA
resource consolidation remains separate pending work. No install/push.

## Native resource reuse and optional diagnostics (2026-12-03)

Development checkpoints f0daa71 through 320e4c8 reduce redundant
depth uploads, receiver copies, native VRM geometry work, morph and
skinning work, tracking allocation churn and redundant overlay capture.
The optional Rust VRM path is qualified in the combined Rust-enabled
Linux build (17 focused CTests); the C++ baseline remains default.
Nine-avatar paired CPU measurements and the separate two-lane
experiment are recorded in [VRM interoperability](docs/vrm-interoperability.md).
The latter remains benchmark-only. No models or avatar files are
redistributed.

Real static face, body, hand and holistic tracking produced 738
captures with 16 render-side capacity growths (four per instance).
Ten focused tracking tests passed after buffer rotation; another ten
passed after shared capture, including 15 shared captures at each of
512 and 256 inference edges. The 512 path stages directly and the 256
path resamples. See [signal verification](tests/README-signals.md).
Aftermarket's subsequent isolated multi-module dashboard test read real
Sight counters and observed 478 face landmarks alongside Renderloom,
HyperShaderFX and EmuLensFX. This qualifies the read-only counter
interface, not GPU timings or streaming load.

The production parallel VRM path, GPU skinning, real-webcam motion
qualification, arbitrary upstream shader equivalence, physical GPU
timing and full changed-tree cross-platform regression remain open.
The real complex avatar rendered colored pixels but its motion-signal
regression did not pass; do not infer real-avatar motion acceptance
from generated-fixture parity. No active OBS installation or binary
release is included.

## Native CI portability repairs (2026-12-04)

At public revision 8ee0c81, the Linux source workflow and both Linux
shared-matrix jobs passed; both Windows jobs failed in the generated
CMake API-version test before native compilation, and all four macOS
jobs (Intel/Apple Silicon, OBS 32.2/33.0) failed compiling VRM coverage
because the milliseconds representation differed from long.
See [shared matrix run](https://github.com/myrqyry/live-latent-lab.sight/actions/runs/47340155413).

The test script now emits forward-slash paths via pathlib, with a
Windows-shaped path regression that failed before the correction.
VRM compares same-typed chrono durations before converting to a count,
preserving zero clamping, positive ages and future timestamp handling.
The mixed-representation compiler failure was reproduced locally with
a long-long duration; the corrected expression compiles with GCC and
Clang. The actual module and VRM coverage test rebuilt and passed.

Local qualification: all five Python CI contract tests passed with
optimization enabled; all 57 required CTest names passed in the
configured Linux build after building all 50 referenced executable
targets (the initial selection omitted 11 missing executables).
The repository's JUnit report validator passed without removing any
required tests. This is the required selection from an expanded local
configuration, not a fresh model-free installation or a 126-test full
suite. Native Windows/macOS reruns are still required to establish that
the original CI jobs now pass and reveal any later blockers. No public
binary publication, dependency redistribution clearance or installation
is implied.

## Vision foundations convergence (2026-12-05)

Ported three self-contained changes from the historical development line
onto the curated public source tree, based on main 53adec7. No old
registration types, private commit history, model assets, CUDA runtimes,
or development-only packaging were imported.

- Subject motion: exact native-grid identity sampling and row-wise
  source coordinates for bounded sampling. The independent reference
  verifies odd dimensions, one-pixel axes and nonuniform RGB.
- LiteRT: evict cached sessions before native allocations, with a
  256 MiB aggregate model-file-size proxy and the existing session-count
  cap. A single oversized model can still execute alone; this is not a
  hard GPU memory cap. The real GPU test exercises cache eviction,
  recompilation, output equality and single oversized model admission.
- Longpipe CPU matte warp: worker-owned sampling scratch, bounded
  previous/current canvas storage and a single module-wide helper-team
  lease. Competing workers remain serial; small frames and aliased
  history remain serial. At most three helper threads per team.
  No change to public CUDA tensor I/O or ONNX session loading.

The four focused motion/LiteRT/RTMW/Unified Tracking CTests passed.
The flow regression failed to compile against the old implementation
and passed after importing the new APIs. It verifies 72 scalar-reference
parity cases, canvas order and reset, 96 concurrent calls, contention,
retirement, alias and small-job behavior. The same flow test passed
ASan+UBSan on Linux. Actual isolated OBS CPU Longpipe XS inference
verified stationary stabilization, two motion flow runs, retention
off/on/restored and shared matte output. The mismatched graph correctly
fell back to ordinary stabilization.

Final required Linux CTest selection 57/57, verified by the repository
JUnit gate; five CI contract tests passed. This is not a full expanded
126-case suite, new GPU tensor-I/O qualification, hosted cross-platform
acceptance or redistribution approval. Public CUDA device paths remain
unchanged. The newer CUDA warp sidecar and shared resident input,
RF-DETR, diagnostics and shared GPU resource-lifetime work require
separate integration. No installation, model downloads or binary release.

### Compact matte and inference diagnostics (2026-12-05)

The public Cutout worker already recycled frame, mask, raw and compact
vectors with allocation counters. Kept that architecture and ported
only worker-owned compact matte coordinate caching. The red/green
flow test adds 33 exact reference cases and axis reuse; real isolated
Longpipe XS rendering retained shared matte and motion restoration
(flow runs=2). No change to CUDA-bound tensor paths.

Portrait Sketch, Depth, Cutout and Unified Tracking now provide
sight_inference_status_v1, a read-only OBS procedure with phase,
backend, health, error, successes, failures and last_ms. It copies
the existing mutex-protected worker status, without querying device
resources or launching inference. The health observation distinguishes
waiting, recent, quiet, error, running and slow; slow denotes work
outstanding for at least five seconds, not proven failure. Generation
changes reset counters and reject stale work; depth geometry changes
also reset health. GPU Sketch preparation is not counted as inference.
CUDA texture execution is instrumented but not qualified in this build.

Verification: new health unit cases failed to compile before the
implementation and passed afterward. Actual Unified Tracking inference
and off transition exercised the procedure. Separate backend status
smoke verified unselected, failed, loaded/waiting, and off states,
including procedure availability on Sketch and Cutout. Sketch, Cutout
and depth resize smoke passed. The first six-case selection lacked a
built backend-status executable; rebuilding and extending that test
passed. The final required Linux selection passed 57/57 and all five
CI contract tests passed. Expanded full suite, native hosted matrix,
CUDA texture runtime and external Aftermarket consumption remain
unverified in this port. No model assets, installation or publication.

### RTMW GPU initialization admission and recovery (2026-12-05)

Ported the development line's Linux-only initialization guard and
shared Sight/Sound GPU initialization lease protocol for the optional
RTMW LiteRT backend. The worker obtains the nonblocking shared lease
before cold initialization and persists a per-model/detector identity
marker under OBS's module configuration directory. Interrupted loads
are blocked until explicitly retried under the same locked inode.
Ordinary completion clears the marker without unlinking the lock file.
A busy or unavailable shared lease is reported as a load failure; no
silent CPU backend substitution is introduced.

Unified Tracking exposes mqr_inference_recovery_v1 for optional control
clients. A retry must match the current revision, and interrupted
initialization additionally requires explicit confirmation. Requests
queue worker-side loading, not GPU work on the calling thread. This is
not a new recovery UI. Linux smoke tests use an isolated module config
root by default. The portable baseline, native diffusion and other
CUDA engines are not changed by this port.

Real RTMW EfficientDet and YOLOX tests passed: busy admission, live
marker ownership, simulated interrupted process, wrong identity and
locked retry rejection, exact recovery, and actual subsequent pose
inference. Unified Tracking OBS smoke verified blocked, stale and
unconfirmed rejection, accepted retry, resumed 133-landmark output,
and marker clearance. LiteRT persistent GPU plus four RTMW receiver/
router OBS tests passed. Required Linux tests 57/57, CI contracts 5/5.
Actual GPU driver crash, simultaneous Sound initialization, hosted
native matrix and external recovery-client consumption remain
unqualified. No installation or public synchronization in this pass.

### Shared CPU snapshot source identity (2026-12-05)

Adapted the development source-lifetime protection to the public
Depth and Cutout workers without importing the newer staged-capture,
content-revision or GPU texture ABI stack. A producer retains a libobs
weak reference to its capture target; shared CPU depth, matte and
motion reads check the current target identity, source dimensions,
generation and existing freshness rules. Equal-size replacement is
not treated as an unchanged input. The graphics thread defers a
binding change if either handoff mutex is busy. Accepted changes
invalidate previous results, rearm capture, reset generation-scoped
health and prevent temporal history from crossing sources. The
existing snapshot structures and procedure signatures are unchanged.

The real libobs handoff tests exercised equal-size replacement,
contention on both mutexes, invalidation and generation advancement.
All 12 configured Depth/Cutout/subject-treatment render regressions
passed. Explicit real Depth and Longpipe XS OBS snapshot tests
detached, rebound to a separate equal-size source, rejected the
previous snapshot before rendering, produced fresh output and then
repeated the protection on returning to the original source. Depth
also passed its ABI, freshness, disabled-source and known-sequence
checks. The previous smoke isolation change initially caused 11
model-picker fixture failures; corrected the isolated config root
to preserve the expected plugin_config layout and reran all 12.
Required Linux selection 57/57; CI contracts 5/5.

This is CPU snapshot lifetime protection, not the new GPU lease ABI,
content-revision sharing or a cross-plugin consumer qualification.
Those require separate integration. No installation, push or model
assets added.

### Shared GPU depth and matte maps (2026-12-05)

Ported the development C ABI v1/v2 declarations and bounded
SharedGpuMap owner into the public producers. Kept the current
capture pipeline and weak source-identity checks, without importing
the development content-revision or stage-ticket architecture.
Eligible direct analysis-mode producers provide demand-driven
R8 textures; U2Net is the only qualified matte family. CPU ABI
unchanged. No CUDA model dependencies or runtimes added.

The new real OBS probe failed before the provider implementation
and passed with both actual models. It checks cold no-upload,
invalid ABI/age, missing graphics ownership, eight tokenized readers,
capacity refusal, exclusive-v1/v2 exclusion, duplicate-release
isolation, disable rejection, exact CPU/texture bytes, unchanged
pixels under lease, no acquisition upload, release and idle reclaim.
Both model-backed cases are registered with CTest. Final 70/70
selected CTests passed, including all 57 required names and both
lease tests; five CI contracts passed. See docs/shared-gpu-map-v2.md.
Qualification used CPU ONNX and software OpenGL; external consumer,
hardware graphics, CUDA execution and hosted platforms still need
separate evidence. No installation or push.

### Renderloom revisions for Preprocessors (2026-12-05)

Ported the optional revision client and certified input reuse to the
current public Preprocessors worker without replacing its recycled
synchronous capture or Rust/ONNX backend paths. Direct source and settled
filter certificates carry weak identity, settings generation, dimensions
and revision through capture, worker result and upload. Unknown or
changed content resumes live processing. Revalidate before and after
capture and before reuse; expired pending results cannot prevent fresh
capture. Existing native stats gained exact_reuses, and the manifest,
procedure declaration and callback order are synchronized.

Red test on unchanged fixture: 166 extra captures and completed jobs
over the measured interval. Green: zero extra captures or completions,
identical pixels, changed input refresh, unavailable-certificate
fallback. Actual locally built Renderloom module (SHA-256
49b24fdee95d25a2a6cef168ff2683d7474e868e3d3b9a8c2b93285a26f1ed67)
loaded upstream of native luminance and real HED preprocessing.
Both pipelines settled, matched direct output (within one channel
value), then had zero additional Renderloom draws, captures or
processing jobs during the stable interval; fallback and recovery passed.

Four exact-revision CTests are registered, two optional Renderloom
pairings and two direct-source cases (HED requires local weights).
Final 63/63 selected CTests include all 57 required names and the
four revision cases. Five CI contracts and the native ABI check pass.
The initial expanded regression caught callback output ordering drift;
corrected it and reran the selection. CPU ONNX/software OpenGL only.
Sketch producer certificates, depth/matte revision metadata, CUDA,
hardware graphics and hosted platforms need separate qualification.
No installation, model assets, or publication.

### Certified Portrait Sketch reuse and settled downstream revisions (2026-12-05)

Ported opt-in exact_static_sketch for the staged Sketch path. Direct
cooperating opaque SDR source certificates are carried through the
capture, worker, publication and texture. A settled Sketch can publish
the Renderloom filter revision contract to adjacent consumers; pending
work, unavailable input certificate, geometry or settings changes,
disabled or detached filter and unsupported graphics scopes refuse
certification. Ordinary live processing remains the default. The
resident CUDA texture path retains its original fenced processing
and is deliberately not certified by this change.

The red test completed 62 extra captures/inferences for unchanged
input; after the port the same stable interval had zero extra
captures/inferences and identical pixels. Actual local Sketch/HED
models and the real Renderloom module passed direct and three-stage
chains, with no redundant Sketch draws, Renderloom draws, HED
captures or inference completions during the settled interval.
Changed content, lost certificates, disable, unknown intermediate
filter, settings change and recovery passed. The first chain test
had an independently rendering OBS output source and sampled a
pre-settlement image; removed the competing fixture render and
sampled settled output before comparison.

Final 75/75 unique selected CTests passed in 82.18 seconds, including
all 57 required names, ordinary Sketch regression, the four prior
preprocessor revision cases and all three new Sketch exact/chain
cases. Five CI contracts passed. CPU ONNX and software OpenGL only;
native CUDA texture certification, other producers and hosted
platforms remain outstanding. No installation or publication.

### Certified Depth Camera visual reuse and capture evidence (2026-12-05)

Ported opt-in exact_static_depth to the public synchronous staged
capture path. Only unsmoothed, directly attached, cooperating SDR
inputs qualify. Visual modes can reuse a completed matching texture
beyond ordinary freshness while the certificate remains valid.
The original-source/share-depth mode continues capturing and
publishing genuine inference results, with no timestamp extension
or artificial sequence advancement. Geometry, generation, target
identity, policy and certificate changes invalidate reuse; smoothing
retains ordinary repeated inference. Existing GPU map leases and
CPU snapshot layouts remain unchanged.

The new source-local sight_depth_timed_v1 and sight_depth_content_v1
procedures extend CPU snapshot reads with real capture time and OBS
video-frame time; the latter also carries the captured certificate's
generation, revision and binding, or zero fields for uncertified
results. This describes the captured input, not a claim that the
current live input is still unchanged. The opt-in setting is off by
default. No GPU lease content-revision ABI has been added here.

Real Depth Anything V2 red test measured 66 extra completions and
65 captures during the stable interval; green measured zero of
both with identical output. Switching to analysis mode rejected the
expired visual result, then produced fresh shared maps. Certificate
withdrawal, regain, content change/restoration, smoothing and
unsmoothed recovery passed. The final test also verified that actual
capture time, video-frame time and sequence advance with analysis
mode even for identical certified content.

Final 67/67 selected CTests passed in 38.46 seconds, including the
57 required names, existing depth rendering, shared GPU map lease,
and the new sight_depth_exact_obs test. Five CI contracts passed.
CPU ONNX/software OpenGL only; hardware CUDA and GPU-lease revision
metadata remain unqualified. No installation or publication.

### Certified Cutout matte reuse and reader-demand recovery (2026-12-05)

Ported opt-in exact_static_matte to public's staged capture and
existing recycled worker storage. Only direct cooperating opaque SDR
inputs, loaded U2Net models and zero temporal stabilization qualify.
Certificate tags follow the captured input, worker publication and
uploaded matte; geometry, source identity, model generation and
policy changes invalidate reuse. Original source/share matte mode
always captures. Valid matte or motion reads, including expired
snapshot requests, sustain live capture for five seconds after the
last request; no timestamp refresh without inference. MODNet and
Longpipe retain their ordinary processing. The original snapshot and
GPU lease structures are unchanged.

Added sight_matte_read_timed_v1 with monotonic capture_ns, nonzero
producer stream_id and inference generation for the returned snapshot.
The existing freshness and known-sequence contracts are preserved.
The buffer stats procedure includes exact_reuses.

Real U2Net red test measured 13 extra captures and completions for
unchanged input; green measured zero, with identical visual pixels.
Changed input refresh, expired matte reader recovery, advancing real
sequence/capture time, stable stream/generation, demand expiry,
motion-only wakeup, continuous analysis mode and visual reuse
restoration passed. Certificate loss and smoothing resumed ordinary
inference. All 63 selected CTests passed in 48.10 seconds, including
57 required names, existing Cutout rendering and GPU map lease,
and new sight_cutout_exact_obs. Five CI contracts passed. Separate
real Longpipe XS moving/restored shared matte smoke passed, including
two flow runs. CPU ONNX and software OpenGL only; actual hardware
CUDA, MODNet runtime and native hosted matrix remain outstanding.
No installation, model assets or publication.

### Depth GPU timing, revision and source identity (2026-12-05)

Ported the development depth evidence procedures without changing
the public GPU v1/v2 lease ABI. Capture tags retain weak source
lifetime identity; timing and revision metadata are copied with
the prepared texture sequence. Exposed sight_depth_identity_v1,
sight_depth_gpu_timing_v1, sight_depth_gpu_content_v1 and
sight_depth_gpu_identity_v1. Wrong sequence, no graphics context
and no live pinned lease reject GPU queries. Uncertified maps remain
usable with zero identifiers; generation/policy changes withdraw
certification. This is historical capture evidence, not a current
source equivalence guarantee.

Red test failed against the original module's missing evidence
procedures. Green real-model depth exact fixture passed certified
and uncertified lease reads, wrong source, wrong sequence, released
lease, missing graphics context, two simultaneous readers and
same-sequence CPU/GPU timing and revision parity. Final 68/68
selected CTests passed in 42.52 seconds, including all 57 required
names and both existing GPU map lease cases. Five CI contracts
passed. CPU ONNX/software OpenGL; hardware CUDA/native graphics,
Spatial Motion endpoint provenance and cross-filter consumer
qualification remain outstanding. No installation or publication.

### Spatial Motion endpoint provenance (2026-12-05)

Ported the development timed/content/identity flow procedures.
Carry actual capture timestamps, OBS video-frame times, revision
and weak source lifetimes across staged capture, worker pairing
and publication. Preserve estimator and snapshot ABI. A direct
cooperating SDR source or one directly attached analysis-only depth
filter may certify endpoints. Depth's analysis-path policy changes
with its view; the probe uses a nonwaiting input lock. Unknown links
remain uncertified. Target and parent lifetime changes discard
staged/history data and reject stale published flow even at equal
dimensions. The metadata describes capture endpoints, not live
source equivalence.

The missing-procedure red test failed before implementation. Green
real Depth Anything V2 + DIS chain verified unchanged endpoints,
revision transition on a five-pixel translation, certificate
withdrawal/recovery, source identity and real ordered capture times
consistent with interval_seconds. Equal-size reparenting with the
same upstream depth filter rejects the old result and recovers
fresh endpoints. Wolfram independently checked the normalized
backward-displacement convention on an illustrative translation;
this is not estimator performance evidence. Final 68/68 selected
CTest cases passed in 50.27 seconds, including all 57 required
names, ordinary Spatial Motion, Depth GPU lease and new
sight_depth_motion_endpoints_obs. Five CI contracts passed.
CPU ONNX/software OpenGL; hardware graphics, downstream blending
consumer and hosted native matrix remain outstanding. No install
or push.

### RF-DETR Nano object tracking (2026-12-05)

Ported the optional RF-DETR Nano ONNX adapter into Unified Tracking's
Objects mode, reusing object IDs, confidence and maximum-count controls,
overlay, worker lifecycle and read-only object metadata. Existing
MediaPipe TFLite and RTMW modes remain on their original paths. The
qualified 384x384 RGB / 300-query / COCO-91 export requires an adjacent
.onnx.labels.txt sidecar, a compatible CUDA-enabled ONNX Runtime and
external NVIDIA libraries. No CPU-only fallback for RF-DETR. Model
assets and CUDA libraries are not bundled by this change.

Red adapter compile failed before the header existed. Actual CPU build
and OBS negative tests passed explicit CUDA refusal and empty outputs;
the 60-case selected regression (all 57 required names, six-mode
Unified Tracking, two refusal cases) and five CI contracts passed.
A fresh separate SDK-matched build used the repository's pinned
Microsoft ORT 1.30.0 publisher acquisition (21 verified files) and
external local CUDA 13 libraries. The first configure omitted explicit
LiteRT SDK/runtime paths; corrected from the existing CPU build.
All four RF-DETR cases passed in the separate build. Real native
dog/bicycle detection, normalized valid boxes, tracker confirmation,
confidence/count limits and invalid frame/label rejection passed.
Actual OBS reported bicycle 0.9478 and dog 0.9065, CUDA provider
(with possible CPU partitions), and stale results cleared after
invalid model selection. Final repeat median 14.0012 ms, p95
15.9151 ms over 20 timed native detector calls, not live OBS FPS.
Both refusal cases were repeated in the CPU build. Test configuration
is isolated and GPU cases explicitly set CUDA. See docs/rfdetr.md.

This qualifies actual Linux CUDA inference with software OpenGL,
not hardware graphics, general RF-DETR variants, sustained multi-model
performance, a packaged release or other native platforms.
No installation or push.

### Optional Longpipe XL native CUDA warp (2026-12-05)

Ported the independent worker-confined CUDA sidecar, CPU fallback,
two-slot allocation cap and later advisory VRAM growth guard.
Kept existing staged and CUDA tensor I/O code, build/runtime opt-in,
stationary path and model selection. The main module has no sidecar
DT_NEEDED dependency; stage checks require the sidecar only for
explicit builds and check its relative RUNPATH. The private warp
ABI is synchronous and output remains unchanged on refusal/fault.
No graph replay, resident session integration, audio scheduling or
cross-plugin GPU admission yet.

The missing-header red test failed before implementation. The final
CPU selection passed 66/66, including the 57 required names and
ordinary Cutout, RF-DETR refusal and missing-sidecar checks. Five
CI contracts passed. Real native warp tests passed all 72 exact
reference cases, VRAM denial and growth/reuse, two slots and
third-client recovery. The first system compute-sanitizer command
could not find its injection library; the explicit CUDA 12.9
compute-sanitizer passed with zero errors.

Initial CUDA OBS runs passed, but the staged loader check exposed
an external MLVC directory with a different ORT binary shadowing
the matched SDK. Created an NVIDIA-only dependency directory
without ORT, verified build and stage ORT resolution, then reran
all ten RF-DETR/warp cases successfully (including all six warp
cases). Native XL smoke in disabled/enabled/forced-denial modes
reported 0/2/0 CUDA warps, identical measured matte centroid
motion/restoration (0.481549, 0.544066, 0.48155) and passing shared
ABI/stabilization. The 23-file stage passed contents checking;
without external dependencies its ORT provider correctly reports
unresolved CUDA 13 libraries. Standalone ldd -r of that provider
reports Provider_GetHost, resolved during actual ORT loading;
the staged module successfully ran real XL inference and two
native warps with its own ORT and external NVIDIA-only paths.
Sidecar loader check had no unresolved dependencies/symbols.

Local Linux native CUDA and software OpenGL, not hardware OpenGL,
multi-plugin sustained contention, end-to-end performance gain or
general redistribution qualification. No installation or push.

### Longpipe packed CUDA transfer and graph replay (2026-12-05)

Ported size-aware staging and opt-in graph replay while retaining
the public v1 ABI, CPU fallback, two-slot cap and VRAM growth guard.
Device growth and graph instantiation use existing shared nonwaiting
GPU initialization admission; steady-state execution does not hold
that lease. Large requires a separate opt-in; XL remains direct.
Graph lifetime follows device/host addresses, geometry and retention.
Model-local replay status includes retired history contexts.

Red graph test against previous sidecar failed for missing stats
symbol. Green graph regression passed exact pixels/counts, changing
inputs, pressure denial/recovery, retention/geometry rebuild,
competitor-held lease replay and direct-stream fallback, and default
off. Final 64/64 CPU selection (all 57 required names) and five
CI contracts passed. Matched SDK GPU selection passed 14/14,
including RF-DETR, reference parity, graph test and six real
Longpipe cases. Large 640x400 measured 0/2/2 native warps and
0/0/2 graph replays for small-disabled/direct/graph, with the
same measured centroid motion/restoration; XL graph requests
correctly yield no replay. Both CUDA 12.9 Compute Sanitizer runs
reported zero errors. The 23-file technical stage passed; external
CUDA 13 dependencies remain required. This is not a new staged
runtime execution or general redistribution qualification.
CPU/ software OpenGL rendering with actual native CUDA inference
and warping; no new performance claims, resident session handoff,
Sound priority or cross-platform qualification. No install or push.

### PR #3 hosted qualification and warp review follow-up (2026-12-05)

The initial hosted Linux source/native jobs failed because both
source-lifetime handoff tests started libobs without an X display.
Reproduced both failures with DISPLAY and WAYLAND_DISPLAY unset;
run them under the existing Xvfb helper when available. The local
headless regression passed 59/59 (all 57 required cases, exact
preprocessor and missing warp backend), plus five CI contract tests.

The hosted Windows build reported nonstandard variable-length arrays
in the existing stack blur helper. Replaced them with standard C++
vectors, preserving indexing and arithmetic. The strict GCC
-Werror=vla header probe changed from six errors to success.
macOS Intel reported unavailable floating-point from_chars for its
deployment target. Both privacy zones and semantic thresholds now
use a shared finite locale-independent decimal parser. Tests cover
decimal/scientific forms, strict full consumption, malformed tokens,
overflow, underflow to zero and preservation of prior valid settings.
These changes are locally verified, not yet hosted-platform passes.
The separate macOS ARM shared-engine checkout authentication
failure has not been repaired in Sight.

The CUDA review's read-only RGB alias finding is not an algorithm
defect: equal storage is legitimate for identical endpoint pixels,
and the CPU reference supports it. Document that contract and test
textured shared RGB with nonzero displacement. Keep direct output
buffers at their high-water size and reduce only the active block
counts, avoid redundant graph clearing on simultaneous growth, and
document why host staging is outside the device VRAM budget and
pageable staging must remain eligible for later pinning recovery.
No ABI change or blanket rejection of read-only aliases.
Expanded parity covers 168 exact cases including shrinking XL
geometry and shared/distinct RGB. All ten native warp/OBS tests
passed against the isolated matched SDK; CUDA 12.9 Compute
Sanitizer reported zero errors. No merge or installed binary update
from this follow-up.

## VRM module completeness audit reconciliation (2026-12-10)

The supplied seven-file audit corresponds to this release-candidate
tree (including vrm_rust_abi.hpp), not the historical private checkout.
No explicit stub markers or fake timers in those project-owned files;
actual Rust FFI, loader, deformation and tracking implementations
present. No production change justified by the static inventory.
At 0325be4 the existing Rust-enabled build was current; both optional
Rust core switches ON. Eight focused native CTests passed (3.75 s):
asset, tracking, coverage, matrix/TRS interop, body, hands, native OBS
render, frame core ABI. Offline Rust tests 9/9, including 3 VRM tests;
cargo fmt check passed. Actual isolated OBS generated fixture reports
C++ surface 1/Rust 0 and large Rust surface 1/C++ 0, equal neutral pixel
hash 10281710841274207258; both signal-to-render and deformation motion
gates passed. Neutral reuse: 16 renders, no new deformation or vertex
flush, zoom triggers vertex flush. Fresh standalone C++-only asset
test under ASan/UBSan/LSan passed, including 0.x/1.0 load, malformed
cycle and missing file rejection, morph/skin math, workspace reuse.
This instruments C++ only, not Rust or libobs. No fresh complex private
avatar or live webcam motion qualification; earlier complex avatar
motion failure remains open. No fresh full suite, GPU skinning,
cross-platform build, installation, redistribution or push.

### Real-avatar expression probe follow-up

The local 62,197-vertex VRM 0.x (17 surfaces) reproduced the earlier
absolute-count smoke failure: 297 changed channels, 171 initial,
exact hold and neutral restoration. This is not the identical prior
65,646-vertex asset. The probe now compares first and animated frames
directly (minimum 32 channels and 10% of measured full motion), checks
every readback size, and retains the original stronger count gate for
generated mesh-reuse fixtures. Three independent runs each of the
62,197-vertex VRM 0.x and 19,028-vertex VRM 1.0 passed; 290–295 and
3472–3723 direct easing changes respectively. Existing native eight
CTest checks passed twice. No production motion code changed; precise
timing still belongs to the retargeting unit tests. Initial and later
gate errors now distinguish the failing stage and report frame counts.

A separate 40,537-vertex local VRM 0.x loads but renders white:
45450 opaque pixels, zero colored, RGB sum 34769250, clear corners.
Its referenced textures are valid 4096x4096 RGBA PNGs; the loader's
16,000,000 pixel limit silently skips these (16,777,216 pixels).
This is a distinct texture intake defect, not a motion failure.
No private models or names included; no install or push.

### Real-avatar 4K texture follow-up (2026-12-10)

Two local VRM 0.x rigs (7 surfaces/40,537 vertices and 17
surfaces/62,197 vertices, both 54 humanoid bones) parsed successfully.
The former rendered 45,450 opaque white pixels before the fix:
both referenced base-color images were 4096x4096, exceeding the
decimal 16,000,000-pixel conversion limit. Accept the standard
4096x4096 pixel budget (16,777,216) while retaining the existing
larger-image fallback. Generated original PNG/GLB fixtures reproduce
the missing 4K RGBA buffer and verify exact color/alpha and that
4097x4096 remains outside the budget. This is not a decoder memory
limit or a general texture-resizing implementation.

Rebuilt the module and focused targets; nine VRM/ABI CTests passed.
Real OBS after the fix: formerly white rig now renders 45,085 opaque
pixels, 41,223 colored, and passes coverage. Expression motion is
visible (99 changed channels, direct easing delta 99, exact neutral
return) but remains below the 200-channel motion gate, so overall
motion qualification is not claimed. The other complex rig passes
the full face smoke (293 changed channels, direct easing delta 291,
exact neutral return). These local rigs are not proven identical to
the historical 18-surface benchmark avatar. No live webcam, full
suite, install or publication. Parallel commit d742038 improved
motion measurement and failure diagnostics; this change does not
weaken that gate or modify the other session's test.

High-resolution expression qualification: the previously white
40,537-vertex rig passes three independent 1024x1536 OBS probes
(164843 colored pixels, 398 changed channels, direct easing 373–396,
exact hold/neutral restoration). New optional `--high-res` probe
preserves the original gates and default generated fixture resolution.
9/9 default focused CTests passed. The 512x768 motion gate remains
unmet for this particular subtle morph; no production motion code
changed. See docs/vrm-interoperability.md. No install/push.

## 2026-12-11 — Initialization guard lifecycle

Sight's GPL-3.0-only POSIX initialization guard remains the canonical
owner; no cross-license copying or Windows support is claimed. Repeated
begin calls previously overwrote an owned descriptor and could strand its
locked marker. The guard is now explicitly single-use; a local RAII
attempt closes every failed acquisition immediately, and transfers ownership
only after the pending byte is fsynced. Rejection of non-regular markers
does not modify their contents. The existing stable marker name, inode
retention, interrupted identity check and normal-return cleanup remain.
Process-crash recovery is tested, not filesystem/power-loss durability.

RED: the new model-free guard test failed on the second begin. GREEN:
real fork/exit, busy and blocked-guard lock release, exact retry, wrong
identity, inode preservation, ordinary cleanup, non-regular marker and
identity-change cases passed standalone and CTest. The Linux model-free
required inventory is now 58; all five CI contract tests passed.
Configured RTMW real-test executable rebuilt; EfficientDet and YOLOX GPU
tests passed 2/2. Configured full Sight module rebuilt successfully.
OBS receiver and router probes both failed because a separate running
Jeveration test held the actual shared GPU initialization lease; no
lease bypass, process termination or marker removal was performed.
These OBS paths require requalification when the shared lease is free.
No full suite, hosted CI, install, or push in this pass.

## 2026-12-11 — Canonical LLL GPU admission protocol

The original Sight GPU admission header is the canonical GPL-3.0-only
POSIX implementation, incorporating Sound/Soma's existing observation
and audio-pressure extensions. The original Sight protocol was copied into
Sound at ca2734f and extended there at 891e87b and 6d4f487; Soma carried
the same extended bytes before this change. Both existing v1 inode names,
nonblocking flock semantics, private per-user directory checks and
same-kind idempotence remain unchanged. A held lease now rejects requests
for another kind rather than claiming the unacquired mode; release before
switching kinds. No kernel lock upgrade, GPU scheduling guarantee or
real-time callback admission is implied.

RED on the previous Sound header: a cold observer reported exclusive
admission on the same object. GREEN: canonical model-free regression
exercises both inodes, mode mismatch, shared/exclusive contention, actual
separate-process contention, release/reacquisition and unavailable path.
Sight module and RTMW test rebuilt; guard, admission, EfficientDet and
YOLOX GPU tests passed 4/4. Five CI contract tests passed. Model-free
Linux required inventory raised to 59; hosted CI not run.

Follow-up: the previously blocked OBS RTMW receiver and Value Router
integration tests were rerun against the rebuilt module after the shared
GPU lease became free: both passed. Neither a lock bypass nor a change
to another process was necessary.

## 2026-12-11 — Shared subprocess lifecycle

The Linux neural rendering socket worker uses the starter's independently
authored GPL-2.0-or-later PosixChild header at
92de209f1ec6a4743ec5d5e99e4485bf6f448813 (src/runtime/origin.json).
The socket, response format, cancellation, readiness and direct-child
shutdown policy are unchanged: close transport, allow 200 ms for exit,
then TERM with 200 ms grace, then KILL/reap if required. The final kernel
reap is not a hard realtime bound. Configured module and real subprocess
residual fixture rebuilt; transport CTest passed. No live neural inference
qualification, install or push.

## 2026-12-11 — Weak Live2D audio source ownership

Live2D AudioTap now uses the same weak binding as HyperDSP, pinned to
starter baf53e7e23a45151d375ccdc93e44fcff602b01f (GPL-2.0-or-later).
Temporary strong references cover individual source queries only. Worker
teardown waits for callback retirement outside the graphics/audio lanes;
preserve RMS, PCM articulation, freshness and mute handling.
Rebuilt actual module and Live2D smoke executable. Four targeted CTests
passed, including real Cubism Haru rendering and Mao audio lip sync.
New Mao regression switched sources, observed actual mouth motion,
released the last external source reference without explicit remove,
confirmed weak expiration and returned to neutral. No live profile
installation, hosted CI or full consumer suite.

## 2026-12-12 — Public native generative presets and CUDA headroom

Selectively ported the independent native SD Generator and Live Diffusion
controls from private development revisions d17138b, 1aa757a and e6add44.
No Jeveration code, model assets, runtime bundles, private history or unrelated
legacy changes included. Appearance, performance and recursive camera-motion
choices apply once; preserve model/device, run limits and save settings
as applicable. Live Diffusion retains a headroom pause across non-resource
edits, and reports free/total/required CUDA memory. Explicit compact profile
permits 4096 MiB cold admission; ordinary 4500 MiB and warm 700 MiB thresholds
are unchanged. The public implementation has no private retry procedure;
toggle Generate or change resource settings.

RED: missing headroom helper and missing preset properties on the old
public module. GREEN: actual module property callbacks, preset isolation,
missing-model passthrough and unit-tested headroom policy. Rebuilt the
configured Linux baseline with native SD Generator/Live Diffusion, dense
flow and the existing local CUDA engine; 77/77 configured CTests passed.
Real CUDA compact 3072 MiB-budget run on RTX 2070 SUPER admitted with
5816 MiB free, produced 256x144 generated pixels (aligned 256x192),
responded to changing source and returned to exact source passthrough on
disable. Two subsequent generation observations 3.328/3.194 fps. This
does not prove sustained performance or successful physical admission
at precisely 4096 MiB; threshold boundaries are unit-tested. Actual
headroom-exhaustion recovery was not forced. Other optional SDKs/platforms,
hosted CI, and packaging redistribution remain separate. No live install.
