# Shared CI qualification

The shared OBS32.2.0/33.0.3 qualification matrix pins obs-plugin-ci `b3f51698af8ba4019a5f567d9565617abaa3ab71`.
The bootstrap reads its literal immutable pin from the workflow.
The Linux workflow minimum is 59; all 60 names in tests/model-free-required.txt must appear once and pass, even with Python optimization enabled. Extra registered tests must also pass. The report uses the larger of the required-name count and the supplied floor.

Private repository Actions artifacts are enabled for development testing.
If visibility changes to public, uploads automatically stop until a
separate redistribution review changes the policy. The source-only
workflow stays intact. No automatic release, model weights, or local
MediaPipe runtime is published. Corresponding source is the exact
private repository commit accessible to the artifact recipients.

Historical local clean build: 44/44, 17-file package; hosted runs were prevented
from starting by the Actions budget. No Windows/macOS or live-model
qualification is implied. The local package name is
live-latent-lab-sight-linux-x86_64-obs32.2.0-test.tar.gz.

OBS33 uses an explicit 33.0 API series and modern module layout. The
nested release-safety configure tests inherit the selected SDK API, and
no explicit SDK lookup falls back to a system installation. Local
OBS33 SDK configure was blocked by the host FFmpeg 6.1 versus required
8.0; no system dependencies were changed. That local SDK limitation does not invalidate subsequent successful hosted OBS33 builds.

Hosted qualification run 45938738362 reached actual compilation on OBS32
and configuration on OBS33. Both pinned SDK builds succeeded. Sight
installs and explicitly requires nlohmann JSON in both Linux workflows,
and reads zero-valued OBS API minors correctly. At that historical checkpoint, OBS33 still required a complete hosted build/test pass; header parsing alone is not qualification.

## Native Windows and macOS baseline

The shared caller configures Windows x64, macOS Intel and macOS arm64
against their pinned native OBS SDKs for both OBS API series. All hosts
compile the maintained baseline source inventory. Native CPU ONNX Runtime
1.17.1 is acquired from the publisher package with matching architecture,
headers and notices; the JSON header and MIT license are also pinned.
The native package includes only verified stage contents and the correct
DLL/Mach-O runtime layout. Native tests require real Unicode-path ONNX
inference, VRM asset parsing, MediaPipe host-boundary policy, and the
system-install guard and OCR output. Native graphics tests and Linux-only optional
integrations (MediaPipe Tasks, OCR, OpenCV flow, Qt settings, LiteRT,
diffusion, Live2D and neural rendering) are not covered by this baseline.

The earlier native baseline and its four tests passed locally on Linux using the
publisher SDK. The current five-test inventory is enforced by ci-native.py.
Native build/package results are platform- and revision-specific; graphics execution is separate. The prior
Linux 32/33 hosted runs at c820a2e both passed all 44 required cases and
verified archive layout; the extended Linux gate adds two portability tests.


## December 15, 2026 checkpoint

At 599fa12, shared run 49517610349 passed both Linux, both Windows,
both Intel macOS and Apple Silicon OBS33 jobs. Apple Silicon OBS32
was cancelled and collection did not run. The overall workflow did not
pass. Linux source qualification 49517609547 passed at the same
revision. The public repository retains its source-only upload policy.

At c4643e7, the expanded local Linux Release configuration rebuilt
and passed 14 selected CTests in 25.99 seconds, with zero failures or
skips. Coverage includes fractional legacy flow, framing geometry and
real landmark input, Depth Anything inference, deferred mapping and
bounded queue admission, stale/resize passthrough and shared depth maps.
The six CI contract tests and 22-file vendor provenance check passed.
The actual expanded CMake stage passed the release-stage verifier:
20,896 files, 6,805,213,232 bytes, pinned MediaPipe and native SD CUDA
notices/runtime packs and optional neural runtime without checkpoint.
The temporary stage was removed by the verifier. Technical staging
is not redistribution approval.
The configured 208-case suite was not rerun in full. These are local
CPU/model and isolated software-OpenGL results, not CUDA, physical
camera timing or independent native-platform qualification. No model
weights or local runtime packages are published.
