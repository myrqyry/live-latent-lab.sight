# Optional native diffusion

The validated Linux build can additionally expose **lll.sight Generator
(Experimental)** and **lll.sight Live Diffusion (Experimental)**. The
optional generator and filter are independent of the legacy all-effects
build. Both are disabled by default. They run locally; no cloud fallback.

## Build

Install a compatible OBS/libobs 32.x development environment, CMake, C++20,
OpenCV core/imgproc/video and (for CUDA) a compatible NVIDIA driver and
CUDA toolkit. Initialize the public upstream dependency at the pinned Git
revision `532d2c15c430a785a712b2d94281f04e733008a4`:

```sh
git submodule update --init --recursive libs/stable-diffusion.cpp
cmake -S . -B build-diffusion -DCMAKE_BUILD_TYPE=Release \
  -DSIGHT_ENABLE_NATIVE_SD_GENERATOR=ON \
  -DSIGHT_ENABLE_NATIVE_SD_LIVE_FILTER=ON \
  -DSD_CUDA=ON
cmake --build build-diffusion --parallel 4
ctest --test-dir build-diffusion --output-on-failure
tools/verify-release-stage.sh build-diffusion
```

For Turing, the separately built and tested local engine used CUDA 12.9,
SM75, graphs off and flash attention off. A reproducible source build and
portable binary package on a second machine are still outstanding. The
optional `SIGHT_NATIVE_SD_ROOT` points at an existing checkout of the same
revision; `SIGHT_NATIVE_SD_PREBUILT_LIBRARY` is a trusted local shared
library of that exact API, not a download mechanism or redistribution
approval. The tested curated build reused that existing local engine.

## Use and test

The native Generator accepts an optional **Init Image** for the first frame.
Use a local PNG or JPEG up to 64 MiB, no more than 8,192 pixels on either
axis and 16,777,216 pixels total. If the Generator status reports an
unreadable or oversized image, choose a smaller image or clear **Init
Image** and start generation again. These limits apply to the native
checkpoint path; the GGUF worker has its own input limits.

Select a compatible, legitimately acquired SD1.x LCM checkpoint and matching
TAESD via the OBS model pickers. No model files are supplied. Start with
CUDA, one requested LCM step, guidance 1.0, and a 256-pixel inference long
edge. Low denoise retains more of the input. The generation rate limit
controls diffusion keyframes rather than OBS rendering. In filter properties,
**Refresh runtime status** distinguishes original video from a rendered
keyframe. It shows recent frame and aligned inference dimensions, measured
keyframe rate while active, and errors when the worker pauses. Refreshing
does not start generation or change settings. Q8_0 optionally
reduces weight memory; it changes output and was slightly slower in the
controlled comparison, so checkpoint-default precision remains the default.
The generator supports finite and recursive generation, preview motion,
exposure adjustment and frame export. Real-time performance, temporal
quality and usable resolutions depend on the checkpoint and hardware.

Explicitly opt into real CUDA tests using existing local files:

```sh
cmake -S . -B build-diffusion \
  -DSIGHT_SD_TEST_MODEL=/absolute/path/to/checkpoint.safetensors \
  -DSIGHT_SD_TEST_TAE=/absolute/path/to/taesd.safetensors
ctest --test-dir build-diffusion --output-on-failure -R 'sight_native_sd_'
```

Test with OBS closed and sufficient free VRAM; the CUDA guard prevents
silent CPU fallback or admission with insufficient memory. The model-free
smoke tests alone do not establish inference. The local curated test
reused the qualified CUDA engine and passed all 14 native diffusion cases
plus six cross-feature integration cases (20/20). These include real
live motion/temporal rendering, Q8/default switching and an eight-frame
recursive export with final pixel equality. See the [SM75 benchmark
receipt](qualification/native-sd-sm75-20261126.json) for the earlier
full-development engine measurements and limitations. The optional local
stage passed without bundling model files or the MediaPipe test runtime.

## Structured engine calls and cancellation

Native Generator and Live Diffusion now pass length-checked borrowed
RGB views rather than unchecked pointers. The worker owns each buffer
through the synchronous call. The adapter accepts RGB8, RGBA8, BGR8,
BGRA8 and GRAY8, including padded rows; it validates size, pitch,
dimensions and the mutually exclusive typed/legacy inputs before
creating an upstream tensor. The legacy API remains available for
compatibility.

The additive `initialize_result`, `generate_result` and latent result
methods return a typed status and diagnostic. Capabilities do not claim
unsupported latent transitions, multi-LoRA or step previews. Generic
upstream failures remain INTERNAL_ERROR unless a more specific category
is established. The progress observer runs in the serialized generation
path; returning false requests cooperative cancellation through the
context-local API. Exceptions from callbacks are contained, reported as
failures and never cross the C callback boundary. Cancelled generations
discard all returned image data; callers still check settings generation
before publication. This is not an asynchronous context teardown or a
guarantee of immediate interruption between progress events.

Real local CUDA qualification with SD1.x: padded BGRA produced the
same bytes as packed RGB; invalid/truncated views and simultaneous
legacy/typed inputs were rejected; an observer requested cancellation,
a throwing observer produced a structured failure, and subsequent
generation reproduced the baseline. Run the new opt-in test alongside
the existing model-free adapter test:

    ctest --test-dir build-diffusion -R 'sight_native_sd_(structured_cuda|adapter)$' --output-on-failure

The public model-backed depth guide and ordinary generator feedback
path are preserved. This port does not import the private ControlNet
processor rewrite or tensor-transition runtime.

The SD.cpp, ggml, utf8proc and oniguruma notices are installed with the
optional engine. The source pin is publicly reachable upstream. External
checkpoint terms, the runtime/dependency distribution review and original
Sight source license remain separate release gates.

## Generative presets and headroom recovery

The Generator offers **Apply appearance preset** and **Apply motion preset**.
Live Diffusion offers **Apply appearance preset** and **Apply performance preset**.
Selections apply once and return to the empty chooser. Appearance changes only
the positive prompt; motion changes only recursive camera transform and denoise;
performance changes tuning, not the selected device, model, prompt, seed or enabled
state. Frame limits, schedules and frame-saving settings are preserved.

Compact tuning uses a 3072 MiB budget only on CUDA with a selected tiny autoencoder.
Cold CUDA admission requires 4096 MiB free for an explicit budget of 1–3072 MiB,
a tiny decoder and an inference edge of 128–256; other cold configurations require
4500 MiB. Warm generation requires 700 MiB. These are advisory guards, not reservations
or hard limits on process memory. A headroom failure reports free/total/required memory
and remains paused across prompt and non-resource tuning changes; toggle Generate or
change a resource setting to retry. Presets are suggested settings, not measured FPS
guarantees.

## Managed GPU memory budget

Generator and Live Diffusion expose **GPU memory budget (MiB, 0 = automatic)**. The configured budget is converted to GiB for the pinned engine's max_vram option. Nonzero budgets require GPU execution; changing the budget reloads the model. This is a managed allocation policy, not a hard cap on total OBS/process VRAM. Existing CUDA headroom guards remain in effect. Real CUDA acceptance exercised both effects at 4096 MiB.


## Live LoRA mixing (SD 1.x)

Enable **Live LoRA mixing** under Generator's Advanced model components
to select up to two local adapters with independent weights from -2 to
2. In Endless Mode, path and weight edits are picked up at the next
generation boundary without reloading the base context. Zero weights
omit the corresponding adapter. The disabled default preserves the
existing single-adapter behavior at weight 1. Runtime stack changes are
not a new base model, and the live diffusion filter does not acquire
Generator's stack controls in this port.

Only the SD 1.x runtime stack is qualified. Missing files, duplicate
canonical paths, nonfinite or out-of-range weights and excessive adapter
counts fail closed. An explicitly empty stack disables the configured
adapter. The native CUDA regression compares actual generated pixels,
tests invalid stacks and confirms byte-exact restoration of the
unmodified baseline. The OBS acceptance test generates five frames,
edits the first weight from 0.70 to 0.25 while the second remains 0.60,
and requires one context-load receipt and both weight combinations.

Set local SIGHT_SD_TEST_LORA1 and SIGHT_SD_TEST_LORA2 CMake cache paths
to compatible adapters alongside the existing model and TAESD paths.
No model or adapter weights are included in the source or distribution.
Adapter file licenses remain separate from the plugin license.


## Decoded denoising previews (SD 1.x)

Set Generator's **Denoising preview interval (steps, 0 = off)** to a
positive interval (1–50) to display real decoded intermediate sampling
images. This adds decoder work and displays the previews in the OBS
source, including program output. The default remains off. Only the
completed image enters recursive feedback, exposure processing or export.

The pinned engine exposes a process-global preview callback. The adapter
serializes generations across its instances, including requests without
previews, and unregisters the callback on every exit. The synchronous
observer may cancel generation; preview data is borrowed only during the
callback. The OBS worker copies the latest image into a bounded mailbox,
and the graphics lane uploads it to a separate texture. Request and epoch
checks prevent cancelled or obsolete previews from replacing output.

Real CUDA acceptance decoded six previews, rejected a competing generation,
confirmed byte-identical final output with and without previews, cancelled
from a preview callback, and verified recovery without stray previews.
A three-frame real OBS run recorded 69 intermediate draws, stopped drawing
previews after completion, and exported three distinct completed frames
with byte-exact final output. Timing overhead and other model families
remain unqualified.

Reproduce with the existing local SD1 checkpoint and TAESD configured:

    ctest --test-dir build-public -R 'sight_native_sd_(structured_cuda|step_preview_real_obs)' --output-on-failure


## Composite edge ControlNet conditioning

In Generator Endless Mode, select **Edge mix (thin / thick)** under
Feedback conditioning and supply a matching local SD1.x Canny ControlNet.
The original transformed feedback image is processed with OpenCV Canny;
a bounded elliptical dilation creates a thicker map. The thick-edge
contribution slider blends these maps into one RGB conditioning image.
At mix 0 the thin map is exact; at mix 1 the thick map is exact. A
zero radius is the thin map at every mix. Weak/strong thresholds and
radius (0–16 pixels) are configurable, and invalid settings fail closed.
The worker reuses its CPU buffers. This is one ControlNet model, not
simultaneous conditioning with multiple models.

The existing Canny, tile and actual Depth Anything V2 ONNX paths remain
available unchanged. Unsupported guide IDs are still rejected.
Conditioning applies to transformed recursive feedback, not a
prompt-only refresh. The default remains off.

For real qualification, set the local SIGHT_SD_TEST_CONTROL_CANNY
CMake cache path and SIGHT_SD_TEST_CONTROL_DEVICE (cpu or CUDA0).
The test uses a locally supplied SD1.x checkpoint, TAESD and matching
Canny ControlNet, verifies real guided frames and the completed export.
CPU is explicit, not an automatic fallback. CUDA cold admission still
requires 6000 MiB free VRAM. No checkpoint or adapter is distributed.

    ctest --test-dir build-public -R 'sight_native_sd_(feedback_unit|edge_mix_real_obs)' --output-on-failure


## Installer-owned native CUDA runtime candidate (Linux x86_64)

For an explicitly configured local package build, set
`SIGHT_STAGE_NATIVE_SD_CUDA=ON` and
`SIGHT_NATIVE_SD_CUDA_ROOT` to the builder's qualified CUDA 12.9.0
toolkit. This is a build input, not a user configuration. CMake verifies
the exact tested cudart 12.9.37, cuBLAS 12.9.0.13 and cuBLASLt 12.9.0.13
library bytes and the toolkit EULA. It stages the three regular files
under their ELF SONAMEs next to Sight. No driver, compiler, headers,
model weights, or toolkit installer is shipped. For the local prebuilt
engine path, patchelf relocates the installed engine copy to $ORIGIN;
the input binary and NVIDIA libraries are unchanged. The source-built
engine path remains distinct and is not yet tested with this pack.

The installed-package test deliberately clears LD_LIBRARY_PATH, checks
that all three CUDA userspace libraries resolve from the package and
then performs actual three-frame SD1.x CUDA inference and export with
isolated OBS configuration. The host must provide compatible graphics
drivers, OBS and normal platform dependencies. This pack covers native
diffusion only, not CUDA ONNX providers or neural-rendering Python
dependencies. It adds roughly 815 MiB of uncompressed libraries.

    ctest --test-dir build-public -R '^sight_staged_native_sd_cuda$' --output-on-failure

NVIDIA's [CUDA 12.9 EULA](https://docs.nvidia.com/cuda/archive/12.9.0/eula/index.html)
and [redistribution guidance](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-best-practices-guide/index.html)
identify the relevant components as redistributable subject to terms.
This is technical local qualification only: the GPL-3.0-only plugin's
distribution compatibility with the proprietary libraries, publisher
archive provenance, CI acquisition and separate CPU/GPU packages still
require review. No license exception is implied and no public
redistribution is approved.
