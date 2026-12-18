# Local GGUF still images

A Linux Sight build with `SIGHT_ENABLE_NATIVE_SD_GENERATOR=ON` can run
one-shot SD 1.x LCM images with the optional native GGUF worker. Sight
starts it automatically for each request and the worker releases its
GPU context before delivering the image. There is no server to start
and no cloud or CPU fallback. **Native Sight** remains the default.

## Build the optional worker

Use a clean checkout of the [MIT-licensed gguf-org/diffusion engine](https://github.com/gguf-org/diffusion)
at revision `543a8107c62f4c8ce183df5991bea643d25da39c`. Build the
CUDA shared library with a compatible NVIDIA CUDA toolkit and C++ compiler.
For example, using the CUDA 12.9 toolchain with a checkout at
`$DIFFUSION_SOURCE` and a new build directory:

```sh
cmake -S "$DIFFUSION_SOURCE" -B "$DIFFUSION_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_SHARED_LIBS=ON \
  -DSD_BUILD_CLI=OFF -DSD_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc"
cmake --build "$DIFFUSION_BUILD" --target diffusion -j 4
bash tools/build_gguf_image_worker.sh "$DIFFUSION_SOURCE" \
  "$DIFFUSION_BUILD/bin/libdiffusion.so" "$CUDA_ROOT" "$NEW_WORKER_DIR"
```

The script verifies the pinned checkout and resolved library, builds the
worker and runs its wire-contract test. Keep the CUDA and diffusion
libraries accessible at their local build paths. Add the resulting
`sight-gguf-image-worker` executable under `data/sd-gguf/` of the intended
Sight plugin installation, or set the trusted OBS process environment
variable `SIGHT_GGUF_IMAGE_WORKER` to its absolute path. A scene cannot
choose an executable. The default package does not include the worker,
runtime binaries, or model files.

## Generate an image

In **lll.sight Generator**, choose the local SD1 LCM GGUF checkpoint
and its matching TAESD decoder. Select **Local GGUF** and choose
resident, offload, or stream. Width and height are 128–512 in steps of 64.
GGUF exposes independent LCM steps (2–8), guidance (1–3), init-image
denoise, and a 2048, 3072, or 4096 MiB budget. Automatic selects 2048 MiB;
the worker requires roughly one additional GiB of free CUDA0 memory at
startup. The budget is not a limit on total CUDA residency.

Type a plain prompt, optionally provide an initial image, and choose
**Start / Restart**. GGUF does not use recursive feedback, split components,
LoRA, guides, or denoising previews. Its controls do not change the saved
native settings. An incomplete setup stops with an error instead of
silently selecting another runtime.

For local tests, configure `SIGHT_GGUF_TEST_WORKER`, `SIGHT_GGUF_TEST_MODEL`,
and `SIGHT_GGUF_TEST_TAE` for the isolated OBS test. No test downloads a model.
If the journal blocks a worker after an interruption, stop the affected
worker, then use its read-only `--recovery-status` command on the private
`gguf-image-guards` directory under Sight's OBS plugin configuration.
Acknowledge only a verified stale marker using
`--acknowledge-interruption DIRECTORY MARKER`; the worker never clears
interruptions automatically.
