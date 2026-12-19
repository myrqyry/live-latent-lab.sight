# Linux SD1 latent graph

Sight provides a Diffusion Latent Encoder filter and three input sources:
Diffusion Latent Processor, Diffusion Latent Denoiser and Diffusion
Latent Decoder. An encoder publishes a named FP32 stream, optional
headless stages edit or denoise it, and a decoder displays the result.
Saved source type IDs and the read-only tensor interface do not change.

The worker is a local child process that Sight starts when needed. It is
not a service you need to start or expose over the network. The worker's
stable-diffusion library is isolated from the ordinary Sight generator.
No model or prebuilt runtime is included.

## Build

1. In a separate dependency checkout, start from stable-diffusion.cpp
   `532d2c15c430a785a712b2d94281f04e733008a4` with its submodules. Use
   `git apply --check` and then `git apply` with
   `extensions/stable-diffusion/0001-sight-taesd-latent-v1.patch`.
   Keep the original stable-diffusion.cpp pin for the normal generator.
2. To enable prompt and seed transitions, run
   `python3 tools/prepare_sd_transition.py PATH/src/pipeline/image.cpp PATH/src/pipeline/image.cpp --latent`
   against the patched dependency checkout. The overlay checks the input hash.
   Skip this step and the corresponding CMake option for the basic worker.
3. Build the patched dependency with `SD_BUILD_SHARED_LIBS=ON` (and
   `SD_CUDA=ON` if building for CUDA). Keep its library, dependencies and
   license notices together. The OBS module does not link this library.
4. Add these options to Sight's normal Linux CMake configuration, with
   `SIGHT_SD_LATENT_ROOT` pointing to the pinned dependency headers and
   `SIGHT_SD_LATENT_LIBRARY` to the absolute patched shared library path:

   ```text
   -DSIGHT_SD_LATENT_ROOT=/path/to/stable-diffusion.cpp
   -DSIGHT_SD_LATENT_LIBRARY=/path/to/libstable-diffusion.so
   ```

   Use `-DSIGHT_ENABLE_SD_LATENT_TRANSITIONS=ON` only with the combined
   library from step 2. This build also requires Cargo and OpenSSL
   development files. Build both `live-latent-lab-sight` and
   `sight-sd-latent-worker`. Do not copy the patched library over the
   regular Sight or system library.

### Recover a provisioned DGL worker

When the installation uses the DGL runtime, open **Diffusion runtime
recovery** in the latent source or filter properties. Sight lists journals
without changing them. Investigate the interruption and stop the affected
workers before acknowledging a pending entry. Sight asks for confirmation;
it leaves active and invalid entries untouched. Acknowledgement allows the
next request to retry. It does not start inference or verify GPU health.

## Configure

In the module's local OBS configuration, set `sd-latent.json` to point at
the built worker and your compatible SD1 LCM and TAESD files:

```json
{
  "worker": "/absolute/path/to/build/sight-sd-latent-worker",
  "model": "/absolute/path/to/sd1-lcm.safetensors",
  "tae": "/absolute/path/to/taesd.safetensors"
}
```

This machine-local configuration is trusted, not loaded from an OBS
scene or uploaded with one. Restart OBS after changing these paths.
Set the encoder's stream name, optionally connect the processor or
denoiser using matching input/output stream names, then point the
decoder at the final stream. No invented output is emitted without a
working compatible model pair.

For local hardware acceptance, pass `SIGHT_SD_LATENT_TEST_MODEL` and
`SIGHT_SD_LATENT_TEST_TAE`, build `sight_sd_latent_worker_test`, and
run `ctest --test-dir build -R 'sight_sd_latent|sight_sd_managed_runtime' --output-on-failure`.
The worker test exercises actual encodes, edits, denoises and decodes.
The model-free stream test is a separate check and does not establish
inference.

The patched dependency retains stable-diffusion.cpp and ggml MIT
notices and any enabled third-party notices (such as CUTLASS BSD-3-Clause).
Obtain model and CUDA runtime assets under their own terms. This source
build path does not grant rights to redistribute those files.
