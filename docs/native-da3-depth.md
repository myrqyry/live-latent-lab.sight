# Optional DA3 Small depth

**Depth Camera** and the depth mode in **Preprocessors** accept the qualified
DA3 Small GGUF on Linux CUDA builds with the optional worker. The ordinary
Depth Anything V2 FP32 ONNX model remains the default. DA3 is selected only
by choosing its local GGUF file. Sight starts the worker itself, and there
is no server to run. DA3 requires CUDA device 0 with at least 2500 MiB free
at startup. If the selected model or worker cannot run, the source keeps
its original video, withdraws the old depth map, and does not fall back
to V2 or CPU. Output is relative, near-white depth, not distance in meters.

## Build against the pinned local engine

Use a clean [depth-anything.cpp](https://github.com/localai-org/depth-anything.cpp)
checkout at `501822cfc1bd9c859eff95d770ed870ac8da1eb6` with its matching
ggml submodule, a compatible NVIDIA driver, and CUDA 12.9:

```sh
git -C "$DA3_SRC" submodule update --init --recursive
cmake -S "$DA3_SRC" -B "$DA3_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DDA_GGML_CUDA=ON -DDA_SHARED=OFF -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_SM"
cmake --build "$DA3_BUILD" --target depthanything -j 4

cmake -S . -B "$SIGHT_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DSIGHT_DA3_ROOT="$DA3_SRC" -DSIGHT_DA3_BUILD="$DA3_BUILD"
cmake --build "$SIGHT_BUILD" --target live-latent-lab-sight -j 4
cmake --install "$SIGHT_BUILD" --prefix "$PRIVATE_STAGE"
```

Use the GPU's architecture for `CUDA_SM` (75 for Turing). This is an
explicit local build; Sight does not download the engine or a model.
The `DA3Runtime` component installs the worker beside the Sight module
and the two notices. The worker resolves the compatible CUDA 12 runtime
and cuBLAS libraries via the system loader or beside its executable.
The source distribution does not include those libraries or model
weights. Work with model files you are authorized to use. See the
[DA3 Small model card](https://huggingface.co/depth-anything/DA3-SMALL) and
the upstream conversion instructions for the compatible GGUF file.

For real-worker qualification, configure `SIGHT_DA3_TEST_MODEL` to the local
DA3 Small GGUF and `SIGHT_DA3_TEST_RGB` to an existing 224×140 RGB24 fixture.
With local `SIGHT_DEPTH_MODEL` and the normal OBS smoke fixtures, the test
also exercises the applied DA3 → unavailable → V2 → DA3 switch in OBS.
A loader dependency check alone does not qualify inference.
