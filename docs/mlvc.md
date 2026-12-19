# Local learned video codec (MLVC)

The Linux validated-effects build can register three MLVC entries in the
regular Sight plugin: the combined filter, the independent encoder filter,
and the decoder source. Their persistent OBS IDs are
`lll.sight.mlvc_filter`, `lll.sight.mlvc_encoder_filter`, and
`lll.sight.mlvc_decoder_source`.

## Build the compatible Linux worker

The [Linux/V6 source patch](../extensions/libmlvc/0001-linux-cuda-v6-worker.patch)
applies to [Microsoft libmlvc at `eb5d60a24cbaa487b9ca33e232e645b511841b96`](https://github.com/microsoft/libmlvc/commit/eb5d60a24cbaa487b9ca33e232e645b511841b96).
Apply it to a clean libmlvc checkout, not to the Sight tree. The
[upstream MIT license](../extensions/libmlvc/LICENSE-Microsoft) accompanies
the patch. A worker binary, CUDA libraries, and model assets are not
included. Use a C++20 compiler, CMake 3.30 or later, Ninja, Boost.JSON
(qualified with Boost 1.83), and a local ONNX Runtime CUDA SDK.

```sh
git -C "$LIBMLVC_ROOT" apply "$SIGHT_ROOT/extensions/libmlvc/0001-linux-cuda-v6-worker.patch"
cmake -S "$LIBMLVC_ROOT" -B "$LIBMLVC_ROOT/build-linux-worker" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLIBMLVC_EXPERIMENTAL_LINUX_CUDA=ON -DLIBMLVC_BUILD_LIVE_WORKER=ON \
  -DLIBMLVC_ORT_INCLUDE="$ORT_ROOT/include" \
  -DLIBMLVC_ORT_LIBRARY="$ORT_ROOT/lib/libonnxruntime.so" \
  -DLIBMLVC_LOCAL_BOOST_JSON="$BOOST_JSON_ARCHIVE"
cmake --build "$LIBMLVC_ROOT/build-linux-worker" --target mlvc-live-worker
```

Set `-DSIGHT_MLVC_ROOT="$LIBMLVC_ROOT"` when building Sight for Linux.
The qualified protocol checkout adds the codec sources to the same module;
OBS starts the provisioned worker on demand.
Sight checks the worker's exact little-endian V6 protocol header checksum.
The locally built worker needs its matching CUDA and cuDNN runtime libraries
discoverable by the system loader.

For a compatible locally provisioned native worker, set `worker` (absolute
executable path) and `bundle` (absolute model directory) in Sight's
`mlvc.json` under its OBS plugin configuration directory. A pre-existing
compatible managed runtime is discovered under the plugin data directory.
OBS starts and stops the worker; no daemon needs to be running separately.
The filter passes through if the worker or model is unavailable. An independent
decoder stays transparent until a matching named MLVC stream is ready.

The optional build requires OpenCV core/imgproc and OpenSSL Crypto. GPU
userspace components, libmlvc, and model bundles retain their own licenses.
