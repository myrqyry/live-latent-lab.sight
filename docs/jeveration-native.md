# Jeveration in Sight

Sight builds Jeveration into the existing Linux OBS plugin when the
configured ONNX Runtime SDK includes the CUDA provider libraries.
It uses the same ONNX Runtime as the other Sight effects. Building this
configuration requires Cargo and OpenSSL Crypto. The tokenizer is
statically linked; there is no extra application, Python runtime, or
service to start. CPU-only SDK builds do not register these two entries.

## Use it in OBS

Add **lll.sight Jeveration** and set **Pinned Jeveration ONNX model
directory** to the local, intact model export. Text-to-image uses the
[community ONNX export](https://huggingface.co/linoyts/Jeveration-int8-ONNX/tree/687b4fe9993ade3525b54056708406152333bd27),
revision `687b4fe9993ade3525b54056708406152333bd27`. Type a prompt, set
a seed if you need a repeatable run, and select **Generate image**.
Processing starts only on request. Cancelling or failing a job keeps
the last successful image.

The source also accepts the matching local conditioning and dense
analysis asset sets. Its generation modes take prepared still images
or maps as described in their property tips. Dense modes output
segmentation, metric depth, or camera-space normals and can export
the numerical maps as NumPy files. **lll.sight Scene Analysis Effects**
reads the last successful still/map pair from that same source for
class isolation, fog, or directional relighting. This is still-image
analysis, not live-video tracking.

In a Qt build, **Preview source image…** shows what the local decoder
prepares without loading weights or running inference. Colorization
previews the grayscale input; edge and depth modes show the supplied
maps, not maps derived from a photo. Dense analysis preserves aspect
ratio. **Check setup** verifies the assets selected by the current mode.

Sight does not download or bundle models, test images, or a CUDA
runtime pack. The original [Jeveration project](https://github.com/Carol-lyh/Jeveration)
and ONNX exporter document the models and underlying component terms.
The source license does not grant any additional rights to those
assets. An arbitrary conversion is not interchangeable with the pinned
assets; the engine checks its supported asset layouts before inference.

## Verification

Use the normal Linux build with a compatible ORT root containing
headers, the runtime, and its CUDA providers. The OBS properties test
checks source registration and native controls without model inputs.
Set `SIGHT_JEVERATION_TEST_MODEL` and `SIGHT_JEVERATION_TEST_RGB` for
the text-to-image reference, cancellation, failed-job retention, and
recovery test. An already installed CUDA userspace library directory
can be supplied as `SIGHT_JEVERATION_TEST_RUNTIME_DIR` for the test
loader. Neither fixture nor directory is installed by this option.
