# RF-DETR Nano in Unified Tracking

Select lll.sight Tracking > Objects > Object detector model, then
select the qualified ONNX graph. Beside it, retain
model.onnx.labels.txt with 91 COCO category-ID-indexed lines (including
empty slots). The verified onnx-community RF-DETR Nano graph SHA-256
is 9cbac6b11ce34a03034e4d5a24cfac5f18632fd6761d1311dd640232088d7fee.
The adapter expects RGB [0,1], stretched to 384x384, float32
pixel_values and outputs pred_boxes (300 normalized cxcywh boxes)
and logits (300 x 91 raw category logits). Other export contracts are
not qualified. The model is user-supplied; no model or labels bundled.

Use a matching CUDA-enabled ONNX Runtime SDK and external compatible
NVIDIA runtime libraries as described in onnx-cuda.md. CPU-only builds
can select the model but report a load failure instead of silently
substituting CPU or MediaPipe. CUDA graphs may contain CPU partitions.
The original MediaPipe TFLite object detector is still supported.
Existing persistent IDs, overlay and sight_object_read_v1 are shared
by both backends.

For local Linux qualification configure SIGHT_RFDETR_TEST_MODEL,
SIGHT_RFDETR_TEST_RGBA (768x576 raw RGBA dog/bicycle fixture), and
SIGHT_RFDETR_TEST_IMAGE (the matching image). Build the module and
sight_rfdetr_detector_real_test, sight_rfdetr_obs_test, then run
ctest --test-dir <build> -R sight_rfdetr --output-on-failure.
Positive tests register only when the matched SDK contains the CUDA
provider; CPU-refusal tests run on both SDK families. Supply external
CUDA dependencies through the test environment. See RELEASE_STATUS.md
for measured local qualification and limitations.
