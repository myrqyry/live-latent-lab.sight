# MoGe-2 normals and relighting

A Linux source build can enable **MoGe-2** with `SIGHT_ENABLE_MOGE=ON`
and the qualified LiteRT 2.3.0 SDK and runtime. RTMW and its YOLOX detector
are not required. Builds with RTMW enabled also enable MoGe by default;
set `SIGHT_ENABLE_MOGE=OFF` explicitly to omit just MoGe. Both options
share the same pinned runtime and license checks.

In **lll.sight Preprocessors → MoGe-2 Small Surface Normals (GPU)**, select the
qualified ViT-S FP16 TFLite export. **Refresh MoGe status** reports model
validation and GPU readiness after the filter has seen video. If the
model or runtime is unavailable, the input passes through unchanged.
Enable **Relight original video** to reveal the light controls. Lighting
edits reuse the current normal map rather than reloading inference;
switch relighting off to inspect the model's normal map.

The filter does not download or include model weights. See
[Native Preprocessors](native-preprocessor-interface.md) for the model
contract and provenance.
