# Native 3D Model source

Add **lll.sight 3D Model (Native)** from OBS Sources and choose a local `.glb`, `.gltf`, or `.vrm` file. It draws directly into an alpha-enabled libobs render target; no Browser Source, Blender process, server, or inference model is needed to play a previously created model. A model file remains local. OBS scenes use the single native model source registration; a VRM model retains the established face/body/hand tracking controls and [VRM interoperable rig contract](vrm-interoperability.md). Ordinary glTF files need no humanoid skeleton or VRM metadata.

## Playback and presentation

For ordinary glTF 2.0 models, choose an embedded **Animation Clip** or **Rest pose / no animation**, then control Play Animation, Loop Animation, Playback Speed (0.05–4×), and Restart Animation. Pausing holds the current pose; a nonlooping clip holds its final keyframe. Clip names and relevant controls refresh when the selected file loads. Output Width/Height, Zoom, Model Yaw, Model Pitch and Surface Lighting control presentation. The first clip plays and loops by default. Static models render their rest pose. Texture/base-color rendering remains deliberately simple: Surface Lighting is a directional diffuse shading adjustment, not a complete metallic-roughness PBR renderer. A setting of zero preserves the original base-color appearance.

## Supported model contract

- Embedded GLB buffers and texture images, or glTF JSON with data URIs and sibling/subdirectory resources. External filesystem references must resolve inside the selected model directory; file/buffer read budgets are enforced. No network fetching. A 128 MiB limit applies to an individual model or resource; the total file-read budget is 256 MiB.
- Triangle primitives, selected/default scene, TRS or static matrix node transforms, indexed or nonindexed vertices, `TEXCOORD_0` and base-color factor/texture, up to four joint influences, inverse-bind matrices, position morph targets (up to 128 per primitive).
- Embedded animations targeting node translation, rotation, scale, and morph weights. STEP, LINEAR (shortest-path quaternion interpolation) and CUBICSPLINE sampling. Clip times must be finite, nonnegative and strictly increasing; counts and mesh target widths must match; animation scalar/node budgets are enforced. Generic morph weights may be signed; negative weights use the ordinary C++ deformation path. No VRM retargeting is applied to ordinary glTF. The same indexed GPU streams are reused across frames.
- Unsupported required extensions, animation channels, sparse accessors, and invalid resources produce a load error rather than silently presenting an incompatible animation. Material presentation is base-color oriented; the renderer does not implement every glTF PBR extension, arbitrary texture transforms, morph normals, secondary UV sets, additional joint sets, or full texture sampler/material features. Animation is embedded-file playback, not facial/hand retargeting for a nonhumanoid GLB.

## Verification

The synthetic glTF fixture is authored inside `tests/vrm_asset_test.cpp`. It exercises plain GLB/glTF loading, external-buffer confinement, default and signed morph weights, embedded playback paths, invalid timing rejection, linear skin/morph tracks, stepped scale, cubic translation, quaternion sampling and end/loop behavior. `sight_native_gltf_obs_render` uses an isolated libobs instance and the actual plugin to verify transparent output, animated pixels, pause, yaw, lighting and looping; `sight_native_vrm_obs_render` verifies the established tracking path. Run both plus the focused unit tests with:

```sh
ctest --test-dir build-public -R 'sight_(native_(gltf|vrm)_obs_render|vrm_)' --output-on-failure
```

To qualify an externally created asset without adding it to the repository, pass the local file to `build-public/sight_vrm_asset_test --check-animated /path/to/animated.glb`. It must contain at least one clip with observable motion. Model/texture licensing is independent of the renderer; do not include user-provided assets or research-only generator output in the public plugin or fixtures.
