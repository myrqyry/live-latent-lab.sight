# MI-GAN Object Removal

In OBS, add **lll.sight Object Removal (MI-GAN)** to a video source
and mark an unwanted object with a rectangle or a static painted mask.
The worker inpaints a square context crop on the local Vulkan GPU.
Sight composites only the selected area and preserves the source alpha.
Masks stay fixed to source coordinates; they do not track objects.

On Qt builds, **Edit rectangle visually…** and **Paint mask visually…**
use a frozen preview of the source without running MI-GAN. Left-drag to
paint and right-drag or select Eraser to leave holes. OK applies the
mask; Cancel leaves the current settings untouched. The painted mask is
stored as a bounded bitmap, not a screenshot. A resized source bypasses
the painted effect until you repaint for the new dimensions. If widely
separated strokes do not fit inside the square crop, use separate filters.

Sight starts the worker automatically as a child process. It keeps the
worker's vision.cpp and ggml runtime separate from the main OBS process.
Missing models, worker failure, and stale output leave the original
video visible.

## Local runtime and model

The Linux Sight module registers the filter directly; do not install its old
standalone plugin alongside it. Keep any model already selected by an OBS
scene. A default model can also live at
`models/MIGAN-512-places2-F16.gguf` in Sight's OBS plugin config directory.
The [qualified MI-GAN model](https://huggingface.co/Acly/MIGAN-GGUF) has SHA-256
`3e47592bf716d0dc306f8dc02d4476cfcdaf2c055fa3c3c8e0ced4db775eb64b`.

To build the worker, set `SIGHT_MIGAN_VISION_ROOT` to a local
[vision.cpp checkout](https://github.com/Acly/vision.cpp/tree/26a752912d49f6c4ff4545b35a1bdf7400d349ed)
and `SIGHT_MIGAN_VISION_LIB_DIR` to its matching Vulkan-enabled library
directory. Build `sight-migan-worker` and stage the `SightMigan` install
component. Put the matching vision.cpp and ggml shared libraries beside
the worker under `data/migan/runtime`. The model and shared libraries
are not included in the source tree. Their licenses and redistribution
requirements are separate from the Sight source.

The real OBS test takes the module path, staged Sight data directory and
local GGUF path. It verifies worker startup, missing-model and crash
passthrough, selected-region movement, and unchanged pixels outside the mask.
