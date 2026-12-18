# GAN Edge Dream

The native Sight module registers GAN Edge Dream
(`lll.sight.gan_edge_dream_filter`). It starts its CUDA worker on demand
without requiring a separate OBS plugin, launcher, or manually started
service. A worker failure leaves the original video visible.

Supply the qualified local TorchScript checkpoint as
`models/edge-dream-generator.pt` in Sight's OBS plugin configuration
directory, or select an existing checkpoint in filter properties.
The worker checks the exact model digest before loading. The model and
external Python packages are not bundled. Use a trusted local Python
environment with CUDA PyTorch, OpenCV, NumPy and Pillow. Point
`edge-dream/python-env` in the same plugin configuration directory to that
environment. A local build or test can set `SIGHT_EDGE_DREAM_PYTHON` to
the absolute interpreter path instead. OBS starts it only as a child
process; no service or cloud fallback is involved.

Before replacing the standalone build, back up its `bin` directory
outside OBS's plugin search path. Leave any checkpoint referenced in saved
settings in place. Do not run both registrations together.

Set `SIGHT_EDGE_DREAM_TEST_PYTHON` and `SIGHT_EDGE_DREAM_TEST_MODEL` to
enable actual CUDA OBS tests, including 1080p, mode switching, passthrough
and worker crash isolation.
