# GPU Detail

In OBS, add **lll.sight GPU Detail** as an effect filter. It uses a
single detail shader pass over the source texture (the ordinary OBS
filter capture still applies), comparing luminance with four neighboring
pixels. It requires no models, additional CUDA runtime, or worker-side
CPU readback. This is a detail/sharpening filter, not a resolution-changing
upscaler or neural reconstruction algorithm.

- Detail strength: 0–2, default 0.5.
- Noise suppression: 0–1, default 0.02; subtracts a threshold from
  the magnitude of the local detail signal.
- Maximum correction: 0–0.25, default 0.04; bounds the common RGB
  correction in normalized shader sample space. It is not a perceptual
  or HDR halo metric.

The shader keeps the sampled alpha, excludes nonopaque neighbors and
returns nonopaque center pixels unchanged. Output geometry is unchanged.
Zero strength, zero correction limit, maximum noise suppression,
unavailable shader, and unsupported color-space paths bypass processing.
Only the SDR sRGB path is currently supported. This does not claim
HDR-grade processing or arbitrary transparent-source compositing parity.

The native release staging contract requires the exact shipped
`data/sight-gpu-detail.effect` asset and checks its digest. The registry
smoke test requires `lll.sight.gpu_detail_filter` in the expected
filter set. See [tests](../tests/README.md).

## Qualification

The isolated real-libobs test `sight_gpu_detail_obs` loads the registered
filter, checks the controls, verifies visible pixel changes, checks the
opaque fixture's alpha and bounded correction, and verifies exact dry
and maximum-noise-suppression bypass. Linux OBS 32.2 with Mesa llvmpipe:
1,216 pixels changed; all checks passed. The shader is designed for GPU
execution, but the isolated host used software OpenGL. Dedicated RTX
throughput, camera footage, transparency compositing and native Windows/
macOS rendering remain unqualified. No upstream VS Renderer assets,
algorithms, or binary dependencies were imported.

The focused regression matrix passed 7/7 (GPU admission, release safety, native interface, Preprocessors unit and two OBS paths, GPU Detail). The tested module, shader and hashes were preserved separately on the Windows drive. Full configured suite, complete staged package, and installed host were not qualified in this checkpoint; concurrent temporal-denoise work was excluded.
