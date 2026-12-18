# OBS source type IDs

All registered source and filter types use the permanent `lll.sight.` namespace.
The displayed label and persistent source type ID are separate OBS properties.
Choose the permanent namespaced ID at initial implementation, including
experimental types, before public distribution. This cleanup deliberately
registers no legacy aliases. Internal procedure names, signal protocols and
C/C++ symbols are not source type IDs.

Before publishing a new source or filter, test actual libobs registration:
`tests/verify-source-namespace.sh MODULE DATA_DIR MINIMUM_TYPES`.
Update consumers and test fixtures in sibling plugins when changing an ID.

## Standalone experimental modules

These are separate native OBS modules, not registrations in the main Sight binary.
Their source is maintained in the local sibling repository `~/loam/vision-cpp-eval`
on the following branches. Do not assume the public or dev Sight checkout
contains them. Preserve the branch refs when cleaning temporary worktrees.

| Effect | Branch | Source folder | Type ID | Verified commit |
|---|---|---|---|---|
| AI False-Color | `aster/gan-colorization-eval` | `experiments/gan-color-obs-filter` | `lll.sight.gan_false_color_filter` | `9bf48ac` |

Camera Denoise (`lll.sight.ivme_denoise_filter`), GAN Edge Dream
(`lll.sight.gan_edge_dream_filter`), and MI-GAN Object Removal
(`lll.sight.migan_inpaint_filter`) register in the validated Linux Sight
module. Do not install their old standalone modules alongside it.

The vision-cpp-eval branch has no configured remote; local Git
history is the source authority. The standalone module passed the
real libobs registration check and a model-backed OBS smoke test
on the local Linux development machine. No legacy aliases are registered.
