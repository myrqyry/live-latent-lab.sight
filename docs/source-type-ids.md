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
| MI-GAN Object Removal | `aster/migan-inpaint-probe` | `experiments/migan-obs-filter` | `lll.sight.migan_inpaint_filter` | `c14a63f` |
| AI False-Color | `aster/gan-colorization-eval` | `experiments/gan-color-obs-filter` | `lll.sight.gan_false_color_filter` | `9bf48ac` |

Camera Denoise (`lll.sight.ivme_denoise_filter`) and GAN Edge Dream
(`lll.sight.gan_edge_dream_filter`) register in the validated Linux Sight
module. Do not install their old standalone modules alongside it.

The two vision-cpp-eval branches have no configured remote; local Git
history is the source authority. Both standalone modules passed the
real libobs registration check and individual model-backed OBS smoke tests
on the local Linux development machine. No legacy aliases are registered.
