#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Static analyzed image, not live depth/matte. Hold a strong producer source
 * reference AND OBS graphics ownership from the proc call through sampling.
 * Textures are immutable only within that graphics scope; no retained handles,
 * destruction, writes or reentrant producer ticks. Pair shares exact sequence
 * and original image extent. No inference or readback in the proc.
 * Photo is opaque RGBA8; map is R32F NYU13 class ID or meters, or RGBA32F
 * signed XYZ with alpha 1. Use point sampling for class IDs.
 */
#define SIGHT_STILL_MAP_ABI_V1 1u
#define SIGHT_STILL_MAP_PROC_V1 "sight_still_map_read_v1"
#define SIGHT_STILL_MAP_DECL_V1 "void sight_still_map_read_v1(in ptr view, out bool available)"
#define SIGHT_STILL_MAP_SEG 1u
#define SIGHT_STILL_MAP_DEPTH 2u
#define SIGHT_STILL_MAP_NORMAL 3u
typedef struct sight_still_map_view_v1 {
    uint32_t abi_version,struct_size,task,width,height;
    uint64_t sequence;
    void *photo,*map;
} sight_still_map_view_v1;
#ifdef __cplusplus
}
#endif
