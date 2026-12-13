#pragma once
#include <stdint.h>
/* Caller-owned metric Z in meters, rectified LEFT camera coordinates.
 * Zero means invalid, never zero-distance. Not the relative inverse-depth
 * ABI and not registered against the unrectified RGB image.
 * Initialize abi_version and struct_size exactly. */
#define SIGHT_STEREO_METRIC_ABI_V1 1u
#define SIGHT_STEREO_METRIC_MAX_PIXELS (640u*480u)
#define SIGHT_STEREO_METRIC_PROC_V1 "sight_stereo_metric_read_v1"
#define SIGHT_STEREO_METRIC_DECL_V1 "void sight_stereo_metric_read_v1(in int max_age_ms, in ptr snapshot, out bool available)"
typedef struct sight_stereo_metric_v1 {
    uint32_t abi_version,struct_size,width,height,pair_width,pair_height;
    uint64_t sequence;
    float meters[SIGHT_STEREO_METRIC_MAX_PIXELS];
} sight_stereo_metric_v1;
