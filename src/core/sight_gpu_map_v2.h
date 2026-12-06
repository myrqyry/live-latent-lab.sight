#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Optional v2, separate from v1's exclusive lease. Hold graphics ownership
 * and a live producer ref across acquisition, sampling and token release.
 * Up to eight concurrent immutable views. No mutation or persistent handles.
 * Release only the nonzero token returned by this acquisition; an unknown
 * or already released token cannot unpin another reader. */
#define SIGHT_GPU_MAP_ABI_V2 2u
#define SIGHT_GPU_MAP_MAX_READERS 8u
#define SIGHT_DEPTH_GPU_PROC_V2 "sight_depth_gpu_provider_v2"
#define SIGHT_DEPTH_GPU_DECL_V2 "void sight_depth_gpu_provider_v2(in ptr provider)"
#define SIGHT_MATTE_GPU_PROC_V2 "sight_matte_gpu_provider_v2"
#define SIGHT_MATTE_GPU_DECL_V2 "void sight_matte_gpu_provider_v2(in ptr provider)"
typedef struct sight_gpu_map_view_v2 {
    uint32_t abi_version,struct_size,width,height,source_width,source_height;
    uint64_t sequence;
    void *texture;
    uint64_t token;
} sight_gpu_map_view_v2;
typedef struct sight_gpu_map_provider_v2 {
    uint32_t abi_version,struct_size;
    void *context;
    int (*acquire)(void *,uint32_t,sight_gpu_map_view_v2 *);
    void (*release)(void *,uint64_t);
} sight_gpu_map_provider_v2;
#ifdef __cplusplus
}
#endif
