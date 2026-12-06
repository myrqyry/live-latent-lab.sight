#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Optional direct-source Subject Cutout analysis texture. No model invocation.
 * Discovery is source-local. Caller holds a strong OBS source reference and
 * graphics ownership for acquire, all sampling, and release. A successful
 * acquire pins the producer-owned immutable R8 texture until release.
 * Never retain, modify or destroy the handle; never sample after release.
 * Exactly one release per success, no release on failure. No nested lease.
 * Acquire only posts demand and reads an already-prepared texture; a cold
 * request can fail until a producer tick uploads the completed map.
 * Freshness is from capture time, not the time of upload. */
#define SIGHT_MATTE_GPU_ABI_V1 1u
#define SIGHT_MATTE_GPU_PROC_V1 "sight_matte_gpu_provider_v1"
#define SIGHT_MATTE_GPU_DECL_V1 "void sight_matte_gpu_provider_v1(in ptr provider)"
typedef struct sight_matte_gpu_view_v1 {
    uint32_t abi_version,struct_size,width,height,source_width,source_height;
    uint64_t sequence;
    void *texture;
} sight_matte_gpu_view_v1;
typedef struct sight_matte_gpu_provider_v1 {
    uint32_t abi_version,struct_size;
    void *context;
    int (*acquire)(void *,uint32_t,sight_matte_gpu_view_v1 *);
    void (*release)(void *);
} sight_matte_gpu_provider_v1;
#ifdef __cplusplus
}
#endif
