#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
// Private, versioned, synchronous ABI. All buffers are caller-owned.
// The backend changes alpha/count only when it returns 1.
// Read-only RGB inputs may share storage (e.g. identical endpoint pixels).
// The caller must provide the actual endpoint contents; alpha and prev must be distinct.
typedef struct sight_cuda_warp_frame_v1 {
    uint8_t *alpha;
    const uint8_t *rgb, *prev, *prgb;
    const float *flow;
    size_t alpha_len, rgb_len, prev_len, prgb_len, flow_len;
    uint32_t w,h,fw,fh,bw,bh;
    float retention;
} sight_cuda_warp_frame_v1;
typedef struct sight_cuda_warp_api_v1 {
    uint32_t version, struct_size;
    void *(*create)(void);
    void (*destroy)(void*);
    // 1 = success, 0 = invalid/admission denied, -1 = backend fault.
    int (*apply)(void*,const sight_cuda_warp_frame_v1*,size_t*);
} sight_cuda_warp_api_v1;
typedef const sight_cuda_warp_api_v1 *(*sight_cuda_warp_get_api_v1_fn)(void);
#ifdef __cplusplus
}
#endif
