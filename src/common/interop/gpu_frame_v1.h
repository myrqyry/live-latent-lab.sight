#ifndef SYNAPSE_GPU_FRAME_V1_H
#define SYNAPSE_GPU_FRAME_V1_H
#include <stdint.h>
#include <graphics/graphics.h>
#ifdef __cplusplus
extern "C" {
#endif
#define SYNAPSE_GPU_FRAME_ABI_V1 1u
#define SYNAPSE_GPU_FRAME_PROC_V1 "synapse_gpu_frame_provider_v1"
#define SYNAPSE_GPU_FRAME_DECL_V1 "void synapse_gpu_frame_provider_v1(in ptr provider)"
/* Borrowed opaque SDR RGBA texture, in the provider's OBS graphics context.
 * Consumer holds a strong source reference and graphics ownership throughout
 * visit; no caller effect or non-SDR context. Borrow only the raw direct
 * input: standalone consumers must exclude attached filters; an adjacent
 * filter may borrow its input only if its current upstream target is the
 * input source itself (never bypass an upstream filter). No ownership transfer.
 * Read-only GPU commands only: no mutation, retain, map/wait, recursive source
 * rendering, context release or asynchronous use of the pointer. The pointer
 * is valid only in the callback. Same-context GPU command ordering protects
 * queued copies. The sequence identifies a publication, NOT tick stability
 * or an exact revision; no cross-process/device or external queue access.
 * Return 1 only if visitor accepted the frame, 0 for unavailable/rejected.
 * Discovery on source binding; callback/context valid for source lifetime. */
typedef struct synapse_gpu_frame_v1 {
    uint32_t size, abi;
    gs_texture_t *texture;
    uint32_t width, height;
    uint64_t sequence, published_ns;
} synapse_gpu_frame_v1;
typedef int (*synapse_gpu_frame_visitor_v1)(void *, const synapse_gpu_frame_v1 *);
typedef int (*synapse_gpu_frame_visit_v1)(void *, synapse_gpu_frame_visitor_v1, void *);
typedef struct synapse_gpu_frame_provider_v1 {
    uint32_t size, abi;
    void *context;
    synapse_gpu_frame_visit_v1 visit;
} synapse_gpu_frame_provider_v1;
#ifdef __cplusplus
}
#endif
#endif
