#pragma once
#include "sd_latent_core.h"
/* Read-only, same-process OBS ABI on an experimental SD latent
 * processor/denoiser source. Caller holds a strong source reference,
 * calls on a consumer worker, and owns valid disjoint buffers.
 * Initialize abi_version and struct_size. capacity is bytes.
 * On unavailable ignore bytes; valid header returns sequence=0.
 * Dense little-endian FP32 CHW, four channels, diffusion-scaled.
 * Hashes identify exact checkpoint and TAE; not a generic adapter.
 */
#define SIGHT_SD_TENSOR_ABI_V1 1u
#define SIGHT_SD_TENSOR_MAX_BYTES (256u*1024u)
typedef struct sight_sd_tensor_v1 {
    uint32_t abi_version,struct_size,bytes,generated;
    sight_sd_latent_meta_v1 meta;
    uint64_t sequence; /* Publication revision per source instance */
    uint64_t capture_ns,ready_ns,published_ns,expires_ns;
    char stream_name[97];
    uint8_t reserved[7];
} sight_sd_tensor_v1;
