#pragma once
#include <stdint.h>
/* OBS source proc sight_tensor_read_v1:
 * in ptr snapshot (sight_tensor_v1*), in ptr data (caller buffer),
 * in int capacity, in int kind, in int max_age_ms, out bool available.
 * Caller holds an OBS source reference; call on a consumer worker, not
 * render/audio callbacks. No producer-owned pointers or callback retention.
 * Initialize version/size. On false, ignore buffer; sequence zero on valid
 * header. Polling an enabled published kind requests work, even offscreen.
 * Dense little-endian CHW, model-specific semantics. Compare model_sha256
 * and tensor kind/shape before using values. No generic model compatibility.
 */
#define SIGHT_TENSOR_ABI_V1 1u
#define SIGHT_TENSOR_MAX_BYTES (2u*1024u*1024u)
#define SIGHT_TENSOR_INT32 1u
#define SIGHT_TENSOR_FLOAT16 2u
#define SIGHT_TENSOR_Z 1u
#define SIGHT_TENSOR_Y0 2u
#define SIGHT_TENSOR_Y1 3u
#define SIGHT_TENSOR_REFERENCE_IN 4u
#define SIGHT_TENSOR_REFERENCE_OUT 5u
#define SIGHT_TENSOR_SHIFTED_Q 6u
typedef struct sight_tensor_v1 {
    uint32_t abi_version,struct_size;
    uint32_t kind,dtype,channels,height,width,bytes;
    uint32_t source_width,source_height,source_epoch,source_sequence;
    uint32_t frame_type,frame_index,reference_index,qp,dirty;
    uint64_t sequence; /* monotonic publication revision per decoder */
    uint64_t continuity; /* changes on decoder resync/reconnect; not a producer ID */
    uint64_t capture_ns; /* producer OBS video clock */
    uint64_t published_ns; /* process steady clock */
    char model_sha256[65];
    char stream_name[97];
    uint8_t reserved[6];
} sight_tensor_v1;
