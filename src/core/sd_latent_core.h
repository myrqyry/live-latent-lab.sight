#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define SIGHT_SD_LATENT_ABI_V1 1u
/* Local SD1/TAESD diffusion-scaled, dense FP32 CHW, 4 channels.
 * Geometry is latent geometry, 8..128 multiples of 8.
 * model and vae: exact verified SHA256 bytes (not arbitrary labels).
 * stream: caller-assigned nonzero instance ID, epoch: continuity,
 * sequence: nonzero monotonically increasing within stream epoch.
 * Both metadata version fields must be 1 when used. All used lengths
 * are counts of float elements, exactly width*height*4, not bytes.
 * Reference is ignored for modes 0..3; required for modes 4..5.
 * Caller owns valid readable input and writable output allocations;
 * naturally aligned float pointers; output disjoint from used inputs.
 * No pointers retained. Hash authenticity and monotonic sequence
 * assignment are caller responsibilities, not checked against files.
 * All used float inputs must be finite and in [-64,64].
 * Mode 4 requires identical model/VAE and dimensions; mode 5 also
 * requires same stream/epoch and older sequence.
 * 1 success; 0 leaves output unchanged. Not a wire format.
 */
typedef struct sight_sd_latent_meta_v1 {
    uint32_t version,width,height;
    uint64_t stream,epoch,sequence;
    uint8_t model[32],vae[32];
} sight_sd_latent_meta_v1;
typedef struct sight_sd_latent_edit_v1 {
    uint32_t mode,channels; /* 0 off, 1 suppress, 2 shift, 3 quantize, 4 mix, 5 feedback; 4-bit channel mask */
    float amount; /* 0..1 */
    int32_t dx,dy; /* wrapped latent-cell offset */
    float step; /* quantization step .001..64 */
} sight_sd_latent_edit_v1;
int32_t sight_sd_latent_process_v1(sight_sd_latent_meta_v1 input_meta,
    const float* input,size_t input_len,
    sight_sd_latent_meta_v1 reference_meta,const float* reference,size_t reference_len,
    sight_sd_latent_edit_v1 edit,float* output,size_t output_len);
#ifdef __cplusplus
}
#endif
