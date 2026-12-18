#pragma once
#include "stable-diffusion.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Experimental, separate from upstream public ABI. Use a dedicated,
 * serialized SD1 TAESD context. All returned tensors/results are owned
 * and freed with the normal upstream functions. RGB input U8 [C,W,H],
 * latent FP32 [W,H,4,1], width contiguous, diffusion-scaled units.
 * Exact model/TAE identity is caller responsibility, never infer it
 * from shape. No support for arbitrary model families or latent adapters.
 */
sd_status_t sight_sd_encode_v1(sd_ctx_t*,const sd_tensor_t*,sd_tensor_t**);
sd_status_t sight_sd_decode_v1(sd_ctx_t*,const sd_tensor_t*,sd_tensor_t**);
/* Direct latent-conditioned LCM still-image generation: no pixel
 * re-encoding. Prompt, seed, strength (0,.93], 1..8 requested steps,
 * CFG 1, continuous noise-level schedule. Returns ordinary image result.
 * Requires LCM-compatible checkpoint; not a model capability detector.
 */
sd_status_t sight_sd_denoise_v1(sd_ctx_t*,const sd_tensor_t*,const char*,int64_t,float,int,sd_result_t**);
/* Same LCM operation, but returns owned denoised FP32 WH41 tensor
 * before VAE decoding. Free using sd_tensor_free. */
sd_status_t sight_sd_denoise_latent_v1(sd_ctx_t*,const sd_tensor_t*,const char*,int64_t,float,int,sd_tensor_t**);
/* Optional combined latent/transition runtime: blends conditioning and initial
 * noise in the same latent-in/latent-out operation, without VAE decoding.
 * Interior weights [0,1); callers select exact endpoint prompt/seed normally. */
sd_status_t sight_sd_denoise_transition_v1(sd_ctx_t*,const sd_tensor_t*,const char*,int64_t,float,int,
    const char*,float,int64_t,float,sd_tensor_t**);
/* Dedicated SD1 TAESD-only context: no checkpoint, text encoder,
 * UNet or sampler. Serialized calls; caller owns context lifetime.
 * Explicit backend CPU or CUDA0. Same tensor format as split VAE. */
typedef struct sight_tae_ctx_t sight_tae_ctx_t;
sd_status_t sight_tae_create_v1(const char* tae_path,const char* backend,sight_tae_ctx_t** out);
void sight_tae_free_v1(sight_tae_ctx_t*);
sd_status_t sight_tae_encode_v1(sight_tae_ctx_t*,const sd_tensor_t*,sd_tensor_t**);
sd_status_t sight_tae_decode_v1(sight_tae_ctx_t*,const sd_tensor_t*,sd_tensor_t**);
#ifdef __cplusplus
}
#endif
