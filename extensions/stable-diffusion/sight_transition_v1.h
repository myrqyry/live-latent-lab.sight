#pragma once
#include "stable-diffusion.h"
#ifdef __cplusplus
extern "C" {
#endif
// Private pinned SD1 image pipeline extension. Serialized on the calling
// worker thread. Blend positive CLIP tensors and/or the initial noise only;
// the negative prompt, sampler settings and image/ControlNet inputs stay
// those in the ordinary image options. Endpoint callers use the ordinary
// generation API with the corresponding exact prompt and seed.
sd_status_t sight_sd_generate_transition_v1(sd_ctx_t*,const sd_img_gen_opt_t*,
    const char* prompt_b,float prompt_mix,int64_t seed_b,float noise_mix,sd_result_t**);
#ifdef __cplusplus
}
#endif
