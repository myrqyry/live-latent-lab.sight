#!/usr/bin/env python3
"""Generate the pinned SD1 pipeline overlay without altering upstream."""
import hashlib
from pathlib import Path
import sys

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unsupported pipeline: expected one {old[:70]!r}")
    return source.replace(old, new, 1)

def prepare(src, dst, latent=False):
    raw = src.read_bytes()
    expected = ("72958dbe3566dbbf256580169c8e14a057827cbc5bab0937ef4b3a5b1a52e91e" if latent else
                "daaac50ce55fd00f50915918c1789aad825a53a7ef774e90d7e4aec7fd197ecf")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Sight SD1 transition overlay requires pinned image.cpp")
    s = raw.decode()
    noise_helper = (Path(__file__).resolve().parent.parent / "src/core/sd_noise_morph.hpp").read_text()
    # Emit the actual tested helper in the generated translation unit.
    noise_helper = noise_helper.replace("#pragma once\n", "", 1)
    s = noise_helper + "\n" + s
    s = replace_once(s, '#include "api/result.h"', '''#include "api/result.h"
#include "api/api.h"
#include <cstring>''')
    s = replace_once(s, "namespace sd::pipeline {", '''namespace {
struct SightTransition {
    const StableDiffusionGGML* owner;
    const char* prompt;
    float prompt_mix;
    int64_t seed;
    float noise_mix;
};
thread_local const SightTransition* sight_transition = nullptr;
bool sight_blend_tensor(sd::Tensor<float>& a,const sd::Tensor<float>& b,float t){
    if(a.shape()!=b.shape())return false;
    for(int64_t i=0;i<a.numel();++i){
        const float v=a.data()[i]*(1.f-t)+b.data()[i]*t;
        if(!std::isfinite(v))return false;
        a.data()[i]=v;
    }
    return true;
}
}
namespace sd::pipeline {''')
    needle = '''        if (cond.c_concat.empty() && ref_image_params.pass_to_dit) {'''
    s = replace_once(s, needle, '''        if(sight_transition&&sight_transition->owner==sd){
            if(sd->version!=VERSION_SD1){
                LOG_ERROR("Sight transition requires base SD1");return std::nullopt;
            }
            if(sight_transition->prompt_mix>0){
                condition_params.text=sight_transition->prompt;
                sd->generation_progress.report("conditioning","sight_prompt_b");
                auto other=sd->get_learned_condition(condition_params);
                if(other.empty()||cond.c_crossattn.empty()||
                    !sight_blend_tensor(cond.c_crossattn,other.c_crossattn,sight_transition->prompt_mix)||
                    !sight_blend_tensor(cond.c_vector,other.c_vector,sight_transition->prompt_mix)){
                    LOG_ERROR("Sight transition requires matching CLIP conditioning shapes");
                    return std::nullopt;
                }
                LOG_INFO("SIGHT_SD_TENSOR_BLEND amount=%.3f elements=%lld",
                    sight_transition->prompt_mix,(long long)cond.c_crossattn.numel());
            }
        }
'''+needle)
    needle = '''            sd::Tensor<float> noise = sd::randn_like<float>(latents.init_latent, sd->rng);'''
    s = replace_once(s, needle, needle+'''
            if(sight_transition&&sight_transition->owner==sd&&sight_transition->noise_mix>0&&sight_transition->seed!=cur_seed){
                // Retain the original seed's RNG state for subsequent
                // stochastic sampler operations, even if both RNGs alias.
                sd->rng->manual_seed(sight_transition->seed);
                auto other=sd::randn_like<float>(latents.init_latent,sd->rng);
                sd->rng->manual_seed(cur_seed);
                (void)sd::randn_like<float>(latents.init_latent,sd->rng);
                const float t=sight_transition->noise_mix;
                if(!sight::sd::spherical_noise_mix(noise.data(),other.data(),noise.numel(),t)){
                    LOG_ERROR("Sight spherical noise interpolation failed");return false;
                }
                LOG_INFO("SIGHT_SD_NOISE_BLEND amount=%.3f elements=%lld",t,(long long)noise.numel());
            }
''')
    s += '''
extern "C" SD_API sd_status_t sight_sd_generate_transition_v1(sd_ctx_t* ctx,const sd_img_gen_opt_t* opt,
    const char* prompt_b,float prompt_mix,int64_t seed_b,float noise_mix,sd_result_t** out){
    if(out)*out=nullptr;
    if(!ctx||!ctx->sd||!opt||!out||sight_transition||
       std::strcmp(sd_get_model_version_name(ctx),"SD 1.x")!=0||
       !std::isfinite(prompt_mix)||prompt_mix<0||prompt_mix>=1||
       !std::isfinite(noise_mix)||noise_mix<0||noise_mix>=1||
       (prompt_mix>0&&(!prompt_b||!*prompt_b||std::strlen(prompt_b)>8192))||
       (noise_mix>0&&seed_b<0))
        return sd::api::error(SD_STATUS_INVALID_ARGUMENT,nullptr,"invalid Sight SD1 transition");
    const SightTransition request{ctx->sd,prompt_b,prompt_mix,seed_b,noise_mix};
    struct Reset {~Reset(){sight_transition=nullptr;}} reset;
    sight_transition=&request;
    return sd_generate_image(ctx,opt,out);
}
'''
    if latent:
        s += """
extern "C" sd_status_t sight_sd_denoise_latent_v1(sd_ctx_t*,const sd_tensor_t*,const char*,int64_t,float,int,sd_tensor_t**);
extern "C" SD_API sd_status_t sight_sd_denoise_transition_v1(sd_ctx_t* ctx,const sd_tensor_t* z,
    const char* prompt,int64_t seed,float strength,int steps,const char* prompt_b,float prompt_mix,
    int64_t seed_b,float noise_mix,sd_tensor_t** out){
    if(out)*out=nullptr;
    if(!ctx||!ctx->sd||!z||!prompt||!out||sight_transition||seed<0||
       std::strcmp(sd_get_model_version_name(ctx),"SD 1.x")!=0||
       !std::isfinite(prompt_mix)||prompt_mix<0||prompt_mix>=1||
       !std::isfinite(noise_mix)||noise_mix<0||noise_mix>=1||
       (prompt_mix>0&&(!prompt_b||!*prompt_b||std::strlen(prompt_b)>4096))||
       (noise_mix>0&&seed_b<0))
        return sd::api::error(SD_STATUS_INVALID_ARGUMENT,nullptr,"invalid Sight latent transition");
    const SightTransition request{ctx->sd,prompt_b,prompt_mix,seed_b,noise_mix};
    struct Reset {~Reset(){sight_transition=nullptr;}} reset;
    sight_transition=&request;
    return sight_sd_denoise_latent_v1(ctx,z,prompt,seed,strength,steps,out);
}
"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.read_text() != s:
        dst.write_text(s)

if __name__ == "__main__":
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),latent=sys.argv[3:]==["--latent"])
