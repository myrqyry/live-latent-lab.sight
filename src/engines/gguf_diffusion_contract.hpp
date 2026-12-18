#pragma once
// Experimental standalone process contract. This header must only be
// compiled with gguf-org/diffusion's pinned struct-based C API.
#include "stable-diffusion.h"
#include <string_view>
namespace sight::gguf_diffusion {
inline bool valid_mode(std::string_view mode){
    return mode=="resident"||mode=="offload"||mode=="stream";
}
inline bool valid_extent(unsigned w,unsigned h){
    return w>=64&&h>=64&&w<=512&&h<=512&&w%64==0&&h%64==0;
}
inline bool valid_budget(std::string_view budget){
    return budget=="2"||budget=="3"||budget=="4";
}
// The caller validates both strings; budget storage must outlive context
// creation. No automatic or CPU inference backend is permitted.
inline void apply_context(sd_ctx_params_t& ctx,std::string_view mode,const char* budget){
    ctx.backend="CUDA0";
    ctx.params_backend=mode=="resident"?nullptr:"cpu";
    ctx.stream_layers=mode=="stream";
    ctx.max_vram=budget;
    ctx.diffusion_flash_attn=false;
    ctx.n_threads=2;
}
inline bool valid_image(const sd_image_t* image,int count,unsigned w,unsigned h){
    return valid_extent(w,h)&&image&&count==1&&image->data&&
        image->width==w&&image->height==h&&image->channel==3;
}
}
