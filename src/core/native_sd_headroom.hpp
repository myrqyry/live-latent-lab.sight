#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>
namespace sight::sd {
class HeadroomError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
// The compact opt-in profile retains a full GiB above its managed budget.
// This is advisory: the backend budget is not a process-wide hard cap.
inline size_t required_headroom_mib(bool cold,size_t budget=0,bool tiny_vae=false,int edge=512){
    if(!cold)return 700;
    return budget>0&&budget<=3072&&tiny_vae&&edge>=128&&edge<=256?4096:4500;
}
inline std::string headroom_error(size_t free_bytes,size_t total_bytes,bool cold,size_t budget=0,bool tiny_vae=false,int edge=512){
    constexpr size_t mib=1024*1024;
    const size_t required=required_headroom_mib(cold,budget,tiny_vae,edge);
    if(free_bytes>=required*mib)return {};
    return "Insufficient CUDA0 free VRAM for "+std::string(cold?"model load":"generation")+
        ": "+std::to_string(free_bytes/mib)+" MiB free / "+std::to_string(total_bytes/mib)+
        " MiB total; "+std::to_string(required)+" MiB required. Free GPU memory and toggle Generate to retry.";
}
inline bool retain_headroom_pause(bool blocked,bool was_enabled,bool enabled,bool same_resources){
    return blocked&&was_enabled&&enabled&&same_resources;
}
}
