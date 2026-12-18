#pragma once
// Private local Linux socket ABI, little endian, FP32 IEEE-754.
#include <bit>
#include <cstdint>
#include <cmath>
#include <limits>
namespace sight::sdwire {
static_assert(std::endian::native==std::endian::little && sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
constexpr uint32_t magic=0x53444c31, transition_magic=0x53444c32, max_prompt=4096;
enum class Role:uint32_t{encode=1,decode=2,denoise=3};
struct Request {
 uint32_t magic=sdwire::magic,role=0,sequence=0,width=0,height=0,payload=0,prompt=0;
 uint32_t seed_lo=0,seed_hi=0,strength=0,steps=0;
};
struct Transition {uint32_t prompt=0,seed_lo=0,seed_hi=0,prompt_mix=0,noise_mix=0;};
static_assert(sizeof(Transition)==20);
struct Reply {uint32_t magic,role,sequence,width,height,payload;};
static_assert(sizeof(Request)==44&&sizeof(Reply)==24);
inline bool geometry(uint32_t w,uint32_t h){return w>=64&&w<=1024&&h>=64&&h<=1024&&w%64==0&&h%64==0;}
inline uint32_t rgb_bytes(uint32_t w,uint32_t h){return w*h*3;}
inline uint32_t latent_bytes(uint32_t w,uint32_t h){return w*h/4;}
inline bool valid_role(Role r){return r==Role::encode||r==Role::decode||r==Role::denoise;}
inline uint32_t input_size(Role r,uint32_t w,uint32_t h){return r==Role::encode?rgb_bytes(w,h):latent_bytes(w,h);}
inline uint32_t output_size(Role r,uint32_t w,uint32_t h){return r==Role::decode?rgb_bytes(w,h):latent_bytes(w,h);}
inline bool valid(const Request&r,Role role,uint32_t sequence){
 if(!valid_role(role)||(r.magic!=magic&&(r.magic!=transition_magic||role!=Role::denoise))||r.role!=uint32_t(role)||!sequence||r.sequence!=sequence||!geometry(r.width,r.height)||r.payload!=input_size(role,r.width,r.height))return false;
 if(role==Role::denoise){auto s=std::bit_cast<float>(r.strength);return r.prompt<=max_prompt&&std::isfinite(s)&&s>0&&s<=.93f&&r.steps>=1&&r.steps<=8;}
 return !r.prompt&&!r.seed_lo&&!r.seed_hi&&!r.strength&&!r.steps;
}
inline bool valid(const Transition&t){
 auto p=std::bit_cast<float>(t.prompt_mix),n=std::bit_cast<float>(t.noise_mix);
 return t.prompt<=max_prompt&&std::isfinite(p)&&p>=0&&p<1&&std::isfinite(n)&&n>=0&&n<1&&
   (p>0?t.prompt>0:t.prompt==0)&&(n>0?(t.seed_hi&0x80000000u)==0:!t.seed_lo&&!t.seed_hi)&&(p>0||n>0);
}
inline const char* name(Role r){switch(r){case Role::encode:return "encode";case Role::decode:return "decode";case Role::denoise:return "denoise";}return "";}
}
