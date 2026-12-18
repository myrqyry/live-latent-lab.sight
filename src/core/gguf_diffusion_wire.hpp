#pragma once
// Private local image worker ABI. Independent from both latent wire ABIs.
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
namespace sight::ggufwire {
static_assert(std::endian::native==std::endian::little&&sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
constexpr uint32_t magic=0x31494447,max_prompt=4096;
struct Request {
 uint32_t magic=ggufwire::magic,width=0,height=0,steps=0,seed_lo=0,seed_hi=0,cfg=0,strength=0,prompt=0,negative=0,payload=0;
};
struct Reply {uint32_t magic,width,height,payload;};
static_assert(sizeof(Request)==44&&sizeof(Reply)==16);
inline bool geometry(uint32_t w,uint32_t h){return w>=128&&h>=128&&w<=512&&h<=512&&w%64==0&&h%64==0;}
inline uint32_t rgb_bytes(uint32_t w,uint32_t h){return w*h*3;}
inline bool valid(const Request&r){
 const auto cfg=std::bit_cast<float>(r.cfg),strength=std::bit_cast<float>(r.strength);
 return r.magic==magic&&geometry(r.width,r.height)&&r.steps>=2&&r.steps<=8&&
 !(r.seed_hi&0x80000000u)&&std::isfinite(cfg)&&cfg>=1&&cfg<=3&&
 std::isfinite(strength)&&strength>0&&strength<=1&&r.prompt&&r.prompt<=max_prompt&&r.negative<=max_prompt&&
 (!r.payload||r.payload==rgb_bytes(r.width,r.height));
}
inline bool plain_prompt(std::string_view s){
 if(s.size()>max_prompt)return false;
 for(unsigned char c:s)if(c=='<'||c=='>'||c==127||(c<32&&c!='\t'&&c!='\r'&&c!='\n'))return false;
 return true;
}
inline bool valid_reply(const Reply&p,const Request&r){
 return valid(r)&&p.magic==magic&&p.width==r.width&&p.height==r.height&&p.payload==rgb_bytes(r.width,r.height);
}
}
