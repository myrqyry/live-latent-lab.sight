#pragma once
#include "core/sd_latent_wire.hpp"
#include "core/neural_render_process.hpp"
#include <cstring>
#include <span>
#include <string_view>
namespace sight::sdwire {
class Client {
 nr::Process process_;
 Role role_=Role::encode;
 uint32_t seq_=0;
 static bool absolute(const std::string& s){return !s.empty()&&s[0]=='/'&&s.find('\0')==std::string::npos;}
 static bool floats_ok(std::span<const float> x){return std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v)&&std::abs(v)<=64.f;});}
 template<class Cancel>bool exchange(Request r,std::span<const uint8_t> in,std::string_view prompt,std::vector<uint8_t>&out,int timeout,Cancel cancel,const Transition* transition=nullptr,std::string_view target={}){
  out.clear();if(!active()||seq_==UINT32_MAX||in.size()>UINT32_MAX||prompt.size()>max_prompt||prompt.find('\0')!=std::string_view::npos){close();return false;}
  r.sequence=seq_+1;r.payload=uint32_t(in.size());r.prompt=uint32_t(prompt.size());
  if(transition)r.magic=transition_magic;
  if(!valid(r,role_,seq_+1)||(transition&&(!valid(*transition)||transition->prompt!=target.size()||target.find('\0')!=target.npos))){close();return false;}
  std::vector<uint8_t> bytes(sizeof(r)+in.size()+prompt.size()+(transition?sizeof(*transition)+target.size():0)),response;
  memcpy(bytes.data(),&r,sizeof(r));memcpy(bytes.data()+sizeof(r),in.data(),in.size());
  if(!prompt.empty())memcpy(bytes.data()+sizeof(r)+in.size(),prompt.data(),prompt.size());
  if(transition){
   auto* tail=bytes.data()+sizeof(r)+in.size()+prompt.size();
   memcpy(tail,transition,sizeof(*transition));if(!target.empty())memcpy(tail+sizeof(*transition),target.data(),target.size());
  }
  if(!process_.exchange_framed(bytes,response,timeout,cancel,sizeof(Reply),[&](const auto& header)->std::optional<size_t>{
   Reply h{};memcpy(&h,header.data(),sizeof(h));
   if(h.magic!=r.magic||h.role!=r.role||h.sequence!=r.sequence||h.width!=r.width||h.height!=r.height||h.payload!=output_size(role_,r.width,r.height))return {};
   return h.payload;
  })||cancel()){close();return false;}
  out.assign(response.begin()+sizeof(Reply),response.end());++seq_;return true;
 }
 template<class Cancel>bool latent(Request r,std::span<const uint8_t>in,std::string_view prompt,std::vector<float>&out,int timeout,Cancel cancel,const Transition* transition=nullptr,std::string_view target={}){
  out.clear();std::vector<uint8_t> bytes;
  if(!exchange(r,in,prompt,bytes,timeout,cancel,transition,target))return false;
  out.resize(bytes.size()/4);memcpy(out.data(),bytes.data(),bytes.size());
  if(!floats_ok(out)){out.clear();close();return false;}return true;
 }
public:
 bool active()const{return process_.pid()>0;}
 pid_t pid()const{return process_.pid();}
 void close(){process_.close();seq_=0;}
 bool start(const std::string& worker,const std::string& tae,Role role,const std::string& model={}){
  close();if(!absolute(worker)||!absolute(tae)||!valid_role(role)||(role==Role::denoise?!absolute(model):!model.empty()))return false;
  role_=role;std::vector<std::string> args{worker,name(role),tae};if(role==Role::denoise)args.push_back(model);
  return process_.start(std::move(args));
 }
 template<class Cancel>bool encode(uint32_t w,uint32_t h,std::span<const uint8_t> rgb,std::vector<float>&out,int timeout,Cancel cancel){
  Request r;r.role=uint32_t(Role::encode);r.width=w;r.height=h;return latent(r,rgb,{},out,timeout,cancel);
 }
 template<class Cancel>bool decode(uint32_t w,uint32_t h,std::span<const float> z,std::vector<uint8_t>&out,int timeout,Cancel cancel){
  out.clear();if(!geometry(w,h)||z.size()!=latent_bytes(w,h)/4||!floats_ok(z)){close();return false;}
  Request r;r.role=uint32_t(Role::decode);r.width=w;r.height=h;return exchange(r,{reinterpret_cast<const uint8_t*>(z.data()),z.size_bytes()},{},out,timeout,cancel);
 }
 template<class Cancel>bool denoise(uint32_t w,uint32_t h,std::span<const float> z,std::string_view prompt,int64_t seed,float strength,uint32_t steps,std::vector<float>&out,int timeout,Cancel cancel){
  // Input/output must be distinct allocations, as with the Rust ABI.
  if(!geometry(w,h)||z.size()!=latent_bytes(w,h)/4||!floats_ok(z)||(out.data()&&reinterpret_cast<uintptr_t>(z.data())<reinterpret_cast<uintptr_t>(out.data())+out.size()*sizeof(float)&&reinterpret_cast<uintptr_t>(out.data())<reinterpret_cast<uintptr_t>(z.data())+z.size_bytes())){out.clear();close();return false;}
  Request r;r.role=uint32_t(Role::denoise);r.width=w;r.height=h;r.seed_lo=uint32_t(seed);r.seed_hi=uint32_t(uint64_t(seed)>>32);r.strength=std::bit_cast<uint32_t>(strength);r.steps=steps;
  return latent(r,{reinterpret_cast<const uint8_t*>(z.data()),z.size_bytes()},prompt,out,timeout,cancel);
 }
 template<class Cancel>bool denoise_transition(uint32_t w,uint32_t h,std::span<const float> z,std::string_view prompt,int64_t seed,float strength,uint32_t steps,
     std::string_view target,float prompt_mix,int64_t seed_b,float noise_mix,std::vector<float>&out,int timeout,Cancel cancel){
  if(!geometry(w,h)||z.size()!=latent_bytes(w,h)/4||!floats_ok(z)||seed<0||target.size()>max_prompt||
     (noise_mix>0&&seed_b<0)||(out.data()&&reinterpret_cast<uintptr_t>(z.data())<reinterpret_cast<uintptr_t>(out.data())+out.size()*sizeof(float)&&reinterpret_cast<uintptr_t>(out.data())<reinterpret_cast<uintptr_t>(z.data())+z.size_bytes())){out.clear();close();return false;}
  if(prompt_mix==0&&noise_mix==0)return denoise(w,h,z,prompt,seed,strength,steps,out,timeout,cancel);
  Request r;r.role=uint32_t(Role::denoise);r.width=w;r.height=h;r.seed_lo=uint32_t(seed);r.seed_hi=uint32_t(uint64_t(seed)>>32);r.strength=std::bit_cast<uint32_t>(strength);r.steps=steps;
  Transition t;t.prompt=uint32_t(target.size());t.prompt_mix=std::bit_cast<uint32_t>(prompt_mix);t.noise_mix=std::bit_cast<uint32_t>(noise_mix);
  if(noise_mix>0){t.seed_lo=uint32_t(seed_b);t.seed_hi=uint32_t(uint64_t(seed_b)>>32);}
  return latent(r,{reinterpret_cast<const uint8_t*>(z.data()),z.size_bytes()},prompt,out,timeout,cancel,&t,target);
 }
};
}
