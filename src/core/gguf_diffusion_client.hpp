#pragma once
#include "core/gguf_diffusion_wire.hpp"
#include "core/neural_render_process.hpp"
#include <cstring>
#include <span>
namespace sight::ggufwire {
// One request per process: no background GPU residency after completion.
inline bool absolute(const std::string& s){return !s.empty()&&s[0]=='/'&&s.find('\0')==s.npos;}
template<class Cancel>bool generate(const std::string& worker,const std::string& model,const std::string& tae,
 const std::string& mode,const std::string& budget,const std::string& journal,Request r,
 std::span<const uint8_t> input,std::string_view prompt,std::string_view negative,
 std::vector<uint8_t>&out,int timeout,Cancel cancel){
 if(!absolute(worker)||!absolute(model)||!absolute(tae)||!absolute(journal)||
    (mode!="resident"&&mode!="offload"&&mode!="stream")||(budget!="2"&&budget!="3"&&budget!="4")||
    input.size()>512*512*3||!plain_prompt(prompt)||!plain_prompt(negative)||cancel()){
    out.clear();return false;
 }
 r.prompt=uint32_t(prompt.size());r.negative=uint32_t(negative.size());r.payload=uint32_t(input.size());
 if(!valid(r)){out.clear();return false;}
 std::vector<uint8_t> bytes(sizeof(r)+input.size()+prompt.size()+negative.size()),response;
 auto*tail=bytes.data();memcpy(tail,&r,sizeof(r));tail+=sizeof(r);
 if(!input.empty()){memcpy(tail,input.data(),input.size());tail+=input.size();}
 if(!prompt.empty()){memcpy(tail,prompt.data(),prompt.size());tail+=prompt.size();}
 if(!negative.empty())memcpy(tail,negative.data(),negative.size());
 out.clear();
 nr::Process process;
 if(!process.start({worker,model,tae,mode,budget,journal}))return false;
 if(!process.exchange_framed(bytes,response,timeout,cancel,sizeof(Reply),[&](const auto&header)->std::optional<size_t>{
     Reply p{};memcpy(&p,header.data(),sizeof(p));
     if(!valid_reply(p,r))return {};
     return p.payload;
 })||cancel())return false;
 out.assign(response.begin()+sizeof(Reply),response.end());return true;
}
}
