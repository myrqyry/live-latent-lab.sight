#include "core/gguf_diffusion_client.hpp"
#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
using namespace sight::ggufwire;
int main(int argc,char**argv){
 if(argc!=6)return 2;
 std::vector<uint8_t> rgb(256*256*3),out,first;
 for(unsigned y=0;y<256;++y)for(unsigned x=0;x<256;++x){
  const auto i=(y*256+x)*3;
  rgb[i]=uint8_t(x);rgb[i+1]=uint8_t(y);rgb[i+2]=uint8_t(((x/32+y/32)%2)*180+30);
 }
 Request r;r.width=r.height=256;r.steps=4;r.seed_lo=42;
 r.cfg=std::bit_cast<uint32_t>(1.2f);r.strength=std::bit_cast<uint32_t>(.65f);
 const std::string prompt="cinematic illustration, detailed landscape, warm colors";
 auto call=[&](std::span<const uint8_t>input,std::string_view text,bool cancelled){
  return generate(argv[1],argv[2],argv[3],argv[4],"2",argv[5],r,input,text,"",out,90000,[&]{return cancelled;});
 };
 assert(!call(rgb,"<lora:invalid>",false)&&out.empty());
 assert(!call(rgb,prompt,true)&&out.empty());
 assert(call(rgb,prompt,false));assert(out.size()==rgb.size()&&out!=rgb);
 first=out;
 assert(call(rgb,prompt,false)&&out==first);
 assert(call({},prompt,false)&&out.size()==rgb.size()&&out!=first&&std::set<uint8_t>(out.begin(),out.end()).size()>16);
 assert(!generate(argv[1],"/nonexistent/model.gguf",argv[3],argv[4],"2",argv[5],r,rgb,prompt,"",out,10000,[]{return false;})&&out.empty());
 // Only completed/handled operations occurred, no pending byte.
 for(auto&f:std::filesystem::directory_iterator(argv[5]))assert(f.file_size()==0);
 std::cout<<"SIGHT_GGUF_IMAGE_WORKER_PASS=1 img2img=1 txt2img=1 repeat=1 malformed=1 pre_cancel=1 missing_model=1 journal_clear=1\n";
}
