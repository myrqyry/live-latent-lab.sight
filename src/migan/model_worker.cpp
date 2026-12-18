#include "ipc.hpp"
#include <visp/vision.h>
#include <visp/image.h>
#include <visp/ml.h>
#include <cstdlib>
#include <iostream>
#include <exception>
#include <string>
#include <vector>
#include <unistd.h>
using namespace sight_migan;
int main(int argc,char** argv){
 if(argc!=5||std::string(argv[1])!="--model"||
    std::string(argv[3])!="--fd")return 2;
 const std::string path=argv[2];
 const int fd=std::atoi(argv[4]);
 if(fd<3||path.empty())return 3;
 // Deterministic failure injection exercised in isolated OBS integration test.
 if(std::getenv("SIGHT_MIGAN_WORKER_SIMULATE_CRASH"))_exit(47);
 try{
  auto backend=visp::backend_init(visp::backend_type::gpu);
  auto model=visp::migan_load_model(path.c_str(),backend);
  Header ready{magic,hello,0,0};
  if(!send_all(fd,&ready,sizeof(ready)))return 4;
  while(true){
   Header job{};
   if(!recv_all(fd,&job,sizeof(job)))break;
   if(job.magic!=magic||job.kind!=request||
      job.bytes!=rgba_bytes+mask_bytes)break;
   std::vector<uint8_t> frame(rgba_bytes);
   std::vector<uint8_t> mask(mask_bytes);
   if(!recv_all(fd,frame.data(),frame.size())||
      !recv_all(fd,mask.data(),mask.size()))break;
   try{
    visp::image_view source({side,side},visp::image_format::rgba_u8,frame.data());
    visp::image_view matte({side,side},visp::image_format::alpha_u8,mask.data());
    auto inpainted=visp::migan_compute(model,source,matte);
    if(inpainted.extent[0]!=side||inpainted.extent[1]!=side||
       inpainted.format!=visp::image_format::rgba_u8||!inpainted.data)break;
    Header reply{magic,result,job.seq,uint32_t(rgba_bytes)};
    if(!send_all(fd,&reply,sizeof(reply))||
       !send_all(fd,inpainted.data.get(),rgba_bytes))break;
   }catch(const std::exception& e){
    std::cerr<<"[MI-GAN worker] Frame failed: "<<e.what()<<"\n";
    Header fail{magic,result,job.seq,0};
    send_all(fd,&fail,sizeof(fail));
    break;
   }
  }
  close(fd);
  return 0;
 }catch(const std::exception& e){
  std::cerr<<"[MI-GAN worker] Startup failed: "<<e.what()<<"\n";
  close(fd);
  return 5;
 }
}
