#include "core/sd_latent_wire.hpp"
#include "sight_latent_v1.h"
#include <unistd.h>
#include <sys/prctl.h>
#include <signal.h>
#include <fcntl.h>
#include <cerrno>
#include <cstring>
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
using namespace sight::sdwire;
static bool transfer(int fd,void* data,size_t n,bool write_mode){
 auto*p=static_cast<uint8_t*>(data);
 while(n){ssize_t got=write_mode?write(fd,p,n):read(fd,p,n);if(got<0&&errno==EINTR)continue;if(got<=0)return false;p+=got;n-=size_t(got);}
 return true;
}
int main(int argc,char**argv){
 // Keep binary replies on a private descriptor; upstream progress
 // messages may use stdout, so send all ordinary stdout to stderr.
 const auto parent=getppid();
 if(prctl(PR_SET_PDEATHSIG,SIGTERM)||getppid()!=parent||parent==1)return 2;
 signal(SIGPIPE,SIG_IGN);

 if(argc<3||argv[2][0]!='/')return 2;
 Role role=std::string(argv[1])=="encode"?Role::encode:std::string(argv[1])=="decode"?Role::decode:std::string(argv[1])=="denoise"?Role::denoise:Role(0);
 if(!valid_role(role)||argc!=(role==Role::denoise?4:3)||(role==Role::denoise&&argv[3][0]!='/'))return 2;
 int output=fcntl(STDOUT_FILENO,F_DUPFD_CLOEXEC,3);if(output<0||dup2(STDERR_FILENO,STDOUT_FILENO)<0)return 2;
 std::unique_ptr<sight_tae_ctx_t,decltype(&sight_tae_free_v1)> tae(nullptr,sight_tae_free_v1);
 std::unique_ptr<sd_ctx_t,decltype(&sd_ctx_free)> sd(nullptr,sd_ctx_free);
 using Tensor=std::unique_ptr<sd_tensor_t,decltype(&sd_tensor_free)>;
 // Initialize lazily only after receiving a valid first request.
 for(uint32_t sequence=1;sequence;sequence++){
  Request r{};if(!transfer(STDIN_FILENO,&r,sizeof(r),false))return 0;
  if(!valid(r,role,sequence))return 3;
  std::vector<uint8_t> bytes(r.payload);std::string prompt(r.prompt,'\0');
  if(!transfer(STDIN_FILENO,bytes.data(),bytes.size(),false)||!transfer(STDIN_FILENO,prompt.data(),prompt.size(),false)||prompt.find('\0')!=std::string::npos)return 3;
  Transition transition;std::string target;
  if(r.magic==transition_magic){
#ifndef SIGHT_HAVE_SD_LATENT_TRANSITIONS
   return 3;
#else
   if((r.seed_hi&0x80000000u)||!transfer(STDIN_FILENO,&transition,sizeof(transition),false)||!valid(transition))return 3;
   target.resize(transition.prompt);
   if(!transfer(STDIN_FILENO,target.data(),target.size(),false)||target.find('\0')!=target.npos)return 3;
#endif
  }
  const int64_t rgb_shape[]={3,r.width,r.height},z_shape[]={r.width/8,r.height/8,4,1};
  if(role!=Role::encode){
   for(size_t i=0;i<bytes.size();i+=4){float v;memcpy(&v,bytes.data()+i,4);if(!std::isfinite(v)||std::abs(v)>64.f)return 3;}
  }
  if(role==Role::denoise&&!sd){
   auto opt=std::unique_ptr<sd_ctx_opt_t,decltype(&sd_opt_free)>(sd_ctx_opt_create(),sd_opt_free);
   sd_ctx_t* raw=nullptr;
   if(!opt||sd_opt_set_string(opt.get(),"model_path",argv[3])!=SD_STATUS_OK||
    sd_opt_set_string(opt.get(),"taesd_path",argv[2])!=SD_STATUS_OK||
    sd_opt_set_string(opt.get(),"backend","CUDA0")!=SD_STATUS_OK||sd_ctx_create(opt.get(),&raw)!=SD_STATUS_OK||!raw)return 4;
   sd.reset(raw);
  }else if(role!=Role::denoise&&!tae){
   sight_tae_ctx_t* raw=nullptr;if(sight_tae_create_v1(argv[2],"CUDA0",&raw)!=SD_STATUS_OK||!raw)return 4;tae.reset(raw);
  }
  Tensor in(sd_tensor_create(role==Role::encode?SD_TENSOR_U8:SD_TENSOR_F32,role==Role::encode?3:4,role==Role::encode?rgb_shape:z_shape,bytes.data(),bytes.size()),sd_tensor_free);
  if(!in)return 4;
  sd_tensor_t* raw=nullptr;sd_status_t status;
  if(role==Role::encode)status=sight_tae_encode_v1(tae.get(),in.get(),&raw);
  else if(role==Role::decode)status=sight_tae_decode_v1(tae.get(),in.get(),&raw);
#ifdef SIGHT_HAVE_SD_LATENT_TRANSITIONS
  else if(r.magic==transition_magic)status=sight_sd_denoise_transition_v1(sd.get(),in.get(),prompt.c_str(),std::bit_cast<int64_t>((uint64_t(r.seed_hi)<<32)|r.seed_lo),std::bit_cast<float>(r.strength),r.steps,
      target.c_str(),std::bit_cast<float>(transition.prompt_mix),std::bit_cast<int64_t>((uint64_t(transition.seed_hi)<<32)|transition.seed_lo),std::bit_cast<float>(transition.noise_mix),&raw);
#endif
  else status=sight_sd_denoise_latent_v1(sd.get(),in.get(),prompt.c_str(),std::bit_cast<int64_t>((uint64_t(r.seed_hi)<<32)|r.seed_lo),std::bit_cast<float>(r.strength),r.steps,&raw);
  Tensor out(raw,sd_tensor_free);
  Reply reply{r.magic,r.role,sequence,r.width,r.height,output_size(role,r.width,r.height)};
  if(status!=SD_STATUS_OK||!out||sd_tensor_byte_size(out.get())!=reply.payload||sd_tensor_type(out.get())!=(role==Role::decode?SD_TENSOR_U8:SD_TENSOR_F32))return 5;
  const auto* expected=role==Role::decode?rgb_shape:z_shape;
  const size_t rank=role==Role::decode?3:4;
  if(sd_tensor_rank(out.get())!=rank)return 5;
  for(size_t i=0;i<rank;i++)if(sd_tensor_dim(out.get(),i)!=expected[i])return 5;
  if(role!=Role::decode){
   auto* values=static_cast<const float*>(sd_tensor_data(out.get()));
   if(!std::all_of(values,values+reply.payload/4,[](float v){return std::isfinite(v)&&std::abs(v)<=64.f;}))return 5;
  }
  if(!transfer(output,&reply,sizeof(reply),true)||!transfer(output,const_cast<void*>(sd_tensor_data(out.get())),reply.payload,true))return 6;
 }
 return 0;
}
