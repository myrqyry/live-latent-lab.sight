// Separate process for the pinned struct API. No OBS/library symbol mixing.
#include "core/gguf_diffusion_wire.hpp"
#include "engines/gguf_diffusion_contract.hpp"
#include "common/gpu-init-admission.hpp"
#include "common/initialization-guard.hpp"
#include "engines/sd_candidate_recovery.hpp"
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <signal.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace sight::ggufwire;
namespace fs=std::filesystem;
static bool transfer(int fd,void*data,size_t n,bool writing=false){
 auto*p=static_cast<uint8_t*>(data);
 while(n){ssize_t got=writing?write(fd,p,n):read(fd,p,n);if(got<0&&errno==EINTR)continue;if(got<=0)return false;p+=got;n-=size_t(got);}
 return true;
}
static bool peer_alive(){
 pollfd p{STDIN_FILENO,POLLRDHUP,0};int r=poll(&p,1,0);
 return r>=0&&!(p.revents&(POLLRDHUP|POLLHUP|POLLERR|POLLNVAL));
}
struct State {sd_ctx_t* ctx=nullptr;bool sd1=false;};
static void progress(int,int,float,void*p){
 auto&s=*static_cast<State*>(p);
 if(s.ctx&&!peer_alive())sd_cancel_generation(s.ctx,SD_CANCEL_ALL);
}
static void log_message(sd_log_level_t,const char*msg,void*p){
 if(!msg)return;
 if(strstr(msg,"Version: SD 1.x "))static_cast<State*>(p)->sd1=true;
 // Do not log prompts or model-generated text from the worker.
}
struct Images{
 sd_image_t* data=nullptr;int count=0;
 ~Images(){if(data)free_sd_images(data,count);}
};
static bool marker_name(std::string_view name){
 constexpr std::string_view prefix="gguf-image-",suffix=".pending";
 if(!name.starts_with(prefix)||!name.ends_with(suffix))return false;
 name.remove_prefix(prefix.size());name.remove_suffix(suffix.size());
 if(name.empty()||name.size()>16)return false;
 for(char c:name)if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))return false;
 return true;
}
static void require(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
static std::vector<uint8_t> run(char**argv,const Request&r,std::vector<uint8_t>&input,const std::string&prompt,const std::string&negative){
 using namespace sight::gguf_diffusion;
 require(std::string_view(sd_commit())=="543a810","wrong runtime");
 require(valid_mode(argv[3])&&valid_budget(argv[4]),"invalid mode or budget");
 struct stat st{};
 require(argv[5][0]=='/'&&!lstat(argv[5],&st)&&S_ISDIR(st.st_mode)&&st.st_uid==geteuid()&&!(st.st_mode&0077),"private journal required");
 require(argv[1][0]=='/'&&argv[2][0]=='/',"absolute model paths required");
 lll_gpu_init::Lease lease;auto admitted=lease.try_acquire();
 require(admitted==lll_gpu_init::Admission::acquired,lll_gpu_init::error(admitted));
 size_t free=0,total=0;
 require(cudaSetDevice(0)==cudaSuccess&&cudaMemGetInfo(&free,&total)==cudaSuccess&&
     free>=(size_t(argv[4][0]-'0')+1)*1024*1024*1024,"insufficient CUDA headroom");
 std::string identity="gguf-image-worker/543a810/CUDA0/"+std::string(argv[3])+"/"+argv[4]+"/";
 require(sight::initialization::append_identity(identity,argv[1])&&sight::initialization::append_identity(identity,argv[2]),"model identity unavailable");
 sight::initialization::InitGuard guard;std::string error;
 if(!guard.begin(argv[5],identity,error,"gguf-image-","GGUF image worker"))throw std::runtime_error(error);
 require(peer_alive(),"client disconnected");
 State state;
 sd_set_log_callback(log_message,&state);
 sd_set_progress_callback(progress,&state);
 struct Clear{~Clear(){sd_set_progress_callback(nullptr,nullptr);sd_set_log_callback(nullptr,nullptr);}}clear;
 sd_ctx_params_t cp;sd_ctx_params_init(&cp);apply_context(cp,argv[3],argv[4]);
 cp.model_path=argv[1];cp.taesd_path=argv[2];
 std::unique_ptr<sd_ctx_t,decltype(&free_sd_ctx)> ctx(new_sd_ctx(&cp),free_sd_ctx);
 require(bool(ctx)&&state.sd1&&sd_ctx_supports_image_generation(ctx.get()),"worker requires SD 1.x image checkpoint");
 state.ctx=ctx.get();require(peer_alive(),"client disconnected");
 sd_img_gen_params_t p;sd_img_gen_params_init(&p);
 p.width=r.width;p.height=r.height;p.seed=int64_t((uint64_t(r.seed_hi)<<32)|r.seed_lo);
 p.prompt=prompt.c_str();p.negative_prompt=negative.c_str();
 p.strength=std::bit_cast<float>(r.strength);p.sample_params.guidance.txt_cfg=std::bit_cast<float>(r.cfg);
 p.sample_params.sample_steps=r.steps;p.sample_params.sample_method=LCM_SAMPLE_METHOD;p.sample_params.scheduler=LCM_SCHEDULER;
 if(!input.empty())p.init_image={r.width,r.height,3,input.data()};
 Images output;require(generate_image(ctx.get(),&p,&output.data,&output.count)&&peer_alive(),"generation failed or cancelled");
 require(valid_image(output.data,output.count,r.width,r.height),"invalid generated image");
 std::vector<uint8_t> result(output.data[0].data,output.data[0].data+rgb_bytes(r.width,r.height));
 state.ctx=nullptr;
 return result; // release context, clear journal and lease before publishing.
}
int main(int argc,char**argv){
 if(argc==2&&std::string_view(argv[1])=="--runtime-info"){std::printf("SIGHT_GGUF_IMAGE_V1 commit=%s\n",sd_commit());return 0;}
 if(argc==3&&std::string_view(argv[1])=="--recovery-status")
  return lll::engines::candidate_recovery_status(argv[2],marker_name);
 if(argc==4&&std::string_view(argv[1])=="--acknowledge-interruption")
  return lll::engines::acknowledge_candidate_interruption(argv[2],argv[3],marker_name);
 if(argc!=6)return 2;
 const auto parent=getppid();if(prctl(PR_SET_PDEATHSIG,SIGTERM)||getppid()!=parent||parent==1)return 2;
 signal(SIGPIPE,SIG_IGN);
 int fd=fcntl(STDOUT_FILENO,F_DUPFD_CLOEXEC,3);if(fd<0||dup2(STDERR_FILENO,STDOUT_FILENO)<0)return 2;
 try{
  Request r;require(transfer(STDIN_FILENO,&r,sizeof(r))&&valid(r),"invalid request");
  std::vector<uint8_t> input(r.payload);std::string prompt(r.prompt,'\0'),negative(r.negative,'\0');
  require(transfer(STDIN_FILENO,input.data(),input.size())&&transfer(STDIN_FILENO,prompt.data(),prompt.size())&&transfer(STDIN_FILENO,negative.data(),negative.size()),"truncated request");
  require(plain_prompt(prompt)&&plain_prompt(negative),"unsupported prompt syntax");
  auto pixels=run(argv,r,input,prompt,negative);
  Reply p{magic,r.width,r.height,uint32_t(pixels.size())};
  require(transfer(fd,&p,sizeof(p),true)&&transfer(fd,pixels.data(),pixels.size(),true),"reply failed");
  close(fd);return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"[Sight GGUF image] %s\n",e.what());close(fd);return 1;}
}
