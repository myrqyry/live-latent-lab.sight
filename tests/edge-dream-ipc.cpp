#include "edge-dream/ipc.hpp"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

namespace {
int first_poll_interrupts=0, term_poll_interrupts=0, blocking_interrupts=0;
pid_t child=-1;
int polls=0;
}

extern "C" pid_t __real_waitpid(pid_t,int*,int);
extern "C" pid_t __wrap_waitpid(pid_t pid,int* status,int options){
 if(pid>0){
  child=pid;
  if(options==WNOHANG){
   ++polls;
   if(polls==1 || polls==14){
    if(polls==1)++first_poll_interrupts;
    else ++term_poll_interrupts;
    errno=EINTR;
    return -1;
   }
  }else if(!blocking_interrupts){
   ++blocking_interrupts;
   errno=EINTR;
   return -1;
  }
 }
 return __real_waitpid(pid,status,options);
}

int main(int argc,char**argv){
 if(argc==5&&std::strcmp(argv[3],"--fd")==0){
  // Force escalation past EOF and SIGTERM so the last blocking reap is tested.
  std::signal(SIGTERM,SIG_IGN);
  const sight_sketch::Header msg{sight_sketch::magic,sight_sketch::hello,0,0};
  if(!sight_sketch::send_all(std::atoi(argv[4]),&msg,sizeof(msg)))return 2;
  for(;;)pause();
 }
 std::atomic<int> socket{-1};
 sight_sketch::WorkerProcess worker(&socket);
 if(!worker.start("/proc/self/exe","fixture"))return 3;
 worker.stop();
 int status=0;
 const auto remaining=child>0?__real_waitpid(child,&status,WNOHANG):0;
 if(remaining==0&&child>0){
  // Keep the regression safe to run on broken code: clean up its leaked child.
  kill(child,SIGKILL);
  while(__real_waitpid(child,&status,0)<0&&errno==EINTR){}
 }
 if(remaining!=-1||errno!=ECHILD||socket.load()!=-1||
    first_poll_interrupts!=1||term_poll_interrupts!=1||blocking_interrupts!=1){
  std::cerr<<"EDGE_DREAM_REAP_FAILED remaining="<<remaining
           <<" first="<<first_poll_interrupts<<" after_term="<<term_poll_interrupts
           <<" blocking="<<blocking_interrupts<<'\n';
  return 4;
 }
 std::cout<<"EDGE_DREAM_EINTR_REAP_PASS\n";
}
