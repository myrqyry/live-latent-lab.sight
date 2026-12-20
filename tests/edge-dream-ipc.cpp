#include "edge-dream/ipc.hpp"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <latch>
#include <spawn.h>
#include <sys/socket.h>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

namespace {
int first_poll_interrupts=0, term_poll_interrupts=0, blocking_interrupts=0;
pid_t child=-1;
int polls=0;
enum class CancelAt { None, BeforePublish, DuringHello };
CancelAt cancel_at=CancelAt::None;
struct Gate {std::latch entered{1}, resume{1};};
Gate* gate=nullptr;
pid_t cancel_child=-1;
}

extern "C" int __real_posix_spawn(pid_t*,const char*,const posix_spawn_file_actions_t*,
 const posix_spawnattr_t*,char* const[],char* const[]);
extern "C" int __wrap_posix_spawn(pid_t* pid,const char* path,const posix_spawn_file_actions_t* actions,
 const posix_spawnattr_t* attributes,char* const argv[],char* const env[]){
 const int rc=__real_posix_spawn(pid,path,actions,attributes,argv,env);
 if(rc==0&&cancel_at!=CancelAt::None){
  cancel_child=*pid;
  if(cancel_at==CancelAt::BeforePublish){gate->entered.count_down();gate->resume.wait();}
 }
 return rc;
}
extern "C" ssize_t __real_recv(int,void*,size_t,int);
extern "C" ssize_t __wrap_recv(int fd,void* data,size_t size,int flags){
 if(cancel_at==CancelAt::DuringHello){gate->entered.count_down();gate->resume.wait();}
 return __real_recv(fd,data,size,flags);
}

extern "C" pid_t __real_waitpid(pid_t,int*,int);
extern "C" pid_t __wrap_waitpid(pid_t pid,int* status,int options){
 if(pid>0&&cancel_at==CancelAt::None){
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

namespace {
bool cancellation_test(CancelAt at){
 Gate events;
 gate=&events;
 cancel_at=at;
 cancel_child=-1;
 sight_sketch::WorkerProcess worker;
 bool started=false;
 std::thread startup([&]{started=worker.start("/proc/self/exe","no-hello");});
 events.entered.wait();
 worker.interrupt();
 events.resume.count_down();
 startup.join();
 int status=0;
 if(started||cancel_child<=0||__real_waitpid(cancel_child,&status,WNOHANG)!=-1||errno!=ECHILD)
  return false;
 // An interrupted instance is permanently retired, including subsequent starts.
 const auto pid=cancel_child;
 return !worker.start("/proc/self/exe","no-hello")&&cancel_child==pid;
}
}
int main(int argc,char**argv){
 if(argc==5&&std::strcmp(argv[3],"--fd")==0){
  if(std::strcmp(argv[2],"no-hello")==0){
   char byte;
   return __real_recv(std::atoi(argv[4]),&byte,1,0)==0?0:1;
  }
  // Force escalation past EOF and SIGTERM so the last blocking reap is tested.
  std::signal(SIGTERM,SIG_IGN);
  const sight_sketch::Header msg{sight_sketch::magic,sight_sketch::hello,0,0};
  if(!sight_sketch::send_all(std::atoi(argv[4]),&msg,sizeof(msg)))return 2;
  for(;;)pause();
 }
 if(argc==2&&std::strcmp(argv[1],"cancel")==0){
  if(!cancellation_test(CancelAt::BeforePublish)){
   std::cerr<<"EDGE_DREAM_CANCEL_BEFORE_PUBLISH_FAILED\n";return 5;
  }
  if(!cancellation_test(CancelAt::DuringHello)){
   std::cerr<<"EDGE_DREAM_CANCEL_DURING_HELLO_FAILED\n";return 6;
  }
  std::cout<<"EDGE_DREAM_CANCEL_AND_REAP_PASS\n";return 0;
 }
 sight_sketch::WorkerProcess worker;
 if(!worker.start("/proc/self/exe","fixture"))return 3;
 worker.stop();
 int status=0;
 const auto remaining=child>0?__real_waitpid(child,&status,WNOHANG):0;
 if(remaining==0&&child>0){
  // Keep the regression safe to run on broken code: clean up its leaked child.
  kill(child,SIGKILL);
  while(__real_waitpid(child,&status,0)<0&&errno==EINTR){}
 }
 if(remaining!=-1||errno!=ECHILD||
    first_poll_interrupts!=1||term_poll_interrupts!=1||blocking_interrupts!=1){
  std::cerr<<"EDGE_DREAM_REAP_FAILED remaining="<<remaining
           <<" first="<<first_poll_interrupts<<" after_term="<<term_poll_interrupts
           <<" blocking="<<blocking_interrupts<<'\n';
  return 4;
 }
 std::cout<<"EDGE_DREAM_EINTR_REAP_PASS\n";
}
