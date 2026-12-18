#include "ipc.hpp"
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
extern char** environ;

namespace sight_migan {
bool recv_all(int fd,void* ptr,size_t size){
 auto* buf=static_cast<uint8_t*>(ptr);
 while(size){
  ssize_t n=recv(fd,buf,size,0);
  if(n<=0){if(n<0&&errno==EINTR)continue;return false;}
  buf+=n;size-=size_t(n);
 }
 return true;
}
bool send_all(int fd,const void* ptr,size_t size){
 auto* buf=static_cast<const uint8_t*>(ptr);
 while(size){
  ssize_t n=send(fd,buf,size,MSG_NOSIGNAL);
  if(n<=0){if(n<0&&errno==EINTR)continue;return false;}
  buf+=n;size-=size_t(n);
 }
 return true;
}
WorkerProcess::WorkerProcess(std::atomic<int>* current_socket):current_(current_socket){}
WorkerProcess::~WorkerProcess(){stop();}
void WorkerProcess::stop(){
 if(fd_>=0){
  current_->store(-1);
  shutdown(fd_,SHUT_RDWR);
  close(fd_);
  fd_=-1;
 }
 if(pid_>0){
  int status=0;
  bool exited=false;
  for(int tries=0;tries<12;tries++){
   pid_t p=waitpid(pid_,&status,WNOHANG);
   if(p==pid_||p<0){exited=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(70));
  }
  if(!exited){
   kill(pid_,SIGTERM);
   for(int tries=0;tries<10;tries++){
    pid_t p=waitpid(pid_,&status,WNOHANG);
    if(p==pid_||p<0){exited=true;break;}
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
   }
  }
  if(!exited){kill(pid_,SIGKILL);waitpid(pid_,&status,0);}
  pid_=-1;
 }
}
bool WorkerProcess::start(const std::string& worker,const std::string& model){
 stop();
 if(worker.empty()||model.empty())return false;
 int fds[2];
 if(socketpair(AF_UNIX,SOCK_STREAM,0,fds)!=0)return false;
 // Child inherits its half; parent socket doesn't leak to unrelated exec.
 fcntl(fds[0],F_SETFD,FD_CLOEXEC);
 std::string child_fd=std::to_string(fds[1]);
 char* argv[]={const_cast<char*>(worker.c_str()),
               const_cast<char*>("--model"),const_cast<char*>(model.c_str()),
               const_cast<char*>("--fd"),child_fd.data(),nullptr};
 posix_spawn_file_actions_t actions;
 posix_spawn_file_actions_init(&actions);
 posix_spawn_file_actions_addclose(&actions,fds[0]);
 const int err=posix_spawn(&pid_,worker.c_str(),&actions,nullptr,argv,environ);
 posix_spawn_file_actions_destroy(&actions);
 close(fds[1]);
 if(err!=0){close(fds[0]);pid_=-1;return false;}
 fd_=fds[0];
 current_->store(fd_);
 timeval tv{};tv.tv_sec=8;
 setsockopt(fd_,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
 setsockopt(fd_,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv));
 Header msg{};
 if(!recv_all(fd_,&msg,sizeof(msg)) || msg.magic!=magic ||
    msg.kind!=hello || msg.bytes!=0){
  stop();return false;
 }
 tv.tv_sec=5;
 setsockopt(fd_,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
 setsockopt(fd_,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv));
 return true;
}
bool WorkerProcess::inpaint(const std::vector<uint8_t>& rgba,
                            const std::vector<uint8_t>& mask,
                            std::vector<uint8_t>& output){
 if(fd_<0||rgba.size()!=rgba_bytes||mask.size()!=mask_bytes)return false;
 Header msg{magic,request,++next_seq_,uint32_t(rgba_bytes+mask_bytes)};
 if(!send_all(fd_,&msg,sizeof(msg)) || !send_all(fd_,rgba.data(),rgba.size()) ||
    !send_all(fd_,mask.data(),mask.size()))return false;
 Header reply{};
 if(!recv_all(fd_,&reply,sizeof(reply)) ||
    reply.magic!=magic||reply.kind!=result||reply.seq!=msg.seq||
    reply.bytes!=rgba_bytes)return false;
 output.resize(rgba_bytes);
 return recv_all(fd_,output.data(),output.size());
}
}
