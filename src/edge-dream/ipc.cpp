#include "ipc.hpp"
#include <cerrno>
#include <cmath>
#include <chrono>
#include <fcntl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
extern char** environ;

namespace sight_sketch {
namespace {
pid_t wait_for_child(pid_t pid,int* status,int options){
 pid_t result;
 do {
  result=waitpid(pid,status,options);
 }while(result<0&&errno==EINTR);
 return result;
}
}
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
WorkerProcess::~WorkerProcess(){stop();}
void WorkerProcess::interrupt(){
 std::lock_guard lock(socket_mutex_);
 interrupted_=true;
 if(fd_>=0)shutdown(fd_,SHUT_RDWR);
}
void WorkerProcess::stop(){
 {
  std::lock_guard lock(socket_mutex_);
  if(fd_>=0){
   shutdown(fd_,SHUT_RDWR);
   close(fd_);
   fd_=-1;
  }
 }
 if(pid_>0){
  int status=0;
  bool exited=false;
  for(int tries=0;tries<12;tries++){
   pid_t p=wait_for_child(pid_,&status,WNOHANG);
   if(p==pid_||p<0){exited=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(70));
  }
  if(!exited){
   kill(pid_,SIGTERM);
   for(int tries=0;tries<10;tries++){
    pid_t p=wait_for_child(pid_,&status,WNOHANG);
    if(p==pid_||p<0){exited=true;break;}
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
   }
  }
  if(!exited){kill(pid_,SIGKILL);wait_for_child(pid_,&status,0);}
  pid_=-1;
 }
}
bool WorkerProcess::start(const std::string& worker,const std::string& model){
 stop();
 if(worker.empty()||model.empty())return false;
 {
  std::lock_guard lock(socket_mutex_);
  if(interrupted_)return false;
 }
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
 bool cancelled;
 {
  std::lock_guard lock(socket_mutex_);
  fd_=fds[0];
  cancelled=interrupted_;
 }
 if(cancelled){stop();return false;}
 timeval tv{};tv.tv_sec=30;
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
bool WorkerProcess::generate(const std::vector<uint8_t>& rgba,
                             uint32_t width,uint32_t height,uint32_t mode,
                             uint32_t threshold,std::vector<uint8_t>& output){
 if(fd_<0||!valid_frame_size(width,height)||mode>1||threshold>255)return false;
 const size_t n=size_t(width)*height*4;
 if(n!=rgba.size())return false;
 Header req{magic,request,++next_seq_,uint32_t(16+n)};
 const uint32_t params[4]={width,height,mode,threshold};
 if(!send_all(fd_,&req,sizeof(req))||
    !send_all(fd_,params,sizeof(params))||
    !send_all(fd_,rgba.data(),n))return false;
 Header reply{};
 uint32_t got_dims[2]{};
 if(!recv_all(fd_,&reply,sizeof(reply)) ||
    reply.magic!=magic||reply.kind!=result||reply.seq!=req.seq||
    reply.bytes!=n+sizeof(got_dims)||
    !recv_all(fd_,got_dims,sizeof(got_dims))||
    got_dims[0]!=width||got_dims[1]!=height)return false;
 output.resize(n);
 return recv_all(fd_,output.data(),n);
}
}
