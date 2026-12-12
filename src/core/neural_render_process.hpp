#pragma once
// Linux-only, private socket transport to a trusted local Python worker.
// No shell, network, scene-controlled executable, or inherited stdin/stdout.
#include "../runtime/posix-child.hpp"
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
extern char **environ;

namespace sight::nr {
class Process {
    int fd_=-1;
    starter::runtime::PosixChild child_;
public:
    Process()=default;
    Process(const Process&)=delete;
    Process& operator=(const Process&)=delete;
    ~Process(){close();}
    void close() {
        if(fd_>=0){::close(fd_);fd_=-1;}
        int status=0;
        if(child_.wait_for(status,std::chrono::milliseconds(200))==starter::runtime::ChildState::running)
            child_.stop(std::chrono::milliseconds(200));
    }
    bool start(std::vector<std::string> args) {
        close();
        if(args.empty()||args[0].empty()||args[0][0]!='/')return false;
        int pair[2];
        if(socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,pair))return false;
        if(pair[0]<3||pair[1]<3){::close(pair[0]);::close(pair[1]);return false;}
        posix_spawn_file_actions_t actions;
        if(posix_spawn_file_actions_init(&actions)){::close(pair[0]);::close(pair[1]);return false;}
        int rc=posix_spawn_file_actions_adddup2(&actions,pair[1],STDIN_FILENO);
        if(!rc)rc=posix_spawn_file_actions_adddup2(&actions,pair[1],STDOUT_FILENO);
        if(!rc)rc=posix_spawn_file_actions_addclose(&actions,pair[0]);
        if(!rc)rc=posix_spawn_file_actions_addclose(&actions,pair[1]);
        std::vector<char*> argv;
        for(auto &a:args)argv.push_back(a.data());
        argv.push_back(nullptr);
        pid_t pid=-1;
        if(!rc)rc=posix_spawn(&pid,argv[0],&actions,nullptr,argv.data(),environ);
        posix_spawn_file_actions_destroy(&actions);
        ::close(pair[1]);
        if(rc){::close(pair[0]);return false;}
        child_.adopt(pid);
        fd_=pair[0];
        int flags=fcntl(fd_,F_GETFL);
        if(flags<0||fcntl(fd_,F_SETFL,flags|O_NONBLOCK)<0){close();return false;}
        return true;
    }
    template<class Cancel>
    bool exchange(const std::vector<uint8_t>& in,std::vector<uint8_t>& out,
                  int timeout_ms,Cancel cancelled,size_t response_size=0) {
        if(fd_<0||in.empty())return false;
        auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms);
        auto transfer=[&](const uint8_t *sendbuf,uint8_t *recvbuf,size_t n) {
            size_t offset=0;
            while(offset<n) {
                if(cancelled()||std::chrono::steady_clock::now()>=deadline)return false;
                pollfd p{fd_,short(sendbuf?POLLOUT:POLLIN),0};
                int r=poll(&p,1,50);
                if(r<0&&errno==EINTR)continue;
                if(r<0)return false;
                if(!r)continue;
                if(!(p.revents&p.events))return false;
                ssize_t amount=sendbuf?
                    send(fd_,sendbuf+offset,n-offset,MSG_NOSIGNAL):
                    recv(fd_,recvbuf+offset,n-offset,0);
                if(amount<0&&(errno==EINTR||errno==EAGAIN||errno==EWOULDBLOCK))continue;
                if(amount<=0)return false;
                offset+=size_t(amount);
            }
            return true;
        };
        out.resize(response_size?response_size:in.size());
        return transfer(in.data(),nullptr,in.size())&&transfer(nullptr,out.data(),out.size());
    }
};
} // namespace sight::nr
