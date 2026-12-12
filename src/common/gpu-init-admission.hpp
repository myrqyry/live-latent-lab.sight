// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// LLL GPU initialization admission v1. Canonical source: Sight; extended
// by Sound and Soma. Separate DSOs coordinate through the same inodes.
// Worker-side cold admission and optional audio pressure; never render/audio callback.
#include <cstdlib>
#include <string>
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
namespace lll_gpu_init {
enum class Admission { acquired, busy, unavailable };
class Lease {
    enum class Kind { none, cold_writer, cold_observer, pressure_writer, pressure_observer };
    int fd_=-1;
    Kind kind_=Kind::none;
public:
    Lease()=default;
    Lease(const Lease&)=delete;
    Lease& operator=(const Lease&)=delete;
    ~Lease(){release();}
    void release() noexcept {if(fd_>=0){close(fd_);fd_=-1;}kind_=Kind::none;}
    Admission try_acquire(){return acquire(Kind::cold_writer);}
    // Momentary shared read: does not reserve GPU execution or prevent later loading.
    Admission try_observe_initialization(){return acquire(Kind::cold_observer);}
    // Exclusive publisher, shared observers: readers never contend with readers.
    Admission try_pressure(bool observer=false){
        return acquire(observer?Kind::pressure_observer:Kind::pressure_writer);
    }
private:
    Admission acquire(Kind kind){
        // Idempotent only for the exact held lease. A different request
        // must not claim success without actually acquiring that lock.
        if(fd_>=0)return kind_==kind?Admission::acquired:Admission::unavailable;
        const bool pressure=kind==Kind::pressure_writer||kind==Kind::pressure_observer;
        const char* filename=pressure?"lll-gpu-audio-pressure-v1.lock":"lll-gpu-init-v1.lock";
        const int mode=kind==Kind::cold_observer||kind==Kind::pressure_observer?LOCK_SH:LOCK_EX;
        const char* dir=std::getenv("LLL_GPU_INIT_LOCK_DIR");
        if(!dir||!*dir)dir=std::getenv("XDG_RUNTIME_DIR");
        const std::string fallback="/run/user/"+std::to_string(geteuid());
        if(!dir||!*dir)dir=fallback.c_str();
        if(*dir!='/')return Admission::unavailable;
        const int root=open(dir,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if(root<0)return Admission::unavailable;
        struct stat st{};
        if(fstat(root,&st)||st.st_uid!=geteuid()||(st.st_mode&0077)){
            close(root);return Admission::unavailable;
        }
        int fd=openat(root,filename,O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600);
        close(root);
        if(fd<0)return Admission::unavailable;
        if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_uid!=geteuid()||st.st_nlink!=1||(st.st_mode&0077)){
            close(fd);return Admission::unavailable;
        }
        if(flock(fd,mode|LOCK_NB)){
            const auto e=errno;close(fd);
            return e==EWOULDBLOCK||e==EAGAIN?Admission::busy:Admission::unavailable;
        }
        fd_=fd;kind_=kind;return Admission::acquired;
    }
};
inline const char* error(Admission a){
    return a==Admission::busy?"Shared GPU initialization busy; retry after the other model has loaded":"Shared GPU initialization lock unavailable";
}
}
