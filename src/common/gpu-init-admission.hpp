#pragma once
// LLL GPU initialization admission v1. Keep this protocol identical in
// Sight and Sound: separate DSOs must coordinate through the same inode.
// Worker-side cold starts only; no inference or render/audio callback lock.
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
    int fd_=-1;
public:
    Lease()=default;
    Lease(const Lease&)=delete;
    Lease& operator=(const Lease&)=delete;
    ~Lease(){release();}
    void release() noexcept {if(fd_>=0){close(fd_);fd_=-1;}}
    Admission try_acquire(){
        if(fd_>=0)return Admission::acquired;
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
        int fd=openat(root,"lll-gpu-init-v1.lock",O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600);
        close(root);
        if(fd<0)return Admission::unavailable;
        if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_uid!=geteuid()||st.st_nlink!=1||(st.st_mode&0077)){
            close(fd);return Admission::unavailable;
        }
        if(flock(fd,LOCK_EX|LOCK_NB)){
            const auto e=errno;close(fd);
            return e==EWOULDBLOCK||e==EAGAIN?Admission::busy:Admission::unavailable;
        }
        fd_=fd;return Admission::acquired;
    }
};
inline const char* error(Admission a){
    return a==Admission::busy?"Shared GPU initialization busy; retry after the other model has loaded":"Shared GPU initialization lock unavailable";
}
}
