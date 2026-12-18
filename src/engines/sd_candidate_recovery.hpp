#pragma once
// Explicit operator acknowledgement only. Keep the journal inode and
// shared admission protocol intact; never unlink or clear on startup.
#include "common/gpu-init-admission.hpp"
#include <string_view>
#include <cstdio>
#include <dirent.h>
#include <vector>
#include <algorithm>
namespace lll::engines {
inline bool candidate_marker_name(std::string_view name){
    constexpr std::string_view tae="sd-dgl-tae-",transition="sd-dgl-transition-",suffix=".pending";
    if(name.starts_with(tae))name.remove_prefix(tae.size());
    else if(name.starts_with(transition))name.remove_prefix(transition.size());
    else return false;
    if(!name.ends_with(suffix))return false;
    name.remove_suffix(suffix.size());
    if(name.empty()||name.size()>16)return false;
    for(char c:name)if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))return false;
    return true;
}
// Read-only inspection. A locked marker is active, not an interruption.
inline int candidate_recovery_status(const char* directory, bool (*marker_name)(std::string_view)=candidate_marker_name){
    if(!directory||directory[0]!='/')return 7;
    const int fd=open(directory,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if(fd<0)return 7;
    struct stat st{};
    if(fstat(fd,&st)||st.st_uid!=geteuid()||(st.st_mode&0077)){close(fd);return 7;}
    DIR* dir=fdopendir(fd);
    if(!dir){close(fd);return 7;}
    std::vector<std::string> rows;
    int error=0;
    for(;;){
        errno=0;auto* entry=readdir(dir);
        if(!entry){error=errno;break;}
        if(!marker_name(entry->d_name))continue;
        const int file=openat(fd,entry->d_name,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
        const char* state="invalid";
        if(file>=0){
            if(!fstat(file,&st)&&S_ISREG(st.st_mode)&&st.st_uid==geteuid()&&st.st_nlink==1&&!(st.st_mode&0077)){
                if(flock(file,LOCK_SH|LOCK_NB)){
                    if(errno==EWOULDBLOCK||errno==EAGAIN)state="busy";
                }else if(!fstat(file,&st)){
                    char byte=0;
                    if(st.st_size==0)state=nullptr;
                    else if(st.st_size==1&&pread(file,&byte,1,0)==1&&byte=='1')state="pending";
                }
            }
            close(file);
        }
        if(state)rows.push_back(std::string(state)+" "+entry->d_name);
        if(rows.size()>256){error=EOVERFLOW;break;}
    }
    closedir(dir);
    if(error)return 7;
    std::sort(rows.begin(),rows.end());
    std::puts("SIGHT_SD_RECOVERY_V1");
    for(const auto& row:rows)std::puts(row.c_str());
    return 0;
}
inline int acknowledge_candidate_interruption(const char* directory,const char* marker, bool (*marker_name)(std::string_view)=candidate_marker_name){
    auto reject=[](const char* reason){std::fprintf(stderr,"Candidate recovery refused: %s\n",reason);return 7;};
    if(!directory||directory[0]!='/'||!marker||!marker_name(marker))
        return reject("expected exact candidate journal basename");
    struct Fd{int fd;~Fd(){if(fd>=0)close(fd);}};
    Fd root{open(directory,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)};
    struct stat st{};
    if(root.fd<0||fstat(root.fd,&st)||st.st_uid!=geteuid()||(st.st_mode&0077))
        return reject("private journal directory unavailable");
    lll_gpu_init::Lease admission;
    auto status=admission.try_acquire();
    if(status!=lll_gpu_init::Admission::acquired)return reject(lll_gpu_init::error(status));
    Fd file{openat(root.fd,marker,O_RDWR|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK)};
    if(file.fd<0||fstat(file.fd,&st)||!S_ISREG(st.st_mode)||st.st_uid!=geteuid()||st.st_nlink!=1||(st.st_mode&0077))
        return reject("journal missing or not a private regular file");
    if(flock(file.fd,LOCK_EX|LOCK_NB))return reject("journal is still owned");
    char byte=0;
    if(fstat(file.fd,&st)||st.st_size!=1||pread(file.fd,&byte,1,0)!=1||byte!='1')
        return reject("journal does not contain a recognized pending marker");
    if(ftruncate(file.fd,0)||fsync(file.fd))return reject("could not persist acknowledgement");
    std::fprintf(stderr,"Candidate interruption acknowledged: %s; next request will retry normally\n",marker);
    return 0;
}
}
