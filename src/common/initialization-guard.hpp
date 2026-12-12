// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <filesystem>
#include <string>
#include <cstdint>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sstream>
namespace sight::initialization {
// Keep the inode in place: unlinking a lock file while another process is
// opening it could permit two owners. Empty = completed, nonempty = pending.
// A process crash releases flock but leaves the fsynced pending byte.
// Single-use, worker-side scope only. Normal returns clear the marker even
// when model loading fails; interrupted processes leave it pending.
class InitGuard {
    int fd_=-1;
    bool begun_=false;
    struct Attempt {
        int fd=-1;
        ~Attempt(){if(fd>=0)close(fd);}
        int release(){const auto value=fd;fd=-1;return value;}
    };
    std::string interrupted_marker_;
public:
    InitGuard()=default;
    InitGuard(const InitGuard&)=delete;
    InitGuard& operator=(const InitGuard&)=delete;
    ~InitGuard(){
        if(fd_<0)return;
        if(ftruncate(fd_,0)==0)fsync(fd_);
        close(fd_);
    }
    const std::string& interrupted_marker()const{return interrupted_marker_;}
    bool begin(const std::filesystem::path& dir,const std::string& identity,std::string& error,
               const std::string& prefix,const std::string& label,const std::string& retry_marker={}){
        if(begun_){error=label+" initialization guard is single-use";return false;}
        begun_=true;
        std::error_code ec;
        if(dir.empty()){error=label+" initialization guard directory unavailable";return false;}
        std::filesystem::create_directories(dir,ec);
        if(ec){error="Cannot create "+label+" initialization guard directory: "+ec.message();return false;}
        // Stable, local fingerprint; not a cryptographic integrity check.
        uint64_t hash=14695981039346656037ull;
        for(unsigned char c:identity){hash^=c;hash*=1099511628211ull;}
        std::ostringstream name;name<<prefix<<std::hex<<hash<<".pending";
        const auto path=dir/name.str();
        if(!retry_marker.empty()&&retry_marker!=path.string()){error="Initialization identity changed; retry again from current status";return false;}
        Attempt attempt{open(path.c_str(),O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600)};
        if(attempt.fd<0){error="Cannot open "+label+" initialization guard: "+path.string();return false;}
        struct stat st{};
        if(fstat(attempt.fd,&st)!=0||!S_ISREG(st.st_mode)){error="Invalid "+label+" initialization guard";return false;}
        if(flock(attempt.fd,LOCK_EX|LOCK_NB)!=0){error=label+" initialization already in progress or lock unavailable: "+path.string();return false;}
        // Read size after acquiring the lease: a prior owner may have cleared it.
        if(fstat(attempt.fd,&st)!=0){error="Cannot inspect "+label+" initialization guard";return false;}
        if(st.st_size!=0&&retry_marker.empty()){interrupted_marker_=path.string();error="Previous "+label+" initialization interrupted; close OBS and remove this marker to retry: "+path.string();return false;}
        // Explicit retry of the exact identity keeps the same locked inode
        // and pending byte armed until the new attempt returns normally.
        if(pwrite(attempt.fd,"1",1,0)!=1||fsync(attempt.fd)!=0){error="Cannot persist "+label+" initialization guard: "+path.string();return false;}
        fd_=attempt.release();
        return true;
    }
};
inline bool append_identity(std::string& identity,const std::string& path){
    std::error_code ec;
    const auto canonical=std::filesystem::canonical(path,ec);
    if(ec||!std::filesystem::is_regular_file(canonical,ec)||ec)return false;
    const auto size=std::filesystem::file_size(canonical,ec);if(ec)return false;
    const auto stamp=std::filesystem::last_write_time(canonical,ec);if(ec)return false;
    const auto value=canonical.string();
    identity+=std::to_string(value.size())+":"+value+":"+std::to_string(size)+":"+std::to_string(stamp.time_since_epoch().count())+";";
    return true;
}
}
