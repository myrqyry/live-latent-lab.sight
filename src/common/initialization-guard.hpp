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
// A process crash releases flock but leaves the durable pending byte.
class InitGuard {
    int fd_=-1;
    bool armed_=false;
    std::string interrupted_marker_;
public:
    InitGuard()=default;
    InitGuard(const InitGuard&)=delete;
    ~InitGuard(){
        if(fd_<0)return;
        if(armed_){if(ftruncate(fd_,0)==0)fsync(fd_);}
        close(fd_);
    }
    const std::string& interrupted_marker()const{return interrupted_marker_;}
    bool begin(const std::filesystem::path& dir,const std::string& identity,std::string& error,
               const std::string& prefix,const std::string& label,const std::string& retry_marker={}){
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
        fd_=open(path.c_str(),O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600);
        if(fd_<0){error="Cannot open "+label+" initialization guard: "+path.string();return false;}
        if(flock(fd_,LOCK_EX|LOCK_NB)!=0){error=label+" initialization already in progress or lock unavailable: "+path.string();return false;}
        struct stat st{};
        if(fstat(fd_,&st)!=0||!S_ISREG(st.st_mode)){error="Invalid "+label+" initialization guard";return false;}
        if(st.st_size!=0&&retry_marker.empty()){interrupted_marker_=path.string();error="Previous "+label+" initialization interrupted; close OBS and remove this marker to retry: "+path.string();return false;}
        // Explicit retry of the exact identity keeps the same locked inode
        // and pending byte armed until the new attempt returns normally.
        if(pwrite(fd_,"1",1,0)!=1||fsync(fd_)!=0){error="Cannot persist "+label+" initialization guard: "+path.string();return false;}
        armed_=true;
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
