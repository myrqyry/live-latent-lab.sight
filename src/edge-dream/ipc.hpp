#pragma once
#include <mutex>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <sys/types.h>
namespace sight_sketch {
// Operational guard for 4K-scale webcam frames; separate from 256x256 model.
constexpr uint32_t min_frame_edge=32;
constexpr uint32_t max_frame_edge=4096;
constexpr uint64_t max_frame_pixels=3840ULL*2160ULL;
constexpr bool valid_frame_size(uint32_t width,uint32_t height){
 return width>=min_frame_edge&&height>=min_frame_edge&&
        width<=max_frame_edge&&height<=max_frame_edge&&
        uint64_t(width)*height<=max_frame_pixels;
}
constexpr uint32_t magic=0x53454447;
constexpr uint32_t hello=1, request=2, result=3;

struct Header {uint32_t magic,kind,seq,bytes;};
static_assert(sizeof(Header)==16);
bool recv_all(int fd,void* ptr,size_t size);
bool send_all(int fd,const void* ptr,size_t size);
class WorkerProcess {
public:
 WorkerProcess()=default;
 ~WorkerProcess();
 WorkerProcess(const WorkerProcess&)=delete;
 WorkerProcess& operator=(const WorkerProcess&)=delete;
 bool start(const std::string& worker,const std::string& model);
 bool generate(const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height,
               uint32_t mode, uint32_t threshold, std::vector<uint8_t>& output);
 void stop();
 // Destruction only: wake present or in-flight worker I/O without closing its FD.
 void interrupt();
private:
 // Protects publication, shutdown and close. Only the worker reads fd_ for I/O.
 std::mutex socket_mutex_;
 bool interrupted_=false;
 int fd_=-1;
 pid_t pid_=-1;
 uint32_t next_seq_=0;
};
}
