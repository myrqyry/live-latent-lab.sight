#pragma once
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <sys/types.h>
namespace sight_migan {
constexpr int side=512;
constexpr uint32_t magic=0x4D49474E;
constexpr uint32_t hello=1, request=2, result=3;
constexpr size_t rgba_bytes=size_t(side)*side*4;
constexpr size_t mask_bytes=size_t(side)*side;
struct Header {uint32_t magic,kind,seq,bytes;};
static_assert(sizeof(Header)==16);
bool recv_all(int fd,void* ptr,size_t size);
bool send_all(int fd,const void* ptr,size_t size);
class WorkerProcess {
public:
 explicit WorkerProcess(std::atomic<int>* current_socket);
 ~WorkerProcess();
 WorkerProcess(const WorkerProcess&)=delete;
 WorkerProcess& operator=(const WorkerProcess&)=delete;
 bool start(const std::string& worker,const std::string& model);
 bool inpaint(const std::vector<uint8_t>& rgba,
              const std::vector<uint8_t>& mask,
              std::vector<uint8_t>& output);
 void stop();
private:
 std::atomic<int>* current_;
 int fd_=-1;
 pid_t pid_=-1;
 uint32_t next_seq_=0;
};
}
