#include "gpu-init-admission.hpp"
#include <filesystem>
#include <iostream>
#include <sys/wait.h>
using namespace lll_gpu_init;
namespace fs=std::filesystem;
#define CHECK(c) do { if(!(c)){std::cerr<<__LINE__<<": "<<#c<<"\n";return 1;} } while(false)
int main(){
    char path[]="/tmp/lll-gpu-admission-test-XXXXXX";
    CHECK(mkdtemp(path));
    struct Temp { fs::path path; ~Temp(){std::error_code ec;fs::remove_all(path,ec);} } temp{path};
    CHECK(setenv("LLL_GPU_INIT_LOCK_DIR",path,1)==0);
    Lease first,second,loader,pressure;
    CHECK(first.try_observe_initialization()==Admission::acquired);
    CHECK(first.try_observe_initialization()==Admission::acquired);
    CHECK(first.try_acquire()==Admission::unavailable);
    CHECK(first.try_pressure()==Admission::unavailable);
    CHECK(second.try_observe_initialization()==Admission::acquired);
    CHECK(loader.try_acquire()==Admission::busy);
    CHECK(pressure.try_pressure()==Admission::acquired);
    CHECK(pressure.try_pressure(true)==Admission::unavailable);
    first.release();
    CHECK(loader.try_acquire()==Admission::busy);
    second.release();
    CHECK(loader.try_acquire()==Admission::acquired);
    CHECK(loader.try_observe_initialization()==Admission::unavailable);
    CHECK(first.try_observe_initialization()==Admission::busy);
    CHECK(first.try_pressure(true)==Admission::busy);
    // Separate process opens the same protocol inode, not a process-local mutex.
    auto child=fork();
    CHECK(child>=0);
    if(child==0){
        Lease rival;
        _exit(rival.try_acquire()==Admission::busy?0:1);
    }
    int status=0;
    CHECK(waitpid(child,&status,0)==child&&WIFEXITED(status)&&WEXITSTATUS(status)==0);
    loader.release();pressure.release();
    CHECK(first.try_pressure(true)==Admission::acquired);
    CHECK(second.try_pressure(true)==Admission::acquired);
    CHECK(pressure.try_pressure()==Admission::busy);
    first.release();second.release();
    CHECK(pressure.try_pressure()==Admission::acquired);
    pressure.release();
    CHECK(loader.try_acquire()==Admission::acquired);
    loader.release();
    CHECK(fs::is_regular_file(temp.path/"lll-gpu-init-v1.lock"));
    CHECK(fs::is_regular_file(temp.path/"lll-gpu-audio-pressure-v1.lock"));
    CHECK(setenv("LLL_GPU_INIT_LOCK_DIR","relative",1)==0);
    CHECK(loader.try_acquire()==Admission::unavailable);
    std::cout<<"GPU_ADMISSION_PASS modes cross-process observers pressure reuse\n";
}
