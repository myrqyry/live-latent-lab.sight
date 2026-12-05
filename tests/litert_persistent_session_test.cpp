#include "core/litert_runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=3)return 2;
    std::ifstream f(argv[2],std::ios::binary);
    std::vector<float> input(3*256*192);
    if(!f.read(reinterpret_cast<char*>(input.data()),input.size()*sizeof(float)))return 2;
    auto& rt=lll::LiteRtRuntime::instance();
    if(!rt.initialize())return 3;
    const lll::LiteRtRunOptions strict{false};
    std::vector<std::vector<float>> first,out;
    std::vector<double> times;
    auto run=[&](){
        if(rt.run_multi(argv[1],lll::LiteRtDevice::Gpu,input,out,strict))return true;
        std::cerr<<rt.last_error()<<"\n";return false;
    };
    if(!run())return 4;
    if(out.size()!=2||out[0].size()!=133*384||out[1].size()!=133*512)return 5;
    first=out;
    for(unsigned i=0;i<25;++i){
        const auto start=std::chrono::steady_clock::now();
        if(!run())return 6;
        if(i>=5)times.push_back(std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count());
        if(out!=first)return 7;
    }
    if(rt.compilation_count()!=1 || rt.cached_session_count()!=1)return 8;
    // A malformed input cannot run stale values from a previously valid frame.
    input.pop_back();
    if(run())return 9;
    input.push_back(0);
    if(!run()||rt.compilation_count()!=1)return 10;
    std::sort(times.begin(),times.end());
    std::cout<<"SIGHT_LITERT_PERSISTENT_NATIVE_20261118_K94 compilations="
             <<rt.compilation_count()<<" p50_ms="<<times[times.size()/2]
             <<" p95_ms="<<times[18]<<" repetitions="<<times.size()<<"\n";
    rt.shutdown();
    if(rt.cached_session_count()!=0||rt.ready())return 11;
    if(!rt.initialize()||!run()||rt.compilation_count()!=1)return 12;
    rt.shutdown();
    // Real GPU sessions: two distinct paths to the same model must obey a
    // one-model file-byte budget, with the evicted model recompiled on reuse.
    char tmp[] = "/tmp/sight-litert-cache-XXXXXX";
    if (!mkdtemp(tmp)) return 13;
    struct TempDir {
        std::filesystem::path path;
        ~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } temp{tmp};
    const auto alias = temp.path / "second.tflite";
    std::error_code ec;
    std::filesystem::copy_file(argv[1], alias, ec);
    if (ec) return 14;
    lll::LiteRtRuntime bounded(std::filesystem::file_size(argv[1]));
    if (!bounded.initialize()) return 15;
    std::vector<std::vector<float>> a,b;
    if (!bounded.run_multi(argv[1],lll::LiteRtDevice::Gpu,input,a,strict)) return 16;
    if (!bounded.run_multi(alias,lll::LiteRtDevice::Gpu,input,b,strict)) return 17;
    if (a!=b || bounded.cached_session_count()!=1 || bounded.compilation_count()!=2) return 18;
    if (!bounded.run_multi(argv[1],lll::LiteRtDevice::Gpu,input,b,strict)) return 19;
    if (a!=b || bounded.cached_session_count()!=1 || bounded.compilation_count()!=3) return 20;
    // A single model larger than the proxy budget can still run alone.
    lll::LiteRtRuntime oversized(1);
    bounded.shutdown();
    if (!oversized.initialize() || !oversized.run_multi(argv[1],lll::LiteRtDevice::Gpu,input,b,strict)) return 21;
    if (a!=b || oversized.cached_session_count()!=1) return 22;
    oversized.shutdown();
    std::cout<<"SIGHT_LITERT_CACHE_BUDGET_GPU eviction_recompile=ok oversized_single=ok\n";
}
