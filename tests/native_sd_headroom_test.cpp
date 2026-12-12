#include "core/native_sd_headroom.hpp"
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << #x << '\n'; return 1; } } while(false)
int main(){
    using namespace sight::sd;
    constexpr size_t M=1024*1024;
    CHECK(headroom_error(4500*M,8192*M,true).empty());
    CHECK(headroom_error(700*M,8192*M,false).empty());
    auto cold=headroom_error(3500*M,8192*M,true);
    CHECK(cold.find("3500 MiB free")!=std::string::npos);
    CHECK(cold.find("4500 MiB required")!=std::string::npos);
    CHECK(cold.find("model load")!=std::string::npos);
    auto warm=headroom_error(699*M,8192*M,false);
    CHECK(warm.find("699 MiB free")!=std::string::npos);
    CHECK(warm.find("700 MiB required")!=std::string::npos);
    CHECK(warm.find("generation")!=std::string::npos);
    // Only an explicit, bounded compact configuration gets reduced cold admission.
    CHECK(required_headroom_mib(true,0,true,256)==4500);
    CHECK(required_headroom_mib(true,3072,true,256)==4096);
    CHECK(required_headroom_mib(true,2048,true,128)==4096);
    CHECK(required_headroom_mib(true,3073,true,256)==4500);
    CHECK(required_headroom_mib(true,3072,false,256)==4500);
    CHECK(required_headroom_mib(true,3072,true,320)==4500);
    CHECK(required_headroom_mib(false,3072,true,256)==700);
    CHECK(headroom_error(4096*M,8192*M,true,3072,true,256).empty());
    CHECK(headroom_error(4095*M,8192*M,true,3072,true,256).find("4096 MiB required")!=std::string::npos);
    CHECK(!headroom_error(4200*M,8192*M,true).empty());
    CHECK(retain_headroom_pause(true,true,true,true));
    CHECK(!retain_headroom_pause(true,true,true,false));
    CHECK(!retain_headroom_pause(true,true,false,true));
    CHECK(!retain_headroom_pause(false,true,true,true));
    CHECK(!retain_headroom_pause(true,false,true,true));
    std::cout<<"PASS headroom diagnostics and explicit recovery policy\n";
}
