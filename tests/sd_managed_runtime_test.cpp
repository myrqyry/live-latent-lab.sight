#include "core/sd_managed_runtime.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>
int main(){
    using sight::sdlatent::managed_worker;
    namespace fs=std::filesystem;
    const fs::path data="/installed/sight/data";
    assert(managed_worker(data,"","")==data/"sd-latent/sight-sd-worker");
    assert(managed_worker(data,"","dgl-v1")==data/"sd-candidate/sight-sd-worker");
    assert(managed_worker(data,"","unknown").empty());
    assert(managed_worker(data,"/legacy/worker","dgl-v1")=="/legacy/worker");
    assert(managed_worker({},"","").empty());
    assert(managed_worker("relative","","").empty());
    std::cout<<"SIGHT_SD_MANAGED_RESOLUTION_PASS=1\n";
}
