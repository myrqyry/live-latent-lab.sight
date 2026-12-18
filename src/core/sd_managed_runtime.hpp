#pragma once
#include <filesystem>
#include <string_view>
namespace sight::sdlatent {
inline std::filesystem::path managed_worker(const std::filesystem::path& data,
    std::string_view override_path,std::string_view runtime){
    if(!override_path.empty())return std::filesystem::path(override_path);
    if(!data.is_absolute())return {};
    if(runtime.empty()||runtime=="pinned-v1")return data/"sd-latent/sight-sd-worker";
    if(runtime=="dgl-v1")return data/"sd-candidate/sight-sd-worker";
    return {};
}
}
