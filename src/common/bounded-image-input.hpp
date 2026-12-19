// Requires this translation unit's private stb_image implementation.
#pragma once
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>
#include <cstdint>
namespace sight {
struct ReferenceImage {
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels{nullptr,&stbi_image_free};
    int width=0,height=0;
};
inline ReferenceImage loadReferenceImage(const std::filesystem::path &path){
    try {
        std::error_code ec;
        if(!std::filesystem::is_regular_file(path,ec)||ec)return {};
        auto size=std::filesystem::file_size(path,ec);
        if(ec||!size||size>64ull*1024*1024)return {};
        std::ifstream file(path,std::ios::binary);
        if(!file)return {};
        std::vector<unsigned char> bytes(static_cast<size_t>(size));
        if(!file.read(reinterpret_cast<char*>(bytes.data()),bytes.size())||file.peek()!=EOF)return {};
        int w=0,h=0,c=0;
        if(!stbi_info_from_memory(bytes.data(),int(bytes.size()),&w,&h,&c)||w<=0||h<=0||
           w>8192||h>8192||uint64_t(w)*h>16ull*1024*1024)return {};
        ReferenceImage result;
        result.pixels.reset(stbi_load_from_memory(bytes.data(),int(bytes.size()),&result.width,&result.height,&c,4));
        if(!result.pixels||result.width!=w||result.height!=h)return {};
        return result;
    }catch(...){return {};}
}
}
