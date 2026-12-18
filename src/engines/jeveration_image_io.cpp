#include "jeveration_image_io.hpp"
#include <fstream>
#include <memory>
#include <stdexcept>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 2048
#include "../common/stb_image.h"
namespace lll::engines::jeveration {
static SourceRgb read_rgb(const std::filesystem::path& path,bool dense){
    namespace fs=std::filesystem;
    if(!fs::is_regular_file(path))throw std::runtime_error("Source image is missing");
    const auto size=fs::file_size(path);
    if(!size||size>16*1024*1024)throw std::runtime_error("Source image must be 1–16 MiB or smaller");
    std::vector<uint8_t> bytes(size);
    std::ifstream f(path,std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(bytes.data()),bytes.size())||f.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Source image read failed");
    int w=0,h=0,components=0;
    if(!stbi_info_from_memory(bytes.data(),int(bytes.size()),&w,&h,&components)||w<=0||h<=0||w>2048||h>2048||(!dense&&(w!=512||h!=512)))
        throw std::runtime_error(dense?"Choose a PNG/JPEG up to 2048 x 2048":"Choose an exact 512x512 PNG or JPEG source image");
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgb(
        stbi_load_from_memory(bytes.data(),int(bytes.size()),&w,&h,&components,3),stbi_image_free);
    if(!rgb||w<=0||h<=0||w>2048||h>2048||(!dense&&(w!=512||h!=512)))throw std::runtime_error("Source image decode failed");
    return {std::vector<uint8_t>(rgb.get(),rgb.get()+size_t(w)*h*3),w,h};
}
SourceRgb read_dense_rgb(const std::filesystem::path& path){return read_rgb(path,true);}
std::vector<uint8_t> read_source_rgb(const std::filesystem::path& path){return read_rgb(path,false).pixels;}
}
