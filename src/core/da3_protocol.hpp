#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
namespace lll::da3 {
using Header=std::array<uint32_t,4>;
inline constexpr uint32_t magic=0x33414453;
inline constexpr uint32_t version=1;
inline constexpr bool dimensions(uint32_t w,uint32_t h){
    return w>=14&&h>=14&&w<=560&&h<=560&&w%14==0&&h%14==0;
}
inline constexpr size_t pixels(uint32_t w,uint32_t h){return size_t(w)*h;}
}
