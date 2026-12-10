#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace lll::framework {
enum class PixelFormat { RGB8, RGBA8, BGR8, BGRA8, GRAY8 };
constexpr size_t bytes_per_pixel(PixelFormat format) noexcept {
    switch (format) {
    case PixelFormat::RGB8: case PixelFormat::BGR8: return 3;
    case PixelFormat::RGBA8: case PixelFormat::BGRA8: return 4;
    case PixelFormat::GRAY8: return 1;
    }
    return 0;
}
constexpr bool checked_product(size_t a,size_t b,size_t& result) noexcept {
    if (b && a > std::numeric_limits<size_t>::max()/b) return false;
    result=a*b;
    return true;
}
template<class Byte> struct BasicImageView {
    Byte* data=nullptr;
    size_t size_bytes=0;
    uint32_t width=0,height=0;
    size_t stride_bytes=0; // 0 means tightly packed
    PixelFormat format=PixelFormat::RGB8;

    size_t row_bytes() const noexcept {
        size_t result=0;
        return checked_product(width,bytes_per_pixel(format),result)?result:0;
    }
    size_t stride() const noexcept { return stride_bytes?stride_bytes:row_bytes(); }
    bool valid() const noexcept {
        const auto row=row_bytes(), pitch=stride();
        size_t prefix=0;
        return data && width && height && row && pitch>=row &&
            checked_product(height-1,pitch,prefix) &&
            prefix<=size_bytes && row<=size_bytes-prefix;
    }
    // Preconditions: valid() and in-bounds coordinates. Views borrow storage;
    // the caller keeps it alive until the synchronous operation returns.
    Byte* pixel(uint32_t x,uint32_t y) const noexcept {
        return data+size_t(y)*stride()+size_t(x)*bytes_per_pixel(format);
    }
};
using ImageView=BasicImageView<const uint8_t>;
using MutableImageView=BasicImageView<uint8_t>;
inline ImageView as_const(MutableImageView view) noexcept {
    return {view.data,view.size_bytes,view.width,view.height,view.stride_bytes,view.format};
}
inline uint8_t luminance(ImageView view,uint32_t x,uint32_t y) noexcept {
    const auto* p=view.pixel(x,y);
    if(view.format==PixelFormat::GRAY8)return p[0];
    const bool bgr=view.format==PixelFormat::BGR8||view.format==PixelFormat::BGRA8;
    return uint8_t((77u*p[bgr?2:0]+150u*p[1]+29u*p[bgr?0:2]+128u)>>8);
}
inline void write_rgb(MutableImageView view,uint32_t x,uint32_t y,uint8_t r,uint8_t g,uint8_t b) noexcept {
    auto* p=view.pixel(x,y);
    if(view.format==PixelFormat::GRAY8) { p[0]=uint8_t((77u*r+150u*g+29u*b+128u)>>8);return; }
    const bool bgr=view.format==PixelFormat::BGR8||view.format==PixelFormat::BGRA8;
    p[bgr?2:0]=r;p[1]=g;p[bgr?0:2]=b;
}
inline bool packed_rgb_size(uint32_t w,uint32_t h,size_t& bytes) noexcept {
    size_t pixels=0;
    return w&&h&&checked_product(w,h,pixels)&&checked_product(pixels,3,bytes);
}
}
