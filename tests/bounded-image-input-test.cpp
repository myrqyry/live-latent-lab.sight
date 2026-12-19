#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "common/stb_image.h"
#include "common/bounded-image-input.hpp"
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#define CHECK(x) do { if(!(x)){std::fprintf(stderr,"failed: %s\n",#x);return 1;} } while(0)
#include <fstream>
#include <chrono>
int main(){
 auto p=std::filesystem::temp_directory_path()/("sight-reference-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".ppm");
 {std::ofstream f(p,std::ios::binary);f<<"P6\n1 1\n255\n";f.put(char(255));f.put(0);f.put(0);}
 auto img=sight::loadReferenceImage(p);
 CHECK(img.pixels&&img.width==1&&img.height==1&&img.pixels.get()[0]==255&&img.pixels.get()[3]==255);
 {std::ofstream f(p,std::ios::binary);f<<"P6\n90000 90000\n255\n";}
 CHECK(!sight::loadReferenceImage(p).pixels);
 {std::ofstream f(p,std::ios::binary);f<<"P6\n8192 8192\n255\n";}
 CHECK(!sight::loadReferenceImage(p).pixels);
 {std::ofstream f(p,std::ios::binary);f<<"P6\n1 1\n255\n";}
 CHECK(!sight::loadReferenceImage(p).pixels);
 std::error_code ec;
 std::filesystem::resize_file(p,64ull*1024*1024+1,ec);
 CHECK(!ec&&!sight::loadReferenceImage(p).pixels);
 CHECK(!sight::loadReferenceImage(p.parent_path()).pixels);
 std::filesystem::remove(p);
 std::puts("PASS bounded reference image decode");
}
