#include "preprocessors_processor.hpp"
#include "core/face_control_map.hpp"
#include "core/wholebody_control_map.hpp"
#include "core/moge_normal_map.hpp"
#include <algorithm>
// Keep assertions enabled even in CMake Release/NDEBUG test builds.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace preprocessors;

int main()
{
    const auto &modes = catalog();
    std::set<std::string> ids;
    size_t native = 0, model = 0;
    for (const auto &mode : modes) {
        assert(ids.insert(mode.id).second && "preprocessor IDs must be unique");
        assert(mode.label && *mode.label && mode.category && *mode.category);
        if (mode.backend == Backend::Native) ++native;
        else if(mode.backend==Backend::ModelRequired) ++model;
    }
    assert(native >= 10 && model >= 20);
    assert(find_mode("standard_lineart") && is_native("standard_lineart"));
    assert(find_mode("anime_lineart") && !is_native("anime_lineart"));
    assert(find_mode("depth_anything_v2"));
    assert(find_mode("dwpose"));

    constexpr int w = 128, h = 96;
    std::vector<uint8_t> input(w * h * 4);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            auto *p = &input[(y * w + x) * 4];
            const bool block = x >= 32 && x < 92 && y >= 20 && y < 72;
            p[0] = block ? 245 : 20;
            p[1] = block ? 30 : 190;
            p[2] = block ? 55 : 60;
            p[3] = (x % 3) ? 255 : 128;
        }
    Settings s;
    auto has_change = [&](std::string_view mode) {
        std::vector<uint8_t> output;
        const bool ok = process_rgba(input.data(), w, h, w * 4, mode, s, output);
        if (!ok || output.size() != input.size()) return false;
        for (size_t i = 3; i < input.size(); i += 4)
            if (output[i] != input[i]) return false; // preserve alpha
        return output != input;
    };
    for (const auto &mode : {"canny", "binary", "standard_lineart",
                             "pyracanny", "scribble_canny", "scribble_xdog",
                             "luminance", "intensity", "color_palette",
                             "tile_shuffle"}) {
        assert(has_change(mode) && "native mode must change actual pixels");
    }

    // MoGe's pinned layout uses two equally sized float3 tensors:
    // normals first, points third. Never guess from size alone.
    constexpr size_t mn=size_t(sight::moge_edge)*sight::moge_edge;
    std::vector<std::vector<float>> geometry{std::vector<float>(mn*3),
        {1.f},std::vector<float>(mn*3,4.f),std::vector<float>(mn,1.f)};
    for(size_t i=0;i<mn;++i)geometry[0][3*i+2]=-1.f;
    std::vector<uint8_t> normals;
    assert(sight::moge_normal_map(geometry,input,w,h,normals));
    for(size_t i=0;i<normals.size();i+=4)
        assert(normals[i]==128&&normals[i+1]==128&&normals[i+2]==255&&normals[i+3]==input[i+3]);
    for(size_t i=0;i<mn;++i)geometry[3][i]=(i%sight::moge_edge)<sight::moge_edge/2?0.f:1.f;
    assert(sight::moge_normal_map(geometry,input,w,h,normals));
    assert(normals[0]==0&&normals[1]==0&&normals[2]==0&&normals[3]==input[3]);
    assert(normals[(w-1)*4+2]==255);
    const auto previous_normal=normals;
    geometry[0][3*(mn-1)]=NAN;
    assert(!sight::moge_normal_map(geometry,input,w,h,normals)&&normals==previous_normal);
    geometry[0][3*(mn-1)]=0;
    geometry[3].pop_back();
    assert(!sight::moge_normal_map(geometry,input,w,h,normals)&&normals==previous_normal);
    geometry[3].push_back(1);
    std::swap(geometry[0],geometry[2]);
    assert(!sight::moge_normal_map(geometry,input,w,h,normals)&&normals==previous_normal);

    sight::TrackingData pose;
    std::vector<uint8_t> pose_map;
    assert(sight::wholebody_control_map(input,w,h,pose,pose_map));
    for(size_t i=0;i<pose_map.size();i+=4)
        assert(pose_map[i]==0&&pose_map[i+1]==0&&pose_map[i+2]==0&&pose_map[i+3]==input[i+3]);
    pose.landmarks.resize(133,{.5f,.5f,0.f,0.f});
    pose.landmarks[5]={.25f,.25f,0.f,1.f};
    pose.landmarks[6]={.75f,.25f,0.f,1.f};
    assert(sight::wholebody_control_map(input,w,h,pose,pose_map));
    assert(pose_map[(24*w+64)*4]>0);
    assert(pose_map[(48*w+64)*4]==0); // low-confidence points excluded
    for(size_t i=0;i<pose_map.size();i+=4)
        assert(pose_map[i]==pose_map[i+1]&&pose_map[i]==pose_map[i+2]&&pose_map[i+3]==input[i+3]);
    const auto valid_pose=pose_map;
    pose.landmarks[0].confidence=NAN;
    assert(!sight::wholebody_control_map(input,w,h,pose,pose_map)&&pose_map==valid_pose);
    pose.landmarks.resize(132);
    assert(!sight::wholebody_control_map(input,w,h,pose,pose_map)&&pose_map==valid_pose);

    sight::TrackingData face;
    std::vector<uint8_t> map;
    assert(sight::face_control_map(input,w,h,face,map));
    for(size_t i=0;i<map.size();i+=4)
        assert(map[i]==0&&map[i+1]==0&&map[i+2]==0&&map[i+3]==input[i+3]);
    face.landmarks.resize(478,{.5f,.5f,0.f,1.f});
    assert(sight::face_control_map(input,w,h,face,map));
    assert(map[(size_t(h/2)*w+w/2)*4]>0);
    for(size_t i=3;i<map.size();i+=4)assert(map[i]==input[i]);
    const auto prior=map;
    face.landmarks[0].x=NAN;
    assert(!sight::face_control_map(input,w,h,face,map)&&map==prior);
    face.landmarks.resize(477);
    assert(!sight::face_control_map(input,w,h,face,map)&&map==prior);

    // Lineart must not collapse to a flat map on colorful high-contrast
    // boundaries (a plain "output != input" test misses this).
    std::vector<uint8_t> ink;
    assert(process_rgba(input.data(), w, h, w * 4, "standard_lineart", s, ink));
    uint8_t darkest = 255, brightest = 0;
    for (size_t i = 0; i < ink.size(); i += 4) {
        darkest = std::min(darkest, ink[i]);
        brightest = std::max(brightest, ink[i]);
    }
    assert(brightest > darkest + 24 && "lineart should retain visible structure");

    // Two different recolor choices must not be cosmetic labels only.
    std::vector<uint8_t> luma, intensity;
    assert(process_rgba(input.data(), w, h, w * 4, "luminance", s, luma));
    assert(process_rgba(input.data(), w, h, w * 4, "intensity", s, intensity));
    assert(luma != intensity);
    assert(luma[0] == luma[1] && luma[1] == luma[2]);

    // New enhancement modes preserve alpha, accept padded rows, and
    // give exact dry pixels at strength zero. The noisy gradient exercises
    // denoising and local contrast rather than a perfectly flat test pattern.
    constexpr int pitch=w*4+16;
    std::vector<uint8_t> noisy(pitch*h,0xFA),tight(w*h*4);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const int v=60+x/2+(x*13+y*19)%17-8;
        auto* px=&noisy[y*pitch+x*4];px[0]=v;px[1]=v+10;px[2]=v-10;px[3]=(x+y)%256;
        std::copy_n(px,4,&tight[(y*w+x)*4]);
    }
    for(auto mode:{"local_contrast","edge_denoise","detail_sharpen","adaptive_binary","detail_map"}){
        assert(is_native(mode));
        Settings opts;opts.strength=1;
        std::vector<uint8_t> wet,dry,weak;
        assert(process_rgba(noisy.data(),w,h,pitch,mode,opts,wet)&&wet.size()==tight.size());
        assert(wet!=tight);
        for(size_t i=3;i<wet.size();i+=4)assert(wet[i]==tight[i]);
        opts.strength=0;assert(process_rgba(noisy.data(),w,h,pitch,mode,opts,dry)&&dry==tight);
        opts.strength=.5;assert(process_rgba(noisy.data(),w,h,pitch,mode,opts,weak)&&weak!=wet&&weak!=dry);
    }
    auto differs=[&](const char* mode,const Settings& a,const Settings& b){
        std::vector<uint8_t> x,y;
        return process_rgba(noisy.data(),w,h,pitch,mode,a,x)&&
            process_rgba(noisy.data(),w,h,pitch,mode,b,y)&&x!=y;
    };
    Settings a,b;
    a.radius=1;b.radius=5;
    for(auto mode:{"edge_denoise","detail_sharpen","adaptive_binary","detail_map"})
        assert(differs(mode,a,b));
    a=Settings{};b=a;a.range_sigma=1;b.range_sigma=100;
    assert(differs("edge_denoise",a,b));
    a=Settings{};b=a;a.contrast_limit=1;b.contrast_limit=8;
    assert(differs("local_contrast",a,b));
    a=Settings{};b=a;a.threshold_offset=-30;b.threshold_offset=30;
    assert(differs("adaptive_binary",a,b));
    a=Settings{};b=a;b.invert=true;
    assert(differs("adaptive_binary",a,b)&&differs("detail_map",a,b));
    Settings denoise;denoise.strength=1;denoise.radius=3;denoise.range_sigma=30;
    std::vector<uint8_t> cleaned;
    assert(process_rgba(noisy.data(),w,h,pitch,"edge_denoise",denoise,cleaned));
    double before=0,after=0;
    for(int y=4;y<h-4;++y)for(int x=4;x<w-4;++x){
        auto i=(y*w+x)*4;int expected=60+x/2;
        before+=std::pow(int(tight[i])-expected,2);after+=std::pow(int(cleaned[i])-expected,2);
    }
    assert(after<before*.65 && "edge-preserving denoise reduces synthetic noise");
    Settings invalid;invalid.strength=std::nan("");
    std::vector<uint8_t> rejected{1,2,3};
    assert(!process_rgba(noisy.data(),w,h,pitch,"local_contrast",invalid,rejected));
    assert(rejected==std::vector<uint8_t>({1,2,3}));

    // A missing neural model is never simulated with an unrelated edge map.
    const std::vector<uint8_t> sentinel{5, 4, 3};
    auto output = sentinel;
    assert(!process_rgba(input.data(), w, h, w * 4, "anime_lineart", s, output));
    assert(output == sentinel);
    assert(!process_rgba(input.data(), 0, h, w * 4, "canny", s, output));
    assert(output == sentinel);
    assert(!process_rgba(input.data(), w, h, w * 4 - 1, "canny", s, output));
    assert(output == sentinel);
    assert(!process_rgba(input.data(), w, h, w * 4, "not-real", s, output));
    assert(output == sentinel);

    std::cout << "PASS: " << native << " native modes and " << model
              << " explicit model-required modes in unified catalog\n";
}
